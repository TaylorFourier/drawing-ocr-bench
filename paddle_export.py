"""Export PaddleOCR-VL-1.5 image features at variable resolutions on CPU."""

import argparse
import hashlib
import json
import os
import platform
import urllib.request
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import transformers
from PIL import Image
from safetensors import safe_open
from torch import nn
from transformers.models.paddleocr_vl.image_processing_pil_paddleocr_vl import (
    PaddleOCRVLImageProcessorPil,
)
from transformers.models.paddleocr_vl.modeling_paddleocr_vl import (
    PaddleOCRProjector,
    PaddleOCRVisionModel,
    PaddleOCRVLConfig,
    apply_rotary_pos_emb_vision,
    eager_attention_forward,
)
from transformers.vision_utils import _interpolation_axis_taps_weights

HERE = Path(__file__).resolve().parent
REVISION = "c58f4eb0888f3eef2be7a5e9b093476b27f4af51"
URL = f"https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5/resolve/{REVISION}"
DIGESTS = {
    "config.json": "84821ebfdaf43b9ecf3d0839546dcc03f9dbbac655ad5700b67c7accf6179e02",
    "model.safetensors": "d557c9d8997ae57ed3b1b33bdf347be878cc335687f32ca105341c16973f8958",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint(folder):
    """Read only the vision tower and projector, without executing remote code."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGESTS.items():
        path = folder / name
        if not path.exists():
            partial = folder / (name + ".part")
            urllib.request.urlretrieve(f"{URL}/{name}", partial)
            if sha256(partial) != digest:
                raise ValueError(f"Bad download: {name}")
            os.replace(partial, path)
        elif sha256(path) != digest:
            raise ValueError(f"Checksum mismatch: {path}")

    config = PaddleOCRVLConfig.from_dict(
        json.loads((folder / "config.json").read_text())
    )
    config.vision_config._attn_implementation = "eager"
    vision = PaddleOCRVisionModel(config.vision_config)
    projector = PaddleOCRProjector(config)
    with safe_open(folder / "model.safetensors", framework="pt") as weights:
        for prefix, module in (("visual.", vision), ("mlp_AR.", projector)):
            # Match Transformers' native state dict. The checkpoint also has
            # an unused vision classification head and packing position table.
            state = {
                k: weights.get_tensor(prefix + k).float() for k in module.state_dict()
            }
            module.load_state_dict(state, strict=True)
    return vision.float().eval(), projector.float().eval()


def validate(pixels, grid):
    """Check the still-image contract before dispatching to the exported graph."""
    if (
        grid.ndim != 2
        or grid.shape[1] != 3
        or not len(grid)
        or grid.dtype != torch.long
    ):
        raise ValueError("Expected a nonempty int64 [images, 3] grid")
    if (grid[:, 0] != 1).any() or (grid[:, 1:] <= 0).any() or (grid[:, 1:] % 2).any():
        raise ValueError("Each grid must have t=1 and positive even height and width")
    if pixels.dtype != torch.float32 or pixels.shape[1:] != (3, 14, 14):
        raise ValueError("Expected float32 RGB patches of size 14 by 14")
    if grid.prod(1).sum() != pixels.shape[0]:
        raise ValueError("Patch count does not match the grid")


def layout(count, sizes):
    """Index each item within concatenated row-major rectangular arrays."""
    index = torch.arange(count, device=sizes.device)
    lengths = sizes[:, 0] * sizes[:, 1]
    ends = lengths.cumsum(0)
    owner = (index[:, None] >= ends[None, :]).long().sum(1)
    start = (ends - lengths)[owner]
    width = sizes[owner, 1]
    offset = index - start
    return owner, start, offset // width, offset % width


def positional_embedding(emb, row, col, sizes):
    # Use the same half-pixel interpolation as the pinned Transformers version.
    side = emb.num_grid_per_side
    h, a = _interpolation_axis_taps_weights(row, sizes[:, 0], side, "bilinear", False)
    w, b = _interpolation_axis_taps_weights(col, sizes[:, 1], side, "bilinear", False)
    indices = (h[:, :, None] * side + w[:, None, :]).flatten(1)
    weights = (a[:, :, None] * b[:, None, :]).flatten(1)
    return (emb.position_embedding(indices) * weights[:, :, None]).sum(1)


def attend(attn, states, rotary, mask):
    shape = (-1, attn.num_heads, attn.head_dim)
    q = attn.q_proj(states).reshape(shape)
    k = attn.k_proj(states).reshape(shape)
    v = attn.v_proj(states).reshape(shape)
    q, k = apply_rotary_pos_emb_vision(q, k, *rotary)
    output, _ = eager_attention_forward(
        attn,
        q.transpose(0, 1)[None],
        k.transpose(0, 1)[None],
        v.transpose(0, 1)[None],
        attention_mask=mask,
        scaling=attn.scaling,
    )
    return attn.out_proj(output.reshape(-1, attn.embed_dim))


class PackedVision(nn.Module):
    """Avoid tracing the native Python loops over split lengths and images."""

    def __init__(self, vision, projector):
        super().__init__()
        self.tower = vision.vision_model
        self.projector = projector

    def forward(self, pixel_values, image_grid_thw):
        sizes = image_grid_thw[:, 1:]
        count = pixel_values.shape[0]
        owner, _, row, col = layout(count, sizes)
        emb = self.tower.embeddings
        x = emb.patch_embedding(pixel_values).flatten(1)
        x = x + positional_embedding(emb, row, col, sizes[owner])
        encoder = self.tower.encoder
        rotary = encoder.rotary_emb(x, torch.stack((row, col), 1))
        # Dense masking is suitable for short sequences, with quadratic memory
        # in the total number of patches. Images must not attend to each other.
        mask = torch.where(owner[:, None] == owner[None, :], 0.0, -torch.inf)
        for layer in encoder.layers:
            x = x + attend(layer.self_attn, layer.layer_norm1(x), rotary, mask)
            x = x + layer.mlp(layer.layer_norm2(x))
        hidden = self.tower.post_layernorm(x)

        # Gather 2x2 blocks in row-major order within each image, even when
        # images in the same call have different widths.
        img, start, r, c = layout(count // 4, sizes // 2)
        width = sizes[img, 1]
        top = 4 * start + 2 * (r * width + c)
        indices = torch.stack((top, top + 1, top + width, top + width + 1), 1)
        proj = self.projector
        merged = proj.pre_norm(hidden)[indices].flatten(1)
        projected = proj.linear_2(proj.act(proj.linear_1(merged)))
        return hidden, projected


def export(model, inputs, path):
    validate(*inputs)
    torch.onnx.export(
        model.eval(),
        inputs,
        str(path),
        opset_version=18,
        dynamo=False,
        input_names=["pixel_values", "image_grid_thw"],
        output_names=["last_hidden_state", "image_features"],
        dynamic_axes={
            "pixel_values": {0: "patches"},
            "image_grid_thw": {0: "images"},
            "last_hidden_state": {0: "patches"},
            "image_features": {0: "tokens"},
        },
    )
    onnx.checker.check_model(str(path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_ort(session, pixels, grid):
    validate(pixels, grid)
    return session.run(
        None, {"pixel_values": pixels.numpy(), "image_grid_thw": grid.numpy()}
    )


def reference(vision, projector, pixels, grid):
    hidden = vision(pixel_values=pixels[None], grid_thw=grid).last_hidden_state
    return hidden, projector(hidden, grid)


def samples():
    sheet = Image.open(HERE / "data/crops.png").convert("RGB")
    processor = PaddleOCRVLImageProcessorPil(
        do_resize=False,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    # Coordinates on the public contact sheet, in left, top, right, bottom order.
    crops = [
        (0, 0, 336, 336),
        (0, 980, 560, 1204),
        (0, 2050, 224, 2610),
        (0, 1520, 392, 1912),
    ]
    for indexes in ((0,), (1,), (2,), (3,), (1, 2), (2, 0, 1)):
        batch = processor([sheet.crop(crops[i]) for i in indexes], return_tensors="pt")
        yield indexes, (batch.pixel_values, batch.image_grid_thw)


def metrics(expected, actual):
    if (
        expected.shape != actual.shape
        or not np.isfinite(actual).all()
        or not torch.isfinite(expected).all()
    ):
        raise AssertionError("Unexpected output shape or non-finite features")
    delta = np.abs(expected.numpy().astype(np.float64) - actual)
    rms = np.sqrt(np.mean(delta**2))
    rel_l2 = np.linalg.norm(delta) / max(
        np.linalg.norm(expected.numpy().astype(np.float64)), 1e-12
    )
    if rel_l2 > 1e-4:
        raise AssertionError(f"Relative L2 error exceeded 1e-4: {rel_l2}")
    return {
        "shape": list(actual.shape),
        "max_abs": float(delta.max()),
        "rms": float(rms),
        "relative_l2": float(rel_l2),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=HERE / "models/paddle")
    parser.add_argument("--out", type=Path, default=HERE / "rerun/paddle")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(exist_ok=True, parents=True)
    vision, projector = checkpoint(args.weights)
    path = args.out / "vision.onnx"
    cases = list(samples())
    session = export(PackedVision(vision, projector), cases[0][1], path)
    results = {
        "revision": REVISION,
        "sha256": DIGESTS,
        "graph_bytes": path.stat().st_size,
        "sheet_sha256": sha256(HERE / "data/crops.png"),
        "platform": platform.system() + " " + platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "dtype": "float32",
        "backend": session.get_providers(),
        "threads": torch.get_num_threads(),
        "opset": 18,
        "export_case": [0],
        "cases": [],
    }
    for indexes, (pixels, grid) in cases:
        expected = reference(vision, projector, pixels, grid)
        observed = run_ort(session, pixels, grid)
        row = {
            "crops": list(indexes),
            "grid": grid.tolist(),
            "encoder": metrics(expected[0], observed[0]),
            "projector": metrics(expected[1], observed[1]),
        }
        print(row, flush=True)
        results["cases"].append(row)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
