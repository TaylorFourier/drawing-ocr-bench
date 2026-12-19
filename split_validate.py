"""Check split graphs against the PaddleOCR-VL-1.5 reference. See SPLIT.md."""

import argparse
import hashlib
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText, AutoProcessor

from split_inputs import ROOT, samples


def check_positions(model, function, options):
    class Positions(torch.nn.Module):
        def forward(self, ids, grid):
            return function(ids, model.config.image_token_id, grid)

    token = model.config.image_token_id
    start = model.config.vision_start_token_id
    end = model.config.vision_end_token_id
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "positions.onnx"
        torch.onnx.export(
            Positions(),
            (
                torch.tensor([[1, start] + [token] * 6 + [end]]),
                torch.tensor([[1, 4, 6]]),
            ),
            str(path),
            input_names=["ids", "grid"],
            output_names=["positions"],
            dynamic_axes={"ids": {1: "length"}, "positions": {2: "length"}},
            opset_version=18,
            dynamo=False,
        )
        session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        grids = [
            (2, 2),
            (4, 6),
            (6, 4),
            (12, 2),
            (2, 12),
            (10, 58),
            (24, 24),
            (16, 40),
            (40, 16),
        ]
        count = 0
        for (h, w), pre, post in itertools.product(grids, (1, 4, 9), (1, 2, 16, 33)):
            ids = torch.tensor(
                [[1] * pre + [start] + [token] * (h * w // 4) + [end] + [2] * post]
            )
            grid = torch.tensor([[1, h, w]])
            expected = model.get_rope_index(ids, grid)[0]
            result = session.run(None, {"ids": ids.numpy(), "grid": grid.numpy()})[0]
            np.testing.assert_array_equal(result, expected.numpy())
            count += 1
    return count


def compare(reference, actual):
    baseline = reference.numpy().astype(np.float64)
    if (
        actual.shape != baseline.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(baseline).all()
    ):
        raise ValueError("Invalid logits")
    np.testing.assert_allclose(actual, baseline, atol=1e-4, rtol=1e-4)
    diff = actual - baseline
    return {
        "max_abs": float(np.abs(diff).max()),
        "rel_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(baseline), 1e-12)),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trust-remote-code", action="store_true", required=True)
    parser.add_argument("--graphs", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "rerun/split_results.json")
    args = parser.parse_args()
    from examples.paddleocr_vl import MODEL_ID, REVISION, image_positions

    published = json.loads((ROOT / "split_results.json").read_text(encoding="utf-8"))
    if REVISION != published["revision"] or MODEL_ID != "PaddlePaddle/PaddleOCR-VL-1.5":
        raise ValueError("Expected the pinned PaddleOCR-VL-1.5 revision")
    torch.set_num_threads(4)
    path = snapshot_download(MODEL_ID, revision=REVISION)
    processor = AutoProcessor.from_pretrained(
        path, trust_remote_code=args.trust_remote_code
    )
    model = AutoModelForImageTextToText.from_pretrained(
        path,
        trust_remote_code=args.trust_remote_code,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    positions = check_positions(model, image_positions, options)
    print(positions, "position checks passed", flush=True)
    vision, decoder = [
        ort.InferenceSession(
            str(args.graphs / name), options, providers=["CPUExecutionProvider"]
        )
        for name in ("vision.onnx", "decoder.onnx")
    ]
    message = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}],
        }
    ]
    prompt = processor.apply_chat_template(
        message, tokenize=False, add_generation_prompt=True
    )
    results = []
    for (name, image, _), saved in zip(samples(), published["cases"], strict=True):
        if (
            name != saved["name"]
            or hashlib.sha256(image.tobytes()).hexdigest() != saved["rgb_sha256"]
        ):
            raise ValueError(f"Different input for {name}")
        batch = processor(text=[prompt], images=[image], return_tensors="pt")
        grid = batch.image_grid_thw.numpy()
        np.testing.assert_array_equal(grid[0], saved["grid"])
        features = vision.run(
            None, {"pixel_values": batch.pixel_values.numpy(), "image_grid_thw": grid}
        )[0]
        ref = model.generate(
            **batch,
            max_new_tokens=16,
            do_sample=False,
            use_cache=False,
            return_dict_in_generate=True,
            output_logits=True,
        )
        ids = batch.input_ids.numpy()
        prefix = ids.shape[1]
        scores = []
        for expected in ref.logits:
            logits = decoder.run(
                None,
                {"input_ids": ids, "image_features": features, "image_grid_thw": grid},
            )[0]
            scores.append(compare(expected, logits))
            token = logits.argmax(axis=1, keepdims=True)
            ids = np.concatenate([ids, token], axis=1)
            if token.item() == model.generation_config.eos_token_id:
                break
        np.testing.assert_array_equal(ids, ref.sequences.numpy())
        generated = ids[0, prefix:].tolist()
        np.testing.assert_array_equal(generated, saved["onnx_tokens"])
        results.append({"name": name, "tokens": generated, "steps": scores})
        print(name, len(scores), "steps passed", flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps({"position_checks": positions, "cases": results}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
