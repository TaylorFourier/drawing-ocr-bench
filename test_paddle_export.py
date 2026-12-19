"""Offline, deterministic ONNX checks. No checkpoint download is needed."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from onnxruntime.capi.onnxruntime_pybind11_state import (
    Fail,
    InvalidArgument,
    RuntimeException,
)

import paddle_export as pe


def tiny_model():
    torch.manual_seed(1)
    config = pe.PaddleOCRVLConfig(
        vision_config={
            "num_hidden_layers": 2,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "intermediate_size": 48,
            "image_size": 56,
            "patch_size": 14,
        },
        text_config={"hidden_size": 20},
    )
    config.vision_config._attn_implementation = "eager"
    return pe.PaddleOCRVisionModel(config.vision_config).eval(), pe.PaddleOCRProjector(
        config
    ).eval()


def inputs(*shapes):
    count = sum(h * w for h, w in shapes)
    return torch.randn(count, 3, 14, 14), torch.tensor([[1, h, w] for h, w in shapes])


class ExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.set_num_threads(2)
        cls.vision, cls.projector = tiny_model()
        with tempfile.TemporaryDirectory() as folder:
            cls.session = pe.export(
                pe.PackedVision(cls.vision, cls.projector),
                inputs((4, 6)),
                Path(folder) / "tiny.onnx",
            )

    @torch.no_grad()
    def test_changed_count_aspect_and_batch(self):
        for shapes in [
            ((4, 6),),
            ((6, 4),),
            ((6, 8),),
            ((2, 2),),
            ((2, 6), (6, 2)),
            ((6, 2), (4, 4), (2, 8)),
        ]:
            with self.subTest(shapes=shapes):
                x, grid = inputs(*shapes)
                actual = pe.run_ort(self.session, x, grid)
                expected = pe.reference(self.vision, self.projector, x, grid)
                for ref, result in zip(expected, actual, strict=True):
                    np.testing.assert_allclose(
                        result, ref.numpy(), atol=1e-5, rtol=1e-5
                    )

    def test_other_image_cannot_change_first_image(self):
        x, grid = inputs((4, 6), (6, 2))
        original = pe.run_ort(self.session, x, grid)
        x[24:] = 100
        changed = pe.run_ort(self.session, x, grid)
        for a, b, cut in zip(original, changed, (24, 6), strict=True):
            np.testing.assert_array_equal(a[:cut], b[:cut])
            self.assertFalse(np.array_equal(a[cut:], b[cut:]))

    def test_bad_grid(self):
        x, grid = inputs((4, 6))
        for invalid in (
            grid.float(),
            grid[:0],
            grid[:, 1:],
            torch.tensor([[2, 2, 6]]),
            torch.tensor([[1, 3, 8]]),
            torch.tensor([[1, 4, 4]]),
            torch.tensor([[1, -4, -6]]),
        ):
            with self.subTest(grid=invalid), self.assertRaises(ValueError):
                pe.run_ort(self.session, x, invalid)
        for invalid in (x.half(), x[:, :1], x[:, :, :, :10]):
            with self.assertRaises(ValueError):
                pe.run_ort(self.session, invalid, grid)

    def test_metrics_fail_closed(self):
        expected = torch.ones((4, 6))
        for invalid in (np.ones((4, 5)), np.full((4, 6), np.nan), np.zeros((4, 6))):
            with self.assertRaises(AssertionError):
                pe.metrics(expected, invalid)


class NativeTrace(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vision, self.projector = tiny_model()

    def forward(self, pixels, grid):
        return pe.reference(self.vision, self.projector, pixels, grid)


@torch.no_grad()
def diagnose_native_trace():
    """Demonstrate what happens if only dynamic_axes is added to the native path."""
    torch.set_num_threads(2)
    native = NativeTrace().eval()
    with tempfile.TemporaryDirectory() as tmp:
        sample = inputs((4, 6))
        session = pe.export(native, sample, Path(tmp) / "direct.onnx")
        for x, grid in (sample, inputs((6, 4)), inputs((6, 8)), inputs((2, 6), (6, 2))):
            expected = native(x, grid)
            try:
                actual = pe.run_ort(session, x, grid)
            except (Fail, InvalidArgument, RuntimeException) as error:
                print(
                    grid.tolist(),
                    type(error).__name__,
                    str(error).split("Status Message")[0],
                )
                continue
            print(
                grid.tolist(),
                "maximum absolute errors",
                [
                    float(np.abs(a.numpy() - b).max())
                    for a, b in zip(expected, actual, strict=True)
                ],
            )


if __name__ == "__main__":
    diagnose_native_trace()
