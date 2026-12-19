# Dynamic ONNX image features for PaddleOCR-VL-1.5

This experiment uses the [published measurement sheet](data/crops.png) to test a question from [Optimum ONNX #126](https://github.com/huggingface/optimum-onnx/issues/126). Can a single graph handle a change in resolution, aspect ratio and the number of images? The [exporter](paddle_export.py) covers the vision encoder and multimodal projector of [PaddleOCR-VL-1.5](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5/tree/c58f4eb0888f3eef2be7a5e9b093476b27f4af51).

## Reproducing a shape failure

The diagnostic in [test_paddle_export.py](test_paddle_export.py) traces the native Transformers path with PyTorch 2.8, `dynamo=False`, opset 18 and dynamic axes. A small two-layer model with random parameters makes the issue reproducible offline. Each grid dimension below counts 14 × 14 patches.

| Grid supplied to the same session | Result of direct tracing |
| --- | --- |
| 4 × 6, the example shape | Encoder maximum absolute error of 2.62 × 10⁻⁶ |
| 6 × 4, same patch count | Runs, but encoder maximum absolute error rises to 3.59 × 10⁻⁴ |
| 6 × 8 | ONNX Runtime fails on a multiplication in the first attention layer |
| Two images of 2 × 6 and 6 × 2 | A split in the projector still expects a single grid row |

The tracer warns when the native path converts tensor data to Python lists for positions, attention lengths and projection. Declaring an axis dynamic does not update those constants. The experiment instead calculates image membership and local row and column indices in the graph. An attention mask separates images. The projector gathers each 2 × 2 neighborhood using the width of its own image. One regression test changes all patches of the second image and checks both outputs for the first image bit for bit.

## Checkpoint experiment

The same 27-layer vision tower and projector ran on four individual crops and two packed batches. The graph was exported once using the first square crop. The maximum relative L2 error was 1.68e-06 for the encoder and 2.97e-06 for the projector. The largest absolute differences over individual elements were 0.00298 and 7.44e-05, respectively.

| Input sizes in pixels (height × width) | Encoder rows | Projected rows | Encoder relative L2 | Projector relative L2 |
| --- | ---: | ---: | ---: | ---: |
| 336 × 336 | 576 | 144 | 1.39e-06 | 2e-06 |
| 224 × 560 | 640 | 160 | 1.4e-06 | 1.98e-06 |
| 560 × 224 | 640 | 160 | 8.74e-07 | 1.45e-06 |
| 392 × 392 | 784 | 196 | 1.68e-06 | 2.97e-06 |
| 224 × 560 + 560 × 224 | 1280 | 320 | 1.33e-06 | 1.98e-06 |
| 560 × 224 + 336 × 336 + 224 × 560 | 1856 | 464 | 1.4e-06 | 2.03e-06 |

The [recorded values](paddle_results.json) compare both outputs with native Transformers in float32 using the same checkpoint. Each case uses the same CPU session. We require the correct shapes, finite outputs and a relative L2 error of at most 10⁻⁴ for each output. This metric divides the L2 norm of the difference by the norm of the reference, with a floor of 10⁻¹². Absolute maxima and RMS errors are also included.

## Run locally

Use the [repository environment](README.md#reproduce-inference) with the pinned CPU version of PyTorch. The first two commands run offline. The second intentionally exercises the failing direct trace, so warnings and two ONNX Runtime errors are expected.

```bash
python -m unittest -v test_paddle_export
python test_paddle_export.py
python paddle_export.py
```

The third command downloads the pinned configuration and 1.92 GB safetensors file, checks both SHA-256 digests and loads only the matching vision and projector parameters. It uses the installed Transformers implementation. It writes `rerun/paddle/vision.onnx` and `rerun/paddle/results.json`. Allow room for the checkpoint, graph and temporary in-memory copies during export.

The two graph inputs follow the processor's row-major layout. Pass normalized float32 `pixel_values` of shape `[patches, 3, 14, 14]` and int64 `image_grid_thw` of shape `[images, 3]`. Each still image needs a grid row `[1, height, width]` with positive even dimensions. Use `run_ort` for host-side validation. The test uses fixed windows from the contact sheet with resizing disabled and RGB channels normalized with mean and standard deviation 0.5. Output rows are concatenated in image order.

## Limits

- Dense attention scales quadratically with the **total** patch count. Treat this as a correctness experiment for small batches. No timing claim is made.
- The comparison stops before text generation. It does not measure OCR accuracy or cover video, PP-Chart2Table, browser execution or the language decoder.
- This is a standalone PyTorch export using Transformers 5.27.1, including a version-specific interpolation helper. [Optimum ONNX at 46533fb](https://github.com/huggingface/optimum-onnx/blob/46533fb66570021f52a39d77112b703762fdaada/pyproject.toml) pins Transformers below 4.58. Integration needs a compatible dependency plan.
- OpenAI Codex wrote the code, ran these checks and prepared this note at the account owner's request.
