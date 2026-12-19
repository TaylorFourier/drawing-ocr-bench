# PaddleOCR-VL-1.5 from pixels to tokens

[Optimum ONNX PR #179](https://github.com/huggingface/optimum-onnx/pull/179) proposes a runnable example for [issue #126](https://github.com/huggingface/optimum-onnx/issues/126). The example exports a vision encoder with its projector and a separate language decoder. It uses the `export` API with two custom `OnnxConfig` classes. It does not register a new architecture in the Optimum CLI.

**All 92 greedy decoding steps matched PyTorch across nine inputs.** At each step the comparison covered the entire next-token logit vector and the chosen token. The largest absolute logit difference was 4.26 × 10⁻⁵. The largest relative L2 error per step was 3.38 × 10⁻⁶. Both runs used the same pinned weights, CPU float32 and a single unpadded still image at a time. These results measure whether the conversion preserved model behavior.

## What the model actually read

The first six inputs are single-line crops from the [measurement sheet](data/crops.png). Each sequence includes its final end-of-sequence token. Output text below uses the checkpoint's fast tokenizer and skips special tokens.

| Reference | Decoded by both paths | Patch grid (height × width) | Steps |
| --- | --- | ---: | ---: |
| `125` | `125` | 18 × 36 | 4 |
| `12.50` | `12.50` | 16 × 42 | 6 |
| `±0.05` | `\(\pm0.05\)` | 14 × 44 | 9 |
| `⌀8 mm` | `∅8 mm` | 14 × 46 | 6 |
| `50.00±0.02` | `50.00±0.02` | 10 × 58 | 11 |
| `25 μm` | `25 \(\mu\)m` | 16 × 38 | 8 |

The diameter sign changed to the empty set symbol in both paths. Two other lines used mathematical markup. This distinction matters when a measurement pipeline expects exact Unicode characters.

Three top-left windows of the sheet (336 × 336, 224 × 560, 560 × 224 pixels in height × width order) each reached the **16-token cap**. The results only establish agreement for their prefixes. The last two windows have the same number of patches but different spatial positions. They exercise the case where validating tensor shapes alone could miss an error.

[Raw results](split_results.json) contain source RGB checksums, grids, prompt lengths, token IDs from both paths and per-step errors. Relative L2 error divides the norm of the logit difference by the norm of the PyTorch vector.

## Reproduce

The [earlier vision-only experiment](PADDLE.md) uses Transformers 5.27.1. Use a **separate environment** here for the version supported by Optimum ONNX at the tested commit. Start from the root of this benchmark. These commands use Linux, Python 3.12 and CPU wheels.

```bash
python3.12 -m venv .venv-split
source .venv-split/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
git clone https://github.com/TaylorFourier/optimum-onnx.git rerun/optimum-onnx
git -C rerun/optimum-onnx checkout --detach 7694277c4afdedcce5bc7f61005cc64b6531dd30
python -m pip install 'rerun/optimum-onnx[onnxruntime]' optimum==2.2.0 transformers==4.57.6 huggingface-hub==0.36.2 onnx==1.24.0 onnxruntime==1.32.0 einops==0.8.2 sentencepiece==0.2.3 protobuf==7.37.1
export PYTHONPATH="$PWD/rerun/optimum-onnx"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python split_inputs.py
```

Review the [example](https://github.com/TaylorFourier/optimum-onnx/blob/7694277c4afdedcce5bc7f61005cc64b6531dd30/examples/paddleocr_vl.py) and [pinned model code](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5/tree/c58f4eb0888f3eef2be7a5e9b093476b27f4af51) before opting in. Both commands below execute checkpoint Python code locally. The checkpoint is about 1.92 GB. The two generated ONNX graphs together take another 3.62 GB on disk. They are excluded from Git.

```bash
python rerun/optimum-onnx/examples/paddleocr_vl.py --trust-remote-code --output rerun/graphs rerun/split-inputs/*.png
python split_validate.py --trust-remote-code --graphs rerun/graphs
```

The example exports once and checks token IDs and logits against greedy generation. The [companion check](split_validate.py) reuses the graphs, compares the new outputs to the published token sequences and writes fresh measurements under `rerun/`. The logit check uses absolute and relative tolerances of 10⁻⁴. It rejects non-finite values.

The companion check also exports the decoder's position calculation alone and compares it to `get_rope_index` for nine grids, three prefix lengths and four suffix lengths. All 108 integer arrays agreed exactly. During full export the checkpoint emits tracer warnings for its single-image attention branch and the three rotary axes. Both are fixed by the input contract.

## Scope

This experiment covers a single image per call, no padding, no KV cache, and a short greedy decode. It leaves batching, browser runtimes, PP-Chart2Table, long output quality and speed comparisons untested. The first-stage multi-image checks use a separate implementation. OpenAI Codex implemented and ran these experiments at the account owner's request.
