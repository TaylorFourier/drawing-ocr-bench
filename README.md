# Drawing OCR benchmark

Can a recognizer distinguish `⌀8 mm` from `ø8 mm`, preserve the sign in `−0.08`, and keep both decimal points in `50.00±0.02`? This small CPU experiment compares [OpenOCRv2-CTC](https://huggingface.co/Yesianrohn/OpenOCRv2) with [RapidOCR](https://github.com/RapidAI/RapidOCR) running PP-OCRv6 Medium. It was built for [RapidOCR #805](https://github.com/RapidAI/RapidOCR/issues/805).

Two related experiments use the same sheet for [PaddleOCR-VL-1.5 vision features](PADDLE.md) and [end-to-end ONNX generation](SPLIT.md). The latter checks all 92 generated token IDs against PyTorch across nine inputs. The recognition scores below cover only the two line recognizers.

## Results

The models agreed on **which lines were exactly right** for 179 of 180 inputs. Both got 143 lines right and both missed 36. The one extra OpenOCRv2 match was a small monospace `25 μm` that PP-OCRv6 read as `25 m`.

| Original weights | Exact match | CER | Dimensions | Tolerances | Units and symbols | Median per crop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenOCRv2-CTC · PyTorch | 144/180 | 4.05% | 60/60 | 54/60 | 30/60 | 66.9 ms |
| PP-OCRv6 Medium · ONNX Runtime | 143/180 | 4.17% | 60/60 | 54/60 | 29/60 | 1,000.5 ms |

**The diameter sign was the main failure.** Neither recognizer preserved `⌀` (U+2300) in any of its 30 crops. Outputs included a missing sign, `ø`, `∅` and the digit zero. On all six renderings of `−0.08`, both returned `-0.08`, retaining a negative reading but changing the Unicode character. Both preserved the count of decimal points on all 120 lines that contained them.

**The CPU timing gap depended heavily on the ONNX weights.** In a [separate control run](results/control/summary.json) after zeroing 197,046 subnormal float32 initializers in a temporary copy, the PP-OCRv6 median was **88.1 ms**. OpenOCRv2, included again unchanged, measured 67.0 ms. Neither recognizer changed its decoded text on any of the 180 crops between runs. The two runs were sequential on a shared laptop, without a fixed CPU frequency. These timings apply only to the tested setup.

## What was measured

- **180 paired inputs** come from 30 distinct strings, each rendered six ways. Ten strings describe dimensions, ten contain tolerances or signed values, and ten cover units, diameter, threads and related notation. Each group contributes 60 crops.
- **Two fonts and three conditions** use DejaVu Sans and DejaVu Sans Mono. Regular text is black at 32 px, small text is black at 14 px and faint text is gray at 32 px (175 on 255). [The image sheet](data/crops.png) contains the original lossless pixels. [The manifest](data/labels.csv) records coordinates, exact labels and per-crop SHA-256 checksums.
- **Only recognition** runs on upright, tightly cropped synthetic lines. Both adapters receive the same BGR bytes. Each uses its own preprocessing and decoder. Detection, rotation classification, model loading and disk reads are excluded from timing.
- **Exact match** preserves whitespace, case and Unicode code points. We separately remove whitespace to show how much it matters. The character error rate (CER) is the sum of Levenshtein distances divided by the total number of reference characters. No substitutions are free, including similar-looking `⌀`, `ø`, `Ø` and `∅`.
- **Symbol counts** in [the summary](results/summary.json) count a hit when the predicted and reference counts of that symbol agree on lines containing it. This diagnostic ignores position. It is possible to pass it and still get the line wrong.
- **CPU protocol** uses an Intel Core i7-13650HX on Linux, a batch of one, one inference thread, ten warm-up calls per recognizer and three timed calls per input. Input order is shuffled with seed 805. The model that goes first alternates. The reported median pools 540 timed calls per recognizer. The run fails on a non-finite confidence or inconsistent repeated text.
- **Limits** include repeated renderings of the same 30 strings, few fonts, no scanned pages, no Chinese characters and no natural scene text. The speed comparison includes different runtimes, input shapes and decoding code. It cannot isolate architecture speed or establish end-to-end OCR quality.

## Inspect results without downloading models

Use Python 3.12 and run from the repository root. Both commands below need only the standard library.

```bash
python score.py
python explore.py
```

Open `report.html` locally for a Chinese-language viewer with the original crops, per-model predictions and filters for mistakes or disagreements. It contains the image data and does not contact a server. To compare individual rows programmatically, join [predictions.csv](results/predictions.csv) to [labels.csv](data/labels.csv) by `id`. Read both as UTF-8 text to keep signs and trailing zeros intact.

## Reproduce inference

The reference environment used Linux x86-64, CPython 3.12 and the CPU build of PyTorch. [Environment details](results/environment.json) are included. The reference run requests denormal flushing on the calling thread. Use a CPU and PyTorch build supporting `torch.set_flush_denormal`.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --torch-backend cpu 'torch==2.8.0'
uv pip install -r requirements.txt
python -m unittest -v
python models.py
python benchmark.py
python score.py rerun
python explore.py --results rerun --out rerun/report.html
```

[models.py](models.py) downloads only the files required for inference. It checks fixed SHA-256 digests before importing the [OpenOCRv2 recognition implementation](https://huggingface.co/Yesianrohn/OpenOCRv2/blob/e315659c76f611c02b1062e11cc95d4d71aab605/modeling_openocrv2_rec_ctc.py) and loading its safetensors file. The ONNX file is from [RapidAI's v3.10.0 model release](https://www.modelscope.cn/models/RapidAI/RapidOCR). Model files and third-party model code are excluded from this repository. The benchmark runs locally once those artifacts are present.

### Weight control

[RapidOCR #743](https://github.com/RapidAI/RapidOCR/issues/743) reports that very small nonzero weights can affect CPU latency. To test this on the same inputs, run the following in a fresh process with gradual underflow enabled.

```bash
python control.py
python score.py rerun/control
```

The control script verifies the original ONNX file and writes a temporary copy with subnormal float32 initializers set to zero. It checks the expected count, runs both recognizers again and discards the copy. The original model stays untouched. Compare [control predictions](results/control/predictions.csv) with the original by crop ID. Matching decoded strings alone cannot establish equal logits or equivalence on new data.

### Regenerate inputs

The published crops work without local fonts. To render them again, install DejaVu Sans and DejaVu Sans Mono and run `python fixtures.py --fonts /usr/share/fonts/truetype/dejavu --out rerun/data`. The renderer checks for missing glyphs. FreeType and font versions can change rasterization, so the published pixels are the reference for comparisons.

| Font file | SHA-256 used for rendering |
| --- | --- |
| DejaVuSans.ttf | `b4c632e3cdf9acc7f28758fb5a323c8524d7fc6660d46904d9b6cbe2809c419c` |
| DejaVuSansMono.ttf | `a54dca07c76d6289e717e75e0a58c0128f6d7269ef3faf76417c9d7d3bba37ab` |

## Provenance

The labels and fixtures are synthetic. They contain no private drawings or user documents. OpenAI Codex prepared the code, ran the experiments and summarized the results at the account owner's request.
