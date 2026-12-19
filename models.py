"""Fetch pinned public recognition assets. Verify every byte before loading code."""

import hashlib
import importlib.util
import shutil
import urllib.request
from pathlib import Path

REVISION = "e315659c76f611c02b1062e11cc95d4d71aab605"
OPEN = f"https://huggingface.co/Yesianrohn/OpenOCRv2/resolve/{REVISION}"
PP = "PP-OCRv6_rec_medium.onnx"
PP_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/"
HASHES = {
    PP: "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b",
    "open/modeling_openocrv2_rec_ctc.py": "46f60ad2ca0813c50cedc47466bf1d3f0e5aa27b16adf9f6c90b02e98e1af542",
    "open/rec_ctc/config.json": "e74fda3c8a98ff632346cd9edda1cf494147bf757d3eff0fc2b227c987a2f8a0",
    "open/rec_ctc/model.safetensors": "6fc673c155236dcd019e93569ad42a09eebca6f657296afd8d4e61f5a925d2aa",
}


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def prepare(directory, download=False):
    for key, digest in HASHES.items():
        path = directory / key
        if download and not path.exists():
            url = PP_URL + PP if key == PP else f"{OPEN}/{key.removeprefix('open/')}"
            print(f"Fetching {key}", flush=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".part")
            with (
                urllib.request.urlopen(url, timeout=90) as response,
                tmp.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
            verify(tmp, digest)
            tmp.replace(path)
        verify(path, digest)


def load(directory, control_path=None):
    from rapidocr import ModelType, RapidOCR

    prepare(directory)
    # Only the pinned recognizer module is imported. Do not load an unpinned Hub revision.
    path = directory / "open/modeling_openocrv2_rec_ctc.py"
    spec = importlib.util.spec_from_file_location("openocr_ctc_pinned", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recognizer = (
        module.OpenOCRv2RecCTCModel.from_pretrained(
            directory / "open/rec_ctc", local_files_only=True, use_safetensors=True
        )
        .cpu()
        .eval()
    )

    rapid = RapidOCR(
        params={
            "Rec.model_path": str(
                control_path if control_path is not None else directory / PP
            ),
            "Rec.model_type": ModelType.MEDIUM,
            "Rec.rec_batch_num": 1,
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )

    def run_pp(crop):
        result = rapid.recognize_txt([crop])
        return result.txts[0], float(result.scores[0])

    def run_open(crop):
        return recognizer.recognize([crop], batch_size=1, micro_batch_size=1)[0]

    return {"openocr": run_open, "rapidocr": run_pp}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    prepare(args.models, download=True)
