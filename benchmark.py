"""Run both CPU recognition pipelines on the same frozen crops."""

import argparse
import csv
import json
import math
import os
import platform
import random
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

from fixtures import samples
from models import REVISION, load
from score import summarize


def run(directory, out, repeats, control_path=None):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    import cv2
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    # Apply the same CPU floating point mode to both runtimes on the calling thread.
    if not torch.set_flush_denormal(True):
        raise RuntimeError("This CPU does not support flush-to-zero")
    engines = load(directory, control_path)
    cases = [
        (r, np.asarray(im.convert("RGB"))[:, :, ::-1].copy()) for r, im in samples()
    ]
    rng = random.Random(805)
    rng.shuffle(cases)
    for fn in engines.values():
        for _, crop in cases[:10]:
            fn(crop)

    rows = []
    for j, (row, crop) in enumerate(cases):
        order = list(engines)
        item = {"id": row["id"]}
        for rep in range(repeats):
            for name in order[::-1] if (rep + j) % 2 else order:
                start = perf_counter_ns()
                text, confidence = engines[name](crop)
                elapsed_ms = (perf_counter_ns() - start) / 1e6
                if not math.isfinite(confidence):
                    raise RuntimeError(
                        f"{row['id']}: {name} returned non-finite confidence"
                    )
                if rep and item[name] != text:
                    raise RuntimeError(f"Inconsistent text for {row['id']} with {name}")
                item[name] = text
                item[f"{name}_ms_{rep + 1}"] = round(elapsed_ms, 5)
        rows.append(item)
        if (j + 1) % 30 == 0:
            print(f"{j + 1}/{len(cases)} pairs", flush=True)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda x: x["id"]))
    packages = (
        "torch",
        "transformers",
        "rapidocr",
        "onnxruntime",
        "pillow",
        "numpy",
        "opencv-python-headless",
        "safetensors",
    )
    info = {
        "python": platform.python_version(),
        "system": platform.system(),
        "arch": platform.machine(),
        "packages": {key: version(key) for key in packages},
        "openocr_revision": REVISION,
        "threads": 1,
        "warmups_per_engine": 10,
        "batch_size": 1,
        "repeats": repeats,
        "shuffle_seed": 805,
        "flush_denormal": True,
        "pp_weights": "subnormal initializers zeroed"
        if control_path is not None
        else "original",
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    summarize(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("rerun"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run(args.models, args.out, args.repeats)
