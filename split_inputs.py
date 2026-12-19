"""Prepare the nine images used to validate the split PaddleOCR-VL-1.5 export."""

import argparse
import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
LINES = (
    "dimension-01-DejaVuSans-regular",
    "dimension-07-DejaVuSans-regular",
    "tolerance-01-DejaVuSans-regular",
    "units-01-DejaVuSans-regular",
    "tolerance-06-DejaVuSansMono-regular",
    "units-09-DejaVuSansMono-small",
)


def samples():
    with (ROOT / "data/labels.csv").open(encoding="utf-8", newline="") as stream:
        labels = {r["id"]: r for r in csv.DictReader(stream)}
    with Image.open(ROOT / "data/crops.png") as sheet:
        rgb = sheet.convert("RGB")
    for name in LINES:
        label = labels[name]
        x, y, w, h = (int(label[k]) for k in ("x", "y", "width", "height"))
        yield name, rgb.crop((x, y, x + w, y + h)), label["text"]
    for h, w in ((336, 336), (224, 560), (560, 224)):
        yield f"window-{h}x{w}", rgb.crop((0, 0, w, h)), None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "rerun/split-inputs")
    dest = parser.parse_args().out
    dest.mkdir(exist_ok=True, parents=True)
    for name, image, _ in samples():
        image.save(dest / (name + ".png"))
        print(name, image.size)
