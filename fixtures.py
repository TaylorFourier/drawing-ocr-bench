"""Render the benchmark inputs from text, or read the published pixel fixtures."""

import csv
import hashlib
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

DATA = Path(__file__).parent / "data"
LABELS = {
    "dimension": [
        "125",
        "48",
        "3200",
        "16.5",
        "75.00",
        "0.75",
        "12.50",
        "100.2",
        "8.05",
        "2.500",
    ],
    "tolerance": [
        "±0.05",
        "±0.1",
        "±0.005",
        "25±0.2",
        "8.0±0.1",
        "50.00±0.02",
        "+0.10",
        "−0.08",
        "90°±1°",
        "12±0.5",
    ],
    "units": [
        "⌀8 mm",
        "⌀12.5",
        "⌀40",
        "⌀6 H7",
        "4×⌀5",
        "R3.5",
        "M8×1.25",
        "0.5 mm",
        "25 μm",
        "45°",
    ],
}
FONTS = ("DejaVuSans", "DejaVuSansMono")
# Font size (px), foreground gray. All backgrounds are white.
STYLES = {"regular": (32, 0), "small": (14, 0), "faint": (32, 175)}


def render(text, font, ink):
    left, top, right, bottom = font.getbbox(text)
    pad = max(2, round(font.size / 5))
    tile = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), 255)
    ImageDraw.Draw(tile).text((pad - left, pad - top), text, font=font, fill=ink)
    return tile


def generate(font_dir, out):
    from fontTools.ttLib import TTFont

    out.mkdir(exist_ok=True, parents=True)
    tiles = []
    for family in FONTS:
        path = font_dir / f"{family}.ttf"
        with TTFont(path) as face:
            chars = {ord(c) for group in LABELS.values() for s in group for c in s}
            missing = chars.difference(face.getBestCmap())
            if missing:
                raise ValueError(f"{path} lacks glyphs for {sorted(missing)}")
        print(f"{family}: {hashlib.sha256(path.read_bytes()).hexdigest()}")
        for group, strings in LABELS.items():
            for i, text in enumerate(strings, 1):
                for variant, (size, ink) in STYLES.items():
                    font = ImageFont.truetype(
                        path, size, layout_engine=ImageFont.Layout.BASIC
                    )
                    row = {
                        "id": f"{group}-{i:02d}-{family}-{variant}",
                        "category": group,
                        "font": family,
                        "style": variant,
                        "text": text,
                    }
                    tiles.append((row, render(text, font, ink)))

    # A single lossless atlas avoids platform-dependent text rasterization at inference.
    w = max(im.width for _, im in tiles) + 8
    h = max(im.height for _, im in tiles) + 8
    n = len(STYLES)
    sheet = Image.new("L", (w * n, h * (len(tiles) // n)), 255)
    rows = []
    for j, (row, tile) in enumerate(tiles):
        x, y = (j % n) * w + 4, (j // n) * h + 4
        sheet.paste(tile, (x, y))
        row.update(
            x=x,
            y=y,
            width=tile.width,
            height=tile.height,
            sha256=hashlib.sha256(tile.tobytes()).hexdigest(),
        )
        rows.append(row)
    sheet.save(out / "crops.png")
    with (out / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def samples(data=DATA):
    with (data / "labels.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 180 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected 180 distinct crop IDs")
    with Image.open(data / "crops.png") as sheet:
        for row in rows:
            x, y, w, h = (int(row[k]) for k in ("x", "y", "width", "height"))
            tile = sheet.crop((x, y, x + w, y + h))
            if hashlib.sha256(tile.tobytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Pixel mismatch for {row['id']}")
            yield row, tile


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fonts", type=Path, default=Path("/usr/share/fonts/truetype/dejavu")
    )
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    generate(args.fonts, args.out)
