"""Score published predictions offline, using only Python's standard library."""

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).parent
ENGINES = ("openocr", "rapidocr")


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        row = [i]
        for j, y in enumerate(b, start=1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {r["id"]: r for r in rows}
    if len(data) != len(rows) or not data:
        raise ValueError(f"Duplicate IDs or empty file: {path}")
    return data


def metrics(rows, name, repeats):
    pairs = [(r["text"], r[name]) for r in rows]
    chars = sum(len(a) for a, _ in pairs)
    edits = sum(distance(a, b) for a, b in pairs)
    ms = [float(r[f"{name}_ms_{i + 1}"]) for r in rows for i in range(repeats)]
    if any(not math.isfinite(t) or t <= 0 for t in ms):
        raise ValueError("Missing or invalid timing")
    return {
        "n": len(pairs),
        "exact": sum(a == b for a, b in pairs),
        "ignore_whitespace": sum(
            "".join(a.split()) == "".join(b.split()) for a, b in pairs
        ),
        "edits": edits,
        "characters": chars,
        "cer_pct": round(100 * edits / chars, 3),
        "median_ms": round(statistics.median(ms), 3),
    }


def summarize(directory, write=True):
    labels = read_csv(ROOT / "data/labels.csv")
    preds = read_csv(directory / "predictions.csv")
    if labels.keys() != preds.keys() or len(preds) != 180:
        raise ValueError("Expected every published crop exactly once")
    if any((preds[k].keys() & labels[k].keys()) != {"id"} for k in labels):
        raise ValueError("A prediction column would overwrite a label")
    rows = [labels[k] | preds[k] for k in labels]
    repeats = json.loads((directory / "environment.json").read_text())["repeats"]
    groups = {"all": rows}
    for key in ("category", "style", "font"):
        for value in sorted({r[key] for r in rows}):
            groups[value] = [r for r in rows if r[key] == value]
    result = {
        group: {e: metrics(sub, e, repeats) for e in ENGINES}
        for group, sub in groups.items()
    }
    result["symbols"] = {}
    for symbol in ["⌀", "±", ".", "×", "°", "μ", "−"]:
        subset = [r for r in rows if symbol in r["text"]]
        result["symbols"][symbol] = {
            "n": len(subset),
            **{
                e: sum(r[e].count(symbol) == r["text"].count(symbol) for r in subset)
                for e in ENGINES
            },
        }
    if write:
        (directory / "summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
    return result


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            summarize(
                Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results",
                write=False,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
