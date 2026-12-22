"""Shared paths, data loading and statistics."""
import csv
import json
import math
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IGAKUQA = Path(os.environ.get("IGAKUQA_DIR", ROOT / "IgakuQA"))
PREPARED = ROOT / "prepared" / "116.jsonl"
SECTIONS = "ABCDEF"


def item_key(problem_id):
    """Sort 116A2 before 116A10."""
    return problem_id[3], int(problem_id[4:])


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_igakuqa():
    """Questions and metadata of the 116th examination, exactly as distributed."""
    questions, metadata = {}, {}
    for s in SECTIONS:
        source = IGAKUQA / "data" / "2022" / f"116-{s}.jsonl"
        if not source.exists():
            raise SystemExit(f"{source} not found. Clone https://github.com/jungokasai/IgakuQA "
                             "and set IGAKUQA_DIR to its location (see README).")
        questions.update({r["problem_id"]: r for r in read_jsonl(source)})
        metadata.update({r["problem_id"]: r for r in read_jsonl(source.with_name(f"116-{s}_metadata.jsonl"))})
    return questions, metadata


def round_half_up(x, digits):
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)).replace("-", "\u2212")


def r4(x):
    """Rounding for results/analysis.json only. Tables are rounded once, from unrounded values."""
    return round(float(x), 4)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * max(0, centre - half), 100 * min(1, centre + half)


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    observed = np.mean(a == b)
    pa, pb = a.mean(), b.mean()
    expected = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
