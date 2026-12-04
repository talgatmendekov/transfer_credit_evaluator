"""Train the matcher (logistic regression over pair features) on the TRAIN split.

Training input is the gold record (English topics), i.e. what a correct extractor returns.
Label = 1 for (case, its target Ala-Too course) when the case is a true equivalent, else 0.

    python scripts/train_matcher.py --data data/synthetic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tc.matcher import CATALOG, FEATURES, Matcher, features  # noqa: E402
from tc.schema import ExternalCourse  # noqa: E402


def pairs(d: Path, split: str):
    X, y = [], []
    for r in json.loads((d / "index.json").read_text()):
        if r["split"] != split:
            continue
        g = json.loads((d / f"{r['id']}.gold.json").read_text(encoding="utf-8"))
        ext = ExternalCourse.from_dict(g["record"])
        for c in CATALOG:
            f = features(ext, c)
            X.append([f[k] for k in FEATURES])
            y.append(int(g["kind"] == "equivalent" and c["code"] == g["target"]))
    return np.array(X), np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    a = ap.parse_args()
    X, y = pairs(Path(a.data), "train")
    m = Matcher().fit(X, y)
    m.save()
    print(f"trained on {len(y)} pairs ({y.sum()} positive)")
    print("coefficients:", dict(zip(FEATURES, np.round(m.coef, 2))), "intercept", round(m.intercept, 2))


if __name__ == "__main__":
    main()
