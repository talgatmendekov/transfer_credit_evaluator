"""Technique 2 (built and evaluated by us): which Ala-Too course does this external course match?

Features per (external course, Ala-Too course) pair, from the extracted topics -> logistic
regression trained on labelled pairs -> calibrated probability of equivalence. Ranking all
catalogue courses by that probability gives the top suggestions.

Baseline A (`baseline_tfidf`): one TF-IDF cosine between the raw syllabus text and each
catalogue entry, as in content-based articulation work (Pardos et al., 2019).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .schema import ExternalCourse

ROOT = Path(__file__).parent
CATALOG = yaml.safe_load((ROOT / "catalog.yaml").read_text(encoding="utf-8"))["courses"]
MODEL_PATH = ROOT / "matcher_model.json"
FEATURES = ["topic_coverage", "mean_best_sim", "title_sim", "level_gap"]
TOPIC_THRESHOLD = 0.5

_corpus = [t for c in CATALOG for t in c["topics"]] + [c["title"] for c in CATALOG]
_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True).fit(_corpus)


def _sim(a: list[str], b: list[str]) -> np.ndarray:
    if not a or not b:
        return np.zeros((len(a), len(b)))
    A, B = _vec.transform(a), _vec.transform(b)
    return (A @ B.T).toarray()


def features(ext: ExternalCourse, ours: dict) -> dict:
    S = _sim(ours["topics"], ext.topics)                 # our topics x their topics
    best = S.max(axis=1) if S.size else np.zeros(len(ours["topics"]))
    title = _sim([ext.title or ""], [ours["title"]])[0, 0] if ext.title else 0.0
    gap = abs((ext.year_level or ours["year"]) - ours["year"])
    return {"topic_coverage": float((best >= TOPIC_THRESHOLD).mean()),
            "mean_best_sim": float(best.mean()),
            "title_sim": float(title),
            "level_gap": float(gap)}


@dataclass
class Match:
    code: str
    title: str
    probability: float
    feats: dict
    ours: dict


class Matcher:
    def __init__(self, coef=None, intercept=0.0):
        self.coef = np.array(coef) if coef is not None else None
        self.intercept = intercept

    # -- training ---------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "Matcher":
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X, y)
        self.coef, self.intercept = lr.coef_[0], float(lr.intercept_[0])
        return self

    def save(self, path: Path = MODEL_PATH):
        path.write_text(json.dumps({"features": FEATURES, "coef": self.coef.tolist(),
                                    "intercept": self.intercept}, indent=1))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "Matcher":
        d = json.loads(path.read_text())
        return cls(d["coef"], d["intercept"])

    # -- inference --------------------------------------------------------------
    def proba(self, f: dict) -> float:
        z = float(np.dot(self.coef, [f[k] for k in FEATURES]) + self.intercept)
        return 1 / (1 + np.exp(-z))

    def rank(self, ext: ExternalCourse, k: int = 3) -> list[Match]:
        out = []
        for c in CATALOG:
            f = features(ext, c)
            out.append(Match(c["code"], c["title"], round(float(self.proba(f)), 3), f, c))
        return sorted(out, key=lambda m: -m.probability)[:k]


# ---------------------------------------------------------------- baseline A
_word = TfidfVectorizer(lowercase=True, stop_words="english")
_docs = [c["title"] + ". " + ", ".join(c["topics"]) for c in CATALOG]
_word.fit(_docs)
_docmat = _word.transform(_docs)


def baseline_tfidf(raw_text: str) -> tuple[str, float]:
    """Return (best Ala-Too code, cosine) from raw text — no extraction, no learning."""
    v = _word.transform([raw_text])
    sims = (v @ _docmat.T).toarray()[0]
    i = int(sims.argmax())
    return CATALOG[i]["code"], float(sims[i])
