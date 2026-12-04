"""Evaluate matching and credit decisions.

    python scripts/evaluate.py --split test --systems oracle,simple,tfidf
    python scripts/evaluate.py --split test --systems llm,llm_only     # needs ANTHROPIC_API_KEY

Systems
  oracle   : gold record      -> matcher -> rules   (our pipeline with perfect extraction)
  simple   : template parser  -> matcher -> rules   (our pipeline without the LLM)
  llm      : LLM extractor    -> matcher -> rules   (OUR SYSTEM)
  tfidf    : raw-text TF-IDF match (BASELINE A) -> same rules, cosine in place of probability
  llm_only : LLM reads catalogue + policy + syllabus and decides alone (BASELINE B)
Metrics
  top1_match   : top-ranked Ala-Too course is the right one (cases that have one)
  recall_at_3  : the right course is among the top 3 shown to staff
  equiv_P/R/F1 : "equivalent" detection (full-credit candidates) over all cases
  decision_acc : full / elective / none matches gold; 'review' counts as not correct
  review_rate  : share sent to the Registrar as 'review'
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tc.extract import extract_llm, extract_simple, judge_llm_only  # noqa: E402
from tc.matcher import CATALOG, Match, Matcher, baseline_tfidf, features  # noqa: E402
from tc.rules import decide  # noqa: E402
from tc.schema import ExternalCourse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TFIDF_FULL = 0.30   # cosine threshold standing in for probability (tuned on dev split)


def run(sysname: str, text: str, gold: dict, matcher: Matcher):
    if sysname == "llm_only":
        v = judge_llm_only(text, (ROOT / "tc/catalog.yaml").read_text(), (ROOT / "tc/policy.yaml").read_text())
        return v.get("matched_code"), v.get("decision"), None
    if sysname == "tfidf":
        code, cos = baseline_tfidf(text)
        ext = extract_simple(text)               # grade/year/ECTS for the rules, where readable
        ours = next(c for c in CATALOG if c["code"] == code)
        prob = min(1.0, cos / TFIDF_FULL * 0.75)  # cos >= threshold  <=>  prob >= 0.75
        cov = 1.0 if cos >= TFIDF_FULL else 0.0 if cos < TFIDF_FULL / 2 else 0.5
        ext.topics = ext.topics or ["_"]
        m = Match(code, ours["title"], prob, features(ext, ours) | {"topic_coverage": cov}, ours)
        d, *_ = decide(ext, m, this_year=2026)
        return code, d, prob
    ext = {"oracle": lambda: ExternalCourse.from_dict(gold["record"]),
           "simple": lambda: extract_simple(text),
           "llm": lambda: extract_llm(text)}[sysname]()
    top = matcher.rank(ext, k=1)[0]
    d, *_ = decide(ext, top, this_year=2026)
    return top.code, d, top.probability


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--split", default="test")
    ap.add_argument("--systems", default="oracle,simple,tfidf")
    a = ap.parse_args()
    d = Path(a.data)
    idx = [r for r in json.loads((d / "index.json").read_text()) if a.split == "all" or r["split"] == a.split]
    matcher = Matcher.load()
    res = {}
    for s in a.systems.split(","):
        top1 = top3 = n_t = tp = fp = fn = correct = review = 0
        by_layout: dict[str, list] = {}
        conf = Counter()
        for r in idx:
            gold = json.loads((d / f"{r['id']}.gold.json").read_text(encoding="utf-8"))
            text = (d / f"{r['id']}.txt").read_text(encoding="utf-8")
            code, dec, _ = run(s, text, gold, matcher)
            if gold["target"]:
                n_t += 1
                top1 += code == gold["target"]
                if s in ("oracle", "simple", "llm"):
                    ext = (ExternalCourse.from_dict(gold["record"]) if s == "oracle" else
                           extract_simple(text) if s == "simple" else None)
                    top3 += ext is not None and gold["target"] in [m.code for m in matcher.rank(ext, 3)]
            pred_eq, gold_eq = dec == "full", gold["gold_decision"] == "full"
            tp += pred_eq and gold_eq
            fp += pred_eq and not gold_eq
            fn += gold_eq and not pred_eq
            ok = dec == gold["gold_decision"]
            correct += ok
            review += dec == "review"
            conf[(gold["gold_decision"], dec)] += 1
            by_layout.setdefault(r["layout"], []).append(ok)
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        res[s] = {"n": len(idx), "top1_match": round(top1 / n_t, 3) if n_t else None,
                  "recall_at_3": round(top3 / n_t, 3) if n_t and s in ("oracle", "simple") else None,
                  "equiv_P": round(P, 3), "equiv_R": round(R, 3),
                  "equiv_F1": round(2 * P * R / (P + R), 3) if P + R else 0.0,
                  "decision_acc": round(correct / len(idx), 3), "review_rate": round(review / len(idx), 3),
                  "decision_acc_by_layout": {k: f"{sum(v)}/{len(v)}" for k, v in by_layout.items()},
                  "confusion(gold->pred)": {f"{g}->{p}": n for (g, p), n in sorted(conf.items())}}
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
