# Transfer Credit Evaluator

Talgat Mendekov (solo project) · AI: Principles and Techniques · Master of Data Science, Ala-Too International University · Autumn 2026

Proposal: [`docs/proposal.pdf`](docs/proposal.pdf)

## Summary

**Problem statement.** The Registration Office at Ala-Too needs to decide which courses taken at other universities count for Ala-Too credit, and today staff compare syllabi, hours and grades by hand, in English, Russian and other languages.

I will build a web application in three steps. A pretrained language model will read an external syllabus and the student’s grade, and extract the facts with topics translated to English. A matcher I will train will rank the Ala-Too courses by the probability of equivalence. The transfer policy, written as logic rules, will then decide between full credit, elective credit, no credit and “needs review”, citing each clause. It will count as working if the right course is ranked first in at least 90% of cases, and decisions agree with the Registration Office’s past decisions at least 85% of the time, 10 points above a language model deciding alone.

## Status

Proposal stage (4 December 2026). The code in this repository is an early AI-assisted draft that runs on synthetic data only; I will review, rebuild and test each component in Weeks 8–12 (see Section 10 of the proposal). The planned interface is a React front end with a FastAPI back end; `app.py` is a temporary Streamlit draft.

## Pipeline

```
syllabus ─► [LLM extractor] ─► JSON record ─► staff check/edit ─► [matcher: 4 features + logistic regression] ─► top-3 Ala-Too courses ─► [policy rules, forward chaining] ─► decision + clauses
             pretrained                                            to be trained and evaluated                                        to be written by hand
```

Baselines: **A** raw-text TF-IDF match (Pardos et al., 2019) · **B** the LLM decides alone from catalogue, policy and syllabus.

## Run the draft

```bash
pip install -r requirements.txt
python scripts/make_synthetic.py --n 240      # synthetic cases + gold labels (train/dev/test = 144/48/48)
python scripts/train_matcher.py               # fit the matcher on the train split
python -m pytest -q
python scripts/evaluate.py --split test --systems oracle,simple,tfidf
export ANTHROPIC_API_KEY=...                  # enables the LLM extractor and baseline B
python scripts/evaluate.py --split test --systems llm,llm_only
streamlit run app.py
```

`tc/catalog.yaml` and `tc/policy.yaml` hold **placeholder** courses and thresholds until the official catalogue (Registration Office) and transfer regulation (Quality Department) arrive in Week 8. Real transfer decisions are never committed to this repository.
