"""Streamlit front end:  streamlit run app.py"""
from __future__ import annotations

import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from tc.extract import extract_llm, extract_simple, pdf_to_text
from tc.matcher import Matcher
from tc.rules import decide, explain
from tc.schema import ExternalCourse

st.set_page_config(page_title="Transfer Credit Evaluator", page_icon="🔁", layout="wide")
SAMPLES = Path(__file__).parent / "data" / "synthetic"
MATCHER = Matcher.load()
try:
    if "ANTHROPIC_API_KEY" in st.secrets:
        os.environ["ANTHROPIC_API_KEY"] = st.secrets["ANTHROPIC_API_KEY"]
except Exception:
    pass
HAS_LLM = bool(os.environ.get("ANTHROPIC_API_KEY"))

st.title("🔁 Transfer Credit Evaluator")
st.caption("Syllabus + transcript line from another university → facts extracted → matched to Ala-Too courses → "
           "transfer policy decides, citing each clause. Policy thresholds are placeholders until confirmed by the Registrar.")

# ------------------------------------------------------------------ 1. input
st.header("1 · External course")
a, b = st.columns([2, 1])
with a:
    up = st.file_uploader("Syllabus and transcript line (PDF or text)", type=["pdf", "txt"])
with b:
    opts = ["—"] + sorted(p.stem for p in SAMPLES.glob("tc_*.txt"))
    qs = st.query_params.get("sample")
    sample = st.selectbox("…or a synthetic sample", opts, index=opts.index(qs) if qs in opts else 0)
text = ""
if up is not None:
    text = pdf_to_text(up.read()) if up.name.lower().endswith(".pdf") else up.read().decode("utf-8")
elif sample != "—":
    text = (SAMPLES / f"{sample}.txt").read_text(encoding="utf-8")
if text:
    with st.expander("Document text"):
        st.text(text)
method = st.radio("Extractor", ["LLM (structured output)", "Template parser (fallback)"], horizontal=True,
                  index=0 if HAS_LLM else 1, disabled=not text)
if not HAS_LLM:
    st.info("No ANTHROPIC_API_KEY set: only the English-template parser is available.")
if text and st.button("Extract facts", type="primary"):
    with st.spinner("Extracting…"):
        st.session_state.ext = extract_llm(text) if method.startswith("LLM") and HAS_LLM else extract_simple(text)

# ------------------------------------------------------------------ 2. check facts
if "ext" in st.session_state:
    ext: ExternalCourse = st.session_state.ext
    st.header("2 · Check the extracted facts")
    c1, c2 = st.columns([1, 1])
    with c1:
        ext.university = st.text_input("University", ext.university or "")
        ext.title = st.text_input("Course title (English)", ext.title or "")
        n = st.columns(3)
        ext.ects = n[0].number_input("ECTS", 0.0, 30.0, float(ext.ects or 0), 0.5) or None
        ext.year_level = int(n[1].number_input("Year of study", 0, 6, int(ext.year_level or 0))) or None
        ext.year_taken = int(n[2].number_input("Year completed", 0, 2100, int(ext.year_taken or 0))) or None
        ext.grade = st.text_input("Grade as printed", ext.grade or "") or None
    with c2:
        df = st.data_editor(pd.DataFrame({"topic": ext.topics}), num_rows="dynamic", width="stretch", height=330)
        ext.topics = [t.strip().lower() for t in df["topic"].dropna() if str(t).strip()]

    # -------------------------------------------------------------- 3. match + decide
    st.header("3 · Best matches and decision")
    matches = MATCHER.rank(ext, k=3)
    st.dataframe(pd.DataFrame([{"Ala-Too course": f"{m.code} — {m.title}", "match probability": m.probability,
                                "topic coverage": round(m.feats["topic_coverage"], 2),
                                "title similarity": round(m.feats["title_sim"], 2)} for m in matches]),
                 width="stretch", hide_index=True)
    pick = st.radio("Evaluate against", [f"{m.code} — {m.title}" for m in matches], horizontal=True)
    m = next(x for x in matches if pick.startswith(x.code))
    decision, facts, proofs = decide(ext, m)
    label = {"full": f"FULL CREDIT for {m.code} {m.title}", "elective": "ELECTIVE CREDIT (not as the matched course)",
             "none": "NO CREDIT", "review": "NEEDS REGISTRAR REVIEW (missing facts)"}[decision]
    {"full": st.success, "elective": st.info, "none": st.error, "review": st.warning}[decision](f"**{label}**")
    l, r = st.columns(2)
    for col, goal in zip([l, r], ["full_credit", "elective_credit"]):
        with col:
            st.markdown(f"**{goal.replace('_', ' ').capitalize()}**")
            lines = explain(goal, proofs)
            md = [("&emsp;" * ((len(x) - len(x.lstrip(" "))) // 3)) + html.escape(x.strip()) for x in lines]
            st.markdown("<div style='font-size:0.85rem;line-height:1.5'>" + "<br>".join(md) + "</div>", unsafe_allow_html=True)
