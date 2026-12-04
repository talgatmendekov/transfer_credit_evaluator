"""Technique 1: syllabus + transcript line -> ExternalCourse.

* extract_llm     — pretrained LLM with a JSON schema (main extractor; translates RU -> EN).
* extract_simple  — fallback parser for the English template, used when no API key is set.
* judge_llm_only  — BASELINE B for the whole system: the LLM decides credit alone.
"""
from __future__ import annotations

import io
import json
import os
import re

from .schema import JSON_SCHEMA, ExternalCourse

MODEL = os.environ.get("TC_MODEL", "claude-haiku-4-5")
SYSTEM = ("You read course syllabi and transcript lines from other universities (English, Russian or Kyrgyz). "
          "Translate titles and topics to short English phrases. Copy numbers and grades exactly as printed. "
          "If a field is not in the document, return null — never guess.")


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader
    return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)


def extract_llm(text: str, client=None) -> ExternalCourse:
    import anthropic
    client = client or anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL, max_tokens=2048, system=SYSTEM,
        tools=[{"name": "record_course", "description": "Record the course", "input_schema": JSON_SCHEMA}],
        tool_choice={"type": "tool", "name": "record_course"},
        messages=[{"role": "user", "content": f"<document>\n{text}\n</document>"}])
    return ExternalCourse.from_dict(next(b.input for b in msg.content if b.type == "tool_use"))


def judge_llm_only(text: str, catalog_text: str, policy_text: str, client=None) -> dict:
    import anthropic
    client = client or anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL, max_tokens=512,
        messages=[{"role": "user", "content":
                   f"Our catalogue:\n{catalog_text}\n\nTransfer policy:\n{policy_text}\n\nExternal course:\n{text}\n\n"
                   'Decide. Answer only JSON: {"decision": "full"|"elective"|"none", "matched_code": "<our code or null>"}'}])
    raw = msg.content[0].text
    return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])


def _num(pattern: str, text: str, cast=float):
    m = re.search(pattern, text, re.I)
    return cast(m.group(1)) if m else None


def extract_simple(text: str) -> ExternalCourse:
    """Fallback for the English template only ('Field: value' lines, 'Topics:' bullet list)."""
    c = ExternalCourse()
    if m := re.search(r"^University:\s*(.+)$", text, re.M):
        c.university = m.group(1).strip()
    if m := re.search(r"^Course:\s*([A-Z]{2,5}\s?\d{3})\s*[—-]\s*(.+)$", text, re.M):
        c.code, c.title = m.group(1).strip(), m.group(2).strip()
    c.ects = _num(r"ECTS:\s*([\d.]+)", text)
    c.hours = _num(r"Total hours:\s*([\d.]+)", text)
    c.year_level = _num(r"Year of study:\s*(\d)", text, int)
    if m := re.search(r"Grade:\s*([A-F][+-]?X?|[2-5])\b", text):
        c.grade = m.group(1)
    c.year_taken = _num(r"Completed:\s*(\d{4})", text, int)
    if m := re.search(r"^Topics:\s*\n((?:\s*[-•]\s*.+\n?)+)", text, re.M):
        c.topics = [re.sub(r"^\s*[-•]\s*", "", l).strip().lower() for l in m.group(1).splitlines() if l.strip()]
    return c
