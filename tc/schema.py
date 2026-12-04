"""The record technique 1 (LLM extraction) hands to technique 2 (matcher) and 3 (rules)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class ExternalCourse:
    university: Optional[str] = None
    code: Optional[str] = None
    title: Optional[str] = None          # normalised to English
    ects: Optional[float] = None         # ECTS if printed, else converted from local credits
    hours: Optional[float] = None        # total contact + self-study hours if printed
    year_level: Optional[int] = None     # 1-4
    topics: list[str] = field(default_factory=list)   # short English phrases
    grade: Optional[str] = None          # as printed: A..F or 5/4/3/2
    year_taken: Optional[int] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ExternalCourse":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__} | {"topics": list(d.get("topics") or [])})


FIELDS = ["university", "code", "title", "ects", "hours", "year_level", "grade", "year_taken"]

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "university": {"type": ["string", "null"]},
        "code": {"type": ["string", "null"]},
        "title": {"type": ["string", "null"], "description": "Course title translated to English"},
        "ects": {"type": ["number", "null"], "description": "ECTS credits; if only local credits are printed, null"},
        "hours": {"type": ["number", "null"], "description": "Total workload hours if printed"},
        "year_level": {"type": ["integer", "null"], "description": "Year of study 1-4 the course is for"},
        "topics": {"type": "array", "items": {"type": "string"},
                   "description": "Each syllabus topic as a short English phrase (2-5 words), lower case"},
        "grade": {"type": ["string", "null"], "description": "Grade exactly as printed, e.g. B+ or 4"},
        "year_taken": {"type": ["integer", "null"], "description": "Calendar year the course was completed"},
    },
    "required": FIELDS + ["topics"],
}
