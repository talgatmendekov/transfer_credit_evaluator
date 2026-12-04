"""Technique 3: the transfer policy as Horn rules, forward chaining, three-valued logic.

Every conclusion keeps its proof; a fact the extractor could not find makes a goal
Unknown, which the app shows as "needs Registrar review".
"""
from __future__ import annotations

import datetime as dt
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from .matcher import Match
from .schema import ExternalCourse

POLICY = yaml.safe_load((Path(__file__).with_name("policy.yaml")).read_text(encoding="utf-8"))
OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq}
COND_RE = re.compile(r"^\s*(not\s+)?([a-z_]+)\s*(?:(>=|<=|==|>|<)\s*([a-z_0-9.]+))?\s*$")


def derive_facts(ext: ExternalCourse, m: Match, policy: dict = POLICY, this_year: Optional[int] = None) -> dict:
    this_year = this_year or dt.date.today().year
    gp = policy["grade_points"]
    if ext.ects:
        ratio = ext.ects / m.ours["ects"]
    elif ext.hours:
        ratio = ext.hours / m.ours["hours"]
    else:
        ratio = None
    return {
        "grade_points": gp.get(str(ext.grade).strip()) if ext.grade else None,
        "min_grade_points": policy["min_grade_points"],
        "years_since": (this_year - ext.year_taken) if ext.year_taken else None,
        "max_years_since": policy["max_years_since"],
        "match_probability": m.probability if ext.topics else None,
        "topic_coverage": round(m.feats["topic_coverage"], 2) if ext.topics else None,
        "credit_ratio": round(ratio, 2) if ratio is not None else None,
    }


@dataclass
class CondResult:
    text: str
    value: Optional[bool]
    detail: str


@dataclass
class Conclusion:
    atom: str
    value: Optional[bool]
    rule_id: str
    source: str
    conditions: list[CondResult] = field(default_factory=list)


def _eval(cond: str, facts: dict) -> CondResult:
    neg, name, op, rhs = COND_RE.match(cond).groups()
    val = facts.get(name)
    if op:
        rv = facts.get(rhs) if re.match(r"[a-z_]", rhs) else float(rhs)
        if val is None or rv is None:
            res, detail = None, f"{name} = ? (unknown)"
        else:
            res, detail = bool(OPS[op](val, rv)), f"{name} = {val} {op} {rv}"
    else:
        res, detail = (None if val is None else bool(val)), f"{name} = {'?' if val is None else val}"
    if neg and res is not None:
        res = not res
    return CondResult(cond, res, detail)


def _and3(vs):
    return False if any(v is False for v in vs) else None if any(v is None for v in vs) else True


def infer(facts: dict, policy: dict = POLICY) -> dict[str, Conclusion]:
    facts, proofs, changed = dict(facts), {}, True
    while changed:
        changed = False
        for r in policy["rules"]:
            conds = [_eval(c, facts) for c in r["body"]]
            val = _and3([c.value for c in conds])
            old = proofs.get(r["head"])
            if old is None or old.value != val or [c.detail for c in old.conditions] != [c.detail for c in conds]:
                proofs[r["head"]] = Conclusion(r["head"], val, r["id"], r["source"], conds)
                if facts.get(r["head"], "_") != val:
                    facts[r["head"]] = val
                    changed = True
    return proofs


def decide(ext: ExternalCourse, m: Match, policy: dict = POLICY, this_year: Optional[int] = None):
    """-> (decision, facts, proofs). decision in {'full', 'elective', 'none', 'review'}."""
    facts = derive_facts(ext, m, policy, this_year)
    p = infer(facts, policy)
    if p["full_credit"].value is True:
        d = "full"
    elif p["elective_credit"].value is True:
        d = "elective"
    elif p["full_credit"].value is None or p["elective_credit"].value is None:
        d = "review"
    else:
        d = "none"
    return d, facts, p


def explain(atom: str, proofs: dict[str, Conclusion], depth: int = 0) -> list[str]:
    c = proofs[atom]
    mark = {True: "✅", False: "❌", None: "❔"}
    lines = [f"{'   ' * depth}{mark[c.value]} {atom}  [{c.rule_id}: {c.source}]"]
    for cr in c.conditions:
        g = COND_RE.match(cr.text)
        if g.group(2) in proofs and not g.group(3) and not g.group(1):
            lines += explain(g.group(2), proofs, depth + 1)
        else:
            lines.append(f"{'   ' * (depth + 1)}{mark[cr.value]} {cr.text}   ({cr.detail})")
    return lines
