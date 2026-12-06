"""YAML rule engine: deterministic, explainable checks of extracted facts against stated requirements.

Each rule becomes one CheckResult. Pass/fail is pure arithmetic on facts; the evidence of every finding
cites both the tested fact and the requirement fact it was compared with.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from .. import config, db
from ..models import Evidence, Fact, Finding
from ..validate.checks import CheckResult

RULES_DIR = config.ROOT / "rules"


class Expect(BaseModel):
    op: str  # eq | min | max | between
    value: float | None = None
    value_max: float | None = None
    ref: str | None = None      # "entity_type:attribute" of the requirement fact
    ref_max: str | None = None  # upper bound for `between`
    scale: float = 1.0          # requirement × scale -> unit of the tested fact (e.g. m -> mm = 1000)
    tol: float = 0.0


class Rule(BaseModel):
    id: str
    title: str
    select: dict
    where: dict = Field(default_factory=dict)
    expect: Expect
    requirement: str
    severity: str = "Major"
    category: str = "compliance"
    confidence: float = 1.0
    action: str = "Review against the requirement."


def load_rules(directory: Path = RULES_DIR) -> list[Rule]:
    rules = []
    for f in sorted(Path(directory).glob("*.yaml")):
        for raw in yaml.safe_load(f.read_text(encoding="utf-8")) or []:
            rules.append(Rule(**raw))
    ids = [r.id for r in rules]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate rule ids: {sorted(dupes)}")
    return rules


def _ref(facts_by_type: dict, ref: str | None) -> Fact | None:
    if not ref:
        return None
    etype, attr = ref.split(":", 1)
    return next((f for f in facts_by_type.get(etype, []) if f.attribute == attr and f.value_num is not None), None)


def _num(f: Fact) -> float | None:
    if f.value_num is not None:
        return f.value_num
    m = re.match(r"\s*(\d+(?:\.\d+)?)", f.value)  # e.g. side slope "1H:1V" -> 1
    return float(m[1]) if m else None


def _fmt(x: float) -> str:
    return f"{x:g}"


def evaluate(rule: Rule, facts_by_type: dict[str, list[Fact]]) -> CheckResult:
    e = rule.expect
    lo_fact, hi_fact = _ref(facts_by_type, e.ref), _ref(facts_by_type, e.ref_max)
    if (e.ref and not lo_fact) or (e.ref_max and not hi_fact):
        return CheckResult(rule.id, rule.title, None, f"pending: requirement {e.ref or e.ref_max} not found in the documents")
    lo = lo_fact.value_num * e.scale if lo_fact else e.value
    hi = hi_fact.value_num * e.scale if hi_fact else (e.value_max if e.value_max is not None else lo)

    candidates = facts_by_type.get(rule.select["entity_type"], [])
    siblings: dict[tuple, dict[str, list[Fact]]] = defaultdict(lambda: defaultdict(list))
    for f in candidates:
        siblings[(f.source.doc_id, f.entity_id)][f.attribute].append(f)

    attr_rx = re.compile(rule.select["attribute"])
    tested, findings = 0, []
    for f in candidates:
        if not attr_rx.fullmatch(f.attribute):
            continue
        sib = siblings[(f.source.doc_id, f.entity_id)]
        title = sib["title"][0].value if sib.get("title") else ""
        w = rule.where
        if "title_regex" in w and not re.search(w["title_regex"], title, re.I):
            continue
        if "title_not_regex" in w and re.search(w["title_not_regex"], title, re.I):
            continue
        if any(not any(re.search(rx, s.value, re.I) for s in sib.get(a, [])) for a, rx in w.get("sibling", {}).items()):
            continue
        v = _num(f)
        if v is None:
            continue
        tested += 1
        ok = {"eq": abs(v - lo) <= e.tol, "min": v >= lo - e.tol, "max": v <= lo + e.tol,
              "between": lo - e.tol <= v <= hi + e.tol}[e.op]
        if ok:
            continue
        want = {"eq": f"= {_fmt(lo)}", "min": f"≥ {_fmt(lo)}", "max": f"≤ {_fmt(lo)}",
                "between": f"between {_fmt(lo)} and {_fmt(hi)}"}[e.op]
        unit = f" {f.unit}" if f.unit and f.unit not in ("H:1V",) else ""
        evidence = [Evidence(source=f.source, value=f"{f.attribute}: {f.value}{unit}")]
        for rf in (lo_fact, hi_fact):
            if rf:
                evidence.append(Evidence(source=rf.source, value=f"{rf.attribute}: {rf.value} {rf.unit or ''}".strip()))
        findings.append(Finding(
            check_id=rule.id, severity=rule.severity, category=rule.category,
            title=f"{f.entity_id}: {f.attribute.replace('width:', '').replace('_', ' ')} {f.value}{unit} — required {want}",
            description=f"{rule.title}. Found {f.value}{unit} at {f.source.label()}; the requirement is {want}{unit}.",
            evidence=evidence, requirement=rule.requirement, suggested_action=rule.action,
            confidence=round(rule.confidence * f.confidence, 2)))
    if tested == 0:
        return CheckResult(rule.id, rule.title, None, "pending: no matching facts extracted yet")
    return CheckResult(rule.id, rule.title, not findings, f"{tested - len(findings)}/{tested} compliant", findings)


def run(con, rules: list[Rule] | None = None) -> list[CheckResult]:
    rules = rules if rules is not None else load_rules()
    by_type: dict[str, list[Fact]] = defaultdict(list)
    for f in db.load_facts(con):
        by_type[f.entity_type].append(f)
    return [evaluate(r, by_type) for r in rules]
