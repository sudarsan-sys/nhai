"""Merge findings that share a root cause into one observation.

One wrong value often surfaces in several checks (drawing title, TCS Schedule, Schedule B all disagreeing with
one dimension). A reviewer should see that once, with all the evidence, not three times.
"""
from __future__ import annotations

from collections import defaultdict

from ..models import Finding

RANK = {"Critical": 0, "Major": 1, "Minor": 2, "Advisory": 3}


def consolidate(findings: list[Finding]) -> list[Finding]:
    groups: dict[str, list[Finding]] = defaultdict(list)
    out: list[Finding] = []
    for f in findings:
        if f.group:
            groups[f.group].append(f)
        else:
            out.append(f)
    for key, fs in groups.items():
        if len(fs) == 1:
            out.append(fs[0])
            continue
        lead = min(fs, key=lambda f: (RANK[f.severity], -len(f.evidence)))
        seen, evidence = set(), []
        for f in sorted(fs, key=lambda f: RANK[f.severity]):
            for e in f.evidence:
                k = (e.source.file, e.source.page, e.value)
                if k not in seen:
                    seen.add(k)
                    evidence.append(e)
        out.append(lead.model_copy(update={
            "check_id": " + ".join(sorted({f.check_id for f in fs})),
            "evidence": evidence,
            "confidence": max(f.confidence for f in fs),
            "description": lead.description + f" This observation combines {len(fs)} checks that point to the same cause.",
            "merged_from": [f.title for f in fs],
            "requirement": "; ".join(dict.fromkeys(f.requirement for f in fs if f.requirement)),
        }))
    return out
