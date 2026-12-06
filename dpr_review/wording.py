"""Officer-style wording of observations by the LLM, from structured findings only.

Guardrails (the point of this module):
1. The model sees only the finding's own fields (title, details, evidence values with their sources, requirement,
   retrieved clause). It is told to add nothing.
2. Every number in the generated text must occur in that input (after normalising 7.50 -> 7.5). If one does not,
   the text is rejected and the deterministic title is kept — the reviewer never sees an invented figure.
3. Output is schema-constrained JSON and cached; the deterministic finding stays the record of truth.
"""
from __future__ import annotations

import json
import re

from pydantic import BaseModel

from .models import Finding
from .providers.llm import QuotaExhausted, get_provider


class Wording(BaseModel):
    observation: str          # 1–3 sentences, formal, for the appraisal register
    compliance_action: str    # one sentence: what the consultant should do


PROMPT = (
    "You write review observations for NHAI's appraisal of a Detailed Project Report. Rewrite the finding below "
    "as a formal observation (1–3 sentences) and one compliance action sentence.\n"
    "Rules: use ONLY facts in the JSON; keep every chainage, number, unit, document name and page reference exactly; "
    "do not add numbers, clauses, causes or consequences that are not in the JSON; do not decide who is right "
    "unless the JSON says so; no preamble.\n\nFINDING JSON:\n"
)
NUM = re.compile(r"\d+(?:[.+]\d+)*")


def _norm(n: str) -> str:
    if "+" in n:
        return n
    try:
        return f"{float(n):g}"
    except ValueError:
        return n


def numbers(text: str) -> set[str]:
    return {_norm(n) for n in NUM.findall(text)}


def payload(f: Finding) -> dict:
    return {
        "severity": f.severity, "title": f.title, "details": f.description,
        "evidence": [{"value": e.value, "source": e.source.label()} for e in f.evidence],
        "requirement": f.requirement, "requirement_text": f.reference_text,
        "suggested_action": f.suggested_action,
    }


def check_numbers(text: str, source: dict) -> set[str]:
    """Numbers in `text` that do not occur anywhere in `source` (empty set = pass)."""
    allowed = numbers(json.dumps(source, ensure_ascii=False))
    return numbers(text) - allowed


def word(findings: list[Finding], provider=None) -> dict:
    provider = provider or get_provider()
    stats = {"worded": 0, "rejected": 0, "skipped": 0}
    if not provider.available:
        stats["skipped"] = len(findings)
        return stats
    for f in findings:
        src = payload(f)
        try:
            out = Wording.model_validate(provider.generate_json(PROMPT + json.dumps(src, ensure_ascii=False, indent=1),
                                                                Wording))
        except QuotaExhausted:  # the remaining findings keep their deterministic text
            stats["skipped"] += len(findings) - sum(stats.values())
            break
        except Exception:  # model failure: keep deterministic text
            stats["skipped"] += 1
            continue
        text = f"{out.observation} {out.compliance_action}"
        if check_numbers(text, src):
            stats["rejected"] += 1      # invented / altered figure -> do not use
            continue
        f.observation_text = out.observation.strip()
        f.suggested_action = out.compliance_action.strip()
        stats["worded"] += 1
    return stats
