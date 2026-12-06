"""Deterministic checks available on Day 1: TCS Schedule integrity and project length/span consistency.

Each check returns a CheckResult (pass/fail summary, shown even when it passes) plus Findings for failures.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .. import config, db
from ..models import Evidence, Fact, Finding
from ..normalize.chainage import fmt


@dataclass
class CheckResult:
    check_id: str
    name: str
    passed: bool | None  # None = could not run yet (e.g. waiting for a model step)
    detail: str
    findings: list[Finding] = field(default_factory=list)


def _rows(facts: list[Fact]) -> list[dict]:
    rows: dict[str, dict] = defaultdict(dict)
    for f in facts:
        r = rows[(f.source.doc_id, f.entity_id)]
        r[f.attribute] = f
        r["ch_from"], r["ch_to"], r["source"] = f.ch_from, f.ch_to, f.source
    return sorted(rows.values(), key=lambda r: (r["ch_from"], r["ch_to"]))


def check_tcs_schedule(tcs_facts: list[Fact], project: list[Fact]) -> list[CheckResult]:
    rows = _rows(tcs_facts)
    if not rows:
        return [CheckResult("TCS-00", "TCS Schedule present", False, "no TCS Schedule rows found",
                            [Finding(check_id="TCS-00", severity="Major", category="completeness",
                                     title="TCS Schedule not found or not parsable",
                                     description="No chainage-wise TCS rows could be extracted from the submission.",
                                     suggested_action="Submit the TCS Schedule (chainage → TCS type) as a text PDF or Excel.",
                                     confidence=0.8)])]
    results = []

    # TCS-01: row arithmetic (To − From = Length)
    bad = []
    for r in rows:
        calc = r["ch_to"] - r["ch_from"]
        stated = r["length_m"].value_num
        if abs(calc - stated) > config.LENGTH_TOLERANCE_M:
            bad.append(Finding(
                check_id="TCS-01", severity="Minor", category="schedule",
                title=f"TCS row {r['sr_no'].value}: length {stated:g} m ≠ {fmt(r['ch_to'])} − {fmt(r['ch_from'])} = {calc} m",
                description="The stated length of the TCS range does not match its chainages.",
                evidence=[Evidence(source=r["source"], value=f"{fmt(r['ch_from'])} to {fmt(r['ch_to'])}, length {stated:g} m")],
                requirement="Arithmetic consistency of the schedule",
                suggested_action="Correct either the chainages or the length of this row.",
            ))
    results.append(CheckResult("TCS-01", "Row length = To − From", not bad, f"{len(rows) - len(bad)}/{len(rows)} rows consistent", bad))

    # TCS-02: continuity (no gaps / overlaps)
    bad = []
    for prev, cur in zip(rows, rows[1:]):
        gap = cur["ch_from"] - prev["ch_to"]
        if gap != 0:
            kind = "gap" if gap > 0 else "overlap"
            bad.append(Finding(
                check_id="TCS-02", severity="Major", category="schedule",
                title=f"TCS Schedule {kind} of {abs(gap)} m between {fmt(prev['ch_to'])} and {fmt(cur['ch_from'])}",
                description=("A stretch of the project has no cross-section assigned." if gap > 0
                             else "Two cross-section types are assigned to the same stretch."),
                evidence=[Evidence(source=prev["source"], value=f"row {prev['sr_no'].value} ends {fmt(prev['ch_to'])}"),
                          Evidence(source=cur["source"], value=f"row {cur['sr_no'].value} starts {fmt(cur['ch_from'])}")],
                requirement="TCS Schedule must cover the project length continuously",
                suggested_action="Assign a TCS to the missing stretch or remove the overlap.",
            ))
    results.append(CheckResult("TCS-02", "Continuity (no gaps/overlaps)", not bad,
                               f"{len(rows)} rows, {len(bad)} gaps/overlaps", bad))

    # TCS-03: coverage of the consensus design span (outlier statements are reported by XDOC-01)
    first, last = rows[0], rows[-1]
    spans = _spans(project)
    consensus = _consensus(spans)
    bad = []
    if consensus and consensus != (first["ch_from"], last["ch_to"]):
        a, b = consensus
        src = next(s for x, y, s in spans if (x, y) == consensus)
        bad.append(Finding(
            check_id="TCS-03", severity="Major", category="cross_document",
            title=f"TCS Schedule covers {fmt(first['ch_from'])}–{fmt(last['ch_to'])} but the design span is {fmt(a)}–{fmt(b)}",
            description="The TCS Schedule does not cover exactly the project design span.",
            evidence=[Evidence(source=first["source"], value=f"TCS starts {fmt(first['ch_from'])}"),
                      Evidence(source=last["source"], value=f"TCS ends {fmt(last['ch_to'])}"),
                      Evidence(source=src, value=f"design span {fmt(a)} to {fmt(b)}")],
            requirement="TCS Schedule must cover the full project design length",
            suggested_action="Align the TCS Schedule limits with the design chainages.",
        ))
    detail = (f"TCS {fmt(first['ch_from'])}–{fmt(last['ch_to'])} vs design span {fmt(consensus[0])}–{fmt(consensus[1])}"
              if consensus else "no design span stated in any document")
    results.append(CheckResult("TCS-03", "Coverage = project design span", not bad, detail, bad))
    return results


PROJECT_SPAN_MIN_RATIO = 0.8  # shorter ranges are section/segment statements, not whole-project limits


def _spans(project: list[Fact]) -> list[tuple[int, int, object]]:
    """Stated whole-project design spans: (from_m, to_m, source).

    Documents also give chainage ranges for sections (districts, toll plaza, structures); those are dropped
    here by keeping only ranges at least PROJECT_SPAN_MIN_RATIO of the longest stated range.
    """
    by_entity: dict[tuple, dict] = defaultdict(dict)
    for f in project:
        by_entity[(f.source.doc_id, f.entity_id)][f.attribute] = f
    spans = [(d["design_ch_from"].ch_from, d["design_ch_to"].ch_to, d["design_ch_from"].source)
             for d in by_entity.values() if "design_ch_from" in d and "design_ch_to" in d]
    if not spans:
        return []
    longest = max(b - a for a, b, _ in spans)
    return [s for s in spans if s[1] - s[0] >= PROJECT_SPAN_MIN_RATIO * longest]


def _consensus(spans) -> tuple[int, int] | None:
    """Span stated by the most documents (ties: most statements)."""
    if not spans:
        return None
    docs: dict[tuple, set] = defaultdict(set)
    count: dict[tuple, int] = defaultdict(int)
    for a, b, src in spans:
        docs[(a, b)].add(src.file)
        count[(a, b)] += 1
    return max(docs, key=lambda k: (len(docs[k]), count[k]))


def _tolerance_m(value_text: str) -> float:
    """A value printed with n decimals (km) is only precise to half a unit in the last place."""
    decimals = len(value_text.split(".")[1]) if "." in value_text else 0
    return max(config.LENGTH_TOLERANCE_M, 0.5 * 10 ** (-decimals) * 1000)


def check_project_length(project: list[Fact]) -> list[CheckResult]:
    spans = _spans(project)
    consensus = _consensus(spans)
    lengths = [f for f in project if f.attribute == "design_length_km"]
    results = []

    # XDOC-01: every stated design span agrees with the consensus span
    bad = []
    if consensus:
        ca, cb = consensus
        agree = [src for a, b, src in spans if (a, b) == consensus]
        for a, b, src in spans:
            if (a, b) == consensus:
                continue
            worst = max(abs(a - ca), abs(b - cb))
            bad.append(Finding(
                check_id="XDOC-01", severity="Minor" if worst <= 10 else "Major", category="cross_document",
                group=f"design_span:{src.file}:p{src.page}",
                title=f"Design span {fmt(a)}–{fmt(b)} in {src.file} p.{src.page} differs from {fmt(ca)}–{fmt(cb)} used elsewhere",
                description=(f"{src.file} (p.{src.page}) states design limits {fmt(a)} to {fmt(b)}, while "
                             f"{len({s.file for s in agree})} document(s) use {fmt(ca)} to {fmt(cb)} "
                             f"(difference up to {worst} m)."),
                evidence=[Evidence(source=src, value=f"{fmt(a)} to {fmt(b)}")]
                         + [Evidence(source=s, value=f"{fmt(ca)} to {fmt(cb)}") for s in agree[:4]],
                requirement="One consistent design chainage reference across all DPR documents",
                suggested_action="Confirm the correct design start/end chainage and correct the outlier statement.",
            ))
    n_docs = len({s.file for _, _, s in spans})
    results.append(CheckResult("XDOC-01", "Design span consistent across documents", not bad,
                               f"{len(spans)} statement(s) in {n_docs} document(s), {len({(a, b) for a, b, _ in spans})} distinct", bad))

    # XDOC-02: each stated design length = consensus span length (within the printed precision)
    bad = []
    if consensus:
        ca, cb = consensus
        span_m = cb - ca
        src_span = next(s for a, b, s in spans if (a, b) == consensus)
        for lf in lengths:
            diff = lf.value_num * 1000 - span_m
            if abs(diff) > _tolerance_m(lf.value):
                bad.append(Finding(
                    check_id="XDOC-02", severity="Minor", category="cross_document",
                    group=f"design_span:{lf.source.file}:p{lf.source.page}",
                    title=f"Design length {lf.value} km (p.{lf.source.page}) ≠ design span {fmt(ca)}–{fmt(cb)} = {span_m / 1000:.3f} km ({diff:+.0f} m)",
                    description=(f"{lf.source.file} p.{lf.source.page} states a design length of {lf.value} km; the design "
                                 f"chainages {fmt(ca)} to {fmt(cb)} give {span_m / 1000:.3f} km."),
                    evidence=[Evidence(source=lf.source, value=f"{lf.value} km"),
                              Evidence(source=src_span, value=f"{fmt(ca)} to {fmt(cb)}")],
                    requirement="Stated project length must equal the design chainage span",
                    suggested_action="Correct the stated design length or the design chainages so they agree.",
                ))
    detail = (f"{len(lengths)} stated length(s) vs span {span_m / 1000:.3f} km" if lengths and consensus
              else "not enough facts to compare")
    results.append(CheckResult("XDOC-02", "Stated design length = design span", not bad, detail, bad))
    return results


def run_checks(con) -> list[CheckResult]:
    """All checks, deterministic and read-only: nothing is stored and no model is called."""
    tcs = db.load_facts(con, entity_type="tcs_range")
    project = db.load_facts(con, entity_type="project")
    # local imports: these modules import CheckResult from here
    from ..rules.engine import run as run_rules
    from .drawing_checks import run as run_drawing_checks
    from .structure_checks import run as run_structure_checks

    from .vision_agreement import check as check_vision_agreement
    from .vision_agreement import corroborate

    results = (check_tcs_schedule(tcs, project) + check_project_length(project) + run_drawing_checks(con)
               + [check_vision_agreement(con)]
               + run_structure_checks(con, _consensus(_spans(project))) + run_rules(con))
    for r in results:  # Layer C: independent vision reading strengthens / weakens drawing-based findings
        corroborate(con, r.findings)
    return results


def run_all(con) -> list[CheckResult]:
    """run_checks + consolidate, quote clauses, word, and store the findings."""
    results = run_checks(con)
    from .consolidate import consolidate

    con.execute("DELETE FROM findings WHERE status='pending_review'")  # re-run replaces unreviewed findings
    from ..rag import attach_clauses
    from ..wording import word

    findings = consolidate([f for r in results for f in r.findings])
    attach_clauses(con, findings)                                       # quote the requirement text (context only)
    word([f for f in findings if f.category != "extraction_qa"])        # LLM wording, number-checked; cached
    db.replace_findings(con, "", findings)
    db.audit(con, "validate.run", {r.check_id: r.passed for r in results})
    return results
