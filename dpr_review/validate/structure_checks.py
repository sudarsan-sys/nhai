"""Day-3 checks: Schedule B structure / side-road / TCS lists, Schedule C facilities, multi-source structure counts."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .. import db
from ..models import Evidence, Fact, Finding
from ..normalize.chainage import fmt
from .checks import CheckResult

COUNT_TYPES = ("vup", "lvup", "svup", "pup", "flyover")  # types whose Schedule B lists are unambiguous
# Engineering assumption (not a stated clause): grade-separated structures need raised approaches.
# VUP -> RE-wall approach (TCS-8/9); LVUP -> RE-wall approach or high embankment (TCS-2/4, > 3 m);
# flyover -> flyover section (TCS-13). Findings are Advisory and say so.
APPROACH_TCS = {"vup": r"^TCS-(8|9)", "lvup": r"^TCS-(8|9|2$|4$)", "flyover": r"^TCS-13"}
ROW_LABELS = {"vup": "VUP / Vehicular Underpass", "lvup": "LVUP / Light Vehicular Underpass",
              "svup": "SVUP / Small Vehicle Underpass", "pup": "PUP / Pedestrian Underpass", "flyover": "Flyover"}
PRETTY = {"vup": "VUP", "lvup": "LVUP", "svup": "SVUP", "pup": "PUP", "flyover": "Flyover"}


def _entities(facts: list[Fact]) -> dict[tuple, dict[str, Fact]]:
    out: dict[tuple, dict[str, Fact]] = defaultdict(dict)
    for f in facts:
        out[(f.source.doc_id, f.entity_id)].setdefault(f.attribute, f)
    return out


def _tcs_rows(con) -> list[tuple[int, int, str, Fact]]:
    rows = []
    for d in _entities(db.load_facts(con, entity_type="tcs_range")).values():
        if "tcs_type" in d:
            t = d["tcs_type"]
            rows.append((t.ch_from, t.ch_to, t.value, t))
    return sorted(rows)


def _tcs_at(rows, a: int, b: int | None = None) -> list[tuple]:
    b = a if b is None else b
    if a == b:
        return [r for r in rows if r[0] <= a <= r[1]]
    return [r for r in rows if r[0] < b and r[1] > a]


def _ok(cid, name, bad, detail):
    return CheckResult(cid, name, not bad, detail, bad)


def check_schb_tcs_copy(con, tcs_rows) -> CheckResult:
    """Schedule B's chainage-wise TCS table must be identical to the TCS Schedule."""
    copy = [(d["tcs_type"].ch_from, d["tcs_type"].ch_to, d["tcs_type"].value, d)
            for d in _entities(db.load_facts(con, entity_type="tcs_range_schb")).values() if "tcs_type" in d]
    if not copy:
        return CheckResult("SCHB-01", "Schedule B TCS table = TCS Schedule", None, "pending: no TCS table in Schedule B")
    ref = {(a, b): (t, f) for a, b, t, f in tcs_rows}
    bad = []
    for a, b, t, d in sorted(copy):
        if (a, b) not in ref:
            bad.append(Finding(
                check_id="SCHB-01", severity="Major", category="cross_document",
                title=f"Schedule B TCS row {fmt(a)}–{fmt(b)} ({t}) has no identical row in the TCS Schedule",
                description="The chainage-wise TCS table in Schedule B differs from the standalone TCS Schedule.",
                evidence=[Evidence(source=d["tcs_type"].source, value=f"{fmt(a)}–{fmt(b)} {t}")],
                requirement="Schedule B Annex TCS table must match the TCS Schedule",
                suggested_action="Align the two TCS tables."))
        elif ref[(a, b)][0] != t:
            bad.append(Finding(
                check_id="SCHB-01", severity="Major", category="cross_document",
                title=f"{fmt(a)}–{fmt(b)}: Schedule B says {t}, TCS Schedule says {ref[(a, b)][0]}",
                description="Different typical cross-sections are assigned to the same stretch.",
                evidence=[Evidence(source=d["tcs_type"].source, value=t), Evidence(source=ref[(a, b)][1].source, value=ref[(a, b)][0])],
                requirement="Schedule B Annex TCS table must match the TCS Schedule",
                suggested_action="Confirm the TCS for this stretch and correct the other table."))
    missing = set(ref) - {(a, b) for a, b, _, _ in copy}
    for a, b in sorted(missing):
        bad.append(Finding(
            check_id="SCHB-01", severity="Major", category="cross_document",
            title=f"TCS Schedule row {fmt(a)}–{fmt(b)} ({ref[(a, b)][0]}) is missing from Schedule B's TCS table",
            description="The TCS Schedule has a row that Schedule B does not.",
            evidence=[Evidence(source=ref[(a, b)][1].source, value=f"{fmt(a)}–{fmt(b)}")],
            requirement="Schedule B Annex TCS table must match the TCS Schedule", suggested_action="Align the two TCS tables."))
    return _ok("SCHB-01", "Schedule B TCS table = TCS Schedule", bad, f"{len(copy)} rows vs {len(ref)} rows")


def _widths_m(text: str) -> set[float]:
    return {float(x) for x in re.findall(r"\d+\.\d+", text)}


def check_side_roads(con, tcs_rows) -> list[CheckResult]:
    rows = _entities(db.load_facts(con, entity_type="side_road"))
    drawings = defaultdict(set)
    draw_src = {}
    for f in db.load_facts(con, entity_type="tcs_drawing"):
        if f.attribute in ("width:slip_road", "width:service_road", "width:connecting_road"):
            drawings[f.entity_id].add(f.value_num / 1000)
            draw_src[f.entity_id] = f
    tcs_bad, arith_bad, width_bad = [], [], []
    width_groups: dict[tuple, list] = defaultdict(list)
    for d in rows.values():
        t = d["tcs_type"]
        a, b, tcs = t.ch_from, t.ch_to, t.value
        # SR-01: TCS named in the side-road table is the one the TCS Schedule assigns there
        if tcs:
            types = {r[2] for r in _tcs_at(tcs_rows, a, b)}
            partial = [x for x in types if x.startswith(tcs) and x != tcs]
            if types and tcs not in types and partial:
                tcs_bad.append(Finding(
                    check_id="SR-01", severity="Advisory", category="cross_document",
                    title=f"Side road {fmt(a)}–{fmt(b)}: Schedule B cites “{tcs}”, ambiguous between {', '.join(sorted(partial))}",
                    description="The TCS reference has no suffix, so it does not identify one cross-section.",
                    evidence=[Evidence(source=t.source, value=tcs)],
                    requirement="Side-road table and TCS Schedule must agree", suggested_action="Use the full TCS id.",
                    confidence=0.7))
            elif types and tcs not in types:
                tcs_bad.append(Finding(
                    check_id="SR-01", severity="Major", category="cross_document",
                    title=f"Side road {fmt(a)}–{fmt(b)}: Schedule B names {tcs}, TCS Schedule has {', '.join(sorted(types))}",
                    description="The service/slip-road table refers to a cross-section the TCS Schedule does not use there.",
                    evidence=[Evidence(source=t.source, value=tcs)]
                             + [Evidence(source=r[3].source, value=f"{fmt(r[0])}–{fmt(r[1])} {r[2]}") for r in _tcs_at(tcs_rows, a, b)[:3]],
                    requirement="Side-road table and TCS Schedule must agree", suggested_action="Correct the TCS reference."))
        # SR-02: arithmetic
        lhs, rhs = d["lhs_length_m"].value_num or 0, d["rhs_length_m"].value_num or 0
        if "total_length_m" in d and abs(d["total_length_m"].value_num - (lhs + rhs)) > 0.5:
            arith_bad.append(Finding(
                check_id="SR-02", severity="Minor", category="arithmetic",
                title=f"Side road {fmt(a)}–{fmt(b)}: total {d['total_length_m'].value} m ≠ LHS {lhs:g} + RHS {rhs:g}",
                description="Total length does not equal the sum of both sides.",
                evidence=[Evidence(source=t.source, value=f"{fmt(a)}–{fmt(b)}: LHS {lhs:g}, RHS {rhs:g}, total {d['total_length_m'].value}")],
                requirement="Arithmetic consistency", suggested_action="Correct the total."))
        if max(lhs, rhs) > (b - a) + 0.5:
            arith_bad.append(Finding(
                check_id="SR-02", severity="Minor", category="arithmetic",
                title=f"Side road {fmt(a)}–{fmt(b)}: side length {max(lhs, rhs):g} m exceeds the stretch length {b - a} m",
                description="A side road cannot be longer than the stretch it runs along.",
                evidence=[Evidence(source=t.source, value=f"{fmt(a)}–{fmt(b)}: LHS {lhs:g}, RHS {rhs:g}")],
                requirement="Arithmetic consistency", suggested_action="Correct the lengths or chainages."))
        # SR-03 (grouped below): width in Schedule B vs side-road width dimensioned on that TCS drawing
        stated = _widths_m(d["width_text"].value) if "width_text" in d else set()
        if tcs and stated and drawings.get(tcs) and not stated & drawings[tcs]:
            width_groups[(tcs, tuple(sorted(stated)))].append(d)
    for (tcs, stated), ds in sorted(width_groups.items()):
        drawn = ", ".join(f"{w:g}" for w in sorted(drawings[tcs]))
        width_bad.append(Finding(
            check_id="SR-03", severity="Major", category="cross_document", group=f"side_road:{tcs}",
            title=(f"{tcs}: Schedule B gives side-road width {', '.join(f'{w:g}' for w in stated)} m on {len(ds)} stretch(es), "
                   f"but drawing {tcs} dimensions {drawn} m"),
            description=("The service/slip-road width in Schedule B does not match the typical cross-section drawing it "
                         "cites. Stretches: " + ", ".join(f"{fmt(x['tcs_type'].ch_from)}–{fmt(x['tcs_type'].ch_to)}" for x in ds)),
            evidence=[Evidence(source=draw_src[tcs].source, value=f"{drawn} m on drawing")]
                     + [Evidence(source=x["tcs_type"].source, value=f"{fmt(x['tcs_type'].ch_from)}–{fmt(x['tcs_type'].ch_to)}: "
                                                                    f"{x['width_text'].value} m") for x in ds],
            requirement="Schedule B side-road widths = TCS drawings", suggested_action="Correct the drawing or Schedule B."))
    return [_ok("SR-01", "Side-road table TCS = TCS Schedule", tcs_bad, f"{len(rows)} side-road rows"),
            _ok("SR-02", "Side-road length arithmetic", arith_bad, f"{len(rows)} side-road rows"),
            _ok("SR-03", "Side-road width: Schedule B = drawing", width_bad, f"{len(rows)} side-road rows")]


def check_structure_counts(con) -> CheckResult:
    """One finding per structure type whose count differs between the DPR key features, the DPR structure
    summary (total, or total minus retained) and the Schedule B structure list."""
    counts = db.load_facts(con, entity_type="structure_count")
    structs = _entities(db.load_facts(con, entity_type="structure"))
    schb = Counter(d["type"].value for d in structs.values() if "type" in d)
    schb_src = {d["type"].value: d["type"].source for d in structs.values() if "type" in d}
    key = {f.entity_id.split(":")[1]: f for f in counts if f.entity_id.startswith("key_features:")}
    summ = defaultdict(dict)
    for f in counts:
        if f.entity_id.startswith("summary:"):
            summ[f.entity_id.split(":")[1]][f.attribute] = f
    bad, compared = [], 0
    for s in COUNT_TYPES:
        sources = []  # (label, accepted values, shown value, source)
        if s in key:
            sources.append(("DPR key features", {int(key[s].value_num)}, int(key[s].value_num), key[s].source))
        if s in summ and "total" in summ[s]:
            tot = int(summ[s]["total"].value_num)
            ret = int(summ[s]["retained"].value_num) if "retained" in summ[s] else 0
            sources.append(("DPR structure summary", {tot, tot - ret}, tot, summ[s]["total"].source))
        if s in schb:
            sources.append(("Schedule B list", {schb[s]}, schb[s], schb_src[s]))
        if len(sources) < 2:
            continue
        compared += 1
        common = set.intersection(*(v for _, v, _, _ in sources))
        if common:
            continue
        shown = Counter(v for _, _, v, _ in sources)
        majority, n = shown.most_common(1)[0]
        outliers = [lab for lab, _, v, _ in sources if v != majority] if n > 1 else []
        bad.append(Finding(
            check_id="STR-01", severity="Major", category="cross_document",
            title=f"{PRETTY[s]} count differs: " + ", ".join(f"{lab} {v}" for lab, _, v, _ in sources),
            description=("Structure counts disagree across the DPR."
                         + (f" {', '.join(outliers)} is the outlier ({n} sources say {majority})." if outliers else "")),
            evidence=[Evidence(source=src, value=f"{ROW_LABELS[s]}: {lab} {v}") for lab, _, v, src in sources],
            requirement="Structure counts must be consistent across the DPR and Schedule B",
            suggested_action="Confirm the number of structures and correct the inconsistent table."))
    return _ok("STR-01", "Structure counts consistent (DPR tables, Schedule B)", bad, f"{compared} structure types compared")


def check_structure_locations(con, tcs_rows) -> CheckResult:
    """Grade-separated structures must sit in a stretch whose TCS is an approach/flyover section,
    and a TCS named against the structure must be the one the TCS Schedule assigns there."""
    bad, n = [], 0
    for d in _entities(db.load_facts(con, entity_type="structure")).values():
        if "type" not in d or d["type"].value not in APPROACH_TCS:
            continue
        n += 1
        t = d["type"]
        here = _tcs_at(tcs_rows, t.ch_from)
        types = {r[2] for r in here}
        named = d["tcs_type"].value if "tcs_type" in d else None
        rx = APPROACH_TCS[t.value]
        problem = None
        if named and types and named not in types:
            problem = f"Schedule B names {named}, the TCS Schedule has {', '.join(sorted(types))} at this chainage"
        elif types and not any(re.match(rx, x) for x in types):
            problem = f"TCS at this chainage is {', '.join(sorted(types))}, not an approach/flyover section"
        if problem:
            bad.append(Finding(
                check_id="STR-02", severity="Major" if named else "Advisory", category="cross_document",
                title=f"{PRETTY[t.value]} at {fmt(t.ch_from)}: {problem}",
                description="The structure location and the typical cross-section assigned to that stretch do not fit together.",
                evidence=[Evidence(source=t.source, value=f"{PRETTY[t.value]} at {fmt(t.ch_from)}" + (f" ({named})" if named else ""))]
                         + [Evidence(source=r[3].source, value=f"{fmt(r[0])}–{fmt(r[1])} {r[2]}") for r in here[:2]],
                requirement=("TCS named for the structure must match the TCS Schedule" if named else
                             "Engineering check (assumption, not a stated clause): a grade-separated structure needs "
                             "a raised approach section (RE-wall approach or embankment > 3 m) at its location"),
                suggested_action="Check the structure chainage and the TCS assigned there.",
                confidence=0.8 if named else 0.5))
    return _ok("STR-02", "Grade-separated structures sit on approach TCS", bad, f"{n} VUP/LVUP/flyover locations checked")


def check_facilities(con, project_span: tuple[int, int] | None) -> CheckResult:
    facs = db.load_facts(con, entity_type="facility")
    if not facs or not project_span:
        return CheckResult("FAC-01", "Schedule C facilities within project limits", None, "pending: no facilities or project span")
    a0, b0 = project_span
    bad = [Finding(
        check_id="FAC-01", severity="Major", category="cross_document",
        title=f"{f.value.replace('_', ' ')} at {fmt(f.ch_from)} lies outside the project ({fmt(a0)}–{fmt(b0)})",
        description="A Schedule C facility is located outside the design chainage limits of the project.",
        evidence=[Evidence(source=f.source, value=f"{f.value} {fmt(f.ch_from)}" + (f"–{fmt(f.ch_to)}" if f.ch_to != f.ch_from else ""))],
        requirement="Facilities must lie within the project highway", suggested_action="Correct the facility chainage.")
        for f in facs if f.ch_from < a0 or (f.ch_to or f.ch_from) > b0]
    return _ok("FAC-01", "Schedule C facilities within project limits", bad, f"{len(facs)} facility locations")


def run(con, project_span: tuple[int, int] | None) -> list[CheckResult]:
    tcs_rows = _tcs_rows(con)
    return ([check_schb_tcs_copy(con, tcs_rows)] + check_side_roads(con, tcs_rows)
            + [check_structure_counts(con), check_structure_locations(con, tcs_rows), check_facilities(con, project_span)])
