"""Day-2 checks: TCS drawings vs TCS Schedule / Schedule B / DPR, and DPR structure-count consistency."""
from __future__ import annotations

import re
from collections import defaultdict

from .. import db
from ..models import Evidence, Fact, Finding
from ..normalize.chainage import fmt
from .checks import CheckResult

SIDE_ROADS = ("slip_road", "service_road", "connecting_road")
SIDE_WORD = r"(?:slip|service|connecting)\s+roads?"
WIDTH_IN_TEXT = re.compile(rf"(\d+(?:\.\d+)?)\s*m\b[^,;]{{0,20}}?{SIDE_WORD}", re.I)
WITHOUT_IN_TEXT = re.compile(rf"without\s+(?:any\s+)?{SIDE_WORD}", re.I)
VUP_TITLE = re.compile(r"\bVUP\b|UNDERPASS|RE\s*WALL|RS\s*WALL", re.I)


def _by(facts: list[Fact], key) -> dict:
    out = defaultdict(list)
    for f in facts:
        out[key(f)].append(f)
    return out


def _schedule_types(tcs_rows: list[Fact]) -> dict[str, dict]:
    """TCS type -> {'ranges': [(a, b, length, source)], 'description': Fact}."""
    rows = _by(tcs_rows, lambda f: (f.source.doc_id, f.entity_id))
    out: dict[str, dict] = defaultdict(lambda: {"ranges": [], "description": None})
    for r in rows.values():
        d = {f.attribute: f for f in r}
        if "tcs_type" not in d:
            continue
        t = d["tcs_type"].value
        out[t]["ranges"].append((d["tcs_type"].ch_from, d["tcs_type"].ch_to, d["length_m"].value_num, d["tcs_type"].source))
        out[t]["description"] = out[t]["description"] or d.get("description")
    return out


def _result(cid, name, findings, detail):
    return CheckResult(cid, name, not findings, detail, findings)


def check_coverage(sched: dict, drawings: dict) -> CheckResult:
    bad = []
    for t in sorted(set(sched) - set(drawings)):
        r = sched[t]["ranges"][0]
        bad.append(Finding(
            check_id="TCSD-01", severity="Major", category="completeness",
            title=f"{t} is used in the TCS Schedule but no drawing for it was found",
            description=f"{t} is assigned to {len(sched[t]['ranges'])} stretch(es) but the TCS drawing set has no sheet for it.",
            evidence=[Evidence(source=r[3], value=f"{t} at {fmt(r[0])}–{fmt(r[1])}")],
            requirement="Every TCS type in the schedule needs a typical cross-section drawing",
            suggested_action=f"Add the {t} drawing or correct the TCS Schedule."))
    for t in sorted(set(drawings) - set(sched)):
        src = drawings[t][0].source
        bad.append(Finding(
            check_id="TCSD-01", severity="Advisory", category="completeness",
            title=f"Drawing {t} is not used anywhere in the TCS Schedule",
            description="A typical cross-section drawing exists that no chainage range refers to.",
            evidence=[Evidence(source=src, value=t)], requirement="Drawing set should match the TCS Schedule",
            suggested_action="Remove the unused drawing or assign it in the schedule."))
    return _result("TCSD-01", "Every scheduled TCS has a drawing", bad,
                   f"{len(sched)} types in schedule, {len(drawings)} drawings")


def _side_widths(sheet: dict) -> set[int]:
    return {int(f.value_num) for a, fs in sheet.items() if a.startswith("width:") and a[6:] in SIDE_ROADS for f in fs}


def check_side_roads(sched: dict, drawings: dict) -> CheckResult:
    """Side-road width/existence stated in the drawing title and in the TCS Schedule vs what is dimensioned."""
    bad = []
    for t, facts in sorted(drawings.items()):
        sheet = _by(facts, lambda f: f.attribute)
        dimensioned = _side_widths(sheet)
        width_facts = list({f.value: f for a, fs in sheet.items()
                            if a.startswith("width:") and a[6:] in SIDE_ROADS for f in fs}.values())
        statements = []
        if sheet.get("title") and sheet["title"][0].value:
            statements.append(("drawing title", sheet["title"][0]))
        if t in sched and sched[t]["description"]:
            statements.append(("TCS Schedule description", sched[t]["description"]))
        def conflicts(text: str) -> bool:
            declared = {round(float(m[1]) * 1000) for m in WIDTH_IN_TEXT.finditer(text)}
            return bool((WITHOUT_IN_TEXT.search(text) and dimensioned)
                        or (declared and dimensioned and not declared & dimensioned))

        schedule_conflicts = any(conflicts(st.value) for what, st in statements if what != "drawing title")
        schedule_agrees = any(what != "drawing title" for what, _ in statements) and not schedule_conflicts
        # Only the title is wrong (dimensions and TCS Schedule agree): a drafting error, not a design conflict.
        severity = "Minor" if schedule_agrees else "Major"
        note = " The dimensions agree with the TCS Schedule, so only the drawing title is wrong." if schedule_agrees else ""
        for what, st in statements:
            text = st.value
            declared = {round(float(m[1]) * 1000) for m in WIDTH_IN_TEXT.finditer(text)}
            if WITHOUT_IN_TEXT.search(text) and dimensioned:
                bad.append(Finding(
                    check_id="TCSD-02", severity=severity, category="cross_document", group=f"side_road:{t}",
                    title=f"{t}: {what} says no side road, but the drawing dimensions one ({', '.join(f'{w} mm' for w in sorted(dimensioned))})",
                    description=f"The {what} of {t} reads “{text}”, yet the cross-section shows a dimensioned side road." + note,
                    evidence=[Evidence(source=st.source, value=text)]
                             + [Evidence(source=f.source, value=f"{f.attribute[6:].replace('_', ' ')} {f.value} mm") for f in width_facts[:2]],
                    requirement="Drawing title, TCS Schedule description and dimensions must describe the same section",
                    suggested_action="Correct the drawing title (or the section) so all three agree.",
                    confidence=0.9))
            elif declared and dimensioned and not declared & dimensioned:
                bad.append(Finding(
                    check_id="TCSD-02", severity=severity, category="cross_document", group=f"side_road:{t}",
                    title=(f"{t}: {what} states side road {', '.join(f'{w / 1000:g} m' for w in sorted(declared))} "
                           f"but the drawing dimensions {', '.join(f'{w} mm' for w in sorted(dimensioned))}"),
                    description=f"The {what} of {t} reads “{text}”. The side-road dimension on the sheet does not match." + note,
                    evidence=[Evidence(source=st.source, value=text)]
                             + [Evidence(source=f.source, value=f"{f.attribute[6:].replace('_', ' ')} {f.value} mm") for f in width_facts[:2]],
                    requirement="Drawing title, TCS Schedule description and dimensions must describe the same section",
                    suggested_action="Confirm the intended side-road width and correct the title/description or the dimension.",
                    confidence=0.9))
    return _result("TCSD-02", "Side-road width: title / schedule vs dimension", bad, f"{len(drawings)} drawings compared")


def check_widths_vs_schedule_b(drawings: dict, std: dict[str, Fact]) -> list[CheckResult]:
    cw_bad = []
    for t, facts in sorted(drawings.items()):
        sheet = _by(facts, lambda f: f.attribute)
        title = sheet["title"][0].value if sheet.get("title") else ""
        medians = sheet.get("width:median", [])
        # paved carriageway = 2 x carriageway + 2 x paved shoulder + median shyness (median - 0.61 m NJCB)
        cws, pss = sheet.get("width:carriageway", []), sheet.get("width:paved_shoulder", [])
        if len(cws) >= 2 and len(pss) >= 2 and medians and not VUP_TITLE.search(title):
            built_up = "BUILT-UP" in title.upper() or "BUILT UP" in title.upper()
            key = "paved_carriageway_width_builtup_m" if built_up else "paved_carriageway_width_open_m"
            if key in std and ("EMBANKMENT" in title.upper() or built_up):
                paved = sum(f.value_num for f in cws[:2]) + sum(f.value_num for f in pss[:2]) + (medians[0].value_num - 610)
                need = std[key].value_num * 1000
                if abs(paved - need) > 1:
                    cw_bad.append(Finding(
                        check_id="TCSD-04", severity="Major", category="compliance",
                        title=f"{t}: paved width {paved / 1000:g} m ≠ Schedule B {std[key].value} m",
                        description="2 × carriageway + 2 × paved shoulder + median shyness does not equal the Schedule B paved width.",
                        evidence=[Evidence(source=cws[0].source, value=f"carriageway {cws[0].value} mm, paved shoulder {pss[0].value} mm, median {medians[0].value} mm"),
                                  Evidence(source=std[key].source, value=f"{std[key].value} m")],
                        requirement=f"Schedule B: {key.replace('_', ' ')}", suggested_action="Reconcile drawing widths with Schedule B.",
                        confidence=0.85))
    # median widths are checked by the YAML rules SB-MED-01/02; only the paved-width formula lives here
    return [_result("TCSD-04", "Paved carriageway width = Schedule B", cw_bad, "embankment and built-up sections")]


def check_pavement(drawings: dict, spec: list[Fact]) -> CheckResult:
    main = {f.attribute[6:]: f for f in spec if f.entity_id == "flexible:main_carriageway"}
    bad = []
    names = {"BC": "BC", "DBM": "DBM", "WMM": "REINFORCED WMM", "GSB": "GSB"}
    for t, facts in sorted(drawings.items()):
        sheet = _by(facts, lambda f: f.attribute)
        if "layer:BC" not in sheet:
            continue
        for layer, dname in names.items():
            if layer not in main:
                continue
            on_sheet = {int(f.value_num) for a in (f"layer:{dname}", f"layer:{layer}") for f in sheet.get(a, [])}
            if on_sheet and int(main[layer].value_num) not in on_sheet:
                src = sheet.get(f"layer:{dname}", sheet.get(f"layer:{layer}"))[0].source
                bad.append(Finding(
                    check_id="TCSD-05", severity="Major", category="cross_document",
                    title=f"{t}: main-carriageway {layer} {main[layer].value} mm (DPR) not shown on the drawing ({', '.join(map(str, sorted(on_sheet)))} mm)",
                    description="The pavement layer thickness on the cross-section differs from the DPR pavement composition.",
                    evidence=[Evidence(source=src, value=f"{layer}: {sorted(on_sheet)} mm"),
                              Evidence(source=main[layer].source, value=f"{layer} {main[layer].value} mm")],
                    requirement="Drawings must show the designed pavement composition",
                    suggested_action="Correct the layer call-out on the drawing or the DPR table."))
    return _result("TCSD-05", "Pavement layers on drawings = DPR composition", bad,
                   f"main carriageway {', '.join(f'{k} {v.value}' for k, v in main.items())}" if main else "no DPR pavement table found")


def check_dimension_arithmetic(drawings: dict) -> CheckResult:
    bad = []
    for t, facts in sorted(drawings.items()):
        for f in facts:
            if f.attribute.startswith("overall_check:") and f.confidence == 0.0:
                bad.append(Finding(
                    check_id="TCSD-06", severity="Advisory", category="arithmetic",
                    title=f"{t}: overall dimension {f.attribute.split(':')[1]} mm not equal to any run of the dimension chain",
                    description="The parts of the dimension chain do not add up to the overall dimension written above them. "
                                "This can also be a reading limitation; verify on the sheet.",
                    evidence=[Evidence(source=f.source, value=f.attribute.split(':')[1] + " mm")],
                    requirement="Dimension chain must add up to the overall dimension",
                    suggested_action="Verify the dimensions on the sheet.", confidence=0.4))
    n = sum(1 for fs in drawings.values() for f in fs if f.attribute.startswith("overall_check:"))
    return _result("TCSD-06", "Dimension chains add up to overall widths", bad, f"{n - len(bad)}/{n} overall dimensions reconciled")


def check_locations(sched: dict, drawings: dict) -> CheckResult:
    bad, compared = [], 0
    for t, facts in sorted(drawings.items()):
        locs = [f for f in facts if f.attribute == "location"]
        if not locs:
            continue
        compared += 1
        on_sheet = {(f.ch_from, f.ch_to): f for f in locs}
        totals = [f for f in facts if f.attribute == "location_total_m"]
        rows_sum = sum(f.value_num or 0 for f in locs)
        if totals and abs(totals[0].value_num - rows_sum) > 0.5:
            # The printed TOTAL is a self-check on the transcription: rows that do not add up mean either the
            # table is wrong or it was read incompletely. Raise one item for verification, not per-row omissions.
            bad.append(Finding(
                check_id="TCSD-07", severity="Advisory", category="arithmetic",
                title=f"{t} drawing location table: rows read add up to {rows_sum:g} m but TOTAL LENGTH is {totals[0].value} m",
                description=("Either the table on the drawing does not add up, or the image was not read completely. "
                             "Row-by-row comparison with the TCS Schedule is withheld until verified."),
                evidence=[Evidence(source=totals[0].source, value=f"TOTAL LENGTH {totals[0].value} m; {len(locs)} rows read")],
                requirement="Drawing location table = TCS Schedule", suggested_action="Verify the location table on the sheet.",
                confidence=0.4))
            continue
        in_sched = {(a, b): src for a, b, _, src in sched.get(t, {"ranges": []})["ranges"]}
        for (a, b), f in on_sheet.items():
            if (a, b) not in in_sched:
                bad.append(Finding(
                    check_id="TCSD-07", severity="Major", category="cross_document",
                    title=f"{t} drawing lists {fmt(a)}–{fmt(b)}, which the TCS Schedule does not assign to {t}",
                    description="The location table on the drawing and the TCS Schedule disagree.",
                    evidence=[Evidence(source=f.source, value=f.value)], requirement="Drawing location table = TCS Schedule",
                    suggested_action="Correct the location table or the schedule.", confidence=f.confidence))
            if f.value_num is not None and abs((b - a) - f.value_num) > 0.5:
                bad.append(Finding(
                    check_id="TCSD-07", severity="Minor", category="arithmetic",
                    title=f"{t} drawing: length {f.value_num:g} m for {fmt(a)}–{fmt(b)} should be {b - a} m",
                    description="Length in the drawing's location table does not match its chainages.",
                    evidence=[Evidence(source=f.source, value=f"{f.value}, {f.value_num:g} m")],
                    requirement="Arithmetic consistency", suggested_action="Correct the length.", confidence=f.confidence))
        for (a, b), src in in_sched.items():
            if (a, b) not in on_sheet:
                bad.append(Finding(
                    check_id="TCSD-07", severity="Major", category="cross_document",
                    title=f"TCS Schedule assigns {fmt(a)}–{fmt(b)} to {t}, but the {t} drawing's location table omits it",
                    description="The location table on the drawing and the TCS Schedule disagree.",
                    evidence=[Evidence(source=src, value=f"{t} {fmt(a)}–{fmt(b)}"), Evidence(source=locs[0].source, value="not listed")],
                    requirement="Drawing location table = TCS Schedule", suggested_action="Add the range to the drawing table.",
                    confidence=0.85))
    if not compared:
        return CheckResult("TCSD-07", "Drawing location tables = TCS Schedule", None,
                           "pending: location tables are images; run `python -m dpr_review vision`")
    return _result("TCSD-07", "Drawing location tables = TCS Schedule", bad, f"{compared} drawing location tables compared")


def run(con) -> list[CheckResult]:
    drawings = _by(db.load_facts(con, entity_type="tcs_drawing"), lambda f: f.entity_id)
    sched = _schedule_types(db.load_facts(con, entity_type="tcs_range"))
    std = {f.attribute: f for f in db.load_facts(con, entity_type="standard")}
    results = [check_coverage(sched, drawings), check_side_roads(sched, drawings)]
    results += check_widths_vs_schedule_b(drawings, std)
    results += [check_pavement(drawings, db.load_facts(con, entity_type="pavement_spec")),
                check_dimension_arithmetic(drawings), check_locations(sched, drawings)]
    return results
