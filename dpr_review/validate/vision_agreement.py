"""Layer C: agreement between the vector drawing reader (Layer A) and the independent vision read (Layer B).

* TCSD-08 reports sheets where the two readings disagree (a check on the system itself: such values are not
  trusted until an officer looks at the sheet).
* corroborate() strengthens or weakens drawing-based findings: if the vision read independently sees the same
  dimension, the finding gets that as extra evidence and higher confidence; if it sees something else, the
  finding is pushed to "verify first".
"""
from __future__ import annotations

import re
from collections import defaultdict

from .. import db
from ..models import Evidence, Fact, Finding
from .checks import CheckResult

SIDE = ("slip_road", "service_road", "connecting_road")


def _sheets(con) -> tuple[dict, dict]:
    vec, vis = defaultdict(list), defaultdict(list)
    for f in db.load_facts(con, entity_type="tcs_drawing"):
        vec[f.entity_id].append(f)
    for f in db.load_facts(con, entity_type="tcs_vision"):
        vis[f.entity_id].append(f)
    return vec, vis


def _vec_side(fs: list[Fact]) -> set[int]:
    return {int(f.value_num) for f in fs if f.attribute.startswith("width:") and f.attribute[6:] in SIDE}


def _vis_side(fs: list[Fact]) -> set[int]:
    return {int(f.value_num) for f in fs if f.attribute.startswith("side_road:")}


def _vec_one(fs, attr) -> set[int]:
    return {int(f.value_num) for f in fs if f.attribute == attr and f.value_num}


def _vis_one(fs, attr) -> set[int]:
    return {int(f.value_num) for f in fs if f.attribute == attr and f.value_num}


def compare(vec_fs: list[Fact], vis_fs: list[Fact]) -> list[tuple[str, set, set]]:
    """[(quantity, vector values, vision values)] for every quantity both readers report and that differ."""
    out = []
    pairs = [("side-road widths", _vec_side(vec_fs), _vis_side(vis_fs)),
             ("median width", _vec_one(vec_fs, "width:median"), _vis_one(vis_fs, "median_width_mm")),
             ("carriageway width", _vec_one(vec_fs, "width:carriageway"), _vis_one(vis_fs, "carriageway_width_mm"))]
    for name, a, b in pairs:
        if name == "carriageway width":
            a = {v for v in a if v >= 3500}  # flyover sheets also carry 500 mm crash-barrier widths
        if a and b and not (a & b if name == "carriageway width" else a == b):
            out.append((name, a, b))
        elif bool(a) != bool(b) and name == "side-road widths":
            out.append((name, a, b))
    return out


def check(con) -> CheckResult:
    vec, vis = _sheets(con)
    if not vis:
        return CheckResult("TCSD-08", "Vector reading = independent vision reading", None,
                           "pending: run `python -m dpr_review vision`")
    bad, n = [], 0
    for t in sorted(set(vec) & set(vis)):
        n += 1
        for name, a, b in compare(vec[t], vis[t]):
            bad.append(Finding(
                check_id="TCSD-08", severity="Advisory", category="extraction_qa",
                title=f"{t}: {name} read as {sorted(a) or 'none'} by the vector reader but {sorted(b) or 'none'} by the vision reader",
                description="The two independent readings of this sheet disagree. Values from it are not relied on "
                            "until the sheet is checked.",
                evidence=[Evidence(source=vec[t][0].source.model_copy(update={"bbox": None}), value=f"vector: {sorted(a)}"),
                          Evidence(source=vis[t][0].source, value=f"vision: {sorted(b)}")],
                requirement="Two independent readings must agree before a drawing value is used",
                suggested_action="Read the dimension on the sheet and confirm.", confidence=0.5))
    return CheckResult("TCSD-08", "Vector reading = independent vision reading", not bad,
                       f"{n - len({f.title.split(':')[0] for f in bad})}/{n} sheets fully agree", bad)


def corroborate(con, findings: list[Finding]) -> None:
    """In place: adjust drawing side-road findings using the vision read of the same sheet."""
    vec, vis = _sheets(con)
    for f in findings:
        if not (f.group or "").startswith("side_road:"):
            continue
        t = f.group.split(":", 1)[1]
        if t not in vis:
            continue
        a, b = _vec_side(vec.get(t, [])), _vis_side(vis[t])
        src = vis[t][0].source
        if a and a == b:
            f.evidence.append(Evidence(source=src, value=f"independent vision read of the sheet: side road {', '.join(f'{w} mm' for w in sorted(b))}",
                                       note="Layer B confirms Layer A"))
            f.confidence = max(f.confidence, 0.97)
        elif b:
            f.evidence.append(Evidence(source=src, value=f"vision read disagrees: side road {', '.join(f'{w} mm' for w in sorted(b))}"))
            f.confidence = min(f.confidence, 0.6)
