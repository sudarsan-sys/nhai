"""Schedule B (scope of the project).

* standards stated as clauses (widths, speeds, CBR range, design period)
* clearance requirement table (VUP / LVUP / SVUP vertical and horizontal clearance)
* structure lists under the "2.9.x <type>" headings (chainage, span arrangement, clearance, remarks)
* the chainage-wise TCS table (a copy of the TCS Schedule inside Schedule B)
* service / slip road tables (chainage, LHS / RHS length, paved width, TCS)
"""
from __future__ import annotations

import json
import re

from ..models import Fact, SourceRef
from ..normalize.chainage import fmt, parse_chainage
from .project_facts import _bbox, _page_text

METHOD = "parser:schedule_b"
NUM = r"(\d+(?:\.\d+)?)"
CH_CELL = re.compile(r"^\d{1,3}\+\d{3}$")
TCS_CELL = re.compile(r"\bTCS\s*-\s*\d{1,2}[A-Z]?\b", re.I)
NUM_CELL = re.compile(r"^\d+(?:\.\d+)?$")
SPAN_RE = re.compile(r"(\d+)\s*[xX×]\s*(\d+(?:\.\d+)?)")

# (attribute, unit, regex) — each regex captures the value in group 1
RULES: list[tuple[str, str, re.Pattern]] = [
    ("paved_carriageway_width_open_m", "m",
     re.compile(rf"paved\s+carriageway\s+shall\s+be\s+{NUM}\s*met(?:re|er)\s+for\s+four", re.I)),
    ("paved_carriageway_width_builtup_m", "m",
     re.compile(rf"built[\s-]*up\s+sections?[^.]{{0,40}}?paved\s+carriageway\s+shall\s+be\s+{NUM}\s*met", re.I)),
    ("median_width_njcb_m", "m",
     re.compile(rf"width\s+of\s+median\s+including\s+kerb\s+shyness[^.]{{0,30}}?shall\s+be\s+{NUM}\s*m\b", re.I)),
    ("median_width_underpass_m", "m",
     re.compile(rf"underpasses?\s+and\s+their\s+approaches,?\s+the\s+width\s+of\s+median\s+shall\s+be\s+{NUM}\s*m\b", re.I)),
    ("paved_shoulder_width_open_m", "m",
     re.compile(rf"open\s+country,?\s+paved\s+shoulders?\s+of\s+{NUM}\s*m\b", re.I)),
    ("design_speed_kmph", "kmph", re.compile(rf"design\s+speed\s+of\s+{NUM}\s*kmph", re.I)),
    ("design_speed_min_kmph", "kmph", re.compile(rf"design\s+speed\s+of\s+at\s+least\s+{NUM}\s*kmph", re.I)),
    ("side_slope_max_h", "H:1V", re.compile(r"side\s+slopes?\s+shall\s+not\s+be\s+steeper\s+than\s+(\d+(?:\.\d+)?)\s*H\s*:\s*1\s*V", re.I)),
    ("subgrade_cbr_min_pct", "%", re.compile(rf"minimum\s+subgrade\s+CBR\s+of\s+{NUM}\s*%", re.I)),
    ("subgrade_cbr_max_pct", "%", re.compile(rf"maximum\s+subgrade\s+CBR\s+of\s+{NUM}\s*%", re.I)),
    ("flexible_design_period_min_years", "years",
     re.compile(rf"flexible\s+pavement\s+shall\s+be\s+designed\s+for\s+a\s+minimum\s+design\s+period\s+of\s+{NUM}\s*years", re.I)),
]
CLAUSE_RE = re.compile(r"(\d+(?:\.\d+){1,3})\s*$")

# structure headings "2.9.2 Vehicle Underpasses (VUP)" -> type
HEADING_RE = re.compile(r"^(\d+(?:\.\d+){1,3})\s+(.{3,90})$")
STRUCT_TYPES = [
    ("vop", r"overpass|\bvop\b"), ("svup", r"small\s+vehicle|\bsvup\b"), ("lvup", r"light\s+vehicle|\blvup\b"),
    ("vup", r"vehicle\s+underpass|\bvup\b"), ("pup", r"pedestrian|cattle|\bpup\b|\bcup\b"),
    ("interchange", r"interchange"), ("flyover", r"flyover"), ("rob", r"\brob\b|railway\s+over"),
    ("major_bridge", r"major\s+bridge"), ("minor_bridge", r"minor\s+bridge"),
    ("box_culvert", r"box\s+culvert"), ("pipe_culvert", r"pipe\s+culvert"), ("culvert", r"culvert"),
    ("bridge", r"bridge"),
]
CLEARANCE_ROW = re.compile(r"\((VUP|LVUP|SVUP)\)", re.I)


def _struct_type(text: str) -> str | None:
    t = text.lower()
    return next((name for name, rx in STRUCT_TYPES if re.search(rx, t)), None)


def _clauses(con, doc_id, filename) -> list[Fact]:
    facts, seen = [], set()
    for p in con.execute("SELECT page_no, chapter FROM pages WHERE doc_id=? ORDER BY page_no", (doc_id,)).fetchall():
        blocks = con.execute("SELECT text, bbox FROM blocks WHERE doc_id=? AND page_no=? AND is_boilerplate=0 "
                             "ORDER BY block_no", (doc_id, p["page_no"])).fetchall()
        text, spans = _page_text(blocks)
        for attr, unit, rx in RULES:
            if attr in seen:
                continue
            if m := rx.search(text):
                seen.add(attr)
                clause = CLAUSE_RE.search(text[max(0, m.start() - 12):m.start()])
                src = SourceRef(doc_id=doc_id, file=filename, page=p["page_no"], bbox=_bbox(spans, *m.span()),
                                chapter=p["chapter"], cell=f"cl. {clause[1]}" if clause else None)
                facts.append(Fact(entity_type="standard", entity_id="schedule_b", attribute=attr, value=m[1],
                                  value_num=float(m[1]), unit=unit, source=src, method=METHOD))
    return facts


def _doc_order(con, doc_id):
    """Blocks (outside tables) and tables of the document in reading order."""
    items = []
    tables = con.execute("SELECT t.page_no, t.table_no, t.bbox, t.rows, p.chapter FROM tables_ t JOIN pages p "
                         "ON p.doc_id=t.doc_id AND p.page_no=t.page_no WHERE t.doc_id=?", (doc_id,)).fetchall()
    tboxes: dict[int, list] = {}
    for t in tables:
        bb = json.loads(t["bbox"])
        tboxes.setdefault(t["page_no"], []).append(bb)
        items.append((t["page_no"], bb[1], "table", t))
    for b in con.execute("SELECT page_no, bbox, text FROM blocks WHERE doc_id=? AND is_boilerplate=0", (doc_id,)):
        bb = json.loads(b["bbox"]) if b["bbox"] else [0, 0, 0, 0]
        cy = (bb[1] + bb[3]) / 2
        if any(t[0] <= (bb[0] + bb[2]) / 2 <= t[2] and t[1] <= cy <= t[3] for t in tboxes.get(b["page_no"], [])):
            continue
        items.append((b["page_no"], bb[1], "block", b))
    items.sort(key=lambda i: (i[0], i[1]))
    return items


def _tables(con, doc_id, filename) -> list[Fact]:
    facts: list[Fact] = []
    heading_type = None
    for page_no, _, kind, it in _doc_order(con, doc_id):
        if kind == "block":
            text = " ".join(it["text"].split())
            if (m := HEADING_RE.match(text)) and len(text) <= 70 and " shall " not in f" {text.lower()} ":
                # junction / intersection headings are not structure lists even if they mention interchanges
                heading_type = None if re.search(r"intersection|junction", m[2], re.I) else _struct_type(m[2])
            continue
        rows = [[(c or "").strip() for c in r] for r in json.loads(it["rows"])]
        header = " ".join(" ".join(r) for r in rows[:5]).lower()
        src0 = SourceRef(doc_id=doc_id, file=filename, page=page_no, bbox=json.loads(it["bbox"]),
                         chapter=it["chapter"], table=f"table {it['table_no']} on p.{page_no}")

        for r in rows:
            cells = [c for c in r if c]
            if not cells:
                continue
            # clearance requirement table: "Vehicular Underpass (VUP) | 5.50 | 20.00"
            if (m := CLEARANCE_ROW.search(cells[0])) and len(cells) >= 3 and all(NUM_CELL.match(c) for c in cells[1:3]):
                t = m[1].lower()
                for attr, v in ((f"{t}_vertical_clearance_m", cells[1]), (f"{t}_horizontal_clearance_m", cells[2])):
                    facts.append(Fact(entity_type="standard", entity_id="schedule_b", attribute=attr, value=v,
                                      value_num=float(v), unit="m", source=src0, method=METHOD))
                continue
            chs = [c for c in cells if CH_CELL.match(c)]
            tcs = next((TCS_CELL.search(c)[0].upper().replace(" ", "") for c in cells if TCS_CELL.search(c)), None)
            sr = cells[0] if cells[0].isdigit() else None
            if not chs or not sr:
                continue
            src = src0.model_copy(update={"cell": f"Sr. {sr}"})

            if "tcs no" in header and "description" in header and len(chs) == 2 and tcs:
                a, b = parse_chainage(chs[0]), parse_chainage(chs[1])
                after = cells[cells.index(chs[1]) + 1:]
                length = next((float(c) for c in after if NUM_CELL.match(c)), None)
                base = dict(entity_type="tcs_range_schb", entity_id=f"row-{int(sr):03d}", ch_from=a, ch_to=b,
                            source=src, method=METHOD)
                facts += [Fact(attribute="tcs_type", value=tcs, **base),
                          Fact(attribute="length_m", value=str(length), value_num=length, unit="m", **base)]
            elif "paved" in header and "width" in header and len(chs) == 2 and "separator" not in header:
                a, b = parse_chainage(chs[0]), parse_chainage(chs[1])
                after = [c for c in cells[cells.index(chs[1]) + 1:] if c != tcs]
                nums = [c for c in after if NUM_CELL.match(c) or c == "-"]
                width = next((c for c in after if re.search(r"\d+\.\d+", c)), None)
                lhs, rhs = (nums + ["-", "-"])[:2]
                total = next((c for c in reversed(after) if NUM_CELL.match(c) and "." not in c), None)
                base = dict(entity_type="side_road", entity_id=f"{fmt(a)}-{fmt(b)}", ch_from=a, ch_to=b,
                            source=src, method=METHOD)
                facts += [Fact(attribute="tcs_type", value=tcs or "", **base),
                          Fact(attribute="width_text", value=width or "", **base),
                          Fact(attribute="lhs_length_m", value=lhs, value_num=float(lhs) if NUM_CELL.match(lhs) else 0, unit="m", **base),
                          Fact(attribute="rhs_length_m", value=rhs, value_num=float(rhs) if NUM_CELL.match(rhs) else 0, unit="m", **base)]
                if total:
                    facts.append(Fact(attribute="total_length_m", value=total, value_num=float(total), unit="m", **base))
            elif heading_type and len(chs) == 1:
                a = parse_chainage(chs[0])
                span_cell = next((c for c in cells if SPAN_RE.search(c)), None)
                spans = SPAN_RE.findall(span_cell) if span_cell else []  # only within one cell, never across cells
                base = dict(entity_type="structure", entity_id=f"{heading_type}@{fmt(a)}", ch_from=a, ch_to=a,
                            source=src, method=METHOD)
                facts.append(Fact(attribute="type", value=heading_type, **base))
                if spans:
                    facts += [Fact(attribute="span_arrangement", value=span_cell, **base),
                              Fact(attribute="clear_span_m", value=str(max(float(s) for _, s in spans)),
                                   value_num=max(float(s) for _, s in spans), unit="m", **base),
                              Fact(attribute="total_span_m", value=str(sum(int(n) * float(s) for n, s in spans)),
                                   value_num=sum(int(n) * float(s) for n, s in spans), unit="m", **base)]
                    after = cells[cells.index(span_cell) + 1:]
                    vc = next((c for c in after if NUM_CELL.match(c) and float(c) <= 10), None)
                    if vc and heading_type in ("vup", "lvup", "svup", "pup", "vop"):
                        facts.append(Fact(attribute="vertical_clearance_m", value=vc, value_num=float(vc), unit="m", **base))
                if tcs:
                    facts.append(Fact(attribute="tcs_type", value=tcs, **base))
                remark = cells[-1] if not NUM_CELL.match(cells[-1]) and not TCS_CELL.search(cells[-1]) else ""
                if remark:
                    facts.append(Fact(attribute="remarks", value=remark, **base))
    return facts


def parse(con, doc_id: int, filename: str) -> list[Fact]:
    return _clauses(con, doc_id, filename) + _tables(con, doc_id, filename)
