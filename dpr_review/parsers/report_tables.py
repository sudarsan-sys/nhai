"""Generic table readers for report documents (DPR main report and similar):

* pavement composition tables  -> pavement_spec facts  (layer thickness per carriageway type)
* structure count tables       -> structure_count facts (key-features table and structure summary table)
"""
from __future__ import annotations

import json
import re

from ..models import Fact, SourceRef

METHOD = "parser:report_tables"
MM_RE = re.compile(r"^(\d{2,3})\s*mm$", re.I)
NOS_RE = re.compile(r"^(\d{1,4})\s*(?:nos?\.?)?(?:\s*\(.*\))?$", re.I)

LAYERS = [  # (canonical, pattern on the row label)
    ("BC", r"^bc\b|bituminous\s+concrete"), ("DBM", r"^dbm\b|dense\s+bituminous"),
    ("WMM", r"wmm|wet\s+mix"), ("GSB", r"^gsb\b|granular\s+sub"), ("SUBGRADE", r"^subgrade"),
    ("PQC", r"pqc|pavement\s+quality"), ("DLC", r"dlc|dry\s+lean"),
]
COLUMNS = [("main_carriageway", r"main\s+carriageway"), ("service_road", r"service\s+road|slip\s+road")]
STRUCTURES = [
    ("flyover", r"flyovers?$"), ("major_bridge", r"major\s+bridges?$"), ("minor_bridge", r"minor\s+bridges?$"),
    ("vup", r"^vup$|^vehicular\s+underpass"), ("lvup", r"^lvup$|light\s+vehicular\s+underpass"),
    ("pup", r"^pup$|pedestrian\s+underpass"), ("box_culvert", r"box\s+culverts?$"),
    ("pipe_culvert", r"pipe\s+culverts?$"), ("fob", r"^fob$|foot\s+over\s+bridge"),
]


def _canon(label: str, table: list[tuple[str, str]]) -> str | None:
    label = " ".join(label.split()).strip().lower()
    return next((name for name, rx in table if re.search(rx, label)), None)


def _pavement(rows, src, facts):
    header = " ".join(" ".join(c for c in r if c) for r in rows[:3]).lower()
    cols = [name for name, rx in COLUMNS if re.search(rx, header)]
    if not cols:
        return
    kind = "rigid" if any(_canon(next((c for c in r if c), ""), LAYERS) == "PQC" for r in rows) else "flexible"
    for r in rows:
        label = next((c for c in r if c and not MM_RE.match(c.strip())), "")
        layer = _canon(label, LAYERS)
        values = [int(MM_RE.match(c.strip())[1]) for c in r if c and MM_RE.match(c.strip())]
        if not layer or not values:
            continue
        for col, v in zip(cols, values):  # values appear left-to-right in header column order
            facts.append(Fact(entity_type="pavement_spec", entity_id=f"{kind}:{col}", attribute=f"layer:{layer}",
                              value=str(v), value_num=v, unit="mm", source=src, method=METHOD))


def _structures(rows, src, facts):
    header = [c.lower() for c in rows[0]] if rows else []
    total_col = next((i for i, c in enumerate(header) if c.strip() == "total"), None)
    retain_col = next((i for i, c in enumerate(header) if c.strip() == "retain"), None)
    kind = "summary" if total_col is not None else "key_features"
    for r in rows:
        cells = [c for c in r if c]
        struct = next((_canon(c, STRUCTURES) for c in cells if _canon(c, STRUCTURES)), None)
        if not struct:
            continue
        if kind == "summary":
            total = NOS_RE.match((r[total_col] if total_col < len(r) else "").strip())
            if not total:
                continue
            retain = NOS_RE.match((r[retain_col] if retain_col is not None and retain_col < len(r) else "").strip())
            facts.append(Fact(entity_type="structure_count", entity_id=f"summary:{struct}", attribute="total",
                              value=total[1], value_num=int(total[1]), unit="nos", source=src, method=METHOD))
            facts.append(Fact(entity_type="structure_count", entity_id=f"summary:{struct}", attribute="retained",
                              value=retain[1] if retain else "0", value_num=int(retain[1]) if retain else 0,
                              unit="nos", source=src, method=METHOD))
        else:
            value = next((NOS_RE.match(c.strip()) for c in reversed(cells) if NOS_RE.match(c.strip())), None)
            if value and re.search(r"nos", " ".join(cells), re.I):
                facts.append(Fact(entity_type="structure_count", entity_id=f"key_features:{struct}", attribute="count",
                                  value=value[1], value_num=int(value[1]), unit="nos", source=src, method=METHOD))


def parse(con, doc_id: int, filename: str) -> list[Fact]:
    facts: list[Fact] = []
    q = ("SELECT t.page_no, t.table_no, t.bbox, t.rows, p.chapter FROM tables_ t JOIN pages p "
         "ON p.doc_id=t.doc_id AND p.page_no=t.page_no WHERE t.doc_id=? ORDER BY t.page_no, t.table_no")
    for t in con.execute(q, (doc_id,)).fetchall():
        rows = [[(c or "") for c in r] for r in json.loads(t["rows"])]
        src = SourceRef(doc_id=doc_id, file=filename, page=t["page_no"], bbox=json.loads(t["bbox"]),
                        chapter=t["chapter"], table=f"table {t['table_no']} on p.{t['page_no']}")
        _pavement(rows, src, facts)
        _structures(rows, src, facts)
    return facts
