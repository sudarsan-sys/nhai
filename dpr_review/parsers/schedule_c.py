"""Schedule C (project facilities): chainage-wise facility lists under numbered headings
(truck lay-byes, bus shelters, toll plaza ...), plus chainage ranges stated in remarks."""
from __future__ import annotations

import json
import re

from ..models import Fact, SourceRef
from ..normalize.chainage import find_chainages, fmt, parse_chainage
from .schedule_b import CH_CELL, HEADING_RE, _doc_order

METHOD = "parser:schedule_c"
SIDE = re.compile(r"^(LHS|RHS|BOTH)$", re.I)


def _slug(text: str) -> str:
    text = re.sub(r"\(.*?\)", "", text)
    return re.sub(r"[^a-z]+", "_", text.lower()).strip("_")[:40] or "facility"


def parse(con, doc_id: int, filename: str) -> list[Fact]:
    facts: list[Fact] = []
    heading = None
    for page_no, _, kind, it in _doc_order(con, doc_id):
        if kind == "block":
            text = " ".join(it["text"].split())
            if (m := HEADING_RE.match(text)) and len(text) <= 70 and " shall " not in f" {text.lower()} ":
                heading = _slug(m[2])
            continue
        rows = [[(c or "").strip() for c in r] for r in json.loads(it["rows"])]
        src0 = SourceRef(doc_id=doc_id, file=filename, page=page_no, bbox=json.loads(it["bbox"]),
                         chapter=it["chapter"], table=f"table {it['table_no']} on p.{page_no}")
        for r in rows:
            cells = [c for c in r if c]
            if not cells or not cells[0].isdigit():
                continue
            src = src0.model_copy(update={"cell": f"Sr. {cells[0]}"})
            chs = [c for c in cells if CH_CELL.match(c)]
            side = next((c.upper() for c in cells if SIDE.match(c)), None)
            if chs:
                a = parse_chainage(chs[0])
                b = parse_chainage(chs[1]) if len(chs) > 1 else a
                facts.append(Fact(entity_type="facility", entity_id=f"{heading or 'facility'}@{fmt(a)}{('-' + side) if side else ''}",
                                  attribute="type", value=heading or "facility", ch_from=a, ch_to=b,
                                  source=src, method=METHOD))
            else:  # chainages inside a remark, e.g. "between Ch 140+840 to Ch 141+840"
                found = find_chainages(" ".join(cells))
                if len(found) >= 2:
                    a, b = found[0][0], found[1][0]
                    facts.append(Fact(entity_type="facility", entity_id=f"{_slug(cells[1]) if len(cells) > 1 else 'item'}@{fmt(a)}",
                                      attribute="type", value=_slug(cells[1]) if len(cells) > 1 else "item",
                                      ch_from=a, ch_to=b, source=src, method=METHOD))
    return facts
