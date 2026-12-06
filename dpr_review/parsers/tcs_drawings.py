"""Layer A drawing reader for Typical Cross Section (TCS) sheets: vector text + positions, no model needed.

Per sheet it extracts
  * TCS id and title (title block)
  * the main horizontal dimension chain (e.g. 2000 · 1000 · 1500 · 7000 · 1610 · 7000 …) with an element
    label for each dimension (nearest label just below the chain)
  * overall dimensions written above the chain (formation width, PROW) and whether the chain adds up to them
  * pavement layer call-outs ("40 mm BC", "250 mm REINFORCED WMM" …)
  * camber / side-slope annotations

Sheets are stored rotated (/Rotate 270), so every word box is mapped to display coordinates first.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import pymupdf

from ..extract.visible import visible_blocks, visible_text, visible_words
from ..models import Fact, SourceRef
from ..normalize.units import clean_text

METHOD = "parser:tcs_drawings"
NUM_RE = re.compile(r"^\d{3,5}$")
FUSED_RE = re.compile(r"^([A-Z]{4,})(\d{3,5})$")
TCS_RE = re.compile(r"\bTCS\s*-\s*(\d{1,2})\s*(?:\(\s*([A-Z])\s*\)|([A-Z])\b)?")  # TCS-8 (A), TCS- 9 (B), TCS-7A
TITLE_RE = re.compile(r"TCS\s+LOCATION:\s*\n\s*\d*\s*\n(.*?)(?:\n\s*(?:1\)|NOTES)|\s*\Z)", re.DOTALL)
LOC_ROW_RE = re.compile(r"^(\d{1,2})\n(\d{1,3}\+\d{3})\n(\d{1,3}\+\d{3})\n(\d{1,5})$", re.MULTILINE)
LOC_TOTAL_RE = re.compile(r"TOTAL\s+LENGTH\s+(\d{1,6})", re.IGNORECASE)
CBR_RE = re.compile(r"EFFECTIVE\s+CBR\s+OF\s+(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)
LAYER_RE = re.compile(
    r"(\d{2,3})\s*mm\s+((?:REINFORCED\s+)?(?:BC|DBM|WMM|GSB|DLC|PQC|BM|SDBC|SUBGRADE|SOIL\s+REPLACEMENT|BITUMINOUS\s+CONCRETE))",
    re.IGNORECASE)
CAMBER_RE = re.compile(r"CAMBER\s*(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)
SLOPE_RE = re.compile(r"\b(\d(?:\.\d)?)\s*H\s*:\s*[1I]\s*V\b", re.IGNORECASE)

# element label vocabulary: first word on the drawing -> canonical element name
ELEMENTS = {
    "CARRIAGEWAY": "carriageway", "CARRIGEWAY": "carriageway", "MEDIAN": "median",
    "PAVED": "paved_shoulder", "EARTHEN": "earthen_shoulder", "UTILITY": "utility_corridor",
    "SERVICE": "service_road", "SLIP": "slip_road", "FOOTPATH": "footpath", "DRAIN": "drain",
    "CYCLE": "cycle_track", "BUS": "bus_bay", "CONNECTING": "connecting_road", "SEPARATOR": "separator",
    "SHY": "shy",
}
SIDE_ROADS = {"slip_road", "service_road", "connecting_road"}
ROW_TOL = 2.5          # pt: numbers on one dimension line share a baseline
LABEL_BAND = 60        # pt below the chain where element labels are searched
LABEL_ABOVE = 12       # labels may also sit just above the dimension line (e.g. MEDIAN)


def _display_words(page: pymupdf.Page) -> list[tuple[float, float, float, float, str]]:
    m = page.rotation_matrix
    out = []
    for w in visible_words(page):  # zero-size (never rendered) CAD text is excluded
        r = pymupdf.Rect(w[:4]) * m
        fused = FUSED_RE.match(w[4])  # CAD export sometimes fuses a label and its dimension: "CARRIAGEWAY7000"
        if fused:
            # The word box is the union of *rendered* glyphs only. When the label part is zero-size (hidden) the
            # box is just the number, so the number keeps the whole box; the label is dropped, because a visible
            # label is always also present as its own word.
            out.append((r.x0, r.y0, r.x1, r.y1, fused[2]))
            continue
        out.append((r.x0, r.y0, r.x1, r.y1, w[4]))
    return out


def _rows_of_numbers(words) -> list[list[tuple[float, float, int]]]:
    """Group dimension numbers into horizontal rows: [(x_center, y_top, value)].

    Rows are keyed on the *top* of the text (aligned along a dimension line whatever the box height) and each
    number joins the *nearest* row within tolerance, not the first one found."""
    nums = sorted(((w[0] + w[2]) / 2, w[1], int(w[4])) for w in words if NUM_RE.match(w[4]))
    rows: dict[float, list] = defaultdict(list)
    for x, y, v in sorted(nums, key=lambda n: n[1]):
        near = [k for k in rows if abs(k - y) <= ROW_TOL]
        key = min(near, key=lambda k: abs(k - y)) if near else y
        rows[key].append((x, y, v))
    return [sorted(r) for r in rows.values()]


def _contiguous_sums(values: list[int]) -> dict[int, tuple[int, int]]:
    sums = {}
    for i in range(len(values)):
        s = 0
        for j in range(i, len(values)):
            s += values[j]
            sums.setdefault(s, (i, j))
    return sums


def read_sheet(page: pymupdf.Page) -> dict:
    words = _display_words(page)
    text = visible_text(page)
    flat = clean_text(text)

    ids = Counter(f"TCS-{n}{(a or b).upper()}" for n, a, b in TCS_RE.findall(flat))
    title = None
    if m := TITLE_RE.search(text):
        title = clean_text(m[1])
    for b in ([] if title else [(*bb, t) for bb, t, _ in visible_blocks(page)]):
        t = clean_text(b[4])
        if t.startswith(":") and ("LANE" in t.upper() or "SECTION" in t.upper() or "APPROACH" in t.upper()):
            title = t.lstrip(": ").strip()
            break

    # dimension chains = rows of numbers with element labels just above/below them
    labels = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2, ELEMENTS[w[4].upper()]) for w in words if w[4].upper() in ELEMENTS]
    chains = []
    for row in _rows_of_numbers(words):
        y = row[0][1]
        near = [l for l in labels if -LABEL_ABOVE < l[1] - y <= LABEL_BAND]
        if len(row) < 2 or not near:
            continue
        elements = []
        for x, _, v in row:
            lx, _, lname = min(near, key=lambda l: abs(l[0] - x))
            dist = abs(lx - x)
            elements.append({"x": x, "width_mm": v, "element": lname if dist < 150 else None,
                             "confidence": round(max(0.3, 1 - dist / 150), 2) if dist < 150 else 0.2,
                             "how": "nearest label"})
        # Structural inference: these drawings often leave the median unlabelled in the dimension chain. A weakly
        # labelled element flanked by carriageways on both sides is the median (recorded as inferred).
        for i in range(1, len(elements) - 1):
            e = elements[i]
            # wider than a shy strip (≤ 500) and narrower than a lane: cannot be a carriageway or a shy strip
            weak = e["confidence"] < 0.5 or (e["element"] in ("carriageway", "shy") and 1000 <= e["width_mm"] < 3500)
            if weak and elements[i - 1]["element"] == "carriageway" and elements[i + 1]["element"] == "carriageway":
                e.update(element="median", confidence=0.8, how="inferred: between two carriageways")
        chains.append({"y": y, "elements": elements})
    chains.sort(key=lambda c: c["y"])
    main = max(chains, key=lambda c: sum(e["element"] in ("carriageway", "median") for e in c["elements"]), default=None)
    elements = [e for c in chains for e in c["elements"]]

    # overall dimensions: numbers above a chain; check whether a contiguous run of the chain right below adds up
    overall = []
    prow_words = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) for w in words if w[4].upper() == "PROW"]
    max_part = max((e["width_mm"] for e in elements), default=0)
    for row in _rows_of_numbers(words):
        for x, y, v in row:
            if v <= max_part or not chains:
                continue
            is_prow = any(abs(px - x) < 80 and abs(py - y) < 25 for px, py in prow_words)
            below = [c for c in chains if c["y"] > y + ROW_TOL]
            if not below and not is_prow:
                continue
            match = None
            if not is_prow:
                for c in below[:2]:  # nearest chains under the overall dimension
                    vals = [e["width_mm"] for e in c["elements"]]
                    if (span := _contiguous_sums(vals).get(v)) is not None:
                        match = [c["elements"][span[0]]["element"], c["elements"][span[1]]["element"]]
                        break
            overall.append({"value_mm": v, "label": "PROW" if is_prow else "overall width",
                            "chain_sum_matches": None if is_prow else match is not None, "chain_span": match})

    # location table on the sheet: rows "n  from  to  length" + TOTAL LENGTH
    locations = [(int(a), int(b), int(c)) for a, b, c in
                 ((m[2].replace("+", ""), m[3].replace("+", ""), m[4]) for m in LOC_ROW_RE.finditer(text))]
    total = LOC_TOTAL_RE.search(flat)

    layers = Counter((int(m[1]), " ".join(m[2].upper().split())) for m in LAYER_RE.finditer(flat))
    # box of the title (union of the visible text blocks that make it up), unrotated page coordinates
    title_bbox = None
    if title:
        for bb, t, _ in visible_blocks(page):
            t = clean_text(t)
            # a block must carry a real share of the title; short labels like "CONNECTING ROAD" also occur in it
            if len(t) >= max(8, 0.3 * len(title)) and t in title:
                r = pymupdf.Rect(bb)
                title_bbox = r if title_bbox is None else title_bbox | r
    return {
        "tcs_ids": ids.most_common(), "title": title, "elements": elements, "overall": overall,
        "title_bbox": [round(v, 1) for v in title_bbox] if title_bbox else None,
        "main_chain": main["elements"] if main else [],
        "locations": locations, "location_total_m": int(total[1]) if total else None,
        "layers": sorted(layers.items(), key=lambda kv: -kv[1]),
        "cambers": sorted({float(c) for c in CAMBER_RE.findall(flat)}),
        "side_slopes": sorted({f"{s}H:1V" for s in SLOPE_RE.findall(flat)}),
        "cbr_pct": sorted({float(c) for c in CBR_RE.findall(flat)}),
    }


def parse(doc_id: int, path: str, filename: str) -> list[Fact]:
    facts: list[Fact] = []
    with pymupdf.open(path) as doc:
        for page in doc:
            sheet = read_sheet(page)
            if not sheet["tcs_ids"]:
                continue
            tcs = sheet["tcs_ids"][0][0]
            src = SourceRef(doc_id=doc_id, file=filename, page=page.number + 1, table=f"drawing {tcs}")

            def add(attr, value, num=None, unit=None, conf=1.0, ent=tcs):
                facts.append(Fact(entity_type="tcs_drawing", entity_id=ent, attribute=attr, value=str(value),
                                  value_num=num, unit=unit, source=src, method=METHOD, confidence=conf))

            facts.append(Fact(entity_type="tcs_drawing", entity_id=tcs, attribute="title", value=sheet["title"] or "",
                              source=src.model_copy(update={"bbox": sheet["title_bbox"], "cell": "title block"}),
                              method=METHOD))
            for i, e in enumerate(sheet["elements"]):
                add(f"width:{e['element'] or 'unknown'}", e["width_mm"], e["width_mm"], "mm", e["confidence"])
            for a, b, length in sheet["locations"]:
                facts.append(Fact(entity_type="tcs_drawing", entity_id=tcs, attribute="location", value=f"{a}-{b}",
                                  value_num=length, unit="m", ch_from=a, ch_to=b, source=src, method=METHOD))
            if sheet["location_total_m"] is not None:
                add("location_total_m", sheet["location_total_m"], sheet["location_total_m"], "m")
            for o in sheet["overall"]:
                add(f"overall:{o['label']}", o["value_mm"], o["value_mm"], "mm",
                    0.6 if o["chain_sum_matches"] is False else 1.0)
                if o["chain_sum_matches"] is not None:
                    add(f"overall_check:{o['value_mm']}",
                        "chain adds up" if o["chain_sum_matches"] else "no contiguous chain run adds up to this value",
                        1.0 if o["chain_sum_matches"] else 0.0)
            for c in sheet["cbr_pct"]:
                add("design_cbr_pct", c, c, "%")
            for (thk, mat), n in sheet["layers"]:
                add(f"layer:{mat}", thk, thk, "mm")
            for c in sheet["cambers"]:
                add("camber_pct", c, c, "%")
            for s in sheet["side_slopes"]:
                add("side_slope", s, float(s.split("H")[0]), "H:1V")
    return facts
