"""Error injection: plant a known error in a COPY of the submission and see whether the checks report it.

Two levels, reported separately because they prove different things:

* fact level  — one extracted value is changed; measures the check logic and its coverage of that kind of value.
* source level — the error is planted before the parser: on the drawing sheets in the PDF itself (a copy), for
  the schedules and the DPR in the extracted page text / table cells; measures parser + checks together.
  (PDF text extraction of the non-drawing documents is therefore not exercised.)

Also: benign changes that must NOT raise anything. No model is called; the real store and PDFs are never written.

  detected   a new finding from an expected check that names the injected item
  false flag a new finding that does not name the injected item at all
"""
from __future__ import annotations

import json
import random
import re
import sqlite3
import tempfile
from collections import defaultdict
from pathlib import Path

import pymupdf

from .. import config, db, pipeline
from ..extract.visible import visible_words
from ..normalize.chainage import fmt
from ..parsers import tcs_drawings, tcs_schedule
from ..validate.checks import _spans, run_checks

SIDE_ATTRS = ("width:slip_road", "width:service_road", "width:connecting_road")


# ------------------------------------------------------------------ infrastructure
def clone(con) -> sqlite3.Connection:
    copy = sqlite3.connect(":memory:")
    con.backup(copy)
    copy.row_factory = sqlite3.Row
    return copy


def findings_of(con) -> list:
    return [f for r in run_checks(con) for f in r.findings]


def _text(f) -> str:
    return " | ".join([f.title, f.description] + [e.value for e in f.evidence])


def _mentions(f, tokens: list[str]) -> bool:
    text = _text(f)
    return any(re.search(rf"(?<![\w.+]){re.escape(t)}(?![\w+])", text) for t in tokens)


def key(f) -> tuple[str, str]:
    """Same observation before and after: a grouped finding keeps its identity when its stretch count changes."""
    return f.check_id, re.sub(r"on \d+ stretch\(es\)", "on N stretch(es)", f.title)


def judge(baseline: set, after: list, expect: str, tokens: list[str]) -> dict:
    new = [f for f in after if key(f) not in baseline and f.category != "extraction_qa"]
    hits = [f for f in new if re.fullmatch(expect, f.check_id) and _mentions(f, tokens)]
    unrelated = [f for f in new if not _mentions(f, tokens)]
    return {"detected": bool(hits), "checks_fired": sorted({f.check_id for f in new}),
            "false_flags": [f"{f.check_id}: {f.title}" for f in unrelated]}


def _rows(con, entity_type: str, attribute: str | None = None) -> list[dict]:
    sql, args = "SELECT * FROM facts WHERE entity_type=?", [entity_type]
    if attribute:
        sql, args = sql + " AND attribute LIKE ?", args + [attribute]
    return [dict(r) | {"src": json.loads(r["source"])} for r in con.execute(sql + " ORDER BY id", args)]


def _set(con, fact_id: int, **cols) -> None:
    con.execute(f"UPDATE facts SET {', '.join(f'{k}=?' for k in cols)} WHERE id=?", (*cols.values(), fact_id))


def _num(x: float) -> str:
    return f"{x:g}"


# ------------------------------------------------------------------ fact-level injections
# Each class: (name, expected check ids, candidates(con) -> list, apply(con, candidate) -> tokens)
def _simple(entity, attr, delta=None, value=None, where=lambda r: True, token=lambda r, v: [r["entity_id"]]):
    def candidates(con):
        return [r for r in _rows(con, entity, attr) if r["value_num"] is not None and where(r)]

    def apply(con, r):
        v = value if value is not None else r["value_num"] + delta
        _set(con, r["id"], value=_num(v), value_num=v)
        return token(r, _num(v))

    return candidates, apply


def _row_tokens(r, _v=None):
    return [fmt(r["ch_from"]), fmt(r["ch_to"])]


def _c_gap(con):
    rows = sorted(_rows(con, "tcs_range", "tcs_type"), key=lambda r: r["ch_from"])
    return rows[1:]


def _a_gap(con, r):
    new = r["ch_from"] + 40
    con.execute("UPDATE facts SET ch_from=? WHERE doc_id=? AND entity_type='tcs_range' AND entity_id=?",
                (new, r["doc_id"], r["entity_id"]))
    return [fmt(new), fmt(r["ch_from"]), fmt(r["ch_to"])]


def _c_schb_type(con):
    return _rows(con, "tcs_range_schb", "tcs_type")


def _a_schb_type(con, r):
    new = "TCS-1" if r["value"] != "TCS-1" else "TCS-2"
    _set(con, r["id"], value=new)
    return _row_tokens(r)


def _c_span(con):
    # whole-project statements only (the ones XDOC-01 compares); section ranges are not checked by anything
    whole = {(src.doc_id, src.page, b) for _, b, src in _spans(db.load_facts(con, entity_type="project"))}
    return [r for r in _rows(con, "project", "design_ch_to") if (r["doc_id"], r["src"]["page"], r["ch_to"]) in whole]


def _a_span(con, r):
    new = r["ch_to"] + 300
    _set(con, r["id"], ch_to=new, value=fmt(new))
    return [fmt(new)]


def _a_length(con, r):
    v = r["value_num"] + 0.075
    _set(con, r["id"], value=f"{v:.3f}", value_num=v)
    return [f"{v:.3f}"]


def _c_side(con):
    sheets = defaultdict(list)
    for r in _rows(con, "tcs_drawing", "width:%"):
        if r["attribute"] in SIDE_ATTRS:
            sheets[r["entity_id"]].append(r)
    return [(t, rs) for t, rs in sorted(sheets.items())]


def _a_side(con, c):
    tcs, rs = c
    for r in rs:
        _set(con, r["id"], value="6500", value_num=6500)
    return [tcs]


def _c_title(con):
    return [r for r in _rows(con, "tcs_drawing", "title")
            if re.search(r"\d+(\.\d+)?\s*M\.?\s+(SLIP|SERVICE|CONNECTING)\s+ROAD", r["value"], re.I)]


def _a_title(con, r):
    _set(con, r["id"], value=re.sub(r"\d+(\.\d+)?(\s*M\.?\s+(?:SLIP|SERVICE|CONNECTING)\s+ROAD)", r"6.5\2",
                                    r["value"], flags=re.I))
    return [r["entity_id"]]


def _c_count(con):
    failing = {f.title.split()[0] for f in findings_of(con) if f.check_id == "STR-01"}
    return [r for r in _rows(con, "structure_count", "total")
            if (t := r["entity_id"].split(":")[1]) in ("vup", "lvup", "pup", "flyover") and t.upper() not in failing
            and t.title() not in failing]


def _a_count(con, r):
    v = int(r["value_num"]) + 2
    _set(con, r["id"], value=str(v), value_num=v)
    t = r["entity_id"].split(":")[1]
    return ["Flyover" if t == "flyover" else t.upper()]


def _c_loc(con):
    return _rows(con, "tcs_drawing", "location")


def _a_loc(con, r):
    _set(con, r["id"], ch_to=r["ch_to"] + 30, value=f"{fmt(r['ch_from'])} to {fmt(r['ch_to'] + 30)}")
    return [r["entity_id"], fmt(r["ch_from"])]


def _c_srtcs(con):
    return [r for r in _rows(con, "side_road", "tcs_type") if r["value"]]


def _a_srtcs(con, r):
    new = "TCS-1" if r["value"] != "TCS-1" else "TCS-2"
    _set(con, r["id"], value=new)
    return _row_tokens(r)


def _c_facility(con):
    return _rows(con, "facility")


def _a_facility(con, r):
    new = 190_000 + (r["id"] % 100) * 10
    _set(con, r["id"], ch_from=new, ch_to=new)
    return [fmt(new)]


def _structure(kind):
    def where(r):
        return r["entity_id"].startswith(kind + "@")
    return where


FACT_CLASSES = [
    ("TCS Schedule: row length wrong", r"TCS-01", *_simple("tcs_range", "length_m", delta=60, token=_row_tokens)),
    ("TCS Schedule: gap between rows", r"TCS-02", _c_gap, _a_gap),
    ("Schedule B TCS table: wrong type", r"SCHB-01", _c_schb_type, _a_schb_type),
    ("Design end chainage differs", r"XDOC-01", _c_span, _a_span),
    ("Design length figure wrong", r"XDOC-02",
     lambda con: _rows(con, "project", "design_length_km"), _a_length),
    ("Drawing: side-road dimension changed", r"TCSD-02|SR-03", _c_side, _a_side),
    ("Drawing: side-road width in title wrong", r"TCSD-02", _c_title, _a_title),
    ("Drawing: median width wrong", r"SB-MED-0[12]|TCSD-04",
     *_simple("tcs_drawing", "width:median", delta=-300)),
    ("Drawing: paved shoulder wrong", r"SB-PS-01|TCSD-04",
     *_simple("tcs_drawing", "width:paved_shoulder", delta=-500)),
    ("Drawing: BC layer thickness wrong", r"TCSD-05", *_simple("tcs_drawing", "layer:BC", delta=-10)),
    ("Drawing: DBM layer thickness wrong", r"TCSD-05", *_simple("tcs_drawing", "layer:DBM", delta=-10)),
    ("Drawing: design CBR out of range", r"SB-CBR-01", *_simple("tcs_drawing", "design_cbr_pct", value=6.0)),
    ("Drawing: location table chainage wrong", r"TCSD-07", _c_loc, _a_loc),
    ("Pavement design life too short", r"SB-PAV-01",
     *_simple("project", "pavement_design_life_years", value=15, token=lambda r, v: [v, "pavement_design_life_years"])),
    ("VUP vertical clearance too low", r"SB-VUP-01",
     *_simple("structure", "vertical_clearance_m", value=4.5, where=_structure("vup"))),
    ("LVUP vertical clearance too low", r"SB-LVUP-01",
     *_simple("structure", "vertical_clearance_m", value=3.2, where=_structure("lvup"))),
    ("VUP clear span too small", r"SB-VUP-02",
     *_simple("structure", "clear_span_m", value=15, where=_structure("vup"))),
    ("LVUP clear span too small", r"SB-LVUP-02",
     *_simple("structure", "clear_span_m", value=9, where=_structure("lvup"))),
    ("Side road: total length wrong", r"SR-02",
     *_simple("side_road", "total_length_m", delta=70, token=_row_tokens)),
    ("Side road: wrong TCS cited", r"SR-01", _c_srtcs, _a_srtcs),
    ("Structure count wrong in DPR summary", r"STR-01", _c_count, _a_count),
    ("Facility outside project limits", r"FAC-01", _c_facility, _a_facility),
]


# ------------------------------------------------------------------ benign changes (nothing may be raised)
def _benign(entity, attr, change, where=lambda r: True):
    def candidates(con):
        return [r for r in _rows(con, entity, attr) if where(r)]

    def apply(con, r):
        _set(con, r["id"], **change(r))

    return candidates, apply


BENIGN = [
    ("Length rounding within tolerance",
     *_benign("tcs_range", "length_m", lambda r: {"value_num": r["value_num"] + 0.3})),
    ("Design length rounding within precision",
     *_benign("project", "design_length_km", lambda r: {"value_num": r["value_num"] + 0.0002})),
    ("Flatter side slope (still compliant)",
     *_benign("tcs_drawing", "side_slope", lambda r: {"value": "3H:1V", "value_num": 3})),
    ("Higher vertical clearance",
     *_benign("structure", "vertical_clearance_m", lambda r: {"value": _num(r["value_num"] + 0.5),
                                                              "value_num": r["value_num"] + 0.5},
              where=lambda r: r["entity_id"].split("@")[0] in ("vup", "lvup"))),
    ("Wider clear span",
     *_benign("structure", "clear_span_m", lambda r: {"value": _num(r["value_num"] + 2), "value_num": r["value_num"] + 2},
              where=lambda r: r["entity_id"].split("@")[0] in ("vup", "lvup"))),
    ("Longer pavement design life",
     *_benign("project", "pavement_design_life_years", lambda r: {"value": "25", "value_num": 25})),
    ("Drawing title in lower case",
     *_benign("tcs_drawing", "title", lambda r: {"value": r["value"].lower()})),
    ("TCS description in upper case",
     *_benign("tcs_range", "description", lambda r: {"value": r["value"].upper()})),
]


# ------------------------------------------------------------------ source-level injections
def _doc(con, doc_type: str) -> dict:
    return dict(con.execute("SELECT * FROM documents WHERE doc_type=?", (doc_type,)).fetchone())


def _edit_row(con, src: dict, match: list[str], old: str, new: str) -> bool:
    """Change cell `old` -> `new` in the table row (on the fact's page) that contains every `match` cell."""
    for t in con.execute("SELECT id, rows FROM tables_ WHERE doc_id=? AND page_no=?", (src["doc_id"], src["page"])):
        rows = json.loads(t["rows"])
        for row in rows:
            cells = [(c or "").strip() for c in row]
            if all(m in cells for m in match) and old in cells:
                i = len(cells) - 1 - cells[::-1].index(old)
                row[i] = new
                con.execute("UPDATE tables_ SET rows=? WHERE id=?", (json.dumps(rows, ensure_ascii=False), t["id"]))
                return True
    return False


def _edit_page(con, doc_id: int, page: int, pattern: str, new: str) -> bool:
    """Replace a printed value everywhere on one page (text blocks and table cells)."""
    n = 0
    for b in con.execute("SELECT id, text FROM blocks WHERE doc_id=? AND page_no=?", (doc_id, page)).fetchall():
        text, k = re.subn(pattern, new, b["text"])
        if k:
            con.execute("UPDATE blocks SET text=? WHERE id=?", (text, b["id"]))
            n += k
    for t in con.execute("SELECT id, rows FROM tables_ WHERE doc_id=? AND page_no=?", (doc_id, page)).fetchall():
        rows, k_total = json.loads(t["rows"]), 0
        for row in rows:
            for i, cell in enumerate(row):
                row[i], k = re.subn(pattern, new, cell or "")
                k_total += k
        if k_total:
            con.execute("UPDATE tables_ SET rows=? WHERE id=?", (json.dumps(rows, ensure_ascii=False), t["id"]))
            n += k_total
    return n > 0


def _s_schb_clearance(kind: str, new: str):
    def candidates(con):
        return [r for r in _rows(con, "structure", "vertical_clearance_m") if r["entity_id"].startswith(kind + "@")]

    def apply(con, r, tmp):
        if not _edit_row(con, r["src"], [fmt(r["ch_from"])], r["value"], new):
            return None
        pipeline.reparse(con, r["doc_id"])
        return [f"{kind}@{fmt(r['ch_from'])}"]

    return candidates, apply


def _s_side_total(con, r, tmp):
    new = str(int(r["value_num"]) + 70)
    if not _edit_row(con, r["src"], [fmt(r["ch_from"]), fmt(r["ch_to"])], r["value"], new):
        return None
    pipeline.reparse(con, r["doc_id"])
    return _row_tokens(r)


def _s_schb_type(con, r, tmp):
    new = "TCS-1" if r["value"] != "TCS-1" else "TCS-2"
    page = r["src"]["page"]
    for t in con.execute("SELECT id, rows FROM tables_ WHERE doc_id=? AND page_no=?", (r["doc_id"], page)):
        rows = json.loads(t["rows"])
        for row in rows:
            joined = [(c or "").strip() for c in row]
            if fmt(r["ch_from"]) in joined and fmt(r["ch_to"]) in joined:
                for i, c in enumerate(joined):
                    if c.upper().replace(" ", "") == r["value"]:
                        row[i] = new
                        con.execute("UPDATE tables_ SET rows=? WHERE id=?", (json.dumps(rows, ensure_ascii=False), t["id"]))
                        pipeline.reparse(con, r["doc_id"])
                        return _row_tokens(r)
    return None


def _s_design_length(con, r, tmp):
    new = f"{r['value_num'] + 0.075:.3f}"
    if not _edit_page(con, r["doc_id"], r["src"]["page"], rf"(?<![\d.]){re.escape(r['value'])}(?!\d)", new):
        return None
    pipeline.reparse(con, r["doc_id"])
    return [new]


def _s_design_end(con, r, tmp):
    new = fmt(r["ch_to"] + 300)
    km, m = fmt(r["ch_to"]).split("+")
    if not _edit_page(con, r["doc_id"], r["src"]["page"], rf"(?<!\d){km}\s*\+\s*{m}(?!\d)", new):
        return None
    pipeline.reparse(con, r["doc_id"])
    return [new]


def _s_tcs_length(con, r, tmp):
    d = _doc(con, "tcs_schedule")
    new = str(int(r["value_num"]) + 60)
    a, b = fmt(r["ch_from"]), fmt(r["ch_to"])
    rx = re.compile(rf"(\n{re.escape(a)}\n{re.escape(b)}\n){re.escape(r['value'])}\n")
    done = []

    def edit(page_no, text):
        text, k = rx.subn(rf"\g<1>{new}\n", text)
        done.extend([page_no] * k)
        return text

    facts = tcs_schedule.parse(d["id"], d["stored_path"], d["filename"], edit_text=edit)
    if not done:
        return None
    db.replace_facts(con, d["id"], tcs_schedule.METHOD, facts)
    return [a, b]


def _edit_sheet(con, page_no: int, old: str, new: str, tmp: Path, x_display: float | None = None) -> bool:
    """Overwrite one printed number on a drawing sheet in a copy of the PDF, then re-read the drawings."""
    d = _doc(con, "tcs_drawings")
    with pymupdf.open(d["stored_path"]) as doc:
        page = doc[page_no - 1]
        m = page.rotation_matrix
        hits = []
        for w in visible_words(page):
            if w[4] == old:
                shown = pymupdf.Rect(w[:4]) * m
                if x_display is None or abs((shown.x0 + shown.x1) / 2 - x_display) < 2:
                    hits.append((pymupdf.Rect(w[:4]), shown))
        if not hits:
            return False
        for rect, _ in hits:
            inner = rect + (0.4, 0.4, -0.4, -0.4)
            page.add_redact_annot(inner)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
        for _, shown in hits:
            at = pymupdf.Point(shown.x0, shown.y1 - 0.2 * shown.height) * page.derotation_matrix
            page.insert_text(at, new, fontsize=shown.height * 0.8, rotate=page.rotation)
        out = tmp / f"sheet_{page_no}_{old}_{new}.pdf"
        doc.save(out)
    con.execute("UPDATE documents SET stored_path=? WHERE id=?", (str(out), d["id"]))
    # the cached vision read belongs to the unedited sheet: drop it so it cannot corroborate or contradict
    con.execute("DELETE FROM facts WHERE entity_type='tcs_vision'")
    pipeline.reparse(con, d["id"])
    return True


def _sheet_dimensions(*elements):
    def candidates(con):
        d = _doc(con, "tcs_drawings")
        out = []
        with pymupdf.open(d["stored_path"]) as doc:
            for page in doc:
                sheet = tcs_drawings.read_sheet(page)
                if not sheet["tcs_ids"]:
                    continue
                for e in sheet["elements"]:
                    if e["element"] in elements:
                        out.append({"page": page.number + 1, "tcs": sheet["tcs_ids"][0][0], **e})
        return out

    return candidates


def _s_median(con, c, tmp):
    ok = _edit_sheet(con, c["page"], str(c["width_mm"]), str(c["width_mm"] - 300), tmp, x_display=c["x"])
    return [c["tcs"]] if ok else None


def _s_side_dim(con, c, tmp):
    # every side road of that width on the sheet, as a drafting error would be
    ok = _edit_sheet(con, c["page"], str(c["width_mm"]), "6500", tmp)
    return [c["tcs"]] if ok else None


SOURCE_CLASSES = [
    ("TCS Schedule text: row length wrong", r"TCS-01",
     lambda con: _rows(con, "tcs_range", "length_m"), _s_tcs_length),
    ("Schedule B table: TCS type wrong", r"SCHB-01", _c_schb_type, _s_schb_type),
    ("Schedule B table: VUP clearance too low", r"SB-VUP-01", *_s_schb_clearance("vup", "4.5")),
    ("Schedule B table: LVUP clearance too low", r"SB-LVUP-01", *_s_schb_clearance("lvup", "3.2")),
    ("Schedule B table: side-road total wrong", r"SR-02",
     lambda con: _rows(con, "side_road", "total_length_m"), _s_side_total),
    ("DPR text: design length wrong", r"XDOC-02",
     lambda con: _rows(con, "project", "design_length_km"), _s_design_length),
    ("DPR text: design end chainage differs", r"XDOC-01", _c_span, _s_design_end),
    ("Drawing PDF: median dimension wrong", r"SB-MED-0[12]|TCSD-04", _sheet_dimensions("median"), _s_median),
    ("Drawing PDF: side-road dimension wrong", r"TCSD-02|SR-03",
     _sheet_dimensions("slip_road", "service_road", "connecting_road"), _s_side_dim),
]


# ------------------------------------------------------------------ run
def _run_class(con, name, expect, candidates, apply, rng, per_class, tmp, level) -> dict:
    pool = candidates(con)
    rng.shuffle(pool)
    baseline = {key(f) for f in findings_of(con)}
    cases, skipped = [], 0
    for cand in pool:
        if len(cases) >= per_class:
            break
        copy = clone(con)
        tokens = apply(copy, cand) if level == "fact" else apply(copy, cand, tmp)
        if tokens is None:          # the value could not be located to edit it: not a test, not a miss
            skipped += 1
        else:
            cases.append({"target": tokens, **judge(baseline, findings_of(copy), expect, tokens)})
        copy.close()
    return {"level": level, "name": name, "expected": expect, "injected": len(cases),
            "detected": sum(c["detected"] for c in cases), "not_injectable": skipped,
            "false_flags": [x for c in cases for x in c["false_flags"]],
            "missed": [c["target"] for c in cases if not c["detected"]], "cases": cases}


def _control(con) -> list[str]:
    """Re-parsing without any change must reproduce the same findings, or source-level results mean nothing."""
    copy = clone(con)
    baseline = {key(f) for f in findings_of(con)}
    for row in copy.execute("SELECT id FROM documents WHERE status='extracted'").fetchall():
        pipeline.reparse(copy, row["id"])
    after = {key(f) for f in findings_of(copy)}
    copy.close()
    return sorted(f"{c}: {t}" for c, t in after ^ baseline)


def evaluate(con, seed: int = 7, per_class: int = 10, documents: bool = True, out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir or config.STORAGE_DIR / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, expect, candidates, apply in FACT_CLASSES:
            results.append(_run_class(con, name, expect, candidates, apply, rng, per_class, Path(tmp), "fact"))
        control = _control(con) if documents else []
        if documents:
            for name, expect, candidates, apply in SOURCE_CLASSES:
                results.append(_run_class(con, name, expect, candidates, apply, rng, per_class, Path(tmp), "source"))

    benign = []
    baseline = {key(f) for f in findings_of(con)}
    for name, candidates, apply in BENIGN:
        pool = candidates(con)
        rng.shuffle(pool)
        for cand in pool[:per_class]:
            copy = clone(con)
            apply(copy, cand)
            new = [f"{f.check_id}: {f.title}" for f in findings_of(copy)
                   if key(f) not in baseline and f.category != "extraction_qa"]
            benign.append({"name": name, "flagged": new})
            copy.close()

    totals = {}
    for level in ("fact", "source"):
        rows = [r for r in results if r["level"] == level]
        n = sum(r["injected"] for r in rows)
        if n:
            found = sum(r["detected"] for r in rows)
            totals[level] = {"injected": n, "detected": found, "recall": round(found / n, 3),
                             "injections_with_false_flags": sum(bool(c["false_flags"]) for r in rows for c in r["cases"])}
    totals["benign"] = {"changes": len(benign), "flagged": sum(bool(b["flagged"]) for b in benign)}

    data = {"seed": seed, "per_class": per_class, "totals": totals, "classes": results, "benign": benign,
            "reparse_control_differences": control}
    (out_dir / "accuracy.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    report = out_dir / "accuracy.md"
    report.write_text(_markdown(data), encoding="utf-8")
    lines = [f"{r['level']:6} {r['detected']:>2}/{r['injected']:<2} {r['name']}"
             + (f"  (false flags: {len(r['false_flags'])})" if r["false_flags"] else "")
             + (f"  (not injectable: {r['not_injectable']})" if r["not_injectable"] else "") for r in results]
    lines += ["", json.dumps(totals), f"reparse control differences: {len(control)}"]
    return {**data, "summary_text": "\n".join(lines), "report": str(report)}


def _markdown(data: dict) -> str:
    out = ["# Error-injection accuracy run", "",
           f"Seed {data['seed']}, up to {data['per_class']} injections per class, one sample project. "
           "No model calls; copies only.", ""]
    for level, title in (("fact", "Fact level (check logic)"), ("source", "Source level (parser + checks)")):
        rows = [r for r in data["classes"] if r["level"] == level]
        if not rows:
            continue
        t = data["totals"][level]
        out += [f"## {title}", "", f"Detected **{t['detected']}/{t['injected']}** ({t['recall']:.0%}); "
                f"injections that also raised an unrelated finding: {t['injections_with_false_flags']}.", "",
                "| Injected error | Detected | Unrelated findings | Missed targets |", "|---|---|---|---|"]
        for r in rows:
            missed = "; ".join(m[0] for m in r["missed"][:6]) or "—"
            out.append(f"| {r['name']} | {r['detected']}/{r['injected']} | {len(r['false_flags'])} | {missed} |")
        out.append("")
    b = data["totals"]["benign"]
    out += ["## Benign changes", "", f"{b['flagged']} of {b['changes']} harmless changes raised a new finding.", "",
            f"Re-parsing control (no change) differences: {len(data['reparse_control_differences'])}.", ""]
    return "\n".join(out)
