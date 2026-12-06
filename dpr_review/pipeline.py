"""Orchestrates intake -> extraction lane -> parsers for one file. Lanes not yet built are recorded as pending."""
from __future__ import annotations

from pathlib import Path

from . import db
from .extract.pdf_lane import process_pdf
from .ingest.intake import IntakeError, ingest_file
from .parsers import (project_facts, report_tables, schedule_b, schedule_c, tcs_drawings, tcs_location_vision,
                      tcs_vision_read,
                      tcs_schedule)
from .providers.llm import get_provider


def _p_tcs_schedule(con, doc_id, stored, name):
    return tcs_schedule.METHOD, tcs_schedule.parse(doc_id, stored, name)


def _p_tcs_drawings(con, doc_id, stored, name):
    return tcs_drawings.METHOD, tcs_drawings.parse(doc_id, stored, name)


def _p_schedule_b(con, doc_id, stored, name):
    return schedule_b.METHOD, schedule_b.parse(con, doc_id, name)


def _p_schedule_c(con, doc_id, stored, name):
    return schedule_c.METHOD, schedule_c.parse(con, doc_id, name)


def _p_report_tables(con, doc_id, stored, name):
    return report_tables.METHOD, report_tables.parse(con, doc_id, name)


# doc_type -> deterministic parsers (run on every ingest, no model needed)
DOC_PARSERS = {
    "tcs_schedule": [_p_tcs_schedule],
    "tcs_drawings": [_p_tcs_drawings],
    "schedule_b": [_p_schedule_b],
    "schedule_c": [_p_schedule_c],
    "dpr_main": [_p_report_tables],
    "pavement_report": [_p_report_tables],
}


def run_vision(con, provider=None) -> dict:
    """Model-dependent extraction (cached). Safe to run repeatedly; pending without a provider."""
    provider = provider or get_provider()
    out = {}
    for d in con.execute("SELECT id, filename, stored_path FROM documents WHERE doc_type='tcs_drawings'").fetchall():
        sheets = {}
        for f in db.load_facts(con, entity_type="tcs_drawing"):
            if f.source.doc_id == d["id"] and f.attribute == "title":
                sheets[f.source.page] = f.entity_id
        for module in (tcs_location_vision, tcs_vision_read):
            facts, stats = module.parse(d["id"], d["stored_path"], d["filename"], provider, sheets)
            if facts:
                # replace only the sheets actually read: a quota-limited run must not wipe earlier reads
                pages = sorted({f.source.page for f in facts})
                con.execute(f"DELETE FROM facts WHERE doc_id=? AND method LIKE ? AND json_extract(source, '$.page') "
                            f"IN ({','.join('?' * len(pages))})", (d["id"], module.METHOD + "%", *pages))
                db.insert_facts(con, d["id"], facts)
            db.audit(con, f"vision.{module.METHOD}", {"doc_id": d["id"], **stats})
            con.commit()
            out[f"{d['filename']} · {module.METHOD}"] = stats
    return out


def run_file(con, path: Path, force: bool = False) -> dict:
    try:
        res = ingest_file(con, path, force=force)
    except IntakeError as e:
        db.audit(con, "intake.rejected", {"file": str(path), "reason": str(e)})
        con.commit()
        return {"file": path.name, "status": "rejected", "reason": str(e)}
    if res.duplicate:
        con.commit()
        return {"file": path.name, "status": "duplicate (already ingested)", "doc_id": res.doc_id, "doc_type": res.doc_type}

    out = {"file": path.name, "doc_id": res.doc_id, "doc_type": res.doc_type, "format": res.file_format}
    stored = con.execute("SELECT stored_path FROM documents WHERE id=?", (res.doc_id,)).fetchone()["stored_path"]
    if res.file_format != "pdf":
        con.execute("UPDATE documents SET status='pending_lane' WHERE id=?", (res.doc_id,))
        out["status"] = f"stored; {res.file_format} lane not built yet"
        con.commit()
        return out

    out.update(process_pdf(con, res.doc_id, stored))
    if res.doc_type == "unknown":  # rules did not recognise it: ask the ML classifier (majority vote over pages)
        from .ml import classify_document
        texts = [r["t"] for r in con.execute("SELECT group_concat(text, ' ') AS t FROM blocks WHERE doc_id=? AND "
                                             "is_boilerplate=0 GROUP BY page_no", (res.doc_id,))]
        if guess := classify_document(texts):
            label, share = guess
            if share >= 0.6:
                con.execute("UPDATE documents SET doc_type=? WHERE id=?", (label, res.doc_id))
                out["doc_type"] = f"{label} (ML, {share:.0%} of pages)"
            db.audit(con, "classify.ml", {"doc_id": res.doc_id, "label": label, "share": share, "applied": share >= 0.6})
    out["facts"] = reparse(con, res.doc_id)
    out["status"] = "extracted"
    con.commit()
    return out


def reparse(con, doc_id: int) -> int:
    """Re-run the deterministic parsers for an already-extracted document (no re-extraction)."""
    d = con.execute("SELECT filename, stored_path, doc_type FROM documents WHERE id=?", (doc_id,)).fetchone()
    facts = project_facts.parse(con, doc_id, d["filename"])
    db.replace_facts(con, doc_id, project_facts.METHOD, facts)
    n = len(facts)
    for parser in DOC_PARSERS.get(d["doc_type"], []):
        method, facts = parser(con, doc_id, d["stored_path"], d["filename"])
        db.replace_facts(con, doc_id, method, facts)
        n += len(facts)
    con.commit()
    return n


def discover(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and not f.name.startswith("~$"))
        else:
            files.append(p)
    return files
