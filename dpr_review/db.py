"""SQLite store: documents, pages, blocks, tables, facts, findings, audit trail."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .models import Fact, Finding

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    sha256 TEXT UNIQUE NOT NULL,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    file_format TEXT NOT NULL,
    doc_type TEXT,
    size_bytes INTEGER,
    page_count INTEGER,
    metadata TEXT,
    status TEXT DEFAULT 'ingested',
    ingested_at TEXT
);
CREATE TABLE IF NOT EXISTS pages (
    doc_id INTEGER, page_no INTEGER, kind TEXT, width_mm REAL, height_mm REAL,
    word_count INTEGER, vector_paths INTEGER, image_count INTEGER, chapter TEXT,
    needs_ocr INTEGER DEFAULT 0, ocr_status TEXT,
    PRIMARY KEY (doc_id, page_no)
);
CREATE TABLE IF NOT EXISTS blocks (
    id INTEGER PRIMARY KEY, doc_id INTEGER, page_no INTEGER, block_no INTEGER,
    bbox TEXT, text TEXT, is_boilerplate INTEGER DEFAULT 0, source TEXT DEFAULT 'pdf_text'
);
CREATE TABLE IF NOT EXISTS tables_ (
    id INTEGER PRIMARY KEY, doc_id INTEGER, page_no INTEGER, table_no INTEGER,
    bbox TEXT, n_rows INTEGER, n_cols INTEGER, rows TEXT
);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY, doc_id INTEGER, entity_type TEXT, entity_id TEXT, attribute TEXT,
    value TEXT, value_num REAL, unit TEXT, ch_from INTEGER, ch_to INTEGER,
    source TEXT, method TEXT, confidence REAL
);
CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY, check_id TEXT, severity TEXT, category TEXT, title TEXT,
    payload TEXT, status TEXT, created_at TEXT
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, ts TEXT, actor TEXT, action TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS ix_blocks_doc ON blocks(doc_id, page_no);
CREATE INDEX IF NOT EXISTS ix_facts_key ON facts(entity_type, attribute);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path | None = None) -> sqlite3.Connection:
    con = sqlite3.connect(path or config.DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def audit(con: sqlite3.Connection, action: str, detail: dict | str, actor: str = "system") -> None:
    con.execute(
        "INSERT INTO audit (ts, actor, action, detail) VALUES (?,?,?,?)",
        (now(), actor, action, detail if isinstance(detail, str) else json.dumps(detail, default=str)),
    )


def delete_document_data(con: sqlite3.Connection, doc_id: int) -> None:
    for table in ("pages", "blocks", "tables_", "facts"):
        con.execute(f"DELETE FROM {table} WHERE doc_id=?", (doc_id,))


def replace_facts(con: sqlite3.Connection, doc_id: int, method: str, facts: list[Fact]) -> None:
    """Idempotent: re-running a parser replaces only that parser's facts for the document."""
    con.execute("DELETE FROM facts WHERE doc_id=? AND method=?", (doc_id, method))
    insert_facts(con, doc_id, facts)


def insert_facts(con: sqlite3.Connection, doc_id: int, facts: list[Fact]) -> None:
    con.executemany(
        "INSERT INTO facts (doc_id, entity_type, entity_id, attribute, value, value_num, unit, ch_from, ch_to,"
        " source, method, confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (doc_id, f.entity_type, f.entity_id, f.attribute, f.value, f.value_num, f.unit, f.ch_from, f.ch_to,
             f.source.model_dump_json(), f.method, f.confidence)
            for f in facts
        ],
    )


def load_facts(con: sqlite3.Connection, **where) -> list[Fact]:
    sql = "SELECT * FROM facts"
    if where:
        sql += " WHERE " + " AND ".join(f"{k}=?" for k in where)
    out = []
    for r in con.execute(sql, tuple(where.values())):
        d = dict(r)
        d["source"] = json.loads(d["source"])
        out.append(Fact(**{k: v for k, v in d.items() if k in Fact.model_fields}))
    return out


def replace_findings(con: sqlite3.Connection, check_prefix: str, findings: list[Finding]) -> None:
    con.execute("DELETE FROM findings WHERE check_id LIKE ? AND status='pending_review'", (check_prefix + "%",))
    con.executemany(
        "INSERT INTO findings (check_id, severity, category, title, payload, status, created_at) VALUES (?,?,?,?,?,?,?)",
        [(f.check_id, f.severity, f.category, f.title, f.model_dump_json(), f.status, now()) for f in findings],
    )
