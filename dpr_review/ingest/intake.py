"""Stage 1 – intake gateway: validate, detect format, dedupe by content hash, store raw copy, classify doc type."""
from __future__ import annotations

import hashlib
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .. import config, db

SUPPORTED = {"pdf", "xlsx", "xls", "csv", "docx", "png", "jpg", "tiff", "txt", "json", "xml"}


class IntakeError(Exception):
    """File rejected at the gateway (goes to quarantine / user notification)."""


@dataclass
class IntakeResult:
    doc_id: int
    filename: str
    file_format: str
    doc_type: str
    duplicate: bool


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_format(path: Path) -> str:
    """Detect by file signature (magic bytes), falling back to extension only for plain-text formats."""
    with open(path, "rb") as f:
        head = f.read(8)
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"\x89PNG"):
        return "png"
    if head[:3] == b"\xff\xd8\xff":
        return "jpg"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head.startswith(b"PK\x03\x04"):
        try:
            names = zipfile.ZipFile(path).namelist()
        except zipfile.BadZipFile as e:
            raise IntakeError(f"corrupt zip container: {e}") from e
        if any(n.startswith("xl/") for n in names):
            return "xlsx"
        if any(n.startswith("word/") for n in names):
            return "docx"
        raise IntakeError("zip archive is not an Office document")
    if head.startswith(b"\xd0\xcf\x11\xe0"):  # legacy OLE container
        return "xls" if path.suffix.lower() == ".xls" else "ole"
    ext = path.suffix.lower().lstrip(".")
    if ext in {"csv", "txt", "json", "xml"}:
        try:
            path.read_bytes()[:4096].decode("utf-8")
        except UnicodeDecodeError as e:
            raise IntakeError("text file is not valid UTF-8") from e
        return ext
    raise IntakeError(f"unsupported or unrecognised file type ({path.suffix or 'no extension'})")


# Rule-based document classifier (ordered: first match wins). An ML classifier replaces this later.
DOC_TYPE_RULES: list[tuple[str, str]] = [
    ("tcs_schedule", r"tcs\s*schedule"),
    ("tcs_drawings", r"\btcs\b|typical\s+cross\s+section"),
    ("schedule_a", r"schedule[\s\-–]*a\b"),
    ("schedule_b", r"schedule[\s\-–]*b\b"),
    ("schedule_c", r"schedule[\s\-–]*c\b"),
    ("schedule_d", r"schedule[\s\-–]*d\b"),
    ("pavement_report", r"pavement\s+design"),
    ("traffic_report", r"traffic\s+(survey|study)"),
    ("dpr_main", r"main\s+report|draft\s+dpr|detailed\s+project\s+report"),
    ("boq", r"\bboq\b|bill\s+of\s+quantit"),
    ("cost_estimate", r"cost\s+estimate|abstract\s+of\s+cost"),
]


def classify_doc_type(filename: str, first_page_text: str = "") -> str:
    for source in (filename.lower(), first_page_text.lower()[:3000]):
        for doc_type, pattern in DOC_TYPE_RULES:
            if re.search(pattern, source):
                return doc_type
    return "unknown"


def _first_page_text(path: Path, fmt: str) -> str:
    if fmt != "pdf":
        return ""
    import pymupdf

    with pymupdf.open(path) as d:
        return d[0].get_text() if len(d) else ""


def ingest_file(con, path: Path, force: bool = False) -> IntakeResult:
    path = Path(path)
    if not path.is_file():
        raise IntakeError(f"not a file: {path}")
    size = path.stat().st_size
    if size == 0:
        raise IntakeError("empty file")
    if size > config.MAX_FILE_MB * 1024 * 1024:
        raise IntakeError(f"file is {size / 1e6:.0f} MB; limit is {config.MAX_FILE_MB} MB")

    fmt = detect_format(path)
    digest = sha256_file(path)
    row = con.execute("SELECT id, doc_type FROM documents WHERE sha256=?", (digest,)).fetchone()
    if row and not force:
        db.audit(con, "intake.duplicate", {"file": path.name, "doc_id": row["id"]})
        return IntakeResult(row["id"], path.name, fmt, row["doc_type"], duplicate=True)

    stored = config.RAW_DIR / f"{digest[:16]}.{fmt}"
    if not stored.exists():
        shutil.copy2(path, stored)
    doc_type = classify_doc_type(path.name, _first_page_text(stored, fmt))

    if row:  # forced re-ingest: wipe derived data, keep the id
        doc_id = row["id"]
        db.delete_document_data(con, doc_id)
        con.execute("UPDATE documents SET doc_type=?, status='ingested', ingested_at=? WHERE id=?",
                    (doc_type, db.now(), doc_id))
    else:
        cur = con.execute(
            "INSERT INTO documents (sha256, filename, stored_path, file_format, doc_type, size_bytes, ingested_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (digest, path.name, str(stored), fmt, doc_type, size, db.now()),
        )
        doc_id = cur.lastrowid
    db.audit(con, "intake.accepted", {"file": path.name, "doc_id": doc_id, "format": fmt, "doc_type": doc_type})
    return IntakeResult(doc_id, path.name, fmt, doc_type, duplicate=False)
