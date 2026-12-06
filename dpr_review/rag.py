"""Clause retrieval (RAG) over the project's own requirement documents (Schedules B, C, D).

Index: clause-level chunks (a numbered heading and the paragraphs under it), each with its page / box.
Retrieval: hybrid — BM25 (local, always available) + embeddings in ChromaDB (when a model is available).
Use: attach the best-matching clause text to an observation as a *quote with its page*. Retrieval never
decides pass/fail; it only shows the reviewer the text of the requirement the rule relies on.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter

from . import config, db
from .models import Finding, SourceRef
from .parsers.schedule_b import HEADING_RE, _doc_order
from .providers.llm import ProviderUnavailable, get_provider

INDEX_DOC_TYPES = ("schedule_b", "schedule_c", "schedule_d")
MAX_CHUNK = 1100
TOK = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
STOP = set("the of and to in a for be shall with as on at by or is are from this that per which any all".split())
CHROMA_DIR = config.STORAGE_DIR / "chroma"

SCHEMA = """CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY, doc_id INTEGER, file TEXT, page INTEGER, bbox TEXT, chapter TEXT, heading TEXT, text TEXT)"""


def _tok(text: str) -> list[str]:
    return [t for t in TOK.findall(text.lower()) if t not in STOP]


def build_chunks(con) -> int:
    con.execute(SCHEMA)
    con.execute("DELETE FROM chunks")
    n = 0
    docs = con.execute(f"SELECT id, filename FROM documents WHERE doc_type IN ({','.join('?' * len(INDEX_DOC_TYPES))})",
                       INDEX_DOC_TYPES).fetchall()
    for d in docs:
        cur = None
        chapters = {r["page_no"]: r["chapter"] for r in con.execute("SELECT page_no, chapter FROM pages WHERE doc_id=?", (d["id"],))}
        # prose only: blocks inside detected tables are rows of data, not requirement text
        rows = [{"page_no": pg, "bbox": it["bbox"], "text": it["text"], "chapter": chapters.get(pg)}
                for pg, _, kind, it in _doc_order(con, d["id"]) if kind == "block"]

        def flush():
            nonlocal n, cur
            if cur and len(cur["text"]) > 40:
                con.execute("INSERT INTO chunks (doc_id, file, page, bbox, chapter, heading, text) VALUES (?,?,?,?,?,?,?)",
                            (d["id"], d["filename"], cur["page"], cur["bbox"], cur["chapter"], cur["heading"], cur["text"]))
                n += 1
            cur = None

        for r in rows:
            text = " ".join(r["text"].split())
            is_head = bool(HEADING_RE.match(text)) and len(text) <= 120
            if cur is None or is_head or len(cur["text"]) > MAX_CHUNK:
                flush()
                cur = {"page": r["page_no"], "bbox": r["bbox"], "chapter": r["chapter"],
                       "heading": text[:120] if is_head else (r["chapter"] or ""), "text": text}
            else:
                cur["text"] += " " + text
        flush()
    con.commit()
    return n


def _chunks(con) -> list[dict]:
    con.execute(SCHEMA)
    return [dict(r) for r in con.execute("SELECT * FROM chunks ORDER BY id")]


def build_vectors(con, provider=None) -> dict:
    provider = provider or get_provider()
    chunks = _chunks(con)
    if not provider.available or not chunks:
        return {"chunks": len(chunks), "embedded": 0, "reason": provider.why_unavailable() if chunks else "no chunks"}
    import chromadb

    try:
        vecs = provider.embed([f"{c['heading']}\n{c['text']}" for c in chunks])
    except ProviderUnavailable as e:  # out of quota: keyword search still works
        return {"chunks": len(chunks), "embedded": 0, "reason": str(e)}
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection("clauses")
    except Exception:  # collection may not exist yet
        pass
    col = client.create_collection("clauses", metadata={"hnsw:space": "cosine"})
    col.add(ids=[str(c["id"]) for c in chunks], embeddings=vecs, documents=[c["text"] for c in chunks],
            metadatas=[{"page": c["page"], "file": c["file"]} for c in chunks])
    return {"chunks": len(chunks), "embedded": len(vecs)}


class Retriever:
    def __init__(self, con, provider=None):
        self.chunks = _chunks(con)
        self.provider = provider or get_provider()
        docs = [_tok(c["heading"] + " " + c["text"]) for c in self.chunks]
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.col = None
        if self.provider.available and CHROMA_DIR.exists():
            try:
                import chromadb
                col = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection("clauses")
                self.col = col if col.count() == len(self.chunks) else None  # stale index -> BM25 only
            except Exception:  # no vector index yet
                self.col = None

    def _bm25(self, q: list[str]) -> list[float]:
        k1, b = 1.5, 0.75
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            for t in q:
                if t in tf:
                    s += self.idf[t] * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * ln / self.avg))
            out.append(s)
        return out

    @property
    def mode(self) -> str:
        return "hybrid (BM25 + embeddings)" if self.col is not None else "BM25"

    def search(self, query: str, k: int = 3) -> list[tuple[float, dict]]:
        if not self.chunks:
            return []
        bm = self._bm25(_tok(query))
        top = max(bm) or 1.0
        scores = {i: 0.5 * s / top for i, s in enumerate(bm) if s > 0}
        qv = None
        if self.col is not None:
            try:
                qv = self.provider.embed([query])[0]
            except Exception:  # rate limit / quota / network: keyword search only for this query
                qv = None
        if qv is not None:
            res = self.col.query(query_embeddings=[qv], n_results=min(10, len(self.chunks)))
            idx = {str(c["id"]): i for i, c in enumerate(self.chunks)}
            for cid, dist in zip(res["ids"][0], res["distances"][0]):
                i = idx[cid]
                scores[i] = scores.get(i, 0) + 0.5 * (1 - dist)
        else:
            scores = {i: 2 * s for i, s in scores.items()}  # BM25 alone on the same 0..1 scale
        best = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        return [(round(s, 3), self.chunks[i]) for i, s in best]


def _quote(text: str, query: str, width: int = 420) -> str:
    """The passage of the chunk around the strongest query terms."""
    q = set(_tok(query))
    sents = re.split(r"(?<=[.;:])\s+", text)
    best = max(range(len(sents)), key=lambda i: sum(t in q for t in _tok(sents[i])), default=0)
    out = sents[best]
    j = best + 1
    while len(out) < width and j < len(sents):
        out += " " + sents[j]
        j += 1
    return out[:width] + ("…" if len(out) > width else "")


MIN_SCORE = 0.6


NUMERIC = re.compile(r"[\d+.,–\-/()%]+")


def clean_query(text: str) -> str:
    """Words only: chainages and figures would pull the search towards data tables."""
    return " ".join(w for w in text.split() if not re.search(r"\d", w))


def best_clause(r: Retriever, query: str) -> tuple[float, dict] | None:
    hits = [h for h in r.search(clean_query(query), k=5) if re.search(r"\bshall\b", h[1]["text"], re.I)]
    return hits[0] if hits and hits[0][0] >= MIN_SCORE else None


def attach_clauses(con, findings: list[Finding]) -> str:
    """Quote the requirement clause for rule-based compliance findings only. Cross-document inconsistencies
    usually have no clause behind them; attaching the nearest text there would mislead, so nothing is attached."""
    r = Retriever(con)
    for f in findings:
        if f.category != "compliance" or not f.requirement:
            continue
        if hit := best_clause(r, f.requirement):
            score, c = hit
            f.reference_text = _quote(c["text"], clean_query(f.requirement))
            f.reference_source = SourceRef(doc_id=c["doc_id"], file=c["file"], page=c["page"],
                                           bbox=json.loads(c["bbox"]) if c["bbox"] else None,
                                           chapter=c["heading"] or c["chapter"])
            f.reference_score = score
    return r.mode


def rule_clauses(con) -> dict[str, tuple[str, str]]:
    """rule id -> (quoted clause, 'file p.N') for every YAML rule: traceability even for rules that pass."""
    from .rules.engine import load_rules

    r, out = Retriever(con), {}
    for rule in load_rules():
        if hit := best_clause(r, f"{rule.requirement} {rule.title}"):
            _, c = hit
            out[rule.id] = (_quote(c["text"], clean_query(rule.requirement), 300), f"{c['file']} p.{c['page']}")
    return out
