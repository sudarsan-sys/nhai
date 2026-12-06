"""Hosted version of the DPR review tool: upload a DPR set, run the pipeline, review the findings.

No DPR material ships with this app. Each browser session gets its own temporary folder; the pipeline runs there
as a separate process (the same commands as the command line), and the folder is deleted after a few hours.
Model steps (OCR of scans, drawing reading, clause embeddings) are OFF unless the user supplies their own key here.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = Path(os.getenv("DPR_HOSTED_DIR", Path(tempfile.gettempdir()) / "dpr_hosted"))
os.environ.setdefault("DPR_STORAGE_DIR", str(BASE / "shared"))  # evidence crops of this process; keys include the session path
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dpr_review import db  # noqa: E402
from dpr_review.report import NOTICE  # noqa: E402
from dpr_review.ui import _page as review_page  # noqa: E402

KEEP_HOURS = 3
MAX_TOTAL_MB = 250
STEP_TIMEOUT_S = 1500
st.set_page_config(page_title="AI-Assisted DPR Review", page_icon="🛣️", layout="wide")


@st.cache_resource
def _gate() -> threading.Semaphore:
    return threading.Semaphore(1)  # one analysis at a time: table detection needs memory


def _cleanup() -> None:
    (BASE / "sessions").mkdir(parents=True, exist_ok=True)
    for d in (BASE / "sessions").iterdir():
        if d.is_dir() and time.time() - d.stat().st_mtime > KEEP_HOURS * 3600:
            shutil.rmtree(d, ignore_errors=True)


def _env(sess: Path, provider: str, key: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update(DPR_STORAGE_DIR=str(sess / "storage"), PYTHONIOENCODING="utf-8", LLM_PROVIDER="none",
               ALLOW_CLOUD_LLM="false", LLM_FALLBACK="")
    env.pop("DPR_DB_PATH", None)
    if provider != "None" and key.strip():
        env.update(LLM_PROVIDER=provider.lower(), ALLOW_CLOUD_LLM="true",
                   **{f"{provider.upper()}_API_KEY": key.strip()})
    return env


def _steps(files: list[Path], model: bool) -> list[tuple[str, list[str]]]:
    steps = [("Reading documents", ["ingest", *map(str, files)])]
    if model:
        steps += [("OCR of scanned pages", ["ocr"]), ("Reading drawing tables with the model", ["vision"]),
                  ("Indexing requirement clauses", ["index"])]
    steps.append(("Running checks and writing the report", ["report"]))
    return steps


def _run(sess: Path, files: list[Path], provider: str, key: str) -> bool:
    env, ok = _env(sess, provider, key), True
    model = provider != "None" and bool(key.strip())
    with st.status("Analysing the documents…", expanded=True) as status:
        for label, args in _steps(files, model):
            st.write(f"**{label}**")
            t0 = time.time()
            try:
                p = subprocess.run([sys.executable, "-m", "dpr_review", *args], cwd=ROOT, env=env, capture_output=True,
                                   text=True, timeout=STEP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                st.error(f"{label} took too long and was stopped.")
                ok = False
                break
            out = (p.stdout or "").strip().splitlines()
            st.caption(f"{time.time() - t0:.0f}s · " + " | ".join(l[:110] for l in out[-3:]))
            if p.returncode and args[0] != "ingest":  # ingest exits 1 when one file failed; others still count
                st.error(f"{label} failed: {(p.stderr or '')[-400:]}")
                ok = False
                break
        status.update(label="Analysis finished" if ok else "Analysis stopped", state="complete" if ok else "error")
    return ok


def _upload_page() -> None:
    st.title("AI-Assisted DPR Review")
    st.caption("NHAI Innovation Hackathon 8.0 · " + NOTICE)
    st.markdown(
        "Upload the DPR documents (main report, Schedules A–D, TCS schedule, TCS drawings, pavement and traffic reports). "
        "The tool extracts the facts, checks them against each other and against the Schedule requirements, and lists "
        "each discrepancy with its source page, an evidence crop, the requirement and a suggested action. "
        "You can then **accept, edit or reject** each finding.")
    st.info("**Privacy.** No DPR material is bundled with this app. Your files are kept in a temporary folder that only this "
            f"session uses and are deleted after about {KEEP_HOURS} hours. No model is used unless you add your own key below.")
    ups = st.file_uploader("DPR documents (PDF)", type=["pdf"], accept_multiple_files=True)
    with st.expander("Optional: use a model for scanned pages and drawing tables (your own key)"):
        st.write("Without a key, scanned pages and the raster drawing tables stay *pending* and some drawing checks "
                 "are skipped; everything else runs. With a key, only those pages are sent to the provider you choose. "
                 "The key is used for this run only and is not stored.")
        provider = st.selectbox("Provider", ["None", "Nebius", "Gemini"])
        key = st.text_input("API key", type="password") if provider != "None" else ""
    if not ups:
        return
    total = sum(u.size for u in ups) / 1e6
    st.write(f"{len(ups)} file(s), {total:.1f} MB")
    if total > MAX_TOTAL_MB:
        st.error(f"Total size is over {MAX_TOTAL_MB} MB.")
        return
    if not st.button("Run the review", type="primary"):
        return
    gate = _gate()
    if not gate.acquire(blocking=False):
        st.warning("Another analysis is running. Please try again in a few minutes.")
        return
    try:
        _cleanup()
        sess = BASE / "sessions" / uuid.uuid4().hex[:12]
        (sess / "in").mkdir(parents=True)
        files = []
        for u in ups:
            name = "".join(c for c in Path(u.name).name if c.isalnum() or c in " ._-()") or "file.pdf"
            p = sess / "in" / name
            p.write_bytes(u.getbuffer())
            files.append(p)
        if _run(sess, files, provider, key):
            st.session_state["sess"] = str(sess)
            st.rerun()
    finally:
        gate.release()


def main() -> None:
    sess = st.session_state.get("sess")
    if not sess or not (Path(sess) / "storage" / "dpr.sqlite").exists():
        _upload_page()
        return
    with st.sidebar:
        if st.button("Start over with new documents"):
            shutil.rmtree(sess, ignore_errors=True)
            st.session_state.clear()
            st.rerun()
    con = db.connect(Path(sess) / "storage" / "dpr.sqlite")
    try:
        review_page(con, Path(sess) / "storage" / "report")
    finally:
        con.close()


main()
