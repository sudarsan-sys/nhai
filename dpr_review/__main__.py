"""Command line: python -m dpr_review <command>

  ingest <files/folders> [--force]   intake + extraction + parsers
  check                              run deterministic checks, store findings
  status                             what is in the store
  findings [--json out.json]         list (or export) findings
  providers                          which model / OCR engines are usable right now
  ocr [--limit N]                    OCR pages flagged needs_ocr with the available engine
  vision                             model-dependent extraction (drawing location tables); cached
  reparse                            re-run deterministic parsers on stored documents (no re-extraction)
  report [--out DIR]                 run checks and write the Excel observation register + JSON
  index                              build the clause index (chunks + embeddings) used to quote requirements
  train                              train + evaluate the ML document classifier (saved with its metrics)
  clause "<question>" [-k N]         semantic search over the requirement clauses (Schedules B/C/D)
  review [--port N]                  officer review screen (accept / edit / reject), on localhost
  evaluate [--seed N]                error-injection accuracy run on copies of the store and PDFs
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import config, db
from .pipeline import discover, reparse, run_file, run_vision
from .providers.llm import USAGE, get_provider
from .providers.ocr import engines, run_pending
from .validate.checks import run_all

BANNER = "Machine-generated — for review by NHAI officer."


def cmd_ingest(args, con):
    files = discover(args.paths)
    if not files:
        print("no files found")
        return 1
    failed = 0
    for f in files:
        t0 = time.time()
        try:
            r = run_file(con, f, force=args.force)
        except Exception as e:  # one unreadable file must not stop the rest of the submission
            con.rollback()
            failed += 1
            print(f"[{time.time() - t0:5.1f}s] {f.name}: FAILED ({type(e).__name__}: {str(e)[:150]})")
            continue
        extra = ""
        if "kinds" in r:
            extra = f" pages={r['pages']} {r['kinds']} facts={r['facts']}"
            if r.get("needs_ocr"):
                extra += f" needs_ocr={r['needs_ocr']}"
        print(f"[{time.time() - t0:5.1f}s] {r['file']}: {r['status']} ({r.get('doc_type', '-')}){extra}")
    return 1 if failed else 0


def cmd_check(args, con):
    results = run_all(con)
    con.commit()
    n = 0
    for r in results:
        status = "PEND" if r.passed is None else "PASS" if r.passed else "FAIL"
        print(f"{status}  {r.check_id:8} {r.name}: {r.detail}")
        for f in r.findings:
            n += 1
            print(f"        [{f.severity}] {f.title}")
            for e in f.evidence:
                print(f"            - {e.value}  ⟵  {e.source.label()}")
    from .validate.consolidate import consolidate
    merged = consolidate([f for r in results for f in r.findings])
    print(f"\n{n} raw finding(s) -> {len(merged)} observation(s) after grouping by root cause. {BANNER}")
    return 0


def cmd_status(args, con):
    for r in con.execute("SELECT id, filename, doc_type, file_format, page_count, status FROM documents ORDER BY id"):
        kinds = dict(con.execute("SELECT kind, COUNT(*) FROM pages WHERE doc_id=? GROUP BY kind", (r["id"],)).fetchall())
        nf = con.execute("SELECT COUNT(*) FROM facts WHERE doc_id=?", (r["id"],)).fetchone()[0]
        print(f"#{r['id']:<3} {r['doc_type']:16} {r['page_count'] or '-':>4}p facts={nf:<4} {kinds}  {r['filename']}")
    ocr = con.execute("SELECT COUNT(*) FROM pages WHERE needs_ocr=1 AND ocr_status='pending'").fetchone()[0]
    fnd = con.execute("SELECT severity, COUNT(*) FROM findings GROUP BY severity").fetchall()
    print(f"\npages awaiting OCR: {ocr}   findings: {dict(fnd) or 0}")
    return 0


def cmd_findings(args, con):
    rows = [json.loads(r["payload"]) | {"id": r["id"], "status": r["status"]}
            for r in con.execute("SELECT id, payload, status FROM findings ORDER BY id")]
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"notice": BANNER, "findings": rows}, f, ensure_ascii=False, indent=2)
        print(f"wrote {len(rows)} findings to {args.json}")
    else:
        for r in rows:
            print(f"#{r['id']} [{r['severity']}] {r['check_id']}: {r['title']}  ({r['status']})")
    return 0


def cmd_providers(args, con):
    p = get_provider()
    print(f"LLM_PROVIDER={config.LLM_PROVIDER}  model={p.model or '-'}  "
          f"{'AVAILABLE' if p.available else 'unavailable: ' + p.why_unavailable()}")
    if config.LLM_FALLBACK:
        print(f"LLM_FALLBACK={config.LLM_FALLBACK}")
    for name in ("nebius", "gemini", "ollama"):
        q = get_provider(name)
        print(f"  {name:7} {'available' if q.available else 'unavailable: ' + q.why_unavailable()}")
    print("OCR engines:", engines(p))
    return 0


def cmd_ocr(args, con):
    print(run_pending(con, limit=args.limit, retry_failed=args.retry_failed))
    return 0


def cmd_vision(args, con):
    print(run_vision(con))
    return 0


def cmd_reparse(args, con):
    for r in con.execute("SELECT id, filename FROM documents WHERE status='extracted' ORDER BY id").fetchall():
        print(f"{r['filename']}: {reparse(con, r['id'])} facts")
    return 0


def cmd_index(args, con):
    from . import rag
    print({"chunks": rag.build_chunks(con), **rag.build_vectors(con), "retrieval": rag.Retriever(con).mode})
    return 0


def cmd_train(args, con):
    from .ml import train
    print(json.dumps(train(con), indent=2))
    return 0


def cmd_clause(args, con):
    from . import rag
    r = rag.Retriever(con)
    print(f"retrieval: {r.mode}")
    for score, c in r.search(rag.clean_query(args.question), k=args.k):
        print()
        print(f"[{score:.2f}] {c['file']} p.{c['page']} · {c['heading'][:70]}")
        print(f"  {rag._quote(c['text'], args.question, 360)}")
    return 0


def cmd_report(args, con):
    from .report import write
    out = write(con, args.out)
    print(json.dumps(out, indent=2))
    return 0


def cmd_review(args, con):
    import subprocess

    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(config.ROOT / "dpr_review" / "ui.py"),
                            "--server.port", str(args.port), "--server.address", "127.0.0.1",
                            "--browser.gatherUsageStats", "false"], cwd=config.ROOT)


def cmd_evaluate(args, con):
    from .eval.inject import evaluate

    out = evaluate(con, seed=args.seed, per_class=args.per_class, documents=not args.no_documents)
    print(out["summary_text"])
    print(f"details: {out['report']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="dpr_review", description="AI-assisted DPR review pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ingest"); s.add_argument("paths", nargs="+"); s.add_argument("--force", action="store_true")
    sub.add_parser("check"); sub.add_parser("status"); sub.add_parser("providers")
    s = sub.add_parser("findings"); s.add_argument("--json")
    s = sub.add_parser("ocr"); s.add_argument("--limit", type=int); s.add_argument("--retry-failed", action="store_true")
    sub.add_parser("vision"); sub.add_parser("reparse")
    s = sub.add_parser("report"); s.add_argument("--out")
    sub.add_parser("index"); sub.add_parser("train")
    s = sub.add_parser("clause"); s.add_argument("question"); s.add_argument("-k", type=int, default=3)
    s = sub.add_parser("review"); s.add_argument("--port", type=int, default=8501)
    s = sub.add_parser("evaluate"); s.add_argument("--seed", type=int, default=7)
    s.add_argument("--per-class", type=int, default=10); s.add_argument("--no-documents", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    con = db.connect()
    try:
        return {"ingest": cmd_ingest, "check": cmd_check, "status": cmd_status, "findings": cmd_findings,
                "providers": cmd_providers, "ocr": cmd_ocr, "vision": cmd_vision,
                "reparse": cmd_reparse, "report": cmd_report, "index": cmd_index, "train": cmd_train, "clause": cmd_clause,
                "review": cmd_review, "evaluate": cmd_evaluate}[args.cmd](args, con)
    finally:
        con.close()
        if USAGE:  # what this run cost against the rate limits (cached answers cost nothing)
            print("model calls: " + ", ".join(f"{k}: {v}" for k, v in sorted(USAGE.items())), file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
