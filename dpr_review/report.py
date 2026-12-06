"""Findings report: severity rollup, review routing, Excel workbook + JSON.

Review routing (human-in-the-loop): every finding is machine-generated and pending officer review; findings
that are Critical, or whose confidence is below REVIEW_CONFIDENCE, are routed to "verify first".
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from . import config, review
from .models import Finding
from .evidence import crops_for
from .validate.checks import CheckResult, run_all

NOTICE = "Machine-generated — for review by NHAI officer. Findings assist, and do not replace, the appraisal."
SEVERITY_ORDER = {"Critical": 0, "Major": 1, "Minor": 2, "Advisory": 3}
REVIEW_CONFIDENCE = 0.7
FILL = {"Critical": "F8D7DA", "Major": "FDE2C8", "Minor": "FFF3CD", "Advisory": "E2E8F0"}


def route(f: Finding) -> str:
    return "verify first" if f.severity == "Critical" or f.confidence < REVIEW_CONFIDENCE else "review"


def _evidence_text(f: Finding) -> str:
    return "\n".join(f"• {e.value} — {e.source.label()}" for e in f.evidence)


def build(con) -> tuple[list[CheckResult], list[Finding], dict[int, str]]:
    """Run the checks and apply officer decisions. Returns (results, findings, id(finding) -> status line)."""
    results = run_all(con)
    con.commit()
    decisions = review.latest(con)
    findings, notes = [], {}
    for f in review.stored_findings(con):
        d = decisions.get(review.finding_key(f))
        f = review.apply(f, d)
        findings.append(f)
        notes[id(f)] = status_line(d)
    findings.sort(key=lambda f: (SEVERITY_ORDER[f.severity], f.check_id, f.title))
    return results, findings, notes


def status_line(decision: dict | None) -> str:
    if not decision:
        return "Pending officer review"
    word = review.DECISIONS[decision["decision"]].capitalize()
    line = f"{word} by {decision['reviewer']} on {decision['ts'][:10]}"
    return f"{line}: {decision['comment']}" if decision["comment"] else line


def _sheet(wb, title, header, rows, widths):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1E3A5F")
    for r in rows:
        ws.append(r)
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    return ws


def _ref_text(f: Finding) -> str:
    if not f.reference_text:
        return ""
    src = f.reference_source
    return f"“{f.reference_text}” — {src.file}, {src.chapter or ''} p.{src.page}"


def write(con, out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir or config.STORAGE_DIR / "report")
    out_dir.mkdir(parents=True, exist_ok=True)
    results, all_findings, notes = build(con)
    # extraction-QA items (the system doubting its own reading) are kept apart from DPR observations,
    # and observations an officer rejected leave the register but stay listed with the reason
    findings = [f for f in all_findings if f.category != "extraction_qa" and f.status != "rejected"]
    rejected = [f for f in all_findings if f.category != "extraction_qa" and f.status == "rejected"]
    qa = [f for f in all_findings if f.category == "extraction_qa" and f.status != "rejected"]
    reviewed = sum(f.status != "pending_review" for f in findings) + len(rejected)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    docs = [dict(r) for r in con.execute("SELECT id, filename, doc_type, page_count FROM documents ORDER BY id")]

    sev = Counter(f.severity for f in findings)
    status = Counter("pending" if r.passed is None else "pass" if r.passed else "fail" for r in results)
    routes = Counter(route(f) for f in findings)
    crops = {i: crops_for(con, f.evidence, 4) for i, f in enumerate(findings, 1)}

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    lines = [["DPR review — observation register"], [NOTICE], [f"Generated {stamp}"], [],
             ["Documents reviewed", len(docs)], ["Checks run", len(results)],
             ["  passed", status["pass"]], ["  failed", status["fail"]], ["  pending (needs data / model step)", status["pending"]], [],
             ["Observations", len(findings)]] + [[f"  {s}", sev.get(s, 0)] for s in SEVERITY_ORDER] + [
             [], ["Routed to 'verify first' (Critical or confidence < 0.7)", routes.get("verify first", 0)],
             ["Routed to 'review'", routes.get("review", 0)],
             ["Reading-QA items (system's own uncertain readings, see sheet)", len(qa)],
             [], ["Reviewed by an officer", reviewed], ["Rejected (see 'Rejected' sheet)", len(rejected)]]
    for line in lines:
        ws.append(line)
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"].font = Font(italic=True, color="9A3412")
    ws.column_dimensions["A"].width = 64
    ws.column_dimensions["B"].width = 12

    fs = _sheet(wb, "Observations",
                ["#", "Check", "Severity", "Category", "Confidence", "Route", "Observation", "Details",
                 "Evidence (value — document · chapter · page · table)", "Requirement relied on",
                 "Requirement text (retrieved clause)", "Compliance action", "Evidence images", "Status"],
                [[i, f.check_id, f.severity, f.category, f.confidence, route(f), f.observation_text or f.title,
                  f.description + ("\n\nCombines:\n" + "\n".join(f"– {m}" for m in f.merged_from) if f.merged_from else ""),
                  _evidence_text(f), f.requirement or "", _ref_text(f), f.suggested_action,
                  "\n".join(f"evidence/{p.name}" for _, p in crops[i]), notes[id(f)]]
                 for i, f in enumerate(findings, 1)],
                [5, 12, 10, 14, 10, 12, 60, 55, 65, 45, 60, 45, 30, 32])
    if rejected:
        _sheet(wb, "Rejected", ["Check", "Severity", "Observation", "Decision and reason", "Evidence"],
               [[f.check_id, f.severity, f.observation_text or f.title, notes[id(f)], _evidence_text(f)] for f in rejected],
               [12, 10, 70, 50, 65])
    for row in fs.iter_rows(min_row=2):
        row[2].fill = PatternFill("solid", fgColor=FILL[row[2].value])

    _sheet(wb, "Evidence", ["Obs #", "Check", "Value", "Document", "Chapter", "Page", "Table / drawing", "Cell / row", "Box (pt)"],
           [[i, f.check_id, e.value, e.source.file, e.source.chapter or "", e.source.page, e.source.table or "",
             e.source.cell or "", ",".join(f"{v:g}" for v in e.source.bbox) if e.source.bbox else ""]
            for i, f in enumerate(findings, 1) for e in f.evidence],
           [7, 12, 45, 40, 35, 7, 28, 12, 22])
    _sheet(wb, "Reading QA", ["Check", "Item", "Evidence", "Action"],
           [[f.check_id, f.title, _evidence_text(f), f.suggested_action] for f in qa], [12, 80, 70, 40])
    from .rag import rule_clauses
    clauses = rule_clauses(con)  # verbatim requirement text behind each YAML rule (traceability)
    _sheet(wb, "Checks", ["Check", "Name", "Result", "Detail", "Findings", "Requirement clause (retrieved)"],
           [[r.check_id, r.name, "PENDING" if r.passed is None else "PASS" if r.passed else "FAIL", r.detail, len(r.findings),
             f"“{clauses[r.check_id][0]}” — {clauses[r.check_id][1]}" if r.check_id in clauses else ""]
            for r in results], [14, 55, 10, 60, 10, 70])
    _sheet(wb, "Documents", ["#", "File", "Type", "Pages"],
           [[d["id"], d["filename"], d["doc_type"], d["page_count"]] for d in docs], [5, 50, 18, 8])

    xlsx = out_dir / "dpr_observations.xlsx"
    wb.save(xlsx)
    js = out_dir / "dpr_observations.json"
    js.write_text(json.dumps({
        "notice": NOTICE, "generated": stamp, "documents": docs,
        "checks": [{"id": r.check_id, "name": r.name, "result": None if r.passed is None else r.passed, "detail": r.detail}
                   for r in results],
        "findings": [f.model_dump() | {"route": route(f), "review": notes[id(f)], "evidence_images":[f"evidence/{p.name}" for _, p in crops[i]]}
                     for i, f in enumerate(findings, 1)],
        "rejected": [f.model_dump() | {"review": notes[id(f)]} for f in rejected],
        "reading_qa": [f.model_dump() for f in qa],
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    html = out_dir / "dpr_observations.html"
    html.write_text(_html(findings=findings, rejected=rejected, notes=[notes[id(f)] for f in findings],
                          rejected_notes=[notes[id(f)] for f in rejected], qa=qa, results=results, docs=docs,
                          crops=crops, stamp=stamp, sev=sev, status=status, routes=routes, clauses=clauses),
                    encoding="utf-8")
    pdf = _to_pdf(html)
    return {"xlsx": str(xlsx), "json": str(js), "html": str(html), "pdf": str(pdf) if pdf else None,
            "observations": len(findings), "by_severity": dict(sev), "reading_qa": len(qa),
            "checks": dict(status), "routes": dict(routes)}


def _html(**context) -> str:
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    env = Environment(loader=FileSystemLoader(str(Path(__file__).with_name("templates"))),
                      autoescape=select_autoescape(["html"]))
    return env.get_template("report.html").render(
        notice=NOTICE, route=route, severities=list(SEVERITY_ORDER), ref=_ref_text, **context)


def _to_pdf(html: Path) -> Path | None:
    """Print the HTML to PDF with a headless Chromium browser (Edge/Chrome), if one is installed."""
    import shutil
    import subprocess

    pdf = html.with_suffix(".pdf")
    try:
        pdf.unlink(missing_ok=True)  # never hand back an older PDF if printing fails
    except PermissionError:          # open in a viewer: cannot be replaced, so report no PDF
        return None
    for exe in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                shutil.which("chromium") or "", shutil.which("google-chrome") or ""):
        if exe and Path(exe).exists():
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            f"--print-to-pdf={pdf}", html.resolve().as_uri()], capture_output=True, timeout=180)
            return pdf if _wait_for_file(pdf) else None
    return None


def _wait_for_file(path: Path, timeout: float = 60) -> bool:
    """Edge's launcher can return before its child process has written the file: wait until the size settles."""
    import time

    end, last = time.time() + timeout, -1
    while time.time() < end:
        size = path.stat().st_size if path.exists() else -1
        if size > 0 and size == last:
            return True
        last = size
        time.sleep(0.5)
    return False
