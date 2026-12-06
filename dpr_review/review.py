"""Human-in-the-loop review: officer decisions on machine findings (label store + audit trail).

The machine's findings are never altered. Each decision is appended to `reviews` under a stable key of the
finding's own content, so
  * re-running the checks keeps the decision attached to the same finding,
  * a finding whose title or evidence values change gets a new key and is pending review again,
  * the full decision history stays available (audit, and labels for later model training).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import db
from .models import Finding

DECISIONS = {"accept": "accepted", "edit": "edited", "reject": "rejected", "reset": "pending_review"}
SEVERITIES = ("Critical", "Major", "Minor", "Advisory")

SCHEMA = """CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY, finding_key TEXT NOT NULL, ts TEXT, reviewer TEXT, decision TEXT,
    severity TEXT, observation TEXT, action TEXT, comment TEXT, snapshot TEXT)"""


def finding_key(f: Finding) -> str:
    """Identity of a finding across re-runs. Wording (LLM) and the corroborating vision read are excluded."""
    evidence = sorted({(e.source.file, e.source.page or 0, e.value) for e in f.evidence
                       if "vision read" not in e.value})
    raw = json.dumps([f.check_id, f.title, evidence], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _ensure(con) -> None:
    con.execute(SCHEMA)


def record(con, f: Finding, decision: str, reviewer: str, *, severity: str | None = None,
           observation: str | None = None, action: str | None = None, comment: str = "") -> None:
    reviewer, comment = reviewer.strip(), comment.strip()
    if decision not in DECISIONS:
        raise ValueError(f"unknown decision: {decision}")
    if not reviewer:
        raise ValueError("reviewer name is required")
    if decision == "reject" and not comment:
        raise ValueError("a reason is required to reject a finding")
    if severity and severity not in SEVERITIES:
        raise ValueError(f"unknown severity: {severity}")
    if decision != "edit":
        severity = observation = action = None
    else:
        # store only what the officer actually changed
        severity = severity if severity != f.severity else None
        observation = observation.strip() if observation and observation.strip() != (f.observation_text or f.title) else None
        action = action.strip() if action and action.strip() != f.suggested_action else None
        if not (severity or observation or action):
            raise ValueError("nothing was changed: use Accept instead")
    _ensure(con)
    key = finding_key(f)
    con.execute("INSERT INTO reviews (finding_key, ts, reviewer, decision, severity, observation, action, comment,"
                " snapshot) VALUES (?,?,?,?,?,?,?,?,?)",
                (key, db.now(), reviewer, decision, severity, observation, action, comment, f.model_dump_json()))
    db.audit(con, f"review.{decision}", {"finding_key": key, "check_id": f.check_id, "title": f.title,
                                         "severity": severity, "comment": comment}, actor=reviewer)
    con.commit()


def latest(con) -> dict[str, dict]:
    """finding_key -> the decision in force (a later 'reset' removes it)."""
    _ensure(con)
    out: dict[str, dict] = {}
    for r in con.execute("SELECT * FROM reviews ORDER BY id"):
        if r["decision"] == "reset":
            out.pop(r["finding_key"], None)
        else:
            out[r["finding_key"]] = dict(r)
    return out


def history(con) -> list[dict]:
    _ensure(con)
    return [dict(r) for r in con.execute("SELECT * FROM reviews ORDER BY id DESC")]


def apply(f: Finding, decision: dict | None) -> Finding:
    """The finding as the officer decided it (a copy; the stored machine finding is unchanged)."""
    if not decision:
        return f
    update: dict = {"status": DECISIONS[decision["decision"]]}
    if decision["severity"]:
        update["severity"] = decision["severity"]
    if decision["observation"]:
        update["observation_text"] = decision["observation"]
    if decision["action"]:
        update["suggested_action"] = decision["action"]
    return f.model_copy(update=update)


def stored_findings(con) -> list[Finding]:
    return [Finding.model_validate_json(r["payload"]) for r in con.execute("SELECT payload FROM findings ORDER BY id")]


def export_labels(con, path: Path) -> int:
    """JSON Lines: one decision per line with the finding as the officer saw it (training / accuracy data)."""
    rows = list(reversed(history(con)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            r = {**r, "snapshot": json.loads(r["snapshot"])}
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)
