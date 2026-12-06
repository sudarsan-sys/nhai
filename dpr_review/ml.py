"""Traditional ML: page-level document-type classifier (TF-IDF + logistic regression).

Purpose: the rule-based classifier (ingest/intake.py) handles file names and title pages it knows; when it returns
"unknown" (renamed files, new consultants' layouts), intake asks this model, by majority vote over pages.

Evaluation is reported two ways, because pages of one document are not independent:
* random 5-fold CV over pages (optimistic);
* tail hold-out: train on the first 70 % of every document, test on the last 30 % (closer to a new document).
Training data here is one project's DPR set, so the numbers describe this corpus only.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from . import config

MODEL_DIR = config.STORAGE_DIR / "models"
MODEL_PATH = MODEL_DIR / "doc_classifier.joblib"
MIN_CHARS = 40


def _pages(con) -> list[tuple[str, str, int, int]]:
    """(text, doc_type, doc_id, page_no) for every page with usable text."""
    out = []
    for r in con.execute("SELECT b.doc_id, b.page_no, d.doc_type, group_concat(b.text, ' ') AS text FROM blocks b "
                         "JOIN documents d ON d.id=b.doc_id WHERE b.is_boilerplate=0 AND d.doc_type!='unknown' "
                         "GROUP BY b.doc_id, b.page_no ORDER BY b.doc_id, b.page_no"):
        text = " ".join((r["text"] or "").split())
        if len(text) >= MIN_CHARS:
            out.append((text, r["doc_type"], r["doc_id"], r["page_no"]))
    return out


def _model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=40000,
                        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{1,}\b"),  # words, not chainage digits
        LogisticRegression(max_iter=3000, class_weight="balanced"))


def train(con) -> dict:
    pages = _pages(con)
    X = [p[0] for p in pages]
    y = [p[1] for p in pages]
    counts = Counter(y)
    if len(counts) < 2 or min(counts.values()) < 2:
        return {"trained": False, "reason": "need at least two document types with two text pages each", "classes": dict(counts)}
    folds = min(5, min(counts.values()))
    pred = cross_val_predict(_model(), X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=7))
    cv = {"accuracy": round(accuracy_score(y, pred), 3), "macro_f1": round(f1_score(y, pred, average="macro"), 3)}

    # tail hold-out: first 70 % of each document for training, last 30 % for testing
    by_doc: dict[int, list[int]] = {}
    for i, p in enumerate(pages):
        by_doc.setdefault(p[2], []).append(i)
    tr, te = [], []
    for idx in by_doc.values():
        cut = max(1, int(len(idx) * 0.7))
        tr += idx[:cut]
        te += idx[cut:]
    m = _model().fit([X[i] for i in tr], [y[i] for i in tr])
    yp = m.predict([X[i] for i in te])
    yt = [y[i] for i in te]
    tail = {"accuracy": round(accuracy_score(yt, yp), 3), "macro_f1": round(f1_score(yt, yp, average="macro"), 3),
            "test_pages": len(te)}
    # how intake uses it: majority vote over a document's (held-out) pages
    doc_ok = 0
    for doc_id, idx in by_doc.items():
        tail_idx = [i for i in idx if i in set(te)]
        if tail_idx:
            vote = Counter(m.predict([X[i] for i in tail_idx])).most_common(1)[0][0]
            doc_ok += vote == y[tail_idx[0]]
    tail["document_vote_accuracy"] = f"{doc_ok}/{sum(1 for idx in by_doc.values() if any(i in set(te) for i in idx))}"

    final = _model().fit(X, y)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"model": "tfidf(1-2gram)+logreg", "trained": datetime.now().isoformat(timespec="seconds"),
            "pages": len(pages), "classes": dict(counts), "cv_5fold": cv, "tail_holdout": tail}
    joblib.dump({"model": final, "meta": meta}, MODEL_PATH)
    (MODEL_DIR / "doc_classifier.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")  # registry entry
    return meta


def classify_document(page_texts: list[str]) -> tuple[str, float] | None:
    """Majority vote over pages -> (doc_type, share of pages voting for it); None if no model."""
    if not MODEL_PATH.exists():
        return None
    texts = [t for t in page_texts if len(t) >= MIN_CHARS]
    if not texts:
        return None
    votes = Counter(joblib.load(MODEL_PATH)["model"].predict(texts))
    label, n = votes.most_common(1)[0]
    return str(label), round(n / len(texts), 2)
