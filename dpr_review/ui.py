"""Officer review screen. Start with:  python -m dpr_review review

Shows each machine finding with its evidence crops and clause, and records accept / edit / reject. It reads the
findings already stored by `python -m dpr_review check|report`; opening it makes no model calls.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # `streamlit run` executes this file as a script

import streamlit as st  # noqa: E402

from dpr_review import config, db, review  # noqa: E402
from dpr_review.evidence import crops_for  # noqa: E402
from dpr_review.report import NOTICE, SEVERITY_ORDER, route, status_line  # noqa: E402

ICON = {"Critical": "🔴", "Major": "🟠", "Minor": "🟡", "Advisory": "⚪"}
MARK = {"pending_review": "•", "accepted": "✓", "edited": "✎", "rejected": "✗"}


def main() -> None:
    st.set_page_config(page_title="DPR review", layout="wide")
    con = db.connect()
    try:
        _page(con)
    finally:
        con.close()


def _page(con, out_dir: Path | None = None) -> None:
    """Review screen for the findings in `con`. `out_dir` is where exports go (default: the configured storage)."""
    machine = review.stored_findings(con)
    if not machine:
        st.info("No findings stored yet. Run `python -m dpr_review report` first.")
        return
    decisions = review.latest(con)
    rows = []
    for f in machine:
        key = review.finding_key(f)
        d = decisions.get(key)
        rows.append((key, f, d, review.apply(f, d)))
    rows.sort(key=lambda r: (r[1].category == "extraction_qa", SEVERITY_ORDER[r[1].severity], r[1].check_id, r[1].title))

    st.title("DPR review")
    st.caption(NOTICE)
    done = sum(1 for r in rows if r[2])
    st.progress(done / len(rows), text=f"{done} of {len(rows)} items reviewed")
    if flash := st.session_state.pop("flash", None):
        st.success(flash)

    with st.sidebar:
        reviewer = st.text_input("Your name (recorded with each decision)", key="reviewer")
        show = st.radio("Show", ["All", "Pending", "Reviewed"], horizontal=True)
        sev = st.multiselect("Severity", list(SEVERITY_ORDER), default=list(SEVERITY_ORDER))
        visible = [r for r in rows if r[3].severity in sev
                   and (show == "All" or (show == "Pending") == (r[2] is None))]
        by_key = {r[0]: r for r in visible}
        if st.session_state.get("selected") not in by_key:
            st.session_state.pop("selected", None)
        selected = st.radio(
            "Findings", list(by_key), key="selected",
            format_func=lambda k: (f"{MARK[by_key[k][3].status]} {ICON[by_key[k][3].severity]} "
                                   f"{by_key[k][1].title[:80]}")) if by_key else None

    tab_review, tab_history, tab_export = st.tabs(["Finding", "Decision history", "Export"])
    with tab_review:
        if selected:
            _finding(con, *by_key[selected], reviewer)
        else:
            st.info("No findings match the filter.")
    with tab_history:
        _history(con, {r[0] for r in rows})
    with tab_export:
        _export(con, out_dir)


def _finding(con, key, machine, decision, shown, reviewer) -> None:
    head = f"{ICON[shown.severity]} **{shown.severity}** · {machine.check_id} · {machine.category.replace('_', ' ')}"
    st.markdown(f"{head} · confidence {machine.confidence:.2f} · route: **{route(machine)}**")
    st.subheader(machine.title)
    st.markdown(f"**Status:** {status_line(decision)}")
    if machine.category == "extraction_qa":
        st.warning("This is a check on the system's own reading of a drawing, not a DPR deficiency.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Evidence")
        crops = {id(e): p for e, p in crops_for(con, machine.evidence, 4)}
        for e in machine.evidence:
            st.markdown(f"**{e.value}**")
            st.caption(e.source.label())
            if p := crops.get(id(e)):
                st.image(str(p), caption=f"{e.source.file} · p.{e.source.page}")
    with right:
        st.markdown("#### Observation")
        st.write(shown.observation_text or machine.description)
        st.markdown("**Requirement relied on**")
        st.write(machine.requirement or "—")
        if machine.reference_text:
            src = machine.reference_source
            st.info(f"“{machine.reference_text}”\n\n{src.file}, p.{src.page} (retrieved clause, for context)")
        st.markdown("**Suggested compliance action**")
        st.write(shown.suggested_action)
        if machine.merged_from:
            with st.expander(f"Combines {len(machine.merged_from)} checks with the same cause"):
                for title in machine.merged_from:
                    st.markdown(f"- {title}")
        _decision_form(con, key, machine, shown, reviewer)


def _decision_form(con, key, machine, shown, reviewer) -> None:
    st.markdown("#### Your decision")
    with st.form(f"decide-{key}"):
        choice = st.radio("Decision", ["Accept", "Edit", "Reject", "Reset to pending"], horizontal=True)
        severity = st.selectbox("Severity (used by Edit)", review.SEVERITIES,
                                index=review.SEVERITIES.index(shown.severity))
        observation = st.text_area("Observation text (used by Edit)", shown.observation_text or machine.title, height=120)
        action = st.text_area("Compliance action (used by Edit)", shown.suggested_action, height=80)
        comment = st.text_input("Comment (required to reject)")
        if st.form_submit_button("Save decision", type="primary"):
            try:
                review.record(con, machine, choice.split()[0].lower(), reviewer, severity=severity,
                              observation=observation, action=action, comment=comment)
            except ValueError as e:
                st.error(str(e).capitalize())
            else:
                st.session_state["flash"] = f"Saved: {choice.lower()} — {machine.title[:80]}"
                st.rerun()


def _history(con, current: set[str]) -> None:
    rows = review.history(con)
    if not rows:
        st.info("No decisions yet.")
        return
    gone = len(set(review.latest(con)) - current)
    if gone:
        st.warning(f"{gone} decision(s) belong to findings the latest check run no longer produces.")
    import json

    st.dataframe([{"time (UTC)": r["ts"], "reviewer": r["reviewer"], "decision": r["decision"],
                   "finding": json.loads(r["snapshot"])["title"], "new severity": r["severity"] or "",
                   "comment": r["comment"]} for r in rows], hide_index=True)


def _export(con, out_dir: Path | None = None) -> None:
    st.write("Rebuilds the Excel / JSON / HTML / PDF register with your decisions applied. "
             "Rejected observations move to a separate section with the reason.")
    if st.button("Build reviewed report", type="primary"):
        from dpr_review.report import write

        with st.spinner("Running checks and writing the report…"):
            st.session_state["export"] = write(con, out_dir)
            st.session_state["labels"] = review.export_labels(con, (out_dir.parent if out_dir else config.STORAGE_DIR) / "review" / "labels.jsonl")
    if out := st.session_state.get("export"):
        st.success(f"{out['observations']} observation(s) written; {st.session_state['labels']} decision label(s) exported.")
        for kind in ("xlsx", "pdf", "json"):
            if out.get(kind):
                p = Path(out[kind])
                st.download_button(f"Download {p.name}", p.read_bytes(), file_name=p.name, key=f"dl-{kind}")


if __name__ == "__main__":  # `streamlit run` runs the file as __main__; importing it (hosted app) runs nothing
    main()
