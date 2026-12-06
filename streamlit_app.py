"""Public project page for the NHAI Hackathon 8.0 entry. Documentation only: no sample DPR material, quotations,
page crops or finding values are shown here (the hackathon notice forbids publishing the sample material)."""
from pathlib import Path

import streamlit as st

A = Path(__file__).parent / "assets"
st.set_page_config(page_title="AI-Assisted DPR Review", page_icon="🛣️", layout="wide")

st.title("AI-Assisted DPR Review")
st.caption("NHAI Innovation Hackathon 8.0 · AI-enabled automation of checks in the review and validation of Detailed Project Reports")
st.info("Every observation the tool produces is marked **“Machine-generated — for review by NHAI officer.”** "
        "It assists the appraisal and does not replace it. This page is documentation only: the sample DPR material "
        "may not be published, so no sample content is shown here.")

tabs = st.tabs(["Overview", "Architecture", "Checks", "Drawings", "AI and guardrails", "Accuracy", "Efficiency", "Limitations and roadmap"])

with tabs[0]:
    st.subheader("The problem")
    st.write("A DPR is a set of large documents (the worked example has 9 PDFs and 509 pages). The same facts appear in "
             "several of them: design chainage limits, structure counts, side-road widths, pavement layers, "
             "typical cross-section (TCS) types per stretch. Reviewers must confirm by hand that these agree, that the "
             "arithmetic is right and that Schedule requirements are met.")
    st.subheader("The solution")
    st.write("Every document is read into one fact store where each value keeps its **source (file, page, table or "
             "drawing, position)**. Rules and arithmetic compare the facts across documents. Each discrepancy becomes a "
             "**finding** with a severity (Critical / Major / Minor / Advisory), the requirement it breaks, a suggested "
             "action and **cropped evidence images**. An officer accepts, edits or rejects each finding, and the "
             "decisions are stored as labels. It is not a chatbot.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents / pages read", "9 / 509")
    c2.metric("Checks", "31")
    c3.metric("Observations on the sample", "10")
    c4.metric("Pages sent to a model", "8%")
    st.markdown("**Principle:** deterministic first, model last. *The model proposes; rules and ML verify.*")

with tabs[1]:
    st.image(str(A / "architecture.png"), caption="End-to-end pipeline")
    st.markdown("""
| Stage | Role |
|---|---|
| Intake | File-type check by signature, size limit, duplicate detection, document-type classification |
| Page routing | Text, table, scanned, drawing or blank |
| Extraction | Text blocks with positions, tables, chapters; drawings read from vector text |
| Normalisation | Chainage `12+345` stored as 12345 m; units and numbers standardised |
| Validation | Arithmetic, continuity, cross-document agreement, YAML requirement rules |
| Consolidation | Findings with one root cause merged, all evidence kept |
| Explanation | Clause retrieval (BM25 + embeddings) and wording with a number guardrail |
| Review | Accept / edit / reject with a name and reason; append-only audit |
| Reports | Excel register, JSON, HTML, PDF |
""")

with tabs[2]:
    st.markdown("""
| ID | What is checked |
|---|---|
| TCS-01..03 | TCS Schedule row arithmetic, continuity, coverage of the design span |
| XDOC-01..02 | Design span and length agree across all documents |
| TCSD-01 | Every TCS type has a drawing |
| TCSD-02 | Drawing title, TCS Schedule description and dimensions describe the same section |
| TCSD-03..06 | Drawing widths, pavement layers and dimension chains vs Schedule B and the DPR |
| TCSD-07..08 | Drawing location tables vs TCS Schedule; vector reader vs vision reader |
| SCHB-01 | Schedule B TCS table = TCS Schedule |
| SR-01..03 | Side-road table: reference, length arithmetic, width vs drawing |
| STR-01..02 | Structure counts across documents; structure location vs approach section (labelled an assumption) |
| FAC-01 | Facilities lie within project limits |
| SB-* | 12 YAML requirement rules with clause references |
""")
    st.write("Each check ends pass, fail or **pending** (needed data not extracted). Pending is shown, never counted as a pass. "
             "Critical or low-confidence findings are routed **verify first**.")

with tabs[3]:
    st.markdown("""
TCS drawings are vector CAD exports, so dimensions and labels are real text with coordinates.

- **Layer A, vector reader:** title block, dimensions matched to the nearest dimension line and label, pavement layers, and a self-check that the dimension chain adds up. Exact and free.
- **Layer B, vision model:** reads the whole sheet independently and returns strict JSON; also transcribes raster location tables.
- **Layer C, agreement:** values both readers give are corroborated. Disagreements go to a *Reading QA* list and are not relied on.

Result on the worked example: 17 of 19 sheets agree fully; both disagreements were checked by eye and the vector reader was right.
""")

with tabs[4]:
    st.markdown("""
| Use | Guardrail |
|---|---|
| OCR of scanned pages | Text only; checks cite the page |
| Drawing location tables | Compared row by row with the TCS Schedule |
| Second reading of each drawing | Never used alone; must agree with the vector reader |
| Observation wording | **Number guardrail:** any figure not in the evidence rejects the wording |
| Clause retrieval | Quotes carry source and score; BM25 alone if embeddings fail |
| Document classifier | Rule-based first; TF-IDF + logistic regression as fallback |

The model never decides pass or fail: that comes from arithmetic and rules. One provider interface supports
Nebius, Gemini, Ollama (fully local) or none. Cloud use is off by default, responses are cached by content hash,
and rate limits are handled with retries and fallback.
""")

with tabs[5]:
    st.write("Error injection on copies of the data (planted errors, seed 7, no model calls) on one sample project:")
    c1, c2, c3 = st.columns(3)
    c1.metric("Source level", "73 / 76", "96%")
    c2.metric("Extracted values", "174 / 183", "95%")
    c3.metric("Harmless changes flagged", "0 / 63")
    a, b = st.columns(2)
    a.image(str(A / "accuracy_source.png"), caption="Source level")
    b.image(str(A / "accuracy_logic.png"), caption="Extracted-value level")
    st.warning("These are not field accuracy figures: the planted errors are ones the checks were designed around, "
               "on a single project. A real answer key from NHAI is the right next test.")

with tabs[6]:
    st.markdown("""
| Item | Value | Basis |
|---|---|---|
| Pages sent to a model | 41 of 509 (8%) | Measured |
| Model calls for a full build | 70 | Counted |
| Model output | about 27,000 tokens | Cached answers |
| Model input | about 0.15–0.3 million tokens | **Estimate** (not logged) |
| Text in the 9 documents | about 0.37 million tokens | Measured |
| Repeat run | 0 model calls | Cache |

Cross-document checks cost no tokens. Cost grows with scanned pages and drawing sheets, not with the number of rules.
""")

with tabs[7]:
    st.markdown("""
**Known limitations:** only the PDF lane is built (no Excel/BOQ, Word, GAD or plan-and-profile readers); a table row that
stops agreeing can be dropped by the parser; some drawing checks cover only some sheet types; section-range chainages
and culvert/bridge counts are not cross-checked; one structure rule is an engineering assumption and is labelled so;
accuracy is measured on one project.

**Further development:** fix the gaps above; add the BOQ and cost lane; add GAD and plan-and-profile drawings;
calibrate confidence from reviewer labels; validate on more projects with an NHAI answer key; run fully on-premises
with a local model; production infrastructure (PostgreSQL, object storage, queue, role-based login).
""")

st.divider()
st.caption("Source code, sample outputs and the full documentation are in the proposal package submitted with the application form.")
