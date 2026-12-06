---
title: AI-Assisted DPR Review
emoji: 🛣️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
---

# AI-Assisted DPR Review (NHAI Hackathon 8.0)

Upload the DPR documents of a National Highway project. The tool extracts the facts, checks them against each other
and against the Schedule requirements, and lists every discrepancy with its source page, an evidence crop, the
requirement and a suggested action. An officer can accept, edit or reject each finding.

**No DPR material is bundled with this app.** Uploaded files are kept in a temporary per-session folder and deleted
after a few hours. Model steps are off unless the user adds their own key in the app.

Every observation is marked "Machine-generated — for review by NHAI officer."

Run locally: `pip install -r requirements.txt` then `streamlit run hosted_app.py`.
