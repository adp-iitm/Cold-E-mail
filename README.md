# ReachIndia AI

**Zero-API-Key, Local-NLP Cold Email Workbench for Reaching Founders at Top Indian Startups.**

Inspired by the product craft of Linear, Superhuman, and mpped.com, ReachIndia AI parses your resume or builder profile locally, ranks 20 high-growth Indian startups using deterministic TF-IDF + tag-overlap scoring, verifies domain MX records live with `dnspython`, and drafts crisp `<110-word` grounded cold emails — with **zero paid APIs and zero API keys**.

---

## Architecture Overview

```text
reachindia-ai/
├── app/
│   ├── __init__.py
│   ├── engine.py          # pypdf CV parser, scikit-learn TF-IDF ranker, dnspython MX verifier, <110w email generator
│   └── main.py            # FastAPI REST API + Safe Test Send / Test-to-Self SMTP + static SPA hosting
├── data/
│   └── startups.json      # Curated dataset of 20 Indian startups (Sarvam AI, Krutrim, Composio, Hasura, etc.)
├── static/
│   └── index.html         # 5-step Tailwind + Lucide SPA (Dark/Light editorial UI + 1-click Demo Profile)
├── requirements.txt
├── render.yaml            # 1-click Render Blueprint
└── Procfile               # web: uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

### Core Zero-Key Components
1. **CV & Profile Parser (`pypdf` + Deterministic NLP):** Extracts text from PDF resumes or structured quick-answers, matching canonical technical skills, education signals, domain clusters, and concrete build hooks.
2. **Semantic Match & Ranking Engine (`scikit-learn`):** Vectorizes user background and startup profiles using `TfidfVectorizer` (1–2 n-grams) + cosine similarity blended with deterministic tag-overlap boosting to yield calibrated `0–99%` Match Scores and human-readable rationales.
3. **Live Email Pattern & MX Verifier (`dnspython`):** Generates probable founder email permutations (`first@domain`, `first.last@domain`, `f.last@domain`) and queries live DNS `MX` records with TTL caching to surface mail provider (`Google Workspace`, `Microsoft 365`, etc.) and deliverability confidence.
4. **Grounded Cold Email Studio:** Synthesizes sub-110-word cold emails across 3 tones (`Direct Builder`, `Product-Led`, `Concise Peer`) by weaving the user's build hook with each startup's factual `recent_milestone` and `tags`.
5. **Outreach Tracker:** Persists drafted notes, simulated test sends, follow-up reminders, and reply states in `data/outreach.json` with both Table and Kanban views.

---

## 3-Command Local Setup

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

---

## Live Demo Instructions

1. Click **"Load Sample Builder Profile"** in the top header (or upload your own PDF resume in Step 1).
2. Explore **Ranked Founders** sorted by Match Score `%`, filter by hub (`Bengaluru`, `Mumbai`, `Gurugram`, `Chennai`), stage, or score.
3. Click **Inspect Profile** on any founder card to open the **Founder Profile Drawer** with their recent factual milestone and live DNS MX verification.
4. Click **Draft Email** to test the split-pane **Review & Test Send** studio, switch between `Direct Builder` / `Product-Led` / `Concise Peer`, and click **Send Safe Test Email**.
5. Manage status pills (`Drafted`, `Test Sent`, `Follow-up Due`, `Replied`) inside **Outreach Tracker** (Table or Kanban view).

---

## Ethical Scraping & Emailing Guardrails

- **No Automated External Scraping:** Startup metadata is curated cleanly in `data/startups.json` from public company announcements rather than scraping personal websites or bypassing anti-bot controls.
- **No Unsolicited External Sends:** By default, **Send Safe Test Email** runs in simulated mode and logs locally without contacting external founders.
- **Strict Test-to-Self SMTP Guardrail:** If you configure local/user SMTP settings in Step 4, the backend explicitly blocks sending to the founder's address and routes test previews **only** to your own inbox (`test_to_email`), never storing credentials on disk.
- **Zero Secrets in Repo:** No `.env` files, API keys, or external credentials exist anywhere in the codebase.

