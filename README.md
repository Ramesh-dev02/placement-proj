# 💬 Customer Review Sentiment Analyzer (AI-03)

> **Generative AI · Mini-Project 03** | Tech Stack: **Streamlit · Groq API · Pandas · Plotly**

An interactive, colorful **Customer Review Sentiment & Aspect Studio** that empowers product and CX teams to upload product review CSVs, compute exact dataset metrics with **Pandas**, classify sentiments (`Positive` / `Neutral` / `Negative`) and extract product aspects (`price`, `quality`, `delivery`, `packaging`, `service`) via the **Groq API**, summarize the **Top 3 Complaints** per product, and audit **Rating-vs-Sentiment Mismatches** under strict Responsible AI guardrails.

---

## 1. Problem & Dataset Source

- **Business Problem:** Product and operations teams receive hundreds of unstructured text reviews and struggle to separate *what* customers praise or complain about (`price`, `quality`, `delivery`, `packaging`, `service`) from raw star ratings alone—especially when reviews contain sarcasm, mixed feedback, Hinglish phrasing, or accidental star ratings.
- **Sample Dataset:** [`data/product_reviews.csv`](data/product_reviews.csv) — **120 synthetic e-commerce reviews** across 5 products (`AeroSound Wireless Earbuds`, `LumiBrew Smart Coffee Maker`, `VoltCharge 20K Power Bank`, `ErgoDesk Bamboo Stand`, `PureMist Air Purifier`) with all 5 required columns:
  - `review_id` (unique identifier)
  - `product` (product name)
  - `rating` (1–5 stars)
  - `review_text` (free-text customer review, including synthetic edge cases: sarcasm, mixed reviews, Hinglish, and fictional `@example.com` PII test strings)
  - `review_date` (`YYYY-MM-DD`)

---

## 2. AI Workflow & Prompts

1. **CSV Validation & Pure-Pandas Analytics (`src/data_handler.py`):**
   - Validates file non-emptiness, required columns, ratings (1–5), and text presence.
   - Computes **100% of counts, totals, averages, rating distributions, product summaries, aspect breakdowns, and rating-vs-sentiment crosstabs with Pandas** (never delegated to the LLM).
2. **Responsible AI PII Scrubbing (`src/pii_scrubber.py`):**
   - Strips emails, phone numbers, `@handles`, and customer name introductions/sign-offs before any text leaves the app.
3. **Minimal-Context Groq Classification (`src/groq_analyzer.py`):**
   - Sends **only** the single sanitized `review_text` per call (never ratings, dates, or the whole CSV).
   - Enforces the **Critical AI Rule**: `sentiment` must be strictly one of `"Positive"`, `"Neutral"`, or `"Negative"` in valid JSON, and `aspects` must be a subset of `["price", "quality", "delivery", "packaging", "service"]`. Any invalid label or unparseable JSON is **rejected and re-requested** automatically (up to `max_retries`), never fixed by hand.
4. **Top 3 Complaints Summarizer (`prompts/top_complaints.txt`):**
   - Pandas filters negative reviews for the selected product first, then sends only those sanitized complaint excerpts to Groq to return ranked complaint cards (`title`, `summary`, `aspect`, `severity`).

### Prompt Files (`prompts/`)
- [`prompts/sentiment_aspect_v1.txt`](prompts/sentiment_aspect_v1.txt) — Baseline zero-shot sentiment & aspect extractor.
- [`prompts/sentiment_aspect_v2.txt`](prompts/sentiment_aspect_v2.txt) — Production prompt with explicit sarcasm, mixed-review, Hinglish, and aspect-synonym rules.
- [`prompts/top_complaints.txt`](prompts/top_complaints.txt) — Product-level Top 3 complaints JSON summarizer.

---

## 3. Model Name Used

- **Primary Production Model:** `llama-3.3-70b-versatile` (via official `groq` Python SDK, `temperature=0.0`, `response_format={"type": "json_object"}`)
- **Fast Alternative (Selectable in UI):** `llama-3.1-8b-instant`

---

## 4. Test Results (Pass / Fail)

- **Offline Unit & Integration Suite (`pytest tests/test_core.py`):** Covers CSV validation, pure-pandas calculations, PII scrubbing, strict JSON rejection, and mocked Groq reject-and-re-request retries.
- **12-Case Edge-Case Evaluation (`tests/run_groq_eval.py`):** Tests clear sentiments, **2 sarcastic reviews**, **2 mixed reviews**, **3 Hinglish reviews**, **PII scrubbing**, and **rating-mismatch text**.
- See full case-by-case tables in [`test-log.md`](test-log.md).

---

## 5. Improvement & Re-Test

- **One Prompt Change Made:** Upgraded from `prompts/sentiment_aspect_v1.txt` to `prompts/sentiment_aspect_v2.txt` by adding explicit instructions for sarcasm/irony detection, balanced vs. skewed mixed reviews (preventing `"Mixed"` outputs), Hinglish vocabulary (*mast, accha, bakwas, bekar, zyada*), and aspect keyword mapping.
- **Re-Test Command:** Both prompts remain selectable in the Streamlit sidebar and can be evaluated side-by-side across all 12 test cases by running:
  ```bash
  python -m tests.run_groq_eval
  ```
- **Honest Trade-off:** `v2` improves edge-case consistency and aspect recall at a small increase in per-request input tokens (~280 vs ~110 tokens).

---

## 6. Responsible AI Checks

- **Rating-vs-Sentiment Mismatch Auditor:** Compares star rating polarity (`4–5 ★` → Positive, `3 ★` → Neutral, `1–2 ★` → Negative) against Groq's text-only sentiment prediction using Pandas crosstabs, surfacing **Mild** and **Strong Mismatches** (e.g., accidental 5-star clicks on complaint reviews or sarcastic praise).
- **Pre-API PII Sanitization:** Automatically masks emails (`[EMAIL_REDACTED]`), phone numbers (`[PHONE_REDACTED]`), handles (`[HANDLE_REDACTED]`), and detected customer names (`[NAME_REDACTED]`), with a transparent audit log in the UI.
- **No Real Personal Data & No Hardcoded Secrets:** `GROQ_API_KEY` is resolved exclusively from `st.secrets` or `.env` (`.env.example` provided; `.env` and `.streamlit/secrets.toml` gitignored).

---

## 7. Run Locally & Live App Link

### Local Setup
```bash
git clone <your-repo-url>
cd customer-review-sentiment-analyzer
pip install -r requirements.txt
cp .env.example .env
# Add your GROQ_API_KEY inside .env
streamlit run app.py
```

### Run Tests
```bash
pytest -v
# Optional (requires GROQ_API_KEY in .env):
python -m tests.run_groq_eval
```

### Live App Link (Streamlit Community Cloud)
- **Live Deployment:** `https://<your-app-name>.streamlit.app` *(Deploy `app.py` on [share.streamlit.io](https://share.streamlit.io) and add `GROQ_API_KEY = "gsk_..."` in App Settings → Secrets)*
