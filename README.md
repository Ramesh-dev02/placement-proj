# Customer Review Sentiment Analyzer (`AI-03`)

A dark-themed **Streamlit + Groq API + Pandas** web application that classifies customer product reviews by sentiment, extracts aspect-level feedback (`price`, `quality`, `delivery`, `packaging`, `service`), summarizes top complaints per product, and audits rating-vs-sentiment alignment under strict Responsible AI guardrails.

---

## 1. Problem & Dataset Source

Business teams receive high volumes of unstructured product reviews and need to quickly understand:
- Whether customer sentiment is **Positive**, **Neutral**, or **Negative** (and why).
- Which product **aspects** (`price`, `quality`, `delivery`, `packaging`, `service`) drive praise versus complaints.
- What the **top 3 complaints** are for any selected product.
- Where customer **star ratings disagree** with the written review text.

**Dataset:**
- Bundled synthetic dataset: [`data/product_reviews.csv`](data/product_reviews.csv) (**120 rows**, exceeding the 100-row minimum, zero real personal/confidential data).
- Schema: `review_id`, `product`, `rating` (1–5), `review_text`, `review_date` (`YYYY-MM-DD`).
- Supports custom CSV uploads via `st.file_uploader` with full schema and empty-file validation.

---

## 2. AI Workflow & Prompts

All LLM calls go exclusively through the **Groq API** (`src/groq_analyzer.py`), while **all counts, totals, averages, distributions, and filters are computed strictly with Pandas** (`src/data_utils.py`).

1. **CSV Upload & Pandas EDA**:
   - Validates columns, star ratings (1–5), and non-empty rows.
   - Computes rating distribution and per-product review counts/averages in Pandas.
2. **PII Scrubbing (`src/pii_scrubber.py`)**:
   - Strips customer emails, phone numbers, `@handles`, and explicit name introductions/signatures before sending any text to Groq.
3. **Per-Review Sentiment & Aspect Extraction**:
   - Sends **only** the individual review's `product` and scrubbed `review_text` (never the whole CSV).
   - **Critical AI Rule Enforcement**: Response must be valid JSON with `"sentiment"` strictly in `{"Positive", "Neutral", "Negative"}`. Any unparseable JSON or out-of-set label is **rejected and re-requested** (up to 2 retries) — never fixed by hand.
4. **Top 3 Complaints Summary (Per Product)**:
   - Filters negative/low-rated reviews for the chosen product with Pandas and sends only those scrubbed snippets to Groq.

**Prompts Directory (`prompts/`):**
- [`prompts/sentiment_aspect_v1.txt`](prompts/sentiment_aspect_v1.txt) — Baseline sentiment & aspect prompt.
- [`prompts/sentiment_aspect_v2.txt`](prompts/sentiment_aspect_v2.txt) — Active refined prompt with explicit sarcasm, mixed-review, and Hinglish guidance.
- [`prompts/complaints_summary_v1.txt`](prompts/complaints_summary_v1.txt) — Scoped JSON top-3 complaint summarizer prompt.

---

## 3. Model Name Used

- **Default Model**: `llama-3.3-70b-versatile` (via Groq Chat Completions API with `response_format={"type": "json_object"}` and `temperature=0.0`).
- **Selectable Alternatives in UI**: `llama-3.1-8b-instant`, `mixtral-8x7b-32768`.

---

## 4. Test Results (Pass / Fail)

- **Automated Unit & Guardrail Tests** (`tests/test_core.py`): **6/6 PASS** (verified CSV validation, empty/wrong CSV errors, Pandas math & mismatch checks, PII scrubbing, strict Critical AI Rule label/JSON rejection, and retry-on-invalid-output).
- **12-Input Prompt & Edge-Case Matrix** (`tests/run_prompt_eval.py`): Covers standard reviews plus **sarcastic**, **mixed**, **Hinglish**, **PII-bearing**, and **rating-mismatch** cases. Full test details and live evaluation instructions are recorded in [`test-log.md`](test-log.md).

---

## 5. Improvement & Re-Test

- **Prompt Change (`v1` → `v2`)**: Updated `sentiment_aspect_v1.txt` to `sentiment_aspect_v2.txt` by adding explicit edge-case guidelines for sarcasm/irony, balanced mixed reviews, and Hinglish code-mixed phrasing, plus `{product}` context.
- **Re-Test Workflow**: Run `python tests/run_prompt_eval.py` with a valid `GROQ_API_KEY` in `.env` to compare `v1` vs `v2` side-by-side on all 12 inputs and update [`test-log.md`](test-log.md).

---

## 6. Responsible AI Checks

- **PII Stripping**: Customer names, emails, phone numbers, and `@handles` are masked (`[CUSTOMER]`, `[EMAIL]`, `[PHONE]`, `[HANDLE]`) before API calls.
- **No Real Personal Data**: Sample dataset contains only synthetic product feedback.
- **Rating vs. Sentiment Mismatch Audit**: Pandas compares star ratings (`4–5★ -> Positive`, `3★ -> Neutral`, `1–2★ -> Negative`) against AI sentiment and explains mismatches (e.g., sarcasm or accidental star clicks).
- **Secrets Hygiene**: `GROQ_API_KEY` is read strictly from `st.secrets`, `.env`, or a session-only password input. `.env` and `.streamlit/secrets.toml` are excluded via `.gitignore`.

---

## 7. Running Locally & Live App Link

### Run Locally
```bash
pip install -r requirements.txt
cp .env.example .env   # Add your real GROQ_API_KEY
streamlit run app.py
```
- **Localhost URL**: `http://localhost:8501`

### Streamlit Community Cloud Deployment
1. Push this repository to GitHub (verify `.env` is **not** committed).
2. Deploy `app.py` on [Streamlit Community Cloud](https://share.streamlit.io/).
3. Add `GROQ_API_KEY = "gsk_..."` under **App Settings → Secrets**.
- **Live App Link**: `Pending Streamlit Community Cloud deployment (running locally at http://localhost:8501)`
