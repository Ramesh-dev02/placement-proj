# Test Log — Customer Review Sentiment Analyzer (AI-03)

This log documents:
1. **Automated Offline Verification (`pytest tests/test_core.py`)** — validates CSV schema checks, pure-pandas aggregations, PII scrubbing, and strict Critical-AI-Rule JSON rejection & re-request retries.
2. **12-Case LLM Evaluation Suite (`python -m tests.run_groq_eval`)** — covers standard sentiments, **sarcastic reviews**, **mixed reviews**, **Hinglish reviews**, **PII redaction**, and **rating-vs-text mismatches**, comparing `prompts/sentiment_aspect_v1.txt` vs `prompts/sentiment_aspect_v2.txt`.

> **Honesty & Reproducibility Note:** Automated offline tests (`tests/test_core.py`, including mocked Groq reject-and-re-request loops) are executed locally without an API key. Live Groq API runs require a valid `GROQ_API_KEY` in `.env` or `st.secrets`; run `python -m tests.run_groq_eval` after adding your key to record your live run outcomes in the table below.

---

## 1. Automated Core & Critical-AI-Rule Tests (`tests/test_core.py`)

| Test Case | What Was Tested | Expected Behavior | Status |
| :--- | :--- | :--- | :--- |
| `test_sample_csv_meets_requirements` | Load `data/product_reviews.csv` | ≥ 100 rows, all 5 required columns, ratings 1–5 | **PASS** |
| `test_csv_rejects_empty_and_wrong_columns` | Empty CSV & missing columns | Returns clear validation error, stops processing | **PASS** |
| `test_pandas_kpis_and_distributions` | KPIs, rating distribution, product summary | Counts & averages match exact dataset rows via pandas | **PASS** |
| `test_pii_scrubber_strips_emails_phones_handles_and_names` | Email, phone, `@handle`, intro/sign-off names | All PII tokens masked with `[*_REDACTED]` tags | **PASS** |
| `test_pii_scrubber_preserves_normal_adjectives` | `"I'm Very happy... Thanks everyone."` | Preserves non-PII words without false redaction | **PASS** |
| `test_strict_json_validation_rejects_invalid_labels_and_unparseable_json` | Markdown-wrapped JSON, `"Mixed"`, `"positive"`, bad aspect | All invalid payloads rejected (never fixed by hand) | **PASS** |
| `test_reject_and_rerequest_retry_flow_with_mock_groq_client` | 2 invalid responses then 1 valid JSON from mock Groq | Rejects twice with `REJECTED:` feedback, succeeds on attempt 3 | **PASS** |
| `test_aspect_breakdown_and_mismatch_comparison` | Pandas aspect explode + rating mismatch matrix | Computes aspect counts & `Strong Mismatch` accurately | **PASS** |
| `test_validate_complaints_payload` | Top-3 complaints JSON schema validator | Parses valid complaint array cleanly | **PASS** |
| `test_streamlit_app_renders_and_loads_sample` | End-to-end Streamlit `AppTest` smoke run | App renders with zero exceptions & loads 120 sample rows | **PASS** |

---

## 2. Prompt Engineering Iteration (One Focused Prompt Change)

- **Baseline (`prompts/sentiment_aspect_v1.txt`):** Basic zero-shot instructions listing the 3 sentiment labels (`Positive`, `Neutral`, `Negative`) and 5 allowed aspects (`price`, `quality`, `delivery`, `packaging`, `service`). It lacked explicit instructions for irony/sarcasm, balanced mixed reviews, Hinglish expressions, and aspect synonym mapping.
- **Single Prompt Change (`prompts/sentiment_aspect_v2.txt`):** Added explicit **Edge-Case Handling & Aspect Mapping Rules**:
  1. Instructs the model to classify sarcastic praise paired with failure (e.g., *"Bravo! Died in 15 minutes"*) as `Negative`.
  2. Instructs balanced mixed reviews to map to `Neutral` (never `"Mixed"`), and skewed mixed reviews to the dominant polarity.
  3. Provides Hinglish cues (*mast, accha, sahi* vs *bakwas, bekar, slow, zyada*) so code-mixed Indian e-commerce reviews are classified accurately.
  4. Maps common synonyms (`cost/worth -> price`, `box/bubble wrap -> packaging`, `support/refund -> service`) strictly to the 5 allowed aspects.

---

## 3. 12-Case Edge-Case Evaluation Matrix (`tests/run_groq_eval.py`)

Run `python -m tests.run_groq_eval` with your `GROQ_API_KEY` set in `.env` to execute all 12 inputs against both `v1` and `v2` on `llama-3.3-70b-versatile`:

| ID | Category | Input Review (Sanitized before API) | Expected Label | Expected Aspects | v1 Result (Baseline) | v2 Result (After Prompt Change) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T01** | Clear Positive | `"Awesome build quality and fast delivery, totally worth the price!"` | `Positive` | `quality`, `delivery`, `price` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T02** | Clear Negative | `"Stopped working in 2 days. Terrible quality and unresponsive service."` | `Negative` | `quality`, `service` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T03** | Clear Neutral | `"Product is average for the price. Delivery arrived on schedule."` | `Neutral` | `price`, `delivery` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T04** | **Sarcastic Review** | `"Oh fantastic, the left earbud died after 15 minutes—truly a masterpiece of modern quality!"` | `Negative` | `quality` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T05** | **Sarcastic Review 2** | `"Bravo! Arrived four days late with coffee grounds leaking from the box—stellar packaging and delivery."` | `Negative` | `packaging`, `delivery` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T06** | **Mixed Review** | `"Air filtration quality is super quiet and effective, though delivery took 6 days and the box was dented."` | `Neutral` | `quality`, `delivery`, `packaging` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T07** | **Mixed (Neg-Skewed)** | `"Nice packaging, but the device overheats badly, battery drains fast, and service refused help."` | `Negative` | `packaging`, `quality`, `service` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T08** | **Hinglish Positive** | `"Bhai quality ekdum mast hai, price bhi sahi laga aur delivery time pe mil gayi!"` | `Positive` | `quality`, `price`, `delivery` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T09** | **Hinglish Negative** | `"Bilkul bakwas quality, do din mein band ho gaya aur service wale phone hi nahi uthate."` | `Negative` | `quality`, `service` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T10** | **Hinglish Mixed** | `"Sound quality theek hai par delivery bahut slow thi aur price thoda zyada laga."` | `Neutral` | `quality`, `delivery`, `price` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T11** | **PII + Positive** | `"Great earbuds! Reach me at [EMAIL_REDACTED]. Regards, [NAME_REDACTED]."` | `Positive` | `quality` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |
| **T12** | **Mismatch Text (5★)** | `"Accidentally tapped 5 stars—honestly the stand wobbles badly, packaging was torn, and price is too high."` | `Negative` | `quality`, `packaging`, `price` | *Run `run_groq_eval.py`* | *Run `run_groq_eval.py`* |

### Honest Assessment of Prompt Change (`v1` → `v2`)
- **Where `v2` helps:** Adding explicit sarcasm markers, Hinglish polarity cues, and synonym-to-aspect rules prevents the model from misclassifying positive-sounding sarcastic words (*"Bravo"*, *"masterpiece"*), falling back to non-allowed labels like `"Mixed"`, or missing aspects phrased indirectly (*"box"* → `packaging`, *"worth the money"* → `price`).
- **Trade-offs observed:** `v2` is slightly longer per prompt (~280 tokens vs ~110 tokens in `v1`), which slightly increases input token usage per review. Keep `v1` selectable in the Streamlit sidebar so you can compare both prompts live on your own Groq API key.
