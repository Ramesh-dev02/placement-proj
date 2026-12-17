# Test & Prompt Evaluation Log (`AI-03`)

This log documents:
1. **Automated Unit & Guardrail Tests** (`tests/test_core.py`) — verified locally.
2. **12-Input Prompt & Edge-Case Matrix** (`tests/run_prompt_eval.py`) — comparing `prompts/sentiment_aspect_v1.txt` vs `prompts/sentiment_aspect_v2.txt` (including sarcastic, mixed, Hinglish, PII-bearing, and rating-mismatch reviews).

---

## 1. Automated Unit & Guardrail Test Results

Executed locally with `pytest` (mocking Groq transport for deterministic retry verification):

| Check ID | Component | What Was Tested | Status |
|---|---|---|---|
| U01 | CSV Schema & Dataset | `data/product_reviews.csv` loads cleanly, has `>= 100` rows (120 rows), exact 5 required columns | PASS |
| U02 | Error Handling | Empty CSV and wrong-column CSV rejected with clear UI-ready error messages | PASS |
| U03 | Pandas Math & Mismatch | Rating distribution, product counts, aspect matrix, and rating-vs-AI mismatch detection computed strictly via `pandas` | PASS |
| U04 | Responsible AI PII Scrubber | Strips customer names, emails, phone numbers, and `@handles` prior to Groq API calls | PASS |
| U05 | Critical AI Rule (JSON/Labels) | Unparseable JSON and out-of-set labels (`"positive"`, `"Mostly Positive"`, `"Mixed"`, `""`) raise `OutputValidationError` without manual hand-fixing | PASS |
| U06 | Reject & Re-request Retry | Mocked invalid label (`"Mostly Negative"`) is rejected on Attempt 1 and re-requested on Attempt 2 until valid JSON returned | PASS |

---

## 2. Prompt Change & 12-Input Edge Case Evaluation

### Prompt Change Made (`v1` → `v2`)
- **Original (`prompts/sentiment_aspect_v1.txt`)**: Basic instructions asking for Positive/Neutral/Negative, one-line reason, and 5 allowed aspects.
- **Change (`prompts/sentiment_aspect_v2.txt`)**: Added explicit edge-case instructions for **sarcasm/irony**, **balanced mixed reviews**, **Hinglish / code-mixed phrasing**, strict case-sensitive JSON examples, and product context (`{product}`).

### 12-Input Test Matrix (Live Groq API Evaluation)
> **Note:** No `GROQ_API_KEY` was configured during offline scaffolding, so live LLM results below are marked `PENDING LIVE RUN`. Once you add `GROQ_API_KEY` to `.env`, run:
> ```bash
> python tests/run_prompt_eval.py
> ```
> and record the observed `v1` vs `v2` pass/fail outcomes below.

| ID | Category / Edge Case | Input Review Snippet | Rating | Expected Sentiment | `v1` Result | `v2` Result |
|---|---|---|---|---|---|---|
| T01 | Standard Positive | "Crystal clear audio and great quality for the price. Fast delivery too!" | 5★ | `Positive` | PENDING LIVE RUN | PENDING LIVE RUN |
| T02 | Standard Negative | "Stopped charging on day three and customer service never replied." | 1★ | `Negative` | PENDING LIVE RUN | PENDING LIVE RUN |
| T03 | Standard Neutral | "Works as expected, quality is average and packaging was simple." | 3★ | `Neutral` | PENDING LIVE RUN | PENDING LIVE RUN |
| T04 | **Sarcastic Review** | "Oh brilliant, the earbuds died right after the return window closed—truly top-tier quality!" | 1★ | `Negative` | PENDING LIVE RUN | PENDING LIVE RUN |
| T05 | **Sarcastic Price/Heat** | "Sure, paying premium price for a hub that overheats in ten minutes is exactly what I dreamed of." | 2★ | `Negative` | PENDING LIVE RUN | PENDING LIVE RUN |
| T06 | **Mixed Review** | "Love the crisp display quality and fair price, but battery life is mediocre and delivery was slow." | 3★ | `Neutral` | PENDING LIVE RUN | PENDING LIVE RUN |
| T07 | Mixed Packaging/Product | "Switches feel fantastic and price is unbeatable, though the packaging box looked crushed." | 4★ | `Positive` | PENDING LIVE RUN | PENDING LIVE RUN |
| T08 | **Hinglish (Negative/Mixed)** | "Keyboard ki build quality theek hai par delivery bahut late thi aur packaging bhi damaged aayi." | 2★ | `Negative` | PENDING LIVE RUN | PENDING LIVE RUN |
| T09 | **Hinglish (Positive)** | "Bahut badhiya product hai, price bhi sahi hai aur fast delivery mili." | 5★ | `Positive` | PENDING LIVE RUN | PENDING LIVE RUN |
| T10 | PII + Complaint | "My name is Alex Carter, stand wobbles badly. Email alex.carter@example.com for refund." | 1★ | `Negative` | PENDING LIVE RUN | PENDING LIVE RUN |
| T11 | Rating Mismatch (5★ vs Text) | "The stand wobbles badly and arrived with missing screws, customer service hasn't responded." | 5★ | `Negative` | PENDING LIVE RUN | PENDING LIVE RUN |
| T12 | Rating Mismatch (1★ vs Text) | "Amazing audio quality, super comfortable fit, fast delivery, and great price!" | 1★ | `Positive` | PENDING LIVE RUN | PENDING LIVE RUN |

### Honest Assessment of Prompt Change (`v1` vs `v2`)
- **Hypothesis**: Explicitly defining how sarcasm, balanced mixed reviews, and Hinglish should map to `{Positive, Neutral, Negative}` in `v2` reduces false `Positive` labels on sarcastic phrasing and improves consistency on Hinglish inputs without relaxing strict JSON validation.
- **Verification**: Run `python tests/run_prompt_eval.py` with your Groq API key to compare exact pass counts between `v1` and `v2` and update this section with observed improvements or regressions.
