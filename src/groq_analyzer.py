"""Groq API client, prompt loader, and strict JSON validation with reject-and-re-request retries."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from src.data_handler import ALLOWED_ASPECTS, ALLOWED_SENTIMENTS

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

AVAILABLE_MODELS: list[str] = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]

PROMPT_VERSIONS: dict[str, str] = {
    "v2 (Recommended - Sarcasm, Mixed & Hinglish Aware)": "sentiment_aspect_v2.txt",
    "v1 (Baseline Prompt)": "sentiment_aspect_v1.txt",
}


@dataclass
class ReviewAnalysisResult:
    """Structured result for a single review classification call."""

    sentiment: str | None = None
    reason: str = ""
    aspects: list[str] = field(default_factory=list)
    attempts: int = 0
    re_requested: bool = False
    error: str | None = None
    raw_responses: list[str] = field(default_factory=list)


@dataclass
class ComplaintsSummaryResult:
    """Structured result for top-3 complaints summarization."""

    complaints: list[dict[str, Any]] = field(default_factory=list)
    attempts: int = 0
    error: str | None = None


def get_groq_api_key(session_override: str | None = None) -> tuple[str | None, str]:
    """Resolve GROQ_API_KEY from st.secrets first, then .env / environment, then session input.

    Never hardcodes or persists keys.
    """
    # 1. Try Streamlit secrets (safe if secrets.toml is absent)
    try:
        import streamlit as st

        secret_val = st.secrets.get("GROQ_API_KEY")
        if secret_val and str(secret_val).strip():
            return str(secret_val).strip(), "st.secrets"
    except Exception:
        pass

    # 2. Try .env / OS environment
    load_dotenv(override=False)
    env_val = os.getenv("GROQ_API_KEY", "").strip()
    if env_val and env_val != "your_groq_api_key_here":
        return env_val, ".env / environment"

    # 3. Optional session-only UI input (never written to disk)
    if session_override and session_override.strip():
        return session_override.strip(), "session input"

    return None, "missing"


def load_prompt_template(filename: str) -> str:
    """Load a prompt template from the prompts/ directory."""
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def create_groq_client(api_key: str) -> Groq:
    """Create an official Groq API client."""
    return Groq(api_key=api_key)


def validate_sentiment_payload(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Strictly validate JSON structure, exact 3-label sentiment, and allowed aspects.

    CRITICAL AI RULE: Any label outside Positive / Neutral / Negative, or unparseable JSON,
    must be rejected and re-requested, NOT fixed by hand.
    """
    if not raw_text or not raw_text.strip():
        return None, "Empty response received from model."

    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as exc:
        return None, f"Unparseable JSON ({exc.msg}). Return ONLY raw valid JSON."

    if not isinstance(data, dict):
        return None, "JSON root must be an object with keys: sentiment, reason, aspects."

    sentiment = data.get("sentiment")
    if not isinstance(sentiment, str) or sentiment not in ALLOWED_SENTIMENTS:
        return (
            None,
            f"Invalid sentiment label {sentiment!r}. "
            "It MUST be exactly one of: 'Positive', 'Neutral', 'Negative'.",
        )

    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return None, "Missing or empty 'reason' string."

    aspects = data.get("aspects")
    if not isinstance(aspects, list):
        return None, "Field 'aspects' must be a JSON array."

    invalid_aspects = [
        item for item in aspects
        if not isinstance(item, str) or item not in ALLOWED_ASPECTS
    ]
    if invalid_aspects:
        return (
            None,
            f"Invalid aspect(s) {invalid_aspects!r}. "
            f"Allowed aspects are strictly: {ALLOWED_ASPECTS}.",
        )

    # Deduplicate preserving order (does not alter invalid values since all are validated)
    dedup_aspects = list(dict.fromkeys(aspects))
    return {
        "sentiment": sentiment,
        "reason": reason.strip(),
        "aspects": dedup_aspects,
    }, None


def validate_complaints_payload(raw_text: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Strictly validate JSON output for the Top-3 complaints summary."""
    if not raw_text or not raw_text.strip():
        return None, "Empty response received from model."

    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as exc:
        return None, f"Unparseable JSON ({exc.msg}). Return ONLY raw valid JSON."

    if not isinstance(data, dict) or not isinstance(data.get("complaints"), list):
        return None, "JSON root must be an object containing a 'complaints' array."

    complaints = data["complaints"]
    cleaned: list[dict[str, Any]] = []
    for idx, item in enumerate(complaints[:3], start=1):
        if not isinstance(item, dict):
            return None, "Each item inside 'complaints' must be a JSON object."
        title = str(item.get("title", "")).strip()
        summary = str(item.get("summary", "")).strip()
        if not title or not summary:
            return None, "Each complaint must contain non-empty 'title' and 'summary'."
        aspect = str(item.get("aspect", "general")).strip().lower()
        if aspect not in (*ALLOWED_ASPECTS, "general"):
            aspect = "general"
        severity = str(item.get("severity", "Medium")).strip().title()
        if severity not in ("High", "Medium", "Low"):
            severity = "Medium"
        cleaned.append(
            {
                "rank": int(item.get("rank", idx)) if str(item.get("rank", idx)).isdigit() else idx,
                "title": title,
                "summary": summary,
                "aspect": aspect,
                "severity": severity,
            }
        )

    return cleaned, None


def _call_groq_with_backoff(
    client: Groq,
    model: str,
    messages: list[dict[str, str]],
    max_rate_limit_waits: int = 3,
) -> str:
    """Invoke Groq chat completions with rate-limit backoff and clean error translation."""
    for wait_idx in range(max_rate_limit_waits + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or ""
            return content
        except AuthenticationError as exc:
            raise RuntimeError(
                "Invalid Groq API key (401 AuthenticationError). "
                "Please verify GROQ_API_KEY in st.secrets or .env."
            ) from exc
        except RateLimitError as exc:
            if wait_idx >= max_rate_limit_waits:
                raise RuntimeError(
                    "Groq API rate limit reached repeatedly. Please wait a few seconds and retry, "
                    "or reduce the batch size."
                ) from exc
            time.sleep(1.5 * (wait_idx + 1))
        except APIConnectionError as exc:
            raise RuntimeError(
                "Network connection error while reaching Groq API. Please check internet access."
            ) from exc
        except APIStatusError as exc:
            raise RuntimeError(
                f"Groq API returned HTTP {exc.status_code}: {exc.message}"
            ) from exc

    raise RuntimeError("Groq API request failed after retries.")


def analyze_single_review(
    client: Groq,
    review_text: str,
    model: str = "llama-3.3-70b-versatile",
    prompt_filename: str = "sentiment_aspect_v2.txt",
    max_retries: int = 3,
) -> ReviewAnalysisResult:
    """Classify a single sanitized review text and extract aspects via Groq API.

    Sends ONLY the sanitized review_text (never rating, product, or whole CSV).
    Rejects and re-requests if JSON is unparseable or label is invalid.
    """
    result = ReviewAnalysisResult()
    if not review_text or not review_text.strip():
        result.error = "Skipped empty review text."
        return result

    template = load_prompt_template(prompt_filename)
    prompt = template.replace("{review_text}", review_text.strip())

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are a strict JSON API. Output only valid JSON matching the requested schema.",
        },
        {"role": "user", "content": prompt},
    ]

    last_error = "Unknown validation error"
    for attempt in range(1, max_retries + 1):
        result.attempts = attempt
        if attempt > 1:
            result.re_requested = True

        try:
            raw = _call_groq_with_backoff(client, model=model, messages=messages)
        except RuntimeError as exc:
            result.error = str(exc)
            return result

        result.raw_responses.append(raw)
        parsed, err = validate_sentiment_payload(raw)
        if parsed is not None:
            result.sentiment = parsed["sentiment"]
            result.reason = parsed["reason"]
            result.aspects = parsed["aspects"]
            result.error = None
            return result

        last_error = err or "Validation failed"
        # Reject and explicitly re-request correction from Groq
        messages.append({"role": "assistant", "content": raw})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"REJECTED: {last_error} "
                    "Re-output ONLY valid JSON where 'sentiment' is strictly one of "
                    "\"Positive\", \"Neutral\", or \"Negative\", 'reason' is a one-line string, "
                    f"and 'aspects' is a JSON list subset of {ALLOWED_ASPECTS}."
                ),
            }
        )

    result.error = f"Rejected after {max_retries} attempts: {last_error}"
    return result


def summarize_top_complaints(
    client: Groq,
    product_name: str,
    complaint_texts: list[str],
    model: str = "llama-3.3-70b-versatile",
    max_reviews_in_prompt: int = 25,
    max_retries: int = 3,
) -> ComplaintsSummaryResult:
    """Summarize top 3 complaints for one selected product using only filtered review texts."""
    res = ComplaintsSummaryResult()
    cleaned_texts = [t.strip() for t in complaint_texts if isinstance(t, str) and t.strip()]
    if not cleaned_texts:
        res.error = f"No negative reviews available to summarize for '{product_name}'."
        return res

    subset = cleaned_texts[:max_reviews_in_prompt]
    reviews_block = "\n".join(f"- {txt}" for txt in subset)

    template = load_prompt_template("top_complaints.txt")
    prompt = template.replace("{product_name}", product_name).replace(
        "{reviews_block}", reviews_block
    )

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are a strict JSON API. Return only valid JSON.",
        },
        {"role": "user", "content": prompt},
    ]

    last_error = "Unknown validation error"
    for attempt in range(1, max_retries + 1):
        res.attempts = attempt
        try:
            raw = _call_groq_with_backoff(client, model=model, messages=messages)
        except RuntimeError as exc:
            res.error = str(exc)
            return res

        parsed, err = validate_complaints_payload(raw)
        if parsed is not None:
            res.complaints = parsed
            res.error = None
            return res

        last_error = err or "Validation failed"
        messages.append({"role": "assistant", "content": raw})
        messages.append(
            {
                "role": "user",
                "content": f"REJECTED: {last_error} Please return valid JSON with a 'complaints' array.",
            }
        )

    res.error = f"Rejected after {max_retries} attempts: {last_error}"
    return res
