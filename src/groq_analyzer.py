"""Groq API client with strict Critical AI Rule validation & retry-on-invalid-output."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from src.pii_scrubber import scrub_pii

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"

VALID_SENTIMENTS = ("Positive", "Neutral", "Negative")
VALID_ASPECTS = ("price", "quality", "delivery", "packaging", "service")
DEFAULT_MODEL = "llama-3.3-70b-versatile"
SUPPORTED_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
]


class OutputValidationError(ValueError):
    """Raised when LLM output violates JSON structure or exact sentiment label rules."""


@dataclass
class SentimentResult:
    sentiment: str  # Positive | Neutral | Negative | ERROR
    reason: str
    aspects: List[str]
    attempts: int
    pii_redactions: int
    pii_categories: List[str] = field(default_factory=list)
    rejected_responses: List[str] = field(default_factory=list)
    error_message: str = ""


def resolve_groq_api_key(session_key: Optional[str] = None) -> Optional[str]:
    """Read GROQ_API_KEY from session input, st.secrets, or .env without hardcoding."""
    if session_key and session_key.strip():
        return session_key.strip()

    # Try Streamlit secrets safely (may not exist when running outside Streamlit or without secrets.toml)
    try:
        import streamlit as st

        secret_val = st.secrets.get("GROQ_API_KEY")
        if secret_val and str(secret_val).strip():
            return str(secret_val).strip()
    except Exception:
        pass

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    env_val = os.getenv("GROQ_API_KEY", "").strip()
    if env_val and env_val != "your_groq_api_key_here":
        return env_val
    return None


def load_prompt_template(filename: str) -> str:
    """Load a prompt template from the prompts/ folder."""
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def parse_and_validate_sentiment_json(raw_text: str) -> Dict[str, Any]:
    """Strictly validate JSON and exact Positive / Neutral / Negative sentiment label.

    CRITICAL AI RULE: Never coerce or fix an invalid sentiment label by hand.
    Any unparseable JSON or label outside {Positive, Neutral, Negative} raises OutputValidationError.
    """
    if not raw_text or not isinstance(raw_text, str):
        raise OutputValidationError("Empty response from Groq API.")

    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as exc:
        raise OutputValidationError(f"Unparseable JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise OutputValidationError("JSON root must be an object.")

    sentiment = data.get("sentiment")
    if not isinstance(sentiment, str) or sentiment not in VALID_SENTIMENTS:
        raise OutputValidationError(
            f"Invalid sentiment '{sentiment}'. Must be exact match in {VALID_SENTIMENTS}."
        )

    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise OutputValidationError("Missing or empty one-line 'reason' string.")

    aspects = data.get("aspects")
    if not isinstance(aspects, list):
        raise OutputValidationError("'aspects' must be a JSON list.")

    cleaned_aspects: List[str] = []
    for item in aspects:
        if not isinstance(item, str) or item not in VALID_ASPECTS:
            raise OutputValidationError(
                f"Invalid aspect '{item}'. Allowed aspects: {VALID_ASPECTS}."
            )
        if item not in cleaned_aspects:
            cleaned_aspects.append(item)

    return {
        "sentiment": sentiment,
        "reason": reason.strip().replace("\n", " "),
        "aspects": cleaned_aspects,
    }


def parse_and_validate_complaints_json(raw_text: str) -> List[Dict[str, Any]]:
    """Strictly validate top-3 complaints JSON payload."""
    if not raw_text or not isinstance(raw_text, str):
        raise OutputValidationError("Empty complaints response from Groq API.")

    try:
        data = json.loads(raw_text.strip())
    except json.JSONDecodeError as exc:
        raise OutputValidationError(f"Unparseable JSON: {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("complaints"), list):
        raise OutputValidationError("JSON must contain a 'complaints' list.")

    complaints: List[Dict[str, Any]] = []
    for entry in data["complaints"][:3]:
        if not isinstance(entry, dict):
            raise OutputValidationError("Each complaint item must be a JSON object.")
        title = str(entry.get("title", "")).strip()
        summary = str(entry.get("summary", "")).strip()
        if not title or not summary:
            raise OutputValidationError("Each complaint requires non-empty 'title' and 'summary'.")
        raw_aspects = entry.get("affected_aspects", [])
        if not isinstance(raw_aspects, list):
            raise OutputValidationError("'affected_aspects' must be a list.")
        valid_item_aspects = [a for a in raw_aspects if isinstance(a, str) and a in VALID_ASPECTS]
        complaints.append(
            {
                "title": title,
                "summary": summary,
                "affected_aspects": valid_item_aspects,
            }
        )
    return complaints


def _format_groq_api_error(exc: Exception) -> str:
    if isinstance(exc, AuthenticationError):
        return "Authentication failed: Invalid GROQ_API_KEY. Please check your key in .env, st.secrets, or sidebar."
    if isinstance(exc, RateLimitError):
        return "Groq API rate limit reached. Please wait a moment or reduce batch size and retry."
    if isinstance(exc, APIConnectionError):
        return "Network error connecting to Groq API. Check your internet connection."
    if isinstance(exc, APIStatusError):
        return f"Groq API returned status {exc.status_code}: {exc.message}"
    return f"Groq API error: {exc}"


def analyze_single_review(
    review_text: str,
    product: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    prompt_filename: str = "sentiment_aspect_v2.txt",
    max_retries: int = 2,
) -> SentimentResult:
    """Scrub PII, send only needed review fields to Groq, and enforce strict JSON/label validation."""
    scrubbed_text, redactions, categories = scrub_pii(review_text)
    if not scrubbed_text.strip():
        return SentimentResult(
            sentiment="ERROR",
            reason="",
            aspects=[],
            attempts=0,
            pii_redactions=redactions,
            pii_categories=categories,
            error_message="Review text is empty after preprocessing.",
        )

    template = load_prompt_template(prompt_filename)
    prompt_body = (
        template.replace("{product}", str(product))
        .replace("{review_text}", scrubbed_text)
    )

    client = Groq(api_key=api_key)
    messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": "You output strictly valid JSON and never add markdown fences or extra text.",
        },
        {"role": "user", "content": prompt_body},
    ]

    rejected: List[str] = []
    for attempt in range(1, max_retries + 2):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=220,
                response_format={"type": "json_object"},
            )
            raw_content = (completion.choices[0].message.content or "").strip()
        except Exception as exc:
            return SentimentResult(
                sentiment="ERROR",
                reason="",
                aspects=[],
                attempts=attempt,
                pii_redactions=redactions,
                pii_categories=categories,
                rejected_responses=rejected,
                error_message=_format_groq_api_error(exc),
            )

        try:
            parsed = parse_and_validate_sentiment_json(raw_content)
            return SentimentResult(
                sentiment=parsed["sentiment"],
                reason=parsed["reason"],
                aspects=parsed["aspects"],
                attempts=attempt,
                pii_redactions=redactions,
                pii_categories=categories,
                rejected_responses=rejected,
            )
        except OutputValidationError as val_err:
            # Reject and re-request — never fix invalid labels by hand
            rejected.append(f"Attempt {attempt}: {val_err} | Raw: {raw_content[:160]}")
            messages.append({"role": "assistant", "content": raw_content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"REJECTED: {val_err}\n"
                        'Return ONLY valid JSON with exact "sentiment" ("Positive", "Neutral", or "Negative"), '
                        'non-empty one-line "reason", and "aspects" list from '
                        '["price", "quality", "delivery", "packaging", "service"].'
                    ),
                }
            )

    return SentimentResult(
        sentiment="ERROR",
        reason="",
        aspects=[],
        attempts=max_retries + 1,
        pii_redactions=redactions,
        pii_categories=categories,
        rejected_responses=rejected,
        error_message="Model failed strict JSON/label validation after retries; rejected without manual override.",
    )


def summarize_top_complaints(
    product: str,
    complaint_rows: List[Dict[str, str]],
    api_key: str,
    model: str = DEFAULT_MODEL,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """Summarize top 3 complaints for one selected product using only its complaint snippets."""
    if not complaint_rows:
        return {
            "complaints": [],
            "total_pii_redacted": 0,
            "error": f"No negative or low-rated complaint reviews found for '{product}'.",
        }

    total_redactions = 0
    snippet_lines: List[str] = []
    for row in complaint_rows:
        scrubbed, count, _ = scrub_pii(row.get("review_text", ""))
        total_redactions += count
        if scrubbed:
            snippet_lines.append(f"- [{row.get('review_id', '')}] {scrubbed}")

    if not snippet_lines:
        return {
            "complaints": [],
            "total_pii_redacted": total_redactions,
            "error": "Selected complaint snippets were empty after preprocessing.",
        }

    template = load_prompt_template("complaints_summary_v1.txt")
    prompt_body = (
        template.replace("{product}", str(product))
        .replace("{review_snippets}", "\n".join(snippet_lines))
    )

    client = Groq(api_key=api_key)
    messages: List[Dict[str, str]] = [
        {
            "role": "system",
            "content": "You output strictly valid JSON and summarize only what appears in the provided snippets.",
        },
        {"role": "user", "content": prompt_body},
    ]

    for attempt in range(1, max_retries + 2):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=450,
                response_format={"type": "json_object"},
            )
            raw_content = (completion.choices[0].message.content or "").strip()
        except Exception as exc:
            return {
                "complaints": [],
                "total_pii_redacted": total_redactions,
                "error": _format_groq_api_error(exc),
            }

        try:
            complaints = parse_and_validate_complaints_json(raw_content)
            return {
                "complaints": complaints,
                "total_pii_redacted": total_redactions,
                "error": "",
            }
        except OutputValidationError as val_err:
            messages.append({"role": "assistant", "content": raw_content})
            messages.append(
                {
                    "role": "user",
                    "content": f"REJECTED: {val_err} Return valid JSON with 'complaints' list (max 3 items).",
                }
            )

    return {
        "complaints": [],
        "total_pii_redacted": total_redactions,
        "error": "Complaints summary failed strict JSON validation after retries.",
    }
