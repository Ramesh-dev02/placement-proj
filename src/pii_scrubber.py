"""Responsible AI PII scrubber to strip customer names, emails, phones, and handles before LLM calls."""

from __future__ import annotations

import re
import pandas as pd

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,5}(?!\w)"
)
HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,30}\b")

# Common customer self-introduction and sign-off patterns containing names
INTRO_NAME_RE = re.compile(
    r"\b((?i:my name is|i['’]?m|i am|this is))\s+([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\b"
)
SIGNOFF_NAME_RE = re.compile(
    r"\b((?i:regards|thanks|thank you|sincerely|cheers|from|by|signed))\s*[,:-]?\s+"
    r"([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\b"
)


def scrub_pii(text: str) -> tuple[str, dict[str, int]]:
    """Strip emails, phone numbers, social handles, and detected customer names.

    Returns:
        (sanitized_text, redaction_counts_dict)
    """
    if not isinstance(text, str) or not text:
        return "", {"emails": 0, "phones": 0, "handles": 0, "names": 0, "total": 0}

    counts = {"emails": 0, "phones": 0, "handles": 0, "names": 0}

    cleaned, counts["emails"] = EMAIL_RE.subn("[EMAIL_REDACTED]", text)
    cleaned, counts["handles"] = HANDLE_RE.subn("[HANDLE_REDACTED]", cleaned)
    cleaned, counts["phones"] = PHONE_RE.subn("[PHONE_REDACTED]", cleaned)

    # Strip customer names from intro phrases ("Hi, I'm Vikram Patel")
    def _replace_intro(match: re.Match[str]) -> str:
        # Avoid false positives on common non-name words like "I'm Very", "I'm Super"
        candidate = match.group(2)
        non_names = {
            "Very", "Super", "Really", "Happy", "Sorry", "Glad", "Sure",
            "Disappointed", "Impressed", "Satisfied", "Using", "Buying", "Not",
        }
        if candidate.split()[0] in non_names:
            return match.group(0)
        counts["names"] += 1
        return f"{match.group(1)} [NAME_REDACTED]"

    cleaned = INTRO_NAME_RE.sub(_replace_intro, cleaned)

    # Strip customer names from sign-off phrases ("Regards, Rohan Sharma.")
    def _replace_signoff(match: re.Match[str]) -> str:
        candidate = match.group(2)
        non_names = {
            "Amazon", "Flipkart", "Support", "Team", "Customer", "Service",
            "Seller", "Delivery", "Courier", "Guys", "Everyone", "All",
        }
        if candidate.split()[0] in non_names:
            return match.group(0)
        counts["names"] += 1
        return f"{match.group(1)}, [NAME_REDACTED]"

    cleaned = SIGNOFF_NAME_RE.sub(_replace_signoff, cleaned)

    counts["total"] = sum(counts.values())
    return cleaned, counts


def scrub_dataframe_reviews(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return a copy of df with 'sanitized_text' and redaction telemetry added."""
    out = df.copy()
    totals = {"emails": 0, "phones": 0, "handles": 0, "names": 0, "rows_redacted": 0, "total": 0}

    sanitized_list: list[str] = []
    redacted_flags: list[bool] = []
    redacted_details: list[str] = []

    for raw in out["review_text"].astype(str):
        cleaned, counts = scrub_pii(raw)
        sanitized_list.append(cleaned)
        has_redaction = counts["total"] > 0
        redacted_flags.append(has_redaction)
        if has_redaction:
            totals["rows_redacted"] += 1
            for k in ("emails", "phones", "handles", "names", "total"):
                totals[k] += counts[k]
            parts = [f"{v} {k}" for k, v in counts.items() if k != "total" and v > 0]
            redacted_details.append(", ".join(parts))
        else:
            redacted_details.append("None")

    out["sanitized_text"] = sanitized_list
    out["pii_redacted"] = redacted_flags
    out["pii_summary"] = redacted_details
    return out, totals
