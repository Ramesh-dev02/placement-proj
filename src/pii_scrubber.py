"""Responsible AI PII scrubber for stripping names, emails, phones, and handles before API calls."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)?\d{3}[\s.-]?\d{4}(?!\w)"
)
HANDLE_PATTERN = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,30}\b")

# Common explicit self-identification / signature patterns for customer names
NAME_INTRO_PATTERN = re.compile(
    r"\b(?:my name is|i am|i'm|name\s*[:\-]|customer\s*[:\-]|signed\s*[:\-]|regards\s*,|thanks\s*,)\s+"
    r"([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)",
    flags=re.IGNORECASE,
)


def scrub_pii(text: str) -> Tuple[str, int, List[str]]:
    """Strip customer emails, phone numbers, @handles, and explicit name signatures.

    Returns:
        (scrubbed_text, total_redactions, redaction_categories)
    """
    if not isinstance(text, str) or not text:
        return "", 0, []

    cleaned = text
    redaction_counts: Dict[str, int] = {}

    def _replace(pattern: re.Pattern[str], token: str, label: str, source: str) -> str:
        matches = pattern.findall(source)
        if matches:
            redaction_counts[label] = redaction_counts.get(label, 0) + len(matches)
            return pattern.sub(token, source)
        return source

    cleaned = _replace(EMAIL_PATTERN, "[EMAIL]", "email", cleaned)
    cleaned = _replace(PHONE_PATTERN, "[PHONE]", "phone", cleaned)
    cleaned = _replace(HANDLE_PATTERN, "[HANDLE]", "handle", cleaned)

    # Replace only the captured name portion in explicit name intros/signatures
    name_hits = 0

    def _name_sub(match: re.Match[str]) -> str:
        nonlocal name_hits
        full = match.group(0)
        name_part = match.group(1)
        # Avoid masking common non-name words after "I am" like "I am Happy" / "I am Disappointed"
        stop_words = {
            "happy", "very", "really", "so", "extremely", "totally",
            "disappointed", "satisfied", "writing", "not", "glad",
            "impressed", "upset", "frustrated", "surprised", "returning",
        }
        first_word = name_part.split()[0].lower()
        if first_word in stop_words:
            return full
        name_hits += 1
        return full[: match.start(1) - match.start(0)] + "[CUSTOMER]"

    cleaned = NAME_INTRO_PATTERN.sub(_name_sub, cleaned)
    if name_hits:
        redaction_counts["name"] = name_hits

    total = sum(redaction_counts.values())
    return cleaned, total, sorted(redaction_counts.keys())
