"""Run the 12-input evaluation suite (including sarcasm, mixed, Hinglish, and PII) against Groq v1 vs v2 prompts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.groq_analyzer import DEFAULT_MODEL, analyze_single_review, resolve_groq_api_key

TEST_CASES = [
    ("T01", "Standard Positive", "NovaPods Pro Earbuds", 5, "Crystal clear audio and great quality for the price. Fast delivery too!", "Positive"),
    ("T02", "Standard Negative", "PulseFit Smart Watch", 1, "Stopped charging on day three and customer service never replied.", "Negative"),
    ("T03", "Standard Neutral", "AeroDock USB-C Hub", 3, "Works as expected, quality is average and packaging was simple.", "Neutral"),
    ("T04", "Sarcastic Review", "NovaPods Pro Earbuds", 1, "Oh brilliant, the earbuds died right after the return window closed—truly top-tier quality!", "Negative"),
    ("T05", "Sarcastic Price/Heat", "AeroDock USB-C Hub", 2, "Sure, paying premium price for a hub that overheats in ten minutes is exactly what I dreamed of.", "Negative"),
    ("T06", "Mixed Review", "PulseFit Smart Watch", 3, "Love the crisp display quality and fair price, but battery life is mediocre and delivery was slow.", "Neutral"),
    ("T07", "Mixed Packaging/Product", "KeyCraft Mechanical Keyboard", 4, "Switches feel fantastic and price is unbeatable, though the packaging box looked crushed.", "Positive"),
    ("T08", "Hinglish Negative/Mixed", "KeyCraft Mechanical Keyboard", 2, "Keyboard ki build quality theek hai par delivery bahut late thi aur packaging bhi damaged aayi.", "Negative"),
    ("T09", "Hinglish Positive", "AeroDock USB-C Hub", 5, "Bahut badhiya product hai, price bhi sahi hai aur fast delivery mili.", "Positive"),
    ("T10", "PII + Complaint", "ErgoLift Laptop Stand", 1, "My name is Alex Carter, stand wobbles badly. Email alex.carter@example.com for refund.", "Negative"),
    ("T11", "Rating Mismatch (5★ vs Complaint)", "ErgoLift Laptop Stand", 5, "The stand wobbles badly and arrived with missing screws, customer service hasn't responded.", "Negative"),
    ("T12", "Rating Mismatch (1★ vs Praise)", "NovaPods Pro Earbuds", 1, "Amazing audio quality, super comfortable fit, fast delivery, and great price!", "Positive"),
]


def main() -> int:
    api_key = resolve_groq_api_key()
    if not api_key:
        print("ERROR: GROQ_API_KEY not found in .env or st.secrets. Add your key to .env first.")
        return 1

    for prompt_file in ["sentiment_aspect_v1.txt", "sentiment_aspect_v2.txt"]:
        print(f"\n=== Evaluating Prompt: {prompt_file} (Model: {DEFAULT_MODEL}) ===")
        passed = 0
        for tid, category, product, rating, text, expected in TEST_CASES:
            res = analyze_single_review(
                review_text=text,
                product=product,
                api_key=api_key,
                model=DEFAULT_MODEL,
                prompt_filename=prompt_file,
            )
            ok = res.sentiment == expected
            passed += int(ok)
            status = "PASS" if ok else "FAIL"
            print(
                f"[{status}] {tid} ({category}) | Rating={rating}★ | Expected={expected} | Got={res.sentiment} "
                f"| Aspects={res.aspects} | PII_Redacted={res.pii_redactions} | Attempts={res.attempts}"
            )
        print(f"Summary ({prompt_file}): {passed}/{len(TEST_CASES)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
