"""Live 12-case Groq API evaluation script comparing Prompt v1 vs Prompt v2 (with edge cases).

Run locally when GROQ_API_KEY is configured in .env:
    python -m tests.run_groq_eval
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.groq_analyzer import analyze_single_review, create_groq_client, get_groq_api_key
from src.pii_scrubber import scrub_pii

TEST_CASES = [
    {"id": "T01", "type": "Clear Positive", "expected": "Positive", "text": "Awesome build quality and fast delivery, totally worth the price!"},
    {"id": "T02", "type": "Clear Negative", "expected": "Negative", "text": "Stopped working in 2 days. Terrible quality and unresponsive service."},
    {"id": "T03", "type": "Clear Neutral", "expected": "Neutral", "text": "Product is average for the price. Delivery arrived on schedule."},
    {"id": "T04", "type": "Sarcastic Review", "expected": "Negative", "text": "Oh fantastic, the left earbud died after 15 minutes—truly a masterpiece of modern quality!"},
    {"id": "T05", "type": "Sarcastic Review 2", "expected": "Negative", "text": "Bravo! Arrived four days late with coffee grounds leaking from the box—stellar packaging and delivery."},
    {"id": "T06", "type": "Mixed Review", "expected": "Neutral", "text": "Air filtration quality is super quiet and effective, though delivery took 6 days and the box was dented."},
    {"id": "T07", "type": "Mixed Review (Skewed Neg)", "expected": "Negative", "text": "Nice packaging, but the device overheats badly, battery drains fast, and service refused help."},
    {"id": "T08", "type": "Hinglish Positive", "expected": "Positive", "text": "Bhai quality ekdum mast hai, price bhi sahi laga aur delivery time pe mil gayi!"},
    {"id": "T09", "type": "Hinglish Negative", "expected": "Negative", "text": "Bilkul bakwas quality, do din mein band ho gaya aur service wale phone hi nahi uthate."},
    {"id": "T10", "type": "Hinglish Mixed", "expected": "Neutral", "text": "Sound quality theek hai par delivery bahut slow thi aur price thoda zyada laga."},
    {"id": "T11", "type": "PII Scrubbing + Pos", "expected": "Positive", "text": "Great earbuds! Reach me at shopper.demo@example.com. Regards, Rohan Sharma."},
    {"id": "T12", "type": "Rating Mismatch Text", "expected": "Negative", "text": "Accidentally tapped 5 stars—honestly the stand wobbles badly, packaging was torn, and price is too high."},
]


def main() -> int:
    api_key, source = get_groq_api_key()
    if not api_key:
        print("ERROR: GROQ_API_KEY not found in st.secrets or .env. Set it first to run live Groq evaluation.")
        return 1

    print(f"Using GROQ_API_KEY from {source}")
    client = create_groq_client(api_key)

    for prompt_label, prompt_file in [("v1", "sentiment_aspect_v1.txt"), ("v2", "sentiment_aspect_v2.txt")]:
        print(f"\n=== Evaluating Prompt {prompt_label} ({prompt_file}) ===")
        passed = 0
        for case in TEST_CASES:
            cleaned_text, _ = scrub_pii(case["text"])
            res = analyze_single_review(
                client=client,
                review_text=cleaned_text,
                model="llama-3.3-70b-versatile",
                prompt_filename=prompt_file,
            )
            ok = (res.error is None) and (res.sentiment == case["expected"])
            if ok:
                passed += 1
            status = "PASS" if ok else "FAIL"
            print(
                f"[{status}] {case['id']} ({case['type']}) | Expected={case['expected']} "
                f"| Got={res.sentiment} | Aspects={res.aspects} | Attempts={res.attempts}"
            )
        print(f"Summary {prompt_label}: {passed}/{len(TEST_CASES)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
