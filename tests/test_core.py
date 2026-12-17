"""Automated tests for CSV validation, pandas analytics, PII scrubbing, and strict AI JSON validation."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data_handler import (
    ALLOWED_ASPECTS,
    compute_aspect_sentiment_breakdown,
    compute_kpis,
    compute_product_summary,
    compute_rating_distribution,
    compute_rating_sentiment_comparison,
    filter_complaints_for_product,
    load_and_validate_csv,
)
from src.groq_analyzer import (
    analyze_single_review,
    validate_complaints_payload,
    validate_sentiment_payload,
)
from src.pii_scrubber import scrub_dataframe_reviews, scrub_pii


SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "product_reviews.csv"


def test_sample_csv_meets_requirements():
    df, errors, warnings = load_and_validate_csv(SAMPLE_CSV)
    assert errors == []
    assert df is not None
    assert len(df) >= 100
    assert {"review_id", "product", "rating", "review_text", "review_date"}.issubset(df.columns)
    assert df["rating"].between(1, 5).all()


def test_csv_rejects_empty_and_wrong_columns():
    empty_buf = io.StringIO("")
    df, errors, _ = load_and_validate_csv(empty_buf)
    assert df is None
    assert len(errors) == 1

    bad_cols_buf = io.StringIO("id,name,score\n1,Item,5\n")
    df2, errors2, _ = load_and_validate_csv(bad_cols_buf)
    assert df2 is None
    assert "Missing required column(s)" in errors2[0]


def test_pandas_kpis_and_distributions():
    df, errors, _ = load_and_validate_csv(SAMPLE_CSV)
    assert df is not None and not errors

    kpis = compute_kpis(df)
    assert kpis["total_reviews"] == len(df)
    assert 1.0 <= kpis["avg_rating"] <= 5.0
    assert kpis["unique_products"] == 5

    dist = compute_rating_distribution(df)
    assert list(dist["rating"]) == [1, 2, 3, 4, 5]
    assert int(dist["count"].sum()) == len(df)

    prod_summary = compute_product_summary(df)
    assert int(prod_summary["review_count"].sum()) == len(df)


def test_pii_scrubber_strips_emails_phones_handles_and_names():
    raw = (
        "Great product! Contact shopper.demo@example.com or +91-9876500000 "
        "or @demo_user. Hi, I'm Vikram Patel. Regards, Rohan Sharma."
    )
    cleaned, counts = scrub_pii(raw)
    assert "shopper.demo@example.com" not in cleaned
    assert "9876500000" not in cleaned
    assert "@demo_user" not in cleaned
    assert "Vikram Patel" not in cleaned
    assert "Rohan Sharma" not in cleaned
    assert "[EMAIL_REDACTED]" in cleaned
    assert "[PHONE_REDACTED]" in cleaned
    assert "[HANDLE_REDACTED]" in cleaned
    assert "[NAME_REDACTED]" in cleaned
    assert counts["total"] >= 4


def test_pii_scrubber_preserves_normal_adjectives():
    raw = "I'm Very happy with the quality! Thanks everyone."
    cleaned, counts = scrub_pii(raw)
    assert cleaned == raw
    assert counts["total"] == 0


def test_strict_json_validation_rejects_invalid_labels_and_unparseable_json():
    # Reject unparseable JSON
    parsed, err = validate_sentiment_payload("```json\n{\"sentiment\":\"Positive\"}\n```")
    assert parsed is None and err is not None

    # Reject label outside Positive / Neutral / Negative (never fixed by hand)
    parsed2, err2 = validate_sentiment_payload(
        json.dumps({"sentiment": "Mixed", "reason": "Some good, some bad", "aspects": ["price"]})
    )
    assert parsed2 is None and "Invalid sentiment label" in err2

    # Reject lowercase label (must be exact title case)
    parsed3, err3 = validate_sentiment_payload(
        json.dumps({"sentiment": "positive", "reason": "Nice", "aspects": ["quality"]})
    )
    assert parsed3 is None and err3 is not None

    # Reject unknown aspect
    parsed4, err4 = validate_sentiment_payload(
        json.dumps({"sentiment": "Positive", "reason": "Nice", "aspects": ["warranty_xyz"]})
    )
    assert parsed4 is None and "Invalid aspect" in err4

    # Accept strictly valid payload
    valid, err5 = validate_sentiment_payload(
        json.dumps({"sentiment": "Negative", "reason": "Broken on arrival.", "aspects": ["quality", "packaging"]})
    )
    assert err5 is None
    assert valid == {
        "sentiment": "Negative",
        "reason": "Broken on arrival.",
        "aspects": ["quality", "packaging"],
    }


def test_reject_and_rerequest_retry_flow_with_mock_groq_client():
    """Verify invalid AI outputs are rejected and re-requested, not hand-fixed."""
    responses = iter(
        [
            "not valid json at all",
            json.dumps({"sentiment": "Mixed", "reason": "Pros and cons", "aspects": ["price"]}),
            json.dumps({"sentiment": "Neutral", "reason": "Good quality but high price.", "aspects": ["quality", "price"]}),
        ]
    )

    class FakeCompletions:
        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs["messages"])
            content = next(responses)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

    fake_completions = FakeCompletions()
    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=fake_completions))

    res = analyze_single_review(
        client=fake_client,
        review_text="Quality is good but price is high.",
        max_retries=3,
    )
    assert res.error is None
    assert res.sentiment == "Neutral"
    assert res.re_requested is True
    assert res.attempts == 3
    assert len(fake_completions.calls) == 3
    # Confirm re-request included explicit rejection feedback
    assert "REJECTED:" in fake_completions.calls[2][-1]["content"]


def test_aspect_breakdown_and_mismatch_comparison():
    sample_results = pd.DataFrame(
        [
            {"review_id": "R1", "product": "A", "rating": 5, "review_text": "Great", "review_date": "2026-08-01", "sentiment": "Positive", "aspects_list": ["quality", "price"]},
            {"review_id": "R2", "product": "A", "rating": 5, "review_text": "Clicked 5 stars by mistake, terrible!", "review_date": "2026-08-02", "sentiment": "Negative", "aspects_list": ["quality"]},
            {"review_id": "R3", "product": "A", "rating": 1, "review_text": "Broken", "review_date": "2026-08-03", "sentiment": "Negative", "aspects_list": ["delivery"]},
        ]
    )
    aspect_df = compute_aspect_sentiment_breakdown(sample_results)
    assert len(aspect_df) == len(ALLOWED_ASPECTS) * 3
    qual_pos = aspect_df[(aspect_df["aspect"] == "quality") & (aspect_df["sentiment"] == "Positive")]["count"].iloc[0]
    assert qual_pos == 1

    enriched, crosstab, metrics = compute_rating_sentiment_comparison(sample_results)
    assert metrics["aligned_count"] == 2
    assert metrics["strong_mismatch_count"] == 1
    assert metrics["agreement_rate"] == 66.7
    assert enriched.loc[1, "alignment_status"] == "Strong Mismatch"

    neg_filtered, mode = filter_complaints_for_product(enriched, "A")
    assert len(neg_filtered) == 2
    assert "AI-classified" in mode


def test_validate_complaints_payload():
    raw = json.dumps(
        {
            "complaints": [
                {"rank": 1, "title": "Slow delivery", "summary": "Packages arrive 5 days late.", "aspect": "delivery", "severity": "High"}
            ]
        }
    )
    parsed, err = validate_complaints_payload(raw)
    assert err is None and parsed is not None and len(parsed) == 1


def test_streamlit_app_renders_and_loads_sample():
    """Verify app.py starts cleanly and loads the 120-row sample CSV without exceptions."""
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Click 'Load Sample Dataset (120 rows)' button
    sample_buttons = [b for b in at.button if "Load Sample Dataset" in b.label]
    assert len(sample_buttons) == 1
    sample_buttons[0].click().run()
    assert not at.exception
    # Verify caption confirms 120 valid reviews loaded
    assert any("120" in cap.value for cap in at.caption)

