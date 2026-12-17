"""Automated unit tests for CSV validation, pandas aggregations, PII scrubbing, and Critical AI Rule."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import (
    attach_rating_mismatch_analysis,
    compute_aspect_sentiment_matrix,
    compute_overview_metrics,
    compute_product_counts,
    compute_rating_distribution,
    load_and_validate_csv,
    select_complaint_reviews,
)
from src.groq_analyzer import (
    OutputValidationError,
    analyze_single_review,
    parse_and_validate_sentiment_json,
)
from src.pii_scrubber import scrub_pii


def test_sample_csv_loads_and_has_minimum_100_rows():
    df, errors, warnings = load_and_validate_csv(ROOT / "data" / "product_reviews.csv")
    assert errors == []
    assert df is not None
    assert len(df) >= 100
    assert list(df.columns) == ["review_id", "product", "rating", "review_text", "review_date"]


def test_empty_and_wrong_csv_rejected_clearly():
    empty_buf = io.StringIO("")
    df, errors, _ = load_and_validate_csv(empty_buf)
    assert df is None
    assert len(errors) == 1 and "empty" in errors[0].lower()

    wrong_cols_buf = io.StringIO("id,name,score\n1,Phone,5\n")
    df2, errors2, _ = load_and_validate_csv(wrong_cols_buf)
    assert df2 is None
    assert "Missing required column" in errors2[0]


def test_pandas_aggregations_and_mismatch_detection():
    df, errors, _ = load_and_validate_csv(ROOT / "data" / "product_reviews.csv")
    assert df is not None and not errors
    overview = compute_overview_metrics(df)
    assert overview["total_reviews"] == len(df)
    dist = compute_rating_distribution(df)
    assert int(dist["count"].sum()) == len(df)
    prod = compute_product_counts(df)
    assert int(prod["review_count"].sum()) == len(df)

    sample = pd.DataFrame(
        [
            {"review_id": "1", "product": "A", "rating": 5, "sentiment": "Negative", "aspects": '["quality"]'},
            {"review_id": "2", "product": "A", "rating": 1, "sentiment": "Positive", "aspects": '["price","delivery"]'},
            {"review_id": "3", "product": "A", "rating": 5, "sentiment": "Positive", "aspects": '["quality"]'},
        ]
    )
    audited = attach_rating_mismatch_analysis(sample)
    assert audited["rating_alignment"].tolist() == ["Mismatch", "Mismatch", "Aligned"]
    matrix = compute_aspect_sentiment_matrix(audited)
    q_neg = matrix[(matrix["aspect"] == "quality") & (matrix["sentiment"] == "Negative")]["count"].iloc[0]
    assert q_neg == 1

    complaints = select_complaint_reviews(df, "NovaPods Pro Earbuds")
    assert list(complaints.columns) == ["review_id", "review_text"]
    assert len(complaints) > 0


def test_pii_scrubber_strips_names_emails_phones_handles():
    raw = "My name is Priya Sharma, email priya.sharma@testmail.com, call 9876543210 or @priya_s."
    cleaned, count, cats = scrub_pii(raw)
    assert "priya.sharma@testmail.com" not in cleaned
    assert "9876543210" not in cleaned
    assert "Priya Sharma" not in cleaned
    assert "@priya_s" not in cleaned
    assert count >= 4
    assert set(["email", "phone", "handle", "name"]).issubset(set(cats))


def test_critical_ai_rule_rejects_invalid_labels_and_unparseable_json():
    with pytest.raises(OutputValidationError):
        parse_and_validate_sentiment_json("not json at all")

    # Outside exact 3 values (even lowercase/synonyms must be rejected, not fixed by hand)
    for bad_label in ["positive", "Mostly Positive", "Mixed", "Very Bad", ""]:
        with pytest.raises(OutputValidationError):
            parse_and_validate_sentiment_json(
                json.dumps({"sentiment": bad_label, "reason": "ok", "aspects": ["price"]})
            )

    valid = parse_and_validate_sentiment_json(
        json.dumps({"sentiment": "Negative", "reason": "Broke quickly.", "aspects": ["quality"]})
    )
    assert valid["sentiment"] == "Negative"


def test_retry_re_requests_when_groq_returns_invalid_label():
    bad_msg = MagicMock()
    bad_msg.choices = [MagicMock(message=MagicMock(content='{"sentiment": "Mostly Negative", "reason": "Late", "aspects": ["delivery"]}'))]

    good_msg = MagicMock()
    good_msg.choices = [MagicMock(message=MagicMock(content='{"sentiment": "Negative", "reason": "Delivery was late.", "aspects": ["delivery"]}'))]

    with patch("src.groq_analyzer.Groq") as mock_groq_cls:
        mock_client = mock_groq_cls.return_value
        mock_client.chat.completions.create.side_effect = [bad_msg, good_msg]

        res = analyze_single_review(
            review_text="Delivery took forever!",
            product="NovaPods Pro Earbuds",
            api_key="gsk_fake_test_key",
        )
        assert res.sentiment == "Negative"
        assert res.attempts == 2
        assert len(res.rejected_responses) == 1
        assert mock_client.chat.completions.create.call_count == 2
