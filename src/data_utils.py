"""Pandas-based CSV validation, aggregations, filtering, and Responsible AI rating mismatch checks."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

REQUIRED_COLUMNS = ["review_id", "product", "rating", "review_text", "review_date"]
ALLOWED_ASPECTS = ["price", "quality", "delivery", "packaging", "service"]
VALID_SENTIMENTS = ["Positive", "Neutral", "Negative"]


def load_and_validate_csv(source: Any) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """Load a CSV from an uploaded file or path and validate schema & contents."""
    errors: List[str] = []
    warnings: List[str] = []

    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        return None, ["The uploaded CSV file is empty (no columns or rows found)."], warnings
    except pd.errors.ParserError as exc:
        return None, [f"Could not parse CSV file: {exc}"], warnings
    except UnicodeDecodeError:
        return None, ["File encoding error: please upload a UTF-8 encoded CSV file."], warnings
    except Exception as exc:
        return None, [f"Unexpected error reading CSV: {exc}"], warnings

    if df.empty:
        return None, ["The CSV file contains headers but zero review rows."], warnings

    # Normalize column whitespace without altering required names silently
    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return (
            None,
            [
                f"Missing required column(s): {', '.join(missing_cols)}. "
                f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
            ],
            warnings,
        )

    clean_df = df.copy()
    clean_df["review_id"] = clean_df["review_id"].astype(str).str.strip()
    clean_df["product"] = clean_df["product"].astype(str).str.strip()
    clean_df["review_text"] = clean_df["review_text"].fillna("").astype(str).str.strip()
    clean_df["review_date"] = clean_df["review_date"].astype(str).str.strip()

    # Validate ratings (numeric 1..5)
    numeric_ratings = pd.to_numeric(clean_df["rating"], errors="coerce")
    invalid_rating_mask = numeric_ratings.isna() | (numeric_ratings < 1) | (numeric_ratings > 5)
    if invalid_rating_mask.all():
        return None, ["Column 'rating' must contain numeric star values between 1 and 5."], warnings
    if invalid_rating_mask.any():
        bad_count = int(invalid_rating_mask.sum())
        warnings.append(f"Dropped {bad_count} row(s) with invalid ratings outside 1–5.")
        clean_df = clean_df.loc[~invalid_rating_mask].copy()
        numeric_ratings = numeric_ratings.loc[~invalid_rating_mask]

    clean_df["rating"] = numeric_ratings.round().astype(int)

    # Drop blank review texts
    blank_text_mask = clean_df["review_text"] == ""
    if blank_text_mask.all():
        return None, ["All rows have empty 'review_text' values."], warnings
    if blank_text_mask.any():
        bad_count = int(blank_text_mask.sum())
        warnings.append(f"Dropped {bad_count} row(s) with blank 'review_text'.")
        clean_df = clean_df.loc[~blank_text_mask].copy()

    # Validate review_date format softly
    parsed_dates = pd.to_datetime(clean_df["review_date"], format="%Y-%m-%d", errors="coerce")
    if parsed_dates.isna().any():
        bad_dates = int(parsed_dates.isna().sum())
        warnings.append(f"{bad_dates} row(s) do not strictly match YYYY-MM-DD date format.")

    if len(clean_df) < 100:
        warnings.append(
            f"Dataset has {len(clean_df)} valid rows (assignment standard dataset minimum is 100 rows)."
        )

    clean_df = clean_df.reset_index(drop=True)
    return clean_df, errors, warnings


def compute_overview_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute dataset-level metrics strictly with pandas."""
    total_reviews = int(len(df))
    unique_products = int(df["product"].nunique())
    avg_rating = float(df["rating"].mean()) if total_reviews else 0.0
    high_rating_pct = float((df["rating"] >= 4).mean() * 100) if total_reviews else 0.0
    low_rating_count = int((df["rating"] <= 2).sum())
    parsed_dates = pd.to_datetime(df["review_date"], errors="coerce").dropna()
    date_min = parsed_dates.min().strftime("%Y-%m-%d") if not parsed_dates.empty else "N/A"
    date_max = parsed_dates.max().strftime("%Y-%m-%d") if not parsed_dates.empty else "N/A"

    return {
        "total_reviews": total_reviews,
        "unique_products": unique_products,
        "avg_rating": round(avg_rating, 2),
        "high_rating_pct": round(high_rating_pct, 1),
        "low_rating_count": low_rating_count,
        "date_min": date_min,
        "date_max": date_max,
    }


def compute_rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return rating counts (1 to 5) and percentage shares using pandas."""
    counts = df["rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    total = max(int(counts.sum()), 1)
    dist_df = pd.DataFrame(
        {
            "rating": counts.index.astype(int),
            "rating_label": [f"{r} ★" for r in counts.index],
            "count": counts.values.astype(int),
            "percentage": (counts.values / total * 100).round(1),
        }
    )
    return dist_df


def compute_product_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Compute review counts, average rating, and low-rating counts per product via pandas."""
    grouped = (
        df.groupby("product", as_index=False)
        .agg(
            review_count=("review_id", "count"),
            avg_rating=("rating", "mean"),
            low_rating_count=("rating", lambda s: int((s <= 2).sum())),
            high_rating_count=("rating", lambda s: int((s >= 4).sum())),
        )
        .sort_values(by=["review_count", "avg_rating"], ascending=[False, False])
        .reset_index(drop=True)
    )
    grouped["avg_rating"] = grouped["avg_rating"].round(2)
    return grouped


def parse_aspects_cell(value: Any) -> List[str]:
    """Parse an aspects cell (list or JSON string) into a Python list."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except json.JSONDecodeError:
            return []
    return []


def compute_aspect_sentiment_matrix(results_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate aspect-wise sentiment counts strictly with pandas."""
    valid = results_df[results_df["sentiment"].isin(VALID_SENTIMENTS)].copy()
    if valid.empty:
        return pd.DataFrame(columns=["aspect", "sentiment", "count"])

    valid["aspects_list"] = valid["aspects"].apply(parse_aspects_cell)
    exploded = valid.explode("aspects_list")
    exploded = exploded[exploded["aspects_list"].isin(ALLOWED_ASPECTS)]
    if exploded.empty:
        return pd.DataFrame(columns=["aspect", "sentiment", "count"])

    counts = (
        exploded.groupby(["aspects_list", "sentiment"], as_index=False)
        .size()
        .rename(columns={"aspects_list": "aspect", "size": "count"})
    )

    # Ensure all aspect x sentiment combinations exist for clean stacked/grouped bars
    full_index = pd.MultiIndex.from_product(
        [ALLOWED_ASPECTS, VALID_SENTIMENTS], names=["aspect", "sentiment"]
    )
    complete = (
        counts.set_index(["aspect", "sentiment"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    complete["aspect_label"] = complete["aspect"].str.title()
    return complete


def expected_sentiment_from_rating(rating: int) -> str:
    """Map star rating (1-5) to expected sentiment band for Responsible AI audit."""
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


def _describe_mismatch(rating: int, ai_sentiment: str) -> str:
    if ai_sentiment not in VALID_SENTIMENTS:
        return "AI classification failed validation"
    expected = expected_sentiment_from_rating(int(rating))
    if ai_sentiment == expected:
        return "Matches star rating"
    if rating >= 4 and ai_sentiment == "Negative":
        return f"{rating}★ rating vs Negative text (possible sarcasm or accidental high rating)"
    if rating >= 4 and ai_sentiment == "Neutral":
        return f"{rating}★ rating vs Neutral text (lukewarm or mixed feedback)"
    if rating <= 2 and ai_sentiment == "Positive":
        return f"{rating}★ rating vs Positive text (possible accidental low rating)"
    if rating <= 2 and ai_sentiment == "Neutral":
        return f"{rating}★ rating vs Neutral text (mild criticism despite low stars)"
    return f"3★ mid-rating leans {ai_sentiment}"


def attach_rating_mismatch_analysis(results_df: pd.DataFrame) -> pd.DataFrame:
    """Compare AI sentiment with star ratings and flag mismatches using pandas."""
    df = results_df.copy()
    df["expected_sentiment"] = df["rating"].astype(int).apply(expected_sentiment_from_rating)

    def _alignment(row: pd.Series) -> str:
        if row["sentiment"] not in VALID_SENTIMENTS:
            return "Unclassified"
        return "Aligned" if row["sentiment"] == row["expected_sentiment"] else "Mismatch"

    df["rating_alignment"] = df.apply(_alignment, axis=1)
    df["mismatch_note"] = df.apply(
        lambda row: _describe_mismatch(int(row["rating"]), str(row["sentiment"])), axis=1
    )
    return df


def compute_sentiment_kpis(results_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute AI sentiment summary counts & mismatch rate with pandas."""
    total = int(len(results_df))
    counts = results_df["sentiment"].value_counts().to_dict()
    valid_df = results_df[results_df["sentiment"].isin(VALID_SENTIMENTS)]
    valid_count = int(len(valid_df))
    mismatch_count = int((valid_df["rating_alignment"] == "Mismatch").sum()) if "rating_alignment" in valid_df else 0
    mismatch_rate = round((mismatch_count / valid_count * 100), 1) if valid_count else 0.0

    return {
        "total_analyzed": total,
        "valid_count": valid_count,
        "positive": int(counts.get("Positive", 0)),
        "neutral": int(counts.get("Neutral", 0)),
        "negative": int(counts.get("Negative", 0)),
        "errors": int(total - valid_count),
        "mismatch_count": mismatch_count,
        "mismatch_rate": mismatch_rate,
    }


def filter_results_df(
    results_df: pd.DataFrame,
    products: Optional[List[str]] = None,
    sentiments: Optional[List[str]] = None,
    aspects: Optional[List[str]] = None,
    alignment_filter: str = "All",
) -> pd.DataFrame:
    """Filter analyzed results strictly with pandas."""
    filtered = results_df.copy()
    if products:
        filtered = filtered[filtered["product"].isin(products)]
    if sentiments:
        filtered = filtered[filtered["sentiment"].isin(sentiments)]
    if aspects:
        selected_set = set(aspects)
        filtered = filtered[
            filtered["aspects"].apply(lambda x: bool(selected_set.intersection(parse_aspects_cell(x))))
        ]
    if alignment_filter == "Mismatches Only" and "rating_alignment" in filtered.columns:
        filtered = filtered[filtered["rating_alignment"] == "Mismatch"]
    elif alignment_filter == "Aligned Only" and "rating_alignment" in filtered.columns:
        filtered = filtered[filtered["rating_alignment"] == "Aligned"]
    return filtered.reset_index(drop=True)


def select_complaint_reviews(
    df: pd.DataFrame,
    product: str,
    results_df: Optional[pd.DataFrame] = None,
    max_reviews: int = 35,
) -> pd.DataFrame:
    """Select only the relevant complaint rows (review_id, review_text) for one product via pandas."""
    if results_df is not None and not results_df.empty:
        prod_df = results_df[results_df["product"] == product].copy()
        neg_df = prod_df[
            (prod_df["sentiment"] == "Negative") | (prod_df["rating"] <= 2)
        ]
        if neg_df.empty:
            neg_df = prod_df[(prod_df["sentiment"] == "Neutral") | (prod_df["rating"] <= 3)]
    else:
        prod_df = df[df["product"] == product].copy()
        neg_df = prod_df[prod_df["rating"] <= 2]
        if neg_df.empty:
            neg_df = prod_df[prod_df["rating"] <= 3]

    if neg_df.empty:
        return pd.DataFrame(columns=["review_id", "review_text"])

    return neg_df[["review_id", "review_text"]].head(max_reviews).reset_index(drop=True)
