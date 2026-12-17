"""CSV ingestion, strict validation, and pure-pandas analytics helpers."""

from __future__ import annotations

from typing import Any
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "review_id",
    "product",
    "rating",
    "review_text",
    "review_date",
]

ALLOWED_ASPECTS: list[str] = [
    "price",
    "quality",
    "delivery",
    "packaging",
    "service",
]

ALLOWED_SENTIMENTS: tuple[str, ...] = ("Positive", "Neutral", "Negative")


def load_and_validate_csv(
    source: Any,
) -> tuple[pd.DataFrame | None, list[str], list[str]]:
    """Load a CSV file/buffer and validate required schema and values.

    Returns:
        (dataframe_or_none, errors, warnings)
    """
    errors: list[str] = []
    warnings: list[str] = []

    if source is None:
        return None, ["No CSV file provided."], warnings

    try:
        # Reset pointer if an UploadedFile is re-read across reruns
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        return None, ["The uploaded CSV file is empty (no headers or rows found)."], warnings
    except pd.errors.ParserError as exc:
        return None, [f"Could not parse CSV file: {exc}"], warnings
    except UnicodeDecodeError:
        return None, ["File encoding error. Please save the CSV as UTF-8 and re-upload."], warnings
    except Exception as exc:
        return None, [f"Unexpected error reading CSV: {exc}"], warnings

    # Normalize column header whitespace
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        errors.append(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        )
        return None, errors, warnings

    if df.empty or len(df) == 0:
        errors.append("The CSV contains headers, but 0 review rows.")
        return None, errors, warnings

    # Keep clean types
    df = df.copy()
    df["review_id"] = df["review_id"].astype(str).str.strip()
    df["product"] = df["product"].astype(str).str.strip()
    df["review_text"] = df["review_text"].fillna("").astype(str).str.strip()

    # Validate ratings (numeric 1-5)
    numeric_rating = pd.to_numeric(df["rating"], errors="coerce")
    invalid_ratings = numeric_rating.isna() | (~numeric_rating.isin([1, 2, 3, 4, 5]))
    if invalid_ratings.all():
        errors.append("Column 'rating' must contain integers from 1 to 5.")
        return None, errors, warnings
    if invalid_ratings.any():
        bad_count = int(invalid_ratings.sum())
        warnings.append(
            f"{bad_count} row(s) had invalid ratings outside 1–5 and were dropped."
        )
        df = df.loc[~invalid_ratings].copy()
        numeric_rating = numeric_rating.loc[~invalid_ratings]
    df["rating"] = numeric_rating.astype(int)

    # Validate non-empty review_text
    empty_text_mask = df["review_text"].str.len() == 0
    if empty_text_mask.all():
        errors.append("All rows have empty 'review_text'. At least one valid review is required.")
        return None, errors, warnings
    if empty_text_mask.any():
        empty_count = int(empty_text_mask.sum())
        warnings.append(f"{empty_count} row(s) had blank 'review_text' and were dropped.")
        df = df.loc[~empty_text_mask].copy()

    # Validate review_date format
    parsed_dates = pd.to_datetime(df["review_date"], errors="coerce")
    bad_dates = parsed_dates.isna()
    if bad_dates.any():
        warnings.append(
            f"{int(bad_dates.sum())} row(s) have non-standard 'review_date' values (kept as raw text)."
        )
    df["review_date_parsed"] = parsed_dates

    # Warn if < 100 rows (assignment benchmark)
    if len(df) < 100:
        warnings.append(
            f"Dataset has {len(df)} valid rows (mini-project guideline recommends ≥ 100 rows)."
        )

    # Check duplicate review IDs
    dup_ids = int(df["review_id"].duplicated().sum())
    if dup_ids > 0:
        warnings.append(f"Detected {dup_ids} duplicate 'review_id' value(s).")

    df = df.reset_index(drop=True)
    return df, errors, warnings


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core dataset KPIs strictly using pandas."""
    total_reviews = int(len(df))
    avg_rating = float(df["rating"].mean()) if total_reviews else 0.0
    unique_products = int(df["product"].nunique()) if total_reviews else 0
    high_rating_pct = (
        float((df["rating"] >= 4).mean() * 100.0) if total_reviews else 0.0
    )
    low_rating_pct = (
        float((df["rating"] <= 2).mean() * 100.0) if total_reviews else 0.0
    )

    valid_dates = df["review_date_parsed"].dropna()
    date_min = valid_dates.min().strftime("%Y-%m-%d") if not valid_dates.empty else "N/A"
    date_max = valid_dates.max().strftime("%Y-%m-%d") if not valid_dates.empty else "N/A"

    return {
        "total_reviews": total_reviews,
        "avg_rating": round(avg_rating, 2),
        "unique_products": unique_products,
        "high_rating_pct": round(high_rating_pct, 1),
        "low_rating_pct": round(low_rating_pct, 1),
        "date_min": date_min,
        "date_max": date_max,
    }


def compute_rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return 1-to-5 star rating counts and percentages computed with pandas."""
    counts = (
        df["rating"]
        .value_counts()
        .reindex([1, 2, 3, 4, 5], fill_value=0)
        .rename_axis("rating")
        .reset_index(name="count")
    )
    total = int(counts["count"].sum())
    counts["percentage"] = (
        (counts["count"] / total * 100.0).round(1) if total > 0 else 0.0
    )
    counts["star_label"] = counts["rating"].astype(str) + " ★"
    return counts


def compute_product_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return review counts, average rating, and low-rating share per product via pandas."""
    summary = (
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
    summary["avg_rating"] = summary["avg_rating"].round(2)
    return summary


def compute_date_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily or weekly review count and average rating trend using pandas."""
    valid = df.dropna(subset=["review_date_parsed"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["period", "review_count", "avg_rating"])
    valid["period"] = valid["review_date_parsed"].dt.to_period("W").apply(lambda p: p.start_time)
    trend = (
        valid.groupby("period", as_index=False)
        .agg(review_count=("review_id", "count"), avg_rating=("rating", "mean"))
        .sort_values("period")
        .reset_index(drop=True)
    )
    trend["avg_rating"] = trend["avg_rating"].round(2)
    return trend


def compute_aspect_sentiment_breakdown(results_df: pd.DataFrame) -> pd.DataFrame:
    """Explode extracted aspects and aggregate sentiment counts per aspect via pandas."""
    if results_df.empty or "aspects_list" not in results_df.columns:
        return pd.DataFrame(columns=["aspect", "sentiment", "count"])

    valid = results_df[results_df["sentiment"].isin(ALLOWED_SENTIMENTS)].copy()
    if valid.empty:
        return pd.DataFrame(columns=["aspect", "sentiment", "count"])

    exploded = valid[["review_id", "sentiment", "aspects_list"]].explode("aspects_list")
    exploded = exploded.rename(columns={"aspects_list": "aspect"})
    exploded = exploded[exploded["aspect"].isin(ALLOWED_ASPECTS)]

    if exploded.empty:
        return pd.DataFrame(columns=["aspect", "sentiment", "count"])

    grouped = (
        exploded.groupby(["aspect", "sentiment"], as_index=False)
        .agg(count=("review_id", "count"))
    )

    # Ensure every (aspect, sentiment) combination exists for clean charts
    full_index = pd.MultiIndex.from_product(
        [ALLOWED_ASPECTS, list(ALLOWED_SENTIMENTS)],
        names=["aspect", "sentiment"],
    )
    complete = (
        grouped.set_index(["aspect", "sentiment"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    return complete


def map_rating_to_expected_sentiment(rating: int) -> str:
    """Map numeric star rating (1-5) to expected sentiment polarity."""
    if rating >= 4:
        return "Positive"
    if rating == 3:
        return "Neutral"
    return "Negative"


def compute_rating_sentiment_comparison(
    results_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare AI sentiment labels against star ratings using pandas.

    Returns:
        (enriched_df, crosstab_df, summary_metrics)
    """
    df = results_df.copy()
    df["expected_sentiment"] = df["rating"].apply(map_rating_to_expected_sentiment)

    valid_mask = df["sentiment"].isin(ALLOWED_SENTIMENTS)

    def _classify_alignment(row: pd.Series) -> str:
        ai_sent = row["sentiment"]
        exp_sent = row["expected_sentiment"]
        if ai_sent not in ALLOWED_SENTIMENTS:
            return "Invalid / Error"
        if ai_sent == exp_sent:
            return "Aligned"
        if {ai_sent, exp_sent} == {"Positive", "Negative"}:
            return "Strong Mismatch"
        return "Mild Mismatch"

    df["alignment_status"] = df.apply(_classify_alignment, axis=1)
    df["is_mismatch"] = df["alignment_status"].isin(["Strong Mismatch", "Mild Mismatch"])

    valid_df = df[valid_mask]
    total_valid = int(len(valid_df))
    aligned_count = int((valid_df["alignment_status"] == "Aligned").sum())
    mild_count = int((valid_df["alignment_status"] == "Mild Mismatch").sum())
    strong_count = int((valid_df["alignment_status"] == "Strong Mismatch").sum())

    agreement_rate = round((aligned_count / total_valid) * 100.0, 1) if total_valid else 0.0

    # Crosstab matrix: expected_sentiment (rows) x AI sentiment (columns)
    crosstab = pd.crosstab(
        valid_df["expected_sentiment"],
        valid_df["sentiment"],
    ).reindex(
        index=["Positive", "Neutral", "Negative"],
        columns=["Positive", "Neutral", "Negative"],
        fill_value=0,
    )

    metrics = {
        "total_valid": total_valid,
        "aligned_count": aligned_count,
        "mild_mismatch_count": mild_count,
        "strong_mismatch_count": strong_count,
        "total_mismatch_count": mild_count + strong_count,
        "agreement_rate": agreement_rate,
    }
    return df, crosstab, metrics


def filter_complaints_for_product(
    df: pd.DataFrame,
    product_name: str,
) -> tuple[pd.DataFrame, str]:
    """Filter negative reviews for a selected product using pandas.

    Prefers AI-classified 'Negative' reviews if available; otherwise falls back to rating <= 2.
    """
    product_df = df[df["product"] == product_name].copy()
    if "sentiment" in product_df.columns and product_df["sentiment"].isin(ALLOWED_SENTIMENTS).any():
        neg_df = product_df[product_df["sentiment"] == "Negative"].copy()
        mode = "AI-classified Negative reviews"
        if neg_df.empty:
            neg_df = product_df[product_df["rating"] <= 2].copy()
            mode = "1–2 ★ rated reviews (no AI-Negative reviews found)"
    else:
        neg_df = product_df[product_df["rating"] <= 2].copy()
        mode = "1–2 ★ rated reviews (pre-AI filter)"

    return neg_df.reset_index(drop=True), mode
