"""Customer Review Sentiment Analyzer — Streamlit Dark-Theme Application (AI-03)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_utils import (
    ALLOWED_ASPECTS,
    REQUIRED_COLUMNS,
    attach_rating_mismatch_analysis,
    compute_aspect_sentiment_matrix,
    compute_overview_metrics,
    compute_product_counts,
    compute_rating_distribution,
    compute_sentiment_kpis,
    filter_results_df,
    load_and_validate_csv,
    select_complaint_reviews,
)
from src.groq_analyzer import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    analyze_single_review,
    load_prompt_template,
    resolve_groq_api_key,
    summarize_top_complaints,
)
from src.pii_scrubber import scrub_pii

SAMPLE_CSV_PATH = Path(__file__).resolve().parent / "data" / "product_reviews.csv"

SENTIMENT_COLORS = {
    "Positive": "#10B981",
    "Neutral": "#F59E0B",
    "Negative": "#F43F5E",
}

st.set_page_config(
    page_title="Customer Review Sentiment Analyzer | AI-03",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_dark_theme_css() -> None:
    """Apply cohesive midnight-dark glassmorphic styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 12% 8%, rgba(99, 102, 241, 0.14), transparent 36%),
                        radial-gradient(circle at 88% 12%, rgba(34, 211, 238, 0.10), transparent 32%),
                        #0B0F19;
            color: #F1F5F9;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F1526 0%, #0B0F19 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        .hero-card {
            background: linear-gradient(135deg, rgba(30, 41, 72, 0.85) 0%, rgba(17, 24, 45, 0.92) 100%);
            border: 1px solid rgba(99, 102, 241, 0.35);
            border-radius: 16px;
            padding: 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
        }

        .hero-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #22D3EE;
            background: rgba(34, 211, 238, 0.12);
            border: 1px solid rgba(34, 211, 238, 0.35);
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.6rem;
        }

        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            margin: 0;
            background: linear-gradient(90deg, #F8FAFC 0%, #A5B4FC 55%, #22D3EE 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-sub {
            color: #94A3B8;
            font-size: 0.94rem;
            margin-top: 0.4rem;
            margin-bottom: 0;
        }

        .kpi-card {
            background: rgba(19, 27, 46, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
        }

        .kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.3rem;
        }

        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
        }

        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.25rem;
        }

        .complaint-card {
            background: linear-gradient(145deg, rgba(26, 32, 53, 0.95), rgba(19, 24, 41, 0.95));
            border: 1px solid rgba(244, 63, 94, 0.35);
            border-left: 4px solid #F43F5E;
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
        }

        .complaint-rank {
            font-size: 0.72rem;
            font-weight: 700;
            color: #FDA4AF;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .complaint-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0.35rem 0 0.5rem 0;
        }

        .complaint-body {
            font-size: 0.88rem;
            color: #CBD5E1;
            line-height: 1.5;
            margin-bottom: 0.75rem;
        }

        .pill {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-right: 0.35rem;
            margin-bottom: 0.25rem;
            background: rgba(99, 102, 241, 0.18);
            border: 1px solid rgba(99, 102, 241, 0.4);
            color: #C7D2FE;
        }

        .pill-green {
            background: rgba(16, 185, 129, 0.15);
            border-color: rgba(16, 185, 129, 0.45);
            color: #6EE7B7;
        }

        .pill-amber {
            background: rgba(245, 158, 11, 0.15);
            border-color: rgba(245, 158, 11, 0.45);
            color: #FCD34D;
        }

        .pill-rose {
            background: rgba(244, 63, 94, 0.15);
            border-color: rgba(244, 63, 94, 0.45);
            color: #FDA4AF;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: rgba(19, 27, 46, 0.7);
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.14);
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 0.5rem 1rem;
            color: #94A3B8;
            font-weight: 600;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, #4F46E5, #6366F1) !important;
            color: #FFFFFF !important;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #4F46E5 0%, #06B6D4 100%);
            border: none;
            color: #FFFFFF;
            font-weight: 700;
            border-radius: 10px;
            padding: 0.55rem 1.15rem;
        }

        .stButton > button {
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", accent: str = "#F8FAFC") -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="color:{accent};">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def style_dark_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(19, 27, 46, 0.65)",
        plot_bgcolor="rgba(11, 15, 25, 0.35)",
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=24, r=24, t=44, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.12)", zeroline=False)
    return fig


def run_batch_analysis(
    subset_df: pd.DataFrame,
    api_key: str,
    model: str,
    prompt_filename: str,
) -> pd.DataFrame:
    """Analyze rows one-by-one using Groq API (sending only required fields + scrubbed PII)."""
    progress = st.progress(0.0, text="Initializing Groq sentiment & aspect extraction...")
    total = len(subset_df)
    enriched_rows: List[Dict] = []

    for idx, (_, row) in enumerate(subset_df.iterrows(), start=1):
        res = analyze_single_review(
            review_text=str(row["review_text"]),
            product=str(row["product"]),
            api_key=api_key,
            model=model,
            prompt_filename=prompt_filename,
            max_retries=2,
        )

        # Surface fatal auth error immediately so user isn't stuck waiting through all rows
        if res.sentiment == "ERROR" and "Authentication failed" in res.error_message:
            progress.empty()
            st.error(res.error_message)
            return pd.DataFrame()

        enriched_rows.append(
            {
                "review_id": row["review_id"],
                "product": row["product"],
                "rating": int(row["rating"]),
                "review_date": row["review_date"],
                "review_text": row["review_text"],
                "sentiment": res.sentiment,
                "reason": res.reason if res.reason else res.error_message,
                "aspects": json.dumps(res.aspects),
                "attempts": res.attempts,
                "pii_redactions": res.pii_redactions,
                "rejected_outputs": " | ".join(res.rejected_responses),
            }
        )
        progress.progress(
            idx / total,
            text=f"Analyzed {idx}/{total} reviews with {model} (Strict JSON & PII scrub active)",
        )

    progress.empty()
    result_df = pd.DataFrame(enriched_rows)
    return attach_rating_mismatch_analysis(result_df)


def main() -> None:
    inject_dark_theme_css()

    # Sidebar configuration
    with st.sidebar:
        st.markdown("### ⚙️ Control Center")
        st.caption("Upload customer reviews and configure Groq AI inference.")

        uploaded_file = st.file_uploader(
            "Upload CSV (`product_reviews.csv`)",
            type=["csv"],
            help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
        )
        use_sample = st.checkbox(
            "Use bundled sample dataset (120 rows)",
            value=uploaded_file is None,
            help="Loads data/product_reviews.csv when no custom CSV is uploaded.",
        )

        st.divider()
        st.markdown("### 🔐 Groq API Configuration")
        session_api_key = st.text_input(
            "GROQ_API_KEY (session override)",
            type="password",
            placeholder="gsk_... (optional if set in .env or Secrets)",
            help="Never stored on disk. Reads st.secrets or .env automatically if left blank.",
        )
        active_api_key = resolve_groq_api_key(session_api_key)
        if active_api_key:
            st.success("Groq API Key: Connected", icon="✅")
        else:
            st.warning("Groq API Key not found in `.env`, `st.secrets`, or input.", icon="🔑")

        selected_model = st.selectbox("Groq Model", options=SUPPORTED_MODELS, index=0)
        prompt_choice = st.selectbox(
            "Prompt Version",
            options=["sentiment_aspect_v2.txt", "sentiment_aspect_v1.txt"],
            index=0,
            help="v2 adds explicit sarcasm, mixed-review, and Hinglish guidelines.",
        )

        st.divider()
        st.markdown("### 🛡️ Responsible AI Guardrails")
        st.markdown(
            """
            <span class="pill pill-green">PII Scrubber On</span>
            <span class="pill">Strict 3-Label JSON</span>
            <span class="pill">Pandas-Only Math</span>
            """,
            unsafe_allow_html=True,
        )

    # Header Hero
    key_badge = (
        '<span class="pill pill-green">Groq API Ready</span>'
        if active_api_key
        else '<span class="pill pill-amber">API Key Needed for AI Run</span>'
    )
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-badge">Generative AI · Mini-Project 03 · Streamlit + Groq + Pandas</div>
            <h1 class="hero-title">Customer Review Sentiment Analyzer</h1>
            <p class="hero-sub">
                Classify product reviews, extract aspect-level feedback
                (<code>price</code>, <code>quality</code>, <code>delivery</code>, <code>packaging</code>, <code>service</code>),
                summarize top complaints, and audit rating-vs-sentiment alignment.
                &nbsp;{key_badge}&nbsp;<span class="pill">{selected_model}</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load Dataset
    data_source = uploaded_file if uploaded_file is not None else (SAMPLE_CSV_PATH if use_sample else None)
    if data_source is None:
        st.info(
            "Upload a CSV file in the sidebar or enable **Use bundled sample dataset (120 rows)** to get started."
        )
        st.stop()

    df, errors, warnings = load_and_validate_csv(data_source)
    if errors:
        for err in errors:
            st.error(err, icon="🚨")
        st.stop()

    assert df is not None
    for warn in warnings:
        st.warning(warn, icon="⚠️")

    # Reset cached AI results if dataset signature changes
    dataset_sig = f"{len(df)}-{df['review_id'].iloc[0]}-{df['review_id'].iloc[-1]}"
    if st.session_state.get("dataset_sig") != dataset_sig:
        st.session_state["dataset_sig"] = dataset_sig
        st.session_state.pop("results_df", None)
        st.session_state.pop("complaints_cache", None)

    metrics = compute_overview_metrics(df)

    # Top KPI Strip (Pandas computed)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        render_kpi_card("Total Reviews", f"{metrics['total_reviews']}", f"{metrics['date_min']} → {metrics['date_max']}", "#A5B4FC"),
        unsafe_allow_html=True,
    )
    k2.markdown(
        render_kpi_card("Products Tracked", f"{metrics['unique_products']}", "Distinct catalog items", "#22D3EE"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        render_kpi_card("Average Star Rating", f"{metrics['avg_rating']} ★", f"{metrics['high_rating_pct']}% rated 4–5★", "#10B981"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        render_kpi_card("Low Ratings (1–2★)", f"{metrics['low_rating_count']}", "Priority complaint pool", "#F43F5E"),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Dataset & Pandas EDA",
            "🤖 AI Sentiment & Aspects",
            "🔥 Top 3 Complaints",
            "🛡️ Responsible AI & Audit",
        ]
    )

    # =========================================================================
    # TAB 1: Dataset Preview & Pandas EDA
    # =========================================================================
    with tab1:
        st.subheader("Uploaded Reviews Preview")
        st.dataframe(df, use_container_width=True, height=310)

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### Rating Distribution (Pandas)")
            rating_dist = compute_rating_distribution(df)
            fig_rating = px.bar(
                rating_dist,
                x="rating_label",
                y="count",
                text="percentage",
                color="rating",
                color_continuous_scale=["#F43F5E", "#FB7185", "#F59E0B", "#34D399", "#10B981"],
                labels={"rating_label": "Star Rating", "count": "Review Count"},
            )
            fig_rating.update_traces(
                texttemplate="%{text}%", textposition="outside", showlegend=False
            )
            fig_rating.update_coloraxes(showscale=False)
            st.plotly_chart(style_dark_plotly(fig_rating, 340), use_container_width=True)
            st.dataframe(rating_dist[["rating_label", "count", "percentage"]], use_container_width=True, hide_index=True)

        with col_right:
            st.markdown("#### Review Counts & Avg Rating per Product (Pandas)")
            prod_counts = compute_product_counts(df)
            fig_prod = px.bar(
                prod_counts,
                x="review_count",
                y="product",
                orientation="h",
                color="avg_rating",
                text="avg_rating",
                color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
                labels={"review_count": "Reviews", "product": "", "avg_rating": "Avg ★"},
            )
            fig_prod.update_traces(texttemplate="%{text} ★", textposition="outside")
            fig_prod.update_layout(yaxis=dict(categoryorder="total ascending"))
            st.plotly_chart(style_dark_plotly(fig_prod, 340), use_container_width=True)
            st.dataframe(prod_counts, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 2: AI Sentiment & Aspects (Groq API)
    # =========================================================================
    with tab2:
        st.subheader("Batch Sentiment Classification & Aspect Extraction")

        c_scope, c_limit, c_btn = st.columns([2, 1.5, 1.5])
        with c_scope:
            scope_product = st.selectbox(
                "Product Scope",
                options=["All Products"] + sorted(df["product"].unique().tolist()),
            )
        scoped_df = df if scope_product == "All Products" else df[df["product"] == scope_product].copy()
        with c_limit:
            max_rows = len(scoped_df)
            default_rows = min(25, max_rows)
            row_limit = st.number_input(
                f"Rows to Analyze (max {max_rows})",
                min_value=1,
                max_value=max_rows,
                value=default_rows,
                step=5,
                help="Select a smaller batch for quick testing or set to max for full dataset analysis.",
            )
        with c_btn:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            run_btn = st.button("🚀 Analyze via Groq", type="primary", use_container_width=True)

        if run_btn:
            if not active_api_key:
                st.error(
                    "GROQ_API_KEY is missing. Add it to `.env`, `.streamlit/secrets.toml`, or enter it in the sidebar.",
                    icon="🔑",
                )
            else:
                target_df = scoped_df.head(int(row_limit)).copy()
                analyzed = run_batch_analysis(
                    target_df,
                    api_key=active_api_key,
                    model=selected_model,
                    prompt_filename=prompt_choice,
                )
                if not analyzed.empty:
                    st.session_state["results_df"] = analyzed
                    st.success(f"Completed Groq analysis for {len(analyzed)} review(s)!")

        # Live Single-Review / Edge-Case Tester
        with st.expander("🧪 Single-Review Edge Case Playground (Sarcasm / Mixed / Hinglish / PII)"):
            pg_col1, pg_col2 = st.columns([2, 1])
            with pg_col1:
                sample_test = st.text_area(
                    "Review Text",
                    value="Keyboard ki build quality theek hai par delivery bahut late thi. Contact me at john.doe@example.com.",
                    height=90,
                )
            with pg_col2:
                sample_prod = st.selectbox(
                    "Product Context",
                    options=sorted(df["product"].unique().tolist()),
                    key="playground_prod",
                )
                test_one_btn = st.button("Analyze Single Review", use_container_width=True)

            if test_one_btn:
                if not active_api_key:
                    st.error("Please configure GROQ_API_KEY first.")
                else:
                    scrubbed_preview, pii_cnt, pii_cats = scrub_pii(sample_test)
                    single_res = analyze_single_review(
                        review_text=sample_test,
                        product=sample_prod,
                        api_key=active_api_key,
                        model=selected_model,
                        prompt_filename=prompt_choice,
                    )
                    st.markdown(f"**Scrubbed Text Sent to Groq ({pii_cnt} PII redacted {pii_cats}):** `{scrubbed_preview}`")
                    if single_res.sentiment == "ERROR":
                        st.error(single_res.error_message)
                    else:
                        st.json(
                            {
                                "sentiment": single_res.sentiment,
                                "reason": single_res.reason,
                                "aspects": single_res.aspects,
                                "attempts": single_res.attempts,
                            }
                        )

        results_df = st.session_state.get("results_df")
        if results_df is None or results_df.empty:
            st.info("Click **Analyze via Groq** above to classify reviews, extract aspects, and generate charts.")
        else:
            kpis = compute_sentiment_kpis(results_df)
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.markdown(render_kpi_card("Positive", str(kpis["positive"]), "AI classified", "#10B981"), unsafe_allow_html=True)
            s2.markdown(render_kpi_card("Neutral", str(kpis["neutral"]), "AI classified", "#F59E0B"), unsafe_allow_html=True)
            s3.markdown(render_kpi_card("Negative", str(kpis["negative"]), "AI classified", "#F43F5E"), unsafe_allow_html=True)
            s4.markdown(render_kpi_card("Rejected / Error", str(kpis["errors"]), "Strict JSON rule", "#94A3B8"), unsafe_allow_html=True)
            s5.markdown(
                render_kpi_card("Rating Mismatches", f"{kpis['mismatch_count']}", f"{kpis['mismatch_rate']}% of valid", "#22D3EE"),
                unsafe_allow_html=True,
            )

            st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

            # Aspect-wise Sentiment Bar Chart
            aspect_matrix = compute_aspect_sentiment_matrix(results_df)
            if not aspect_matrix.empty:
                st.markdown("#### Aspect-Wise Sentiment Breakdown")
                fig_aspect = px.bar(
                    aspect_matrix,
                    x="aspect_label",
                    y="count",
                    color="sentiment",
                    barmode="group",
                    color_discrete_map=SENTIMENT_COLORS,
                    category_orders={"sentiment": ["Positive", "Neutral", "Negative"]},
                    labels={"aspect_label": "Product Aspect", "count": "Mentions", "sentiment": "Sentiment"},
                )
                st.plotly_chart(style_dark_plotly(fig_aspect, 370), use_container_width=True)
            else:
                st.warning("No valid aspect mentions found in the analyzed subset.")

            # Pandas-powered Filters
            st.markdown("#### Enriched Results Table")
            f1, f2, f3, f4 = st.columns(4)
            with f1:
                flt_products = st.multiselect("Filter Product", options=sorted(results_df["product"].unique()))
            with f2:
                flt_sentiments = st.multiselect("Filter Sentiment", options=["Positive", "Neutral", "Negative", "ERROR"])
            with f3:
                flt_aspects = st.multiselect("Filter Aspect", options=ALLOWED_ASPECTS)
            with f4:
                flt_align = st.selectbox("Rating Alignment", options=["All", "Mismatches Only", "Aligned Only"])

            filtered_res = filter_results_df(
                results_df,
                products=flt_products,
                sentiments=flt_sentiments,
                aspects=flt_aspects,
                alignment_filter=flt_align,
            )

            display_cols = [
                "review_id",
                "product",
                "rating",
                "review_date",
                "sentiment",
                "aspects",
                "reason",
                "rating_alignment",
                "mismatch_note",
                "pii_redactions",
                "review_text",
            ]
            st.dataframe(filtered_res[display_cols], use_container_width=True, height=380)

            csv_bytes = filtered_res[display_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Analyzed Results (CSV)",
                data=csv_bytes,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv",
                use_container_width=False,
            )

    # =========================================================================
    # TAB 3: Top 3 Complaints per Product
    # =========================================================================
    with tab3:
        st.subheader("Top 3 Customer Complaints Summary (Per Product)")
        st.caption(
            "Filters complaint reviews locally with Pandas and sends ONLY those scrubbed review snippets to Groq—never the full CSV."
        )

        selected_prod = st.selectbox(
            "Select Product for Complaint Analysis",
            options=sorted(df["product"].unique().tolist()),
            key="complaints_prod",
        )

        results_df_opt = st.session_state.get("results_df")
        complaint_slice = select_complaint_reviews(df, selected_prod, results_df=results_df_opt)
        prod_stats = compute_product_counts(df)
        prod_row = prod_stats[prod_stats["product"] == selected_prod].iloc[0]

        p1, p2, p3 = st.columns(3)
        p1.markdown(render_kpi_card("Product Reviews", str(int(prod_row["review_count"])), selected_prod, "#A5B4FC"), unsafe_allow_html=True)
        p2.markdown(render_kpi_card("Average Rating", f"{prod_row['avg_rating']} ★", "Pandas product aggregate", "#22D3EE"), unsafe_allow_html=True)
        p3.markdown(render_kpi_card("Complaint Snippets", str(len(complaint_slice)), "Sent to Groq (scoped)", "#F43F5E"), unsafe_allow_html=True)

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        summarize_btn = st.button("🔍 Summarize Top 3 Complaints", type="primary")

        if summarize_btn:
            if not active_api_key:
                st.error("GROQ_API_KEY is missing. Please provide it in `.env`, `st.secrets`, or the sidebar.")
            else:
                with st.spinner(f"Analyzing {len(complaint_slice)} complaint snippets for {selected_prod}..."):
                    summary_res = summarize_top_complaints(
                        product=selected_prod,
                        complaint_rows=complaint_slice.to_dict(orient="records"),
                        api_key=active_api_key,
                        model=selected_model,
                    )
                if summary_res["error"]:
                    st.error(summary_res["error"])
                else:
                    cache = st.session_state.setdefault("complaints_cache", {})
                    cache[selected_prod] = summary_res

        cached_summary = st.session_state.get("complaints_cache", {}).get(selected_prod)
        if cached_summary and cached_summary.get("complaints"):
            st.caption(
                f"PII redactions performed before API call: {cached_summary.get('total_pii_redacted', 0)}"
            )
            cols = st.columns(len(cached_summary["complaints"]))
            for idx, (col, item) in enumerate(zip(cols, cached_summary["complaints"]), start=1):
                aspect_pills = "".join(f'<span class="pill">{asp}</span>' for asp in item.get("affected_aspects", []))
                col.markdown(
                    f"""
                    <div class="complaint-card">
                        <div class="complaint-rank">Complaint #{idx}</div>
                        <div class="complaint-title">{item.get("title", "")}</div>
                        <div class="complaint-body">{item.get("summary", "")}</div>
                        <div>{aspect_pills}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("Select a product and click **Summarize Top 3 Complaints** to generate actionable insights.")

    # =========================================================================
    # TAB 4: Responsible AI & Rating Mismatch Audit
    # =========================================================================
    with tab4:
        st.subheader("Responsible AI & Critical Rule Compliance")

        r1, r2 = st.columns(2)
        with r1:
            st.markdown("#### 1. PII Stripping Verification")
            st.write(
                "Emails, phone numbers, social handles, and explicit customer name signatures are stripped via `src/pii_scrubber.py` before any text leaves the app."
            )
            sample_pii = st.text_input(
                "Test PII Scrubber Live",
                value="My name is Rahul Verma, please refund! Reach me at rahul.verma99@mail.com or 9876543210.",
            )
            cleaned_demo, cnt_demo, cats_demo = scrub_pii(sample_pii)
            st.code(f"Scrubbed ({cnt_demo} redactions: {cats_demo}):\n{cleaned_demo}", language="text")

        with r2:
            st.markdown("#### 2. Critical AI Rule & Prompt Transparency")
            st.write(
                "Sentiment labels must be exact JSON matches in `{Positive, Neutral, Negative}`. Invalid JSON or out-of-set labels are rejected and re-requested automatically—never fixed by hand."
            )
            with st.expander("View Active Sentiment Prompt"):
                st.code(load_prompt_template(prompt_choice), language="text")
            with st.expander("View Complaints Summary Prompt"):
                st.code(load_prompt_template("complaints_summary_v1.txt"), language="text")

        st.divider()
        st.markdown("#### 3. AI Sentiment vs. Star Rating Mismatch Report (Pandas)")
        results_df_audit = st.session_state.get("results_df")
        if results_df_audit is None or results_df_audit.empty:
            st.info("Run AI Sentiment Analysis in **Tab 2** to populate the rating-vs-sentiment mismatch report.")
        else:
            mismatches = results_df_audit[results_df_audit["rating_alignment"] == "Mismatch"]
            aligned = results_df_audit[results_df_audit["rating_alignment"] == "Aligned"]

            m1, m2, m3 = st.columns(3)
            m1.markdown(render_kpi_card("Aligned Reviews", str(len(aligned)), "Rating band matches AI label", "#10B981"), unsafe_allow_html=True)
            m2.markdown(render_kpi_card("Mismatched Reviews", str(len(mismatches)), "Requires human/analyst review", "#F59E0B"), unsafe_allow_html=True)
            total_pii_run = int(results_df_audit["pii_redactions"].sum())
            m3.markdown(render_kpi_card("Total PII Stripped", str(total_pii_run), "Redacted prior to Groq API", "#22D3EE"), unsafe_allow_html=True)

            if mismatches.empty:
                st.success("Zero rating-vs-sentiment mismatches detected in the analyzed batch.")
            else:
                st.dataframe(
                    mismatches[
                        [
                            "review_id",
                            "product",
                            "rating",
                            "expected_sentiment",
                            "sentiment",
                            "mismatch_note",
                            "reason",
                            "review_text",
                        ]
                    ],
                    use_container_width=True,
                )

            rejected_rows = results_df_audit[results_df_audit["rejected_outputs"].astype(str).str.len() > 0]
            if not rejected_rows.empty:
                st.markdown("#### Rejected & Retried LLM Outputs Log")
                st.dataframe(
                    rejected_rows[["review_id", "attempts", "sentiment", "rejected_outputs"]],
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
