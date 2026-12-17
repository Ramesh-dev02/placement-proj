"""Customer Review Sentiment Analyzer — Streamlit App (Mini-Project AI-03)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_handler import (
    ALLOWED_ASPECTS,
    ALLOWED_SENTIMENTS,
    compute_aspect_sentiment_breakdown,
    compute_date_trend,
    compute_kpis,
    compute_product_summary,
    compute_rating_distribution,
    compute_rating_sentiment_comparison,
    filter_complaints_for_product,
    load_and_validate_csv,
)
from src.groq_analyzer import (
    AVAILABLE_MODELS,
    PROMPT_VERSIONS,
    PROMPTS_DIR,
    analyze_single_review,
    create_groq_client,
    get_groq_api_key,
    load_prompt_template,
    summarize_top_complaints,
)
from src.pii_scrubber import scrub_dataframe_reviews, scrub_pii
from src.ui_styles import (
    ASPECT_COLORS,
    CUSTOM_CSS,
    SENTIMENT_COLORS,
    STAR_COLORS,
    render_complaint_card,
    render_kpi_card,
)

SAMPLE_CSV_PATH = Path(__file__).resolve().parent / "data" / "product_reviews.csv"

st.set_page_config(
    page_title="Customer Review Sentiment Analyzer | AI-03",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
for key, default in {
    "use_sample_data": False,
    "analysis_results_df": None,
    "analysis_telemetry": None,
    "complaints_cache": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">Generative AI · Mini-Project 03 · Groq + Pandas</div>
        <div class="hero-title">💬 Customer Review Sentiment &amp; Aspect Studio</div>
        <p class="hero-subtitle">
            Upload customer reviews to uncover <b>Positive / Neutral / Negative</b> sentiment, extract product aspects
            (<i>price, quality, delivery, packaging, service</i>), detect star-rating mismatches, and summarize top product complaints.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎛️ Control Studio")

    # API Key Resolution (st.secrets -> .env -> optional session-only input)
    detected_key, key_source = get_groq_api_key()
    session_key_input = ""
    if detected_key:
        st.success(f"🔑 Groq API Key active (`{key_source}`)")
    else:
        st.warning("🔑 `GROQ_API_KEY` not found in `st.secrets` or `.env`.")
        session_key_input = st.text_input(
            "Enter Groq API Key (session-only, never saved)",
            type="password",
            placeholder="gsk_...",
            help="Stored only in memory for this session. For deployment, set GROQ_API_KEY in st.secrets or .env.",
        )

    api_key, key_source = get_groq_api_key(session_override=session_key_input)

    st.markdown("---")
    st.markdown("### 🤖 Groq Model & Prompt")
    selected_model = st.selectbox(
        "Groq Production Model",
        options=AVAILABLE_MODELS,
        index=0,
        help="Calls go exclusively through the official Groq API.",
    )
    selected_prompt_label = st.selectbox(
        "Prompt Version",
        options=list(PROMPT_VERSIONS.keys()),
        index=0,
    )
    selected_prompt_file = PROMPT_VERSIONS[selected_prompt_label]

    max_retries = st.slider(
        "Reject & Re-request Max Retries",
        min_value=2,
        max_value=5,
        value=3,
        help="Critical AI Rule: invalid labels or unparseable JSON are rejected and re-requested automatically.",
    )

    st.markdown("---")
    st.markdown("### 🛡️ Responsible AI Guardrails")
    st.info(
        "**Zero-PII Policy:** Emails, phone numbers, @handles, and detected customer names "
        "are automatically stripped before any review text is sent to Groq.\n\n"
        "⚠️ *Do not upload real personal or confidential customer data.*"
    )

# ---------------------------------------------------------------------------
# Dataset Upload & Sample Loader
# ---------------------------------------------------------------------------
upload_col, sample_col = st.columns([3, 1.2], vertical_alignment="bottom")

with upload_col:
    uploaded_file = st.file_uploader(
        "📂 Upload Customer Reviews CSV (`product_reviews.csv`)",
        type=["csv"],
        help="Required columns: review_id, product, rating (1–5), review_text, review_date (YYYY-MM-DD).",
    )

with sample_col:
    if st.button("✨ Load Sample Dataset (120 rows)", use_container_width=True, type="secondary"):
        st.session_state["use_sample_data"] = True
        st.session_state["analysis_results_df"] = None
        st.session_state["complaints_cache"] = {}

# Decide active CSV source
csv_source = None
source_label = ""
if uploaded_file is not None:
    csv_source = uploaded_file
    source_label = f"Uploaded file: `{uploaded_file.name}`"
    st.session_state["use_sample_data"] = False
elif st.session_state["use_sample_data"] and SAMPLE_CSV_PATH.exists():
    csv_source = SAMPLE_CSV_PATH
    source_label = "Sample dataset: `data/product_reviews.csv`"

if csv_source is None:
    st.markdown(
        """
        <div class="section-card" style="text-align:center; padding: 2.4rem 1.5rem; border-top: 5px solid #6366F1;">
            <h3 style="margin-top:0; color:#1E293B;">🚀 Ready to Analyze Customer Feedback</h3>
            <p style="color:#475569; max-width:640px; margin:0.5rem auto 1rem auto;">
                Upload your <code>product_reviews.csv</code> file above or click
                <b>Load Sample Dataset (120 rows)</b> to explore interactive Pandas analytics,
                Groq sentiment &amp; aspect extraction, and Responsible AI mismatch checks.
            </p>
            <p style="color:#64748B; font-size:0.86rem; margin:0;">
                Required columns: <code>review_id</code> · <code>product</code> · <code>rating</code> (1–5) · <code>review_text</code> · <code>review_date</code>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# Validate CSV strictly
df_raw, load_errors, load_warnings = load_and_validate_csv(csv_source)

if load_errors:
    for err in load_errors:
        st.error(f"❌ **CSV Validation Error:** {err}")
    st.stop()

assert df_raw is not None

st.caption(f"✅ Loaded **{len(df_raw):,}** valid reviews from {source_label}")
for warn in load_warnings:
    st.warning(f"⚠️ {warn}")

# ---------------------------------------------------------------------------
# Sidebar Pandas Filters (applied dynamically)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🔍 Pandas Data Filters")
    all_products = sorted(df_raw["product"].unique().tolist())
    selected_products = st.multiselect(
        "Filter by Product",
        options=all_products,
        default=all_products,
    )
    rating_range = st.slider("Filter by Star Rating", 1, 5, (1, 5))

filtered_df = df_raw[
    (df_raw["product"].isin(selected_products))
    & (df_raw["rating"] >= rating_range[0])
    & (df_raw["rating"] <= rating_range[1])
].copy()

if filtered_df.empty:
    st.warning("⚠️ No reviews match your current sidebar filters. Adjust product or rating filters.")
    st.stop()

# ---------------------------------------------------------------------------
# Top KPI Strip (100% Pandas)
# ---------------------------------------------------------------------------
kpis = compute_kpis(filtered_df)
kpi_cols = st.columns(5)
with kpi_cols[0]:
    st.markdown(
        render_kpi_card(
            "Total Reviews",
            f"{kpis['total_reviews']:,}",
            f"{kpis['date_min']} → {kpis['date_max']}",
            "#6366F1",
        ),
        unsafe_allow_html=True,
    )
with kpi_cols[1]:
    st.markdown(
        render_kpi_card(
            "Average Rating",
            f"{kpis['avg_rating']:.2f} ★",
            "Computed via Pandas",
            "#F59E0B",
        ),
        unsafe_allow_html=True,
    )
with kpi_cols[2]:
    st.markdown(
        render_kpi_card(
            "Products Covered",
            f"{kpis['unique_products']}",
            "Distinct SKUs in filter",
            "#0EA5E9",
        ),
        unsafe_allow_html=True,
    )
with kpi_cols[3]:
    st.markdown(
        render_kpi_card(
            "4–5 ★ Positive Share",
            f"{kpis['high_rating_pct']}%",
            "High-satisfaction ratings",
            "#10B981",
        ),
        unsafe_allow_html=True,
    )
with kpi_cols[4]:
    st.markdown(
        render_kpi_card(
            "1–2 ★ Low-Rating Share",
            f"{kpis['low_rating_pct']}%",
            "Potential complaint pool",
            "#F43F5E",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main Interactive Tabs
# ---------------------------------------------------------------------------
tab_data, tab_ai, tab_complaints, tab_rai, tab_prompts = st.tabs(
    [
        "📊 Dataset & Pandas Analytics",
        "🤖 AI Sentiment & Aspect Studio",
        "🔥 Top 3 Complaints",
        "🛡️ Responsible AI & Mismatches",
        "🧪 Prompt Lab & Specs",
    ]
)

# ===========================================================================
# TAB 1: Dataset Preview & Pandas Charts
# ===========================================================================
with tab_data:
    st.markdown("### 📋 Dataset Preview (`st.dataframe`)")
    preview_cols = ["review_id", "product", "rating", "review_text", "review_date"]
    st.dataframe(
        filtered_df[preview_cols],
        use_container_width=True,
        height=300,
        column_config={
            "review_id": st.column_config.TextColumn("Review ID", width="small"),
            "product": st.column_config.TextColumn("Product", width="medium"),
            "rating": st.column_config.NumberColumn("Rating ★", format="%d ★", width="small"),
            "review_text": st.column_config.TextColumn("Review Text", width="large"),
            "review_date": st.column_config.TextColumn("Date", width="small"),
        },
    )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("### ⭐ Rating Distribution (Pandas)")
        rating_dist = compute_rating_distribution(filtered_df)
        fig_rating = px.bar(
            rating_dist,
            x="star_label",
            y="count",
            text=rating_dist.apply(lambda r: f"{int(r['count'])} ({r['percentage']}%)", axis=1),
            color="star_label",
            color_discrete_sequence=STAR_COLORS,
            labels={"star_label": "Star Rating", "count": "Review Count"},
        )
        fig_rating.update_traces(textposition="outside", showlegend=False)
        fig_rating.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=20, b=20, l=10, r=10),
            yaxis=dict(gridcolor="#E2E8F0"),
            height=360,
        )
        st.plotly_chart(fig_rating, use_container_width=True)

    with chart_col2:
        st.markdown("### 📦 Review Counts & Avg Rating per Product")
        prod_summary = compute_product_summary(filtered_df)
        fig_prod = px.bar(
            prod_summary.sort_values("review_count", ascending=True),
            x="review_count",
            y="product",
            orientation="h",
            text=prod_summary.sort_values("review_count", ascending=True).apply(
                lambda r: f"{int(r['review_count'])} reviews · {r['avg_rating']}★", axis=1
            ),
            color="avg_rating",
            color_continuous_scale=["#F43F5E", "#F59E0B", "#10B981"],
            range_color=[1, 5],
            labels={"review_count": "Review Count", "product": "", "avg_rating": "Avg ★"},
        )
        fig_prod.update_traces(textposition="outside")
        fig_prod.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=20, b=20, l=10, r=60),
            xaxis=dict(gridcolor="#E2E8F0", range=[0, prod_summary["review_count"].max() * 1.35]),
            height=360,
        )
        st.plotly_chart(fig_prod, use_container_width=True)

    st.markdown("### 📈 Weekly Review Volume & Average Rating Trend")
    trend_df = compute_date_trend(filtered_df)
    if not trend_df.empty:
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Bar(
                x=trend_df["period"],
                y=trend_df["review_count"],
                name="Weekly Reviews",
                marker_color="#818CF8",
                opacity=0.85,
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=trend_df["period"],
                y=trend_df["avg_rating"],
                name="Avg Rating (★)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color="#EC4899", width=3),
                marker=dict(size=8, color="#F59E0B"),
            )
        )
        fig_trend.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(title="Review Count", gridcolor="#E2E8F0"),
            yaxis2=dict(title="Avg Rating (1–5)", overlaying="y", side="right", range=[1, 5.2]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=30, b=20, l=10, r=10),
            height=310,
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with st.expander("📋 Product Summary Table (Pandas Aggregation)"):
        st.dataframe(prod_summary, use_container_width=True)


# ===========================================================================
# TAB 2: AI Sentiment & Aspect Studio (Groq API)
# ===========================================================================
with tab_ai:
    st.markdown("### 🤖 Groq AI Sentiment & Aspect Extraction")

    # Scrub PII preview before any API call
    scrubbed_preview_df, pii_totals = scrub_dataframe_reviews(filtered_df)

    guard_col1, guard_col2 = st.columns([2, 1])
    with guard_col1:
        st.info(
            f"🛡️ **Privacy Pre-Check:** Only sanitized `review_text` is sent to Groq (one review per request; "
            f"never the whole CSV or star ratings). Detected **{pii_totals['total']}** PII item(s) across "
            f"**{pii_totals['rows_redacted']}** row(s) that will be masked automatically."
        )
    with guard_col2:
        max_rows_to_analyze = st.number_input(
            "Rows to Analyze",
            min_value=1,
            max_value=len(filtered_df),
            value=min(25, len(filtered_df)),
            step=5,
            help="Analyze a quick sample (e.g. 25) or set to full row count (e.g. 120) to process all filtered rows.",
        )

    run_btn = st.button(
        f"🚀 Run Groq Sentiment & Aspect Analysis ({max_rows_to_analyze} reviews)",
        type="primary",
        use_container_width=True,
    )

    if run_btn:
        if not api_key:
            st.error(
                "❌ **Missing `GROQ_API_KEY`:** Please set `GROQ_API_KEY` in `.env`, `.streamlit/secrets.toml`, "
                "or enter it in the sidebar to run Groq AI analysis."
            )
        else:
            client = create_groq_client(api_key)
            target_df = scrubbed_preview_df.head(int(max_rows_to_analyze)).copy()

            progress_bar = st.progress(0, text="Starting Groq AI analysis...")
            status_slot = st.empty()

            sentiments: list[str] = []
            reasons: list[str] = []
            aspects_lists: list[list[str]] = []
            aspects_str_list: list[str] = []
            attempts_list: list[int] = []
            re_requested_list: list[bool] = []
            error_list: list[str] = []

            passed_first = 0
            re_requested_fixed = 0
            failed_count = 0
            fatal_api_error: str | None = None

            total_n = len(target_df)
            for idx_pos, (_, row) in enumerate(target_df.iterrows(), start=1):
                status_slot.caption(
                    f"Analyzing `{row['review_id']}` ({idx_pos}/{total_n}) using `{selected_model}` · `{selected_prompt_file}`..."
                )
                res = analyze_single_review(
                    client=client,
                    review_text=row["sanitized_text"],
                    model=selected_model,
                    prompt_filename=selected_prompt_file,
                    max_retries=max_retries,
                )

                if res.error and "Invalid Groq API key" in res.error:
                    fatal_api_error = res.error
                    break

                if res.error:
                    failed_count += 1
                    sentiments.append("Error")
                    reasons.append(res.error)
                    aspects_lists.append([])
                    aspects_str_list.append("")
                else:
                    if res.re_requested:
                        re_requested_fixed += 1
                    else:
                        passed_first += 1
                    sentiments.append(res.sentiment or "Error")
                    reasons.append(res.reason)
                    aspects_lists.append(res.aspects)
                    aspects_str_list.append(", ".join(res.aspects) if res.aspects else "none")

                attempts_list.append(res.attempts)
                re_requested_list.append(res.re_requested)
                error_list.append(res.error or "")

                progress_bar.progress(
                    idx_pos / total_n,
                    text=f"Processed {idx_pos}/{total_n} reviews · 1st-try valid: {passed_first} · Re-requested: {re_requested_fixed}",
                )

            if fatal_api_error:
                progress_bar.empty()
                st.error(f"❌ {fatal_api_error}")
            else:
                target_df["sentiment"] = sentiments
                target_df["aspects_list"] = aspects_lists
                target_df["aspects"] = aspects_str_list
                target_df["reason"] = reasons
                target_df["attempts"] = attempts_list
                target_df["re_requested"] = re_requested_list
                target_df["api_error"] = error_list

                enriched_df, crosstab_df, alignment_metrics = compute_rating_sentiment_comparison(target_df)
                st.session_state["analysis_results_df"] = enriched_df
                st.session_state["analysis_telemetry"] = {
                    "total": total_n,
                    "passed_first": passed_first,
                    "re_requested_fixed": re_requested_fixed,
                    "failed": failed_count,
                    "model": selected_model,
                    "prompt": selected_prompt_file,
                    "crosstab": crosstab_df,
                    "alignment_metrics": alignment_metrics,
                }
                status_slot.empty()
                st.success(
                    f"✅ Completed analysis for **{total_n}** reviews! "
                    f"(1st-try valid JSON: **{passed_first}**, Re-requested & fixed: **{re_requested_fixed}**, Failed: **{failed_count}**)"
                )

    # Display Results if available
    results_df = st.session_state.get("analysis_results_df")
    telemetry = st.session_state.get("analysis_telemetry")

    if results_df is not None and telemetry is not None:
        valid_res = results_df[results_df["sentiment"].isin(ALLOWED_SENTIMENTS)]

        # Sentiment KPI Strip (computed with pandas)
        pos_count = int((valid_res["sentiment"] == "Positive").sum())
        neu_count = int((valid_res["sentiment"] == "Neutral").sum())
        neg_count = int((valid_res["sentiment"] == "Negative").sum())
        valid_total = max(len(valid_res), 1)

        s_cols = st.columns(4)
        with s_cols[0]:
            st.markdown(
                render_kpi_card(
                    "Positive Reviews",
                    f"{pos_count} ({pos_count / valid_total * 100:.1f}%)",
                    "AI Classified Positive",
                    "#10B981",
                ),
                unsafe_allow_html=True,
            )
        with s_cols[1]:
            st.markdown(
                render_kpi_card(
                    "Neutral Reviews",
                    f"{neu_count} ({neu_count / valid_total * 100:.1f}%)",
                    "AI Classified Neutral",
                    "#F59E0B",
                ),
                unsafe_allow_html=True,
            )
        with s_cols[2]:
            st.markdown(
                render_kpi_card(
                    "Negative Reviews",
                    f"{neg_count} ({neg_count / valid_total * 100:.1f}%)",
                    "AI Classified Negative",
                    "#F43F5E",
                ),
                unsafe_allow_html=True,
            )
        with s_cols[3]:
            st.markdown(
                render_kpi_card(
                    "Strict JSON Compliance",
                    f"{telemetry['passed_first'] + telemetry['re_requested_fixed']}/{telemetry['total']}",
                    f"Re-requested: {telemetry['re_requested_fixed']} · Failed: {telemetry['failed']}",
                    "#8B5CF6",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

        # Aspect-wise Sentiment Bar Chart + Overall Sentiment Donut
        viz_col1, viz_col2 = st.columns([1.6, 1])

        with viz_col1:
            st.markdown("### 📊 Aspect-Wise Sentiment Breakdown")
            aspect_df = compute_aspect_sentiment_breakdown(results_df)
            if not aspect_df.empty and aspect_df["count"].sum() > 0:
                aspect_df["aspect_title"] = aspect_df["aspect"].str.title()
                fig_aspect = px.bar(
                    aspect_df,
                    x="aspect_title",
                    y="count",
                    color="sentiment",
                    barmode="group",
                    text="count",
                    color_discrete_map=SENTIMENT_COLORS,
                    category_orders={
                        "aspect_title": [a.title() for a in ALLOWED_ASPECTS],
                        "sentiment": ["Positive", "Neutral", "Negative"],
                    },
                    labels={"aspect_title": "Product Aspect", "count": "Mentions", "sentiment": "Sentiment"},
                )
                fig_aspect.update_traces(textposition="outside")
                fig_aspect.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    yaxis=dict(gridcolor="#E2E8F0"),
                    margin=dict(t=35, b=20, l=10, r=10),
                    height=370,
                )
                st.plotly_chart(fig_aspect, use_container_width=True)
            else:
                st.info("No aspect mentions were extracted in the analyzed subset.")

        with viz_col2:
            st.markdown("### 🎯 Overall Sentiment Mix")
            sent_counts = (
                valid_res["sentiment"]
                .value_counts()
                .reindex(list(ALLOWED_SENTIMENTS), fill_value=0)
                .reset_index()
            )
            sent_counts.columns = ["sentiment", "count"]
            fig_donut = px.pie(
                sent_counts,
                names="sentiment",
                values="count",
                hole=0.52,
                color="sentiment",
                color_discrete_map=SENTIMENT_COLORS,
            )
            fig_donut.update_traces(textinfo="percent+label", textfont_size=13)
            fig_donut.update_layout(
                showlegend=False,
                margin=dict(t=30, b=20, l=10, r=10),
                height=370,
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        # Results Table & CSV Download
        st.markdown("### 📑 Enriched Results Table & Export")
        display_cols = [
            "review_id",
            "product",
            "rating",
            "review_text",
            "sentiment",
            "aspects",
            "reason",
            "alignment_status",
            "review_date",
        ]
        st.dataframe(results_df[display_cols], use_container_width=True, height=340)

        export_df = results_df[display_cols + ["pii_redacted", "attempts", "re_requested"]].copy()
        csv_bytes = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Analyzed Results CSV",
            data=csv_bytes,
            file_name="sentiment_analysis_results.csv",
            mime="text/csv",
            type="primary",
        )
    else:
        st.info(
            "👆 Click **Run Groq Sentiment & Aspect Analysis** above to classify reviews, "
            "extract product aspects, and generate the interactive Aspect-Wise Sentiment Chart."
        )


# ===========================================================================
# TAB 3: Top 3 Complaints Summarizer
# ===========================================================================
with tab_complaints:
    st.markdown("### 🔥 Top 3 Complaints Summarizer (Selected Product)")
    st.caption(
        "Pandas filters negative reviews for the chosen product first, and only those sanitized review texts are sent to Groq API."
    )

    source_for_complaints = (
        st.session_state["analysis_results_df"]
        if st.session_state["analysis_results_df"] is not None
        else filtered_df
    )

    selected_product_comp = st.selectbox(
        "Select Product to Investigate",
        options=sorted(source_for_complaints["product"].unique().tolist()),
    )

    neg_reviews_df, filter_mode = filter_complaints_for_product(
        source_for_complaints,
        selected_product_comp,
    )

    st.info(
        f"📌 Found **{len(neg_reviews_df)}** negative review(s) for **{selected_product_comp}** "
        f"(Filter: *{filter_mode}*)."
    )

    if not neg_reviews_df.empty:
        with st.expander(f"Preview {len(neg_reviews_df)} filtered complaint text(s)"):
            st.dataframe(
                neg_reviews_df[["review_id", "rating", "review_text", "review_date"]],
                use_container_width=True,
            )

    if st.button("🧠 Summarize Top 3 Complaints with Groq AI", type="primary"):
        if not api_key:
            st.error("❌ Missing `GROQ_API_KEY`. Configure it in `.env`, `st.secrets`, or sidebar.")
        elif neg_reviews_df.empty:
            st.warning(f"No negative reviews found for **{selected_product_comp}**.")
        else:
            with st.spinner(f"Summarizing top complaints for {selected_product_comp}..."):
                client = create_groq_client(api_key)
                sanitized_complaints = [
                    scrub_pii(txt)[0] for txt in neg_reviews_df["review_text"].astype(str).tolist()
                ]
                comp_res = summarize_top_complaints(
                    client=client,
                    product_name=selected_product_comp,
                    complaint_texts=sanitized_complaints,
                    model=selected_model,
                    max_retries=max_retries,
                )
            if comp_res.error:
                st.error(f"❌ {comp_res.error}")
            else:
                st.session_state["complaints_cache"][selected_product_comp] = comp_res.complaints

    cached_complaints = st.session_state["complaints_cache"].get(selected_product_comp)
    if cached_complaints:
        st.markdown(f"#### 🚨 Top Complaints for **{selected_product_comp}**")
        for item in cached_complaints:
            st.markdown(
                render_complaint_card(
                    rank=item["rank"],
                    title=item["title"],
                    summary=item["summary"],
                    aspect=item["aspect"],
                    severity=item["severity"],
                ),
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 4: Responsible AI & Mismatch Inspector
# ===========================================================================
with tab_rai:
    st.markdown("### 🛡️ Responsible AI & Rating-vs-Sentiment Audit")

    results_df = st.session_state.get("analysis_results_df")
    telemetry = st.session_state.get("analysis_telemetry")

    if results_df is not None and telemetry is not None:
        m = telemetry["alignment_metrics"]
        m_cols = st.columns(4)
        with m_cols[0]:
            st.markdown(
                render_kpi_card("Agreement Rate", f"{m['agreement_rate']}%", "AI matches star rating", "#10B981"),
                unsafe_allow_html=True,
            )
        with m_cols[1]:
            st.markdown(
                render_kpi_card("Aligned Reviews", f"{m['aligned_count']}", "Exact polarity match", "#0EA5E9"),
                unsafe_allow_html=True,
            )
        with m_cols[2]:
            st.markdown(
                render_kpi_card("Mild Mismatches", f"{m['mild_mismatch_count']}", "Neutral vs Pos/Neg", "#F59E0B"),
                unsafe_allow_html=True,
            )
        with m_cols[3]:
            st.markdown(
                render_kpi_card("Strong Mismatches", f"{m['strong_mismatch_count']}", "4–5★ Neg or 1–2★ Pos", "#F43F5E"),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

        mat_col, exp_col = st.columns([1, 1.3])
        with mat_col:
            st.markdown("#### 🔀 Rating vs AI Sentiment Matrix")
            ct = telemetry["crosstab"]
            fig_heat = px.imshow(
                ct,
                text_auto=True,
                color_continuous_scale=["#EEF2FF", "#A855F7", "#EC4899"],
                labels=dict(x="AI Sentiment", y="Expected from Star Rating", color="Reviews"),
            )
            fig_heat.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=340)
            st.plotly_chart(fig_heat, use_container_width=True)

        with exp_col:
            st.markdown("#### 🔍 Mismatched Reviews Explorer")
            mismatches = results_df[results_df["is_mismatch"]].copy()
            if mismatches.empty:
                st.success("🎉 Zero mismatches found! Every AI label matched its star-rating polarity.")
            else:
                st.caption(
                    "Mismatches often reveal **accidental star clicks**, **sarcastic 5-star reviews**, "
                    "**mixed pros/cons**, or **nuanced Hinglish feedback**."
                )
                st.dataframe(
                    mismatches[
                        ["review_id", "product", "rating", "expected_sentiment", "sentiment", "alignment_status", "reason", "review_text"]
                    ],
                    use_container_width=True,
                    height=300,
                )
    else:
        st.info("Run **AI Sentiment & Aspect Analysis** in Tab 2 to populate Rating-vs-Sentiment mismatch telemetry.")

    st.markdown("---")
    st.markdown("#### 🧹 PII Scrubber Audit Log (Pre-API Sanitization)")
    scrubbed_all, pii_summary_all = scrub_dataframe_reviews(filtered_df)
    redacted_rows = scrubbed_all[scrubbed_all["pii_redacted"]]
    if redacted_rows.empty:
        st.success("✅ No emails, phone numbers, handles, or customer names detected in the current filter.")
    else:
        st.warning(
            f"Masked **{pii_summary_all['total']}** PII token(s) across **{pii_summary_all['rows_redacted']}** review(s) "
            f"(Emails: {pii_summary_all['emails']}, Phones: {pii_summary_all['phones']}, "
            f"Handles: {pii_summary_all['handles']}, Names: {pii_summary_all['names']})."
        )
        st.dataframe(
            redacted_rows[["review_id", "pii_summary", "review_text", "sanitized_text"]],
            use_container_width=True,
        )


# ===========================================================================
# TAB 5: Prompt Lab & Technical Specs
# ===========================================================================
with tab_prompts:
    st.markdown("### 🧪 Prompt Templates (`prompts/`)")
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.markdown("#### `prompts/sentiment_aspect_v2.txt` (Production)")
        st.code(load_prompt_template("sentiment_aspect_v2.txt"), language="text")
    with p_col2:
        st.markdown("#### `prompts/sentiment_aspect_v1.txt` (Baseline)")
        st.code(load_prompt_template("sentiment_aspect_v1.txt"), language="text")

    st.markdown("#### `prompts/top_complaints.txt`")
    st.code(load_prompt_template("top_complaints.txt"), language="text")

    st.markdown("### ✅ Assignment AI & Technical Rule Checklist")
    st.markdown(
        """
        - **Critical AI Rule:** Output must be valid JSON with `sentiment` strictly in `{"Positive", "Neutral", "Negative"}`. Any invalid label or unparseable JSON is rejected and re-requested automatically—never hand-fixed.
        - **Pure Pandas Math:** All KPIs, rating distributions, product aggregates, aspect breakdowns, and rating mismatch matrices are computed strictly with `pandas`.
        - **Minimal Prompt Scope:** Review prompts receive only one sanitized `review_text` at a time (never ratings, dates, or the whole CSV). Complaint summaries receive only filtered negative texts for the single chosen product.
        - **Secrets Hygiene:** `GROQ_API_KEY` is read from `st.secrets` or `.env` and never hardcoded or committed.
        """
    )
