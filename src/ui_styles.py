"""Vibrant, colorful UI styling helpers, KPI cards, badges, and Plotly palette."""

from __future__ import annotations

SENTIMENT_COLORS: dict[str, str] = {
    "Positive": "#10B981",  # Emerald
    "Neutral": "#F59E0B",   # Amber
    "Negative": "#F43F5E",  # Coral Rose
}

ASPECT_COLORS: dict[str, str] = {
    "price": "#8B5CF6",     # Violet
    "quality": "#0EA5E9",   # Sky Blue
    "delivery": "#F97316",  # Tangerine
    "packaging": "#EC4899", # Hot Pink
    "service": "#14B8A6",   # Teal
}

STAR_COLORS: list[str] = [
    "#F43F5E",  # 1 star - Rose
    "#FB923C",  # 2 stars - Orange
    "#FBBF24",  # 3 stars - Amber
    "#34D399",  # 4 stars - Mint
    "#10B981",  # 5 stars - Emerald
]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Vibrant studio background */
.stApp {
    background: linear-gradient(180deg, #F5F7FF 0%, #FFF7FB 50%, #F8FAFC 100%);
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #4F46E5 0%, #9333EA 45%, #EC4899 80%, #F59E0B 100%);
    padding: 1.8rem 2.2rem;
    border-radius: 20px;
    color: #FFFFFF;
    box-shadow: 0 14px 35px rgba(79, 70, 229, 0.22);
    margin-bottom: 1.4rem;
    position: relative;
    overflow: hidden;
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.2);
    backdrop-filter: blur(8px);
    padding: 0.28rem 0.8rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
    border: 1px solid rgba(255,255,255,0.35);
}
.hero-title {
    font-size: 2.05rem;
    font-weight: 800;
    margin: 0.1rem 0 0.4rem 0;
    line-height: 1.15;
    color: #FFFFFF;
}
.hero-subtitle {
    font-size: 0.98rem;
    opacity: 0.95;
    margin: 0;
    max-width: 780px;
    color: #F8FAFC;
}

/* Colorful KPI Cards */
.kpi-card {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 1.05rem 1.2rem;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
    border: 1px solid rgba(226, 232, 240, 0.9);
    border-top: 5px solid var(--accent, #6366F1);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 26px rgba(15, 23, 42, 0.1);
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 0.3rem;
}
.kpi-value {
    font-size: 1.7rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
}
.kpi-sub {
    font-size: 0.8rem;
    color: #475569;
    margin-top: 0.25rem;
}

/* Section Headers */
.section-card {
    background: #FFFFFF;
    border-radius: 18px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 6px 22px rgba(15, 23, 42, 0.05);
    border: 1px solid #E2E8F0;
    margin-bottom: 1rem;
}

/* Complaint Cards */
.complaint-card {
    background: #FFFFFF;
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    border-left: 6px solid var(--sev-color, #F43F5E);
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
    border-top: 1px solid #F1F5F9;
    border-right: 1px solid #F1F5F9;
    border-bottom: 1px solid #F1F5F9;
    margin-bottom: 0.9rem;
}
.complaint-rank {
    display: inline-block;
    background: linear-gradient(135deg, #F43F5E, #EC4899);
    color: #FFFFFF;
    font-weight: 800;
    font-size: 0.76rem;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    margin-right: 0.5rem;
}
.pill-badge {
    display: inline-block;
    padding: 0.18rem 0.62rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    margin-right: 0.35rem;
}

/* Tabs styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(255, 255, 255, 0.85);
    padding: 0.45rem;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.55rem 1.05rem;
    font-weight: 700;
    color: #475569;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6366F1, #EC4899) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.28);
}

/* Sidebar polish */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #EEF2FF 0%, #FDF2F8 100%);
    border-right: 1px solid #E2E8F0;
}

/* Primary Buttons */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4F46E5 0%, #EC4899 100%);
    border: none;
    border-radius: 12px;
    font-weight: 700;
    color: #FFFFFF;
    box-shadow: 0 6px 18px rgba(79, 70, 229, 0.25);
}
.stButton > button[kind="primary"]:hover {
    filter: brightness(1.06);
}
</style>
"""


def render_kpi_card(label: str, value: str, subtext: str, accent_hex: str) -> str:
    """Return HTML markup for a vibrant KPI card."""
    return (
        f'<div class="kpi-card" style="--accent: {accent_hex};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{subtext}</div>'
        f"</div>"
    )


def render_complaint_card(
    rank: int,
    title: str,
    summary: str,
    aspect: str,
    severity: str,
) -> str:
    """Return HTML markup for a color-coded Top-3 Complaint card."""
    sev_colors = {
        "High": ("#F43F5E", "#FFE4E6", "#9F1239"),
        "Medium": ("#F59E0B", "#FEF3C7", "#92400E"),
        "Low": ("#0EA5E9", "#E0F2FE", "#075985"),
    }
    border_col, bg_col, text_col = sev_colors.get(severity, ("#6366F1", "#EEF2FF", "#3730A3"))
    aspect_col = ASPECT_COLORS.get(aspect, "#64748B")

    return f"""
    <div class="complaint-card" style="--sev-color: {border_col};">
        <div style="margin-bottom: 0.45rem;">
            <span class="complaint-rank">#{rank}</span>
            <span class="pill-badge" style="background:{bg_col}; color:{text_col};">
                {severity} Severity
            </span>
            <span class="pill-badge" style="background:{aspect_col}1A; color:{aspect_col}; border: 1px solid {aspect_col}40;">
                Aspect: {aspect.title()}
            </span>
        </div>
        <div style="font-size: 1.08rem; font-weight: 800; color: #0F172A; margin-bottom: 0.3rem;">
            {title}
        </div>
        <div style="font-size: 0.94rem; color: #334155; line-height: 1.5;">
            {summary}
        </div>
    </div>
    """
