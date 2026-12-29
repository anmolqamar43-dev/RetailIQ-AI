"""AI-Powered Retail Business Intelligence & Multi-Agent System.

Main Streamlit application featuring 6 enterprise SaaS pages:
1. Executive Dashboard
2. Sales Analytics
3. Customer Feedback
4. Knowledge Base / RAG
5. Multi-Agent Assistant
6. Business Recommendations
"""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from agents.manager_agent import ManagerAgent
from agents.recommendation_agent import RecommendationAgent
from modules.config import (
    CLASSIFIED_REVIEWS_PATH,
    REVIEW_CATEGORIES,
    STYLES_DIR,
    get_active_llm_provider,
)
from modules.data_cleaning import load_clean_datasets
from modules.rag_pipeline import RAGPipeline
from modules.review_classification import (
    HybridReviewClassifier,
    category_complaint_breakdown,
    compute_product_defect_rates,
    load_classified_reviews,
)
from modules.sales_analysis import (
    category_performance,
    channel_performance,
    city_performance,
    compute_kpis,
    discount_impact,
    filter_orders,
    generate_executive_insights,
    monthly_trends,
    product_performance,
    status_distribution,
)
from modules.visualizations import (
    category_revenue_chart,
    channel_comparison_chart,
    city_sales_chart,
    complaints_heatmap_chart,
    defect_rate_chart,
    discount_impact_chart,
    monthly_revenue_chart,
    order_status_pie,
    product_revenue_chart,
    product_units_chart,
    review_category_chart,
)

# -----------------------------------------------------------------------------
# Page Config & CSS Injection
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RetailIQ AI — Retail Intelligence & Multi-Agent Platform",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    css_path: Path = STYLES_DIR / "style.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


inject_css()


# -----------------------------------------------------------------------------
# Lightweight Inline SVG Illustrations (100% offline-safe, crisp on Retina)
# -----------------------------------------------------------------------------
BRAND_BAG_SVG = """
<svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <path d="M6 8h12l1.2 11a2 2 0 0 1-2 2.2H6.8a2 2 0 0 1-2-2.2L6 8Z" fill="rgba(255,255,255,0.2)" stroke="#FFFFFF" stroke-width="1.8"/>
  <path d="M9 8V6a3 3 0 0 1 6 0v2" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round"/>
  <path d="M12 12l.65 1.4 1.45.2-1.05 1 .25 1.4-1.3-.7-1.3.7.25-1.4-1.05-1 1.45-.2L12 12Z" fill="#FEF08A"/>
</svg>
""".strip()

SHOPPING_HERO_SVG = """
<svg width="118" height="96" viewBox="0 0 120 98" fill="none" aria-hidden="true">
  <defs>
    <linearGradient id="bagGrad" x1="16" y1="22" x2="78" y2="88" gradientUnits="userSpaceOnUse">
      <stop stop-color="#A855F7"/>
      <stop offset="0.55" stop-color="#EC4899"/>
      <stop offset="1" stop-color="#22D3EE"/>
    </linearGradient>
    <linearGradient id="tagGrad" x1="68" y1="20" x2="108" y2="62" gradientUnits="userSpaceOnUse">
      <stop stop-color="#22D3EE"/>
      <stop offset="1" stop-color="#C084FC"/>
    </linearGradient>
  </defs>
  <ellipse cx="58" cy="86" rx="40" ry="7" fill="rgba(192,132,252,0.20)"/>
  <path d="M26 32h44l5 45a8 8 0 0 1-8 9H29a8 8 0 0 1-8-9l5-45Z" fill="url(#bagGrad)" fill-opacity="0.88" stroke="rgba(255,255,255,0.45)" stroke-width="1.8"/>
  <path d="M37 32V23a11 11 0 0 1 22 0v9" stroke="#F5D0FE" stroke-width="3.2" stroke-linecap="round"/>
  <path d="M36 62l8-9 7 6 11-13" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="62" cy="46" r="3" fill="#FEF08A"/>
  <g transform="rotate(14 86 44)">
    <rect x="74" y="27" width="28" height="32" rx="7" fill="url(#tagGrad)" fill-opacity="0.92" stroke="rgba(255,255,255,0.5)" stroke-width="1.5"/>
    <circle cx="88" cy="36" r="3" fill="#090D1E"/>
    <path d="M81 46h14M83 52h10" stroke="#090D1E" stroke-width="2.2" stroke-linecap="round" stroke-opacity="0.7"/>
  </g>
  <path d="M16 18l2.2 4.8L23 25l-4.8 2.2L16 32l-2.2-4.8L9 25l4.8-2.2L16 18Z" fill="#FEF08A"/>
  <path d="M104 12l1.6 3.5L109 17l-3.4 1.5L104 22l-1.6-3.5L99 17l3.4-1.5L104 12Z" fill="#67E8F9"/>
</svg>
""".strip()

ROBOT_MASCOT_SVG = """
<svg width="78" height="78" viewBox="0 0 84 84" fill="none" aria-hidden="true">
  <defs>
    <linearGradient id="botBody" x1="18" y1="22" x2="66" y2="72" gradientUnits="userSpaceOnUse">
      <stop stop-color="#A78BFA"/>
      <stop offset="0.55" stop-color="#7C3AED"/>
      <stop offset="1" stop-color="#EC4899"/>
    </linearGradient>
    <linearGradient id="visorGrad" x1="25" y1="32" x2="59" y2="48" gradientUnits="userSpaceOnUse">
      <stop stop-color="#0B1120"/>
      <stop offset="1" stop-color="#1E1B4B"/>
    </linearGradient>
  </defs>
  <circle cx="42" cy="44" r="34" fill="rgba(192,132,252,0.14)"/>
  <line x1="42" y1="10" x2="42" y2="21" stroke="#C084FC" stroke-width="3" stroke-linecap="round"/>
  <circle cx="42" cy="9" r="4.5" fill="#22D3EE"/>
  <rect x="12" y="34" width="6" height="14" rx="3" fill="#F472B6"/>
  <rect x="66" y="34" width="6" height="14" rx="3" fill="#22D3EE"/>
  <rect x="18" y="21" width="48" height="36" rx="14" fill="url(#botBody)" stroke="rgba(255,255,255,0.45)" stroke-width="1.8"/>
  <rect x="25" y="29" width="34" height="19" rx="8" fill="url(#visorGrad)" stroke="rgba(34,211,238,0.55)" stroke-width="1.2"/>
  <circle cx="34" cy="38.5" r="3.6" fill="#22D3EE"/>
  <circle cx="50" cy="38.5" r="3.6" fill="#F472B6"/>
  <circle cx="35.2" cy="37.2" r="1.2" fill="#FFFFFF"/>
  <circle cx="51.2" cy="37.2" r="1.2" fill="#FFFFFF"/>
  <path d="M36 44.5c2 2 10 2 12 0" stroke="#A5F3FC" stroke-width="2" stroke-linecap="round"/>
  <rect x="28" y="60" width="28" height="13" rx="6.5" fill="rgba(30,27,75,0.9)" stroke="#C084FC" stroke-width="1.5"/>
  <circle cx="37" cy="66.5" r="2" fill="#10B981"/>
  <circle cx="42" cy="66.5" r="2" fill="#22D3EE"/>
  <circle cx="47" cy="66.5" r="2" fill="#F472B6"/>
</svg>
""".strip()


# -----------------------------------------------------------------------------
# Cached Resource Loaders (prevent redundant recomputation / DB rebuilds)
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_datasets() -> dict[str, Any]:
    return load_clean_datasets(auto_build=True)


@st.cache_data(show_spinner=False)
def get_classified_data() -> pd.DataFrame:
    ds = get_datasets()
    return load_classified_reviews(ds["reviews"], ds["orders_enriched"], force_rebuild=False)


@st.cache_resource(show_spinner=False)
def get_rag_pipeline() -> RAGPipeline:
    return RAGPipeline()


@st.cache_resource(show_spinner=False)
def get_manager_agent() -> ManagerAgent:
    ds = get_datasets()
    classified = get_classified_data()
    rag = get_rag_pipeline()
    return ManagerAgent(ds["orders_enriched"], classified, rag)


# -----------------------------------------------------------------------------
# UI Component Helpers
# -----------------------------------------------------------------------------
def render_hero(
    kicker: str,
    title: str,
    description: str,
    icon: str = "✨",
    chips: list[str] | None = None,
    art_svg: str = SHOPPING_HERO_SVG,
) -> None:
    chips_html = ""
    if chips:
        chips_html = '<div class="hero-sticker-row">' + "".join(
            f'<span class="hero-chip">{html.escape(ch)}</span>' for ch in chips
        ) + "</div>"
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-copy">
                <div class="hero-kicker">{html.escape(kicker)}</div>
                <h1 class="hero-title"><span class="emoji-keep">{icon}</span>{html.escape(title)}</h1>
                <p class="hero-desc">{html.escape(description)}</p>
                {chips_html}
            </div>
            <div class="hero-art">{art_svg}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "",
    icon: str = "📊",
) -> None:
    cls = f"kpi-card {accent}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-head">
                <div class="kpi-label">{html.escape(label)}</div>
                <div class="kpi-icon">{icon}</div>
            </div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(icon: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-icon">{icon}</div>
            <div class="empty-title">{html.escape(title)}</div>
            <p class="empty-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mascot_banner(title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="mascot-card">
            <div class="mascot-svg">{ROBOT_MASCOT_SVG}</div>
            <div>
                <p class="mascot-title">{html.escape(title)}</p>
                <p class="mascot-text">{html.escape(description)}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _md_bold_to_html(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)


def format_pkr(amount: float) -> str:
    if amount >= 1_000_000:
        return f"PKR {amount / 1_000_000:.2f}M"
    return f"PKR {amount:,.0f}"


def prepare_dashboard_chart(fig):
    """Apply consistent spacing to prevent Plotly titles and legends overlapping."""
    title_text = fig.layout.title.text if fig.layout.title else None

    fig.update_layout(
        title=dict(
            text=title_text or "",
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            pad=dict(t=8, b=8),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#CBD5E1"),
            itemwidth=75,
        ),
        margin=dict(l=72, r=28, t=128, b=68),
        height=430,
        autosize=True,
    )
    return fig


def render_badges(items: list[str], color_map: dict[str, str] | None = None) -> str:
    default_colors = ["badge-purple", "badge-cyan", "badge-pink", "badge-emerald", "badge-amber"]
    parts = []
    for i, item in enumerate(items):
        cls = (color_map or {}).get(item, default_colors[i % len(default_colors)])
        parts.append(f'<span class="badge {cls}">{html.escape(item)}</span>')
    return "".join(parts)


# -----------------------------------------------------------------------------
# Load Shared Data & Build Sidebar Navigation
# -----------------------------------------------------------------------------
with st.spinner("✨ Loading RetailIQ AI datasets, reviews & vector store..."):
    datasets = get_datasets()
    orders_enriched = datasets["orders_enriched"]
    products_df = datasets["products"]
    cleaning_report = datasets["report"]
    classified_df = get_classified_data()
    rag = get_rag_pipeline()
    manager = get_manager_agent()

NAV_OPTIONS = {
    "🏠 Executive Dashboard": "Executive Dashboard",
    "📈 Sales Analytics": "Sales Analytics",
    "💬 Customer Feedback": "Customer Feedback",
    "📚 Knowledge Base / RAG": "Knowledge Base / RAG",
    "🤖 Multi-Agent Assistant": "Multi-Agent Assistant",
    "💡 Business Recommendations": "Business Recommendations",
}

with st.sidebar:
    st.markdown(
        f"""
        <div class="brand-box">
            <div class="brand-logo-wrap">{BRAND_BAG_SVG}</div>
            <div>
                <p class="brand-title">RetailIQ AI</p>
                <p class="brand-sub">Pakistan Retail BI &amp; Multi-Agent Suite ✨</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_label = st.radio(
        "Navigation",
        list(NAV_OPTIONS.keys()),
        label_visibility="collapsed",
    )
    page = NAV_OPTIONS[selected_label]

    st.markdown('<hr class="gradient-divider">', unsafe_allow_html=True)
    st.markdown("**⚡ System Status**")
    llm_mode = get_active_llm_provider()
    llm_dot = "dot-green" if llm_mode in {"gemini", "openai"} else "dot-amber"
    llm_text = (
        f"LLM Active: {llm_mode.title()}"
        if llm_mode in {"gemini", "openai"}
        else "Local Evidence Mode (No API Key)"
    )
    rag_stats = rag.get_index_stats()
    vdb_short = "ChromaDB" if rag_stats.get("chromadb_available") else "SQLite Vector DB"
    st.markdown(
        f"""
        <div class="status-pill"><span class="dot-green"></span>Clean Orders: {len(orders_enriched):,} (15 dups removed)</div>
        <div class="status-pill"><span class="dot-cyan"></span>{vdb_short}: {rag_stats['chunks_count']} chunks ({rag_stats['documents_count']} docs)</div>
        <div class="status-pill"><span class="{llm_dot}"></span>{html.escape(llm_text)}</div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("ℹ️ Embedding & Data Info", expanded=False):
        st.caption(f"**Vector Store:** `{rag_stats.get('vector_backend', 'ChromaDB')}`")
        st.caption(f"**Embeddings:** `{rag_stats['embedding_backend']}`")
        st.caption(f"**Date Range:** {cleaning_report['date_range']['min_date']} → {cleaning_report['date_range']['max_date']}")
        st.caption(f"**Classified Reviews:** {len(classified_df):,}")
        if not cleaning_report["optional_files_present"].get("examples_csv", False):
            st.caption("ℹ️ `examples.csv` & `README.txt` were absent in the uploaded ZIP; hybrid rule + TF-IDF classification is active.")


# -----------------------------------------------------------------------------
# PAGE 1: EXECUTIVE DASHBOARD
# -----------------------------------------------------------------------------
if page == "Executive Dashboard":
    render_hero(
        "✨ Executive Overview • H1 2026 (PKR)",
        "Welcome to RetailIQ AI",
        "Your intelligent command center for Pakistani retail sales, customer sentiment, policy RAG, and multi-agent analytics.",
        icon="🛍️",
        chips=["🛍️ 12 Products", "🤖 5 AI Agents", "✨ Live Data Insights", "🌆 5 Cities"],
        art_svg=SHOPPING_HERO_SVG,
    )

    kpis = compute_kpis(orders_enriched, total_products=len(products_df), total_reviews=len(classified_df))

    r1 = st.columns(4)
    with r1[0]:
        render_kpi_card("Realized Net Revenue", format_pkr(kpis["realized_net_revenue"]), f"Gross: {format_pkr(kpis['realized_gross_revenue'])} (Completed)", "accent-cyan", icon="💰")
    with r1[1]:
        render_kpi_card("Total Valid Orders", f"{kpis['total_orders']:,}", "After removing 15 exact duplicates", "accent-pink", icon="📦")
    with r1[2]:
        render_kpi_card("Average Order Value", f"PKR {kpis['aov']:,.0f}", "Net revenue per completed order", "", icon="🧾")
    with r1[3]:
        render_kpi_card("Units Sold", f"{kpis['units_sold']:,}", f"Across {kpis['completed_orders']:,} completed orders", "accent-emerald", icon="🛒")

    r2 = st.columns(4)
    with r2[0]:
        render_kpi_card("Completed Orders", f"{kpis['completed_orders']:,}", f"{kpis['completion_rate_pct']:.1f}% fulfillment completion", "accent-emerald", icon="✅")
    with r2[1]:
        render_kpi_card("Cancelled Orders", f"{kpis['cancelled_orders']:,}", f"Excluded: {format_pkr(kpis['cancelled_order_value'])}", "accent-rose", icon="❌")
    with r2[2]:
        render_kpi_card("Returned Orders", f"{kpis['returned_orders']:,}", f"Excluded: {format_pkr(kpis['returned_order_value'])}", "accent-amber", icon="↩️")
    with r2[3]:
        render_kpi_card("Customer Reviews", f"{kpis['total_reviews']:,}", f"{kpis['total_products']} products • 100% mapped", "accent-cyan", icon="⭐")

    # Charts grid
    mon_df = monthly_trends(orders_enriched)
    prod_df = product_performance(orders_enriched)
    cat_df = category_performance(orders_enriched)
    city_df = city_performance(orders_enriched)

    c1, c2 = st.columns([1.22, 1])
    with c1:
        st.plotly_chart(prepare_dashboard_chart(monthly_revenue_chart(mon_df)), width="stretch", config={"responsive": True})
    with c2:
        st.plotly_chart(prepare_dashboard_chart(product_revenue_chart(prod_df, top_n=12)), width="stretch", config={"responsive": True})

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(category_revenue_chart(cat_df), width="stretch", config={"responsive": True})
    with c4:
        st.plotly_chart(city_sales_chart(city_df), width="stretch", config={"responsive": True})

    # Executive Insights Panel
    st.markdown('<div class="panel-card"><div class="panel-title">✨ Executive Business Insights (Calculated Live from Cleaned Data)</div>', unsafe_allow_html=True)
    for insight in generate_executive_insights(orders_enriched):
        st.markdown(f'<div class="insight-item">{_md_bold_to_html(insight)}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("🧹 Data Quality & Cleaning Audit Report", expanded=False):
        a1, a2, a3 = st.columns(3)
        a1.metric("Raw Orders Loaded", cleaning_report["raw_shapes"]["orders"][0])
        a2.metric("Exact Duplicates Removed", cleaning_report["anomalies"]["orders_exact_duplicates_removed"])
        a3.metric("Clean Unique Orders", cleaning_report["clean_shapes"]["orders"][0])
        st.markdown("**Revenue Calculation Assumptions:**")
        for k, v in cleaning_report["revenue_assumptions"].items():
            st.write(f"- **{k}:** {v}")
        st.markdown("**Cleaning Log:**")
        for decision in cleaning_report["cleaning_decisions"]:
            st.write(f"- {decision}")


# -----------------------------------------------------------------------------
# PAGE 2: SALES ANALYTICS
# -----------------------------------------------------------------------------
elif page == "Sales Analytics":
    render_hero(
        "Interactive Revenue Explorer",
        "Sales Analytics & Performance",
        "Slice revenue, discounts, channels, and product rankings across cities, categories, dates, and statuses.",
        icon="📈",
        chips=["💰 Realized Revenue", "💸 Discount Impact", "🏬 Online vs Store"],
    )

    with st.expander("🎛️ Interactive Filters", expanded=True):
        f1, f2, f3 = st.columns(3)
        all_cities = sorted(orders_enriched["city"].unique().tolist())
        all_cats = sorted(orders_enriched["category"].unique().tolist())
        all_prods = sorted(orders_enriched["product_name"].unique().tolist())
        sel_cities = f1.multiselect("🌆 City", all_cities, default=all_cities)
        sel_cats = f2.multiselect("🏷️ Category", all_cats, default=all_cats)
        sel_prods = f3.multiselect("🛍️ Product", all_prods, default=[])

        f4, f5, f6 = st.columns(3)
        all_channels = sorted(orders_enriched["channel"].unique().tolist())
        all_statuses = sorted(orders_enriched["status"].unique().tolist())
        sel_channels = f4.multiselect("🏬 Channel", all_channels, default=all_channels)
        sel_statuses = f5.multiselect("📦 Order Status", all_statuses, default=all_statuses)
        min_d = orders_enriched["order_date"].min().date()
        max_d = orders_enriched["order_date"].max().date()
        sel_dates = f6.date_input("📅 Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)

    date_tuple = sel_dates if isinstance(sel_dates, tuple) and len(sel_dates) == 2 else None
    fdf = filter_orders(
        orders_enriched,
        cities=sel_cities or None,
        categories=sel_cats or None,
        products=sel_prods or None,
        channels=sel_channels or None,
        statuses=sel_statuses or None,
        date_range=date_tuple,
    )

    if fdf.empty:
        render_empty_state(
            "🛍️",
            "No Matching Orders Found",
            "Your current filter combination returned zero orders. Try widening the date range, cities, or statuses above.",
        )
    else:
        fk = compute_kpis(fdf)
        mk = st.columns(4)
        with mk[0]:
            render_kpi_card("Filtered Net Revenue", format_pkr(fk["realized_net_revenue"]), "Completed orders only", "accent-cyan", icon="💰")
        with mk[1]:
            render_kpi_card("Discount Given", format_pkr(fk["total_discount_given"]), f"{fk['effective_discount_rate']:.1f}% of gross revenue", "accent-pink", icon="💸")
        with mk[2]:
            render_kpi_card("Units Sold", f"{fk['units_sold']:,}", f"Across {fk['completed_orders']:,} completed orders", "accent-emerald", icon="🛒")
        with mk[3]:
            render_kpi_card("Return / Cancel Rate", f"{fk['return_rate_pct']:.1f}% / {fk['cancel_rate_pct']:.1f}%", f"{fk['returned_orders']} ret. • {fk['cancelled_orders']} canc.", "accent-amber", icon="📊")

        prod_f = product_performance(fdf)
        mon_f = monthly_trends(fdf)
        city_f = city_performance(fdf)
        disc_f = discount_impact(fdf)
        ch_f = channel_performance(fdf)
        stat_f = status_distribution(fdf)

        s1, s2 = st.columns(2)
        with s1:
            st.plotly_chart(prepare_dashboard_chart(monthly_revenue_chart(mon_f)), width="stretch", config={"responsive": True})
        with s2:
            st.plotly_chart(order_status_pie(stat_f), width="stretch", config={"responsive": True})

        s3, s4 = st.columns(2)
        with s3:
            st.plotly_chart(prepare_dashboard_chart(product_revenue_chart(prod_f)), width="stretch", config={"responsive": True})
        with s4:
            st.plotly_chart(product_units_chart(prod_f), width="stretch", config={"responsive": True})

        s5, s6 = st.columns(2)
        with s5:
            st.plotly_chart(discount_impact_chart(disc_f), width="stretch", config={"responsive": True})
        with s6:
            st.plotly_chart(channel_comparison_chart(ch_f), width="stretch", config={"responsive": True})

        st.markdown("### 🌆 City-Wise Best-Selling Products")
        city_display = city_f[
            [
                "city",
                "completed_orders",
                "units_sold",
                "net_revenue",
                "revenue_share_pct",
                "top_product_by_revenue",
                "top_product_by_units",
                "return_rate_pct",
            ]
        ].copy()
        city_display.columns = [
            "City",
            "Completed Orders",
            "Units Sold",
            "Net Revenue (PKR)",
            "Share (%)",
            "Top Product (Revenue)",
            "Top Product (Units)",
            "Return Rate (%)",
        ]
        st.dataframe(city_display.style.format({"Net Revenue (PKR)": "{:,.0f}", "Share (%)": "{:.1f}%", "Return Rate (%)": "{:.2f}%"}), width="stretch", hide_index=True)

        st.markdown("### 🛍️ Product Performance Table")
        p_disp = prod_f[
            [
                "product_name",
                "category",
                "price_pkr",
                "units_sold",
                "gross_revenue",
                "discount_amount",
                "net_revenue",
                "avg_discount_pct",
                "return_rate_pct",
            ]
        ].copy()
        p_disp.columns = [
            "Product",
            "Category",
            "Price (PKR)",
            "Units Sold",
            "Gross (PKR)",
            "Discount (PKR)",
            "Net Revenue (PKR)",
            "Avg Discount (%)",
            "Return Rate (%)",
        ]
        st.dataframe(
            p_disp.style.format(
                {
                    "Price (PKR)": "{:,.0f}",
                    "Gross (PKR)": "{:,.0f}",
                    "Discount (PKR)": "{:,.0f}",
                    "Net Revenue (PKR)": "{:,.0f}",
                    "Avg Discount (%)": "{:.1f}%",
                    "Return Rate (%)": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# -----------------------------------------------------------------------------
# PAGE 3: CUSTOMER FEEDBACK
# -----------------------------------------------------------------------------
elif page == "Customer Feedback":
    render_hero(
        "Voice of the Customer & Defect Analysis",
        "Customer Feedback Classification",
        "Hybrid rule + TF-IDF classification of 1,200 reviews across 5 predefined categories with product defect rates.",
        icon="💬",
        chips=["⭐ 5 Categories", "⚠️ Defect Rates", "⬇️ Export CSV"],
    )

    cat_counts = category_complaint_breakdown(classified_df).set_index("category")["count"].to_dict()
    defect_df = compute_product_defect_rates(classified_df, orders_enriched)

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card("Total Reviews", f"{len(classified_df):,}", "100% mapped to valid order IDs", "accent-cyan", icon="💬")
    with c2:
        render_kpi_card("Positive Feedback", f"{cat_counts.get('Positive Feedback', 0):,}", f"{cat_counts.get('Positive Feedback', 0)/len(classified_df)*100:.1f}% of all reviews", "accent-emerald", icon="🌟")
    with c3:
        top_def = defect_df.iloc[0]
        render_kpi_card("Top Defect Outlier", f"{top_def['product_name']}", f"{int(top_def['defect_complaints'])} complaints ({top_def['defect_rate_completed_pct']:.2f}%)", "accent-rose", icon="🚨")

    c4, c5, c6, c7 = st.columns(4)
    with c4:
        render_kpi_card("Product Defect", f"{cat_counts.get('Product Defect', 0):,}", "Highest priority QA signal", "accent-rose", icon="⚠️")
    with c5:
        render_kpi_card("Delivery", f"{cat_counts.get('Delivery', 0):,}", "Largest complaint volume", "accent-cyan", icon="🚚")
    with c6:
        render_kpi_card("Billing", f"{cat_counts.get('Billing', 0):,}", "Refunds, fees, duplicate charges", "accent-amber", icon="💳")
    with c7:
        render_kpi_card("Order Fulfillment", f"{cat_counts.get('Order Fulfillment', 0):,}", "Missing/wrong items", "accent-pink", icon="📭")

    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(review_category_chart(category_complaint_breakdown(classified_df)), width="stretch", config={"responsive": True})
    with ch2:
        st.plotly_chart(defect_rate_chart(defect_df), width="stretch", config={"responsive": True})

    st.plotly_chart(complaints_heatmap_chart(classified_df), width="stretch", config={"responsive": True})

    st.info(
        "**Denominator Methodology & Limitation:** `Defect Complaint Rate = (Product Defect Complaints / Completed Orders) × 100`. "
        "Completed Orders is the primary denominator because 100% of reviews correspond to Completed orders. "
        "We also report the rate over All Valid Orders below. **Limitation:** Order count measures complaint incidence per *order* "
        "rather than per *unit sold* — multi-unit orders generating one defect review are counted once."
    )

    d_disp = defect_df[
        [
            "product_name",
            "category",
            "warranty_months",
            "defect_complaints",
            "completed_orders",
            "total_orders",
            "defect_rate_completed_pct",
            "defect_rate_all_orders_pct",
            "positive_rate_pct",
        ]
    ].copy()
    d_disp.columns = [
        "Product",
        "Category",
        "Warranty (Mo)",
        "Defect Complaints",
        "Completed Orders",
        "All Orders",
        "Defect Rate % (Completed)",
        "Defect Rate % (All Orders)",
        "Positive Review %",
    ]
    st.dataframe(
        d_disp.style.format(
            {
                "Defect Rate % (Completed)": "{:.2f}%",
                "Defect Rate % (All Orders)": "{:.2f}%",
                "Positive Review %": "{:.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    # Interactive review search & filter + CSV download
    st.markdown("### 🔎 Explore Classified Reviews")
    rf1, rf2, rf3 = st.columns([1.2, 1.2, 1.6])
    sel_rev_cats = rf1.multiselect("Filter by Category", REVIEW_CATEGORIES, default=REVIEW_CATEGORIES)
    sel_rev_prods = rf2.multiselect("Filter by Product", sorted(classified_df["product_name"].dropna().unique().tolist()), default=[])
    search_txt = rf3.text_input("Search review text", placeholder="e.g., cracked, refund, late, missing...")

    r_view = classified_df[classified_df["predicted_category"].isin(sel_rev_cats)].copy()
    if sel_rev_prods:
        r_view = r_view[r_view["product_name"].isin(sel_rev_prods)]
    if search_txt.strip():
        r_view = r_view[r_view["review_text"].str.contains(search_txt.strip(), case=False, na=False)]

    show_cols = ["review_id", "order_id", "product_name", "city", "review_text", "predicted_category", "confidence", "classification_method"]
    if r_view.empty:
        render_empty_state(
            "🔎",
            "No Reviews Match Your Search",
            "Try clearing the search term or selecting additional categories and products to explore customer feedback.",
        )
    else:
        st.dataframe(r_view[show_cols].head(200), width="stretch", hide_index=True)

    dl1, dl2 = st.columns([1, 2])
    csv_bytes = classified_df.to_csv(index=False).encode("utf-8")
    dl1.download_button(
        label="⬇️ Download classified_reviews.csv (All 1,200)",
        data=csv_bytes,
        file_name="classified_reviews.csv",
        mime="text/csv",
    )
    with dl2:
        with st.expander("🧪 Classify a New Custom Review (Live Test)"):
            custom_rev = st.text_input("Enter any review text to test hybrid classifier:", placeholder="e.g., My package arrived 4 days late and the tracking froze")
            if custom_rev.strip():
                clf = HybridReviewClassifier()
                pred = clf.classify_one(custom_rev)
                st.write(f"**Predicted Category:** `{pred['predicted_category']}` | **Confidence:** `{pred['confidence']:.2f}` | **Method:** `{pred['classification_method']}`")
                st.caption(f"Matched signals: {pred['matched_signals']}")

    with st.expander("🎯 Classifier Validation Check", expanded=False):
        val = HybridReviewClassifier().validate()
        st.write(f"**Validation Source:** `{val['source']}` | **Accuracy:** **{val['correct']}/{val['total']} ({val['accuracy_pct']}%)**")
        st.dataframe(pd.DataFrame(val["details"]), width="stretch", hide_index=True)


# -----------------------------------------------------------------------------
# PAGE 4: KNOWLEDGE BASE / RAG
# -----------------------------------------------------------------------------
elif page == "Knowledge Base / RAG":
    render_hero(
        "Semantic Retrieval • Strict Policy Citations",
        "Company Knowledge Base & RAG Assistant",
        "Ask questions grounded exclusively in the 6 uploaded policy and catalog documents. Zero hallucinated policies.",
        icon="📚",
        chips=["📄 6 Policy Docs", "🔐 Zero Hallucination", "📎 Source Citations"],
        art_svg=ROBOT_MASCOT_SVG,
    )

    stats = rag.get_index_stats()
    rc1, rc2, rc3, rc4 = st.columns(4)
    with rc1:
        render_kpi_card("Indexed Documents", f"{stats['documents_count']}", "All knowledge_base/*.txt", "accent-cyan", icon="📄")
    with rc2:
        render_kpi_card("Vector Chunks", f"{stats['chunks_count']}", f"Size {stats['chunk_size']} / overlap {stats['chunk_overlap']}", "accent-pink", icon="🧩")
    with rc3:
        vdb_label = "ChromaDB" if stats.get("chromadb_available") else "SQLite+NumPy"
        vdb_sub = "Persistent local storage" if stats.get("chromadb_available") else "Fallback (OS blocked cygrpc)"
        render_kpi_card("Vector Store", vdb_label, vdb_sub, "accent-emerald", icon="🗄️")
    with rc4:
        render_kpi_card("LLM Synthesis", "API Active" if get_active_llm_provider() in {"gemini", "openai"} else "Local Mode", stats["embedding_backend"].split("/")[0], "accent-amber", icon="✨")

    # Quick sample buttons
    st.markdown("**💡 Try a Policy Question:**")
    sample_qs = [
        "What is the company's refund policy?",
        "Can a customer replace defective earbuds after five days?",
        "How long does delivery take in Karachi and Lahore?",
        "What must a customer provide for missing items?",
        "Does the company offer international drone shipping to Mars?",
    ]
    bcols = st.columns(len(sample_qs))
    pending_rag_q = None
    for col, sq in zip(bcols, sample_qs):
        if col.button(sq[:32] + ("…" if len(sq) > 32 else ""), key=f"rag_btn_{sq[:12]}", width="stretch"):
            pending_rag_q = sq

    if "rag_history" not in st.session_state:
        st.session_state.rag_history = []

    user_rag_q = st.chat_input("Ask a question about company policies or product catalog...")
    active_rag_q = pending_rag_q or user_rag_q

    if active_rag_q:
        with st.spinner("🔍 Searching policy vector database & checking citations..."):
            rag_res = rag.answer_question(active_rag_q)
        st.session_state.rag_history.append(rag_res)

    if not st.session_state.rag_history:
        render_empty_state(
            "📚",
            "Ready to Answer Policy Questions",
            "Click one of the quick buttons above or type a question below about returns, warranties, deliveries, refunds, or missing items.",
        )

    for entry in st.session_state.rag_history:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            status_badge = (
                '<span class="badge badge-emerald">✅ GROUNDED</span>'
                if entry["sufficient_evidence"]
                else '<span class="badge badge-rose">🚫 INSUFFICIENT INFO</span>'
            )
            st.markdown(
                f'{status_badge} <span class="badge badge-purple">{html.escape(entry.get("mode", ""))}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(entry["answer"])
            if entry.get("sources"):
                with st.expander(f"📎 Retrieved Sources ({len(entry['sources'])})", expanded=True):
                    for s in entry["sources"]:
                        st.markdown(
                            f"""
                            <div class="source-card">
                                <strong>{html.escape(s['source_file'])}</strong> • {html.escape(s['section'])} • Chunk {s['chunk_index']}
                                <span style="float:right; color:#22D3EE;">Relevance: {s['relevance_score']:.3f}</span><br/>
                                <span style="color:#9AA7C0;">{html.escape(s['snippet'])}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
            elif entry.get("retrieved_chunks"):
                with st.expander("View Top Retrieved Chunks (Below Grounding Threshold)", expanded=False):
                    for ch in entry["retrieved_chunks"][:3]:
                        st.caption(f"`{ch['source_file']}` (Chunk {ch['chunk_index']}, Relevance {ch['relevance_score']:.3f}): {ch['text'][:200]}")

    with st.expander("🧪 Run Automated RAG Evaluation Suite", expanded=False):
        if st.button("▶️ Run RAG Evaluation (6 Test Cases)"):
            with st.spinner("Evaluating retrieval relevance, source correctness, groundedness & refusal..."):
                eval_res = rag.evaluate_rag(save_report=True)
            ec1, ec2, ec3, ec4 = st.columns(4)
            ec1.metric("Passed Cases", f"{eval_res['passed_cases']}/{eval_res['total_cases']}")
            ec2.metric("Source Correctness", f"{eval_res['source_correctness_pct']}%")
            ec3.metric("Answer Groundedness", f"{eval_res['groundedness_pct']}%")
            ec4.metric("Refusal Accuracy", f"{eval_res['insufficient_info_accuracy_pct']}%")
            st.dataframe(pd.DataFrame(eval_res["results"]), width="stretch", hide_index=True)

        if st.button("🔄 Force Rebuild Vector Index"):
            with st.spinner("Re-indexing knowledge_base/ into vector store..."):
                new_stats = rag.ensure_indexed(force_rebuild=True)
            st.success(f"Rebuilt vector store with {new_stats['chunks_count']} chunks from {new_stats['documents_count']} documents.")


# -----------------------------------------------------------------------------
# PAGE 5: MULTI-AGENT ASSISTANT
# -----------------------------------------------------------------------------
elif page == "Multi-Agent Assistant":
    render_hero(
        "5 Specialized Agents • Transparent Orchestration",
        "Multi-Agent AI Assistant",
        "Manager Agent dynamically routes queries to Data Analyst, Classification, Knowledge (RAG), and Recommendation Agents.",
        icon="🤖",
        chips=["🧠 Manager", "📊 Data Analyst", "💬 Classifier", "📚 RAG", "💡 Strategist"],
        art_svg=ROBOT_MASCOT_SVG,
    )

    render_mascot_banner(
        "Hi! I'm RetailIQ Bot — your AI Strategy Copilot ✨",
        "Ask me anything about revenue, units sold, monthly trends, defect complaints, company policies, or what management should investigate next. I'll show you exactly which agents teamed up to answer!",
    )

    st.markdown(
        render_badges(
            [
                "🧠 Manager Agent",
                "📊 Data Analyst Agent",
                "💬 Classification Agent",
                "📚 Knowledge Agent",
                "💡 Recommendation Agent",
            ]
        ),
        unsafe_allow_html=True,
    )

    suggested = [
        "Which product generated the highest revenue?",
        "Which product sold the highest number of units?",
        "What were the monthly sales trends?",
        "Which product received the most defect complaints?",
        "What is the company's refund policy?",
        "Can a customer replace defective earbuds after five days?",
        "Which products should management investigate first?",
        "Analyze customer complaints and recommend improvements based on company policies.",
    ]

    with st.expander("✨ Suggested Hackathon Demo Questions", expanded=True):
        cols = st.columns(2)
        pending_q = None
        for idx, sq in enumerate(suggested):
            if cols[idx % 2].button(sq, key=f"ma_sq_{idx}", width="stretch"):
                pending_q = sq

    if "ma_history" not in st.session_state:
        st.session_state.ma_history = []

    typed_q = st.chat_input("Ask any business, sales, review, policy, or strategy question...")
    active_q = pending_q or typed_q

    if active_q:
        with st.spinner("🤖 Manager Agent is coordinating specialized agents..."):
            resp = manager.handle_query(active_q)
        st.session_state.ma_history.append(resp)

    if not st.session_state.ma_history:
        render_empty_state(
            "🤖",
            "Start a Conversation with Your AI Team",
            "Pick any suggested hackathon question above or type your own query below to watch the five specialized agents collaborate in real time.",
        )

    for turn in st.session_state.ma_history:
        with st.chat_message("user"):
            st.markdown(turn["query"])
        with st.chat_message("assistant"):
            st.markdown("**Activated Agents:** " + render_badges(turn["activated_agents"]), unsafe_allow_html=True)
            st.markdown(turn["final_answer"])

            if turn.get("tables"):
                with st.expander("📊 Supporting Data Tables", expanded=False):
                    for tbl in turn["tables"]:
                        st.markdown(f"**{tbl['title']}**")
                        st.dataframe(pd.DataFrame(tbl["data"]), width="stretch", hide_index=True)

            with st.expander("🔍 Execution Trace & Sources", expanded=False):
                for step in turn["trace"]:
                    st.write(f"`Step {step['step']}` **{step['agent']}** — {step['action']}")
                if turn.get("sources"):
                    st.markdown("**Sources Cited:**")
                    for s in turn["sources"]:
                        if "snippet" in s:
                            st.write(f"- `{s['source_file']}` (Chunk {s.get('chunk_index', 1)}, Relevance {s.get('relevance_score', 0):.3f})")
                        else:
                            st.write(f"- `{s['source_file']}` — {s.get('note', '')}")

    if st.session_state.ma_history:
        if st.button("🧹 Clear Conversation History"):
            st.session_state.ma_history = []
            st.rerun()


# -----------------------------------------------------------------------------
# PAGE 6: BUSINESS RECOMMENDATIONS
# -----------------------------------------------------------------------------
elif page == "Business Recommendations":
    render_hero(
        "Evidence-Based Action Plan",
        "Business Recommendations & Risk Matrix",
        "Synthesizes sales performance, customer complaints, defect rates, and company policies into prioritized initiatives.",
        icon="💡",
        chips=["🚨 CRITICAL", "🔥 HIGH", "⚡ MEDIUM", "🌟 OPPORTUNITY"],
    )

    rec_agent = RecommendationAgent(orders_enriched, classified_df, rag)
    recs = rec_agent.build_recommendations()
    defect_df = compute_product_defect_rates(classified_df, orders_enriched)

    high_risk_count = int((defect_df["defect_rate_completed_pct"] >= 5.0).sum())
    cat_counts = category_complaint_breakdown(classified_df).set_index("category")["count"].to_dict()

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        render_kpi_card("High-Risk SKUs (≥5%)", f"{high_risk_count}", "Earbuds, Headphones, Mouse", "accent-rose", icon="🚨")
    with b2:
        render_kpi_card("Delivery Complaints", f"{cat_counts.get('Delivery', 0):,}", "Largest complaint driver", "accent-cyan", icon="🚚")
    with b3:
        render_kpi_card("Billing Complaints", f"{cat_counts.get('Billing', 0):,}", "Refund & fee friction", "accent-amber", icon="💳")
    with b4:
        render_kpi_card("Strategic Initiatives", f"{len(recs)}", "100% evidence & policy backed", "accent-emerald", icon="💡")

    priority_style_map = {
        "CRITICAL": ("priority-critical", "rec-critical", "🚨 CRITICAL"),
        "HIGH": ("priority-high", "rec-high", "🔥 HIGH"),
        "MEDIUM": ("priority-medium", "rec-medium", "⚡ MEDIUM"),
        "OPPORTUNITY": ("priority-opportunity", "rec-opportunity", "🌟 OPPORTUNITY"),
    }

    for r in recs:
        p_cls, card_cls, p_label = priority_style_map.get(r["priority"], ("badge-purple", "", r["priority"]))
        st.markdown(
            f"""
            <div class="rec-card {card_cls}">
                <span class="badge {p_cls}">{html.escape(p_label)}</span>
                <div class="rec-title">{html.escape(r['title'])}</div>
                <div class="rec-grid">
                    <div class="rec-field"><strong>🔍 Identified Problem</strong>{html.escape(r['problem'])}</div>
                    <div class="rec-field"><strong>📊 Supporting Data</strong>{html.escape(r['supporting_data'])}</div>
                    <div class="rec-field"><strong>📈 Business Impact</strong>{html.escape(r['business_impact'])}</div>
                    <div class="rec-field"><strong>🎯 Recommended Action</strong>{html.escape(r['recommended_action'])}</div>
                </div>
                <div class="rec-policy">
                    <strong>📚 Policy Reference:</strong> {html.escape(r['policy_reference'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### ⚖️ Risk vs. Revenue Overview")
    prod_df = product_performance(orders_enriched)
    risk_tbl = prod_df[["product_name", "category", "net_revenue", "units_sold"]].merge(
        defect_df[["product_name", "defect_complaints", "defect_rate_completed_pct", "warranty_months"]],
        on="product_name",
    )
    risk_tbl = risk_tbl.sort_values("defect_rate_completed_pct", ascending=False)
    risk_tbl.columns = ["Product", "Category", "Net Revenue (PKR)", "Units Sold", "Defect Complaints", "Defect Rate %", "Warranty (Mo)"]
    st.dataframe(
        risk_tbl.style.format({"Net Revenue (PKR)": "{:,.0f}", "Defect Rate %": "{:.2f}%"}),
        width="stretch",
        hide_index=True,
    )
