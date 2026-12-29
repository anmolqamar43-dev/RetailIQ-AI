"""Interactive dark glass-theme Plotly chart builders for RetailIQ AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules.config import CATEGORY_COLORS, PALETTE, STATUS_COLORS

# Purple, Lavender, Cyan & Pink cohesive palette
COLOR_SEQUENCE = [
    "#7C3AED",  # Purple
    "#22D3EE",  # Cyan
    "#EC4899",  # Pink
    "#C084FC",  # Lavender
    "#10B981",  # Emerald
    "#F59E0B",  # Amber
]

EXTENDED_CATEGORY_COLORS = {
    **CATEGORY_COLORS,
    "Positive Feedback": "#10B981",
    "Delivery": "#22D3EE",
    "Product Defect": "#F43F5E",
    "Billing": "#F59E0B",
    "Order Fulfillment": "#C084FC",
}

EXTENDED_STATUS_COLORS = {
    **STATUS_COLORS,
    "Completed": "#10B981",
    "Returned": "#F59E0B",
    "Cancelled": "#F43F5E",
}


def _apply_theme(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color=PALETTE["text_main"], family="Inter, sans-serif"),
            x=0.02,
            y=0.97,
            xanchor="left",
            yanchor="top",
        ),
        height=height,
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,16,38,0.48)",
        font=dict(color="#AAB6D0", family="Inter, sans-serif", size=12),
        margin=dict(l=20, r=24, t=78 if title else 30, b=24),
        hovermode="closest",
        hoverlabel=dict(
            bgcolor="rgba(15, 18, 42, 0.96)",
            bordercolor="#C084FC",
            font_color="#F8FAFC",
            font_family="Inter, sans-serif",
            font_size=12,
            namelength=-1,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1", size=11),
        ),
        xaxis=dict(
            gridcolor="rgba(192,132,252,0.10)",
            zerolinecolor="rgba(192,132,252,0.18)",
            linecolor="rgba(192,132,252,0.16)",
            tickfont=dict(color="#AAB6D0", size=11),
            showspikes=True,
            spikemode="across",
            spikethickness=1,
            spikecolor="rgba(34,211,238,0.35)",
            spikedash="dot",
        ),
        yaxis=dict(
            gridcolor="rgba(192,132,252,0.10)",
            zerolinecolor="rgba(192,132,252,0.18)",
            linecolor="rgba(192,132,252,0.16)",
            tickfont=dict(color="#AAB6D0", size=11),
        ),
    )
    return fig


def monthly_revenue_chart(monthly_df: pd.DataFrame, height: int = 380) -> go.Figure:
    fig = go.Figure()
    if monthly_df.empty:
        return _apply_theme(fig, "Monthly Revenue Trend (PKR)", height)

    fig.add_trace(
        go.Scatter(
            x=monthly_df["order_month_label"],
            y=monthly_df["gross_revenue"],
            mode="lines+markers",
            name="Gross Revenue",
            line=dict(color="#C084FC", width=2.2, dash="dash"),
            marker=dict(size=7, color="#C084FC", line=dict(color="#090D1E", width=1.5)),
            hovertemplate="<b>%{x}</b><br>Gross Revenue: <b>PKR %{y:,.0f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=monthly_df["order_month_label"],
            y=monthly_df["net_revenue"],
            mode="lines+markers",
            name="Net Revenue (After Discount)",
            fill="tozeroy",
            fillcolor="rgba(236, 72, 153, 0.14)",
            line=dict(color="#22D3EE", width=3.2),
            marker=dict(size=9, color="#22D3EE", line=dict(color="#F8FAFC", width=1.8)),
            hovertemplate="<b>%{x}</b><br>Net Revenue: <b>PKR %{y:,.0f}</b><extra></extra>",
        )
    )
    _apply_theme(fig, "📈 Monthly Realized Revenue Trend (PKR)", height)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(tickprefix="PKR ", tickformat=",.0s")
    return fig


def product_revenue_chart(prod_df: pd.DataFrame, top_n: int = 12, height: int = 390) -> go.Figure:
    data = prod_df.sort_values("net_revenue", ascending=True).tail(top_n)
    fig = px.bar(
        data,
        x="net_revenue",
        y="product_name",
        color="category",
        orientation="h",
        color_discrete_sequence=COLOR_SEQUENCE,
        hover_data={"net_revenue": ":,.0f", "units_sold": ":,.0f", "avg_discount_pct": ":.1f"},
        labels={"net_revenue": "Net Revenue (PKR)", "product_name": "", "category": "Category"},
    )
    fig.update_traces(
        marker_line_color="rgba(255,255,255,0.12)",
        marker_line_width=0.6,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Net Revenue: <b>PKR %{x:,.0f}</b><br>"
            "Units Sold: %{customdata[1]:,.0f}<br>"
            "Avg Discount: %{customdata[2]:.1f}%<extra></extra>"
        ),
    )
    _apply_theme(fig, "🛍️ Product Realized Net Revenue (PKR)", height)
    fig.update_xaxes(tickprefix="PKR ", tickformat=",.0s")
    return fig


def product_units_chart(prod_df: pd.DataFrame, height: int = 370) -> go.Figure:
    data = prod_df.sort_values("units_sold", ascending=False)
    fig = px.bar(
        data,
        x="product_name",
        y="units_sold",
        color="category",
        color_discrete_sequence=COLOR_SEQUENCE,
        labels={"product_name": "", "units_sold": "Completed Units Sold", "category": "Category"},
    )
    fig.update_traces(
        marker_line_color="rgba(255,255,255,0.12)",
        marker_line_width=0.6,
        hovertemplate="<b>%{x}</b><br>Units Sold: <b>%{y:,.0f}</b><extra></extra>",
    )
    _apply_theme(fig, "🛒 Units Sold by Product (Completed Orders)", height)
    return fig


def category_revenue_chart(cat_df: pd.DataFrame, height: int = 355) -> go.Figure:
    fig = px.bar(
        cat_df,
        x="category",
        y="net_revenue",
        color="category",
        color_discrete_sequence=COLOR_SEQUENCE,
        text="revenue_share_pct",
        labels={"category": "", "net_revenue": "Net Revenue (PKR)"},
    )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        textfont=dict(color="#F8FAFC", size=12),
        marker_line_color="rgba(255,255,255,0.15)",
        marker_line_width=0.8,
        hovertemplate="<b>%{x}</b><br>Net Revenue: <b>PKR %{y:,.0f}</b><extra></extra>",
        showlegend=False,
    )
    _apply_theme(fig, "🏷️ Category Revenue Performance", height)
    fig.update_yaxes(tickprefix="PKR ", tickformat=",.0s", range=[0, max(cat_df["net_revenue"].max() * 1.18, 1)] if not cat_df.empty else None)
    return fig


def city_sales_chart(city_df: pd.DataFrame, height: int = 355) -> go.Figure:
    fig = px.bar(
        city_df.sort_values("net_revenue", ascending=True),
        x="net_revenue",
        y="city",
        orientation="h",
        color="net_revenue",
        color_continuous_scale=[[0, "#5B21B6"], [0.45, "#C084FC"], [0.75, "#EC4899"], [1, "#22D3EE"]],
        labels={"net_revenue": "Net Revenue (PKR)", "city": ""},
        hover_data={"top_product_by_revenue": True, "completed_orders": True},
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_traces(
        marker_line_color="rgba(255,255,255,0.14)",
        marker_line_width=0.6,
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Net Revenue: <b>PKR %{x:,.0f}</b><br>"
            "Top Product: %{customdata[0]}<br>"
            "Completed Orders: %{customdata[1]:,}<extra></extra>"
        ),
    )
    _apply_theme(fig, "🌆 City-Wise Realized Revenue (PKR)", height)
    fig.update_xaxes(tickprefix="PKR ", tickformat=",.0s")
    return fig


def order_status_pie(status_df: pd.DataFrame, height: int = 370) -> go.Figure:
    colors = [EXTENDED_STATUS_COLORS.get(s, "#7C3AED") for s in status_df["status"]]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=status_df["status"],
                values=status_df["order_count"],
                hole=0.60,
                pull=[0.02 if s == "Completed" else 0.04 for s in status_df["status"]],
                marker=dict(colors=colors, line=dict(color="#0E1329", width=2.5)),
                textinfo="label+percent",
                textfont=dict(color="#F8FAFC", size=12),
                hovertemplate="<b>%{label}</b><br>Orders: <b>%{value:,}</b><br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    _apply_theme(fig, "📦 Order Status Distribution", height)
    return fig


def discount_impact_chart(disc_df: pd.DataFrame, height: int = 370) -> go.Figure:
    fig = go.Figure()
    if disc_df.empty:
        return _apply_theme(fig, "💸 Discount Impact on Revenue", height)

    fig.add_trace(
        go.Bar(
            x=disc_df["discount_label"],
            y=disc_df["net_revenue"],
            name="Realized Net Revenue",
            marker_color="#7C3AED",
            marker_line_color="rgba(255,255,255,0.12)",
            marker_line_width=0.6,
            hovertemplate="<b>%{x} Discount</b><br>Net Revenue: <b>PKR %{y:,.0f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=disc_df["discount_label"],
            y=disc_df["discount_amount"],
            name="Discount Erosion",
            marker_color="#EC4899",
            marker_line_color="rgba(255,255,255,0.12)",
            marker_line_width=0.6,
            hovertemplate="<b>%{x} Discount</b><br>Discount Given: <b>PKR %{y:,.0f}</b><extra></extra>",
        )
    )
    fig.update_layout(barmode="stack", hovermode="x unified")
    _apply_theme(fig, "💸 Discount Tier Impact: Net Revenue vs. Erosion", height)
    fig.update_yaxes(tickprefix="PKR ", tickformat=",.0s")
    return fig


def channel_comparison_chart(ch_df: pd.DataFrame, height: int = 370) -> go.Figure:
    fig = px.bar(
        ch_df,
        x="channel",
        y="net_revenue",
        color="channel",
        color_discrete_sequence=["#22D3EE", "#EC4899"],
        text="completed_orders",
        labels={"channel": "", "net_revenue": "Net Revenue (PKR)"},
    )
    fig.update_traces(
        texttemplate="%{text:,} orders",
        textposition="outside",
        textfont=dict(color="#F8FAFC", size=12),
        marker_line_color="rgba(255,255,255,0.14)",
        marker_line_width=0.8,
        hovertemplate="<b>%{x}</b><br>Net Revenue: <b>PKR %{y:,.0f}</b><extra></extra>",
        showlegend=False,
    )
    _apply_theme(fig, "🏬 Sales Channel Comparison", height)
    fig.update_yaxes(tickprefix="PKR ", tickformat=",.0s", range=[0, max(ch_df["net_revenue"].max() * 1.18, 1)] if not ch_df.empty else None)
    return fig


def review_category_chart(cat_df: pd.DataFrame, height: int = 365) -> go.Figure:
    colors = [EXTENDED_CATEGORY_COLORS.get(c, "#C084FC") for c in cat_df["category"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=cat_df["category"],
                y=cat_df["count"],
                marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.14)", width=0.8)),
                text=[f"{c:,} ({s:.1f}%)" for c, s in zip(cat_df["count"], cat_df["share_pct"])],
                textposition="outside",
                textfont=dict(color="#F8FAFC", size=11),
                hovertemplate="<b>%{x}</b><br>Reviews: <b>%{y:,}</b><extra></extra>",
            )
        ]
    )
    _apply_theme(fig, "💬 Customer Review Classification Distribution", height)
    fig.update_yaxes(title_text="Number of Reviews", range=[0, max(cat_df["count"].max() * 1.18, 10)] if not cat_df.empty else None)
    return fig


def defect_rate_chart(defect_df: pd.DataFrame, height: int = 390) -> go.Figure:
    data = defect_df.sort_values("defect_rate_completed_pct", ascending=True)
    colors = [
        "#F43F5E" if r >= 5.0 else ("#F59E0B" if r >= 3.3 else "#22D3EE")
        for r in data["defect_rate_completed_pct"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=data["defect_rate_completed_pct"],
                y=data["product_name"],
                orientation="h",
                marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.12)", width=0.6)),
                text=[f"{r:.2f}% ({int(c)})" for r, c in zip(data["defect_rate_completed_pct"], data["defect_complaints"])],
                textposition="outside",
                textfont=dict(color="#F8FAFC", size=11),
                customdata=data[["completed_orders", "defect_rate_all_orders_pct", "category"]].values,
                hovertemplate=(
                    "<b>%{y}</b> (%{customdata[2]})<br>"
                    "Defect Rate (Completed Orders): <b>%{x:.2f}%</b><br>"
                    "Defect Rate (All Orders): %{customdata[1]:.2f}%<br>"
                    "Completed Orders: %{customdata[0]:,}<extra></extra>"
                ),
            )
        ]
    )
    _apply_theme(fig, "⚠️ Product Defect Complaint Rate (% of Completed Orders)", height)
    fig.update_xaxes(title_text="Defect Complaint Rate (%)", range=[0, max(data["defect_rate_completed_pct"].max() * 1.28, 10)])
    return fig


def complaints_heatmap_chart(classified_df: pd.DataFrame, height: int = 395) -> go.Figure:
    neg = classified_df[classified_df["predicted_category"] != "Positive Feedback"]
    if neg.empty:
        return _apply_theme(go.Figure(), "🔥 Complaints Heatmap (Product × Category)", height)

    pivot = pd.crosstab(neg["product_name"], neg["predicted_category"])
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale=[[0, "#131736"], [0.35, "#7C3AED"], [0.68, "#EC4899"], [1, "#22D3EE"]],
            text=pivot.values,
            texttemplate="%{text}",
            textfont=dict(color="#FFFFFF", size=12),
            hovertemplate="<b>%{y}</b> — %{x}<br>Complaints: <b>%{z}</b><extra></extra>",
            showscale=True,
            colorbar=dict(tickfont=dict(color="#AAB6D0")),
        )
    )
    _apply_theme(fig, "🔥 Complaint Matrix: Product × Category", height)
    return fig
