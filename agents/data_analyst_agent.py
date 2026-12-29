"""Agent 2: Data Analyst Agent — queries cleaned sales datasets for exact metrics."""

from __future__ import annotations

from typing import Any

import pandas as pd

from agents.base import AgentResult
from modules.sales_analysis import (
    category_performance,
    channel_performance,
    city_performance,
    compute_kpis,
    discount_impact,
    monthly_trends,
    product_performance,
    status_distribution,
)


class DataAnalystAgent:
    """Computes verified numerical answers directly from cleaned sales data."""

    name = "Data Analyst Agent"

    def __init__(self, orders_enriched: pd.DataFrame) -> None:
        self.df = orders_enriched

    def run(self, query: str) -> AgentResult:
        q = query.lower()
        kpis = compute_kpis(self.df)
        prod = product_performance(self.df)
        cat = category_performance(self.df)
        mon = monthly_trends(self.df)
        city = city_performance(self.df)
        ch = channel_performance(self.df)
        disc = discount_impact(self.df)
        stat = status_distribution(self.df)

        sections: list[str] = []
        tables: list[dict[str, Any]] = []
        evidence: dict[str, Any] = {
            "kpis": kpis,
            "top_revenue_product": prod.iloc[0].to_dict() if not prod.empty else {},
            "lowest_revenue_product": prod.iloc[-1].to_dict() if not prod.empty else {},
            "top_units_product": prod.sort_values("units_sold", ascending=False).iloc[0].to_dict()
            if not prod.empty
            else {},
            "top_category": cat.iloc[0].to_dict() if not cat.empty else {},
            "top_city": city.iloc[0].to_dict() if not city.empty else {},
        }

        wants_revenue = any(k in q for k in ["highest revenue", "top product", "best product", "lowest revenue", "revenue", "sales"])
        wants_units = any(k in q for k in ["units", "volume", "most sold", "quantity", "sold the highest"])
        wants_monthly = any(k in q for k in ["month", "monthly", "trend", "growth", "over time", "january", "june"])
        wants_city = any(k in q for k in ["city", "cities", "karachi", "lahore", "islamabad", "multan", "peshawar", "region"])
        wants_category = any(k in q for k in ["category", "categories", "cooling", "kitchen", "audio", "office"])
        wants_discount = any(k in q for k in ["discount", "promo", "margin", "erosion"])
        wants_channel = any(k in q for k in ["channel", "online", "store"])
        wants_status = any(k in q for k in ["status", "cancel", "return", "completed"])

        # Highest / lowest revenue product
        if wants_revenue and not prod.empty:
            top = prod.iloc[0]
            runner = prod.iloc[1] if len(prod) > 1 else None
            low = prod.iloc[-1]
            line = (
                f"**Highest Revenue Product:** **{top['product_name']}** ({top['category']}) generated "
                f"**PKR {top['net_revenue']:,.0f}** in realized net revenue after discounts "
                f"({top['revenue_share_pct']:.1f}% share, {int(top['units_sold']):,} units sold across "
                f"{int(top['completed_orders']):,} completed orders)."
            )
            if runner is not None:
                line += f" Runner-up: **{runner['product_name']}** (PKR {runner['net_revenue']:,.0f})."
            line += f" Lowest revenue: **{low['product_name']}** (PKR {low['net_revenue']:,.0f})."
            sections.append(line)
            tables.append(
                {
                    "title": "Product Performance Summary (Completed Orders)",
                    "data": prod[["product_name", "category", "units_sold", "gross_revenue", "net_revenue", "avg_discount_pct", "revenue_share_pct"]].head(6).round(2).to_dict(orient="records"),
                }
            )

        # Units sold
        if wants_units and not prod.empty:
            u_sorted = prod.sort_values("units_sold", ascending=False)
            tu = u_sorted.iloc[0]
            tu2 = u_sorted.iloc[1] if len(u_sorted) > 1 else None
            msg = (
                f"**Highest Units Sold Product:** **{tu['product_name']}** ({tu['category']}) sold "
                f"**{int(tu['units_sold']):,} units** across {int(tu['completed_orders']):,} completed orders "
                f"(net revenue PKR {tu['net_revenue']:,.0f})."
            )
            if tu2 is not None:
                msg += f" Second highest: **{tu2['product_name']}** ({int(tu2['units_sold']):,} units)."
            sections.append(msg)
            if not tables:
                tables.append(
                    {
                        "title": "Top Products by Units Sold",
                        "data": u_sorted[["product_name", "category", "units_sold", "net_revenue"]].head(6).round(2).to_dict(orient="records"),
                    }
                )

        # Monthly trends
        if wants_monthly and not mon.empty:
            best_m = mon.sort_values("net_revenue", ascending=False).iloc[0]
            worst_m = mon.sort_values("net_revenue", ascending=True).iloc[0]
            first_m = mon.iloc[0]
            last_m = mon.iloc[-1]
            bullet_lines = [
                f"- **{r['order_month_label']}**: PKR {r['net_revenue']:,.0f} ({int(r['completed_orders']):,} completed orders, "
                + (f"MoM {r['mom_growth_pct']:+.1f}%)" if pd.notna(r["mom_growth_pct"]) else "baseline month)")
                for _, r in mon.iterrows()
            ]
            sections.append(
                f"**Monthly Sales Trends (Realized Net Revenue):**\n"
                + "\n".join(bullet_lines)
                + f"\n\nPeak month: **{best_m['order_month_label']}** (PKR {best_m['net_revenue']:,.0f}). "
                f"Lowest month: **{worst_m['order_month_label']}** (PKR {worst_m['net_revenue']:,.0f}). "
                f"Period shift ({first_m['order_month_label']} → {last_m['order_month_label']}): "
                f"{((last_m['net_revenue'] - first_m['net_revenue']) / first_m['net_revenue'] * 100.0):+.1f}%."
            )
            evidence["monthly_trends"] = mon.round(2).to_dict(orient="records")
            tables.append(
                {
                    "title": "Monthly Revenue & Orders",
                    "data": mon[["order_month_label", "completed_orders", "units_sold", "gross_revenue", "net_revenue", "mom_growth_pct"]].round(2).to_dict(orient="records"),
                }
            )

        # City
        if wants_city and not city.empty:
            c_lines = [
                f"- **{r['city']}**: PKR {r['net_revenue']:,.0f} ({r['revenue_share_pct']:.1f}% share; top product: {r['top_product_by_revenue']})"
                for _, r in city.iterrows()
            ]
            sections.append("**City-Wise Realized Revenue:**\n" + "\n".join(c_lines))
            evidence["city_performance"] = city.round(2).to_dict(orient="records")

        # Category
        if wants_category and not cat.empty:
            cat_lines = [
                f"- **{r['category']}**: PKR {r['net_revenue']:,.0f} ({r['revenue_share_pct']:.1f}% share, {int(r['units_sold']):,} units)"
                for _, r in cat.iterrows()
            ]
            sections.append("**Category Performance:**\n" + "\n".join(cat_lines))

        # Discount
        if wants_discount and not disc.empty:
            sections.append(
                f"**Discount Impact:** Total discounts on completed orders reached **PKR {kpis['total_discount_given']:,.0f}** "
                f"({kpis['effective_discount_rate']:.1f}% of gross revenue PKR {kpis['realized_gross_revenue']:,.0f}). "
                f"Average order discount is **{kpis['avg_discount_pct']:.1f}%**."
            )

        # Channel
        if wants_channel and not ch.empty:
            ch_lines = [
                f"- **{r['channel']}**: PKR {r['net_revenue']:,.0f} ({int(r['completed_orders']):,} completed orders, AOV PKR {r['aov']:,.0f})"
                for _, r in ch.iterrows()
            ]
            sections.append("**Sales Channel Performance:**\n" + "\n".join(ch_lines))

        # Status
        if wants_status and not stat.empty:
            st_lines = [
                f"- **{r['status']}**: {int(r['order_count']):,} orders ({r['share_pct']:.1f}%), value PKR {r['net_value']:,.0f}"
                for _, r in stat.iterrows()
            ]
            sections.append("**Order Status Breakdown:**\n" + "\n".join(st_lines))

        # Default executive snapshot if query is broad (e.g. "investigate", "overview")
        if not sections:
            top = prod.iloc[0] if not prod.empty else None
            tu = prod.sort_values("units_sold", ascending=False).iloc[0] if not prod.empty else None
            sections.append(
                f"**Overall Sales Snapshot:** Realized net revenue (Completed orders only) is "
                f"**PKR {kpis['realized_net_revenue']:,.0f}** across **{kpis['completed_orders']:,} completed orders** "
                f"(out of {kpis['total_orders']:,} valid unique orders; {kpis['returned_orders']:,} returned worth "
                f"PKR {kpis['returned_order_value']:,.0f}; {kpis['cancelled_orders']:,} cancelled worth "
                f"PKR {kpis['cancelled_order_value']:,.0f}). "
                + (
                    f"Top revenue product is **{top['product_name']}** (PKR {top['net_revenue']:,.0f}), "
                    f"and highest volume product is **{tu['product_name']}** ({int(tu['units_sold']):,} units)."
                    if top is not None and tu is not None
                    else ""
                )
            )
            evidence["product_table"] = prod.round(2).to_dict(orient="records")

        return AgentResult(
            agent_name=self.name,
            summary="\n\n".join(sections),
            evidence=evidence,
            sources=[{"source_file": "outputs/orders_enriched.csv", "note": "5,000 deduplicated orders joined with products.csv (Completed orders realized)"}],
            tables=tables,
            mode="deterministic_pandas",
        )
