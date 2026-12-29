"""Sales, revenue, product, category, city, channel, and discount analytics.

All realized revenue metrics strictly count `Completed` orders only.
`Returned` and `Cancelled` order values are computed and reported separately
to ensure transparent, non-overstated financial reporting.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd


def filter_orders(
    df: pd.DataFrame,
    cities: Optional[list[str]] = None,
    categories: Optional[list[str]] = None,
    products: Optional[list[str]] = None,
    channels: Optional[list[str]] = None,
    statuses: Optional[list[str]] = None,
    date_range: Optional[tuple[Any, Any]] = None,
) -> pd.DataFrame:
    """Apply interactive dashboard filters to enriched orders DataFrame."""
    filtered = df.copy()
    if cities:
        filtered = filtered[filtered["city"].isin(cities)]
    if categories:
        filtered = filtered[filtered["category"].isin(categories)]
    if products:
        filtered = filtered[filtered["product_name"].isin(products)]
    if channels:
        filtered = filtered[filtered["channel"].isin(channels)]
    if statuses:
        filtered = filtered[filtered["status"].isin(statuses)]
    if date_range and len(date_range) == 2 and date_range[0] is not None and date_range[1] is not None:
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1])
        filtered = filtered[(filtered["order_date"] >= start_dt) & (filtered["order_date"] <= end_dt)]
    return filtered


def compute_kpis(df: pd.DataFrame, total_products: int = 12, total_reviews: int = 0) -> dict[str, Any]:
    """Compute core executive KPIs from an enriched orders DataFrame."""
    completed = df[df["status"] == "Completed"]
    cancelled = df[df["status"] == "Cancelled"]
    returned = df[df["status"] == "Returned"]

    total_orders = int(len(df))
    completed_orders = int(len(completed))
    cancelled_orders = int(len(cancelled))
    returned_orders = int(len(returned))

    realized_gross = float(completed["gross_revenue"].sum())
    realized_net = float(completed["net_revenue"].sum())
    total_discounts = float(completed["discount_amount"].sum())
    cancelled_value = float(cancelled["net_revenue"].sum())
    returned_value = float(returned["net_revenue"].sum())
    units_sold_completed = int(completed["units"].sum())
    aov = realized_net / completed_orders if completed_orders > 0 else 0.0
    avg_discount_pct = float(completed["discount_pct"].mean()) if completed_orders > 0 else 0.0
    return_rate = (returned_orders / total_orders * 100.0) if total_orders > 0 else 0.0
    cancel_rate = (cancelled_orders / total_orders * 100.0) if total_orders > 0 else 0.0

    return {
        "total_orders": total_orders,
        "completed_orders": completed_orders,
        "cancelled_orders": cancelled_orders,
        "returned_orders": returned_orders,
        "total_products": int(df["product_id"].nunique()) if len(df) > 0 else total_products,
        "total_reviews": int(total_reviews),
        "realized_gross_revenue": realized_gross,
        "realized_net_revenue": realized_net,
        "total_discount_given": total_discounts,
        "effective_discount_rate": (total_discounts / realized_gross * 100.0) if realized_gross > 0 else 0.0,
        "avg_discount_pct": avg_discount_pct,
        "cancelled_order_value": cancelled_value,
        "returned_order_value": returned_value,
        "units_sold": units_sold_completed,
        "aov": aov,
        "return_rate_pct": return_rate,
        "cancel_rate_pct": cancel_rate,
        "completion_rate_pct": (completed_orders / total_orders * 100.0) if total_orders > 0 else 0.0,
    }


def product_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate product-level metrics (realized from Completed orders + status counts)."""
    all_counts = (
        df.groupby(["product_id", "product_name", "category", "price_pkr", "warranty_months"], as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            completed_orders=("status", lambda s: int((s == "Completed").sum())),
            returned_orders=("status", lambda s: int((s == "Returned").sum())),
            cancelled_orders=("status", lambda s: int((s == "Cancelled").sum())),
            all_units=("units", "sum"),
        )
    )
    completed = df[df["status"] == "Completed"]
    comp_agg = (
        completed.groupby("product_id", as_index=False)
        .agg(
            units_sold=("units", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            net_revenue=("net_revenue", "sum"),
            discount_amount=("discount_amount", "sum"),
            avg_discount_pct=("discount_pct", "mean"),
        )
    )
    merged = all_counts.merge(comp_agg, on="product_id", how="left").fillna(0)
    merged["units_sold"] = merged["units_sold"].astype(int)
    merged["return_rate_pct"] = np.where(
        merged["total_orders"] > 0, merged["returned_orders"] / merged["total_orders"] * 100.0, 0.0
    )
    merged["cancel_rate_pct"] = np.where(
        merged["total_orders"] > 0, merged["cancelled_orders"] / merged["total_orders"] * 100.0, 0.0
    )
    total_rev = merged["net_revenue"].sum()
    merged["revenue_share_pct"] = np.where(total_rev > 0, merged["net_revenue"] / total_rev * 100.0, 0.0)
    return merged.sort_values("net_revenue", ascending=False).reset_index(drop=True)


def category_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate realized sales and order counts by product category."""
    all_agg = (
        df.groupby("category", as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            completed_orders=("status", lambda s: int((s == "Completed").sum())),
            returned_orders=("status", lambda s: int((s == "Returned").sum())),
            cancelled_orders=("status", lambda s: int((s == "Cancelled").sum())),
            product_count=("product_id", "nunique"),
        )
    )
    comp_agg = (
        df[df["status"] == "Completed"]
        .groupby("category", as_index=False)
        .agg(
            units_sold=("units", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            net_revenue=("net_revenue", "sum"),
            discount_amount=("discount_amount", "sum"),
            avg_discount_pct=("discount_pct", "mean"),
        )
    )
    merged = all_agg.merge(comp_agg, on="category", how="left").fillna(0)
    total_rev = merged["net_revenue"].sum()
    merged["revenue_share_pct"] = np.where(total_rev > 0, merged["net_revenue"] / total_rev * 100.0, 0.0)
    merged["return_rate_pct"] = np.where(
        merged["total_orders"] > 0, merged["returned_orders"] / merged["total_orders"] * 100.0, 0.0
    )
    return merged.sort_values("net_revenue", ascending=False).reset_index(drop=True)


def monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly realized revenue, orders, units, and MoM growth."""
    all_m = (
        df.groupby(["order_month", "order_month_label"], as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            completed_orders=("status", lambda s: int((s == "Completed").sum())),
            returned_orders=("status", lambda s: int((s == "Returned").sum())),
            cancelled_orders=("status", lambda s: int((s == "Cancelled").sum())),
        )
    )
    comp_m = (
        df[df["status"] == "Completed"]
        .groupby("order_month", as_index=False)
        .agg(
            gross_revenue=("gross_revenue", "sum"),
            net_revenue=("net_revenue", "sum"),
            discount_amount=("discount_amount", "sum"),
            units_sold=("units", "sum"),
            avg_discount_pct=("discount_pct", "mean"),
        )
    )
    merged = all_m.merge(comp_m, on="order_month", how="left").fillna(0)
    merged = merged.sort_values("order_month").reset_index(drop=True)
    merged["mom_growth_pct"] = merged["net_revenue"].pct_change() * 100.0
    merged["aov"] = np.where(
        merged["completed_orders"] > 0, merged["net_revenue"] / merged["completed_orders"], 0.0
    )
    return merged


def city_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate realized sales by Pakistani city including top-selling product."""
    all_c = (
        df.groupby("city", as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            completed_orders=("status", lambda s: int((s == "Completed").sum())),
            returned_orders=("status", lambda s: int((s == "Returned").sum())),
            cancelled_orders=("status", lambda s: int((s == "Cancelled").sum())),
        )
    )
    completed = df[df["status"] == "Completed"]
    comp_c = (
        completed.groupby("city", as_index=False)
        .agg(
            units_sold=("units", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            net_revenue=("net_revenue", "sum"),
            discount_amount=("discount_amount", "sum"),
        )
    )
    merged = all_c.merge(comp_c, on="city", how="left").fillna(0)

    # Top revenue product per city
    top_prod_rev = (
        completed.groupby(["city", "product_name"], as_index=False)["net_revenue"]
        .sum()
        .sort_values(["city", "net_revenue"], ascending=[True, False])
        .drop_duplicates(subset=["city"], keep="first")
        .rename(columns={"product_name": "top_product_by_revenue", "net_revenue": "top_product_revenue"})
    )
    # Top units product per city
    top_prod_units = (
        completed.groupby(["city", "product_name"], as_index=False)["units"]
        .sum()
        .sort_values(["city", "units"], ascending=[True, False])
        .drop_duplicates(subset=["city"], keep="first")
        .rename(columns={"product_name": "top_product_by_units", "units": "top_product_units"})
    )
    merged = merged.merge(top_prod_rev, on="city", how="left").merge(top_prod_units, on="city", how="left")
    total_rev = merged["net_revenue"].sum()
    merged["revenue_share_pct"] = np.where(total_rev > 0, merged["net_revenue"] / total_rev * 100.0, 0.0)
    merged["return_rate_pct"] = np.where(
        merged["total_orders"] > 0, merged["returned_orders"] / merged["total_orders"] * 100.0, 0.0
    )
    return merged.sort_values("net_revenue", ascending=False).reset_index(drop=True)


def channel_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Compare Online vs Store channel metrics."""
    all_ch = (
        df.groupby("channel", as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            completed_orders=("status", lambda s: int((s == "Completed").sum())),
            returned_orders=("status", lambda s: int((s == "Returned").sum())),
            cancelled_orders=("status", lambda s: int((s == "Cancelled").sum())),
        )
    )
    comp_ch = (
        df[df["status"] == "Completed"]
        .groupby("channel", as_index=False)
        .agg(
            units_sold=("units", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            net_revenue=("net_revenue", "sum"),
            discount_amount=("discount_amount", "sum"),
        )
    )
    merged = all_ch.merge(comp_ch, on="channel", how="left").fillna(0)
    merged["aov"] = np.where(
        merged["completed_orders"] > 0, merged["net_revenue"] / merged["completed_orders"], 0.0
    )
    merged["return_rate_pct"] = np.where(
        merged["total_orders"] > 0, merged["returned_orders"] / merged["total_orders"] * 100.0, 0.0
    )
    return merged.sort_values("net_revenue", ascending=False).reset_index(drop=True)


def discount_impact(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize order volume, gross/net revenue, and discount erosion by discount tier."""
    completed = df[df["status"] == "Completed"]
    disc = (
        completed.groupby("discount_pct", as_index=False)
        .agg(
            completed_orders=("order_id", "count"),
            units_sold=("units", "sum"),
            gross_revenue=("gross_revenue", "sum"),
            net_revenue=("net_revenue", "sum"),
            discount_amount=("discount_amount", "sum"),
        )
        .sort_values("discount_pct")
        .reset_index(drop=True)
    )
    disc["discount_label"] = disc["discount_pct"].apply(lambda x: f"{int(x)}%")
    return disc


def status_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return order counts and potential/realized net values per status."""
    st = (
        df.groupby("status", as_index=False)
        .agg(
            order_count=("order_id", "count"),
            units=("units", "sum"),
            gross_value=("gross_revenue", "sum"),
            net_value=("net_revenue", "sum"),
        )
        .sort_values("order_count", ascending=False)
        .reset_index(drop=True)
    )
    total = st["order_count"].sum()
    st["share_pct"] = np.where(total > 0, st["order_count"] / total * 100.0, 0.0)
    return st


def generate_executive_insights(df: pd.DataFrame) -> list[str]:
    """Generate factual, data-driven executive insight bullets."""
    if df.empty:
        return ["No orders match the current filter selection."]
    kpis = compute_kpis(df)
    prod = product_performance(df)
    cat = category_performance(df)
    mon = monthly_trends(df)
    city = city_performance(df)

    insights: list[str] = []
    if not prod.empty:
        top_rev = prod.iloc[0]
        low_rev = prod.iloc[-1]
        top_units = prod.sort_values("units_sold", ascending=False).iloc[0]
        insights.append(
            f"**Top Revenue Driver:** {top_rev['product_name']} generated PKR {top_rev['net_revenue']:,.0f} "
            f"({top_rev['revenue_share_pct']:.1f}% of realized net revenue), while {low_rev['product_name']} "
            f"generated the lowest at PKR {low_rev['net_revenue']:,.0f}."
        )
        insights.append(
            f"**Volume Leader:** {top_units['product_name']} led unit volume with {int(top_units['units_sold']):,} "
            f"completed units sold (average discount {top_units['avg_discount_pct']:.1f}%)."
        )
    if not cat.empty:
        top_cat = cat.iloc[0]
        insights.append(
            f"**Leading Category:** {top_cat['category']} drove PKR {top_cat['net_revenue']:,.0f} "
            f"({top_cat['revenue_share_pct']:.1f}% share) across {int(top_cat['completed_orders']):,} completed orders."
        )
    if len(mon) >= 2:
        best_m = mon.sort_values("net_revenue", ascending=False).iloc[0]
        worst_m = mon.sort_values("net_revenue", ascending=True).iloc[0]
        insights.append(
            f"**Monthly Peak & Trough:** Revenue peaked in {best_m['order_month_label']} "
            f"(PKR {best_m['net_revenue']:,.0f}) and bottomed in {worst_m['order_month_label']} "
            f"(PKR {worst_m['net_revenue']:,.0f})."
        )
    if not city.empty:
        top_city = city.iloc[0]
        insights.append(
            f"**Top City:** {top_city['city']} contributed PKR {top_city['net_revenue']:,.0f} "
            f"({top_city['revenue_share_pct']:.1f}% share); best-selling product there was {top_city['top_product_by_revenue']}."
        )
    insights.append(
        f"**Discount & Leakage Impact:** Discounts totaled PKR {kpis['total_discount_given']:,.0f} "
        f"({kpis['effective_discount_rate']:.1f}% of gross completed revenue). Returned "
        f"(PKR {kpis['returned_order_value']:,.0f}) and cancelled (PKR {kpis['cancelled_order_value']:,.0f}) "
        f"orders are excluded from realized revenue."
    )
    return insights
