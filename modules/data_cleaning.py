"""Data loading, validation, cleaning, and audit-reporting pipeline.

Keeps raw CSV files in `data/` completely untouched and writes cleaned,
validated artifacts to `outputs/`.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from modules.config import (
    CLEAN_ORDERS_PATH,
    CLEAN_PRODUCTS_PATH,
    CLEAN_REVIEWS_PATH,
    CLEANING_REPORT_PATH,
    MERGED_ORDERS_PATH,
    RAW_EXAMPLES_PATH,
    RAW_ORDERS_PATH,
    RAW_PRODUCTS_PATH,
    RAW_REVIEWS_PATH,
    ensure_directories,
)

EXPECTED_PRODUCT_COLS = ["product_id", "product_name", "category", "price_pkr"]
EXPECTED_ORDER_COLS = [
    "order_id",
    "order_date",
    "city",
    "product_id",
    "units",
    "discount_pct",
    "channel",
    "status",
]
EXPECTED_REVIEW_COLS = ["review_id", "order_id", "review_text"]
VALID_STATUSES = {"Completed", "Cancelled", "Returned"}


def _validate_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset '{name}' is missing required columns: {missing}")


def clean_all_datasets(save_outputs: bool = True) -> dict[str, Any]:
    """Load, validate, clean, and enrich raw retail datasets.

    Duplicate handling logic for `orders.csv`:
    - First identifies exact duplicate rows across all columns.
    - Next checks for repeated `order_id` keys where attribute values differ
      (conflicting duplicates). Conflicting duplicates are flagged in the audit
      report instead of silently discarded; exact repeats keep the first record.
    """
    ensure_directories()

    products_raw = pd.read_csv(RAW_PRODUCTS_PATH, encoding="utf-8-sig")
    orders_raw = pd.read_csv(RAW_ORDERS_PATH, encoding="utf-8-sig")
    reviews_raw = pd.read_csv(RAW_REVIEWS_PATH, encoding="utf-8-sig")

    _validate_columns(products_raw, EXPECTED_PRODUCT_COLS, "products.csv")
    _validate_columns(orders_raw, EXPECTED_ORDER_COLS, "orders.csv")
    _validate_columns(reviews_raw, EXPECTED_REVIEW_COLS, "reviews.csv")

    report: dict[str, Any] = {
        "raw_shapes": {
            "products": list(products_raw.shape),
            "orders": list(orders_raw.shape),
            "reviews": list(reviews_raw.shape),
        },
        "missing_values_raw": {
            "products": products_raw.isna().sum().to_dict(),
            "orders": orders_raw.isna().sum().to_dict(),
            "reviews": reviews_raw.isna().sum().to_dict(),
        },
        "optional_files_present": {
            "examples_csv": RAW_EXAMPLES_PATH.exists(),
        },
        "cleaning_decisions": [],
        "anomalies": {},
    }

    # --- 1. Clean Products ---
    products = products_raw.copy()
    products["product_id"] = pd.to_numeric(products["product_id"], errors="coerce").astype("Int64")
    products["product_name"] = products["product_name"].astype(str).str.strip()
    products["category"] = products["category"].astype(str).str.strip()
    products["price_pkr"] = pd.to_numeric(products["price_pkr"], errors="coerce")

    prod_dups = int(products.duplicated(subset=["product_id"]).sum())
    prod_invalid = int(
        products["product_id"].isna().sum()
        + (products["price_pkr"].isna() | (products["price_pkr"] <= 0)).sum()
    )
    if prod_dups > 0:
        products = products.drop_duplicates(subset=["product_id"], keep="first")
    products = products.dropna(subset=["product_id", "price_pkr"])
    products = products[products["price_pkr"] > 0].copy()
    products["product_id"] = products["product_id"].astype(int)
    products["price_pkr"] = products["price_pkr"].astype(float)

    # Warranty metadata directly from Product_Catalog.txt
    products["warranty_months"] = products["category"].apply(
        lambda c: 6 if str(c).strip().lower() == "audio" else 12
    )
    report["anomalies"]["products_duplicate_ids"] = prod_dups
    report["anomalies"]["products_invalid_rows"] = prod_invalid

    # --- 2. Clean Orders ---
    orders = orders_raw.copy()
    orders["city"] = orders["city"].astype(str).str.strip().str.title()
    orders["channel"] = orders["channel"].astype(str).str.strip().str.title()
    orders["status"] = orders["status"].astype(str).str.strip().str.title()
    orders["order_id"] = pd.to_numeric(orders["order_id"], errors="coerce")
    orders["product_id"] = pd.to_numeric(orders["product_id"], errors="coerce")
    orders["units"] = pd.to_numeric(orders["units"], errors="coerce")
    orders["discount_pct"] = pd.to_numeric(orders["discount_pct"], errors="coerce")
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")

    # Duplicate audit: exact vs conflicting order_id duplicates
    exact_dup_mask = orders.duplicated(keep="first")
    exact_dup_count = int(exact_dup_mask.sum())
    dup_order_ids_all = sorted(
        orders.loc[orders.duplicated(subset=["order_id"], keep=False), "order_id"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    orders_no_exact = orders.drop_duplicates(keep="first").copy()
    conflicting_dup_ids = sorted(
        orders_no_exact.loc[
            orders_no_exact.duplicated(subset=["order_id"], keep=False), "order_id"
        ]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    removed_dup_rows = orders.loc[exact_dup_mask, ["order_id", "order_date", "city", "product_id", "units", "discount_pct", "status"]].copy()
    removed_dup_status_counts = removed_dup_rows["status"].value_counts().to_dict()

    # Keep deduplicated orders; if conflicting duplicates ever existed, log them
    orders = orders_no_exact.copy()
    if conflicting_dup_ids:
        report["cleaning_decisions"].append(
            f"Flagged {len(conflicting_dup_ids)} conflicting duplicate order_id(s) for manual review: {conflicting_dup_ids[:10]}"
        )
    if exact_dup_count > 0:
        report["cleaning_decisions"].append(
            f"Removed {exact_dup_count} exact duplicate order record(s) matching duplicate order_id keys "
            f"(IDs: {dup_order_ids_all}; statuses: {removed_dup_status_counts})."
        )

    # Validation checks
    invalid_dates = int(orders["order_date"].isna().sum())
    invalid_units = int((orders["units"].isna() | (orders["units"] <= 0)).sum())
    invalid_discounts = int(
        (orders["discount_pct"].isna() | (orders["discount_pct"] < 0) | (orders["discount_pct"] > 100)).sum()
    )
    invalid_status = int((~orders["status"].isin(VALID_STATUSES)).sum())
    valid_product_ids = set(products["product_id"].tolist())
    orphan_product_ids = int((~orders["product_id"].isin(valid_product_ids)).sum())

    orders = orders.dropna(subset=["order_id", "product_id", "order_date", "units", "discount_pct"])
    orders = orders[
        (orders["units"] > 0)
        & (orders["discount_pct"] >= 0)
        & (orders["discount_pct"] <= 100)
        & (orders["status"].isin(VALID_STATUSES))
        & (orders["product_id"].isin(valid_product_ids))
    ].copy()

    orders["order_id"] = orders["order_id"].astype(int)
    orders["product_id"] = orders["product_id"].astype(int)
    orders["units"] = orders["units"].astype(int)
    orders["discount_pct"] = orders["discount_pct"].astype(float)
    orders = orders.sort_values("order_id").reset_index(drop=True)

    report["anomalies"].update(
        {
            "orders_exact_duplicates_removed": exact_dup_count,
            "orders_duplicate_ids": dup_order_ids_all,
            "orders_duplicate_status_breakdown": removed_dup_status_counts,
            "orders_conflicting_duplicate_ids": conflicting_dup_ids,
            "orders_invalid_dates": invalid_dates,
            "orders_invalid_units": invalid_units,
            "orders_invalid_discounts": invalid_discounts,
            "orders_invalid_status": invalid_status,
            "orders_orphan_product_ids": orphan_product_ids,
        }
    )

    # --- 3. Clean Reviews ---
    reviews = reviews_raw.copy()
    reviews["review_id"] = pd.to_numeric(reviews["review_id"], errors="coerce")
    reviews["order_id"] = pd.to_numeric(reviews["order_id"], errors="coerce")
    reviews["review_text"] = reviews["review_text"].astype(str).str.strip()

    rev_dups = int(reviews.duplicated(subset=["review_id"]).sum())
    rev_empty = int((reviews["review_text"] == "").sum())
    valid_order_ids = set(orders["order_id"].tolist())
    orphan_order_ids = int((~reviews["order_id"].isin(valid_order_ids)).sum())

    if rev_dups > 0:
        reviews = reviews.drop_duplicates(subset=["review_id"], keep="first")
    reviews = reviews.dropna(subset=["review_id", "order_id"])
    reviews = reviews[(reviews["review_text"] != "") & (reviews["order_id"].isin(valid_order_ids))].copy()
    reviews["review_id"] = reviews["review_id"].astype(int)
    reviews["order_id"] = reviews["order_id"].astype(int)
    reviews = reviews.sort_values("review_id").reset_index(drop=True)

    report["anomalies"].update(
        {
            "reviews_duplicate_ids": rev_dups,
            "reviews_empty_text": rev_empty,
            "reviews_orphan_order_ids": orphan_order_ids,
            "reviews_unique_texts": int(reviews["review_text"].nunique()),
        }
    )

    # --- 4. Enrich Orders with Product Info & Revenue Metrics ---
    orders_enriched = orders.merge(
        products[["product_id", "product_name", "category", "price_pkr", "warranty_months"]],
        on="product_id",
        how="left",
        validate="many_to_one",
    )
    orders_enriched["gross_revenue"] = orders_enriched["price_pkr"] * orders_enriched["units"]
    orders_enriched["net_revenue"] = orders_enriched["gross_revenue"] * (
        1.0 - orders_enriched["discount_pct"] / 100.0
    )
    orders_enriched["discount_amount"] = orders_enriched["gross_revenue"] - orders_enriched["net_revenue"]
    # Realized revenue strictly counts Completed orders only.
    # Cancelled orders are unrealized; Returned orders are reversed/refunded.
    orders_enriched["realized_gross_revenue"] = orders_enriched["gross_revenue"].where(
        orders_enriched["status"] == "Completed", 0.0
    )
    orders_enriched["realized_net_revenue"] = orders_enriched["net_revenue"].where(
        orders_enriched["status"] == "Completed", 0.0
    )
    orders_enriched["order_month"] = orders_enriched["order_date"].dt.to_period("M").astype(str)
    orders_enriched["order_month_label"] = orders_enriched["order_date"].dt.strftime("%b %Y")

    # Reviewed order status audit
    rev_status_check = reviews.merge(
        orders[["order_id", "status"]], on="order_id", how="left"
    )["status"].value_counts().to_dict()
    report["reviewed_order_statuses"] = rev_status_check

    report["clean_shapes"] = {
        "products": list(products.shape),
        "orders": list(orders.shape),
        "reviews": list(reviews.shape),
        "orders_enriched": list(orders_enriched.shape),
    }
    report["date_range"] = {
        "min_date": orders["order_date"].min().strftime("%Y-%m-%d"),
        "max_date": orders["order_date"].max().strftime("%Y-%m-%d"),
        "unique_days": int(orders["order_date"].nunique()),
        "months": sorted(orders_enriched["order_month"].unique().tolist()),
    }
    report["revenue_assumptions"] = {
        "Completed": "Included in Realized Gross & Realized Net Revenue.",
        "Cancelled": "Excluded from Realized Revenue (tracked separately as cancelled order value).",
        "Returned": "Excluded from Realized Revenue to avoid overstating net sales (tracked separately as returned order value).",
        "formula_gross": "Gross Revenue = Product Price (PKR) * Units",
        "formula_net": "Revenue After Discount = Gross Revenue * (1 - Discount Percentage / 100)",
    }
    report["cleaning_decisions"].append(
        "Joined orders with products on product_id (many-to-one validated); computed Gross Revenue, "
        "Discount Amount, Revenue After Discount, and status-adjusted Realized Revenue."
    )
    report["cleaning_decisions"].append(
        f"Verified all {len(reviews)} reviews reference valid orders (statuses: {rev_status_check}) "
        f"and all {len(orders)} orders reference valid product IDs."
    )
    if not RAW_EXAMPLES_PATH.exists():
        report["cleaning_decisions"].append(
            "Note: examples.csv and README.txt were not present in the uploaded archive; "
            "review classification uses a documented hybrid prototype-TF-IDF + rule-based pipeline."
        )

    if save_outputs:
        products.to_csv(CLEAN_PRODUCTS_PATH, index=False)
        orders_out = orders.copy()
        orders_out["order_date"] = orders_out["order_date"].dt.strftime("%Y-%m-%d")
        orders_out.to_csv(CLEAN_ORDERS_PATH, index=False)
        reviews.to_csv(CLEAN_REVIEWS_PATH, index=False)
        enriched_out = orders_enriched.copy()
        enriched_out["order_date"] = enriched_out["order_date"].dt.strftime("%Y-%m-%d")
        enriched_out.to_csv(MERGED_ORDERS_PATH, index=False)
        with open(CLEANING_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

    return {
        "products": products,
        "orders": orders,
        "reviews": reviews,
        "orders_enriched": orders_enriched,
        "report": report,
    }


def load_clean_datasets(auto_build: bool = True) -> dict[str, Any]:
    """Load cleaned datasets from `outputs/`, building them if absent."""
    if not (
        CLEAN_PRODUCTS_PATH.exists()
        and CLEAN_ORDERS_PATH.exists()
        and CLEAN_REVIEWS_PATH.exists()
        and MERGED_ORDERS_PATH.exists()
        and CLEANING_REPORT_PATH.exists()
    ):
        if auto_build:
            return clean_all_datasets(save_outputs=True)
        raise FileNotFoundError("Cleaned datasets not found. Run clean_all_datasets() first.")

    products = pd.read_csv(CLEAN_PRODUCTS_PATH)
    orders = pd.read_csv(CLEAN_ORDERS_PATH, parse_dates=["order_date"])
    reviews = pd.read_csv(CLEAN_REVIEWS_PATH)
    orders_enriched = pd.read_csv(MERGED_ORDERS_PATH, parse_dates=["order_date"])
    with open(CLEANING_REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)

    return {
        "products": products,
        "orders": orders,
        "reviews": reviews,
        "orders_enriched": orders_enriched,
        "report": report,
    }


if __name__ == "__main__":
    result = clean_all_datasets(save_outputs=True)
    print(json.dumps(result["report"], indent=2))
