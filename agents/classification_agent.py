"""Agent 3: Classification Agent — analyzes classified customer reviews & defect rates."""

from __future__ import annotations

from typing import Any

import pandas as pd

from agents.base import AgentResult
from modules.review_classification import (
    category_complaint_breakdown,
    compute_product_defect_rates,
)


class ClassificationAgent:
    """Provides evidence-based customer feedback and defect-rate analysis."""

    name = "Classification Agent"

    def __init__(self, classified_reviews: pd.DataFrame, orders_enriched: pd.DataFrame) -> None:
        self.reviews = classified_reviews
        self.orders = orders_enriched

    def run(self, query: str) -> AgentResult:
        breakdown = category_complaint_breakdown(self.reviews)
        defect_df = compute_product_defect_rates(self.reviews, self.orders)

        total_reviews = int(len(self.reviews))
        total_defects = int((self.reviews["predicted_category"] == "Product Defect").sum())
        top_defect = defect_df.sort_values("defect_complaints", ascending=False).iloc[0]
        top_rate = defect_df.sort_values("defect_rate_completed_pct", ascending=False).iloc[0]
        top3 = defect_df.head(3)

        # Gather sample verbatim defect reviews for the #1 defective product
        sample_texts = (
            self.reviews[
                (self.reviews["product_name"] == top_rate["product_name"])
                & (self.reviews["predicted_category"] == "Product Defect")
            ]["review_text"]
            .value_counts()
            .head(5)
            .to_dict()
        )
        sample_summary = "; ".join(f'"{txt}" ({cnt}×)' for txt, cnt in sample_texts.items())

        cat_lines = [
            f"- **{r['category']}**: {int(r['count']):,} reviews ({r['share_pct']:.1f}%)"
            for _, r in breakdown.iterrows()
        ]
        top3_lines = [
            f"- **{r['product_name']}** ({r['category']}, {int(r['warranty_months'])}-mo warranty): "
            f"**{int(r['defect_complaints'])} defect complaints** | "
            f"**{r['defect_rate_completed_pct']:.2f}%** of {int(r['completed_orders'])} completed orders "
            f"({r['defect_rate_all_orders_pct']:.2f}% of {int(r['total_orders'])} all orders)"
            for _, r in top3.iterrows()
        ]

        summary = (
            f"**Customer Review Classification ({total_reviews:,} reviews):**\n"
            + "\n".join(cat_lines)
            + f"\n\n**Highest Defect Complaints & Rate:** **{top_defect['product_name']}** received the most defect "
            f"complaints (**{int(top_defect['defect_complaints'])} of {total_defects} total**, "
            f"i.e., **{top_rate['defect_rate_completed_pct']:.2f}%** of completed orders).\n\n"
            f"**Top 3 Products by Defect Complaint Rate:**\n"
            + "\n".join(top3_lines)
            + f"\n\n*Evidence from {top_rate['product_name']} defect reviews:* {sample_summary}\n"
            f"*Methodology Note:* Defect Complaint Rate uses Completed Orders as denominator "
            f"(100% of reviews correspond to Completed orders). Using order count rather than units sold "
            f"may understate per-unit failure rate when orders contain multiple units."
        )

        # Also identify top non-defect pain points (Delivery, Billing, Fulfillment)
        delivery_top = (
            self.reviews[self.reviews["predicted_category"] == "Delivery"]["review_text"]
            .value_counts().head(2).to_dict()
        )
        billing_top = (
            self.reviews[self.reviews["predicted_category"] == "Billing"]["review_text"]
            .value_counts().head(2).to_dict()
        )
        fulfill_top = (
            self.reviews[self.reviews["predicted_category"] == "Order Fulfillment"]["review_text"]
            .value_counts().head(2).to_dict()
        )

        evidence: dict[str, Any] = {
            "total_reviews": total_reviews,
            "category_breakdown": breakdown.round(2).to_dict(orient="records"),
            "top_defect_product": top_rate.to_dict(),
            "top3_defect_products": top3.round(2).to_dict(orient="records"),
            "all_defect_rates": defect_df.round(2).to_dict(orient="records"),
            "sample_defect_texts": sample_texts,
            "top_delivery_issues": delivery_top,
            "top_billing_issues": billing_top,
            "top_fulfillment_issues": fulfill_top,
        }

        tables = [
            {
                "title": "Product Defect Complaint Rates",
                "data": defect_df[
                    [
                        "product_name",
                        "category",
                        "defect_complaints",
                        "completed_orders",
                        "defect_rate_completed_pct",
                        "defect_rate_all_orders_pct",
                    ]
                ].head(6).round(2).to_dict(orient="records"),
            }
        ]

        return AgentResult(
            agent_name=self.name,
            summary=summary,
            evidence=evidence,
            sources=[
                {
                    "source_file": "outputs/classified_reviews.csv",
                    "note": f"{total_reviews:,} reviews classified via hybrid rule + TF-IDF cosine similarity pipeline",
                }
            ],
            tables=tables,
            mode="hybrid_classification",
        )
