"""Comprehensive automated test suite for RetailIQ AI system.

Covers:
1. Dataset loading & duplicate handling
2. Revenue calculations & status treatment
3. Product rankings & monthly trends
4. Customer review classification & defect complaint rate
5. RAG document loading, ChromaDB persistence, citations & refusal guard
6. Multi-agent intent routing & all 8 hackathon demonstration queries
"""

from __future__ import annotations

import pandas as pd
import pytest

from agents.manager_agent import ManagerAgent
from modules.config import (
    CLASSIFIED_REVIEWS_PATH,
    INSUFFICIENT_INFO_MESSAGE,
    REVIEW_CATEGORIES,
)
from modules.data_cleaning import clean_all_datasets
from modules.rag_pipeline import RAGPipeline
from modules.review_classification import (
    HybridReviewClassifier,
    classify_reviews,
    compute_product_defect_rates,
)
from modules.sales_analysis import (
    city_performance,
    compute_kpis,
    monthly_trends,
    product_performance,
)


@pytest.fixture(scope="session")
def dataset_bundle():
    return clean_all_datasets(save_outputs=True)


@pytest.fixture(scope="session")
def classified_df(dataset_bundle):
    return classify_reviews(
        dataset_bundle["reviews"],
        dataset_bundle["orders_enriched"],
        save_outputs=True,
    )


@pytest.fixture(scope="session")
def rag_pipeline():
    return RAGPipeline()


@pytest.fixture(scope="session")
def manager_agent(dataset_bundle, classified_df, rag_pipeline):
    return ManagerAgent(dataset_bundle["orders_enriched"], classified_df, rag_pipeline)


# --- 1. Data Loading & Cleaning ---
def test_dataset_shapes_and_deduplication(dataset_bundle):
    assert len(dataset_bundle["products"]) == 12
    assert len(dataset_bundle["orders"]) == 5000
    assert len(dataset_bundle["reviews"]) == 1200
    assert dataset_bundle["report"]["anomalies"]["orders_exact_duplicates_removed"] == 15
    assert dataset_bundle["orders"]["order_id"].is_unique
    assert dataset_bundle["report"]["anomalies"]["orders_orphan_product_ids"] == 0
    assert dataset_bundle["report"]["anomalies"]["reviews_orphan_order_ids"] == 0


# --- 2. Revenue Calculations & Status Treatment ---
def test_revenue_formulas_and_status_exclusion(dataset_bundle):
    df = dataset_bundle["orders_enriched"]
    # Verify formulas on every row
    calc_gross = df["price_pkr"] * df["units"]
    calc_net = calc_gross * (1.0 - df["discount_pct"] / 100.0)
    assert (df["gross_revenue"] - calc_gross).abs().max() < 1e-6
    assert (df["net_revenue"] - calc_net).abs().max() < 1e-6

    # Cancelled & Returned MUST have zero realized revenue
    non_completed = df[df["status"] != "Completed"]
    assert (non_completed["realized_net_revenue"] == 0.0).all()

    kpis = compute_kpis(df)
    assert kpis["completed_orders"] + kpis["cancelled_orders"] + kpis["returned_orders"] == 5000
    assert abs(kpis["realized_net_revenue"] - df[df["status"] == "Completed"]["net_revenue"].sum()) < 1e-6


# --- 3. Product Ranking, Monthly Trends & Cities ---
def test_product_and_monthly_metrics(dataset_bundle):
    df = dataset_bundle["orders_enriched"]
    prod = product_performance(df)
    assert prod.iloc[0]["product_name"] == "Cooler"
    assert prod.iloc[-1]["product_name"] == "Mouse"
    assert prod.sort_values("units_sold", ascending=False).iloc[0]["product_name"] == "Keyboard"

    mon = monthly_trends(df)
    assert len(mon) == 6
    assert mon["net_revenue"].sum() == pytest.approx(compute_kpis(df)["realized_net_revenue"], rel=1e-6)

    cities = city_performance(df)
    assert len(cities) == 5
    assert set(cities["city"]) == {"Karachi", "Lahore", "Islamabad", "Multan", "Peshawar"}


# --- 4. Review Classification & Defect Rates ---
def test_review_classification_and_export(classified_df, dataset_bundle):
    assert len(classified_df) == 1200
    assert set(classified_df["predicted_category"].unique()).issubset(set(REVIEW_CATEGORIES))
    assert not classified_df["is_ambiguous"].any()
    assert CLASSIFIED_REVIEWS_PATH.exists()

    # Verify independent validation accuracy
    val = HybridReviewClassifier().validate()
    assert val["accuracy_pct"] >= 90.0

    # Defect rates
    defect_df = compute_product_defect_rates(classified_df, dataset_bundle["orders_enriched"])
    top = defect_df.iloc[0]
    assert top["product_name"] == "Earbuds"
    assert top["defect_complaints"] == 37
    assert top["defect_rate_completed_pct"] > 9.0


# --- 5. RAG Pipeline, ChromaDB Persistence & Evaluation ---
def test_rag_retrieval_citations_and_refusal(rag_pipeline):
    stats = rag_pipeline.get_index_stats()
    assert stats["documents_count"] == 6
    assert stats["chunks_count"] >= 6

    # Policy answer with citation
    res_refund = rag_pipeline.answer_question("What is the company's refund policy?")
    assert res_refund["sufficient_evidence"] is True
    assert "5-7" in res_refund["answer"]
    assert any(s["source_file"] == "Billing_Policy.txt" for s in res_refund["sources"])

    # Combined earbuds warranty + return policy case
    res_earbuds = rag_pipeline.answer_question("Can a customer replace defective earbuds after five days?")
    assert res_earbuds["sufficient_evidence"] is True
    assert "yes" in res_earbuds["answer"].lower()
    src_files = {s["source_file"] for s in res_earbuds["sources"]}
    assert "Warranty_Policy.txt" in src_files or "Return_Policy.txt" in src_files

    # Out-of-scope refusal
    res_oos = rag_pipeline.answer_question("Does the company offer international drone shipping to Mars?")
    assert res_oos["sufficient_evidence"] is False
    assert INSUFFICIENT_INFO_MESSAGE in res_oos["answer"]

    # Automated evaluation suite
    ev = rag_pipeline.evaluate_rag(save_report=True)
    assert ev["passed_cases"] == ev["total_cases"]


# --- 6. Multi-Agent Routing & All 8 Hackathon Queries ---
@pytest.mark.parametrize(
    "query,expected_agents,expected_substring",
    [
        ("Which product generated the highest revenue?", {"Manager Agent", "Data Analyst Agent"}, "Cooler"),
        ("Which product sold the highest number of units?", {"Manager Agent", "Data Analyst Agent"}, "Keyboard"),
        ("What were the monthly sales trends?", {"Manager Agent", "Data Analyst Agent"}, "Jan 2026"),
        ("Which product received the most defect complaints?", {"Manager Agent", "Classification Agent"}, "Earbuds"),
        ("What is the company's refund policy?", {"Manager Agent", "Knowledge Agent"}, "5-7"),
        ("Can a customer replace defective earbuds after five days?", {"Manager Agent", "Knowledge Agent"}, "replacement"),
        ("Which products should management investigate first?", {"Manager Agent", "Data Analyst Agent", "Classification Agent", "Recommendation Agent"}, "Earbuds"),
        ("Analyze customer complaints and recommend improvements based on company policies.", {"Manager Agent", "Data Analyst Agent", "Classification Agent", "Knowledge Agent", "Recommendation Agent"}, "Policy Reference"),
    ],
)
def test_hackathon_demo_queries(manager_agent, query, expected_agents, expected_substring):
    resp = manager_agent.handle_query(query)
    assert expected_agents.issubset(set(resp["activated_agents"]))
    assert expected_substring.lower() in resp["final_answer"].lower()
    assert len(resp["trace"]) >= 3
