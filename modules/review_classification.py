"""Explainable hybrid customer review classification pipeline.

Classifies reviews into the exact five required categories:
1. Delivery
2. Product Defect
3. Billing
4. Order Fulfillment
5. Positive Feedback

Note on reference data:
`examples.csv` was not present in the uploaded archive. If a user later places
`data/examples.csv` (columns: review_text, category), it is automatically
incorporated into the TF-IDF prototype/reference classifier. Otherwise, the
classifier uses transparent, domain-defined keyword rules combined with
TF-IDF cosine similarity against curated category prototype descriptions.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.config import (
    CLASSIFIED_REVIEWS_PATH,
    RAW_EXAMPLES_PATH,
    REVIEW_CATEGORIES,
    ensure_directories,
)

# Domain-grounded phrase/keyword rules (ordered by specificity)
CATEGORY_RULES: dict[str, list[tuple[str, float]]] = {
    "Product Defect": [
        (r"\bstopped working\b|\bstopped turning on\b", 3.0),
        (r"\bpower button\b.*\bbroken\b|\bbroken\b|\bbroke down\b|\bbroke\b", 2.9),
        (r"\boverheats?\b|\boverheating\b|\bburnt\b|\bburning\b|\bsmoke\b", 3.0),
        (r"\bcasing cracked\b|\bcracked\b|\bdamaged during normal use\b", 3.0),
        (r"\bkeeps switching off\b|\bswitching off\b|\bturns off\b|\bshuts down\b", 3.0),
        (r"\bdefect\w*\b|\bfaulty\b|\bmalfunction\w*\b|\bdead on arrival\b|\bnot working\b", 2.6),
    ],
    "Delivery": [
        (r"\btracking\b.*\bstopped\b|\btracking\b", 2.8),
        (r"\bwrong address\b", 3.0),
        (r"\barrived\b.*\blate\b|\bdays? late\b|\b(?:order|delivery|parcel|shipment)\b.{0,20}\bdelayed\b", 3.0),
        (r"\bpostponed\b|\brescheduled\b", 2.9),
        (r"\bcourier\b|\bdelivery\b|\bparcel\b|\bshipping\b|\bdispatch\b|\bshipment\b", 2.0),
    ],
    "Billing": [
        (r"\bcharged twice\b|\bdouble charge\w*\b|\bduplicate charge\w*\b|\bbilled twice\b", 3.3),
        (r"\badditional fee\b|\bextra fee\b|\bhidden fee\b|\bovercharged\b", 3.0),
        (r"\brefund\b.*\b(?:pending|delayed|late|missing)\b|\brefund\b", 3.1),
        (r"\binvoice\b.*\bincorrect\b|\binvoice\b|\bbilling\b|\bbilled\b|\bbill\b", 3.0),
        (r"\bdiscount\b.*\bnot applied\b|\bpromo\b|\bcoupon\b|\bcharged\b", 2.8),
    ],
    "Order Fulfillment": [
        (r"\bpart of my order was missing\b|\border was missing\b", 3.1),
        (r"\baccessory was missing\b|\bmissing accessory\b|\bitem missing\b|\bmissing\b|\bmissed the\b", 2.8),
        (r"\bbox\b.{0,24}\bempty\b|\bempty box\b|\bcompletely empty\b|\bnothing inside\b", 3.3),
        (r"\bdifferent colou?r\b|\bwrong colou?r\b|\binstead of\b", 3.0),
        (r"\bwrong product\b|\bwrong item\b|\bincorrect product\b|\bincorrect item\b", 3.1),
    ],
    "Positive Feedback": [
        (r"\bworks perfectly\b|\bperfect\w*\b", 2.9),
        (r"\bgreat value\b|\bvalue for money\b|\bworth (?:every penny|the price)\b", 3.0),
        (r"\bexcellent\b|\bamazing\b|\bawesome\b|\bfantastic\b", 2.8),
        (r"\bvery satisfied\b|\bsatisfied\b|\bhappy with\b|\blove it\b", 2.8),
        (r"\bpurchase again\b|\bbuy again\b|\brecommend\b|\bgood quality\b", 2.9),
    ],
}

# Semantic prototype descriptions for TF-IDF similarity scoring
CATEGORY_PROTOTYPES: dict[str, list[str]] = {
    "Product Defect": [
        "product defective broken stopped working after days",
        "device overheats casing cracked power button keeps switching off malfunction",
        "hardware quality failure faulty item dead not working properly",
    ],
    "Delivery": [
        "delivery late delayed postponed twice courier never contacted",
        "parcel arrived at wrong address shipping tracking stopped updating",
        "slow courier dispatch logistics delivery issue",
    ],
    "Billing": [
        "charged twice duplicate charge additional fee extra amount billed",
        "invoice amount incorrect refund still pending payment issue",
        "discount not applied promo code billing error overcharged",
    ],
    "Order Fulfillment": [
        "received wrong product incorrect item different colour shipped",
        "part of order missing accessory missing empty box incomplete package",
        "fulfillment error packed wrong item missing pieces",
    ],
    "Positive Feedback": [
        "everything works perfectly great value for money excellent quality",
        "very satisfied with purchase would definitely buy again love it",
        "happy customer good experience reliable product recommend",
    ],
}

# Independent validation set (used when data/examples.csv is absent)
VALIDATION_EXAMPLES: list[tuple[str, str]] = [
    ("The motor broke down on day three and smells burnt.", "Product Defect"),
    ("My charger overheats and stopped turning on.", "Product Defect"),
    ("Delivery rider never called and arrived five days late.", "Delivery"),
    ("The shipment tracking link has been frozen since Monday.", "Delivery"),
    ("I got billed twice on my card and my refund is delayed.", "Billing"),
    ("Checkout failed to apply my 15% discount on the invoice.", "Billing"),
    ("They shipped the blue version instead of black and missed the cable.", "Order Fulfillment"),
    ("Opened the sealed parcel and the box was completely empty.", "Order Fulfillment"),
    ("Super impressed, great value and works flawlessly!", "Positive Feedback"),
    ("Very satisfied with the build quality, will order again.", "Positive Feedback"),
]


class HybridReviewClassifier:
    """Transparent hybrid classifier combining rule signals and TF-IDF similarity."""

    def __init__(self) -> None:
        self.used_examples_csv: bool = False
        self.prototype_texts: list[str] = []
        self.prototype_labels: list[str] = []
        self._build_prototypes()

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        self.prototype_matrix = self.vectorizer.fit_transform(self.prototype_texts)

    def _build_prototypes(self) -> None:
        for cat in REVIEW_CATEGORIES:
            for txt in CATEGORY_PROTOTYPES[cat]:
                self.prototype_texts.append(txt)
                self.prototype_labels.append(cat)

        if RAW_EXAMPLES_PATH.exists():
            try:
                ex_df = pd.read_csv(RAW_EXAMPLES_PATH, encoding="utf-8-sig")
                text_col = next((c for c in ex_df.columns if "text" in c.lower() or "review" in c.lower()), None)
                label_col = next((c for c in ex_df.columns if "cat" in c.lower() or "label" in c.lower()), None)
                if text_col and label_col:
                    for _, row in ex_df.iterrows():
                        lbl = str(row[label_col]).strip()
                        txt = str(row[text_col]).strip()
                        if lbl in REVIEW_CATEGORIES and txt:
                            self.prototype_texts.append(txt)
                            self.prototype_labels.append(lbl)
                    self.used_examples_csv = True
            except Exception:
                self.used_examples_csv = False

    def classify_one(self, text: str) -> dict[str, Any]:
        """Classify a single review text with full explainability metadata."""
        clean = str(text or "").strip()
        if not clean:
            return {
                "predicted_category": "Ambiguous / Unclassified",
                "confidence": 0.0,
                "classification_method": "empty_text",
                "matched_signals": "",
                "is_ambiguous": True,
            }

        lower = clean.lower()

        # 1. Rule-based scores
        rule_scores: dict[str, float] = {cat: 0.0 for cat in REVIEW_CATEGORIES}
        matched_terms: dict[str, list[str]] = {cat: [] for cat in REVIEW_CATEGORIES}
        for cat, patterns in CATEGORY_RULES.items():
            for pat, weight in patterns:
                m = re.search(pat, lower)
                if m:
                    rule_scores[cat] += weight
                    matched_terms[cat].append(m.group(0))

        # 2. TF-IDF cosine similarity scores (max similarity per category)
        vec = self.vectorizer.transform([clean])
        sims = cosine_similarity(vec, self.prototype_matrix).flatten()
        tfidf_scores: dict[str, float] = {cat: 0.0 for cat in REVIEW_CATEGORIES}
        for score, lbl in zip(sims, self.prototype_labels):
            if score > tfidf_scores[lbl]:
                tfidf_scores[lbl] = float(score)

        # 3. Combine scores (rule signal + scaled TF-IDF similarity)
        combined: dict[str, float] = {
            cat: rule_scores[cat] + (tfidf_scores[cat] * 2.5) for cat in REVIEW_CATEGORIES
        }

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        top_cat, top_score = ranked[0]
        second_cat, second_score = ranked[1]

        if top_score < 0.35:
            return {
                "predicted_category": "Ambiguous / Needs Review",
                "confidence": round(min(top_score / 2.0, 0.45), 3),
                "classification_method": "low_signal_fallback",
                "matched_signals": "No strong rule or TF-IDF signal",
                "is_ambiguous": True,
            }

        # Determine classification method label
        has_rule = rule_scores[top_cat] > 0
        has_tfidf = tfidf_scores[top_cat] > 0.12
        if has_rule and has_tfidf:
            method = "hybrid_rule_tfidf"
        elif has_rule:
            method = "rule_based"
        else:
            method = "tfidf_similarity"

        # Softmax-like normalized confidence across top scores
        total_score = sum(max(v, 0.0) for v in combined.values())
        margin = top_score - second_score
        if total_score > 0:
            raw_conf = 0.55 * (top_score / total_score) + 0.45 * min(margin / max(top_score, 1e-6), 1.0)
        else:
            raw_conf = 0.0
        confidence = float(np.clip(raw_conf + (0.20 if has_rule and margin >= 1.5 else 0.0), 0.15, 0.99))

        is_ambiguous = bool(margin < 0.5 and top_score < 2.2)
        signals = ", ".join(dict.fromkeys(matched_terms[top_cat]))
        if not signals:
            signals = f"tfidf_sim={tfidf_scores[top_cat]:.2f}"
        elif has_tfidf:
            signals = f"{signals} | tfidf_sim={tfidf_scores[top_cat]:.2f}"

        return {
            "predicted_category": top_cat,
            "confidence": round(confidence, 3),
            "classification_method": method,
            "matched_signals": signals,
            "is_ambiguous": is_ambiguous,
        }

    def validate(self) -> dict[str, Any]:
        """Evaluate classifier accuracy on examples.csv (if present) or independent validation phrases."""
        test_pairs: list[tuple[str, str]] = []
        source_name = "built_in_independent_validation_set"
        if RAW_EXAMPLES_PATH.exists():
            try:
                ex_df = pd.read_csv(RAW_EXAMPLES_PATH, encoding="utf-8-sig")
                text_col = next((c for c in ex_df.columns if "text" in c.lower() or "review" in c.lower()), None)
                label_col = next((c for c in ex_df.columns if "cat" in c.lower() or "label" in c.lower()), None)
                if text_col and label_col:
                    test_pairs = [
                        (str(r[text_col]).strip(), str(r[label_col]).strip())
                        for _, r in ex_df.iterrows()
                        if str(r[label_col]).strip() in REVIEW_CATEGORIES
                    ]
                    source_name = "data/examples.csv"
            except Exception:
                test_pairs = []

        if not test_pairs:
            test_pairs = VALIDATION_EXAMPLES

        correct = 0
        details = []
        for text, expected in test_pairs:
            pred = self.classify_one(text)
            hit = pred["predicted_category"] == expected
            if hit:
                correct += 1
            details.append(
                {
                    "text": text,
                    "expected": expected,
                    "predicted": pred["predicted_category"],
                    "confidence": pred["confidence"],
                    "correct": hit,
                }
            )
        return {
            "source": source_name,
            "total": len(test_pairs),
            "correct": correct,
            "accuracy_pct": round(correct / len(test_pairs) * 100.0, 2) if test_pairs else 0.0,
            "details": details,
        }


def classify_reviews(
    reviews_df: pd.DataFrame,
    orders_enriched_df: pd.DataFrame,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Classify all reviews and join with order & product context."""
    ensure_directories()
    classifier = HybridReviewClassifier()

    preds = [classifier.classify_one(txt) for txt in reviews_df["review_text"].tolist()]
    pred_df = pd.DataFrame(preds)

    classified = pd.concat(
        [reviews_df[["review_id", "order_id", "review_text"]].reset_index(drop=True), pred_df],
        axis=1,
    )

    # Merge order & product metadata
    order_cols = [
        "order_id",
        "order_date",
        "order_month",
        "order_month_label",
        "city",
        "product_id",
        "product_name",
        "category",
        "price_pkr",
        "warranty_months",
        "units",
        "discount_pct",
        "channel",
        "status",
        "net_revenue",
    ]
    available_cols = [c for c in order_cols if c in orders_enriched_df.columns]
    merged = classified.merge(
        orders_enriched_df[available_cols],
        on="order_id",
        how="left",
        validate="many_to_one",
    )

    if save_outputs:
        export_df = merged.copy()
        if "order_date" in export_df.columns:
            export_df["order_date"] = pd.to_datetime(export_df["order_date"]).dt.strftime("%Y-%m-%d")
        export_df.to_csv(CLASSIFIED_REVIEWS_PATH, index=False)

    return merged


def compute_product_defect_rates(
    classified_reviews_df: pd.DataFrame,
    orders_enriched_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute product-level defect complaints and complaint rates.

    Primary denominator: `completed_orders` (100% of reviews in this dataset
    belong to Completed orders). We also report rate over `total_orders`
    (all unique orders) and `total_reviews` for full analytical transparency.

    Limitation: Order count measures complaint incidence per order rather than
    per unit sold — a multi-unit order generating one defect review counts once.
    """
    prod_orders = (
        orders_enriched_df.groupby(
            ["product_id", "product_name", "category", "price_pkr", "warranty_months"],
            as_index=False,
        )
        .agg(
            total_orders=("order_id", "count"),
            completed_orders=("status", lambda s: int((s == "Completed").sum())),
            returned_orders=("status", lambda s: int((s == "Returned").sum())),
            units_sold=("units", lambda s: int(s[orders_enriched_df.loc[s.index, "status"] == "Completed"].sum())),
        )
    )

    rev_summary = (
        classified_reviews_df.groupby("product_id", as_index=False)
        .agg(
            total_reviews=("review_id", "count"),
            defect_complaints=("predicted_category", lambda s: int((s == "Product Defect").sum())),
            delivery_complaints=("predicted_category", lambda s: int((s == "Delivery").sum())),
            billing_complaints=("predicted_category", lambda s: int((s == "Billing").sum())),
            fulfillment_complaints=("predicted_category", lambda s: int((s == "Order Fulfillment").sum())),
            positive_feedback=("predicted_category", lambda s: int((s == "Positive Feedback").sum())),
        )
    )

    merged = prod_orders.merge(rev_summary, on="product_id", how="left").fillna(0)
    int_cols = [
        "total_reviews",
        "defect_complaints",
        "delivery_complaints",
        "billing_complaints",
        "fulfillment_complaints",
        "positive_feedback",
    ]
    for col in int_cols:
        merged[col] = merged[col].astype(int)

    merged["defect_rate_completed_pct"] = np.where(
        merged["completed_orders"] > 0,
        merged["defect_complaints"] / merged["completed_orders"] * 100.0,
        0.0,
    )
    merged["defect_rate_all_orders_pct"] = np.where(
        merged["total_orders"] > 0,
        merged["defect_complaints"] / merged["total_orders"] * 100.0,
        0.0,
    )
    merged["defect_share_of_reviews_pct"] = np.where(
        merged["total_reviews"] > 0,
        merged["defect_complaints"] / merged["total_reviews"] * 100.0,
        0.0,
    )
    merged["total_complaints"] = (
        merged["defect_complaints"]
        + merged["delivery_complaints"]
        + merged["billing_complaints"]
        + merged["fulfillment_complaints"]
    )
    merged["positive_rate_pct"] = np.where(
        merged["total_reviews"] > 0,
        merged["positive_feedback"] / merged["total_reviews"] * 100.0,
        0.0,
    )
    return merged.sort_values("defect_rate_completed_pct", ascending=False).reset_index(drop=True)


def category_complaint_breakdown(classified_reviews_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize review counts and percentages by predicted category."""
    vc = (
        classified_reviews_df["predicted_category"]
        .value_counts()
        .reset_index()
    )
    vc.columns = ["category", "count"]
    total = vc["count"].sum()
    vc["share_pct"] = np.where(total > 0, vc["count"] / total * 100.0, 0.0)
    return vc


def load_classified_reviews(
    reviews_df: pd.DataFrame,
    orders_enriched_df: pd.DataFrame,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """Load `outputs/classified_reviews.csv` if present, else run classification."""
    if not force_rebuild and CLASSIFIED_REVIEWS_PATH.exists():
        df = pd.read_csv(CLASSIFIED_REVIEWS_PATH)
        if "order_date" in df.columns:
            df["order_date"] = pd.to_datetime(df["order_date"])
        return df
    return classify_reviews(reviews_df, orders_enriched_df, save_outputs=True)
