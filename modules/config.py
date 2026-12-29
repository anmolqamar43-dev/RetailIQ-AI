"""Central configuration, file paths, palette, and environment settings."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Directories
DATA_DIR: Path = BASE_DIR / "data"
KNOWLEDGE_BASE_DIR: Path = BASE_DIR / "knowledge_base"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
VECTOR_DB_DIR: Path = BASE_DIR / "vector_db"
STYLES_DIR: Path = BASE_DIR / "styles"

# Raw input files (kept strictly read-only)
RAW_ORDERS_PATH: Path = DATA_DIR / "orders.csv"
RAW_PRODUCTS_PATH: Path = DATA_DIR / "products.csv"
RAW_REVIEWS_PATH: Path = DATA_DIR / "reviews.csv"
RAW_EXAMPLES_PATH: Path = DATA_DIR / "examples.csv"  # Optional; absent in uploaded zip

# Generated output artifacts
CLEAN_ORDERS_PATH: Path = OUTPUTS_DIR / "orders_clean.csv"
CLEAN_PRODUCTS_PATH: Path = OUTPUTS_DIR / "products_clean.csv"
CLEAN_REVIEWS_PATH: Path = OUTPUTS_DIR / "reviews_clean.csv"
MERGED_ORDERS_PATH: Path = OUTPUTS_DIR / "orders_enriched.csv"
CLASSIFIED_REVIEWS_PATH: Path = OUTPUTS_DIR / "classified_reviews.csv"
CLEANING_REPORT_PATH: Path = OUTPUTS_DIR / "cleaning_report.json"
RAG_EVAL_REPORT_PATH: Path = OUTPUTS_DIR / "rag_eval_report.json"

# Review classification taxonomy
REVIEW_CATEGORIES: list[str] = [
    "Delivery",
    "Product Defect",
    "Billing",
    "Order Fulfillment",
    "Positive Feedback",
]

# Design System Palette
PALETTE: dict[str, str] = {
    "bg_primary": "#0F172A",
    "bg_sidebar": "#111827",
    "bg_card": "#1E293B",
    "bg_card_hover": "#263349",
    "border": "#334155",
    "purple_primary": "#7C3AED",
    "purple_secondary": "#A78BFA",
    "accent_cyan": "#06B6D4",
    "accent_emerald": "#10B981",
    "accent_amber": "#F59E0B",
    "accent_rose": "#F43F5E",
    "text_main": "#F8FAFC",
    "text_muted": "#94A3B8",
}

CATEGORY_COLORS: dict[str, str] = {
    "Positive Feedback": "#10B981",
    "Delivery": "#06B6D4",
    "Product Defect": "#F43F5E",
    "Billing": "#F59E0B",
    "Order Fulfillment": "#A78BFA",
}

STATUS_COLORS: dict[str, str] = {
    "Completed": "#10B981",
    "Returned": "#F59E0B",
    "Cancelled": "#F43F5E",
}

# RAG Defaults
RAG_COLLECTION_NAME: str = "company_knowledge_base"
RAG_CHUNK_SIZE: int = int(os.getenv("RAG_CHUNK_SIZE", "350"))
RAG_CHUNK_OVERLAP: int = int(os.getenv("RAG_CHUNK_OVERLAP", "50"))
RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "4"))
RAG_MIN_RELEVANCE: float = float(os.getenv("RAG_MIN_RELEVANCE", "0.25"))

INSUFFICIENT_INFO_MESSAGE: str = (
    "I could not find sufficient supporting information in the provided company documents."
)

# LLM Settings
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()


def ensure_directories() -> None:
    """Ensure writable runtime output directories exist."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)


def get_active_llm_provider() -> str:
    """Return the active LLM provider name ('gemini', 'openai', or 'fallback')."""
    if LLM_PROVIDER == "none":
        return "fallback"
    if LLM_PROVIDER == "gemini":
        return "gemini" if GEMINI_API_KEY else "fallback"
    if LLM_PROVIDER == "openai":
        return "openai" if OPENAI_API_KEY else "fallback"
    # Auto-detect
    if GEMINI_API_KEY:
        return "gemini"
    if OPENAI_API_KEY:
        return "openai"
    return "fallback"
