# RetailIQ AI — Retail Business Intelligence & Multi-Agent System

An end-to-end, production-grade AI Business Intelligence platform built for a Pakistani retail company (PKR currency, 5 cities, 12 products, 6 months of H1 2026 activity). Combines validated data cleaning, interactive Plotly analytics, explainable customer review classification, persistent ChromaDB RAG with strict policy citations, and five specialized AI agents inside a custom dark-theme Streamlit SaaS dashboard.

---

## Dataset Inspection Note

The uploaded `Hackathon_Dataset.zip` contained:
- `products.csv` — 12 products across 4 categories (`Cooling`, `Kitchen`, `Audio`, `Office`)
- `orders.csv` — 5,015 records (**15 exact duplicate rows** matching 15 duplicate `order_id` keys → **5,000 unique orders**)
- `reviews.csv` — 1,200 unlabeled customer reviews (100% linked to `Completed` orders)
- `Knowledge_Base/` — 6 policy & catalog documents (`Billing_Policy.txt`, `Delivery_Policy.txt`, `Order_Fulfillment.txt`, `Product_Catalog.txt`, `Return_Policy.txt`, `Warranty_Policy.txt`)

> **Honest Disclosure:** `examples.csv` and `README.txt` were **not** present in the uploaded archive. Raw files in `data/` and `knowledge_base/` are kept strictly untouched without fabricating missing files. If you later place `data/examples.csv` (with text and category columns), `HybridReviewClassifier` automatically loads it.

---

## Architecture

```
User Query
    ↓
Manager Agent (Intent Detection & Orchestration)
    ├── Data Analyst Agent      → Cleaned Pandas sales & revenue engine (outputs/orders_enriched.csv)
    ├── Classification Agent    → Hybrid rule + TF-IDF review classifier (outputs/classified_reviews.csv)
    ├── Knowledge Agent         → Persistent ChromaDB RAG pipeline (vector_db/)
    └── Recommendation Agent    → Evidence-based, policy-aligned strategy synthesizer
    ↓
Final Cited Answer + Transparent Execution Trace
```

### Project Structure

```
Hackthon/
├── app.py                         # 6-page custom SaaS Streamlit application
├── requirements.txt               # Python dependencies
├── .env.example                   # Optional Gemini/OpenAI API & RAG configuration
├── .streamlit/config.toml         # Custom dark theme matching design palette
├── data/                          # Untouched raw CSV datasets
├── knowledge_base/                # Untouched company policy & catalog .txt files
├── modules/
│   ├── config.py                  # Paths, palette, constants & env loaders
│   ├── llm_client.py              # Optional Gemini / OpenAI wrapper + local fallback
│   ├── data_cleaning.py           # Validation, key-based deduplication & audit report
│   ├── sales_analysis.py          # Revenue rules, KPIs, product/category/city/monthly analytics
│   ├── review_classification.py   # Explainable hybrid classifier & defect complaint rates
│   ├── visualizations.py          # Dark-theme Plotly interactive charts
│   └── rag_pipeline.py            # Chunking, ChromaDB persistence, retrieval & evaluation
├── agents/
│   ├── base.py                    # Standardized AgentResult dataclass
│   ├── manager_agent.py           # Intent routing & multi-agent orchestrator
│   ├── data_analyst_agent.py      # Sales & revenue evidence agent
│   ├── classification_agent.py    # Customer feedback & defect rate agent
│   ├── knowledge_agent.py         # Grounded policy RAG agent
│   └── recommendation_agent.py    # Problem/Data/Impact/Action/Policy recommendations
├── styles/style.css               # Enterprise SaaS dark UI styling
├── outputs/                       # Generated clean CSVs, classified_reviews.csv & JSON reports
├── vector_db/                     # Persistent ChromaDB storage
└── tests/test_system.py           # Automated pytest validation suite
```

---

## Key Analytical Methodology

- **Gross Revenue:** `Product Price (PKR) × Units`
- **Revenue After Discount:** `Gross Revenue × (1 - Discount Percentage / 100)`
- **Order Status Treatment:**
  - `Completed`: Included in **Realized Gross & Net Revenue**
  - `Returned`: Excluded from realized revenue and tracked separately as returned order value
  - `Cancelled`: Excluded from realized revenue and tracked separately as cancelled order value
- **Defect Complaint Rate:** `(Product Defect Complaints / Completed Orders) × 100` (with All Orders rate also reported side-by-side). *Limitation:* Order count measures complaint incidence per order rather than per unit sold.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Configure an LLM API key for generative synthesis
copy .env.example .env
# Edit .env and set GEMINI_API_KEY or OPENAI_API_KEY (works fully without keys in Local Evidence Mode)

# 3. Run the automated test suite
pytest -v

# 4. Launch the dashboard
streamlit run app.py
```

---

## Application Pages

1. **Executive Dashboard** — KPIs, monthly/product/category/city charts, executive insights, and cleaning audit log.
2. **Sales Analytics** — Full interactive filters (city, category, product, channel, status, date), discount impact, and city best-seller tables.
3. **Customer Feedback** — 5-category review classification, defect complaint rates, complaint heatmap, review search, live classifier tester, and `classified_reviews.csv` download.
4. **Knowledge Base / RAG** — Policy Q&A chat with ChromaDB relevance scores, source citations, insufficient-information refusal guard, and automated RAG evaluation runner.
5. **Multi-Agent Assistant** — Chat interface with 8 one-click hackathon demo queries, activated-agent badges, supporting data tables, and execution trace.
6. **Business Recommendations** — Prioritized strategic action cards (`CRITICAL`, `HIGH`, `MEDIUM`, `OPPORTUNITY`) with Problem, Supporting Data, Business Impact, Recommended Action, and Policy Reference.

---

## RAG Vector Database & Embedding Backends

The RAG pipeline automatically uses **persistent ChromaDB** (`vector_db/`) when available. If the host environment blocks ChromaDB's optional gRPC telemetry DLL (e.g., Windows Smart App Control / WDAC blocking `grpc._cython.cygrpc`), it transparently falls back to a **persistent SQLite + NumPy cosine-similarity vector store** (`vector_db/vectors.sqlite3`) with identical metadata tracking, content-hash rebuild skipping, source citations, and refusal behavior.

Embedding backend priority:
1. `sentence-transformers/all-MiniLM-L6-v2` (if `sentence-transformers` is installed)
2. `chromadb-onnx/all-MiniLM-L6-v2` (built-in ChromaDB ONNX embedding model)
3. `local-hashed-ngram-384-v2` (deterministic offline fallback so retrieval works reliably with zero internet access)

---

## Running Without an LLM API Key

All analytics, review classification, ChromaDB vector retrieval, source citations, insufficient-information refusal, and multi-agent workflows work **100% locally** without any API key using deterministic evidence-grounded synthesis. Setting `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` enables optional generative natural-language polishing on top of the exact same grounded context and data.


### Deployment Status
Live application deployed on Streamlit Community Cloud.
