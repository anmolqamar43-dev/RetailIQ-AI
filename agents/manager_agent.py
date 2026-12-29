"""Agent 1: Manager Agent — intent detection, agent routing & orchestration.

Workflow:
User Query → Manager Agent → Intent Detection → Relevant Specialized Agents
→ Evidence Collection → Recommendation Agent (when required) → Final Answer
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from agents.base import AgentResult
from agents.classification_agent import ClassificationAgent
from agents.data_analyst_agent import DataAnalystAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.recommendation_agent import RecommendationAgent
from modules.rag_pipeline import RAGPipeline


class ManagerAgent:
    """Routes user questions to specialized agents and synthesizes final responses."""

    name = "Manager Agent"

    def __init__(
        self,
        orders_enriched: pd.DataFrame,
        classified_reviews: pd.DataFrame,
        rag_pipeline: RAGPipeline,
    ) -> None:
        self.data_agent = DataAnalystAgent(orders_enriched)
        self.classification_agent = ClassificationAgent(classified_reviews, orders_enriched)
        self.knowledge_agent = KnowledgeAgent(rag_pipeline)
        self.recommendation_agent = RecommendationAgent(orders_enriched, classified_reviews, rag_pipeline)

    def detect_intents(self, query: str) -> list[str]:
        """Classify user query into one or more execution intents."""
        q = query.lower()
        intents: list[str] = []

        data_keywords = [
            "revenue", "sales", "top product", "highest revenue", "lowest revenue",
            "units", "most sold", "sold", "monthly", "month", "trend", "growth",
            "city", "cities", "karachi", "lahore", "islamabad", "multan", "peshawar",
            "category", "discount", "channel", "online", "store", "aov", "orders",
            "cancel", "returned", "performance", "best-selling", "best selling",
        ]
        review_keywords = [
            "review", "reviews", "complaint", "complaints", "defect", "defects",
            "defective", "feedback", "satisfaction", "positive", "rate", "classify",
            "classification", "broken", "overheat", "delivery issue", "billing issue",
            "fulfillment issue",
        ]
        policy_keywords = [
            "policy", "policies", "refund", "return", "warranty", "replace", "replacement",
            "exchange", "eligible", "can i", "can a customer", "how long", "days",
            "business days", "48 hours", "missing item", "incorrect product", "duplicate charge",
            "delivery time", "damaged", "accidental", "courier", "proof of purchase", "catalog",
            "drone", "mars", "international", "ceo", "salary",
        ]
        rec_keywords = [
            "recommend", "recommendation", "recommendations", "improve", "improvement",
            "investigate", "action", "strategy", "should management", "what should",
            "prioritize", "priority", "fix", "reduce", "next steps", "suggest",
        ]

        # Special disambiguation: "replace defective earbuds after five days" is a policy/warranty query
        is_specific_policy_case = any(
            k in q for k in ["can a customer", "can i", "after five days", "after 5 days", "policy", "refund policy", "warranty policy"]
        )

        if any(k in q for k in data_keywords):
            intents.append("data_analysis")
        if any(k in q for k in review_keywords) and not (is_specific_policy_case and "most" not in q and "analyze" not in q and "investigate" not in q):
            intents.append("classification")
        if any(k in q for k in policy_keywords):
            intents.append("knowledge_rag")
        if any(k in q for k in rec_keywords):
            intents.append("recommendation")
            # Recommendation & investigation queries benefit from both data + review evidence
            if "data_analysis" not in intents:
                intents.append("data_analysis")
            if "classification" not in intents:
                intents.append("classification")
            if any(k in q for k in ["policy", "policies", "warranty", "return", "refund"]) and "knowledge_rag" not in intents:
                intents.append("knowledge_rag")

        # Fallback: if no specific keyword triggered, query Knowledge Base first
        # (so out-of-domain questions cleanly hit the insufficient-information guard)
        if not intents:
            intents.append("knowledge_rag")

        return intents

    def handle_query(self, query: str) -> dict[str, Any]:
        """Execute the full multi-agent pipeline and return answer + transparent trace."""
        intents = self.detect_intents(query)
        activated_agents: list[str] = [self.name]
        results: list[AgentResult] = []
        trace: list[dict[str, Any]] = [
            {
                "step": 1,
                "agent": self.name,
                "action": f"Detected intent(s): {', '.join(intents)}",
            }
        ]

        step_num = 2
        if "data_analysis" in intents:
            activated_agents.append(self.data_agent.name)
            res = self.data_agent.run(query)
            results.append(res)
            trace.append({"step": step_num, "agent": self.data_agent.name, "action": "Queried cleaned sales & revenue dataset"})
            step_num += 1

        if "classification" in intents:
            activated_agents.append(self.classification_agent.name)
            res = self.classification_agent.run(query)
            results.append(res)
            trace.append({"step": step_num, "agent": self.classification_agent.name, "action": "Analyzed classified reviews & defect rates"})
            step_num += 1

        if "knowledge_rag" in intents:
            activated_agents.append(self.knowledge_agent.name)
            res = self.knowledge_agent.run(query)
            results.append(res)
            trace.append({"step": step_num, "agent": self.knowledge_agent.name, "action": f"Searched ChromaDB policy RAG (status: {res.status})"})
            step_num += 1

        if "recommendation" in intents:
            activated_agents.append(self.recommendation_agent.name)
            res = self.recommendation_agent.run(query, prior_results=results)
            results.append(res)
            trace.append({"step": step_num, "agent": self.recommendation_agent.name, "action": "Synthesized evidence-based, policy-aligned recommendations"})
            step_num += 1

        # Combine outputs cleanly
        final_parts: list[str] = []
        all_sources: list[dict[str, Any]] = []
        all_tables: list[dict[str, Any]] = []
        all_recs: list[dict[str, Any]] = []

        for r in results:
            if len(results) > 1:
                final_parts.append(f"#### {r.agent_name}\n{r.summary}")
            else:
                final_parts.append(r.summary)
            for s in r.sources:
                if s not in all_sources:
                    all_sources.append(s)
            all_tables.extend(r.tables)
            all_recs.extend(r.recommendations)

        trace.append(
            {
                "step": step_num,
                "agent": self.name,
                "action": f"Combined findings from {len(results)} specialized agent(s) into final response",
            }
        )

        return {
            "query": query,
            "intents": intents,
            "activated_agents": activated_agents,
            "final_answer": "\n\n---\n\n".join(final_parts),
            "agent_results": results,
            "sources": all_sources,
            "tables": all_tables,
            "recommendations": all_recs,
            "trace": trace,
        }
