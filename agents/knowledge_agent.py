"""Agent 4: Knowledge Agent — wraps the persistent ChromaDB RAG pipeline."""

from __future__ import annotations

from agents.base import AgentResult
from modules.rag_pipeline import RAGPipeline


class KnowledgeAgent:
    """Retrieves and answers company policy questions with strict citations."""

    name = "Knowledge Agent"

    def __init__(self, rag_pipeline: RAGPipeline) -> None:
        self.rag = rag_pipeline

    def run(self, query: str) -> AgentResult:
        res = self.rag.answer_question(query)
        return AgentResult(
            agent_name=self.name,
            summary=res["answer"],
            evidence={
                "sufficient_evidence": res["sufficient_evidence"],
                "grounding_ratio": res.get("grounding_ratio", 0.0),
                "embedding_backend": res.get("embedding_backend", ""),
                "retrieved_count": len(res.get("retrieved_chunks", [])),
            },
            sources=res.get("sources", []),
            mode=res.get("mode", "Local Grounded Retrieval"),
            status="ok" if res["sufficient_evidence"] else "insufficient_information",
        )
