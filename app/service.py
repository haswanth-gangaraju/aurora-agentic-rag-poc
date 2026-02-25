from __future__ import annotations

from pathlib import Path

from app.graph import build_graph
from app.llm import LLMClient
from app.models import AskResponse
from app.retrieval import HybridRetriever


class AgenticRAGService:
    def __init__(self, data_dir: Path) -> None:
        self.retriever = HybridRetriever(data_dir=data_dir)
        self.llm = LLMClient()
        self.graph = build_graph(self.retriever, self.llm)

    def ask(self, question: str) -> AskResponse:
        final = self.graph.invoke(
            {
                "question": question,
                "refined_question": question,
                "context_chunks": [],
                "draft_answer": "",
                "final_answer": "",
                "score": 0.0,
                "feedback": "",
                "retry_count": 0,
            }
        )
        citations = sorted(set(c.source for c in final.get("context_chunks", [])))
        return AskResponse(answer=final.get("final_answer", ""), citations=citations, score=final.get("score", 0.0))
