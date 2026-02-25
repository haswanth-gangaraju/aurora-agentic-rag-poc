from __future__ import annotations

from typing import List, TypedDict

try:
    from langgraph.graph import END, StateGraph
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    END = "__END__"
    StateGraph = None

from app.evaluator import evaluate_answer
from app.llm import LLMClient
from app.models import RetrievedChunk
from app.retrieval import HybridRetriever


class AgentState(TypedDict):
    question: str
    refined_question: str
    context_chunks: List[RetrievedChunk]
    draft_answer: str
    final_answer: str
    score: float
    feedback: str
    retry_count: int


def build_graph(retriever: HybridRetriever, llm: LLMClient):
    def route_query(state: AgentState) -> AgentState:
        q = state["question"].strip()
        state["refined_question"] = q
        state["retry_count"] = state.get("retry_count", 0)
        return state

    def retrieve_context(state: AgentState) -> AgentState:
        state["context_chunks"] = retriever.retrieve(state["refined_question"])
        return state

    def draft_answer(state: AgentState) -> AgentState:
        context = "\n\n".join([f"[{c.source}] {c.text}" for c in state["context_chunks"]])
        prompt = (
            "You are an AI energy-market assistant. Use only the context below.\n"
            "If uncertain, say what is missing.\n"
            "Cite source file names in brackets.\n\n"
            f"Question: {state['refined_question']}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )
        state["draft_answer"] = llm.complete(prompt)
        return state

    def critique_answer(state: AgentState) -> AgentState:
        result = evaluate_answer(state["refined_question"], state["draft_answer"], state["context_chunks"])
        state["score"] = result.score
        state["feedback"] = result.feedback
        return state

    def refine_or_finalize(state: AgentState) -> AgentState:
        if state["score"] < 0.65 and state["retry_count"] < 1:
            state["retry_count"] += 1
            state["refined_question"] = f"{state['question']} Include specific market drivers and constraints."
            return state

        citations = " ".join([f"[{c.source}]" for c in state["context_chunks"]])
        state["final_answer"] = f"{state['draft_answer']}\n\nCitations: {citations}\nQuality Score: {state['score']}"
        return state

    if LANGGRAPH_AVAILABLE:
        graph = StateGraph(AgentState)
        graph.add_node("route_query", route_query)
        graph.add_node("retrieve_context", retrieve_context)
        graph.add_node("draft_answer", draft_answer)
        graph.add_node("critique_answer", critique_answer)
        graph.add_node("refine_or_finalize", refine_or_finalize)

        graph.set_entry_point("route_query")
        graph.add_edge("route_query", "retrieve_context")
        graph.add_edge("retrieve_context", "draft_answer")
        graph.add_edge("draft_answer", "critique_answer")
        graph.add_edge("critique_answer", "refine_or_finalize")

        def route_next(state: AgentState) -> str:
            if not state.get("final_answer"):
                return "retrieve_context"
            return END

        graph.add_conditional_edges("refine_or_finalize", route_next, {"retrieve_context": "retrieve_context", END: END})
        return graph.compile()

    class _FallbackGraph:
        def invoke(self, state: AgentState) -> AgentState:
            state = route_query(state)
            state = retrieve_context(state)
            state = draft_answer(state)
            state = critique_answer(state)
            state = refine_or_finalize(state)
            if not state.get("final_answer"):
                state = retrieve_context(state)
                state = draft_answer(state)
                state = critique_answer(state)
                state = refine_or_finalize(state)
            return state

    return _FallbackGraph()
