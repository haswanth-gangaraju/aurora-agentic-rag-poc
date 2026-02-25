from __future__ import annotations

from dataclasses import dataclass
from typing import List

from app.models import RetrievedChunk


@dataclass
class EvaluationResult:
    score: float
    feedback: str


def evaluate_answer(question: str, answer: str, chunks: List[RetrievedChunk]) -> EvaluationResult:
    if not chunks:
        return EvaluationResult(score=0.0, feedback="No context chunks were retrieved.")

    question_terms = {t.lower() for t in question.split() if len(t) > 3}
    answer_terms = {t.lower().strip(".,:;!?") for t in answer.split()}
    overlap = len(question_terms.intersection(answer_terms))
    relevance = min(1.0, overlap / max(1, len(question_terms) * 0.4))

    has_citation = any(c.source in answer for c in chunks)
    citation_score = 1.0 if has_citation else 0.5

    groundedness = 1.0 if any(c.text[:40] in answer for c in chunks) else 0.7
    score = round((0.5 * relevance) + (0.3 * citation_score) + (0.2 * groundedness), 3)

    if score >= 0.8:
        feedback = "Answer quality is strong."
    elif score >= 0.6:
        feedback = "Answer quality is acceptable; could be improved with clearer grounding."
    else:
        feedback = "Answer quality is weak; retry with refined retrieval."
    return EvaluationResult(score=score, feedback=feedback)
