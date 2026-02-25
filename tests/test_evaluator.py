from app.evaluator import evaluate_answer
from app.models import RetrievedChunk


def test_evaluator_scores_grounded_answer_higher():
    question = "What drives short-term power price volatility?"
    chunk = RetrievedChunk(
        source="energy_market_brief.md",
        text="Short-term power price movements are driven by demand variability and gas price changes.",
        score=1.2,
    )
    grounded_answer = (
        "Short-term volatility is mainly caused by demand variability and gas prices "
        "[energy_market_brief.md]."
    )
    weak_answer = "Volatility changes often."

    grounded = evaluate_answer(question, grounded_answer, [chunk])
    weak = evaluate_answer(question, weak_answer, [chunk])

    assert grounded.score > weak.score
    assert grounded.feedback in {
        "Answer quality is strong.",
        "Answer quality is acceptable; could be improved with clearer grounding.",
    }
