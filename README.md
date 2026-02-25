# Signature POC: Aurora Agentic Energy Intelligence Assistant

ATS-friendly project summary for the Aurora Energy Research application.

## Objective

Build a production-oriented agentic RAG assistant that answers energy market questions using grounded evidence, quality checks, and an AWS deployment path.

## Capability Coverage

- LLM application architecture using `LangGraph`
- Retrieval Augmented Generation (RAG) workflow
- Multi-step agent orchestration (plan, retrieve, draft, critique, refine)
- Evaluation signals for response quality
- AWS Lambda deployment with SAM

## Why This Stands Out

- Implemented an end-to-end pipeline from document ingestion to API/Lambda response.
- Added hybrid retrieval with lexical ranking and chunk-based context assembly.
- Added evaluator scoring for relevance, groundedness, and citation coverage.
- Included serverless infrastructure template for reproducible deployment.

## Repository Structure

- `app/config.py` - environment variables and runtime configuration.
- `app/retrieval.py` - document loading, chunking, and retrieval logic.
- `app/llm.py` - OpenAI-compatible LLM client adapter.
- `app/graph.py` - LangGraph orchestration for agentic RAG workflow.
- `app/evaluator.py` - response quality scoring utilities.
- `app/service.py` - service layer combining retrieval, generation, and evaluation.
- `app/lambda_handler.py` - AWS Lambda handler entry point.
- `infra/template.yaml` - AWS SAM template for packaging and deployment.
- `scripts/ingest_docs.py` - CLI helper for adding corpus documents.
- `scripts/run_local_demo.py` - local demo runner for question answering.
- `tests/test_evaluator.py` - unit tests for evaluator behavior.

## Local Run

1. Create and activate a virtual environment.
2. Install dependencies.
3. Configure environment variables.
4. Run the local demo command.

```bash
pip install -r requirements.txt
cp .env.example .env
python scripts/run_local_demo.py --question "What are key drivers of short-term power price volatility?"
```

## Deployment

```bash
sam build
sam deploy --guided
```

Sample request payload:

```json
{
  "question": "Summarize capture price risk for onshore wind PPAs."
}
```

## Notes

- If `OPENAI_API_KEY` is unavailable, the app uses deterministic fallback mode for functional testing.
- The POC is intentionally lightweight and can be extended with vector stores, tracing, and richer evaluation datasets.
- Candidate profile: [GitHub](https://github.com/haswanth-gangaraju) | [LinkedIn](https://www.linkedin.com/in/haswanth-643a81174/)
