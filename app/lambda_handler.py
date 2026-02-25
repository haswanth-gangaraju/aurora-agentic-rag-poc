from __future__ import annotations

import json
from pathlib import Path

from app.models import AskRequest
from app.service import AgenticRAGService

_SERVICE = AgenticRAGService(data_dir=Path(__file__).resolve().parents[1] / "data")


def handler(event, context):
    body = event if isinstance(event, dict) else {}
    if isinstance(event, dict) and "body" in event and isinstance(event["body"], str):
        body = json.loads(event["body"])

    req = AskRequest(**body)
    result = _SERVICE.ask(req.question)
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": result.model_dump_json(),
    }
