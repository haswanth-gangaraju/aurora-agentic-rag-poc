from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.service import AgenticRAGService


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local query against agentic RAG POC.")
    parser.add_argument("--question", required=True, help="Question for the AI assistant.")
    args = parser.parse_args()

    service = AgenticRAGService(data_dir=ROOT / "data")
    result = service.ask(args.question)
    print("\nANSWER\n------")
    print(result.answer)
    print("\nCITATIONS:", ", ".join(result.citations))
    print("SCORE:", result.score)


if __name__ == "__main__":
    main()
