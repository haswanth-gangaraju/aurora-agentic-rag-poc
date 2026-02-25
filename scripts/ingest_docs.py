from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a markdown file into the local data corpus.")
    parser.add_argument("--source", required=True, help="Path to source markdown/text file.")
    parser.add_argument("--name", required=True, help="Output markdown file name.")
    args = parser.parse_args()

    source = Path(args.source).resolve()
    target = ROOT / "data" / args.name
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Added {target}")


if __name__ == "__main__":
    main()
