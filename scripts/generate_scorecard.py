"""Generate the machine-readable and Markdown research-readiness scorecard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from smartrec_ai.evaluation.scorecard import build_research_scorecard, scorecard_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("reports/research_scorecard.json"))
    parser.add_argument(
        "--markdown-output", type=Path, default=Path("reports/research_scorecard.md")
    )
    args = parser.parse_args()

    scorecard = build_research_scorecard(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scorecard, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(scorecard_markdown(scorecard), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": scorecard["status"],
                "evidence_coverage": scorecard["evidence_coverage"],
                "json_output": str(args.output),
                "markdown_output": str(args.markdown_output),
            },
            indent=2,
        )
    )
    if scorecard["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
