"""Validate local Markdown links and balanced Mermaid fences in CI."""

from __future__ import annotations

import re
from pathlib import Path

LINK_PATTERN = re.compile(r"\[[^]]+\]\(([^)]+)\)")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    documents = [root / "README.md", *sorted((root / "docs").glob("*.md"))]
    errors: list[str] = []
    for document in documents:
        text = document.read_text(encoding="utf-8")
        fence_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("```")]
        if len(fence_lines) % 2:
            errors.append(f"{document}: unbalanced Markdown code fence")
        mermaid_openings = sum(line == "```mermaid" for line in fence_lines)
        if mermaid_openings and mermaid_openings * 2 > len(fence_lines):
            errors.append(f"{document}: malformed Mermaid fence")
        for target in LINK_PATTERN.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            local_target = target.split("#", 1)[0]
            if not local_target:
                continue
            candidate = (document.parent / local_target).resolve()
            if not candidate.exists():
                errors.append(f"{document}: missing link target {target}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Validated {len(documents)} Markdown documents")


if __name__ == "__main__":
    main()
