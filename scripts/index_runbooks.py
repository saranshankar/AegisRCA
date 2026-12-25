"""Load generic SRE runbooks from `data/raw/runbooks/` and index them into ChromaDB."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import settings
from rag.vector_store import VectorStore


def load_runbooks(runbooks_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load Markdown runbooks with stable IDs derived from filenames."""
    folder = runbooks_dir or settings.RUNBOOKS_DIR
    if not folder.exists():
        return []

    runbooks: List[Dict[str, Any]] = []
    for path in sorted(folder.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        first_line = content.splitlines()[0].lstrip("#").strip() if content else path.stem
        runbooks.append(
            {
                "id": path.stem,
                "title": first_line,
                "service": "general",
                "content": content,
                "source": path.name,
            }
        )
    return runbooks


def index_runbooks(
    runbooks_dir: Optional[Path] = None,
    vector_store: Optional[VectorStore] = None,
) -> int:
    runbooks = load_runbooks(runbooks_dir)
    if not runbooks:
        return 0
    vs = vector_store or VectorStore(reset=False)
    return vs.index_runbooks(runbooks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Index SRE Markdown runbooks into ChromaDB.")
    parser.add_argument("--runbooks-dir", type=Path, default=settings.RUNBOOKS_DIR)
    args = parser.parse_args()

    count = index_runbooks(runbooks_dir=args.runbooks_dir)
    print(f"Indexed {count} runbook(s) from {args.runbooks_dir} using model '{settings.EMBEDDING_MODEL}'.")


if __name__ == "__main__":
    main()
