"""Write a corpus to disk as JSONL plus a manifest [#97/T41].

The only module in the package that touches the filesystem; everything upstream
of it is pure. Output goes to a **gitignored** directory — a corpus is derived
data and, being mined from clinical dialogue, is not something to commit.

Writing is idempotent: files are replaced wholesale and the payload carries no
timestamp, so re-running over unchanged data leaves byte-identical files.
"""

from __future__ import annotations

import json
from pathlib import Path

from .corpus import NliCorpus, Split

MANIFEST_NAME = "manifest.json"


def export_corpus(corpus: NliCorpus, destination: Path) -> list[Path]:
    """Write one JSONL per non-empty split plus the manifest; return what was written.

    A split with no records is skipped rather than written empty, so the
    directory listing shows what the corpus actually contains.
    """
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for split in Split:
        records = corpus.splits.get(split) or []
        if not records:
            continue
        path = destination / f"{split.value}.jsonl"
        lines = [json.dumps(record.to_dict(), ensure_ascii=False) for record in records]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(path)

    manifest_path = destination / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(corpus.manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    written.append(manifest_path)
    return written
