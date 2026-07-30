"""The labelled evaluation corpus: cases, manifest, checksummed loading.

A corpus is a JSONL file — one case per line — accompanied by a
``<name>.manifest.json`` sidecar (the same pattern the dictionary uses for its
``.meta.json``). The sidecar declares what the file *is*: its name, revision
and, crucially, its ``code_system`` — gold codes from different classifier
systems (``icd10cm`` vs ``mkb10-nsi``) must never be mixed, and the declared
system is what the evaluator enforces that with.

The loader computes the SHA-256 of the corpus file, so every report can pin
exactly which bytes it was measured on. Only synthetic / de-identified cases
may live in the repository; full external datasets stay outside (``data/`` is
gitignored).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One labelled example: a diagnosis formulation and its acceptable codes.

    ``gold_codes`` is a set-like tuple: several codes may be acceptable for one
    formulation (granularity, synonymy). ``context`` is reserved for resolvers
    that will consume S/O context; the current resolver queries ``text`` only.
    """

    id: str
    text: str
    gold_codes: tuple[str, ...]
    context: str | None = None
    split: str | None = None
    source: str | None = None


@dataclass(frozen=True, slots=True)
class CorpusManifest:
    """Identity of a corpus: what it is, which code system, which bytes."""

    name: str
    code_system: str
    revision: str
    checksum: str
    case_count: int


@dataclass(frozen=True, slots=True)
class EvalCorpus:
    manifest: CorpusManifest
    cases: tuple[EvalCase, ...]


class CorpusFormatError(Exception):
    """The corpus file or its manifest sidecar is malformed or missing."""


def load_corpus(path: Path) -> EvalCorpus:
    """Load a JSONL corpus and its mandatory ``.manifest.json`` sidecar."""
    sidecar = path.with_suffix(".manifest.json")
    if not sidecar.exists():
        raise CorpusFormatError(
            f"corpus {path} has no manifest sidecar {sidecar.name}; "
            "a corpus must declare its name, revision and code_system"
        )
    declared: Any = json.loads(sidecar.read_text(encoding="utf-8"))
    for field in ("name", "code_system", "revision"):
        if not isinstance(declared.get(field), str) or not declared[field]:
            raise CorpusFormatError(f"corpus manifest {sidecar.name} lacks a non-empty {field!r}")

    raw = path.read_bytes()
    cases = tuple(
        _parse_case(line, number)
        for number, line in enumerate(raw.decode("utf-8").splitlines(), start=1)
        if line.strip()
    )
    if not cases:
        raise CorpusFormatError(f"corpus {path} contains no cases")

    manifest = CorpusManifest(
        name=declared["name"],
        code_system=declared["code_system"],
        revision=declared["revision"],
        checksum=hashlib.sha256(raw).hexdigest(),
        case_count=len(cases),
    )
    return EvalCorpus(manifest=manifest, cases=cases)


def _parse_case(line: str, number: int) -> EvalCase:
    try:
        record: Any = json.loads(line)
    except json.JSONDecodeError as exc:
        raise CorpusFormatError(f"corpus line {number} is not valid JSON: {exc}") from exc
    try:
        gold = record["gold_codes"]
        if not isinstance(gold, list) or not gold:
            raise CorpusFormatError(f"case on line {number} needs a non-empty gold_codes list")
        return EvalCase(
            id=str(record["id"]),
            text=str(record["text"]),
            gold_codes=tuple(str(code) for code in gold),
            context=record.get("context"),
            split=record.get("split"),
            source=record.get("source"),
        )
    except KeyError as exc:
        raise CorpusFormatError(f"case on line {number} lacks required field {exc}") from exc
