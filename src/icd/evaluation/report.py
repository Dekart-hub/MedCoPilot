"""Serialization of an evaluation report: JSON for machines, CSV per case.

The JSON body has two blocks with different guarantees. ``manifest`` and
``results`` are fully deterministic — one corpus + one resolver config always
serialize to the same bytes, which is what the reproducibility DoD leans on.
``run`` carries wall-clock metadata and is optional: it never participates in
result comparison.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .evaluator import EvalReport
from .metrics import Prf

_CSV_COLUMNS = (
    "case_id",
    "split",
    "source",
    "status",
    "gold_codes",
    "selected_code",
    "exact_hit",
    "gold_candidate_ranks",
    "candidates",
)


def report_to_dict(report: EvalReport, *, started_at: datetime | None = None) -> dict[str, Any]:
    """The JSON-ready report: deterministic ``manifest`` + ``results``, optional ``run``."""
    body: dict[str, Any] = {
        "manifest": {
            "corpus": {
                "name": report.corpus_name,
                "revision": report.corpus_revision,
                "checksum": report.corpus_checksum,
                "code_system": report.code_system,
                "cases": report.results.cases,
            },
            "resolver": {
                "catalog_system": report.resolver.catalog_system,
                "dictionary": report.resolver.dictionary,
                "top_k": report.resolver.top_k,
            },
            "classifier_version": report.classifier_version,
            "ks": list(report.ks),
        },
        "results": {
            "coverage": report.results.coverage,
            "abstention_rate": report.results.abstention_rate,
            "ambiguity_rate": report.results.ambiguity_rate,
            "exact": {
                "micro": _prf_to_dict(report.results.exact.micro),
                "macro": _prf_to_dict(report.results.exact.macro),
            },
            "hierarchical": {"micro": _prf_to_dict(report.results.hierarchical_micro)},
            "category": {"micro": _prf_to_dict(report.results.category_micro)},
            "recall_at_k": {str(k): value for k, value in report.results.recall_at_k.items()},
        },
    }
    if started_at is not None:
        body["run"] = {"started_at": started_at.isoformat()}
    return body


def case_rows(report: EvalReport) -> list[dict[str, str]]:
    """Per-case CSV rows, in corpus order."""
    rows = []
    for result in report.case_results:
        gold = frozenset(result.case.gold_codes)
        ranks = [
            str(rank) for rank, code in enumerate(result.candidate_codes, start=1) if code in gold
        ]
        rows.append(
            {
                "case_id": result.case.id,
                "split": result.case.split or "",
                "source": result.case.source or "",
                "status": result.status.value,
                "gold_codes": ";".join(result.case.gold_codes),
                "selected_code": result.selected_code or "",
                "exact_hit": str(result.selected_code in gold).lower(),
                "gold_candidate_ranks": ";".join(ranks),
                "candidates": ";".join(result.candidate_codes),
            }
        )
    return rows


def write_report(
    report: EvalReport,
    out_dir: Path,
    *,
    stem: str,
    started_at: datetime | None = None,
) -> tuple[Path, Path]:
    """Write ``<stem>.json`` and ``<stem>.csv`` under ``out_dir``; return both paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"
    json_path.write_text(
        json.dumps(report_to_dict(report, started_at=started_at), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(case_rows(report))
    return json_path, csv_path


def _prf_to_dict(prf: Prf) -> dict[str, float]:
    return {"precision": prf.precision, "recall": prf.recall, "f1": prf.f1}
