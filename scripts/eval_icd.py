#!/usr/bin/env python3
"""Offline evaluation of the ICD resolver on a labelled corpus (T30).

Runs the same resolver the app wires (bundled sample, or the dictionary at
``ICD_DICTIONARY_PATH``) over a JSONL corpus with a ``.manifest.json`` sidecar
and writes a JSON report plus a per-case CSV under ``--out``.

The report's ``manifest``/``results`` blocks are deterministic: rerunning on
the same corpus and resolver config reproduces them byte-for-byte. The corpus
must declare the same ``code_system`` as the catalog (``--catalog-system``) —
mixing systems is refused, not warned about.

Usage:
    uv run python scripts/eval_icd.py --corpus tests/fixtures/icd_eval_corpus.jsonl
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, "src")

from config.settings import get_settings  # noqa: E402
from icd.bm25_resolver import Bm25IcdResolver  # noqa: E402
from icd.evaluation import ResolverConfig, evaluate, load_corpus, write_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="corpus JSONL path")
    parser.add_argument("--out", type=Path, default=Path("runs/icd_eval"), help="output directory")
    parser.add_argument("--k", default="1,5,10", help="comma-separated k values for recall@k")
    parser.add_argument(
        "--catalog-system",
        default="icd10cm",
        help="code system of the configured catalog (icd10cm | mkb10-nsi)",
    )
    args = parser.parse_args()

    settings = get_settings()
    if settings.icd_dictionary_path is not None:
        resolver = Bm25IcdResolver.from_json(settings.icd_dictionary_path, top_k=settings.icd_top_k)
        dictionary = str(settings.icd_dictionary_path)
    else:
        resolver = Bm25IcdResolver.from_bundled(top_k=settings.icd_top_k)
        dictionary = "bundled"

    corpus = load_corpus(args.corpus)
    report = evaluate(
        resolver,
        corpus,
        resolver_config=ResolverConfig(
            catalog_system=args.catalog_system,
            dictionary=dictionary,
            top_k=settings.icd_top_k,
        ),
        ks=tuple(int(k) for k in args.k.split(",")),
    )

    started_at = datetime.now(UTC)
    stem = f"{corpus.manifest.name}_{started_at.isoformat().replace(':', '-').split('.')[0]}"
    json_path, csv_path = write_report(report, args.out, stem=stem, started_at=started_at)

    results = report.results
    print(f"corpus: {corpus.manifest.name} rev {corpus.manifest.revision} ({results.cases} cases)")
    print(f"catalog: {report.resolver.catalog_system} / {report.classifier_version}")
    print(
        f"coverage {results.coverage:.3f}, abstention {results.abstention_rate:.3f}, "
        f"ambiguity {results.ambiguity_rate:.3f}"
    )
    print(
        f"exact micro P={results.exact.micro.precision:.3f} "
        f"R={results.exact.micro.recall:.3f} F1={results.exact.micro.f1:.3f}"
    )
    print(
        f"exact macro P={results.exact.macro.precision:.3f} "
        f"R={results.exact.macro.recall:.3f} F1={results.exact.macro.f1:.3f}"
    )
    print(
        f"hierarchical micro F1={results.hierarchical_micro.f1:.3f}, "
        f"category micro F1={results.category_micro.f1:.3f}"
    )
    for k, value in results.recall_at_k.items():
        print(f"recall@{k} = {value:.3f}")
    print(f"report: {json_path}")
    print(f"per-case: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
