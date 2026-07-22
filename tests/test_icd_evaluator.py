"""Evaluator behaviour: statuses, code-system discipline, reproducibility.

A stub resolver with canned resolutions pins the status semantics — including
``AMBIGUOUS``, which the phase-1 BM25 resolver never emits but the evaluator
must already score correctly. The end-to-end tests run the real BM25 resolver
over the synthetic fixture corpus and prove one manifest yields one result.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from icd.bm25_resolver import Bm25IcdResolver
from icd.dictionary import IcdEntry
from icd.evaluation import (
    CodeSystemMismatch,
    ResolverConfig,
    ensure_comparable,
    evaluate,
    load_corpus,
    report_to_dict,
    write_report,
)
from icd.evaluation.corpus import CorpusFormatError, CorpusManifest, EvalCase, EvalCorpus
from icd.resolver import IcdResolver
from soap.soap import IcdCandidate, IcdCoding, IcdResolution, IcdResolutionStatus

_FIXTURES = Path(__file__).parent / "fixtures"
_CATALOG = _FIXTURES / "icd_catalog.json"
_CORPUS = _FIXTURES / "icd_eval_corpus.jsonl"

_CONFIG = ResolverConfig(catalog_system="icd10cm", dictionary="stub", top_k=5)


def _resolution(
    status: IcdResolutionStatus, selected: str | None, candidates: tuple[str, ...]
) -> IcdResolution:
    return IcdResolution(
        status=status,
        selected=(
            IcdCoding(code=selected, name=selected, classifier_url=f"https://icd/{selected}")
            if selected is not None
            else None
        ),
        candidates=tuple(
            IcdCandidate(code=code, name=code, rank=rank, bm25_score=float(10 - rank))
            for rank, code in enumerate(candidates, start=1)
        ),
        classifier_version="stub-catalog-1",
    )


class _CannedResolver(IcdResolver):
    """Returns a scripted resolution per input text."""

    def __init__(self, script: dict[str, IcdResolution]) -> None:
        self._script = script

    def resolve(self, diagnosis_text: str) -> IcdResolution:
        return self._script[diagnosis_text]

    def entry(self, code: str) -> IcdEntry | None:
        return None


def _corpus(cases: list[EvalCase], code_system: str = "icd10cm") -> EvalCorpus:
    return EvalCorpus(
        manifest=CorpusManifest(
            name="inline",
            code_system=code_system,
            revision="1",
            checksum="0" * 64,
            case_count=len(cases),
        ),
        cases=tuple(cases),
    )


def test_abstention_lowers_recall_and_coverage() -> None:
    resolver = _CannedResolver(
        {
            "hit": _resolution(IcdResolutionStatus.RESOLVED, "I10", ("I10",)),
            "abstain": _resolution(IcdResolutionStatus.NOT_FOUND, None, ()),
        }
    )
    corpus = _corpus(
        [
            EvalCase(id="1", text="hit", gold_codes=("I10",)),
            EvalCase(id="2", text="abstain", gold_codes=("E11.9",)),
        ]
    )

    report = evaluate(resolver, corpus, resolver_config=_CONFIG)

    # One case of two abstained: its gold code is an unrecoverable miss.
    assert report.results.coverage == 0.5
    assert report.results.abstention_rate == 0.5
    assert report.results.exact.micro.recall == 0.5
    assert report.results.exact.micro.precision == 1.0  # the one prediction was right


def test_ambiguous_candidates_feed_recall_at_k_but_not_predictions() -> None:
    resolver = _CannedResolver(
        {
            "ambig": _resolution(IcdResolutionStatus.AMBIGUOUS, None, ("E11.9", "E11.65")),
        }
    )
    corpus = _corpus([EvalCase(id="1", text="ambig", gold_codes=("E11.9",))])

    report = evaluate(resolver, corpus, resolver_config=_CONFIG)

    # The pool offered the gold code at rank 1...
    assert report.results.recall_at_k[1] == 1.0
    # ...but the system committed to nothing: no prediction, no coverage.
    assert report.results.exact.micro.recall == 0.0
    assert report.results.coverage == 0.0
    assert report.results.ambiguity_rate == 1.0
    assert report.case_results[0].selected_code is None


def test_corpus_and_catalog_code_systems_must_match() -> None:
    resolver = _CannedResolver({})
    corpus = _corpus([EvalCase(id="1", text="x", gold_codes=("A00",))], code_system="mkb10-nsi")

    with pytest.raises(CodeSystemMismatch):
        evaluate(resolver, corpus, resolver_config=_CONFIG)


def test_reports_of_different_code_systems_refuse_comparison() -> None:
    resolver = _CannedResolver({"hit": _resolution(IcdResolutionStatus.RESOLVED, "I10", ("I10",))})
    cases = [EvalCase(id="1", text="hit", gold_codes=("I10",))]
    icd10cm = evaluate(resolver, _corpus(cases), resolver_config=_CONFIG)
    nsi = evaluate(
        resolver,
        _corpus(cases, code_system="mkb10-nsi"),
        resolver_config=ResolverConfig(catalog_system="mkb10-nsi", dictionary="stub", top_k=5),
    )

    ensure_comparable(icd10cm, icd10cm)  # same system: fine
    with pytest.raises(CodeSystemMismatch):
        ensure_comparable(icd10cm, nsi)


def test_report_pins_corpus_catalog_and_config_versions() -> None:
    resolver = _CannedResolver({"hit": _resolution(IcdResolutionStatus.RESOLVED, "I10", ("I10",))})
    report = evaluate(
        resolver,
        _corpus([EvalCase(id="1", text="hit", gold_codes=("I10",))]),
        resolver_config=_CONFIG,
    )

    body = report_to_dict(report)
    assert body["manifest"]["corpus"]["revision"] == "1"
    assert body["manifest"]["corpus"]["checksum"] == "0" * 64
    assert body["manifest"]["classifier_version"] == "stub-catalog-1"
    assert body["manifest"]["resolver"] == {
        "catalog_system": "icd10cm",
        "dictionary": "stub",
        "top_k": 5,
    }


# --------------------------------------------------------------------------- #
# End to end over the synthetic fixture corpus with the real BM25 resolver.
# --------------------------------------------------------------------------- #


def _fixture_run() -> dict[str, object]:
    resolver = Bm25IcdResolver.from_json(_CATALOG)
    corpus = load_corpus(_CORPUS)
    report = evaluate(
        resolver,
        corpus,
        resolver_config=ResolverConfig(
            catalog_system="icd10cm", dictionary=str(_CATALOG), top_k=10
        ),
    )
    return report_to_dict(report)


def test_rerunning_the_same_manifest_reproduces_the_report() -> None:
    assert _fixture_run() == _fixture_run()


def test_fixture_corpus_scores_sanely_end_to_end() -> None:
    body = _fixture_run()
    results = body["results"]
    assert isinstance(results, dict)
    # The out-of-vocabulary case abstains; most of the corpus resolves.
    assert 0 < results["abstention_rate"] < 0.5
    assert results["coverage"] > 0.5
    assert results["exact"]["micro"]["f1"] > 0.5
    # Hierarchy can only forgive, never punish, relative to exact matching.
    assert results["hierarchical"]["micro"]["f1"] >= results["exact"]["micro"]["f1"]
    assert body["manifest"]["classifier_version"] == "test-catalog-1"


def test_write_report_emits_json_and_a_csv_row_per_case(tmp_path: Path) -> None:
    resolver = Bm25IcdResolver.from_json(_CATALOG)
    corpus = load_corpus(_CORPUS)
    report = evaluate(
        resolver,
        corpus,
        resolver_config=ResolverConfig(
            catalog_system="icd10cm", dictionary=str(_CATALOG), top_k=10
        ),
    )

    json_path, csv_path = write_report(report, tmp_path, stem="smoke")

    assert json_path.exists()
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 + len(corpus.cases)  # header + one row per case
    assert lines[0].startswith("case_id,")


def test_corpus_without_manifest_sidecar_is_rejected(tmp_path: Path) -> None:
    orphan = tmp_path / "orphan.jsonl"
    orphan.write_text('{"id": "1", "text": "x", "gold_codes": ["I10"]}\n', encoding="utf-8")

    with pytest.raises(CorpusFormatError):
        load_corpus(orphan)
