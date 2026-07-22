"""Run the resolver over a corpus and aggregate the metrics into a report.

The evaluator is where the code-system discipline lives: a corpus whose gold
codes belong to one classifier system must never be scored against a catalog
from another, and two reports from different systems must never be compared or
aggregated. Both rules are enforced with :class:`CodeSystemMismatch`, not by
convention.

Status semantics (T29 contract, all three statuses handled now):

* ``resolved`` — the selected coding is the prediction.
* ``not_found`` (abstention) — no prediction: every gold code of the case
  counts as a miss, which is exactly how abstaining lowers recall.
* ``ambiguous`` — no prediction either (the system does not guess), but the
  candidate pool still participates in recall@k.

Everything downstream of the resolver is deterministic arithmetic, so one
manifest always yields one result.
"""

from __future__ import annotations

from dataclasses import dataclass

from soap.soap import IcdResolutionStatus

from ..resolver import IcdResolver
from .corpus import EvalCase, EvalCorpus
from .metrics import (
    CasePair,
    Prf,
    category_micro_prf,
    hierarchical_micro_prf,
    macro_prf,
    micro_prf,
    recall_at_k,
)

_DEFAULT_KS = (1, 5, 10)


class CodeSystemMismatch(Exception):
    """Codes from different classifier systems were about to be mixed."""


@dataclass(frozen=True, slots=True)
class ResolverConfig:
    """Snapshot of how the resolver was built, pinned into the run manifest."""

    catalog_system: str
    dictionary: str
    top_k: int


@dataclass(frozen=True, slots=True)
class CaseResult:
    """One case's outcome: what was asked, offered, committed and accepted."""

    case: EvalCase
    status: IcdResolutionStatus
    selected_code: str | None
    candidate_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExactMetrics:
    micro: Prf
    macro: Prf


@dataclass(frozen=True, slots=True)
class EvalResults:
    """The deterministic block of a report — byte-identical across reruns."""

    cases: int
    coverage: float
    abstention_rate: float
    ambiguity_rate: float
    exact: ExactMetrics
    hierarchical_micro: Prf
    category_micro: Prf
    recall_at_k: dict[int, float]


@dataclass(frozen=True, slots=True)
class EvalReport:
    corpus_name: str
    corpus_revision: str
    corpus_checksum: str
    code_system: str
    classifier_version: str
    resolver: ResolverConfig
    ks: tuple[int, ...]
    results: EvalResults
    case_results: tuple[CaseResult, ...]


def evaluate(
    resolver: IcdResolver,
    corpus: EvalCorpus,
    *,
    resolver_config: ResolverConfig,
    ks: tuple[int, ...] = _DEFAULT_KS,
) -> EvalReport:
    """Score ``resolver`` on ``corpus`` and return the full report."""
    if corpus.manifest.code_system != resolver_config.catalog_system:
        raise CodeSystemMismatch(
            f"corpus {corpus.manifest.name!r} carries {corpus.manifest.code_system!r} gold codes "
            f"but the resolver's catalog is {resolver_config.catalog_system!r}; "
            "results of different code systems must not be mixed"
        )

    case_results: list[CaseResult] = []
    classifier_version: str | None = None
    for case in corpus.cases:
        resolution = resolver.resolve(case.text)
        classifier_version = classifier_version or resolution.classifier_version
        selected = (
            resolution.selected.code
            if resolution.status is IcdResolutionStatus.RESOLVED and resolution.selected is not None
            else None
        )
        case_results.append(
            CaseResult(
                case=case,
                status=resolution.status,
                selected_code=selected,
                candidate_codes=tuple(candidate.code for candidate in resolution.candidates),
            )
        )

    return EvalReport(
        corpus_name=corpus.manifest.name,
        corpus_revision=corpus.manifest.revision,
        corpus_checksum=corpus.manifest.checksum,
        code_system=corpus.manifest.code_system,
        classifier_version=classifier_version or "",
        resolver=resolver_config,
        ks=ks,
        results=_aggregate(case_results, ks),
        case_results=tuple(case_results),
    )


def ensure_comparable(first: EvalReport, second: EvalReport) -> None:
    """Refuse to compare or aggregate reports across classifier systems."""
    if (
        first.code_system != second.code_system
        or first.resolver.catalog_system != second.resolver.catalog_system
    ):
        raise CodeSystemMismatch(
            f"reports measure different code systems "
            f"({first.code_system!r} vs {second.code_system!r}); "
            "their metrics must not be compared or aggregated"
        )


def _aggregate(case_results: list[CaseResult], ks: tuple[int, ...]) -> EvalResults:
    pairs: list[CasePair] = [
        (
            frozenset(result.case.gold_codes),
            frozenset([result.selected_code] if result.selected_code is not None else []),
        )
        for result in case_results
    ]
    pools = [(frozenset(result.case.gold_codes), result.candidate_codes) for result in case_results]
    total = len(case_results)
    resolved = sum(1 for result in case_results if result.status is IcdResolutionStatus.RESOLVED)
    not_found = sum(1 for result in case_results if result.status is IcdResolutionStatus.NOT_FOUND)
    ambiguous = sum(1 for result in case_results if result.status is IcdResolutionStatus.AMBIGUOUS)
    return EvalResults(
        cases=total,
        coverage=resolved / total if total else 0.0,
        abstention_rate=not_found / total if total else 0.0,
        ambiguity_rate=ambiguous / total if total else 0.0,
        exact=ExactMetrics(micro=micro_prf(pairs), macro=macro_prf(pairs)),
        hierarchical_micro=hierarchical_micro_prf(pairs),
        category_micro=category_micro_prf(pairs),
        recall_at_k={k: recall_at_k(pools, k) for k in ks},
    )
