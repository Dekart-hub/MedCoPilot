"""Pure metric functions over (gold, predicted) code sets.

Everything here is deterministic arithmetic on sets — no resolver, no I/O —
so the numbers a report carries can always be re-derived by hand.

Aggregation conventions (pinned by the hand-calculated tests):

* **micro** — counts pooled over all (case, code) pairs.
* **macro** — per-label averaging: P/R/F1 are computed per code over the
  union of every gold and predicted code in the corpus, then averaged. This is
  the convention of the ICD-coding literature (macro-F1 over the label set),
  chosen over per-case averaging.
* **hierarchical** — both sets are expanded with their ICD-10 ancestor chains
  before micro counting, so a prediction that lands on a parent or sibling of
  the gold code earns partial credit through the shared ancestors.

Ancestors are derived syntactically from the code itself: ICD-10 encodes its
hierarchy lexically (``E11.65`` → ``E11.6`` → ``E11``). Blocks and chapters
are not part of the chain — they are not visible in the code string and not
present in the flat dictionary.

Undefined ratios (empty denominators) are reported as 0.0.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

# A per-case outcome the aggregate metrics consume: what was acceptable and
# what the resolver committed to.
type CasePair = tuple[frozenset[str], frozenset[str]]  # (gold, predicted)


@dataclass(frozen=True, slots=True)
class Prf:
    precision: float
    recall: float
    f1: float


def ancestors(code: str) -> tuple[str, ...]:
    """Ancestor chain of ``code``, nearest first: ``E11.65`` → ``(E11.6, E11)``.

    A three-character category (``I10``, ``J18``) has no ancestors.
    """
    head, dot, tail = code.partition(".")
    if not dot or not tail:
        return ()
    chain = [f"{head}.{tail[:length]}" for length in range(len(tail) - 1, 0, -1)]
    chain.append(head)
    return tuple(chain)


def expand_with_ancestors(codes: frozenset[str]) -> frozenset[str]:
    """The codes plus every ancestor of each — the hierarchical comparison set."""
    expanded = set(codes)
    for code in codes:
        expanded.update(ancestors(code))
    return frozenset(expanded)


def category(code: str) -> str:
    """The three-character rubric of a code: ``E11.65`` → ``E11``."""
    return code.partition(".")[0]


def micro_prf(pairs: Sequence[CasePair]) -> Prf:
    """P/R/F1 with counts pooled over all (case, code) pairs."""
    tp = fp = fn = 0
    for gold, predicted in pairs:
        tp += len(gold & predicted)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
    return _prf(tp, fp, fn)


def macro_prf(pairs: Sequence[CasePair]) -> Prf:
    """P/R/F1 averaged per label over the union of gold and predicted codes."""
    labels = frozenset().union(*(gold | predicted for gold, predicted in pairs)) if pairs else ()
    if not labels:
        return Prf(precision=0.0, recall=0.0, f1=0.0)
    per_label = []
    for label in labels:
        tp = fp = fn = 0
        for gold, predicted in pairs:
            if label in predicted and label in gold:
                tp += 1
            elif label in predicted:
                fp += 1
            elif label in gold:
                fn += 1
        per_label.append(_prf(tp, fp, fn))
    count = len(per_label)
    return Prf(
        precision=sum(prf.precision for prf in per_label) / count,
        recall=sum(prf.recall for prf in per_label) / count,
        f1=sum(prf.f1 for prf in per_label) / count,
    )


def hierarchical_micro_prf(pairs: Sequence[CasePair]) -> Prf:
    """Micro P/R/F1 after expanding both sides with ancestor chains."""
    return micro_prf(
        [
            (expand_with_ancestors(gold), expand_with_ancestors(predicted))
            for gold, predicted in pairs
        ]
    )


def category_micro_prf(pairs: Sequence[CasePair]) -> Prf:
    """Micro P/R/F1 with both sides truncated to their three-character rubric."""
    return micro_prf(
        [
            (
                frozenset(category(code) for code in gold),
                frozenset(category(code) for code in predicted),
            )
            for gold, predicted in pairs
        ]
    )


def recall_at_k(
    gold_and_candidates: Sequence[tuple[frozenset[str], Sequence[str]]], k: int
) -> float:
    """Share of gold codes present among each case's top-``k`` candidates.

    Candidates are the resolver's ranked pool — they count here regardless of
    whether the case resolved, abstained or was ambiguous: recall@k measures
    what the pool *offered*, not what was committed.
    """
    found = total = 0
    for gold, candidates in gold_and_candidates:
        total += len(gold)
        found += len(gold & frozenset(candidates[:k]))
    return found / total if total else 0.0


def _prf(tp: int, fp: int, fn: int) -> Prf:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Prf(precision=precision, recall=recall, f1=f1)
