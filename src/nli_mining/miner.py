"""``MineNliLabels`` — run the registered sources and settle their overlaps [#83].

The miner is a fold: every source sees every encounter, and the records they
produce go through one deduplicator. That is the whole pipeline. Sources are
constructor-injected, so T40 and T41 extend the corpus by registering a miner
rather than by touching this module.

Deduplication is keyed on the *clinical event*
(:meth:`~nli_mining.record.NliLabelRecord.event_key`), not on the record, which
gives two properties the story asks for. A repeated run collapses onto itself,
so re-mining is idempotent. And when two sources disagree about the same note
content, :data:`~nli_mining.record.SOURCE_PRECEDENCE` picks one instead of
letting both contradictory labels into the corpus.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace

from .llm_editor import LlmEditorDecisionMiner
from .physician import PhysicianCorrectionMiner
from .publication import PublicationLabelMiner
from .record import SOURCE_PRECEDENCE, LabelWeight, NliLabelRecord
from .source import NliLabelMiner, ReviewedEncounter


class MineNliLabels:
    """Mines NLI labels from reviewed encounters using the registered sources."""

    def __init__(self, sources: Sequence[NliLabelMiner] | None = None) -> None:
        """Default to every decision channel there is; pass ``sources`` to narrow it.

        Order matters only for readability: which record survives a collision is
        decided by :data:`~nli_mining.record.SOURCE_PRECEDENCE`, not by the order
        sources happen to run in.
        """
        self._sources: tuple[NliLabelMiner, ...] = (
            tuple(sources)
            if sources is not None
            else (
                PhysicianCorrectionMiner(),
                LlmEditorDecisionMiner(),
                PublicationLabelMiner(),
            )
        )

    def run(self, encounters: Iterable[ReviewedEncounter]) -> list[NliLabelRecord]:
        """Mine every encounter with every source, deduplicated, order preserved."""
        mined = [
            record
            for encounter in encounters
            for source in self._sources
            for record in source.mine(encounter)
        ]
        return deduplicate(mined)


def deduplicate(records: Sequence[NliLabelRecord]) -> list[NliLabelRecord]:
    """Keep one record per clinical event, most authoritative first.

    Ranking is source precedence, then a hard label over a soft one: within a
    single source the firmer verdict about the same content is the one to keep.
    Ties leave the earlier record in place, so the result is deterministic for a
    given input order.
    """
    best: dict[str, NliLabelRecord] = {}
    order: list[str] = []
    for record in records:
        key = record.event_key()
        incumbent = best.get(key)
        if incumbent is None:
            best[key] = record
            order.append(key)
        elif _rank(record) < _rank(incumbent):
            best[key] = record
    return _unpair_orphans([best[key] for key in order])


def _rank(record: NliLabelRecord) -> tuple[int, int]:
    """Lower sorts better: authoritative source first, then hard over soft."""
    return (
        SOURCE_PRECEDENCE.index(record.source),
        0 if record.weight is LabelWeight.HARD else 1,
    )


def _unpair_orphans(records: Sequence[NliLabelRecord]) -> list[NliLabelRecord]:
    """Clear ``pair_id`` where deduplication removed the other half.

    A pair id promises exactly two records — the rejected variant and the
    accepted one. If a higher-precedence source displaced one half, the survivor
    is still a valid standalone label, so it is kept and demoted rather than
    dropped, and no consumer is left chasing a partner that is not there.
    """
    counts: dict[str, int] = {}
    for record in records:
        if record.pair_id is not None:
            counts[record.pair_id] = counts.get(record.pair_id, 0) + 1
    return [
        record
        if record.pair_id is None or counts[record.pair_id] == 2
        else replace(record, pair_id=None)
        for record in records
    ]
