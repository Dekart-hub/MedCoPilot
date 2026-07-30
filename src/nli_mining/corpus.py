"""Assemble mined records into a splittable, describable corpus [#97/T41].

The story's closing step. Records from every source arrive deduplicated; this
module decides which split each one lands in and summarises the result in a
manifest. Still pure — writing files is :mod:`nli_mining.export`'s job.

**The split is by dialogue, never by record.** Records of one encounter share a
premise, and several of them share near-identical hypotheses (the two halves of
an edit differ by a few words). Splitting per record would put those on both
sides of the train/test line, and the evaluation would be measuring
memorisation. Assigning whole dialogues is what makes the numbers mean anything.

Assignment is a hash of the dialogue id, not a shuffle, which buys two things:
re-running yields the identical split, and adding new dialogues leaves the
existing ones where they were — a corpus can grow without silently invalidating
every metric measured against the previous one.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .record import SCHEMA_VERSION, NliLabelRecord

_HASH_SPACE = 10_000

SELECTION_BIAS_WARNING = (
    "Labels exist only for reports a clinician opened and acted on. This corpus "
    "is not a random sample of production traffic: metrics computed on it "
    "describe reviewed encounters, not all encounters."
)

NOT_A_TRAINING_ARTEFACT = (
    "Mined from human decisions already recorded in the product. No model was "
    "trained, fine-tuned or called to produce this corpus."
)


class Split(StrEnum):
    """Which partition a dialogue — and so all of its records — belongs to."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class InvalidSplitRatios(Exception):
    """Raised when the requested split ratios are not a usable distribution."""


@dataclass(frozen=True, slots=True)
class SplitRatios:
    """Target share of *dialogues* per split; they must sum to 1."""

    train: float = 0.8
    validation: float = 0.1
    test: float = 0.1

    def __post_init__(self) -> None:
        for value in (self.train, self.validation, self.test):
            if value < 0:
                raise InvalidSplitRatios("split ratios cannot be negative")
        if abs(self.train + self.validation + self.test - 1.0) > 1e-9:
            raise InvalidSplitRatios("split ratios must sum to 1")


@dataclass(frozen=True, slots=True)
class NliCorpus:
    """Deduplicated records grouped by split, plus the manifest describing them."""

    splits: dict[Split, list[NliLabelRecord]]
    manifest: dict[str, Any]

    def records(self) -> list[NliLabelRecord]:
        """Every record, split order first, input order within a split."""
        return [record for split in Split for record in self.splits.get(split, [])]


DEFAULT_RATIOS = SplitRatios()


def assign_split(dialogue_id: str, ratios: SplitRatios = DEFAULT_RATIOS) -> Split:
    """Place a dialogue in a split deterministically, from its id alone.

    Independent of the rest of the corpus, which is the property that keeps the
    assignment stable as data is added: a dialogue's split never depends on how
    many others were mined alongside it.
    """
    digest = hashlib.sha256(dialogue_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % _HASH_SPACE
    train_edge = ratios.train * _HASH_SPACE
    validation_edge = train_edge + ratios.validation * _HASH_SPACE
    if bucket < train_edge:
        return Split.TRAIN
    if bucket < validation_edge:
        return Split.VALIDATION
    return Split.TEST


def build_corpus(
    records: Iterable[NliLabelRecord], ratios: SplitRatios = DEFAULT_RATIOS
) -> NliCorpus:
    """Group records into splits by dialogue and describe the result."""
    materialised = list(records)
    splits: dict[Split, list[NliLabelRecord]] = {split: [] for split in Split}
    for record in materialised:
        splits[assign_split(record.dialogue_id, ratios)].append(record)
    return NliCorpus(splits=splits, manifest=_manifest(materialised, splits))


def _manifest(
    records: Sequence[NliLabelRecord], splits: dict[Split, list[NliLabelRecord]]
) -> dict[str, Any]:
    """Describe the corpus: shape, provenance and the caveats that travel with it.

    Deliberately free of a timestamp. A manifest that changed on every run would
    make re-mining look like a new corpus; the content hash identifies it
    instead, and two runs over the same data produce byte-identical files.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "content_hash": content_hash(records),
        "total_records": len(records),
        "dialogues": len({record.dialogue_id for record in records}),
        "counts": {
            "by_source": _tally(record.source.value for record in records),
            "by_event": _tally(record.event.value for record in records),
            "by_label": _tally(record.label.value for record in records),
            "by_weight": _tally(record.weight.value for record in records),
            "by_granularity": _tally(record.granularity.value for record in records),
            "by_split": {split.value: len(splits[split]) for split in Split if splits.get(split)},
        },
        "dialogues_by_split": {
            split.value: len({record.dialogue_id for record in splits[split]})
            for split in Split
            if splits.get(split)
        },
        "pairs": sum(1 for record in records if record.pair_id is not None) // 2,
        "warnings": {
            "selection_bias": SELECTION_BIAS_WARNING,
            "not_a_training_artefact": NOT_A_TRAINING_ARTEFACT,
        },
    }


def content_hash(records: Sequence[NliLabelRecord]) -> str:
    """Identity of the corpus content, order-independent.

    Order-independent so a rerun that visits encounters in another order is
    still recognisably the same corpus.
    """
    keys = sorted(f"{record.event_key()}:{record.label.value}" for record in records)
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()


def _tally(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))
