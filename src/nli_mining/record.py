"""Schema of one mined NLI label — the corpus contract [#11/FR-3][#83].

A record is a training pair for the note-level confidence scorer: the
**premise** is the canonical dialogue rendering, the **hypothesis** is the
canonical whole-note rendering, and the label says whether a human's action
implies the dialogue entails that note. Both strings come from
:mod:`soap.nli_scorer`, so a mined pair is byte-identical to what the live
scorer feeds the model.

The schema is deliberately source-agnostic: physician corrections (T35), LLM
editor decisions (T40) and publication (T41) all land in this one shape,
distinguished by :class:`LabelSource` and :class:`SourceEvent`. Mining only
reads decisions humans already made — it never trains, scores or calls a model.

Two granularities are kept apart on purpose. A note-level hypothesis carries no
ICD (``render_note`` renders claim text only), so a coding-only change is
invisible there: recording it at note level would emit two contradictory labels
for one identical hypothesis. Coding signal therefore lives in its own
``assessment`` stream, whose hypothesis does spell the ICD out.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

# Bumped whenever the record shape changes; exported in the T41 manifest so a
# consumer can tell which schema produced a corpus file.
SCHEMA_VERSION = "1.0"


class NliLabel(StrEnum):
    """Does the dialogue entail the note?"""

    ENTAILMENT = "entailment"
    NOT_ENTAILMENT = "not_entailment"


class LabelWeight(StrEnum):
    """How firmly the human action implies the label.

    ``HARD`` — the human ruled on this exact content (verified it, or replaced
    it with something else). ``SOFT`` — the action implies the label only
    indirectly, so the record is weak supervision: a deleted note may have been
    dropped as a duplicate or out of scope rather than as a hallucination.
    """

    HARD = "hard"
    SOFT = "soft"


class Granularity(StrEnum):
    """Which corpus stream a record belongs to; streams are never mixed."""

    NOTE = "note"
    ASSESSMENT = "assessment"


class LabelSource(StrEnum):
    """Which human decision channel produced the record."""

    PHYSICIAN = "physician"
    LLM_EDITOR = "llm_editor"
    PUBLICATION = "publication"


class SourceEvent(StrEnum):
    """The concrete human action a record was derived from."""

    # Physician corrections (T35, story #8).
    NOTE_DELETED = "note_deleted"
    NOTE_VERIFIED_UNCHANGED = "note_verified_unchanged"
    NOTE_EDITED = "note_edited"
    NOTE_DOCTOR_ADDED = "note_doctor_added"
    ASSESSMENT_ICD_CHANGED = "assessment_icd_changed"

    # LLM-editor decisions, per operation (T40, story #12).
    LLM_UPDATE_ACCEPTED = "llm_update_accepted"
    LLM_UPDATE_REJECTED = "llm_update_rejected"
    LLM_ADD_ACCEPTED = "llm_add_accepted"
    LLM_ADD_REJECTED = "llm_add_rejected"
    LLM_DELETE_ACCEPTED = "llm_delete_accepted"
    LLM_DELETE_REJECTED = "llm_delete_rejected"

    # EHR publication (T41, story #9).
    PUBLISHED_NOTE = "published_note"
    PUBLISHED_SUPERSEDED_ORIGINAL = "published_superseded_original"
    PUBLISHED_DROPPED_ORIGINAL = "published_dropped_original"


# Cross-source precedence, most authoritative first. Ordered by the strength of
# the human commitment behind the label: releasing a note into the patient's
# permanent record is a firmer statement than verifying it in the app, which is
# firmer than a verdict passed on a machine-proposed variant. Consumed by the
# deduplicator [#96][#97].
SOURCE_PRECEDENCE: tuple[LabelSource, ...] = (
    LabelSource.PUBLICATION,
    LabelSource.PHYSICIAN,
    LabelSource.LLM_EDITOR,
)


class InvalidRecord(Exception):
    """Raised when a record would not be usable as a training pair."""


@dataclass(frozen=True, slots=True)
class SelectionBias:
    """Why this record exists at all — the sampling filter behind the label.

    Labels only ever come from reports a clinician actually opened, so the
    corpus is not a random sample of production traffic [#11]. Carrying the
    reviewer and the correction state on every record keeps that visible
    downstream instead of leaving it to a footnote.
    """

    correction_status: str
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class NliLabelRecord:
    """One (premise, hypothesis, label) pair with its provenance.

    ``note_group_id`` is the lineage anchor — the original note's id where one
    exists — so every version of the same clinical note groups together across
    sources and revisions. ``pair_id`` is set only on the two records of a
    before/after pair, tying the rejected variant to the accepted one.
    """

    premise: str
    hypothesis: str
    label: NliLabel
    weight: LabelWeight
    granularity: Granularity
    source: LabelSource
    event: SourceEvent
    dialogue_id: str
    report_id: str
    note_group_id: str
    selection_bias: SelectionBias
    pair_id: str | None = None

    def __post_init__(self) -> None:
        """Reject a record that could not serve as a training pair.

        The type checker already guarantees the enums; what it cannot see is
        that every identifier and both sides of the pair are ``str``, so a blank
        one — or a field left unset and defaulted to ``""`` — would type-check
        cleanly and land in the corpus as an unusable row. Enforced here so a
        record is valid by construction, wherever it was built.
        """
        for name in ("premise", "hypothesis", "dialogue_id", "report_id", "note_group_id"):
            if not str(getattr(self, name)).strip():
                raise InvalidRecord(f"{name} must not be blank")
        if self.pair_id is not None and not self.pair_id.strip():
            raise InvalidRecord("pair_id must be a real id or absent, never blank")

    def event_key(self) -> str:
        """Identity of the *clinical event* this record describes.

        A record is a training pair, so its identity is the pair itself: the
        stream, the premise (fixed by the dialogue) and the hypothesis. Two
        records share a key when they say something about the same text in the
        same conversation — whatever their label, source or weight.

        Excluded on purpose:

        * the **label**, so a disagreement is settled by
          :data:`SOURCE_PRECEDENCE` instead of both contradictory records
          reaching the corpus;
        * ``note_group_id``, because lineage bookkeeping differs by source — an
          added note has no lineage until it is applied — and two identical
          pairs are duplicates however they were reached.
        """
        payload = " ".join((self.granularity.value, self.dialogue_id, self.hypothesis))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """The record as one JSONL line's worth of plain data [#97].

        Timestamps are ISO-8601 strings and every enum is its value, so a corpus
        file is readable without importing this package.
        """
        reviewed_at = self.selection_bias.reviewed_at
        return {
            "premise": self.premise,
            "hypothesis": self.hypothesis,
            "label": self.label.value,
            "weight": self.weight.value,
            "granularity": self.granularity.value,
            "source": self.source.value,
            "event": self.event.value,
            "dialogue_id": self.dialogue_id,
            "report_id": self.report_id,
            "note_group_id": self.note_group_id,
            "pair_id": self.pair_id,
            "selection_bias": {
                "correction_status": self.selection_bias.correction_status,
                "reviewed_by": self.selection_bias.reviewed_by,
                "reviewed_at": None if reviewed_at is None else reviewed_at.isoformat(),
            },
        }
