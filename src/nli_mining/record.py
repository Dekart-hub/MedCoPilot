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


# Cross-source precedence, most authoritative first. Ordered by how directly the
# human ruled on the exact content: a doctor's own verified version outranks the
# release of that version to the record, which outranks a verdict passed on a
# machine-proposed variant. Consumed by the deduplicator [#96][#97].
SOURCE_PRECEDENCE: tuple[LabelSource, ...] = (
    LabelSource.PHYSICIAN,
    LabelSource.PUBLICATION,
    LabelSource.LLM_EDITOR,
)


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
