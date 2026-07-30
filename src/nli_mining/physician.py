"""Physician corrections as NLI labels — the foundation source [#83/T35].

What a doctor did to a generated note is a verdict on it, and this module reads
those verdicts off the story-#8 correction aggregate:

===========================  ==========================================  ======
Doctor's action              Label                                       Weight
===========================  ==========================================  ======
verified a note unchanged    the note is entailed                        hard
edited a note                original not entailed / corrected entailed  hard
deleted a note               the note is not entailed                    soft
wrote a note of their own    the note is entailed                        hard
changed only the ICD         assessment stream, see below                hard
===========================  ==========================================  ======

Deletion is the one soft label: a doctor may drop a note because it is a
duplicate or out of scope, not because the dialogue fails to support it, so the
record is weak supervision rather than a clean negative.

An edit yields a **pair** — the model's version as the negative and the
doctor's as the positive — sharing a ``pair_id`` so a ranking objective can use
them together instead of as two unrelated points.

Coding changes go to the ``assessment`` stream. They have to: ``render_note``
omits ICD, so at note level a re-coded note is textually identical to the
original, and labelling it there would put two opposite labels on one string.

Only a correction the doctor has finished with (verified or beyond) is mined. A
draft is mid-edit, so nothing in it is a verdict yet.

Pure: an encounter in, records out. Nothing here trains or scores a model.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import ClassVar

from soap.correction import CorrectedNote, CorrectionStatus
from soap.soap import SoapNote

from .record import (
    Granularity,
    LabelSource,
    LabelWeight,
    NliLabel,
    NliLabelRecord,
    SelectionBias,
    SourceEvent,
)
from .rendering import icd_signature, render_assessment, render_dialogue, render_note
from .source import NliLabelMiner, ReviewedEncounter


@dataclass(frozen=True, slots=True)
class _Context:
    """The per-encounter constants every record of that encounter repeats."""

    premise: str
    bias: SelectionBias
    dialogue_id: str
    report_id: str


class PhysicianCorrectionMiner(NliLabelMiner):
    """Mines note-level and assessment-level labels from a doctor's correction."""

    source: ClassVar[LabelSource] = LabelSource.PHYSICIAN

    def mine(self, encounter: ReviewedEncounter) -> list[NliLabelRecord]:
        correction = encounter.correction
        if correction.status is CorrectionStatus.DRAFT:
            return []

        context = _Context(
            premise=render_dialogue(encounter.dialogue),
            bias=SelectionBias(
                correction_status=correction.status.value,
                reviewed_by=correction.verified_by,
                reviewed_at=correction.verified_at,
            ),
            dialogue_id=str(encounter.dialogue.id),
            report_id=str(encounter.report.id),
        )

        corrected_by_source = {
            note.source_note_id: note
            for note in correction.notes
            if note.source_note_id is not None
        }

        records: list[NliLabelRecord] = []
        for original in encounter.report.notes:
            corrected = corrected_by_source.get(original.id)
            if corrected is None:
                records.extend(self._deleted(original, context))
            else:
                records.extend(self._kept(original, corrected, context))
        for note in correction.notes:
            if note.source_note_id is None:
                records.extend(self._doctor_added(note, context))
        return records

    # --- one original note, by what became of it --------------------------- #

    def _deleted(self, original: SoapNote, context: _Context) -> list[NliLabelRecord]:
        """The doctor dropped this note: weak negative, see the module docstring."""
        return _maybe(
            _build(
                context,
                hypothesis=render_note(original),
                label=NliLabel.NOT_ENTAILMENT,
                weight=LabelWeight.SOFT,
                event=SourceEvent.NOTE_DELETED,
                note_group_id=str(original.id),
            )
        )

    def _kept(
        self, original: SoapNote, corrected: CorrectedNote, context: _Context
    ) -> list[NliLabelRecord]:
        group_id = str(original.id)
        before = render_note(original)
        after = render_note(corrected)

        if before == after:
            records = _maybe(
                _build(
                    context,
                    hypothesis=after,
                    label=NliLabel.ENTAILMENT,
                    weight=LabelWeight.HARD,
                    event=SourceEvent.NOTE_VERIFIED_UNCHANGED,
                    note_group_id=group_id,
                )
            )
        else:
            pair_id = _pair_id(context.dialogue_id, group_id, SourceEvent.NOTE_EDITED)
            records = _maybe(
                _build(
                    context,
                    hypothesis=before,
                    label=NliLabel.NOT_ENTAILMENT,
                    weight=LabelWeight.HARD,
                    event=SourceEvent.NOTE_EDITED,
                    note_group_id=group_id,
                    pair_id=pair_id,
                ),
                _build(
                    context,
                    hypothesis=after,
                    label=NliLabel.ENTAILMENT,
                    weight=LabelWeight.HARD,
                    event=SourceEvent.NOTE_EDITED,
                    note_group_id=group_id,
                    pair_id=pair_id,
                ),
            )

        return records + self._recoded(original, corrected, context, group_id)

    def _recoded(
        self,
        original: SoapNote,
        corrected: CorrectedNote,
        context: _Context,
        group_id: str,
    ) -> list[NliLabelRecord]:
        """Assessment-stream pair, emitted whenever the coding changed.

        The contract calls out coding-*only* changes because those are the ones
        note level cannot see. We emit the pair whenever the ICD moved, so the
        coding signal survives even when the prose changed in the same edit; the
        streams stay separate either way, so the two never contradict.
        """
        if icd_signature(original.assessment) == icd_signature(corrected.assessment):
            return []
        pair_id = _pair_id(context.dialogue_id, group_id, SourceEvent.ASSESSMENT_ICD_CHANGED)
        return _maybe(
            _build(
                context,
                hypothesis=render_assessment(original),
                label=NliLabel.NOT_ENTAILMENT,
                weight=LabelWeight.HARD,
                event=SourceEvent.ASSESSMENT_ICD_CHANGED,
                note_group_id=group_id,
                pair_id=pair_id,
                granularity=Granularity.ASSESSMENT,
            ),
            _build(
                context,
                hypothesis=render_assessment(corrected),
                label=NliLabel.ENTAILMENT,
                weight=LabelWeight.HARD,
                event=SourceEvent.ASSESSMENT_ICD_CHANGED,
                note_group_id=group_id,
                pair_id=pair_id,
                granularity=Granularity.ASSESSMENT,
            ),
        )

    def _doctor_added(self, note: CorrectedNote, context: _Context) -> list[NliLabelRecord]:
        """A note the doctor wrote and verified themselves: their own positive.

        Beyond the letter of the T35 table, which only maps what happened to
        *generated* notes. Included because a clinician-authored, verified note
        is the cleanest positive the workflow produces; it carries its own event
        so it can be filtered back out if that judgement is not wanted.
        """
        return _maybe(
            _build(
                context,
                hypothesis=render_note(note),
                label=NliLabel.ENTAILMENT,
                weight=LabelWeight.HARD,
                event=SourceEvent.NOTE_DOCTOR_ADDED,
                note_group_id=str(note.id),
            )
        )


def _build(
    context: _Context,
    *,
    hypothesis: str,
    label: NliLabel,
    weight: LabelWeight,
    event: SourceEvent,
    note_group_id: str,
    pair_id: str | None = None,
    granularity: Granularity = Granularity.NOTE,
) -> NliLabelRecord | None:
    if not hypothesis.strip():
        return None
    return NliLabelRecord(
        premise=context.premise,
        hypothesis=hypothesis,
        label=label,
        weight=weight,
        granularity=granularity,
        source=LabelSource.PHYSICIAN,
        event=event,
        dialogue_id=context.dialogue_id,
        report_id=context.report_id,
        note_group_id=note_group_id,
        selection_bias=context.bias,
        pair_id=pair_id,
    )


def _maybe(*records: NliLabelRecord | None) -> list[NliLabelRecord]:
    """Drop records whose hypothesis rendered empty — an empty note teaches nothing.

    Applied per group, so a pair is kept only if both halves carry text: half a
    pair would leave a dangling ``pair_id``.
    """
    kept = [record for record in records if record is not None]
    return kept if len(kept) == len(records) else []


def _pair_id(dialogue_id: str, note_group_id: str, event: SourceEvent) -> str:
    """A pair id derived from the edit itself, so re-running mints the same one."""
    payload = " ".join((dialogue_id, note_group_id, event.value))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
