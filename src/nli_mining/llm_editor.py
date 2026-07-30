"""LLM-editor decisions as NLI labels [#96/T40].

The story-#12 editor never edits anything itself: it proposes operations and the
doctor decides each one. Every decision is a verdict on a concrete piece of text,
which makes the durable proposal log a second label source alongside physician
corrections (T35) — and a richer one, since it keeps the *rejected* variant too,
which the correction aggregate alone never records.

Decisions are read **per operation**, not per proposal: a doctor may accept one
operation of a proposal and reject the next, and a proposal-level verdict would
smear the two together.

============================  ==========================================  ======
Doctor's decision             Label                                       Weight
============================  ==========================================  ======
accepted an update            before not entailed / proposed entailed     hard
accepted an add               proposed note entailed                      hard
accepted a delete             removed note not entailed                   soft
rejected an update            before entailed / proposed not entailed     hard
rejected an add               proposed note not entailed                  hard
rejected a delete             the note the doctor kept is entailed        hard
============================  ==========================================  ======

Accepted deletion is soft for the same reason it is under T35: a note may be
dropped as a duplicate or out of scope rather than as unsupported.

**Auto-rejects are skipped.** When a doctor edits the correction by hand, the
pending operations of the active proposal are rejected automatically and stamped
:data:`~soap.proposal.AUTO_REJECT_DOCTOR_EDIT`. That marks the proposal stale —
the doctor never looked at it — so reading it as a verdict would put labels in
the corpus that nobody ever gave. Pending operations are skipped for the same
reason: no verdict yet.

Pure: an encounter in, records out. Nothing here trains or scores a model.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import ClassVar

from soap.correction import CorrectedNote
from soap.proposal import (
    AUTO_REJECT_DOCTOR_EDIT,
    OperationDecision,
    OperationType,
    ProposalOperation,
    ProposedNote,
)

from .record import (
    Granularity,
    LabelSource,
    LabelWeight,
    NliLabel,
    NliLabelRecord,
    SelectionBias,
    SourceEvent,
)
from .rendering import render_dialogue, render_note, render_proposed_note
from .source import NliLabelMiner, ReviewedEncounter


@dataclass(frozen=True, slots=True)
class _Context:
    """The per-encounter constants every record of that encounter repeats."""

    premise: str
    bias: SelectionBias
    dialogue_id: str
    report_id: str


class LlmEditorDecisionMiner(NliLabelMiner):
    """Mines note-level labels from a doctor's per-operation editor decisions."""

    source: ClassVar[LabelSource] = LabelSource.LLM_EDITOR

    def mine(self, encounter: ReviewedEncounter) -> list[NliLabelRecord]:
        session = encounter.editor_session
        if session is None:
            return []

        correction = encounter.correction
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

        return [
            record
            for proposal in session.proposals
            for operation in proposal.operations
            if _is_verdict(operation)
            for record in self._operation(operation, context)
        ]

    def _operation(self, operation: ProposalOperation, context: _Context) -> list[NliLabelRecord]:
        accepted = operation.decision is OperationDecision.ACCEPTED
        group_id = _group_id(operation)

        if operation.type is OperationType.DELETE_NOTE:
            return self._delete(operation, context, group_id, accepted=accepted)
        if operation.type is OperationType.ADD_NOTE:
            return self._add(operation, context, group_id, accepted=accepted)
        return self._update(operation, context, group_id, accepted=accepted)

    def _delete(
        self,
        operation: ProposalOperation,
        context: _Context,
        group_id: str,
        *,
        accepted: bool,
    ) -> list[NliLabelRecord]:
        """Accepted: the note went, weakly against it. Rejected: the doctor kept it."""
        if operation.before is None:
            return []
        return _maybe(
            _build(
                context,
                hypothesis=render_note(operation.before),
                label=NliLabel.NOT_ENTAILMENT if accepted else NliLabel.ENTAILMENT,
                weight=LabelWeight.SOFT if accepted else LabelWeight.HARD,
                event=(
                    SourceEvent.LLM_DELETE_ACCEPTED if accepted else SourceEvent.LLM_DELETE_REJECTED
                ),
                note_group_id=group_id,
            )
        )

    def _add(
        self,
        operation: ProposalOperation,
        context: _Context,
        group_id: str,
        *,
        accepted: bool,
    ) -> list[NliLabelRecord]:
        """Only the proposed side exists — there is no note it replaced."""
        if operation.proposed is None:
            return []
        return _maybe(
            _build(
                context,
                hypothesis=render_proposed_note(operation.proposed),
                label=NliLabel.ENTAILMENT if accepted else NliLabel.NOT_ENTAILMENT,
                weight=LabelWeight.HARD,
                event=(SourceEvent.LLM_ADD_ACCEPTED if accepted else SourceEvent.LLM_ADD_REJECTED),
                note_group_id=group_id,
            )
        )

    def _update(
        self,
        operation: ProposalOperation,
        context: _Context,
        group_id: str,
        *,
        accepted: bool,
    ) -> list[NliLabelRecord]:
        """Both sides exist, so an update is the one shape that always pairs."""
        before: CorrectedNote | None = operation.before
        proposed: ProposedNote | None = operation.proposed
        if before is None or proposed is None:
            return []

        event = SourceEvent.LLM_UPDATE_ACCEPTED if accepted else SourceEvent.LLM_UPDATE_REJECTED
        pair_id = _pair_id(context.dialogue_id, str(operation.id), event)
        kept, replaced = (
            (NliLabel.NOT_ENTAILMENT, NliLabel.ENTAILMENT)
            if accepted
            else (NliLabel.ENTAILMENT, NliLabel.NOT_ENTAILMENT)
        )
        return _maybe(
            _build(
                context,
                hypothesis=render_note(before),
                label=kept,
                weight=LabelWeight.HARD,
                event=event,
                note_group_id=group_id,
                pair_id=pair_id,
            ),
            _build(
                context,
                hypothesis=render_proposed_note(proposed),
                label=replaced,
                weight=LabelWeight.HARD,
                event=event,
                note_group_id=group_id,
                pair_id=pair_id,
            ),
        )


def _is_verdict(operation: ProposalOperation) -> bool:
    """True when the doctor actually ruled on this operation's content."""
    if operation.decision is OperationDecision.PENDING:
        return False
    return not (
        operation.decision is OperationDecision.REJECTED
        and operation.decision_reason == AUTO_REJECT_DOCTOR_EDIT
    )


def _group_id(operation: ProposalOperation) -> str:
    """Lineage anchor, matching what the physician source uses for the same note.

    An update or delete snapshots its target, so the anchor is that note's own
    lineage — its ``source_note_id`` where it has one, exactly the id T35 groups
    by. An add has no note yet, so the operation stands in for it; the key that
    deduplication actually uses is the text, so this only affects provenance.
    """
    before = operation.before
    if before is None:
        return str(operation.id)
    return str(before.source_note_id if before.source_note_id is not None else before.id)


def _build(
    context: _Context,
    *,
    hypothesis: str,
    label: NliLabel,
    weight: LabelWeight,
    event: SourceEvent,
    note_group_id: str,
    pair_id: str | None = None,
) -> NliLabelRecord | None:
    if not hypothesis.strip():
        return None
    return NliLabelRecord(
        premise=context.premise,
        hypothesis=hypothesis,
        label=label,
        weight=weight,
        granularity=Granularity.NOTE,
        source=LabelSource.LLM_EDITOR,
        event=event,
        dialogue_id=context.dialogue_id,
        report_id=context.report_id,
        note_group_id=note_group_id,
        selection_bias=context.bias,
        pair_id=pair_id,
    )


def _maybe(*records: NliLabelRecord | None) -> list[NliLabelRecord]:
    """Drop records whose hypothesis rendered empty; keep a pair whole or not at all."""
    kept = [record for record in records if record is not None]
    return kept if len(kept) == len(records) else []


def _pair_id(dialogue_id: str, operation_id: str, event: SourceEvent) -> str:
    """Derived from the operation, so re-running mints the same id."""
    payload = " ".join((dialogue_id, operation_id, event.value))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
