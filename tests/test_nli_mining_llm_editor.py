"""LLM-editor label mining: one fixture per decision shape (T40, #96)."""

from __future__ import annotations

from datetime import UTC, datetime

from dialogue.dialogue import Dialogue
from nli_mining import (
    LabelSource,
    LabelWeight,
    LlmEditorDecisionMiner,
    MineNliLabels,
    NliLabel,
    NliLabelRecord,
    ReviewedEncounter,
    SourceEvent,
)
from shared.value_objects import Id
from soap.correction import SoapReportCorrection
from soap.nli_scorer import render_note, render_sections
from soap.proposal import (
    AUTO_REJECT_DOCTOR_EDIT,
    AddNoteOperation,
    CorrectionEditorSession,
    DeleteNoteOperation,
    OperationSpec,
    ProposedClaim,
    ProposedNote,
    UpdateNoteOperation,
)
from soap.soap import SoapClaim, SoapNote, SoapReport, TurnCitation

_CREATED = datetime(2026, 7, 20, 9, 0, tzinfo=UTC)
_LATER = datetime(2026, 7, 20, 9, 30, tzinfo=UTC)
_DECIDED = datetime(2026, 7, 20, 9, 45, tzinfo=UTC)
_DOCTOR = "doctor-1"


# --- fixtures --------------------------------------------------------------- #


def _dialogue() -> Dialogue:
    dialogue = Dialogue.start()
    dialogue.add_turn("patient", "I have had a cough and fever for three days.")
    dialogue.add_turn("doctor", "Crackles in the right lower lobe.")
    return dialogue


def _claim(text: str) -> SoapClaim:
    return SoapClaim(
        id=Id.new(), text=text, citations=[TurnCitation(turn_id=Id.new(), quote="source")]
    )


def _proposed(text: str = "Productive cough for three days.") -> ProposedNote:
    return ProposedNote(
        subjective=[ProposedClaim(text=text, citations=[TurnCitation(turn_id=Id.new())])]
    )


def _report() -> SoapReport:
    return SoapReport(
        id=Id.new(),
        notes=[SoapNote(id=Id.new(), subjective=[_claim("Cough and fever for three days.")])],
    )


def _encounter(
    operations: list[OperationSpec],
    *,
    decide: str | None = "accept",
    reason: str | None = None,
) -> ReviewedEncounter:
    """One report, one proposal, every operation given the same verdict."""
    report = _report()
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    session = CorrectionEditorSession.start(correction.id, created_at=_CREATED)
    proposal = session.propose(
        correction,
        user_request="Tidy the notes.",
        model_id="medgemma-4b-it",
        prompt_version="v1",
        operations=operations,
        at=_LATER,
    )
    for operation in proposal.operations:
        if decide == "accept":
            proposal.accept_operation(operation.id, correction, at=_DECIDED)
        elif decide == "reject":
            proposal.reject_operation(operation.id, at=_DECIDED, reason=reason)
    correction.verify(_DOCTOR, at=_DECIDED)
    return ReviewedEncounter(
        dialogue=_dialogue(),
        report=report,
        correction=correction,
        editor_session=session,
    )


def _mine(encounter: ReviewedEncounter) -> list[NliLabelRecord]:
    return LlmEditorDecisionMiner().mine(encounter)


def _target(encounter: ReviewedEncounter) -> object:
    return encounter.correction.notes[0].id


# --- accepted --------------------------------------------------------------- #


def test_accepted_update_pairs_the_old_against_the_new() -> None:
    report = _report()
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    session = CorrectionEditorSession.start(correction.id, created_at=_CREATED)
    before_text = render_note(correction.notes[0])
    proposed = _proposed()
    proposal = session.propose(
        correction,
        user_request="Sharpen the subjective.",
        model_id="medgemma-4b-it",
        prompt_version="v1",
        operations=[UpdateNoteOperation(correction.notes[0].id, proposed)],
        at=_LATER,
    )
    proposal.accept_operation(proposal.operations[0].id, correction, at=_DECIDED)
    correction.verify(_DOCTOR, at=_DECIDED)
    encounter = ReviewedEncounter(
        dialogue=_dialogue(), report=report, correction=correction, editor_session=session
    )

    records = _mine(encounter)

    assert len(records) == 2
    old, new = records
    assert old.hypothesis == before_text
    assert old.label is NliLabel.NOT_ENTAILMENT
    assert new.hypothesis == render_sections(proposed.sections())
    assert new.label is NliLabel.ENTAILMENT
    assert old.weight is new.weight is LabelWeight.HARD
    assert old.pair_id is not None and old.pair_id == new.pair_id
    assert {record.event for record in records} == {SourceEvent.LLM_UPDATE_ACCEPTED}
    assert {record.source for record in records} == {LabelSource.LLM_EDITOR}


def test_accepted_add_is_a_single_positive() -> None:
    encounter = _encounter([AddNoteOperation(_proposed("Seasonal allergy history."))])

    records = _mine(encounter)

    assert len(records) == 1
    assert records[0].label is NliLabel.ENTAILMENT
    assert records[0].weight is LabelWeight.HARD
    assert records[0].event is SourceEvent.LLM_ADD_ACCEPTED
    assert records[0].pair_id is None


def test_accepted_delete_is_a_soft_negative() -> None:
    report = _report()
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    session = CorrectionEditorSession.start(correction.id, created_at=_CREATED)
    removed_text = render_note(correction.notes[0])
    proposal = session.propose(
        correction,
        user_request="Drop the duplicate.",
        model_id="medgemma-4b-it",
        prompt_version="v1",
        operations=[DeleteNoteOperation(correction.notes[0].id)],
        at=_LATER,
    )
    proposal.accept_operation(proposal.operations[0].id, correction, at=_DECIDED)
    correction.verify(_DOCTOR, at=_DECIDED)
    encounter = ReviewedEncounter(
        dialogue=_dialogue(), report=report, correction=correction, editor_session=session
    )

    records = _mine(encounter)

    assert len(records) == 1
    assert records[0].hypothesis == removed_text
    assert records[0].label is NliLabel.NOT_ENTAILMENT
    assert records[0].weight is LabelWeight.SOFT
    assert records[0].event is SourceEvent.LLM_DELETE_ACCEPTED


# --- rejected --------------------------------------------------------------- #


def test_rejected_update_flips_the_pair() -> None:
    report = _report()
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    session = CorrectionEditorSession.start(correction.id, created_at=_CREATED)
    kept_text = render_note(correction.notes[0])
    proposal = session.propose(
        correction,
        user_request="Rewrite it.",
        model_id="medgemma-4b-it",
        prompt_version="v1",
        operations=[UpdateNoteOperation(correction.notes[0].id, _proposed())],
        at=_LATER,
    )
    proposal.reject_operation(proposal.operations[0].id, at=_DECIDED, reason="wording is fine")
    correction.verify(_DOCTOR, at=_DECIDED)
    encounter = ReviewedEncounter(
        dialogue=_dialogue(), report=report, correction=correction, editor_session=session
    )

    records = _mine(encounter)

    assert len(records) == 2
    kept, declined = records
    # The doctor kept their note and turned the variant down.
    assert kept.hypothesis == kept_text
    assert kept.label is NliLabel.ENTAILMENT
    assert declined.label is NliLabel.NOT_ENTAILMENT
    assert declined.weight is LabelWeight.HARD
    assert {record.event for record in records} == {SourceEvent.LLM_UPDATE_REJECTED}


def test_rejected_add_is_a_single_negative() -> None:
    encounter = _encounter(
        [AddNoteOperation(_proposed("Unsupported extra note."))], decide="reject"
    )

    records = _mine(encounter)

    assert len(records) == 1
    assert records[0].label is NliLabel.NOT_ENTAILMENT
    assert records[0].event is SourceEvent.LLM_ADD_REJECTED


def test_rejected_delete_keeps_the_note_as_a_positive() -> None:
    report = _report()
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    session = CorrectionEditorSession.start(correction.id, created_at=_CREATED)
    proposal = session.propose(
        correction,
        user_request="Drop it.",
        model_id="medgemma-4b-it",
        prompt_version="v1",
        operations=[DeleteNoteOperation(correction.notes[0].id)],
        at=_LATER,
    )
    proposal.reject_operation(proposal.operations[0].id, at=_DECIDED)
    correction.verify(_DOCTOR, at=_DECIDED)
    encounter = ReviewedEncounter(
        dialogue=_dialogue(), report=report, correction=correction, editor_session=session
    )

    records = _mine(encounter)

    assert len(records) == 1
    assert records[0].label is NliLabel.ENTAILMENT
    assert records[0].event is SourceEvent.LLM_DELETE_REJECTED


# --- what is not a verdict -------------------------------------------------- #


def test_pending_operations_are_not_mined() -> None:
    encounter = _encounter([AddNoteOperation(_proposed())], decide=None)

    assert _mine(encounter) == []


def test_auto_rejected_operations_are_not_mined() -> None:
    # The doctor edited by hand; the proposal went stale and nobody judged it.
    encounter = _encounter(
        [AddNoteOperation(_proposed())],
        decide="reject",
        reason=AUTO_REJECT_DOCTOR_EDIT,
    )

    assert _mine(encounter) == []


def test_a_deliberate_reject_with_a_reason_is_still_mined() -> None:
    encounter = _encounter(
        [AddNoteOperation(_proposed())], decide="reject", reason="not supported by the dialogue"
    )

    assert len(_mine(encounter)) == 1


def test_no_session_yields_nothing() -> None:
    report = _report()
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    correction.verify(_DOCTOR, at=_DECIDED)
    encounter = ReviewedEncounter(dialogue=_dialogue(), report=report, correction=correction)

    assert _mine(encounter) == []


def test_mixed_decisions_in_one_proposal_are_judged_separately() -> None:
    report = _report()
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    session = CorrectionEditorSession.start(correction.id, created_at=_CREATED)
    proposal = session.propose(
        correction,
        user_request="Two changes.",
        model_id="medgemma-4b-it",
        prompt_version="v1",
        operations=[
            UpdateNoteOperation(correction.notes[0].id, _proposed("Rewritten subjective.")),
            AddNoteOperation(_proposed("An extra note.")),
        ],
        at=_LATER,
    )
    update_op, add_op = proposal.operations
    proposal.accept_operation(update_op.id, correction, at=_DECIDED)
    proposal.reject_operation(add_op.id, at=_DECIDED, reason="not needed")
    correction.verify(_DOCTOR, at=_DECIDED)
    encounter = ReviewedEncounter(
        dialogue=_dialogue(), report=report, correction=correction, editor_session=session
    )

    events = {record.event for record in _mine(encounter)}

    assert events == {SourceEvent.LLM_UPDATE_ACCEPTED, SourceEvent.LLM_ADD_REJECTED}


# --- cross-source ----------------------------------------------------------- #


def test_physician_wins_when_both_sources_describe_the_same_text() -> None:
    """An accepted LLM edit is also the doctor's verified text: one record, not two."""
    report = _report()
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    session = CorrectionEditorSession.start(correction.id, created_at=_CREATED)
    proposal = session.propose(
        correction,
        user_request="Sharpen it.",
        model_id="medgemma-4b-it",
        prompt_version="v1",
        operations=[UpdateNoteOperation(correction.notes[0].id, _proposed())],
        at=_LATER,
    )
    operation = proposal.operations[0]
    proposal.accept_operation(operation.id, correction, at=_DECIDED)
    # Apply it the way the #8 use case would, so the correction really holds it.
    correction.update_note(
        correction.notes[0].id,
        at=_DECIDED,
        subjective=[_claim(_proposed().subjective[0].text)],
    )
    correction.verify(_DOCTOR, at=_DECIDED)
    encounter = ReviewedEncounter(
        dialogue=_dialogue(), report=report, correction=correction, editor_session=session
    )

    records = MineNliLabels().run([encounter])
    accepted_text = render_sections(_proposed().sections())
    for_text = [record for record in records if record.hypothesis == accepted_text]

    assert len(for_text) == 1
    assert for_text[0].source is LabelSource.PHYSICIAN


def test_repeated_runs_do_not_duplicate_editor_records() -> None:
    encounter = _encounter([AddNoteOperation(_proposed())])
    miner = MineNliLabels()

    assert miner.run([encounter]) == miner.run([encounter, encounter])
