"""Physician-correction label mining: one fixture per doctor action (T35, #83)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import pytest

from dialogue.dialogue import Dialogue
from nli_mining import (
    Granularity,
    LabelSource,
    LabelWeight,
    MineNliLabels,
    NliLabel,
    NliLabelRecord,
    PhysicianCorrectionMiner,
    ReviewedEncounter,
    SourceEvent,
)
from nli_mining.source import EncounterMismatch
from shared.value_objects import Id
from soap.correction import SoapReportCorrection
from soap.nli_scorer import render_dialogue, render_note
from soap.soap import (
    AssessmentClaim,
    IcdCoding,
    SoapClaim,
    SoapNote,
    SoapReport,
    TurnCitation,
)

_CREATED = datetime(2026, 7, 20, 9, 0, tzinfo=UTC)
_VERIFIED = datetime(2026, 7, 20, 10, 0, tzinfo=UTC)
_DOCTOR = "doctor-1"

_J18 = IcdCoding(
    code="J18.9",
    name="Pneumonia, unspecified organism",
    classifier_url="https://icd.example/J18.9",
)
_J20 = IcdCoding(
    code="J20.9",
    name="Acute bronchitis, unspecified",
    classifier_url="https://icd.example/J20.9",
)


# --- fixtures --------------------------------------------------------------- #


def _dialogue() -> Dialogue:
    dialogue = Dialogue.start()
    dialogue.add_turn("patient", "I have had a cough and fever for three days.")
    dialogue.add_turn("doctor", "Crackles in the right lower lobe. Looks like pneumonia.")
    return dialogue


def _claim(text: str) -> SoapClaim:
    return SoapClaim(
        id=Id.new(),
        text=text,
        citations=[TurnCitation(turn_id=Id.new(), quote="source")],
    )


def _assessment(text: str, icd: IcdCoding | None = _J18) -> AssessmentClaim:
    return AssessmentClaim(
        id=Id.new(),
        text=text,
        citations=[TurnCitation(turn_id=Id.new(), quote="source")],
        icd=icd,
    )


def _note(
    *,
    subjective: str = "Cough and fever for three days.",
    assessment: tuple[str, IcdCoding | None] = ("Community-acquired pneumonia.", _J18),
) -> SoapNote:
    text, icd = assessment
    return SoapNote(
        id=Id.new(),
        subjective=[_claim(subjective)],
        assessment=[_assessment(text, icd)],
    )


def _encounter(
    report: SoapReport,
    edit: Callable[[SoapReportCorrection], None] | None = None,
    *,
    verify: bool = True,
    dialogue: Dialogue | None = None,
) -> ReviewedEncounter:
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    if edit is not None:
        edit(correction)
    if verify:
        correction.verify(_DOCTOR, at=_VERIFIED)
    return ReviewedEncounter(
        dialogue=dialogue if dialogue is not None else _dialogue(),
        report=report,
        correction=correction,
    )


def _mine(encounter: ReviewedEncounter) -> list[NliLabelRecord]:
    return PhysicianCorrectionMiner().mine(encounter)


def _notes_only(records: list[NliLabelRecord]) -> list[NliLabelRecord]:
    return [record for record in records if record.granularity is Granularity.NOTE]


# --- verified unchanged ----------------------------------------------------- #


def test_verified_unchanged_note_is_a_hard_positive() -> None:
    note = _note()
    report = SoapReport(id=Id.new(), notes=[note])
    encounter = _encounter(report)

    records = _mine(encounter)

    assert len(records) == 1
    record = records[0]
    assert record.label is NliLabel.ENTAILMENT
    assert record.weight is LabelWeight.HARD
    assert record.event is SourceEvent.NOTE_VERIFIED_UNCHANGED
    assert record.granularity is Granularity.NOTE
    assert record.source is LabelSource.PHYSICIAN
    assert record.pair_id is None
    assert record.note_group_id == str(note.id)


def test_premise_and_hypothesis_match_the_live_scorer_rendering() -> None:
    note = _note()
    report = SoapReport(id=Id.new(), notes=[note])
    dialogue = _dialogue()
    encounter = _encounter(report, dialogue=dialogue)

    record = _mine(encounter)[0]

    # The corpus must carry the exact strings the scorer feeds the model.
    assert record.premise == render_dialogue(dialogue)
    assert record.hypothesis == render_note(note)


def test_selection_bias_carries_the_reviewer_and_state() -> None:
    report = SoapReport(id=Id.new(), notes=[_note()])

    record = _mine(_encounter(report))[0]

    assert record.selection_bias.reviewed_by == _DOCTOR
    assert record.selection_bias.reviewed_at == _VERIFIED
    assert record.selection_bias.correction_status == "verified"


# --- deleted ---------------------------------------------------------------- #


def test_deleted_note_is_a_soft_negative() -> None:
    note = _note()
    report = SoapReport(id=Id.new(), notes=[note])

    def edit(correction: SoapReportCorrection) -> None:
        correction.delete_note(correction.notes[0].id, at=_CREATED)

    records = _mine(_encounter(report, edit))

    assert len(records) == 1
    record = records[0]
    assert record.label is NliLabel.NOT_ENTAILMENT
    assert record.weight is LabelWeight.SOFT
    assert record.event is SourceEvent.NOTE_DELETED
    assert record.hypothesis == render_note(note)


# --- edited ----------------------------------------------------------------- #


def test_edited_note_yields_a_negative_positive_pair() -> None:
    note = _note(subjective="Cough and fever for three days.")
    report = SoapReport(id=Id.new(), notes=[note])

    def edit(correction: SoapReportCorrection) -> None:
        correction.update_note(
            correction.notes[0].id,
            at=_CREATED,
            subjective=[_claim("Productive cough and fever for three days.")],
            assessment=[_assessment("Community-acquired pneumonia.")],
        )

    records = _notes_only(_mine(_encounter(report, edit)))

    assert len(records) == 2
    before, after = records
    assert before.label is NliLabel.NOT_ENTAILMENT
    assert before.weight is LabelWeight.HARD
    assert after.label is NliLabel.ENTAILMENT
    assert after.weight is LabelWeight.HARD
    assert {record.event for record in records} == {SourceEvent.NOTE_EDITED}
    # Both halves share one pair id, and it is the same note lineage.
    assert before.pair_id is not None
    assert before.pair_id == after.pair_id
    assert before.note_group_id == after.note_group_id == str(note.id)
    assert before.hypothesis != after.hypothesis


def test_doctor_added_note_is_a_hard_positive() -> None:
    report = SoapReport(id=Id.new(), notes=[])

    def edit(correction: SoapReportCorrection) -> None:
        correction.add_note(at=_CREATED, subjective=[_claim("Seasonal allergy history.")])

    records = _mine(_encounter(report, edit))

    assert len(records) == 1
    assert records[0].event is SourceEvent.NOTE_DOCTOR_ADDED
    assert records[0].label is NliLabel.ENTAILMENT
    assert records[0].weight is LabelWeight.HARD


# --- ICD -------------------------------------------------------------------- #


def test_icd_only_change_leaves_the_note_stream_positive() -> None:
    note = _note(assessment=("Community-acquired pneumonia.", _J18))
    report = SoapReport(id=Id.new(), notes=[note])

    def edit(correction: SoapReportCorrection) -> None:
        target = correction.notes[0]
        correction.update_note(
            target.id,
            at=_CREATED,
            subjective=list(target.subjective),
            assessment=[_assessment("Community-acquired pneumonia.", _J20)],
        )

    records = _mine(_encounter(report, edit))
    note_records = _notes_only(records)

    # Prose untouched: at note level the doctor accepted the text as written.
    assert len(note_records) == 1
    assert note_records[0].event is SourceEvent.NOTE_VERIFIED_UNCHANGED
    assert note_records[0].label is NliLabel.ENTAILMENT


def test_icd_change_is_a_separate_assessment_stream_pair() -> None:
    report = SoapReport(id=Id.new(), notes=[_note(assessment=("Pneumonia.", _J18))])

    def edit(correction: SoapReportCorrection) -> None:
        target = correction.notes[0]
        correction.update_note(
            target.id,
            at=_CREATED,
            subjective=list(target.subjective),
            assessment=[_assessment("Pneumonia.", _J20)],
        )

    assessment_records = [
        record
        for record in _mine(_encounter(report, edit))
        if record.granularity is Granularity.ASSESSMENT
    ]

    assert len(assessment_records) == 2
    before, after = assessment_records
    assert before.event is SourceEvent.ASSESSMENT_ICD_CHANGED
    assert before.label is NliLabel.NOT_ENTAILMENT
    assert after.label is NliLabel.ENTAILMENT
    assert before.pair_id == after.pair_id
    # The assessment hypothesis spells the coding out, unlike the note one.
    assert "J18.9" in before.hypothesis
    assert "J20.9" in after.hypothesis


def test_unchanged_icd_emits_no_assessment_records() -> None:
    report = SoapReport(id=Id.new(), notes=[_note()])

    records = _mine(_encounter(report))

    assert all(record.granularity is Granularity.NOTE for record in records)


# --- guards ----------------------------------------------------------------- #


def test_draft_correction_is_not_mined() -> None:
    report = SoapReport(id=Id.new(), notes=[_note()])

    assert _mine(_encounter(report, verify=False)) == []


def test_published_correction_is_still_mined() -> None:
    report = SoapReport(id=Id.new(), notes=[_note()])
    encounter = _encounter(report)
    encounter.correction.begin_publication(at=_VERIFIED)
    encounter.correction.mark_published(at=_VERIFIED)

    records = _mine(encounter)

    assert len(records) == 1
    assert records[0].selection_bias.correction_status == "published"


def test_encounter_rejects_a_correction_of_another_report() -> None:
    report = SoapReport(id=Id.new(), notes=[_note()])
    other = SoapReport(id=Id.new(), notes=[_note()])
    correction = SoapReportCorrection.start(other, created_at=_CREATED)
    correction.verify(_DOCTOR, at=_VERIFIED)

    with pytest.raises(EncounterMismatch):
        ReviewedEncounter(dialogue=_dialogue(), report=report, correction=correction)


def test_empty_note_is_skipped() -> None:
    report = SoapReport(id=Id.new(), notes=[])

    def edit(correction: SoapReportCorrection) -> None:
        correction.add_note(at=_CREATED)

    assert _mine(_encounter(report, edit)) == []


# --- idempotence ------------------------------------------------------------ #


def test_repeated_runs_do_not_duplicate_records() -> None:
    report = SoapReport(id=Id.new(), notes=[_note()])
    encounter = _encounter(report)
    miner = MineNliLabels()

    once = miner.run([encounter])
    twice = miner.run([encounter, encounter])

    assert once == twice


def test_pair_ids_are_stable_across_runs() -> None:
    report = SoapReport(id=Id.new(), notes=[_note()])

    def edit(correction: SoapReportCorrection) -> None:
        correction.update_note(
            correction.notes[0].id,
            at=_CREATED,
            subjective=[_claim("Rewritten subjective.")],
            assessment=[_assessment("Community-acquired pneumonia.")],
        )

    encounter = _encounter(report, edit)

    first = [record.pair_id for record in _notes_only(_mine(encounter))]
    second = [record.pair_id for record in _notes_only(_mine(encounter))]

    assert first == second
