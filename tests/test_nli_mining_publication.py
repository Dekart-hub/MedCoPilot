"""Publication label mining: what actually reached the record (T41, #97)."""

from __future__ import annotations

from datetime import UTC, datetime

from dialogue.dialogue import Dialogue
from ehr.publication import EhrPublication
from nli_mining import (
    LabelSource,
    LabelWeight,
    MineNliLabels,
    NliLabel,
    NliLabelRecord,
    PublicationLabelMiner,
    ReviewedEncounter,
    SourceEvent,
)
from shared.value_objects import Id
from soap.correction import SoapReportCorrection
from soap.nli_scorer import render_note
from soap.soap import SoapClaim, SoapNote, SoapReport, TurnCitation

_CREATED = datetime(2026, 7, 20, 9, 0, tzinfo=UTC)
_VERIFIED = datetime(2026, 7, 20, 10, 0, tzinfo=UTC)
_DELIVERED = datetime(2026, 7, 20, 11, 0, tzinfo=UTC)
_DOCTOR = "doctor-1"


def _dialogue() -> Dialogue:
    dialogue = Dialogue.start()
    dialogue.add_turn("patient", "Cough and fever for three days.")
    dialogue.add_turn("doctor", "Crackles in the right lower lobe.")
    return dialogue


def _claim(text: str) -> SoapClaim:
    return SoapClaim(
        id=Id.new(), text=text, citations=[TurnCitation(turn_id=Id.new(), quote="source")]
    )


def _note(text: str = "Cough and fever for three days.") -> SoapNote:
    return SoapNote(id=Id.new(), subjective=[_claim(text)])


def _published(
    report: SoapReport,
    edit: object = None,
    *,
    deliver: bool = True,
    dialogue: Dialogue | None = None,
) -> ReviewedEncounter:
    conversation = dialogue if dialogue is not None else _dialogue()
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    if callable(edit):
        edit(correction)
    correction.verify(_DOCTOR, at=_VERIFIED)
    publication = EhrPublication.request(
        correction,
        conversation,
        patient_ref="Patient/mock-patient-001",
        encounter_ref="Encounter/mock-encounter-001",
        author_ref="Practitioner/mock-practitioner-001",
        at=_VERIFIED,
    )
    correction.begin_publication(at=_VERIFIED)
    if deliver:
        publication.mark_delivered(
            remote_reference="Bundle/abc123", remote_version="1", at=_DELIVERED
        )
        correction.mark_published(at=_DELIVERED)
    return ReviewedEncounter(
        dialogue=conversation,
        report=report,
        correction=correction,
        publication=publication,
    )


def _mine(encounter: ReviewedEncounter) -> list[NliLabelRecord]:
    return PublicationLabelMiner().mine(encounter)


# --- released notes --------------------------------------------------------- #


def test_a_released_note_is_a_hard_positive() -> None:
    note = _note()
    encounter = _published(SoapReport(id=Id.new(), notes=[note]))

    records = _mine(encounter)

    assert len(records) == 1
    record = records[0]
    assert record.label is NliLabel.ENTAILMENT
    assert record.weight is LabelWeight.HARD
    assert record.event is SourceEvent.PUBLISHED_NOTE
    assert record.source is LabelSource.PUBLICATION
    assert record.hypothesis == render_note(note)


def test_the_premise_comes_from_the_frozen_snapshot() -> None:
    dialogue = _dialogue()
    encounter = _published(SoapReport(id=Id.new(), notes=[_note()]), dialogue=dialogue)

    record = _mine(encounter)[0]

    assert record.premise == "\n".join(f"{t.speaker}: {t.text}" for t in dialogue.turns)
    assert record.selection_bias.correction_status == "published"
    assert record.selection_bias.reviewed_by == _DOCTOR


# --- originals that did not make it ----------------------------------------- #


def test_a_dropped_original_is_a_soft_negative() -> None:
    kept, dropped = _note("Cough and fever."), _note("Unsupported extra note.")
    report = SoapReport(id=Id.new(), notes=[kept, dropped])

    def edit(correction: SoapReportCorrection) -> None:
        target = next(n for n in correction.notes if n.source_note_id == dropped.id)
        correction.delete_note(target.id, at=_CREATED)

    records = _mine(_published(report, edit))
    negatives = [r for r in records if r.label is NliLabel.NOT_ENTAILMENT]

    assert len(negatives) == 1
    assert negatives[0].weight is LabelWeight.SOFT
    assert negatives[0].event is SourceEvent.PUBLISHED_DROPPED_ORIGINAL
    assert negatives[0].hypothesis == render_note(dropped)


def test_a_superseded_original_is_a_hard_negative() -> None:
    original = _note("Cough for three days.")
    report = SoapReport(id=Id.new(), notes=[original])

    def edit(correction: SoapReportCorrection) -> None:
        correction.update_note(
            correction.notes[0].id,
            at=_CREATED,
            subjective=[_claim("Productive cough for three days, with fever.")],
        )

    records = _mine(_published(report, edit))
    negatives = [r for r in records if r.label is NliLabel.NOT_ENTAILMENT]

    assert len(negatives) == 1
    assert negatives[0].weight is LabelWeight.HARD
    assert negatives[0].event is SourceEvent.PUBLISHED_SUPERSEDED_ORIGINAL
    assert negatives[0].hypothesis == render_note(original)


def test_an_unchanged_original_produces_no_negative() -> None:
    encounter = _published(SoapReport(id=Id.new(), notes=[_note()]))

    assert all(record.label is NliLabel.ENTAILMENT for record in _mine(encounter))


# --- what is not mined ------------------------------------------------------ #


def test_a_publication_awaiting_delivery_is_not_mined() -> None:
    encounter = _published(SoapReport(id=Id.new(), notes=[_note()]), deliver=False)

    assert _mine(encounter) == []


def test_no_publication_yields_nothing() -> None:
    report = SoapReport(id=Id.new(), notes=[_note()])
    correction = SoapReportCorrection.start(report, created_at=_CREATED)
    correction.verify(_DOCTOR, at=_VERIFIED)
    encounter = ReviewedEncounter(dialogue=_dialogue(), report=report, correction=correction)

    assert _mine(encounter) == []


# --- precedence ------------------------------------------------------------- #


def test_publication_outranks_the_physician_label_for_the_same_text() -> None:
    """Releasing to the record is a firmer commitment than verifying in the app."""
    encounter = _published(SoapReport(id=Id.new(), notes=[_note()]))

    records = MineNliLabels().run([encounter])

    assert len(records) == 1
    assert records[0].source is LabelSource.PUBLICATION


def test_repeated_runs_do_not_duplicate_publication_records() -> None:
    encounter = _published(SoapReport(id=Id.new(), notes=[_note()]))
    miner = MineNliLabels()

    assert miner.run([encounter]) == miner.run([encounter, encounter])
