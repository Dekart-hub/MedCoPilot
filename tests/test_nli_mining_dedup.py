"""Deduplication of mined records: identity, precedence and pair integrity (T35, #83)."""

from __future__ import annotations

from nli_mining import (
    Granularity,
    LabelSource,
    LabelWeight,
    NliLabel,
    NliLabelRecord,
    SelectionBias,
    SourceEvent,
    deduplicate,
)

_BIAS = SelectionBias(correction_status="verified", reviewed_by="doctor-1")


def _record(
    *,
    hypothesis: str = "Subjective: Cough.",
    label: NliLabel = NliLabel.ENTAILMENT,
    weight: LabelWeight = LabelWeight.HARD,
    source: LabelSource = LabelSource.PHYSICIAN,
    event: SourceEvent = SourceEvent.NOTE_VERIFIED_UNCHANGED,
    note_group_id: str = "note-1",
    granularity: Granularity = Granularity.NOTE,
    pair_id: str | None = None,
) -> NliLabelRecord:
    return NliLabelRecord(
        premise="patient: I have a cough.",
        hypothesis=hypothesis,
        label=label,
        weight=weight,
        granularity=granularity,
        source=source,
        event=event,
        dialogue_id="dialogue-1",
        report_id="report-1",
        note_group_id=note_group_id,
        selection_bias=_BIAS,
        pair_id=pair_id,
    )


def test_identical_records_collapse_to_one() -> None:
    assert deduplicate([_record(), _record()]) == [_record()]


def test_different_hypotheses_are_distinct_events() -> None:
    records = [_record(hypothesis="Subjective: Cough."), _record(hypothesis="Subjective: Fever.")]

    assert len(deduplicate(records)) == 2


def test_same_pair_reached_by_different_lineage_still_collapses() -> None:
    # Identity is the training pair itself, so provenance bookkeeping — which
    # differs by source, an added note having no lineage yet — must not split it.
    records = [_record(note_group_id="note-1"), _record(note_group_id="operation-9")]

    assert len(deduplicate(records)) == 1


def test_same_text_in_different_streams_is_not_a_duplicate() -> None:
    records = [
        _record(granularity=Granularity.NOTE),
        _record(granularity=Granularity.ASSESSMENT),
    ]

    assert len(deduplicate(records)) == 2


def test_physician_outranks_the_llm_editor_on_a_conflict() -> None:
    physician = _record(source=LabelSource.PHYSICIAN, label=NliLabel.ENTAILMENT)
    editor = _record(source=LabelSource.LLM_EDITOR, label=NliLabel.NOT_ENTAILMENT)

    # The winner is the same whichever order they arrive in.
    assert deduplicate([editor, physician]) == [physician]
    assert deduplicate([physician, editor]) == [physician]


def test_a_hard_label_outranks_a_soft_one_within_a_source() -> None:
    soft = _record(weight=LabelWeight.SOFT, event=SourceEvent.NOTE_DELETED)
    hard = _record(weight=LabelWeight.HARD)

    assert deduplicate([soft, hard]) == [hard]


def test_input_order_is_preserved() -> None:
    first = _record(hypothesis="Subjective: Cough.")
    second = _record(hypothesis="Subjective: Fever.")

    assert deduplicate([second, first]) == [second, first]


def test_a_surviving_half_pair_loses_its_pair_id() -> None:
    # The physician label displaces the editor's "after"; its "before" partner
    # would otherwise point at a pair id that no longer has two halves.
    editor_before = _record(
        hypothesis="Subjective: Dry cough.",
        label=NliLabel.NOT_ENTAILMENT,
        source=LabelSource.LLM_EDITOR,
        event=SourceEvent.NOTE_EDITED,
        pair_id="pair-1",
    )
    editor_after = _record(source=LabelSource.LLM_EDITOR, pair_id="pair-1")
    physician = _record(source=LabelSource.PHYSICIAN)

    result = deduplicate([editor_before, editor_after, physician])

    assert len(result) == 2
    survivor = next(r for r in result if r.source is LabelSource.LLM_EDITOR)
    assert survivor.pair_id is None


def test_an_intact_pair_keeps_its_pair_id() -> None:
    before = _record(
        hypothesis="Subjective: Dry cough.",
        label=NliLabel.NOT_ENTAILMENT,
        event=SourceEvent.NOTE_EDITED,
        pair_id="pair-1",
    )
    after = _record(event=SourceEvent.NOTE_EDITED, pair_id="pair-1")

    result = deduplicate([before, after])

    assert [record.pair_id for record in result] == ["pair-1", "pair-1"]
