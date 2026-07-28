"""Corpus assembly: splitting, the manifest and export (T41, #97)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nli_mining import (
    Granularity,
    InvalidRecord,
    InvalidSplitRatios,
    LabelSource,
    LabelWeight,
    NliLabel,
    NliLabelRecord,
    SelectionBias,
    SourceEvent,
    Split,
    SplitRatios,
    assign_split,
    build_corpus,
    export_corpus,
)
from nli_mining.export import MANIFEST_NAME

_BIAS = SelectionBias(correction_status="verified", reviewed_by="doctor-1")


def _record(
    *,
    dialogue_id: str = "dialogue-1",
    hypothesis: str = "Subjective: Cough.",
    label: NliLabel = NliLabel.ENTAILMENT,
    weight: LabelWeight = LabelWeight.HARD,
    source: LabelSource = LabelSource.PHYSICIAN,
    event: SourceEvent = SourceEvent.NOTE_VERIFIED_UNCHANGED,
    granularity: Granularity = Granularity.NOTE,
    pair_id: str | None = None,
) -> NliLabelRecord:
    return NliLabelRecord(
        premise=f"patient: transcript of {dialogue_id}.",
        hypothesis=hypothesis,
        label=label,
        weight=weight,
        granularity=granularity,
        source=source,
        event=event,
        dialogue_id=dialogue_id,
        report_id="report-1",
        note_group_id="note-1",
        selection_bias=_BIAS,
        pair_id=pair_id,
    )


def _many(dialogues: int = 60) -> list[NliLabelRecord]:
    return [
        _record(dialogue_id=f"dialogue-{index}", hypothesis=f"Subjective: symptom {index}.")
        for index in range(dialogues)
    ]


# --- splitting -------------------------------------------------------------- #


def test_a_dialogue_never_straddles_two_splits() -> None:
    # Several records of one encounter: they share a premise and near-identical
    # hypotheses, so a per-record split would leak train into test.
    records = [
        _record(hypothesis="Subjective: Cough."),
        _record(hypothesis="Subjective: Productive cough.", label=NliLabel.NOT_ENTAILMENT),
        _record(hypothesis="Assessment: Pneumonia.", granularity=Granularity.ASSESSMENT),
    ]

    corpus = build_corpus(records)

    occupied = [split for split, held in corpus.splits.items() if held]
    assert len(occupied) == 1


def test_no_dialogue_appears_in_more_than_one_split() -> None:
    corpus = build_corpus(_many())

    seen: dict[str, Split] = {}
    for split, records in corpus.splits.items():
        for record in records:
            assert seen.setdefault(record.dialogue_id, split) is split


def test_the_split_is_stable_across_runs() -> None:
    records = _many()

    assert build_corpus(records).manifest == build_corpus(records).manifest


def test_adding_dialogues_does_not_move_the_existing_ones() -> None:
    # A hash of the id, not a shuffle: growing the corpus must not silently
    # invalidate metrics measured against the previous one.
    before = {record.dialogue_id: assign_split(record.dialogue_id) for record in _many(20)}
    after = {record.dialogue_id: assign_split(record.dialogue_id) for record in _many(80)}

    assert all(after[dialogue_id] == split for dialogue_id, split in before.items())


def test_every_split_is_used_at_a_reasonable_scale() -> None:
    corpus = build_corpus(_many(300))

    assert all(corpus.splits[split] for split in Split)


def test_ratios_can_send_everything_to_one_split() -> None:
    corpus = build_corpus(_many(20), SplitRatios(train=1.0, validation=0.0, test=0.0))

    assert not corpus.splits[Split.VALIDATION]
    assert not corpus.splits[Split.TEST]


@pytest.mark.parametrize(
    ("train", "validation", "test"),
    [(0.5, 0.1, 0.1), (0.8, 0.2, 0.2), (-0.1, 0.6, 0.5)],
)
def test_ratios_must_be_a_distribution(train: float, validation: float, test: float) -> None:
    with pytest.raises(InvalidSplitRatios):
        SplitRatios(train=train, validation=validation, test=test)


# --- manifest --------------------------------------------------------------- #


def test_manifest_counts_the_corpus_by_every_facet() -> None:
    records = [
        _record(dialogue_id="d1", hypothesis="a"),
        _record(
            dialogue_id="d1",
            hypothesis="b",
            label=NliLabel.NOT_ENTAILMENT,
            weight=LabelWeight.SOFT,
            source=LabelSource.LLM_EDITOR,
            event=SourceEvent.LLM_DELETE_ACCEPTED,
        ),
    ]

    manifest = build_corpus(records).manifest

    assert manifest["total_records"] == 2
    assert manifest["dialogues"] == 1
    assert manifest["counts"]["by_source"] == {"llm_editor": 1, "physician": 1}
    assert manifest["counts"]["by_label"] == {"entailment": 1, "not_entailment": 1}
    assert manifest["counts"]["by_weight"] == {"hard": 1, "soft": 1}


def test_manifest_carries_the_selection_bias_warning() -> None:
    manifest = build_corpus([_record()]).manifest

    assert "not a random sample" in manifest["warnings"]["selection_bias"]
    assert "No model was" in manifest["warnings"]["not_a_training_artefact"]


def test_manifest_content_hash_ignores_input_order() -> None:
    first = _record(dialogue_id="d1", hypothesis="a")
    second = _record(dialogue_id="d2", hypothesis="b")

    forwards = build_corpus([first, second]).manifest["content_hash"]
    backwards = build_corpus([second, first]).manifest["content_hash"]

    assert forwards == backwards


def test_manifest_content_hash_tracks_the_label() -> None:
    positive = build_corpus([_record()]).manifest["content_hash"]
    negative = build_corpus([_record(label=NliLabel.NOT_ENTAILMENT)]).manifest["content_hash"]

    assert positive != negative


def test_manifest_counts_pairs() -> None:
    records = [
        _record(hypothesis="before", label=NliLabel.NOT_ENTAILMENT, pair_id="p1"),
        _record(hypothesis="after", pair_id="p1"),
    ]

    assert build_corpus(records).manifest["pairs"] == 1


# --- export ----------------------------------------------------------------- #


def test_export_writes_jsonl_and_a_manifest(tmp_path: Path) -> None:
    corpus = build_corpus(_many(60))

    written = export_corpus(corpus, tmp_path)

    assert (tmp_path / MANIFEST_NAME) in written
    manifest = json.loads((tmp_path / MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["total_records"] == 60

    lines = 0
    for path in written:
        if path.name == MANIFEST_NAME:
            continue
        content = path.read_text(encoding="utf-8").strip().splitlines()
        lines += len(content)
        assert all(json.loads(line)["premise"] for line in content)
    assert lines == 60


def test_exported_record_is_readable_without_the_package(tmp_path: Path) -> None:
    export_corpus(build_corpus([_record(pair_id="p1")]), tmp_path)

    line = next(
        path.read_text(encoding="utf-8").splitlines()[0]
        for path in tmp_path.iterdir()
        if path.suffix == ".jsonl"
    )
    payload = json.loads(line)

    assert payload["label"] == "entailment"
    assert payload["source"] == "physician"
    assert payload["granularity"] == "note"
    assert payload["pair_id"] == "p1"
    assert payload["selection_bias"]["reviewed_by"] == "doctor-1"


def test_empty_splits_are_not_written(tmp_path: Path) -> None:
    corpus = build_corpus(_many(20), SplitRatios(train=1.0, validation=0.0, test=0.0))

    written = export_corpus(corpus, tmp_path)

    names = {path.name for path in written}
    assert "train.jsonl" in names
    assert "validation.jsonl" not in names
    assert "test.jsonl" not in names


def test_re_export_is_byte_identical(tmp_path: Path) -> None:
    corpus = build_corpus(_many(40))

    export_corpus(corpus, tmp_path)
    first = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    export_corpus(corpus, tmp_path)
    second = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    assert first == second


# --- record validation ------------------------------------------------------ #


@pytest.mark.parametrize(
    "blank",
    ["premise", "hypothesis", "dialogue_id", "report_id", "note_group_id"],
)
def test_a_blank_required_field_is_refused(blank: str) -> None:
    # mypy cannot tell a real id from an empty string: every field here is str,
    # so the guard has to be at construction.
    fields = {
        "premise": "patient: transcript.",
        "hypothesis": "Subjective: Cough.",
        "label": NliLabel.ENTAILMENT,
        "weight": LabelWeight.HARD,
        "granularity": Granularity.NOTE,
        "source": LabelSource.PHYSICIAN,
        "event": SourceEvent.NOTE_VERIFIED_UNCHANGED,
        "dialogue_id": "dialogue-1",
        "report_id": "report-1",
        "note_group_id": "note-1",
        "selection_bias": _BIAS,
    }
    fields[blank] = "   "

    with pytest.raises(InvalidRecord, match=blank):
        NliLabelRecord(**fields)  # type: ignore[arg-type]


def test_a_blank_pair_id_is_refused_but_absence_is_fine() -> None:
    assert _record(pair_id=None).pair_id is None

    with pytest.raises(InvalidRecord):
        _record(pair_id="  ")
