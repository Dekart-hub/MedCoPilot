"""EHR publication as NLI labels — the strongest source [#97/T41, story #9].

Publishing is the firmest statement a clinician makes about a note: not just
"I checked this" but "this belongs in the patient's permanent record". That is
why :data:`~nli_mining.record.SOURCE_PRECEDENCE` puts this source first — where
it and another source describe the same text, this one is kept.

Labels come from the **immutable snapshot**, not the live aggregates. A
:class:`~ehr.publication.PublicationSnapshot` is hash-addressed and carries its
own dialogue turns, notes and lineage, so it records exactly what was released
regardless of what any mutable row says afterwards.

============================  ==========================================  ======
Publication fact              Label                                       Weight
============================  ==========================================  ======
a note was released           the note is entailed                        hard
an original was superseded    the superseded original is not entailed     hard
an original never made it     the dropped original is not entailed        soft
============================  ==========================================  ======

The weights match the physician source deliberately. Publication raises the
*authority* of a label, not its meaning: a note dropped before release is still
only weak evidence against itself, because it may have been dropped as a
duplicate or as out of scope.

Only a **delivered** publication is mined. One still awaiting delivery has not
reached the record yet; because mining is idempotent it will simply be picked up
by the next run.

Pure: an encounter in, records out. Nothing here trains or scores a model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from ehr.publication import (
    PublicationSnapshot,
    PublicationStatus,
    SnapshotClaim,
    SnapshotDialogueTurn,
    SnapshotNote,
)
from soap.nli_scorer import render_sections
from soap.soap import SoapReport, SoapSection

from .record import (
    Granularity,
    LabelSource,
    LabelWeight,
    NliLabel,
    NliLabelRecord,
    SelectionBias,
    SourceEvent,
)
from .rendering import render_note
from .source import NliLabelMiner, ReviewedEncounter

_PUBLISHED = "published"


@dataclass(frozen=True, slots=True)
class _Context:
    """The per-encounter constants every record of that encounter repeats."""

    premise: str
    bias: SelectionBias
    dialogue_id: str
    report_id: str


class PublicationLabelMiner(NliLabelMiner):
    """Mines note-level labels from what was actually released to the EHR."""

    source: ClassVar[LabelSource] = LabelSource.PUBLICATION

    def mine(self, encounter: ReviewedEncounter) -> list[NliLabelRecord]:
        publication = encounter.publication
        if publication is None or publication.status is not PublicationStatus.DELIVERED:
            return []

        snapshot = publication.snapshot
        context = _Context(
            premise=_render_snapshot_dialogue(snapshot.dialogue_turns),
            bias=SelectionBias(
                correction_status=_PUBLISHED,
                reviewed_by=snapshot.verified_by,
                reviewed_at=snapshot.verified_at,
            ),
            dialogue_id=snapshot.dialogue_id,
            report_id=snapshot.source_report_id,
        )

        records = [record for note in snapshot.notes for record in self._released(note, context)]
        return records + self._originals_left_behind(snapshot, encounter.report, context)

    def _released(self, note: SnapshotNote, context: _Context) -> list[NliLabelRecord]:
        """A note that reached the record: the highest-authority positive there is."""
        return _maybe(
            _build(
                context,
                hypothesis=_render_snapshot_note(note),
                label=NliLabel.ENTAILMENT,
                weight=LabelWeight.HARD,
                event=SourceEvent.PUBLISHED_NOTE,
                note_group_id=note.source_note_id or note.id,
            )
        )

    def _originals_left_behind(
        self, snapshot: PublicationSnapshot, report: SoapReport, context: _Context
    ) -> list[NliLabelRecord]:
        """Generated notes that did not survive to publication, by lineage.

        Superseded (a released note claims it as its origin, but the text moved
        on) is a firm negative. Dropped entirely is the weak one, for the same
        reason a deletion is weak everywhere else in this package.
        """
        released_by_origin = {
            note.source_note_id: note for note in snapshot.notes if note.source_note_id
        }
        records: list[NliLabelRecord] = []
        for original in report.notes:
            released = released_by_origin.get(str(original.id))
            original_text = render_note(original)
            if released is None:
                records.extend(
                    _maybe(
                        _build(
                            context,
                            hypothesis=original_text,
                            label=NliLabel.NOT_ENTAILMENT,
                            weight=LabelWeight.SOFT,
                            event=SourceEvent.PUBLISHED_DROPPED_ORIGINAL,
                            note_group_id=str(original.id),
                        )
                    )
                )
            elif _render_snapshot_note(released) != original_text:
                records.extend(
                    _maybe(
                        _build(
                            context,
                            hypothesis=original_text,
                            label=NliLabel.NOT_ENTAILMENT,
                            weight=LabelWeight.HARD,
                            event=SourceEvent.PUBLISHED_SUPERSEDED_ORIGINAL,
                            note_group_id=str(original.id),
                        )
                    )
                )
        return records


def _render_snapshot_dialogue(turns: Sequence[SnapshotDialogueTurn]) -> str:
    """Same shape as ``render_dialogue``, over the snapshot's frozen turns."""
    return "\n".join(f"{turn.speaker}: {turn.text}" for turn in turns)


def _render_snapshot_note(note: SnapshotNote) -> str:
    """Same shape as ``render_note``, over the snapshot's frozen claims."""
    return render_sections(_snapshot_sections(note))


def _snapshot_sections(
    note: SnapshotNote,
) -> list[tuple[SoapSection, Sequence[SnapshotClaim]]]:
    return [
        (SoapSection.SUBJECTIVE, note.subjective),
        (SoapSection.OBJECTIVE, note.objective),
        (SoapSection.ASSESSMENT, note.assessment),
        (SoapSection.PLAN, note.plan),
    ]


def _build(
    context: _Context,
    *,
    hypothesis: str,
    label: NliLabel,
    weight: LabelWeight,
    event: SourceEvent,
    note_group_id: str,
) -> NliLabelRecord | None:
    if not hypothesis.strip():
        return None
    return NliLabelRecord(
        premise=context.premise,
        hypothesis=hypothesis,
        label=label,
        weight=weight,
        granularity=Granularity.NOTE,
        source=LabelSource.PUBLICATION,
        event=event,
        dialogue_id=context.dialogue_id,
        report_id=context.report_id,
        note_group_id=note_group_id,
        selection_bias=context.bias,
    )


def _maybe(*records: NliLabelRecord | None) -> list[NliLabelRecord]:
    """Drop records whose hypothesis rendered empty — an empty note teaches nothing."""
    kept = [record for record in records if record is not None]
    return kept if len(kept) == len(records) else []
