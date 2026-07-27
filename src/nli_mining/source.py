"""The extension seam: what a miner is handed, and what it must return [#83].

``MineNliLabels`` is "extensible by sources": each human decision channel gets
its own :class:`NliLabelMiner`, all of them read the same
:class:`ReviewedEncounter` and all of them emit the same
:class:`~nli_mining.record.NliLabelRecord`. Adding the LLM-editor channel (T40)
or publication (T41) means adding a miner, not reshaping the pipeline.

Miners are pure: an encounter in, records out. No database, no LLM, no wall
clock — the same discipline :mod:`soap.quality` keeps, and what makes mining
testable from fixtures and safe to re-run.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from dialogue.dialogue import Dialogue
from ehr.publication import EhrPublication
from soap.correction import SoapReportCorrection
from soap.proposal import CorrectionEditorSession
from soap.soap import SoapReport

from .record import LabelSource, NliLabelRecord


class EncounterMismatch(Exception):
    """Raised when an encounter bundles a correction of a different report."""


@dataclass(frozen=True, slots=True)
class ReviewedEncounter:
    """One encounter's full paper trail, as far as a miner is concerned.

    The dialogue supplies the premise, the report the model's original notes,
    and the correction the human verdict on them. Bundled — and validated — up
    front so every miner sees a consistent view instead of re-checking lineage.
    """

    dialogue: Dialogue
    report: SoapReport
    correction: SoapReportCorrection
    editor_session: CorrectionEditorSession | None = None
    publication: EhrPublication | None = None

    def __post_init__(self) -> None:
        if self.correction.source_report_id != self.report.id:
            raise EncounterMismatch("correction does not belong to the supplied report")
        if (
            self.editor_session is not None
            and self.editor_session.correction_id != self.correction.id
        ):
            raise EncounterMismatch("editor session does not belong to the supplied correction")
        if self.publication is not None and self.publication.correction_id != self.correction.id:
            raise EncounterMismatch("publication does not belong to the supplied correction")


class NliLabelMiner(ABC):
    """Derives NLI labels from one channel of human decisions."""

    source: ClassVar[LabelSource]

    @abstractmethod
    def mine(self, encounter: ReviewedEncounter) -> list[NliLabelRecord]:
        """Return every record this channel can derive from ``encounter``.

        Returns an empty list when the channel has nothing to say — an
        un-reviewed correction, or no decisions of this kind — rather than
        raising: a run spans many encounters and one silent channel is normal.
        """
