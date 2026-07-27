"""NLI-backed confidence scorer: how well a whole note is grounded in the dialogue.

The real :class:`~soap.scorer.ConfidenceScorer` behind the extractor's per-note
fan-out [#7/FR-4][#11/FR-1][#11/FR-2]. Scoring is **whole-note, dialogue-grounded**:
the entire dialogue is the reference and the entire note (all its S/O/A/P claims
rendered together) is the inference, and the pair is fed once to a
:class:`~nli.VllmNliScorer`. It is deliberately *not* per-claim and does not use
turn citations -- a note's confidence answers "does the dialogue entail this
note?", not "is each sentence traceable?" (that is what citations are for).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Protocol

from dialogue.dialogue import Dialogue
from nli import VllmNliScorer

from .correction import CorrectedNote
from .scorer import ConfidenceScorer
from .soap import SoapNote, SoapSection


class ClaimText(Protocol):
    """The only thing rendering needs of a claim: its text.

    Structural on purpose, so an LLM-proposed claim renders through the same
    function as a domain claim without the two sharing a base class (#96).
    """

    @property
    def text(self) -> str: ...


def render_dialogue(dialogue: Dialogue) -> str:
    """Render a dialogue as plain ``speaker: text`` lines.

    Mirrors the extractor's transcript rendering but drops the ``[index]``
    markers: whole-note NLI grounds against the conversation as a whole and never
    references turns by number.
    """
    return "\n".join(f"{turn.speaker}: {turn.text}" for turn in dialogue.turns)


def render_sections(sections: Iterable[tuple[SoapSection, Sequence[ClaimText]]]) -> str:
    """The one canonical note format: ``Section: claims``, non-empty sections only.

    Every hypothesis the model ever sees — live or mined — is built here, so the
    format cannot drift between scoring and corpus building. Only claim text is
    rendered: never ICD, never citations, so two notes differing solely in
    coding render identically (see :mod:`nli_mining.record` for what that
    implies for the assessment stream).
    """
    lines = [
        f"{section.value.capitalize()}: {' '.join(claim.text for claim in claims)}"
        for section, claims in sections
        if claims
    ]
    return "\n".join(lines)


def render_note(note: SoapNote | CorrectedNote) -> str:
    """Render a generated note or a doctor's corrected one.

    Both sides of an edit go through here, so offline label mining (#11/T35)
    produces hypotheses byte-identical to what the live scorer feeds the model.
    """
    return render_sections(note.sections())


class NliConfidenceScorer(ConfidenceScorer):
    """Scores a note's confidence as ``P(dialogue entails whole note)`` via NLI."""

    def __init__(self, nli: VllmNliScorer) -> None:
        self._nli = nli

    async def score(self, dialogue: Dialogue, note: SoapNote) -> float:
        return await self._nli.calc_nli_score(
            inference=render_note(note),
            reference=render_dialogue(dialogue),
        )
