"""Canonical premise/hypothesis rendering for mined records [#83].

The note-level renderers are re-exported from :mod:`soap.nli_scorer` rather than
reimplemented: a mined hypothesis has to be the exact string the live scorer
feeds the model, or the corpus would train for an input format production never
produces. Import them from here so mining has one rendering entry point.

:func:`render_assessment` is the one renderer mining adds. It exists because
``render_note`` deliberately omits ICD, which makes a coding-only change
invisible at note level; the assessment stream needs a hypothesis where the
coding is actually visible.
"""

from __future__ import annotations

from collections.abc import Sequence

from soap.correction import CorrectedNote
from soap.nli_scorer import render_dialogue, render_note, render_sections
from soap.proposal import ProposedNote
from soap.soap import AssessmentClaim, SoapNote, SoapSection

__all__ = [
    "icd_signature",
    "render_assessment",
    "render_dialogue",
    "render_note",
    "render_proposed_note",
]


def render_proposed_note(note: ProposedNote) -> str:
    """Render LLM-proposed content exactly as a stored note would render.

    A proposal is content the doctor ruled on, so its label needs a hypothesis
    in the same shape as every other — same renderer, same section order (#96).
    """
    return render_sections(note.sections())


type IcdSignature = tuple[tuple[str, str, str] | None, ...]


def render_assessment(note: SoapNote | CorrectedNote) -> str:
    """Render the Assessment section with its ICD coding spelled out.

    Mirrors ``render_note``'s ``Section: claims`` shape so both streams read
    alike, but appends each claim's coding — the whole point of the assessment
    stream. An uncoded claim is marked as such rather than silently rendering
    like a coded one, so "coding removed" stays a visible change.
    """
    if not note.assessment:
        return ""
    claims = " ".join(_render_assessment_claim(claim) for claim in note.assessment)
    return f"{SoapSection.ASSESSMENT.value.capitalize()}: {claims}"


def icd_signature(claims: Sequence[AssessmentClaim]) -> IcdSignature:
    """The coding of an Assessment section, positionally, for change detection."""
    return tuple(
        None if claim.icd is None else (claim.icd.code, claim.icd.name, claim.icd.classifier_url)
        for claim in claims
    )


def _render_assessment_claim(claim: AssessmentClaim) -> str:
    if claim.icd is None:
        return f"{claim.text} [uncoded]"
    return f"{claim.text} [ICD {claim.icd.code} {claim.icd.name}]"
