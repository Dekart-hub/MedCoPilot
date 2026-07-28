"""Unit tests for clinical-record voice normalisation.

A SOAP note records the finding, not who uttered it — the speaker is already
carried by each claim's turn citation. These pin that an attribution frame is
stripped, that the clinical content survives it intact, and that text which
merely mentions a person is left alone.
"""

from __future__ import annotations

import pytest

from soap.clinical_voice import strip_speaker_attribution


@pytest.mark.parametrize(
    ("generated", "expected"),
    [
        (
            "Patient reports a three-day history of fever and productive cough.",
            "Three-day history of fever and productive cough.",
        ),
        ("Patient reports allergy to penicillin.", "Allergy to penicillin."),
        ("Doctor notes crackles in the right lower lobe.", "Crackles in the right lower lobe."),
        (
            "Doctor assesses the patient with community-acquired pneumonia.",
            "Community-acquired pneumonia.",
        ),
        ("Doctor orders a chest X-ray.", "Chest X-ray."),
        ("Clinician observed that the wound is healing.", "Wound is healing."),
        ("The patient complains of shortness of breath.", "Shortness of breath."),
        (
            "Doctor notes patient's temperature is 38.6 C.",
            "Temperature is 38.6 C.",
        ),
        (
            "Doctor orders the patient to return in three days.",
            "Return in three days.",
        ),
    ],
)
def test_strips_speaker_attribution_frames(generated: str, expected: str) -> None:
    assert strip_speaker_attribution(generated) == expected


@pytest.mark.parametrize(
    "already_clinical",
    [
        "Crackles in the right lower lobe.",
        "Community-acquired pneumonia.",
        "Start amoxicillin.",
        "Temperature is 38.6 C.",
        # A clinical negative is a finding, not an attribution: the verb carries
        # meaning the chart must keep.
        "Patient denies chest pain.",
        # A third party quoted as history is content, not narration of this
        # encounter's speaker.
        "Mother reports the child refuses fluids.",
    ],
)
def test_leaves_clinical_voice_untouched(already_clinical: str) -> None:
    assert strip_speaker_attribution(already_clinical) == already_clinical


def test_attribution_only_text_is_kept_rather_than_emptied() -> None:
    # Dropping it would strand the claim's citation, so the original survives.
    assert strip_speaker_attribution("Patient reports.") == "Patient reports."


def test_surrounding_whitespace_is_normalised() -> None:
    assert strip_speaker_attribution("  Doctor notes fever.  ") == "Fever."
