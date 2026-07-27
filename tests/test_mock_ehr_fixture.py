"""Structural checks for the synthetic local HAPI seed."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_FIXTURE = (
    Path(__file__).resolve().parents[1] / "mock_ehr" / "fixtures" / "publication-context.json"
)


def test_p002_seed_has_history_and_a_patient_scoped_previous_document() -> None:
    transaction: dict[str, Any] = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    resources = {entry["request"]["url"]: entry["resource"] for entry in transaction["entry"]}

    patient = resources["Patient/mock-patient-002"]
    assert any(identifier.get("value") == "P002" for identifier in patient["identifier"])
    assert (
        resources["AllergyIntolerance/mock-allergy-dust-mite-002"]["patient"]["reference"]
        == "Patient/mock-patient-002"
    )
    assert (
        resources["Condition/mock-condition-asthma-002"]["subject"]["reference"]
        == "Patient/mock-patient-002"
    )
    assert (
        resources["MedicationRequest/mock-medication-controller-002"]["subject"]["reference"]
        == "Patient/mock-patient-002"
    )
    assert (
        resources["Observation/mock-observation-peak-flow-002"]["subject"]["reference"]
        == "Patient/mock-patient-002"
    )

    document = resources["Bundle/mock-prior-document-002"]
    embedded = {entry["fullUrl"]: entry["resource"] for entry in document["entry"]}
    composition = embedded["urn:uuid:mock-prior-composition-002"]
    document_patient = embedded[composition["subject"]["reference"]]

    assert document["type"] == "document"
    assert document_patient["id"] == "mock-patient-002"
    assert any("prednisone" in section["text"]["div"].lower() for section in composition["section"])
