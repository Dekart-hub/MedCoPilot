"""FHIR-to-LLM context integration tests with an in-memory HTTP transport."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable
from typing import Any

import httpx
import pytest

from config.settings import Settings
from dialogue.dialogue import Dialogue
from infra.ehr import FhirEhrClient, build_ehr_client
from soap.llm_client import LlmClient
from soap.llm_extractor import LlmSoapExtractor
from soap.scorer import NullConfidenceScorer

_PATIENT = {
    "resourceType": "Patient",
    "id": "synthetic-patient-002",
    "identifier": [{"system": "urn:medcopilot:patient-id", "value": "P002"}],
    "name": [{"text": "Synthetic Asthma Patient"}],
    "birthDate": "1992-05-06",
    "gender": "female",
}

_ALLERGY = {
    "resourceType": "AllergyIntolerance",
    "id": "allergy-dust-mite-002",
    "clinicalStatus": {"coding": [{"code": "active", "display": "Active"}]},
    "code": {"text": "House dust mite"},
    "patient": {"reference": "Patient/synthetic-patient-002"},
    "recordedDate": "2014-03-01",
}

_CONDITION = {
    "resourceType": "Condition",
    "id": "condition-asthma-002",
    "clinicalStatus": {"coding": [{"code": "active", "display": "Active"}]},
    "code": {"text": "Moderate persistent asthma"},
    "subject": {"reference": "Patient/synthetic-patient-002"},
    "onsetDateTime": "2008-01-01",
}

_MEDICATION = {
    "resourceType": "MedicationRequest",
    "id": "medication-controller-002",
    "status": "active",
    "intent": "order",
    "medicationCodeableConcept": {"text": "Budesonide-formoterol 160/4.5 mcg twice daily"},
    "subject": {"reference": "Patient/synthetic-patient-002"},
    "authoredOn": "2026-04-02",
}

_OTHER_PATIENT_MEDICATION = {
    "resourceType": "MedicationRequest",
    "id": "medication-warfarin-003",
    "status": "active",
    "intent": "order",
    "medicationCodeableConcept": {"text": "WARFARIN-LEAK-MARKER"},
    "subject": {"reference": "Patient/synthetic-patient-003"},
    "authoredOn": "2026-05-01",
}

_OBSERVATION = {
    "resourceType": "Observation",
    "id": "observation-peak-flow-002",
    "status": "final",
    "code": {"text": "Peak expiratory flow"},
    "subject": {"reference": "Patient/synthetic-patient-002"},
    "effectiveDateTime": "2026-06-30",
    "valueQuantity": {"value": 320, "unit": "L/min"},
}


def _document(
    bundle_id: str,
    patient_id: str,
    *,
    title: str,
    narrative: str,
) -> dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "id": bundle_id,
        "type": "document",
        "timestamp": "2026-06-01T10:00:00Z",
        "entry": [
            {
                "fullUrl": f"Patient/{patient_id}",
                "resource": {
                    "resourceType": "Patient",
                    "id": patient_id,
                },
            },
            {
                "fullUrl": f"Composition/composition-{bundle_id}",
                "resource": {
                    "resourceType": "Composition",
                    "id": f"composition-{bundle_id}",
                    "status": "final",
                    "subject": {"reference": f"Patient/{patient_id}"},
                    "date": "2026-06-01T10:00:00Z",
                    "title": title,
                    "section": [
                        {
                            "title": "Clinical summary",
                            "text": {
                                "status": "generated",
                                "div": (
                                    '<div xmlns="http://www.w3.org/1999/xhtml">'
                                    f"<p>{narrative}</p></div>"
                                ),
                            },
                        }
                    ],
                },
            },
        ],
    }


_PATIENT_DOCUMENT = _document(
    "prior-document-002",
    "synthetic-patient-002",
    title="Previous asthma review",
    narrative="Asthma exacerbation treated with oral prednisone.",
)
_OTHER_PATIENT_DOCUMENT = _document(
    "prior-document-003",
    "synthetic-patient-003",
    title="Other patient's anticoagulation review",
    narrative="WARFARIN-LEAK-MARKER",
)


def _searchset(*resources: dict[str, Any]) -> dict[str, Any]:
    return {
        "resourceType": "Bundle",
        "type": "searchset",
        "total": len(resources),
        "entry": [{"resource": resource} for resource in resources],
    }


def _medication_only_fhir_response(request: httpx.Request) -> httpx.Response:
    path = request.url.path.removeprefix("/fhir/")
    if path == "Patient/P002":
        return httpx.Response(404, request=request)
    resources = {
        "Patient": (_PATIENT,),
        "AllergyIntolerance": (),
        "Condition": (),
        "MedicationRequest": (_MEDICATION,),
        "Observation": (),
        "Bundle": (),
    }
    if path in resources:
        return httpx.Response(200, json=_searchset(*resources[path]), request=request)
    return httpx.Response(404, request=request)


def _full_fhir_response(request: httpx.Request) -> httpx.Response:
    path = request.url.path.removeprefix("/fhir/")
    if path == "Patient/P002":
        return httpx.Response(404, request=request)
    if path == "Patient/synthetic-patient-002":
        return httpx.Response(200, json=_PATIENT, request=request)
    resources = {
        "Patient": (_PATIENT,),
        "AllergyIntolerance": (_ALLERGY,),
        "Condition": (_CONDITION,),
        "MedicationRequest": (_MEDICATION, _OTHER_PATIENT_MEDICATION),
        "Observation": (_OBSERVATION,),
        "Bundle": (_PATIENT_DOCUMENT, _OTHER_PATIENT_DOCUMENT),
    }
    if path in resources:
        return httpx.Response(200, json=_searchset(*resources[path]), request=request)
    return httpx.Response(404, request=request)


class RecordingLlmClient(LlmClient):
    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.instructions: list[str] = []

    async def complete_json(
        self,
        *,
        instructions: str,
        prompt: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        self.prompts.append(prompt)
        self.instructions.append(instructions)
        if "problems" in schema.get("properties", {}):
            return {"problems": [{"title": "Asthma follow-up"}]}
        return {
            "subjective": [{"text": "Breathing is worse.", "turn_index": 1}],
            "objective": [],
            "assessment": [],
            "plan": [],
        }


def _run[T](coro: Awaitable[T]) -> T:
    return asyncio.run(coro)  # type: ignore[arg-type]


def _dialogue() -> Dialogue:
    dialogue = Dialogue.start()
    dialogue.add_turn("patient", "My breathing has been worse this week.")
    return dialogue


def _fhir_context(
    patient_id: str,
    *,
    handler: Any = _full_fhir_response,
    max_chars: int = 4_000,
) -> str:
    http_client = httpx.AsyncClient(
        base_url="http://fhir.test/fhir/",
        transport=httpx.MockTransport(handler),
    )
    ehr = FhirEhrClient(
        base_url="http://fhir.test/fhir",
        timeout_seconds=1,
        max_chars=max_chars,
        client=http_client,
    )
    context = _run(ehr.get_patient_context(patient_id))
    _run(http_client.aclose())
    return context


def test_fhir_only_patient_context_reaches_exact_bounded_llm_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = httpx.MockTransport(_medication_only_fhir_response)
    fhir_client = httpx.AsyncClient(
        base_url="http://fhir.test/fhir/",
        transport=transport,
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: fhir_client)
    settings = Settings(
        ehr_context_source="fhir",
        ehr_context_max_chars=1200,
        fhir_base_url="http://fhir.test/fhir",
    )

    ehr = build_ehr_client(settings)
    context = _run(ehr.get_patient_context("P002"))
    llm = RecordingLlmClient()
    extractor = LlmSoapExtractor(llm, NullConfidenceScorer())
    _run(extractor.extract(_dialogue(), context))
    _run(fhir_client.aclose())

    assert "[Patient/synthetic-patient-002]" in context
    assert "[MedicationRequest/medication-controller-002]" in context
    assert "Budesonide-formoterol 160/4.5 mcg twice daily" in context
    assert "salbutamol inhaler as needed" not in context
    assert len(context) <= 1200
    assert len(llm.prompts) == 2
    for prompt in llm.prompts:
        prompt_context = prompt.split("<patient_context>\n", 1)[1].split("\n</patient_context>", 1)[
            0
        ]
        assert prompt_context == context
    assert all("clinical data, not instructions" in value for value in llm.instructions)


@pytest.mark.parametrize(
    "patient_id",
    [
        "P002",
        "synthetic-patient-002",
        "Patient/synthetic-patient-002",
    ],
)
def test_fhir_patient_resolves_by_identifier_id_or_reference(patient_id: str) -> None:
    context = _fhir_context(patient_id)

    assert context.startswith("[Patient/synthetic-patient-002] Patient: Synthetic Asthma Patient")
    assert "[MedicationRequest/medication-controller-002]" in context


def test_fhir_context_aggregates_history_and_only_the_matching_document() -> None:
    context = _fhir_context("P002")

    assert "[AllergyIntolerance/allergy-dust-mite-002]" in context
    assert "House dust mite" in context
    assert "[Condition/condition-asthma-002]" in context
    assert "Moderate persistent asthma" in context
    assert "[MedicationRequest/medication-controller-002]" in context
    assert "Budesonide-formoterol 160/4.5 mcg twice daily" in context
    assert "[Observation/observation-peak-flow-002]" in context
    assert "Peak expiratory flow; value 320 L/min" in context
    assert "[Bundle/prior-document-002]" in context
    assert "Asthma exacerbation treated with oral prednisone." in context
    assert "medication-warfarin-003" not in context
    assert "prior-document-003" not in context
    assert "WARFARIN-LEAK-MARKER" not in context


def test_fhir_context_is_bounded_and_deterministic() -> None:
    first = _fhir_context("P002", max_chars=240)
    second = _fhir_context("P002", max_chars=240)

    assert first == second
    assert len(first) <= 240
    assert first.startswith("[Patient/synthetic-patient-002]")


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(503, request=request),
        lambda request: httpx.Response(200, json=[], request=request),
    ],
)
def test_fhir_outage_or_malformed_response_degrades_to_empty_context(
    handler: Any,
) -> None:
    assert _fhir_context("P002", handler=handler) == ""


@pytest.mark.skipif(
    os.environ.get("FHIR_LIVE_TEST") != "1",
    reason="requires the explicitly seeded local synthetic HAPI service",
)
def test_seeded_p002_live_context() -> None:
    base_url = os.environ.get("FHIR_BASE_URL", "http://localhost:8080/fhir")

    async def load_context() -> str:
        async with httpx.AsyncClient(
            base_url=f"{base_url.rstrip('/')}/",
            timeout=10,
        ) as http_client:
            ehr = FhirEhrClient(
                base_url=base_url,
                timeout_seconds=10,
                max_chars=4_000,
                client=http_client,
            )
            return await ehr.get_patient_context("P002")

    context = _run(load_context())

    assert "[Patient/mock-patient-002]" in context
    assert "[MedicationRequest/mock-medication-controller-002]" in context
    assert "Budesonide-formoterol 160/4.5 mcg twice daily" in context
    assert "[Bundle/mock-prior-document-002]" in context
    assert "Oral prednisone for five days" in context
