from __future__ import annotations

from importlib import import_module

import httpx
import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
ui_app = import_module("ui.app")

_APP = """
import httpx
import streamlit as st
from unittest.mock import patch
from ui import app

note = {
    "id": "note-1",
    "source_note_id": "source-note-1",
    "sections": {
        "subjective": [],
        "objective": [],
        "assessment": [],
        "plan": [],
    },
}

def fake_proposal(*args):
    if not st.session_state.get("proposal_pending", False):
        return None
    return {
        "id": "proposal-1",
        "user_request": "Remove the obsolete note.",
        "status": "pending",
        "operations": [{
            "id": "operation-1",
            "type": "delete_note",
            "target_note_id": "note-1",
            "before": note,
            "proposed": None,
            "decision": "pending",
        }],
    }

def fake_request_publication(
    base_url,
    report_id,
    patient_ref,
    encounter_ref,
    author_ref,
):
    st.session_state["publication_request"] = {
        "base_url": base_url,
        "report_id": report_id,
        "patient_ref": patient_ref,
        "encounter_ref": encounter_ref,
        "author_ref": author_ref,
    }
    st.session_state["correction_status"] = "publication_pending"
    return {"status": "pending"}

def fake_get_publication(*args):
    st.session_state["publication_status_calls"] = (
        st.session_state.get("publication_status_calls", 0) + 1
    )
    if st.session_state.get("publication_error", False):
        request = httpx.Request("GET", "http://api.test/reports/report-1/publication")
        response = httpx.Response(
            503,
            request=request,
            json={
                "code": "publication_unavailable",
                "detail": "Synthetic publication status failure.",
            },
        )
        raise httpx.HTTPStatusError("status failed", request=request, response=response)
    delivered = st.session_state.get("correction_status") == "published"
    return {
        "id": "publication-1",
        "status": "delivered" if delivered else "pending",
        "attempts": 3,
        "next_attempt_at": None if delivered else "2026-07-26T00:05:00+00:00",
        "last_error": None if delivered else "Synthetic HAPI outage.",
        "remote_reference": "Bundle/mock-bundle-1" if delivered else None,
        "remote_version": "7" if delivered else None,
        "delivered_at": "2026-07-26T00:04:00+00:00" if delivered else None,
    }

def fake_metric(*args):
    return {
        "accepted": 0,
        "rejected": 0,
        "pending": 0,
        "acceptance_rate": None,
        "breakdown": [],
    }

def fake_quality(*args):
    st.session_state["quality_calls"] = st.session_state.get("quality_calls", 0) + 1
    return {
        "report_id": "report-1",
        "correction_id": "correction-1",
        "notes_added": 0,
        "notes_removed": 0,
        "changed_characters": 0,
        "diagnosis_changes": 0,
        "note_diffs": [],
    }

status = st.session_state.get("correction_status", "draft")
correction = {
    "id": "correction-1",
    "status": status,
    "notes": [note],
    "verified_by": "doctor-1",
    "verified_at": "2026-07-26T00:00:00Z",
}
context = {
    "report_id": "report-1",
    "dialogue_id": "dialogue-1",
    "turns": [{
        "id": "turn-1",
        "speaker": "patient",
        "text": "Synthetic symptom.",
    }],
}
with patch.multiple(
    app,
    load_editor_proposal=fake_proposal,
    request_fhir_publication=fake_request_publication,
    get_fhir_publication=fake_get_publication,
    get_editor_metric=fake_metric,
    get_quality=fake_quality,
):
    app.render_correction("http://api.test", context, correction)
"""

_OPERATION_APP = """
from ui import app

context = {"turns": []}
icd = {
    "code": "G44.2",
    "name": "Tension-type headache",
    "classifier_url": "https://icd/G44.2",
}
assessment = {
    "text": "Tension headache.",
    "citations": [],
    "icd": icd,
}
operation = {
    "id": "operation-1",
    "type": "update_note",
    "target_note_id": "note-1",
    "before": {
        "sections": {
            "subjective": [],
            "objective": [],
            "assessment": [assessment],
            "plan": [],
        },
    },
    "proposed": {
        "sections": {
            "subjective": [],
            "objective": [],
            "assessment": [assessment],
            "plan": [{"text": "Spend more time in fresh air.", "citations": []}],
        },
    },
}
app.render_operation(context, operation)
"""

_FHIR_APP = """
import base64
import httpx
import json
import streamlit as st
from unittest.mock import patch
from ui import app

document = {
    "resourceType": "Bundle",
    "id": "bundle-1",
    "meta": {"versionId": "7", "lastUpdated": "2026-07-26T00:04:00Z"},
    "type": "document",
    "timestamp": "2026-07-26T00:04:00Z",
    "identifier": {
        "system": "urn:medcopilot:ehr-publication",
        "value": "publication-1",
    },
    "entry": [
        {
            "resource": {
                "resourceType": "Composition",
                "id": "composition-1",
                "status": "final",
                "date": "2026-07-26T00:03:00Z",
                "title": "MedCoPilot verified SOAP report",
                "section": [
                    {
                        "title": "SOAP Note 1",
                        "section": [
                            {
                                "title": "Subjective",
                                "text": {
                                    "status": "generated",
                                    "div": (
                                        '<div xmlns="http://www.w3.org/1999/xhtml">'
                                        "<ul><li>Fever and productive cough.</li></ul></div>"
                                    ),
                                },
                            },
                            {
                                "title": "Assessment",
                                "text": {
                                    "status": "generated",
                                    "div": (
                                        '<div xmlns="http://www.w3.org/1999/xhtml">'
                                        "<ul><li>Community-acquired pneumonia.</li></ul></div>"
                                    ),
                                },
                            },
                        ],
                    }
                ],
            }
        },
        {
            "resource": {
                "resourceType": "Patient",
                "id": "patient-1",
                "name": [{"text": "Synthetic Patient"}],
            }
        },
        {
            "resource": {
                "resourceType": "Condition",
                "id": "condition-1",
                "code": {
                    "coding": [{"code": "J18.9", "display": "Pneumonia"}],
                    "text": "Community-acquired pneumonia.",
                },
            }
        },
        {
            "resource": {
                "resourceType": "DocumentReference",
                "id": "dialogue-attachment",
                "status": "current",
                "content": [
                    {
                        "attachment": {
                            "contentType": "application/json",
                            "title": "MedCoPilot source dialogue",
                            "data": base64.b64encode(
                                json.dumps(
                                    {
                                        "dialogue_id": "dialogue-1",
                                        "turns": [
                                            {
                                                "id": "turn-1",
                                                "speaker": "patient",
                                                "text": "Synthetic complaint.",
                                            },
                                            {
                                                "id": "turn-2",
                                                "speaker": "doctor",
                                                "text": "Synthetic examination.",
                                            },
                                        ],
                                    }
                                ).encode()
                            ).decode(),
                        }
                    }
                ],
            }
        },
    ],
}

patient_resource = {
    "resourceType": "Patient",
    "id": "patient-1",
    "meta": {"versionId": "3", "lastUpdated": "2026-07-25T22:00:00Z"},
    "name": [{"text": "Synthetic Patient"}],
    "birthDate": "1980-01-02",
    "gender": "female",
}

def fake_search(base_url, resource_type):
    st.session_state["fhir_search"] = {
        "base_url": base_url,
        "resource_type": resource_type,
    }
    if st.session_state.get("fhir_error", False):
        request = httpx.Request("GET", f"{base_url}/{resource_type}")
        response = httpx.Response(
            503,
            request=request,
            json={
                "resourceType": "OperationOutcome",
                "issue": [{"diagnostics": "Synthetic HAPI outage."}],
            },
        )
        raise httpx.HTTPStatusError("search failed", request=request, response=response)
    if st.session_state.get("fhir_empty", False):
        return []
    if resource_type == "Patient":
        return [patient_resource]
    return [document]

def fake_get(base_url, reference):
    st.session_state["fhir_get"] = {
        "base_url": base_url,
        "reference": reference,
    }
    if reference.startswith("Patient/"):
        return patient_resource
    return document

with patch.multiple(
    app,
    search_fhir_resources=fake_search,
    get_fhir_resource=fake_get,
):
    app.render_fhir_tab("http://hapi.test/fhir")
"""

_FHIR_SOAP_APP = """
import httpx
import streamlit as st
from unittest.mock import patch
from ui import app

document = {
    "resourceType": "Bundle",
    "id": "bundle-1",
    "type": "document",
    "timestamp": "2026-07-26T00:04:00Z",
    "entry": [
        {
            "resource": {
                "resourceType": "Composition",
                "id": "composition-1",
                "date": "2026-07-26T00:03:00Z",
                "title": "MedCoPilot verified SOAP report",
                "section": [
                    {
                        "title": "SOAP Note 1",
                        "code": {"text": "SOAP note"},
                        "section": [
                            {
                                "title": "Subjective",
                                "text": {
                                    "status": "generated",
                                    "div": "<div><p>First note symptom.</p></div>",
                                },
                            },
                            {
                                "title": "Assessment",
                                "text": {
                                    "status": "generated",
                                    "div": "<div><p>First note diagnosis.</p></div>",
                                },
                                "entry": [{"reference": "Condition/condition-1"}],
                            },
                        ],
                    },
                    {
                        "title": "SOAP Note 2",
                        "code": {"text": "SOAP note"},
                        "section": [
                            {
                                "title": "Objective",
                                "text": {
                                    "status": "generated",
                                    "div": "<div><p>Second note finding.</p></div>",
                                },
                            },
                            {
                                "title": "Plan",
                                "text": {
                                    "status": "generated",
                                    "div": "<div><p>Second note plan.</p></div>",
                                },
                            },
                        ],
                    },
                ],
            }
        },
        {
            "resource": {
                "resourceType": "Patient",
                "id": "patient-1",
                "name": [{"text": "Synthetic Patient"}],
            }
        },
        {
            "resource": {
                "resourceType": "Condition",
                "id": "condition-1",
                "code": {
                    "coding": [{"code": "J18.9", "display": "Pneumonia"}],
                    "text": "First note diagnosis.",
                },
            }
        },
    ],
}

def fake_search(base_url, resource_type):
    st.session_state["fhir_soap_search"] = {
        "base_url": base_url,
        "resource_type": resource_type,
    }
    mode = st.session_state.get("fhir_soap_mode", "populated")
    if mode == "error":
        request = httpx.Request("GET", f"{base_url}/Bundle")
        response = httpx.Response(
            503,
            request=request,
            json={
                "resourceType": "OperationOutcome",
                "issue": [{"diagnostics": "Synthetic HAPI outage."}],
            },
        )
        raise httpx.HTTPStatusError("search failed", request=request, response=response)
    if mode == "empty":
        return []
    return [document]

with patch.object(app, "search_fhir_resources", fake_search):
    app.render_fhir_soap_tab("http://hapi.test/fhir")
"""

_MAIN_APP = """
import httpx
from unittest.mock import patch
from ui import app

def fake_get(url, **kwargs):
    return httpx.Response(
        200,
        request=httpx.Request("GET", url),
        json=[],
    )

with patch.object(app.httpx, "get", fake_get):
    app.main()
"""

_DEV_INFO_APP = """
import streamlit as st
from ui import app

st.session_state["dev_info_snapshots"] = {
    "extraction_report": {
        "label": "Latest extracted SOAP report",
        "payload": {"id": "report-1", "notes": []},
    },
    "correction": {
        "label": "Current correction",
        "payload": {"id": "correction-1", "status": "published"},
    },
}
app.render_dev_info_tab("http://api.test", "http://hapi.test/fhir")
"""

_REPORT_APP = """
from ui import app

report = {
    "id": "report-1",
    "notes": [{
        "id": "note-1",
        "confidence": 0.91,
        "sections": {
            "subjective": [],
            "objective": [],
            "assessment": [],
            "plan": [],
        },
    }],
}
app.render_report(report, [])
"""

_PATIENT_HISTORY_APP = """
import httpx
import streamlit as st
from unittest.mock import patch
from ui import app

patient = {
    "resourceType": "Patient",
    "id": "mock-patient-001",
    "name": [{"text": "Synthetic Patient"}],
    "birthDate": "1968-04-12",
    "gender": "male",
}

history = {
    "patient": patient,
    "allergies": [{
        "resourceType": "AllergyIntolerance",
        "id": "allergy-1",
        "clinicalStatus": {"coding": [{"display": "active"}]},
        "code": {"text": "Penicillin"},
        "recordedDate": "2020-01-02",
        "reaction": [{"manifestation": [{"text": "Urticaria"}]}],
    }],
    "conditions": [{
        "resourceType": "Condition",
        "id": "condition-1",
        "clinicalStatus": {"coding": [{"display": "active"}]},
        "code": {"coding": [{"code": "E11.9", "display": "Type 2 diabetes mellitus"}]},
        "onsetDateTime": "2016-01-01",
    }],
    "medications": [{
        "resourceType": "MedicationRequest",
        "id": "medication-1",
        "status": "active",
        "medicationCodeableConcept": {"text": "Metformin 1000 mg twice daily"},
        "authoredOn": "2025-06-15",
    }],
    "observations": [{
        "resourceType": "Observation",
        "id": "observation-1",
        "status": "final",
        "code": {"coding": [{"display": "Hemoglobin A1c"}]},
        "valueQuantity": {"value": 7.2, "unit": "%"},
        "effectiveDateTime": "2026-06-01",
    }],
    "documents": [{
        "resourceType": "Bundle",
        "id": "document-1",
        "type": "document",
        "timestamp": "2026-06-20T10:00:00Z",
        "entry": [{
            "resource": {
                "resourceType": "Composition",
                "id": "composition-1",
                "status": "final",
                "subject": {"reference": "Patient/mock-patient-001"},
                "date": "2026-06-20T10:00:00Z",
                "title": "Previous diabetes review",
                "section": [{
                    "text": {
                        "status": "generated",
                        "div": "<div><p>Metformin was continued.</p></div>",
                    },
                }],
            },
        }],
    }],
}

def fake_load(base_url, patient_id):
    st.session_state["history_calls"] = st.session_state.get("history_calls", 0) + 1
    st.session_state["history_request"] = {
        "base_url": base_url,
        "patient_id": patient_id,
    }
    mode = st.session_state.get("history_mode", "populated")
    if mode == "missing":
        return None
    if mode == "empty":
        return {
            "patient": patient,
            "allergies": [],
            "conditions": [],
            "medications": [],
            "observations": [],
            "documents": [],
        }
    if mode == "error":
        request = httpx.Request("GET", "http://hapi.test/fhir/Patient/P001")
        raise httpx.ConnectError("Synthetic HAPI outage.", request=request)
    return history

with patch.object(app, "load_fhir_patient_history", fake_load):
    app.render_patient_history_panel(
        "http://hapi.test/fhir",
        st.session_state.get("history_patient_id", ""),
        key_prefix="test",
    )
"""


def _render(status: str, **session_state: object) -> AppTest:
    app = AppTest.from_string(_APP)
    app.session_state["correction_status"] = status
    for key, value in session_state.items():
        app.session_state[key] = value
    return app.run()


def _render_fhir(**session_state: object) -> AppTest:
    app = AppTest.from_string(_FHIR_APP)
    for key, value in session_state.items():
        app.session_state[key] = value
    return app.run()


def _render_fhir_soap(**session_state: object) -> AppTest:
    app = AppTest.from_string(_FHIR_SOAP_APP)
    for key, value in session_state.items():
        app.session_state[key] = value
    return app.run()


def _render_main() -> AppTest:
    return AppTest.from_string(_MAIN_APP).run()


def _render_operation() -> AppTest:
    return AppTest.from_string(_OPERATION_APP).run()


def _render_dev_info() -> AppTest:
    return AppTest.from_string(_DEV_INFO_APP).run()


def _render_report() -> AppTest:
    return AppTest.from_string(_REPORT_APP).run()


def _render_patient_history(
    patient_id: str = "",
    *,
    mode: str = "populated",
) -> AppTest:
    app = AppTest.from_string(_PATIENT_HISTORY_APP)
    app.session_state["history_patient_id"] = patient_id
    app.session_state["history_mode"] = mode
    return app.run()


def _state_value(app: AppTest, key: str, default: object = None) -> object:
    try:
        return app.session_state[key]
    except KeyError:
        return default


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def _selectbox(app: AppTest, label: str):
    return next(selectbox for selectbox in app.selectbox if selectbox.label == label)


def _text_input(app: AppTest, label: str):
    return next(field for field in app.text_input if field.label == label)


def _messages(app: AppTest) -> str:
    elements = (
        list(app.markdown)
        + list(app.caption)
        + list(app.info)
        + list(app.warning)
        + list(app.success)
        + list(app.error)
    )
    return "\n".join(str(element.value) for element in elements)


def test_report_picker_uses_a_visit_label_without_internal_ids() -> None:
    label = ui_app.report_option_label(
        {
            "created_at": "2026-07-26T14:32:00+00:00",
            "report_id": "report-technical-id",
            "dialogue_id": "dialogue-technical-id",
        }
    )

    assert label == "Visit note · 26 Jul 2026, 14:32"
    assert "technical-id" not in label


def test_unspecified_patient_shows_the_required_empty_history_message() -> None:
    app = _render_patient_history()

    assert not list(app.exception)
    assert ui_app.NO_PATIENT_INFO_MESSAGE in _messages(app)
    assert _state_value(app, "history_calls", 0) == 0


@pytest.mark.parametrize("mode", ["missing", "empty"])
def test_missing_fhir_patient_or_empty_history_shows_the_required_message(
    mode: str,
) -> None:
    app = _render_patient_history("P001", mode=mode)

    assert not list(app.exception)
    assert ui_app.NO_PATIENT_INFO_MESSAGE in _messages(app)
    assert _state_value(app, "history_request") == {
        "base_url": "http://hapi.test/fhir",
        "patient_id": "P001",
    }


def test_patient_history_renders_clinical_fhir_records_in_plain_language() -> None:
    app = _render_patient_history("P001")

    assert not list(app.exception)
    messages = _messages(app)
    assert ui_app.NO_PATIENT_INFO_MESSAGE not in messages
    assert "Synthetic Patient" in messages
    assert "Penicillin · reaction: Urticaria" in messages
    assert "Type 2 diabetes mellitus" in messages
    assert "Metformin 1000 mg twice daily" in messages
    assert "Hemoglobin A1c: 7.2 %" in messages
    assert "Previous diabetes review · Metformin was continued." in messages
    snapshots = _state_value(app, "dev_info_snapshots", {})
    assert snapshots["patient_history"]["payload"]["patient"]["id"] == "mock-patient-001"


def test_patient_history_outage_is_distinct_from_an_empty_record() -> None:
    app = _render_patient_history("P001", mode="error")

    assert not list(app.exception)
    messages = _messages(app)
    assert "Patient history is temporarily unavailable." in messages
    assert ui_app.NO_PATIENT_INFO_MESSAGE not in messages
    snapshots = _state_value(app, "dev_info_snapshots", {})
    assert snapshots["last_error"]["payload"]["source"] == "patient_history"


def test_patient_identifier_resolves_and_queries_all_fhir_history_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, object]] = []
    patient = {"resourceType": "Patient", "id": "mock-patient-001"}

    def get_resource(base_url: str, reference: str) -> dict[str, object]:
        calls.append(("get", reference, None))
        request = httpx.Request("GET", f"{base_url}/{reference}")
        response = httpx.Response(404, request=request)
        raise httpx.HTTPStatusError("missing direct id", request=request, response=response)

    def search_resources(
        base_url: str,
        resource_type: str,
        search_params: object = None,
    ) -> list[dict[str, object]]:
        calls.append(("search", resource_type, search_params))
        return [patient] if resource_type == "Patient" else []

    monkeypatch.setattr(ui_app, "get_fhir_resource", get_resource)
    monkeypatch.setattr(ui_app, "search_fhir_resources", search_resources)

    history = ui_app.load_fhir_patient_history("http://hapi.test/fhir", "P001")

    assert history is not None
    assert history["patient"] == patient
    assert calls == [
        ("get", "Patient/P001", None),
        ("search", "Patient", {"identifier": "P001", "_count": "10"}),
        ("search", "AllergyIntolerance", {"patient": "mock-patient-001"}),
        ("search", "Condition", {"patient": "mock-patient-001"}),
        (
            "search",
            "MedicationRequest",
            {"subject": "Patient/mock-patient-001"},
        ),
        ("search", "Observation", {"subject": "Patient/mock-patient-001"}),
        ("search", "Bundle", None),
    ]


def test_patient_history_excludes_another_patients_document_bundle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patient = {"resourceType": "Patient", "id": "mock-patient-001"}

    def document(bundle_id: str, patient_id: str) -> dict[str, object]:
        return {
            "resourceType": "Bundle",
            "id": bundle_id,
            "type": "document",
            "entry": [
                {
                    "resource": {
                        "resourceType": "Composition",
                        "id": f"composition-{bundle_id}",
                        "subject": {"reference": f"Patient/{patient_id}"},
                    }
                }
            ],
        }

    matching = document("matching-document", "mock-patient-001")
    other = document("other-document", "mock-patient-002")

    monkeypatch.setattr(
        ui_app,
        "get_fhir_resource",
        lambda base_url, reference: patient,
    )
    monkeypatch.setattr(
        ui_app,
        "search_fhir_resources",
        lambda base_url, resource_type, search_params=None: (
            [matching, other] if resource_type == "Bundle" else []
        ),
    )

    history = ui_app.load_fhir_patient_history(
        "http://hapi.test/fhir",
        "Patient/mock-patient-001",
    )

    assert history is not None
    assert history["documents"] == [matching]


@pytest.mark.parametrize(
    ("status", "guidance"),
    [
        ("draft", "Review the note, make any changes, then sign it"),
        ("verified", "The note is signed and locked"),
        ("publication_pending", "The note is safely locked while it is being sent"),
        ("published", "The signed note is now part of the patient record"),
    ],
)
def test_each_lifecycle_state_explains_the_doctors_next_step(
    status: str,
    guidance: str,
) -> None:
    app = _render(status)

    assert not list(app.exception)
    assert guidance in _messages(app)


def test_draft_exposes_only_edit_editor_and_verify_actions() -> None:
    app = _render("draft")

    assert not list(app.exception)
    labels = {button.label for button in app.button}
    assert {
        "Save note",
        "Delete this note",
        "Add clinical note",
        "Suggest changes",
        "Sign note",
    } <= labels
    assert "Reopen note for editing" not in labels
    assert "Send to patient record" not in labels
    assert "Check sending status" not in labels
    assert _state_value(app, "quality_calls", 0) == 0
    assert _state_value(app, "publication_status_calls", 0) == 0
    request = next(
        field for field in app.text_area if field.label == "What would you like to change?"
    )
    assert request.placeholder == (
        "For example: In clinical note 1, add “Spend more time in fresh air” to the Plan."
    )
    messages = _messages(app)
    assert "current note stays unchanged until you review and apply" in messages
    assert "story #12" not in messages
    assert "Correction —" not in messages


def test_verified_exposes_quality_reopen_and_publication_defaults() -> None:
    app = _render("verified")

    assert not list(app.exception)
    labels = {button.label for button in app.button}
    assert labels == {"Reopen note for editing", "Send to patient record"}
    values = {field.label: field.value for field in app.text_input}
    assert values == {
        "Patient record": "Patient/mock-patient-001",
        "Visit record": "Encounter/mock-encounter-001",
        "Signing clinician": "Practitioner/mock-practitioner-001",
    }
    assert _state_value(app, "quality_calls", 0) == 1
    assert _state_value(app, "publication_status_calls", 0) == 0


def test_pending_editor_operations_disable_generation_and_verification() -> None:
    app = _render("draft", proposal_pending=True)

    assert not list(app.exception)
    assert _button(app, "Suggest changes").disabled
    assert _button(app, "Sign note").disabled
    assert not _button(app, "Apply this change").disabled
    assert not _button(app, "Keep current note").disabled
    assert "Raw proposal JSON" not in {expander.label for expander in app.expander}
    snapshots = _state_value(app, "dev_info_snapshots", {})
    assert snapshots["editor_proposal"]["payload"]["id"] == "proposal-1"


def test_proposed_update_displays_the_preserved_icd() -> None:
    app = _render_operation()

    assert not list(app.exception)
    visible_icd = [item.value for item in app.markdown if "ICD-10 [G44.2]" in item.value]
    assert len(visible_icd) == 2
    assert "Diagnosis code not assigned" not in _messages(app)


def test_publication_pending_is_permanently_locked_and_keeps_quality_visible() -> None:
    app = _render("publication_pending")

    assert not list(app.exception)
    labels = {button.label for button in app.button}
    assert labels == {"Check sending status"}
    assert _state_value(app, "quality_calls", 0) == 1
    assert _state_value(app, "publication_status_calls", 0) == 1
    messages = _messages(app)
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Send attempts"] == "3"
    assert metrics["Next automatic retry"] == "26 Jul 2026, 00:05"
    assert "Synthetic HAPI outage." in messages
    assert "safely locked" in messages


def test_published_is_permanently_locked_with_bundle_details_and_quality() -> None:
    app = _render("published")

    assert not list(app.exception)
    assert not list(app.button)
    assert _state_value(app, "quality_calls", 0) == 1
    assert _state_value(app, "publication_status_calls", 0) == 1
    messages = _messages(app)
    assert "Bundle/mock-bundle-1" in messages
    assert "Document version" in messages
    assert "26 Jul 2026, 00:04" in messages
    assert "part of the patient record" in messages


def test_publication_form_submits_the_synthetic_references() -> None:
    app = _render("verified")

    app = _button(app, "Send to patient record").click().run()

    assert not list(app.exception)
    assert _state_value(app, "publication_request") == {
        "base_url": "http://api.test",
        "report_id": "report-1",
        "patient_ref": "Patient/mock-patient-001",
        "encounter_ref": "Encounter/mock-encounter-001",
        "author_ref": "Practitioner/mock-practitioner-001",
    }
    assert _state_value(app, "correction_status") == "publication_pending"


def test_publication_status_api_error_is_readable_and_has_no_contradictory_controls() -> None:
    app = _render("publication_pending", publication_error=True)

    assert not list(app.exception)
    labels = {button.label for button in app.button}
    assert "Reopen note for editing" not in labels
    assert "Check sending status" not in labels
    assert any(
        "publication_unavailable: Synthetic publication status failure." in error.value
        for error in app.error
    )


def test_publication_clients_use_the_report_endpoints_and_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, dict[str, object]]] = []

    def post(url: str, **kwargs: object) -> httpx.Response:
        calls.append(("POST", url, kwargs))
        return httpx.Response(
            202,
            request=httpx.Request("POST", url),
            json={"status": "pending"},
        )

    def get(url: str, **kwargs: object) -> httpx.Response:
        calls.append(("GET", url, kwargs))
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={"status": "delivered"},
        )

    monkeypatch.setattr(ui_app.httpx, "post", post)
    monkeypatch.setattr(ui_app.httpx, "get", get)

    requested = ui_app.request_fhir_publication(
        "http://api.test",
        "report-1",
        "Patient/patient-1",
        "Encounter/encounter-1",
        "Practitioner/practitioner-1",
    )
    loaded = ui_app.get_fhir_publication("http://api.test", "report-1")

    assert requested == {"status": "pending"}
    assert loaded == {"status": "delivered"}
    assert calls == [
        (
            "POST",
            "http://api.test/reports/report-1/publication",
            {
                "json": {
                    "patient_ref": "Patient/patient-1",
                    "encounter_ref": "Encounter/encounter-1",
                    "author_ref": "Practitioner/practitioner-1",
                },
                "timeout": ui_app.REQUEST_TIMEOUT,
            },
        ),
        (
            "GET",
            "http://api.test/reports/report-1/publication",
            {"timeout": ui_app.REQUEST_TIMEOUT},
        ),
    ]


def test_user_can_browse_a_published_fhir_document() -> None:
    app = _render_fhir()

    app = _button(app, "Search patient records").click().run()

    assert not list(app.exception)
    assert _state_value(app, "fhir_search") == {
        "base_url": "http://hapi.test/fhir",
        "resource_type": "Bundle",
    }
    messages = _messages(app)
    assert "Record reference: Bundle/bundle-1" in messages
    assert "MedCoPilot verified SOAP report" in messages
    assert "Synthetic Patient" in messages
    assert "Fever and productive cough." in messages
    assert "J18.9" in messages
    assert "Raw FHIR JSON" not in {expander.label for expander in app.expander}
    snapshots = _state_value(app, "dev_info_snapshots", {})
    assert snapshots["fhir_resource"]["payload"]["id"] == "bundle-1"


def test_main_navigation_exposes_the_read_only_fhir_browser() -> None:
    app = _render_main()

    assert not list(app.exception)
    assert [tab.label for tab in app.tabs] == [
        "1 · Create note",
        "2 · Review & sign",
        "3 · Patient records",
        "FHIR SOAP notes",
        "Support",
    ]
    inputs = {field.label: field.value for field in app.text_input}
    assert inputs["FHIR base URL"] == ui_app.DEFAULT_FHIR_URL
    assert "Search patient records" in {button.label for button in app.button}
    assert "Load SOAP notes" in {button.label for button in app.button}
    messages = _messages(app)
    assert "Clinical note assistant" in messages
    assert "Turn the visit conversation into a draft clinical note." in messages
    assert "Correction workflow" not in messages


def test_fhir_soap_tab_lists_individual_notes_and_renders_the_selection() -> None:
    app = _render_fhir_soap()

    app = _button(app, "Load SOAP notes").click().run()

    assert not list(app.exception)
    assert _state_value(app, "fhir_soap_search") == {
        "base_url": "http://hapi.test/fhir",
        "resource_type": "Bundle",
    }
    picker = _selectbox(app, "SOAP note")
    assert len(picker.options) == 2
    messages = _messages(app)
    assert "SOAP Note 1" in messages
    assert "Synthetic Patient" in messages
    assert "First note symptom." in messages
    assert "J18.9" in messages
    assert "Second note plan." not in messages

    app = picker.select(1).run()

    assert not list(app.exception)
    messages = _messages(app)
    assert "SOAP Note 2" in messages
    assert "Second note finding." in messages
    assert "Second note plan." in messages
    assert "First note symptom." not in messages
    snapshots = _state_value(app, "dev_info_snapshots", {})
    assert snapshots["fhir_soap_note"]["payload"]["bundle"]["id"] == "bundle-1"
    assert snapshots["fhir_soap_note"]["payload"]["note"]["title"] == "SOAP Note 2"


def test_fhir_soap_tab_reports_when_no_published_notes_exist() -> None:
    app = _render_fhir_soap(fhir_soap_mode="empty")

    app = _button(app, "Load SOAP notes").click().run()

    assert not list(app.exception)
    assert "No SOAP notes found in FHIR." in _messages(app)
    assert "SOAP note" not in {selectbox.label for selectbox in app.selectbox}


def test_fhir_soap_tab_surfaces_fhir_outages_without_stale_notes() -> None:
    app = _render_fhir_soap()
    app = _button(app, "Load SOAP notes").click().run()
    assert "First note symptom." in _messages(app)

    app.session_state["fhir_soap_mode"] = "error"
    app = _button(app, "Load SOAP notes").click().run()

    assert not list(app.exception)
    assert any(
        error.value == "FHIR returned HTTP 503: Synthetic HAPI outage." for error in app.error
    )
    assert "First note symptom." not in _messages(app)


def test_raw_correction_payloads_are_collected_for_dev_info_only() -> None:
    app = _render("published")

    assert not list(app.exception)
    labels = {expander.label for expander in app.expander}
    assert "Raw quality JSON" not in labels
    assert "Agent acceptance detail (by model / prompt version)" not in labels
    assert "Raw publication JSON" not in labels
    assert "Raw correction JSON" not in labels
    snapshots = _state_value(app, "dev_info_snapshots", {})
    assert snapshots["correction"]["payload"]["status"] == "published"
    assert snapshots["doctor_quality"]["payload"]["report_id"] == "report-1"
    assert snapshots["editor_metric"]["payload"]["accepted"] == 0
    assert snapshots["publication"]["payload"]["remote_reference"] == "Bundle/mock-bundle-1"


def test_dev_info_tab_renders_collected_json_and_service_configuration() -> None:
    app = _render_dev_info()

    assert not list(app.exception)
    labels = {expander.label for expander in app.expander}
    assert "Latest extracted SOAP report" in labels
    assert "Current correction" in labels
    assert len(list(app.json)) == 2
    inputs = {field.label: field.value for field in app.text_input}
    assert inputs["API base URL"] == "http://api.test"
    assert inputs["FHIR base URL"] == "http://hapi.test/fhir"


def test_extracted_report_raw_json_is_collected_without_cluttering_the_report() -> None:
    app = _render_report()

    assert not list(app.exception)
    assert [(metric.label, metric.value) for metric in app.metric] == [("AI confidence", "91%")]
    assert "Raw JSON" not in {expander.label for expander in app.expander}
    snapshots = _state_value(app, "dev_info_snapshots", {})
    assert snapshots["extraction_report"]["payload"]["id"] == "report-1"


def test_fhir_outage_is_readable_and_does_not_leave_stale_records_visible() -> None:
    app = _render_fhir()
    app = _button(app, "Search patient records").click().run()
    assert "Record reference: Bundle/bundle-1" in _messages(app)

    app.session_state["fhir_error"] = True
    app = _button(app, "Search patient records").click().run()

    assert not list(app.exception)
    assert any(
        error.value == "FHIR returned HTTP 503: Synthetic HAPI outage." for error in app.error
    )
    assert "Record reference: Bundle/bundle-1" not in _messages(app)


def test_changing_fhir_resource_type_hides_results_from_the_previous_search() -> None:
    app = _render_fhir()
    app = _button(app, "Search patient records").click().run()
    assert "Record reference: Bundle/bundle-1" in _messages(app)

    app = _selectbox(app, "Record type").select("Patient").run()

    assert not list(app.exception)
    assert "Record reference: Bundle/bundle-1" not in _messages(app)
    assert "patients" in _messages(app)


def test_fhir_document_exposes_the_attached_source_dialogue() -> None:
    app = _render_fhir()

    app = _button(app, "Search patient records").click().run()

    assert not list(app.exception)
    messages = _messages(app)
    assert "Source conversation" in {expander.label for expander in app.expander}
    assert "Patient: Synthetic complaint." in messages
    assert "Clinician: Synthetic examination." in messages


def test_user_can_browse_patient_demographics_from_fhir() -> None:
    app = _render_fhir()
    app = _selectbox(app, "Record type").select("Patient").run()

    app = _button(app, "Search patient records").click().run()

    assert not list(app.exception)
    messages = _messages(app)
    assert "Patient · patient-1 · Synthetic Patient" in messages
    assert "Birth date:** 1980-01-02" in messages
    assert "Gender:** female" in messages


def test_empty_fhir_search_shows_zero_results_without_a_record_picker() -> None:
    app = _render_fhir(fhir_empty=True)

    app = _button(app, "Search patient records").click().run()

    assert not list(app.exception)
    assert "0 record(s) found." in _messages(app)
    assert "No clinical documents found." in _messages(app)
    assert "Select a record" not in {selectbox.label for selectbox in app.selectbox}


def test_user_can_paste_a_published_bundle_reference_for_direct_lookup() -> None:
    app = _render_fhir()
    app = _text_input(app, "Record ID (optional)").set_value("Bundle/bundle-1").run()

    app = _button(app, "Search patient records").click().run()

    assert not list(app.exception)
    assert _state_value(app, "fhir_get") == {
        "base_url": "http://hapi.test/fhir",
        "reference": "Bundle/bundle-1",
    }
    assert "Record reference: Bundle/bundle-1" in _messages(app)


def test_fhir_search_rejects_a_document_bundle_instead_of_a_search_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def get(url: str, **kwargs: object) -> httpx.Response:
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={"resourceType": "Bundle", "type": "document", "entry": []},
        )

    monkeypatch.setattr(ui_app.httpx, "get", get)

    with pytest.raises(ui_app.FhirResponseError, match="searchset"):
        ui_app.search_fhir_resources("http://hapi.test/fhir", "Bundle")
