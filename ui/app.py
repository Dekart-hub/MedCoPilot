"""Doctor-facing Streamlit client for the MedCoPilot clinical-note workflow.

The interface follows the work a clinician performs: create a draft note from a
conversation, review and sign it, send it to the patient record, and look up
previously published records. Technical endpoints and raw payloads stay in a
separate support tab.

The UI talks HTTP only and imports nothing from ``src`` so it remains decoupled
from the service internals.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any
from xml.etree import ElementTree

import httpx
import streamlit as st

DEFAULT_API_URL = os.environ.get("MEDCOPILOT_API_URL", "http://localhost:8000")
DEFAULT_FHIR_URL = os.environ.get(
    "MEDCOPILOT_FHIR_URL",
    os.environ.get("FHIR_BASE_URL", "http://localhost:8080/fhir"),
)
REQUEST_TIMEOUT = 120.0
DEFAULT_PATIENT_REF = "Patient/mock-patient-001"
DEFAULT_ENCOUNTER_REF = "Encounter/mock-encounter-001"
DEFAULT_AUTHOR_REF = "Practitioner/mock-practitioner-001"
FHIR_RESOURCE_TYPES = (
    "Bundle",
    "Patient",
    "Encounter",
    "Practitioner",
    "Condition",
    "DocumentReference",
    "Composition",
    "AllergyIntolerance",
    "MedicationRequest",
    "Observation",
)
FHIR_ACCEPT_HEADERS = {"Accept": "application/fhir+json"}
FHIR_ID_PATTERN = re.compile(r"^[A-Za-z0-9.-]{1,64}$")
FHIR_ATTACHMENT_MAX_BYTES = 1_000_000
DEV_INFO_STATE_KEY = "dev_info_snapshots"
PATIENT_HISTORY_STATE_KEY = "patient_history_lookup"
NO_PATIENT_INFO_MESSAGE = "no info on this patient"
REPORT_DEV_INFO_KEYS = frozenset(
    {
        "correction_context",
        "correction",
        "doctor_quality",
        "editor_metric",
        "editor_proposal",
        "publication",
    }
)

DRAFT = "draft"
VERIFIED = "verified"
PUBLICATION_PENDING = "publication_pending"
PUBLISHED = "published"
QUALITY_VISIBLE_STATES = frozenset({VERIFIED, PUBLICATION_PENDING, PUBLISHED})

SECTION_TITLES = {
    "subjective": "Subjective · Patient history",
    "objective": "Objective · Findings",
    "assessment": "Assessment · Clinical impression",
    "plan": "Plan · Next steps",
}

OPERATION_LABELS = {
    "add_note": "Add a clinical note",
    "update_note": "Update the clinical note",
    "delete_note": "Remove the clinical note",
}

PROPOSAL_STATUS_STYLES = {
    "pending": ("warning", "Changes are waiting for your review"),
    "accepted": ("success", "All suggested changes were applied"),
    "rejected": ("info", "The current note was kept"),
    "mixed": ("info", "Some suggested changes were applied"),
}

FHIR_RESOURCE_LABELS = {
    "Bundle": "Clinical documents",
    "Patient": "Patients",
    "Encounter": "Visits",
    "Practitioner": "Clinicians",
    "Condition": "Diagnoses",
    "DocumentReference": "Document references",
    "Composition": "Clinical summaries",
    "AllergyIntolerance": "Allergies",
    "MedicationRequest": "Prescriptions",
    "Observation": "Observations",
}

PATIENT_HISTORY_RESOURCE_TYPES = (
    "AllergyIntolerance",
    "Condition",
    "MedicationRequest",
    "Observation",
)

PATIENT_HISTORY_SECTIONS = (
    ("allergies", "Allergies"),
    ("conditions", "Diagnoses and conditions"),
    ("medications", "Current medications"),
    ("observations", "Recent observations"),
    ("documents", "Previous clinical documents"),
)

CORRECTION_STATUS_LABELS = {
    DRAFT: "Draft · review in progress",
    VERIFIED: "Signed · ready to send",
    PUBLICATION_PENDING: "Sending to the patient record",
    PUBLISHED: "Saved to the patient record",
}

CORRECTION_STATUS_PROGRESS = {
    DRAFT: 0.35,
    VERIFIED: 0.7,
    PUBLICATION_PENDING: 0.85,
    PUBLISHED: 1.0,
}

EXAMPLE_DIALOGUE = (
    "doctor: What brings you in today?\n"
    "patient: I've had a fever and a bad cough for three days.\n"
    "doctor: Any chest pain or shortness of breath?\n"
    "patient: Some tightness when I breathe deeply.\n"
    "doctor: Your temperature is 38.6 and I hear crackles in the right lung.\n"
    "doctor: This looks like community-acquired pneumonia; let's start antibiotics."
)


def format_timestamp(value: str | None) -> str:
    """Format an API timestamp for a clinician while tolerating unknown values."""
    if not value:
        return "Not available"
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return parsed.strftime("%d %b %Y, %H:%M")


def friendly_speaker(speaker: str) -> str:
    """Use familiar speaker names while preserving an unexpected source label."""
    normalized = speaker.strip().lower()
    if normalized in {"doctor", "medic", "clinician", "practitioner"}:
        return "Clinician"
    if normalized in {"patient", "person"}:
        return "Patient"
    return speaker.strip().title() or "Speaker"


def fhir_resource_type_label(resource_type: str) -> str:
    """Return the clinical label for an internal FHIR resource type."""
    return FHIR_RESOURCE_LABELS.get(resource_type, resource_type)


def parse_turns(text: str) -> list[dict[str, str]]:
    """Parse ``speaker: text`` lines into API turn payloads, in order."""
    turns: list[dict[str, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        speaker, separator, utterance = stripped.partition(":")
        if separator:
            turns.append({"speaker": speaker.strip(), "text": utterance.strip()})
        else:
            turns.append({"speaker": "unknown", "text": stripped})
    return turns


def create_dialogue(base_url: str, turns: list[dict[str, str]]) -> str:
    """POST the turns to ``/dialogues`` and return the new dialogue id."""
    response = httpx.post(
        f"{base_url}/dialogues",
        json={"turns": turns},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return str(response.json()["id"])


def get_dialogue(base_url: str, dialogue_id: str) -> dict[str, Any]:
    """GET ``/dialogues/{id}`` and return the dialogue with its ordered turns."""
    response = httpx.get(f"{base_url}/dialogues/{dialogue_id}", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def list_reports(base_url: str) -> list[dict[str, str]]:
    """GET ``/reports`` — every report as a summary, already newest-first."""
    response = httpx.get(f"{base_url}/reports", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    result: list[dict[str, str]] = response.json()
    return result


def extract_report(base_url: str, dialogue_id: str, patient_id: str) -> dict[str, Any]:
    """POST to ``/dialogues/{id}/report`` and return the serialized SoapReport."""
    params = {"patient_id": patient_id} if patient_id else None
    response = httpx.post(
        f"{base_url}/dialogues/{dialogue_id}/report",
        params=params,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def start_correction(base_url: str, report_id: str) -> dict[str, Any]:
    """POST to ``/reports/{id}/correction`` to open or resume the draft."""
    response = httpx.post(f"{base_url}/reports/{report_id}/correction", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def get_correction(base_url: str, report_id: str) -> dict[str, Any]:
    """GET ``/reports/{id}/correction`` — the current draft/verified version."""
    response = httpx.get(f"{base_url}/reports/{report_id}/correction", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def get_quality(base_url: str, dialogue_id: str) -> dict[str, Any]:
    """GET dialogue-level online SOAP quality for the verified correction."""
    response = httpx.get(f"{base_url}/dialogues/{dialogue_id}/quality", timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def request_fhir_publication(
    base_url: str,
    report_id: str,
    patient_ref: str,
    encounter_ref: str,
    author_ref: str,
) -> dict[str, Any]:
    """POST a verified correction for durable FHIR publication."""
    response = httpx.post(
        f"{base_url}/reports/{report_id}/publication",
        json={
            "patient_ref": patient_ref,
            "encounter_ref": encounter_ref,
            "author_ref": author_ref,
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def get_fhir_publication(base_url: str, report_id: str) -> dict[str, Any]:
    """GET durable publication attempts, retry state and remote Bundle identity."""
    response = httpx.get(
        f"{base_url}/reports/{report_id}/publication",
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


class FhirResponseError(ValueError):
    """Raised when a read-only FHIR response violates the expected R4 shape."""


def search_fhir_resources(
    base_url: str,
    resource_type: str,
    search_params: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return the newest matching resources from a FHIR R4 search."""
    if resource_type not in FHIR_RESOURCE_TYPES:
        raise FhirResponseError(f"Unsupported FHIR resource type: {resource_type}")
    params = {"_count": "50", "_sort": "-_lastUpdated"}
    if search_params is not None:
        params.update(search_params)
    response = httpx.get(
        f"{base_url.rstrip('/')}/{resource_type}",
        params=params,
        headers=FHIR_ACCEPT_HEADERS,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    payload = _fhir_object(response)
    if payload.get("resourceType") != "Bundle" or payload.get("type") != "searchset":
        raise FhirResponseError("FHIR search returned a non-searchset Bundle response")
    return [
        resource
        for entry in payload.get("entry", [])
        if isinstance(entry, dict)
        and isinstance((resource := entry.get("resource")), dict)
        and resource.get("resourceType") == resource_type
    ]


def get_fhir_resource(base_url: str, reference: str) -> dict[str, Any]:
    """Read one allow-listed FHIR resource by ``ResourceType/id`` reference."""
    resource_type, separator, resource_id = reference.partition("/")
    if (
        not separator
        or resource_type not in FHIR_RESOURCE_TYPES
        or FHIR_ID_PATTERN.fullmatch(resource_id) is None
    ):
        raise FhirResponseError(f"Invalid FHIR reference: {reference}")
    response = httpx.get(
        f"{base_url.rstrip('/')}/{reference}",
        headers=FHIR_ACCEPT_HEADERS,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    resource = _fhir_object(response)
    if resource.get("resourceType") != resource_type or resource.get("id") != resource_id:
        raise FhirResponseError(f"FHIR resource does not match {reference}")
    return resource


def find_fhir_patient(base_url: str, patient_id: str) -> dict[str, Any] | None:
    """Resolve a FHIR Patient from either a reference, resource id, or identifier."""
    candidate = patient_id.strip()
    if not candidate:
        return None
    if candidate.startswith("Patient/"):
        try:
            return get_fhir_resource(base_url, candidate)
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                return None
            raise
    if FHIR_ID_PATTERN.fullmatch(candidate):
        try:
            return get_fhir_resource(base_url, f"Patient/{candidate}")
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 404:
                raise
    matches = search_fhir_resources(
        base_url,
        "Patient",
        {"identifier": candidate, "_count": "10"},
    )
    return matches[0] if matches else None


def load_fhir_patient_history(
    base_url: str,
    patient_id: str,
) -> dict[str, Any] | None:
    """Load a patient and their clinical-history resources from FHIR."""
    patient = find_fhir_patient(base_url, patient_id)
    if patient is None:
        return None
    resource_id = str(patient.get("id") or "")
    if FHIR_ID_PATTERN.fullmatch(resource_id) is None:
        raise FhirResponseError("FHIR Patient has an invalid or missing id")
    patient_ref = f"Patient/{resource_id}"
    query_params = {
        "AllergyIntolerance": {"patient": resource_id},
        "Condition": {"patient": resource_id},
        "MedicationRequest": {"subject": patient_ref},
        "Observation": {"subject": patient_ref},
    }
    resources = {
        resource_type: search_fhir_resources(
            base_url,
            resource_type,
            query_params[resource_type],
        )
        for resource_type in PATIENT_HISTORY_RESOURCE_TYPES
    }
    documents = [
        bundle
        for bundle in search_fhir_resources(base_url, "Bundle")
        if bundle.get("type") == "document"
        and _document_bundle_belongs_to_patient(bundle, patient, patient_ref)
    ]
    return {
        "patient": patient,
        "allergies": resources["AllergyIntolerance"],
        "conditions": resources["Condition"],
        "medications": resources["MedicationRequest"],
        "observations": resources["Observation"],
        "documents": documents,
    }


def _fhir_object(response: httpx.Response) -> dict[str, Any]:
    try:
        payload: Any = response.json()
    except ValueError as error:
        raise FhirResponseError("FHIR returned invalid JSON") from error
    if not isinstance(payload, dict):
        raise FhirResponseError("FHIR returned a non-object JSON response")
    return payload


def remember_dev_info(key: str, label: str, payload: Any) -> None:
    """Keep the latest technical payload for the dedicated developer tab."""
    snapshots = dict(st.session_state.get(DEV_INFO_STATE_KEY, {}))
    snapshots[key] = {"label": label, "payload": payload}
    st.session_state[DEV_INFO_STATE_KEY] = snapshots


def remember_dev_error(source: str, message: str, **details: Any) -> None:
    """Store the latest UI-boundary error without exposing it in clinical views."""
    remember_dev_info(
        "last_error",
        "Latest UI/API error",
        {"source": source, "message": message, **details},
    )


def scope_dev_info_to_report(report_id: str) -> None:
    """Drop report-specific snapshots when the user switches to another report."""
    if st.session_state.get("dev_info_report_id") == report_id:
        return
    snapshots = dict(st.session_state.get(DEV_INFO_STATE_KEY, {}))
    for key in REPORT_DEV_INFO_KEYS:
        snapshots.pop(key, None)
    st.session_state[DEV_INFO_STATE_KEY] = snapshots
    st.session_state["dev_info_report_id"] = report_id


def create_editor_proposal(
    base_url: str, report_id: str, user_request: str, patient_id: str
) -> dict[str, Any]:
    """POST an agent edit request; the API records PENDING operations, applies nothing."""
    response = httpx.post(
        f"{base_url}/reports/{report_id}/correction/editor/proposals",
        json={"user_request": user_request, "patient_id": patient_id},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def load_editor_proposal(base_url: str, report_id: str) -> dict[str, Any] | None:
    """GET the active/most-recent proposal; ``None`` when none exists yet (404)."""
    try:
        response = httpx.get(
            f"{base_url}/reports/{report_id}/correction/editor/proposals",
            timeout=REQUEST_TIMEOUT,
        )
        if response.status_code == 404:
            return None
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        message = describe_http_error(error)
        remember_dev_error(
            "load_editor_proposal",
            message,
            status_code=error.response.status_code,
        )
        st.error(message)
        return None
    except httpx.RequestError as error:
        message = f"Could not reach the API — is it running? ({error})"
        remember_dev_error("load_editor_proposal", message)
        st.error(message)
        return None
    result: dict[str, Any] = response.json()
    return result


def decide_editor_operation(
    base_url: str, report_id: str, proposal_id: str, operation_id: str, verdict: str
) -> dict[str, Any]:
    """POST accept/reject for one operation and return the reloaded proposal."""
    response = httpx.post(
        f"{base_url}/reports/{report_id}/correction/editor/proposals/"
        f"{proposal_id}/operations/{operation_id}/{verdict}",
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def get_editor_metric(base_url: str, report_id: str) -> dict[str, Any]:
    """GET the operation-level acceptance metric of the report's editor session."""
    response = httpx.get(
        f"{base_url}/reports/{report_id}/correction/editor/metric",
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def update_note(
    base_url: str, report_id: str, note_id: str, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """PUT a note's replacement sections and return the reloaded correction."""
    response = httpx.put(
        f"{base_url}/reports/{report_id}/correction/notes/{note_id}",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def add_note(base_url: str, report_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """POST a doctor-authored note and return the reloaded correction."""
    response = httpx.post(
        f"{base_url}/reports/{report_id}/correction/notes",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def delete_note(base_url: str, report_id: str, note_id: str) -> dict[str, Any]:
    """DELETE a note and return the reloaded correction."""
    response = httpx.delete(
        f"{base_url}/reports/{report_id}/correction/notes/{note_id}",
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def verify_correction(base_url: str, report_id: str, doctor_id: str) -> dict[str, Any]:
    """POST to ``/verify`` to move the correction draft → verified."""
    response = httpx.post(
        f"{base_url}/reports/{report_id}/correction/verify",
        json={"doctor_id": doctor_id},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def reopen_correction(base_url: str, report_id: str) -> dict[str, Any]:
    """POST to ``/reopen`` to move the correction verified → draft."""
    response = httpx.post(
        f"{base_url}/reports/{report_id}/correction/reopen", timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    result: dict[str, Any] = response.json()
    return result


def describe_http_error(error: httpx.HTTPStatusError) -> str:
    """Turn a non-2xx response into a readable one-line ``code: detail`` message."""
    try:
        body = error.response.json()
    except ValueError:
        return f"API returned {error.response.status_code}: {error.response.text}"
    detail = body.get("detail", error.response.text)
    code = body.get("code")
    prefix = f"{code}: " if code else ""
    return f"API returned {error.response.status_code}: {prefix}{detail}"


def describe_fhir_http_error(error: httpx.HTTPStatusError) -> str:
    """Extract a readable diagnostic from a FHIR OperationOutcome."""
    detail = error.response.text or "no response body"
    try:
        payload = error.response.json()
    except ValueError:
        pass
    else:
        if isinstance(payload, dict):
            issues = payload.get("issue", [])
            if isinstance(issues, list) and issues and isinstance(issues[0], dict):
                issue = issues[0]
                details = issue.get("details", {})
                detail = str(
                    issue.get("diagnostics")
                    or (details.get("text") if isinstance(details, dict) else None)
                    or detail
                )
    return f"FHIR returned HTTP {error.response.status_code}: {detail}"


def call_api[T](action: Callable[..., T], *args: Any, success: str | None = None) -> T | None:
    """Run an API call, surfacing errors as readable messages; ``None`` on failure."""
    try:
        result = action(*args)
    except httpx.HTTPStatusError as error:
        message = describe_http_error(error)
        remember_dev_error(
            action.__name__,
            message,
            status_code=error.response.status_code,
        )
        st.error(message)
        return None
    except httpx.RequestError as error:
        message = f"Could not reach the API — is it running? ({error})"
        remember_dev_error(action.__name__, message)
        st.error(message)
        return None
    if success:
        st.success(success)
    return result


def turn_label(index: int, turn: dict[str, str]) -> str:
    """A short, human-readable label for a dialogue turn used in pickers."""
    text = turn["text"]
    snippet = text if len(text) <= 50 else f"{text[:50]}…"
    return f"Line {index} · {friendly_speaker(turn['speaker'])}: {snippet}"


def turn_choices(
    turns: list[dict[str, str]],
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Return ``(labels, label→turn_id, turn_id→label)`` for citation pickers."""
    labels: list[str] = []
    label_to_id: dict[str, str] = {}
    id_to_label: dict[str, str] = {}
    for index, turn in enumerate(turns, start=1):
        label = turn_label(index, turn)
        labels.append(label)
        label_to_id[label] = turn["id"]
        id_to_label[turn["id"]] = label
    return labels, label_to_id, id_to_label


def render_citation(citation: dict[str, Any], turns: list[dict[str, str]]) -> None:
    """Render one claim→turn link, resolving the turn id back to its source turn."""
    turn_id = citation["turn_id"]
    match = next(
        ((index, turn) for index, turn in enumerate(turns, start=1) if turn["id"] == turn_id),
        None,
    )
    if match is not None:
        index, turn = match
        source = f"Source line {index} · {friendly_speaker(turn['speaker'])}: {turn['text']}"
    else:
        source = "Source line is unavailable"
    if citation.get("quote"):
        source += f" · “{citation['quote']}”"
    st.caption(source)


def render_icd(icd: dict[str, str] | None) -> None:
    """Render the ICD coding of an Assessment claim as a linked code + name."""
    if icd is None:
        st.caption("Diagnosis code not assigned")
        return
    st.markdown(f"**ICD-10 [{icd['code']}]({icd['classifier_url']})** · {icd['name']}")


def render_claim(claim: dict[str, Any], turns: list[dict[str, str]], *, assessment: bool) -> None:
    """Render a single claim: its text, optional ICD coding, and citations."""
    st.markdown(f"- {claim['text']}")
    if assessment:
        render_icd(claim.get("icd"))
    for citation in claim["citations"]:
        render_citation(citation, turns)


def render_section(
    section_key: str, claims: list[dict[str, Any]], turns: list[dict[str, str]]
) -> None:
    """Render one SOAP section and all of its claims."""
    st.markdown(f"#### {SECTION_TITLES.get(section_key, section_key.title())}")
    if not claims:
        st.caption("Not documented")
        return
    for claim in claims:
        render_claim(claim, turns, assessment=section_key == "assessment")


def render_confidence(confidence: float | None) -> None:
    """Render a note's confidence as a metric, tolerating an unset score."""
    if confidence is None:
        st.metric("AI confidence", "Not available")
        st.caption("Confidence scoring is not available for this model.")
        return
    st.metric("AI confidence", f"{confidence:.0%}")
    if confidence < 0.8:
        st.warning("Lower confidence — review the note carefully before signing.")
    else:
        st.caption("Confidence supports review; it does not replace clinical judgement.")


def render_report(report: dict[str, Any], turns: list[dict[str, str]]) -> None:
    """Render the full report: every note, its confidence and S/O/A/P sections."""
    remember_dev_info("extraction_report", "Latest extracted SOAP report", report)
    st.subheader("Draft clinical note")
    st.caption("Review the generated content before signing. Nothing has been published yet.")
    for position, note in enumerate(report["notes"], start=1):
        with st.container(border=True):
            st.markdown(f"### Clinical note {position}")
            render_confidence(note.get("confidence"))
            sections = note["sections"]
            for section_key in SECTION_TITLES:
                render_section(section_key, sections.get(section_key, []), turns)


def run_extraction(base_url: str, turns_input: list[dict[str, str]], patient_id: str) -> None:
    """Create the dialogue, extract its report, and render it (or an error)."""
    try:
        with st.spinner("Creating dialogue and extracting report…"):
            dialogue_id = create_dialogue(base_url, turns_input)
            turns = get_dialogue(base_url, dialogue_id)["turns"]
            report = extract_report(base_url, dialogue_id, patient_id)
    except httpx.HTTPStatusError as error:
        message = describe_http_error(error)
        remember_dev_error("run_extraction", message, status_code=error.response.status_code)
        st.error(message)
    except httpx.RequestError as error:
        message = f"Could not reach the API at {base_url} — is it running? ({error})"
        remember_dev_error("run_extraction", message)
        st.error(message)
    else:
        st.session_state["extracted_report_id"] = report["id"]
        st.session_state["extracted_dialogue_id"] = dialogue_id
        st.session_state["extracted_patient_id"] = patient_id
        remember_dev_info(
            "source_dialogue",
            "Latest source dialogue",
            {"id": dialogue_id, "turns": turns},
        )
        st.success("Draft note created.")
        render_report(report, turns)
        st.info("Next: open **2 · Review & sign**. This note is already selected for you.")


def icd_inputs(key: str, icd: dict[str, str] | None) -> dict[str, str] | None:
    """Three ICD fields; return the coding only when all three are filled."""
    code = st.text_input(
        "ICD-10 code",
        value=(icd or {}).get("code", ""),
        key=f"{key}-icd-code",
    )
    name = st.text_input(
        "Diagnosis name",
        value=(icd or {}).get("name", ""),
        key=f"{key}-icd-name",
    )
    url = st.text_input(
        "Coding reference",
        value=(icd or {}).get("classifier_url", ""),
        key=f"{key}-icd-url",
        help=(
            "Usually filled automatically. Keep the existing reference when the code is unchanged."
        ),
    )
    if code.strip() and name.strip() and url.strip():
        return {"code": code.strip(), "name": name.strip(), "classifier_url": url.strip()}
    return None


def claim_input_row(
    section_key: str,
    key: str,
    labels: list[str],
    label_to_id: dict[str, str],
    id_to_label: dict[str, str],
    *,
    claim: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Render one claim's inputs; return ``(payload_or_None, is_valid)``.

    An empty text means "omit this claim" (valid). A non-empty claim that cites
    no turn is invalid — every claim must be grounded in the source dialogue.
    """
    text = st.text_input(
        "Clinical statement",
        value=(claim or {}).get("text", ""),
        key=f"{key}-text",
    )
    cited_ids = [citation["turn_id"] for citation in (claim or {}).get("citations", [])]
    default = [id_to_label[turn_id] for turn_id in cited_ids if turn_id in id_to_label]
    chosen = st.multiselect(
        "Supported by conversation lines",
        options=labels,
        default=default,
        key=f"{key}-cites",
    )
    icd = icd_inputs(key, (claim or {}).get("icd")) if section_key == "assessment" else None
    if not text.strip():
        return None, True
    if not chosen:
        return None, False
    payload: dict[str, Any] = {
        "text": text.strip(),
        "citations": [{"turn_id": label_to_id[label]} for label in chosen],
    }
    if section_key == "assessment" and icd is not None:
        payload["icd"] = icd
    return payload, True


def collect_note_sections(
    note: dict[str, Any] | None,
    key_prefix: str,
    labels: list[str],
    label_to_id: dict[str, str],
    id_to_label: dict[str, str],
) -> tuple[dict[str, list[dict[str, Any]]], bool]:
    """Render an editable claim row per section (one blank row when adding)."""
    sections: dict[str, list[dict[str, Any]]] = {}
    valid = True
    for section_key in SECTION_TITLES:
        st.markdown(f"**{SECTION_TITLES[section_key]}**")
        existing = (note or {}).get("sections", {}).get(section_key, []) or [None]
        claims: list[dict[str, Any]] = []
        for index, claim in enumerate(existing):
            key = f"{key_prefix}-{section_key}-{index}"
            payload, ok = claim_input_row(
                section_key, key, labels, label_to_id, id_to_label, claim=claim
            )
            valid = valid and ok
            if payload is not None:
                claims.append(payload)
        sections[section_key] = claims
    return sections, valid


def render_note_editor(base_url: str, ctx: dict[str, Any], note: dict[str, Any]) -> None:
    """An expander form to replace a note's sections, citations and ICD."""
    labels, label_to_id, id_to_label = turn_choices(ctx["turns"])
    with st.expander("Edit note manually"):
        st.caption(
            "Update the clinical statements below. Each statement must be supported "
            "by at least one line from the conversation."
        )
        with st.form(f"edit-{note['id']}"):
            sections, valid = collect_note_sections(
                note, f"edit-{note['id']}", labels, label_to_id, id_to_label
            )
            submitted = st.form_submit_button("Save note", type="primary")
        if submitted:
            if not valid:
                st.warning("Choose a conversation line for every clinical statement.")
            elif call_api(
                update_note,
                base_url,
                ctx["report_id"],
                note["id"],
                sections,
                success="Note updated.",
            ):
                st.rerun()
        if st.button("Delete this note", key=f"delete-{note['id']}") and call_api(
            delete_note,
            base_url,
            ctx["report_id"],
            note["id"],
            success="Note deleted.",
        ):
            st.rerun()


def render_add_note_form(base_url: str, ctx: dict[str, Any]) -> None:
    """An expander form to add a doctor-authored note (``source_note_id: null``)."""
    labels, label_to_id, id_to_label = turn_choices(ctx["turns"])
    with st.expander("Add another clinical note"):
        st.caption(
            "Use this when the visit needs a separate note. Each statement must be "
            "supported by the conversation."
        )
        with st.form("add-note"):
            sections, valid = collect_note_sections(None, "add", labels, label_to_id, id_to_label)
            submitted = st.form_submit_button("Add clinical note")
        if submitted:
            if not any(sections.values()):
                st.warning("Enter at least one clinical statement.")
            elif not valid:
                st.warning("Choose a conversation line for every clinical statement.")
            elif call_api(
                add_note,
                base_url,
                ctx["report_id"],
                sections,
                success="Clinical note added.",
            ):
                st.rerun()


def render_corrected_note(
    base_url: str, ctx: dict[str, Any], note: dict[str, Any], position: int, *, editable: bool
) -> None:
    """Render one corrected note: origin, sections, and (in draft) its edit tools."""
    origin = "Generated draft" if note["source_note_id"] else "Added by clinician"
    with st.container(border=True):
        st.markdown(f"### Clinical note {position}")
        st.caption(origin)
        for section_key in SECTION_TITLES:
            render_section(section_key, note["sections"].get(section_key, []), ctx["turns"])
        if not editable:
            return
        if ctx["turns"]:
            render_note_editor(base_url, ctx, note)
        else:
            st.caption("The source conversation is required before this note can be edited.")


def render_correction_header(correction: dict[str, Any]) -> None:
    """Show the correction lifecycle state, verification stamp and lock semantics."""
    status = correction["status"]
    label = CORRECTION_STATUS_LABELS.get(status, "Status unavailable")
    progress = CORRECTION_STATUS_PROGRESS.get(status, 0.0)
    with st.container(border=True):
        st.subheader("Clinical note review")
        st.progress(progress, text=label)
        st.caption(f"{len(correction['notes'])} clinical note(s)")
        if status in QUALITY_VISIBLE_STATES:
            clinician = correction.get("verified_by") or "Unknown clinician"
            signed_at = format_timestamp(correction.get("verified_at"))
            st.success(f"Signed by **{clinician}** · {signed_at}")
        if status == DRAFT:
            st.info("Review the note, make any changes, then sign it when it is accurate.")
        elif status == VERIFIED:
            st.info("The note is signed and locked. Send it to the patient record when ready.")
        elif status == PUBLICATION_PENDING:
            st.warning(
                "The note is safely locked while it is being sent. Delivery retries "
                "automatically if the record system is temporarily unavailable."
            )
        elif status == PUBLISHED:
            st.success("The signed note is now part of the patient record.")
        else:
            st.error("This note has an unknown status. Contact support before continuing.")


def render_doctor_change_summary(
    base_url: str, ctx: dict[str, Any], correction: dict[str, Any]
) -> dict[str, Any] | None:
    """Doctor side of the comparison: the online-quality headline, or why it is unavailable."""
    if correction["status"] not in QUALITY_VISIBLE_STATES:
        st.caption("A change summary will be available after the note is signed.")
        return None
    dialogue_id = ctx.get("dialogue_id")
    if not dialogue_id:
        st.warning("The source conversation is unavailable, so changes cannot be summarized.")
        return None
    quality = call_api(get_quality, base_url, dialogue_id)
    if quality is None:
        return None
    remember_dev_info("doctor_quality", "Latest doctor quality response", quality)
    added, removed, changed, diagnoses = st.columns(4)
    added.metric("Added notes", quality["notes_added"])
    removed.metric("Removed notes", quality["notes_removed"])
    changed.metric("Text edits", quality["changed_characters"])
    diagnoses.metric("Diagnosis edits", quality["diagnosis_changes"])
    return quality


def render_agent_change_summary(metric: dict[str, Any] | None) -> None:
    """Agent side of the comparison: the LLM-editor acceptance headline."""
    if metric is None:
        st.caption("AI suggestion history is unavailable.")
        return
    accepted, rejected, pending, rate_col = st.columns(4)
    accepted.metric("Applied", metric["accepted"])
    rejected.metric("Not applied", metric["rejected"])
    pending.metric("Awaiting review", metric["pending"])
    rate = metric["acceptance_rate"]
    rate_col.metric("Application rate", "Not available" if rate is None else f"{rate:.0%}")


def render_change_comparison(
    base_url: str, ctx: dict[str, Any], correction: dict[str, Any]
) -> None:
    """Show a plain-language clinical change summary and optional AI history."""
    st.divider()
    st.subheader("Review summary")
    render_doctor_change_summary(base_url, ctx, correction)
    metric = call_api(get_editor_metric, base_url, ctx["report_id"])
    if metric is not None:
        remember_dev_info("editor_metric", "Latest editor acceptance metric", metric)
    with st.expander("AI suggestion history"):
        st.caption("Shows how many AI suggestions were applied or left unchanged.")
        render_agent_change_summary(metric)


def render_operation_note(
    ctx: dict[str, Any], note: dict[str, Any] | None, *, show_icd: bool
) -> None:
    """Render one side of an operation's diff: a note's sections, citations, optional ICD."""
    if note is None:
        st.caption("_(none)_")
        return
    sections = note["sections"]
    for section_key in SECTION_TITLES:
        claims = sections.get(section_key, [])
        if not claims:
            continue
        st.markdown(f"**{SECTION_TITLES[section_key]}**")
        for claim in claims:
            st.markdown(f"- {claim['text']}")
            if show_icd and section_key == "assessment":
                render_icd(claim.get("icd"))
            for citation in claim["citations"]:
                render_citation(citation, ctx["turns"])


def render_operation(ctx: dict[str, Any], operation: dict[str, Any]) -> None:
    """Render one operation: its type, target, before/proposed diff and the ICD caveat."""
    st.markdown(f"**{OPERATION_LABELS.get(operation['type'], operation['type'])}**")
    before_col, proposed_col = st.columns(2)
    with before_col:
        st.markdown("**Current note**")
        render_operation_note(ctx, operation["before"], show_icd=True)
    with proposed_col:
        st.markdown("**Suggested version**")
        render_operation_note(ctx, operation["proposed"], show_icd=True)
    st.caption(
        "Existing diagnosis codes are preserved when the diagnosis is unchanged. "
        "A changed diagnosis must be coded and reviewed by a clinician."
    )


def _decide_operation(
    base_url: str, ctx: dict[str, Any], proposal: dict[str, Any], op_id: str, verdict: str, msg: str
) -> None:
    """Send one accept/reject decision and rerun so the correction and metric refresh."""
    if call_api(
        decide_editor_operation,
        base_url,
        ctx["report_id"],
        proposal["id"],
        op_id,
        verdict,
        success=msg,
    ):
        st.rerun()


def render_operation_controls(
    base_url: str, ctx: dict[str, Any], proposal: dict[str, Any], operation: dict[str, Any]
) -> None:
    """Per-operation Accept / Reject buttons wired to the editor endpoints."""
    accept_col, reject_col = st.columns(2)
    op_id = operation["id"]
    with accept_col:
        if st.button("Apply this change", key=f"accept-{op_id}", type="primary"):
            _decide_operation(base_url, ctx, proposal, op_id, "accept", "Change applied.")
    with reject_col:
        if st.button("Keep current note", key=f"reject-{op_id}"):
            _decide_operation(
                base_url,
                ctx,
                proposal,
                op_id,
                "reject",
                "Current note kept.",
            )


def render_pending_operations(
    base_url: str,
    ctx: dict[str, Any],
    proposal: dict[str, Any],
    pending: list[dict[str, Any]],
    *,
    decidable: bool,
) -> None:
    """The prominent, distinct section of operations still awaiting a doctor decision."""
    st.markdown("### Changes to review")
    if not pending:
        st.success("Every suggested change has been reviewed.")
        return
    st.warning(
        f"{len(pending)} suggested change(s) need your decision before the note can be signed."
    )
    for operation in pending:
        with st.container(border=True):
            render_operation(ctx, operation)
            if decidable:
                render_operation_controls(base_url, ctx, proposal, operation)


def render_decided_operations(ctx: dict[str, Any], decided: list[dict[str, Any]]) -> None:
    """Operations the doctor has already accepted or rejected, kept out of the pending area."""
    if not decided:
        return
    st.markdown("### Reviewed changes")
    for operation in decided:
        label = OPERATION_LABELS.get(operation["type"], operation["type"])
        decision = "Applied" if operation["decision"] == "accepted" else "Not applied"
        with st.expander(f"{label} · {decision}"):
            render_operation(ctx, operation)


def render_status_badge(status: str) -> None:
    """Render the proposal's overall outcome (pending / accepted / rejected / mixed)."""
    level, message = PROPOSAL_STATUS_STYLES.get(status, ("write", status))
    getattr(st, level)(message)


def render_proposal(
    base_url: str, ctx: dict[str, Any], correction: dict[str, Any], proposal: dict[str, Any]
) -> None:
    """Render one proposal: its request, overall status and per-operation review."""
    remember_dev_info("editor_proposal", "Latest LLM editor proposal", proposal)
    st.markdown(f"**Your request:** {proposal['user_request']}")
    render_status_badge(proposal["status"])
    operations = proposal["operations"]
    pending = [op for op in operations if op["decision"] == "pending"]
    decided = [op for op in operations if op["decision"] != "pending"]
    decidable = correction["status"] == "draft"
    render_pending_operations(base_url, ctx, proposal, pending, decidable=decidable)
    render_decided_operations(ctx, decided)


def render_propose_form(base_url: str, ctx: dict[str, Any], *, active: bool) -> None:
    """Capture a user request and ask the agent for a proposal (blocked while one is pending)."""
    st.write(
        "Describe the clinical change in plain language. The current note stays "
        "unchanged until you review and apply the suggestion."
    )
    with st.form("propose-edit"):
        user_request = st.text_area(
            "What would you like to change?",
            placeholder=(
                "For example: In clinical note 1, add “Spend more time in fresh air” to the Plan."
            ),
        )
        patient_id = st.text_input(
            "Patient ID for safety checks (optional)",
            value="",
            help="Linking the patient lets the assistant check known allergies and other context.",
        )
        submitted = st.form_submit_button(
            "Suggest changes",
            type="primary",
            disabled=active,
        )
    if active:
        st.caption("Review the waiting suggestion before requesting another one.")
    if submitted:
        if not user_request.strip():
            st.warning("Describe the clinical change you want to make.")
        elif call_api(
            create_editor_proposal,
            base_url,
            ctx["report_id"],
            user_request.strip(),
            patient_id.strip(),
            success="Suggested change is ready for review.",
        ):
            st.rerun()


def render_editor_panel(
    base_url: str,
    ctx: dict[str, Any],
    correction: dict[str, Any],
    proposal: dict[str, Any] | None,
) -> None:
    """The LLM correction editor: request a proposal, then review each operation."""
    title = (
        "Edit with AI assistance" if correction["status"] == DRAFT else "Previous AI suggestions"
    )
    with st.expander(title, expanded=_has_pending(proposal)):
        if correction["status"] == DRAFT:
            render_propose_form(base_url, ctx, active=_has_pending(proposal))
        elif correction["status"] == VERIFIED:
            st.info("Reopen the note before requesting another AI-assisted edit.")
        else:
            st.info("AI editing is unavailable after the note has been sent.")
        if proposal is None:
            st.caption("No AI suggestions for this note.")
            return
        render_proposal(base_url, ctx, correction, proposal)


def render_verify_controls(base_url: str, ctx: dict[str, Any], *, has_pending: bool) -> None:
    """Draft-only: capture a doctor id and verify — blocked while a proposal has pending ops."""
    st.subheader("Sign this note")
    st.caption(
        "Signing confirms that you reviewed the clinical content. The note is locked "
        "after signing, but it can still be reopened before it is sent."
    )
    if has_pending:
        st.warning("Review every waiting AI suggestion before signing.")
    doctor_id = st.text_input("Clinician ID", key="verify-doctor")
    if st.button("Sign note", type="primary", disabled=has_pending):
        if not doctor_id.strip():
            st.warning("Enter your clinician ID before signing.")
        elif call_api(
            verify_correction,
            base_url,
            ctx["report_id"],
            doctor_id.strip(),
            success="Note signed.",
        ):
            st.rerun()


def render_verified_controls(base_url: str, ctx: dict[str, Any]) -> None:
    """Verified-only: allow reopening until publication is requested."""
    st.caption("Need to make another change? Reopen the note before sending it.")
    if st.button("Reopen note for editing") and call_api(
        reopen_correction,
        base_url,
        ctx["report_id"],
        success="Note reopened for editing.",
    ):
        st.rerun()


def render_publication_request(base_url: str, ctx: dict[str, Any]) -> None:
    """Verified-only form for accepting the immutable correction for publication."""
    st.subheader("Send to the patient record")
    st.warning(
        "After sending, this signed note cannot be reopened. Confirm that the patient "
        "and visit are correct."
    )
    with st.form("request-publication"):
        with st.expander("Patient and visit details", expanded=False):
            st.caption("These links are normally filled automatically from the current visit.")
            patient_ref = st.text_input("Patient record", value=DEFAULT_PATIENT_REF)
            encounter_ref = st.text_input("Visit record", value=DEFAULT_ENCOUNTER_REF)
            author_ref = st.text_input("Signing clinician", value=DEFAULT_AUTHOR_REF)
        submitted = st.form_submit_button("Send to patient record", type="primary")
    if submitted and call_api(
        request_fhir_publication,
        base_url,
        ctx["report_id"],
        patient_ref.strip(),
        encounter_ref.strip(),
        author_ref.strip(),
        success="The note is being sent to the patient record.",
    ):
        st.rerun()


def render_pending_publication(publication: dict[str, Any]) -> None:
    """Show durable retry state for a publication that has not reached HAPI yet."""
    st.warning(
        "Sending is still in progress. You can leave this page; the system retries automatically."
    )
    attempts, retry = st.columns(2)
    attempts.metric("Send attempts", publication["attempts"])
    retry.metric(
        "Next automatic retry",
        format_timestamp(publication.get("next_attempt_at"))
        if publication.get("next_attempt_at")
        else "Preparing",
    )
    if publication.get("last_error"):
        st.warning("The patient record system could not be reached on the last attempt.")
        st.caption(f"Details: {publication['last_error']}")
    else:
        st.caption("No delivery problem has been reported.")
    if st.button("Check sending status"):
        st.rerun()


def render_delivered_publication(publication: dict[str, Any]) -> None:
    """Show the delivered FHIR Bundle identity and delivery timestamp."""
    st.success("Saved to the patient record.")
    st.markdown(f"**Saved:** {format_timestamp(publication.get('delivered_at'))}")
    with st.expander("Record details"):
        st.markdown(f"**Document reference:** `{publication['remote_reference']}`")
        st.markdown(f"**Document version:** `{publication['remote_version']}`")
        st.metric("Send attempts", publication["attempts"])


def render_publication_status(base_url: str, ctx: dict[str, Any], status: str) -> None:
    """Pending/published publication details from the durable status endpoint."""
    st.subheader("Patient record")
    publication = call_api(get_fhir_publication, base_url, ctx["report_id"])
    if publication is None:
        return
    remember_dev_info("publication", "Latest FHIR publication response", publication)
    if status == PUBLICATION_PENDING:
        render_pending_publication(publication)
    else:
        render_delivered_publication(publication)


def render_publication_panel(
    base_url: str, ctx: dict[str, Any], correction: dict[str, Any]
) -> None:
    """Render publication actions or delivery state according to correction state."""
    status = correction["status"]
    if status == VERIFIED:
        render_publication_request(base_url, ctx)
    elif status in {PUBLICATION_PENDING, PUBLISHED}:
        render_publication_status(base_url, ctx, status)


def _has_pending(proposal: dict[str, Any] | None) -> bool:
    """True when the current proposal still holds undecided operations."""
    return proposal is not None and proposal["status"] == "pending"


def render_correction(base_url: str, ctx: dict[str, Any], correction: dict[str, Any]) -> None:
    """Render the whole correction and wire every workflow action to the API."""
    scope_dev_info_to_report(ctx["report_id"])
    remember_dev_info("correction_context", "Current correction context", ctx)
    remember_dev_info("correction", "Current correction", correction)
    status = correction["status"]
    editable = status == DRAFT
    render_correction_header(correction)
    proposal = load_editor_proposal(base_url, ctx["report_id"])
    if status in {PUBLICATION_PENDING, PUBLISHED}:
        render_publication_panel(base_url, ctx, correction)
    st.divider()
    st.subheader("Clinical content")
    for position, note in enumerate(correction["notes"], start=1):
        render_corrected_note(base_url, ctx, note, position, editable=editable)
    if status == DRAFT:
        st.divider()
        render_editor_panel(base_url, ctx, correction, proposal)
        if ctx["turns"]:
            render_add_note_form(base_url, ctx)
        else:
            st.info("The source conversation is required before another note can be added.")
        st.divider()
        render_verify_controls(base_url, ctx, has_pending=_has_pending(proposal))
    elif status == VERIFIED:
        st.divider()
        render_publication_panel(base_url, ctx, correction)
        render_verified_controls(base_url, ctx)
    render_change_comparison(base_url, ctx, correction)


def fhir_resource_label(resource: dict[str, Any]) -> str:
    """Return a compact label for a FHIR resource picker."""
    resource_type = str(resource.get("resourceType") or "Resource")
    resource_id = str(resource.get("id") or "unknown")
    type_label = fhir_resource_type_label(resource_type).removesuffix("s")
    label = f"{type_label} · {resource_id}"
    if resource_type == "Bundle" and resource.get("timestamp"):
        return f"Clinical document · {format_timestamp(resource['timestamp'])} · {resource_id}"
    if resource_type == "Patient":
        name = _patient_name(resource)
        return f"{label} · {name}" if name else label
    display = _code_display(resource)
    return f"{label} · {display}" if display else label


def render_fhir_resource(resource: dict[str, Any]) -> None:
    """Render a readable FHIR summary and send its raw payload to Dev info."""
    remember_dev_info("fhir_resource", "Latest selected FHIR resource", resource)
    st.markdown(f"### {fhir_resource_label(resource)}")
    st.caption(
        f"Record reference: {resource.get('resourceType', 'Resource')}/{resource.get('id', '')}"
    )
    meta = resource.get("meta", {})
    if isinstance(meta, dict) and meta.get("versionId"):
        st.caption(
            f"Version {meta['versionId']} · last updated "
            f"{format_timestamp(meta.get('lastUpdated'))}"
        )
    if resource.get("resourceType") == "Bundle" and resource.get("type") == "document":
        _render_fhir_document(resource)
    elif resource.get("resourceType") == "Patient":
        st.markdown(f"**Name:** {_patient_name(resource) or 'unknown'}")
        st.markdown(f"**Birth date:** {resource.get('birthDate') or 'unknown'}")
        st.markdown(f"**Gender:** {resource.get('gender') or 'unknown'}")
    else:
        display = _code_display(resource)
        if display:
            st.markdown(f"**Clinical display:** {display}")
        status = resource.get("status") or resource.get("clinicalStatus")
        if isinstance(status, str):
            st.markdown(f"**Status:** {status}")


def _fhir_bundle_resources(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        resource
        for entry in bundle.get("entry", [])
        if isinstance(entry, dict) and isinstance((resource := entry.get("resource")), dict)
    ]


def _render_fhir_document(bundle: dict[str, Any]) -> None:
    resources = _fhir_bundle_resources(bundle)
    composition = next(
        (resource for resource in resources if resource.get("resourceType") == "Composition"),
        None,
    )
    patient = next(
        (resource for resource in resources if resource.get("resourceType") == "Patient"),
        None,
    )
    if composition is not None:
        st.markdown(f"**Document:** {composition.get('title') or 'Untitled Composition'}")
        st.markdown(f"**Clinical date:** {format_timestamp(composition.get('date'))}")
    if patient is not None:
        st.markdown(f"**Patient:** {_patient_name(patient) or patient.get('id', 'unknown')}")
    counts: dict[str, int] = {}
    for resource in resources:
        resource_type = str(resource.get("resourceType") or "Unknown")
        counts[resource_type] = counts.get(resource_type, 0) + 1
    included = ", ".join(
        f"{fhir_resource_type_label(name)} ×{count}" for name, count in sorted(counts.items())
    )
    st.markdown(f"**Record contents:** {included or 'none'}")
    if composition is not None:
        for note in composition.get("section", []):
            if not isinstance(note, dict):
                continue
            for section in note.get("section", []):
                if not isinstance(section, dict):
                    continue
                st.markdown(f"#### {section.get('title') or 'Clinical section'}")
                st.write(_narrative_text(section) or "_(no narrative)_")
    conditions = [resource for resource in resources if resource.get("resourceType") == "Condition"]
    if conditions:
        st.markdown("#### Diagnoses")
        for condition in conditions:
            coding = _first_coding(condition)
            code = coding.get("code") or "uncoded"
            display = coding.get("display") or _code_display(condition) or "Unnamed condition"
            st.markdown(f"**Condition `{code}`:** {display}")
    dialogue = _source_dialogue(resources)
    if dialogue is not None:
        with st.expander("Source conversation"):
            for turn in dialogue.get("turns", []):
                if not isinstance(turn, dict):
                    continue
                speaker = turn.get("speaker")
                text = turn.get("text")
                if isinstance(speaker, str) and isinstance(text, str):
                    st.write(f"{friendly_speaker(speaker)}: {text}")


def _patient_name(patient: dict[str, Any]) -> str | None:
    names = patient.get("name", [])
    if not isinstance(names, list):
        return None
    for name in names:
        if not isinstance(name, dict):
            continue
        if name.get("text"):
            return str(name["text"])
        parts = [*name.get("given", []), name.get("family")]
        rendered = " ".join(str(part) for part in parts if part)
        if rendered:
            return rendered
    return None


def _first_coding(resource: dict[str, Any]) -> dict[str, Any]:
    concept = resource.get("code", {})
    if not isinstance(concept, dict):
        return {}
    codings = concept.get("coding", [])
    if not isinstance(codings, list):
        return {}
    return next((coding for coding in codings if isinstance(coding, dict)), {})


def _code_display(resource: dict[str, Any]) -> str | None:
    concept = resource.get("code", {})
    if not isinstance(concept, dict):
        return None
    if concept.get("text"):
        return str(concept["text"])
    coding = _first_coding(resource)
    return str(coding.get("display")) if coding.get("display") else None


def _concept_display(concept: Any) -> str | None:
    if not isinstance(concept, dict):
        return None
    if concept.get("text"):
        return str(concept["text"])
    codings = concept.get("coding", [])
    if not isinstance(codings, list):
        return None
    for coding in codings:
        if not isinstance(coding, dict):
            continue
        display = coding.get("display") or coding.get("code")
        if display:
            return str(display)
    return None


def _document_bundle_belongs_to_patient(
    bundle: dict[str, Any],
    patient: dict[str, Any],
    patient_ref: str,
) -> bool:
    references: dict[str, dict[str, Any]] = {}
    compositions: list[dict[str, Any]] = []
    for entry in bundle.get("entry", []):
        if not isinstance(entry, dict) or not isinstance(
            resource := entry.get("resource"),
            dict,
        ):
            continue
        full_url = entry.get("fullUrl")
        if isinstance(full_url, str):
            references[full_url] = resource
        resource_type = resource.get("resourceType")
        resource_id = resource.get("id")
        if isinstance(resource_type, str) and isinstance(resource_id, str):
            references[f"{resource_type}/{resource_id}"] = resource
        if resource_type == "Composition":
            compositions.append(resource)
    for composition in compositions:
        subject = composition.get("subject")
        reference = (
            subject.get("reference")
            if isinstance(subject, dict) and isinstance(subject.get("reference"), str)
            else None
        )
        if reference == patient_ref:
            return True
        embedded = references.get(reference or "")
        if (
            isinstance(embedded, dict)
            and embedded.get("resourceType") == "Patient"
            and _same_fhir_patient(embedded, patient)
        ):
            return True
    return False


def _same_fhir_patient(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("id") and left.get("id") == right.get("id"):
        return True
    return bool(_fhir_patient_identifiers(left) & _fhir_patient_identifiers(right))


def _fhir_patient_identifiers(patient: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        (str(identifier.get("system") or ""), str(identifier["value"]))
        for identifier in patient.get("identifier", [])
        if isinstance(identifier, dict) and identifier.get("value")
    }


def _history_resource_display(resource: dict[str, Any]) -> str:
    if resource.get("resourceType") == "Bundle":
        return _history_document_display(resource)
    concept = (
        resource.get("medicationCodeableConcept")
        if resource.get("resourceType") == "MedicationRequest"
        else resource.get("code")
    )
    display = _concept_display(concept) or "Clinical record"
    value = resource.get("valueQuantity")
    if isinstance(value, dict) and value.get("value") is not None:
        unit = value.get("unit") or value.get("code") or ""
        display += f": {value['value']} {unit}".rstrip()
    elif resource.get("valueString"):
        display += f": {resource['valueString']}"
    if resource.get("resourceType") == "AllergyIntolerance":
        reactions = resource.get("reaction", [])
        manifestations = [
            manifestation
            for reaction in reactions
            if isinstance(reaction, dict)
            for manifestation in reaction.get("manifestation", [])
        ]
        reaction_display = next(
            (
                rendered
                for manifestation in manifestations
                if (rendered := _concept_display(manifestation))
            ),
            None,
        )
        if reaction_display:
            display += f" · reaction: {reaction_display}"
    return display


def _history_document_display(bundle: dict[str, Any]) -> str:
    composition = next(
        (
            resource
            for entry in bundle.get("entry", [])
            if isinstance(entry, dict)
            and isinstance((resource := entry.get("resource")), dict)
            and resource.get("resourceType") == "Composition"
        ),
        {},
    )
    title = str(composition.get("title") or "Clinical document")
    snippets: list[str] = []
    pending = list(composition.get("section", []))
    while pending:
        section = pending.pop(0)
        if not isinstance(section, dict):
            continue
        pending.extend(nested for nested in section.get("section", []) if isinstance(nested, dict))
        if narrative := _narrative_text(section):
            snippets.append(narrative)
    return f"{title} · {' | '.join(snippets)}" if snippets else title


def _history_resource_date(resource: dict[str, Any]) -> str | None:
    if resource.get("resourceType") == "Bundle":
        composition = next(
            (
                entry.get("resource")
                for entry in resource.get("entry", [])
                if isinstance(entry, dict)
                and isinstance(entry.get("resource"), dict)
                and entry["resource"].get("resourceType") == "Composition"
            ),
            {},
        )
        value = composition.get("date") or resource.get("timestamp")
        return format_timestamp(value) if isinstance(value, str) and value else None
    for key in (
        "effectiveDateTime",
        "onsetDateTime",
        "recordedDate",
        "authoredOn",
        "issued",
    ):
        value = resource.get(key)
        if isinstance(value, str) and value:
            return format_timestamp(value)
    return None


def _history_resource_status(resource: dict[str, Any]) -> str | None:
    if resource.get("resourceType") == "Bundle":
        composition = next(
            (
                entry.get("resource")
                for entry in resource.get("entry", [])
                if isinstance(entry, dict)
                and isinstance(entry.get("resource"), dict)
                and entry["resource"].get("resourceType") == "Composition"
            ),
            {},
        )
        status = composition.get("status")
        return str(status).replace("-", " ") if status else None
    status = resource.get("status")
    if isinstance(status, str) and status:
        return status.replace("-", " ")
    clinical_status = resource.get("clinicalStatus")
    if isinstance(clinical_status, dict):
        return _concept_display(clinical_status)
    return None


def render_patient_history(history: dict[str, Any]) -> None:
    """Render patient demographics and all available clinical-history groups."""
    patient = history["patient"]
    name = _patient_name(patient) or "Patient"
    st.markdown(f"**{name}**")
    demographics = [
        value
        for value in (
            patient.get("birthDate"),
            str(patient.get("gender")).title() if patient.get("gender") else None,
        )
        if value
    ]
    if demographics:
        st.caption(" · ".join(demographics))
    has_history = False
    for key, label in PATIENT_HISTORY_SECTIONS:
        resources = history.get(key, [])
        if not resources:
            continue
        has_history = True
        st.markdown(f"#### {label}")
        for resource in resources:
            details = [
                detail
                for detail in (
                    _history_resource_status(resource),
                    _history_resource_date(resource),
                )
                if detail
            ]
            suffix = f" · {' · '.join(details)}" if details else ""
            st.markdown(f"- **{_history_resource_display(resource)}**{suffix}")
    if not has_history:
        st.info(NO_PATIENT_INFO_MESSAGE)


def render_patient_history_panel(
    base_url: str,
    patient_id: str,
    *,
    key_prefix: str,
) -> None:
    """Load and render FHIR history once per patient/base URL selection."""
    st.subheader("Patient history")
    normalized_id = patient_id.strip()
    if not normalized_id:
        st.info(NO_PATIENT_INFO_MESSAGE)
        return
    query = {"base_url": base_url.rstrip("/"), "patient_id": normalized_id}
    cached = st.session_state.get(PATIENT_HISTORY_STATE_KEY)
    if not isinstance(cached, dict) or cached.get("query") != query:
        try:
            with st.spinner("Loading patient history…"):
                history = load_fhir_patient_history(base_url, normalized_id)
        except httpx.HTTPStatusError as error:
            message = describe_fhir_http_error(error)
            remember_dev_error("patient_history", message, status_code=error.response.status_code)
            cached = {"query": query, "history": None, "error": message}
        except httpx.RequestError as error:
            message = f"Could not reach the FHIR server ({error})"
            remember_dev_error("patient_history", message)
            cached = {"query": query, "history": None, "error": message}
        except FhirResponseError as error:
            message = str(error)
            remember_dev_error("patient_history", message)
            cached = {"query": query, "history": None, "error": message}
        else:
            cached = {"query": query, "history": history, "error": None}
        st.session_state[PATIENT_HISTORY_STATE_KEY] = cached
    if cached.get("error"):
        st.warning("Patient history is temporarily unavailable.")
    else:
        history = cached.get("history")
        if not isinstance(history, dict):
            st.info(NO_PATIENT_INFO_MESSAGE)
        else:
            remember_dev_info("patient_history", "Latest FHIR patient history", history)
            render_patient_history(history)
    if st.button("Refresh patient history", key=f"{key_prefix}-refresh-patient-history"):
        st.session_state.pop(PATIENT_HISTORY_STATE_KEY, None)
        st.rerun()


def _narrative_text(section: dict[str, Any]) -> str:
    narrative = section.get("text", {})
    if not isinstance(narrative, dict) or not isinstance(narrative.get("div"), str):
        return ""
    try:
        root = ElementTree.fromstring(narrative["div"])
    except ElementTree.ParseError:
        return narrative["div"]
    return " ".join(text.strip() for text in root.itertext() if text.strip())


def _source_dialogue(resources: list[dict[str, Any]]) -> dict[str, Any] | None:
    documents = [
        resource for resource in resources if resource.get("resourceType") == "DocumentReference"
    ]
    for document in documents:
        for item in document.get("content", []):
            if not isinstance(item, dict):
                continue
            attachment = item.get("attachment", {})
            if (
                not isinstance(attachment, dict)
                or attachment.get("contentType") != "application/json"
                or not isinstance(attachment.get("data"), str)
            ):
                continue
            try:
                encoded = attachment["data"].encode("ascii")
                decoded = base64.b64decode(encoded, validate=True)
                if len(decoded) > FHIR_ATTACHMENT_MAX_BYTES:
                    continue
                payload = json.loads(decoded)
            except (UnicodeEncodeError, UnicodeDecodeError, binascii.Error, json.JSONDecodeError):
                continue
            if isinstance(payload, dict) and isinstance(payload.get("turns"), list):
                return payload
    return None


def _is_fhir_soap_note(section: dict[str, Any]) -> bool:
    code = section.get("code", {})
    if isinstance(code, dict) and str(code.get("text") or "").casefold() == "soap note":
        return True
    subsections = section.get("section", [])
    if not isinstance(subsections, list):
        return False
    titles = {
        str(subsection.get("title") or "").strip().casefold()
        for subsection in subsections
        if isinstance(subsection, dict)
    }
    return bool(titles & {"subjective", "objective", "assessment", "plan"})


def fhir_soap_note_options(bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand FHIR document Bundles into individual selectable SOAP notes."""
    options: list[dict[str, Any]] = []
    for bundle in bundles:
        if bundle.get("resourceType") != "Bundle" or bundle.get("type") != "document":
            continue
        resources = _fhir_bundle_resources(bundle)
        composition = next(
            (resource for resource in resources if resource.get("resourceType") == "Composition"),
            None,
        )
        if composition is None:
            continue
        patient = next(
            (resource for resource in resources if resource.get("resourceType") == "Patient"),
            None,
        )
        sections = composition.get("section", [])
        if not isinstance(sections, list):
            continue
        for position, note in enumerate(sections, start=1):
            if not isinstance(note, dict) or not _is_fhir_soap_note(note):
                continue
            options.append(
                {
                    "bundle": bundle,
                    "composition": composition,
                    "patient": patient,
                    "note": note,
                    "note_index": position,
                }
            )
    return sorted(
        options,
        key=lambda option: (
            str(option["composition"].get("date") or option["bundle"].get("timestamp") or ""),
            -int(option["note_index"]),
        ),
        reverse=True,
    )


def fhir_soap_note_label(option: dict[str, Any]) -> str:
    note = option["note"]
    composition = option["composition"]
    bundle = option["bundle"]
    patient = option.get("patient")
    title = str(note.get("title") or f"SOAP Note {option['note_index']}")
    parts = [title]
    if isinstance(patient, dict):
        parts.append(_patient_name(patient) or str(patient.get("id") or "Unknown patient"))
    date = composition.get("date") or bundle.get("timestamp")
    if isinstance(date, str) and date:
        parts.append(format_timestamp(date))
    return " · ".join(parts)


def _fhir_bundle_reference_index(bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    references: dict[str, dict[str, Any]] = {}
    for entry in bundle.get("entry", []):
        if not isinstance(entry, dict):
            continue
        resource = entry.get("resource")
        if not isinstance(resource, dict):
            continue
        full_url = entry.get("fullUrl")
        if isinstance(full_url, str):
            references[full_url] = resource
        resource_type = resource.get("resourceType")
        resource_id = resource.get("id")
        if isinstance(resource_type, str) and isinstance(resource_id, str):
            references[f"{resource_type}/{resource_id}"] = resource
    return references


def _fhir_soap_note_conditions(option: dict[str, Any]) -> list[dict[str, Any]]:
    references = _fhir_bundle_reference_index(option["bundle"])
    conditions: list[dict[str, Any]] = []
    seen: set[str] = set()
    subsections = option["note"].get("section", [])
    if not isinstance(subsections, list):
        return conditions
    for subsection in subsections:
        if not isinstance(subsection, dict):
            continue
        title = str(subsection.get("title") or "").strip().casefold()
        if title != "assessment":
            continue
        entries = subsection.get("entry", [])
        if not isinstance(entries, list):
            continue
        for item in entries:
            reference = item.get("reference") if isinstance(item, dict) else None
            condition = references.get(reference) if isinstance(reference, str) else None
            if not isinstance(condition, dict) or condition.get("resourceType") != "Condition":
                continue
            identity = str(condition.get("id") or reference)
            if identity not in seen:
                conditions.append(condition)
                seen.add(identity)
    return conditions


def render_fhir_soap_note(option: dict[str, Any]) -> None:
    bundle = option["bundle"]
    composition = option["composition"]
    patient = option.get("patient")
    note = option["note"]
    remember_dev_info(
        "fhir_soap_note",
        "Selected FHIR SOAP note",
        {"bundle": bundle, "composition": composition, "note": note},
    )
    title = note.get("title") or f"SOAP Note {option['note_index']}"
    st.markdown(f"### {title}")
    st.caption(
        f"FHIR reference: Bundle/{bundle.get('id', '')} · Composition/{composition.get('id', '')}"
    )
    st.markdown(f"**Document:** {composition.get('title') or 'Untitled Composition'}")
    st.markdown(f"**Clinical date:** {format_timestamp(composition.get('date'))}")
    if isinstance(patient, dict):
        st.markdown(f"**Patient:** {_patient_name(patient) or patient.get('id', 'unknown')}")
    subsections = note.get("section", [])
    if not isinstance(subsections, list) or not subsections:
        st.info("This SOAP note has no clinical sections.")
    else:
        for subsection in subsections:
            if not isinstance(subsection, dict):
                continue
            st.markdown(f"#### {subsection.get('title') or 'Clinical section'}")
            st.write(_narrative_text(subsection) or "No content recorded.")
    conditions = _fhir_soap_note_conditions(option)
    if conditions:
        st.markdown("#### Diagnosis coding")
        for condition in conditions:
            coding = _first_coding(condition)
            code = coding.get("code") or "uncoded"
            display = coding.get("display") or _code_display(condition) or "Unnamed condition"
            st.markdown(f"**`{code}`** · {display}")
    dialogue = _source_dialogue(_fhir_bundle_resources(bundle))
    if dialogue is not None:
        with st.expander("Source conversation"):
            for turn in dialogue.get("turns", []):
                if not isinstance(turn, dict):
                    continue
                speaker = turn.get("speaker")
                text = turn.get("text")
                if isinstance(speaker, str) and isinstance(text, str):
                    st.write(f"{friendly_speaker(speaker)}: {text}")


def render_fhir_soap_tab(base_url: str) -> None:
    """List and render individual SOAP notes from read-only FHIR documents."""
    st.subheader("FHIR SOAP notes")
    st.write("Choose a published SOAP note from the configured FHIR server.")
    st.caption("This page is read-only. Loading or viewing a note never changes FHIR.")
    if st.button("Load SOAP notes", type="primary"):
        st.session_state.pop("fhir_soap_notes", None)
        st.session_state.pop("fhir_soap_loaded_base_url", None)
        try:
            bundles = search_fhir_resources(base_url, "Bundle")
            notes = fhir_soap_note_options(bundles)
        except httpx.HTTPStatusError as error:
            message = describe_fhir_http_error(error)
            remember_dev_error(
                "fhir_soap_browser",
                message,
                status_code=error.response.status_code,
            )
            st.error(message)
        except httpx.RequestError as error:
            message = f"Could not reach the FHIR server ({error})"
            remember_dev_error("fhir_soap_browser", message)
            st.error(message)
        except FhirResponseError as error:
            message = str(error)
            remember_dev_error("fhir_soap_browser", message)
            st.error(message)
        else:
            st.session_state["fhir_soap_notes"] = notes
            st.session_state["fhir_soap_loaded_base_url"] = base_url
    notes = (
        st.session_state.get("fhir_soap_notes")
        if st.session_state.get("fhir_soap_loaded_base_url") == base_url
        else None
    )
    if notes is None:
        st.info("Select **Load SOAP notes** to read published notes from FHIR.")
        return
    st.caption(f"{len(notes)} SOAP note(s) found.")
    if not notes:
        st.info("No SOAP notes found in FHIR.")
        return
    selected_index = st.selectbox(
        "SOAP note",
        options=list(range(len(notes))),
        format_func=lambda index: fhir_soap_note_label(notes[index]),
    )
    render_fhir_soap_note(notes[selected_index])


def render_fhir_tab(base_url: str) -> None:
    """Browse the configured FHIR server without issuing writes."""
    st.subheader("Patient records")
    st.write("Look up clinical documents, diagnoses, allergies, prescriptions, and visit details.")
    st.caption("This page is read-only. Records cannot be changed here.")
    resource_type = st.selectbox(
        "Record type",
        options=FHIR_RESOURCE_TYPES,
        format_func=fhir_resource_type_label,
    )
    resource_id = st.text_input(
        "Record ID (optional)",
        placeholder="Leave empty to show the latest records",
        help=(
            "You can enter an ID such as bundle-123 or a full reference such as Bundle/bundle-123."
        ),
    )
    query = {
        "base_url": base_url,
        "resource_type": resource_type,
        "resource_id": resource_id.strip(),
    }
    if st.button("Search patient records", type="primary"):
        st.session_state.pop("fhir_records", None)
        st.session_state.pop("fhir_loaded_query", None)
        try:
            if resource_id.strip():
                reference = resource_id.strip()
                if "/" not in reference:
                    reference = f"{resource_type}/{reference}"
                elif not reference.startswith(f"{resource_type}/"):
                    raise FhirResponseError(
                        "The record ID does not match the selected record type."
                    )
                records = [
                    get_fhir_resource(
                        base_url,
                        reference,
                    )
                ]
            else:
                records = search_fhir_resources(base_url, resource_type)
        except httpx.HTTPStatusError as error:
            message = describe_fhir_http_error(error)
            remember_dev_error(
                "fhir_browser",
                message,
                status_code=error.response.status_code,
            )
            st.error(message)
        except httpx.RequestError as error:
            message = f"Could not reach the FHIR server ({error})"
            remember_dev_error("fhir_browser", message)
            st.error(message)
        except FhirResponseError as error:
            message = str(error)
            remember_dev_error("fhir_browser", message)
            st.error(message)
        else:
            st.session_state["fhir_records"] = records
            st.session_state["fhir_loaded_query"] = query
    records = (
        st.session_state.get("fhir_records")
        if st.session_state.get("fhir_loaded_query") == query
        else None
    )
    if records is None:
        record_label = fhir_resource_type_label(resource_type).lower()
        st.info(f"Select **Search patient records** to load {record_label}.")
        return
    st.caption(f"{len(records)} record(s) found.")
    if not records:
        st.info(f"No {fhir_resource_type_label(resource_type).lower()} found.")
        return
    selected = st.selectbox(
        "Select a record",
        options=records,
        format_func=fhir_resource_label,
    )
    render_fhir_resource(selected)


def load_correction_context(base_url: str, report_id: str, dialogue_id: str) -> None:
    """Fetch the source dialogue turns and open the correction; store the context."""
    turns: list[dict[str, str]] = []
    if dialogue_id:
        dialogue = call_api(get_dialogue, base_url, dialogue_id)
        if dialogue is None:
            return
        turns = dialogue["turns"]
    if call_api(start_correction, base_url, report_id, success="Clinical note opened.") is None:
        return
    st.session_state["corr_ctx"] = {
        "report_id": report_id,
        "dialogue_id": dialogue_id,
        "turns": turns,
    }


def report_option_label(summary: dict[str, str]) -> str:
    """A readable one-line label for a report in the newest-first picker."""
    return f"Visit note · {format_timestamp(summary['created_at'])}"


def default_report_index(summaries: list[dict[str, str]]) -> int:
    """Preselect the just-extracted report if it is listed, else the newest."""
    extracted = st.session_state.get("extracted_report_id")
    for index, summary in enumerate(summaries):
        if summary["report_id"] == extracted:
            return index
    return 0


def render_report_picker(base_url: str) -> None:
    """List reports newest-first and open the chosen one's correction."""
    summaries = call_api(list_reports, base_url)
    if summaries is None:
        return
    if not summaries:
        st.info("No clinical notes yet. Create one in **1 · Create note** first.")
        return
    summary = st.selectbox(
        "Clinical note",
        options=summaries,
        index=default_report_index(summaries),
        format_func=report_option_label,
    )
    if st.button("Review selected note", type="primary"):
        load_correction_context(base_url, summary["report_id"], summary["dialogue_id"])


def render_manual_load(base_url: str) -> None:
    """Fallback: open a correction by typing its report and dialogue ids."""
    with st.expander("Open a note by technical ID"):
        report_id = st.text_input("Report ID", key="manual-report-id")
        dialogue_id = st.text_input("Source conversation ID", key="manual-dialogue-id")
        if st.button("Open note", key="manual-load"):
            if not report_id.strip():
                st.warning("Enter a report ID.")
            else:
                load_correction_context(base_url, report_id.strip(), dialogue_id.strip())


def render_dialogue(turns: list[dict[str, str]]) -> None:
    """Show the source dialogue in speaking order so citations are readable."""
    with st.expander("Source conversation", expanded=False):
        if not turns:
            st.caption("No conversation is available.")
            return
        for index, turn in enumerate(turns, start=1):
            speaker = friendly_speaker(turn["speaker"])
            st.markdown(f"**{speaker} · line {index}:** {turn['text']}")


def render_correction_tab(base_url: str, fhir_base_url: str) -> None:
    """The correction-workflow tab: pick a report, then drive its lifecycle."""
    st.subheader("Review and sign")
    st.write("Select a generated note, confirm the clinical content, and sign it when accurate.")
    render_report_picker(base_url)

    ctx = st.session_state.get("corr_ctx")
    if not ctx:
        st.info("Select a clinical note above to begin the review.")
        return
    correction = call_api(get_correction, base_url, ctx["report_id"])
    if correction is None:
        return
    patient_id = ""
    if ctx["report_id"] == st.session_state.get("extracted_report_id"):
        patient_id = str(st.session_state.get("extracted_patient_id") or "")
    render_patient_history_panel(
        fhir_base_url,
        patient_id,
        key_prefix="review",
    )
    render_dialogue(ctx["turns"])
    render_correction(base_url, ctx, correction)


def render_extraction_tab(base_url: str, fhir_base_url: str) -> None:
    """The extraction tab (T16): paste a dialogue and extract its SOAP report."""
    st.subheader("Create a note from a visit")
    st.write(
        "Paste the conversation using one line per speaker. MedCoPilot will prepare "
        "a structured SOAP note for your review."
    )
    patient_id = st.text_input(
        "Patient ID (optional)",
        value="",
        key="visit-patient-id",
        help=(
            "Use a FHIR Patient reference, resource ID, or patient identifier. "
            "The patient history is read from FHIR."
        ),
    )
    render_patient_history_panel(
        fhir_base_url,
        patient_id,
        key_prefix="create",
    )
    st.markdown("### Visit conversation")
    with st.form("create-draft-note"):
        dialogue_text = st.text_area(
            "Visit conversation",
            value=EXAMPLE_DIALOGUE,
            height=240,
            help="Use the format “doctor: …” and “patient: …” on separate lines.",
        )
        submitted = st.form_submit_button("Create draft note", type="primary")
    if submitted:
        turns = parse_turns(dialogue_text)
        if not turns:
            st.warning("Enter at least one line in the format “speaker: text”.")
            return
        run_extraction(base_url, turns, patient_id.strip())


def configured_base_urls() -> tuple[str, str]:
    """Return service endpoints configured in the developer tab."""
    base_url = str(st.session_state.get("dev-api-base-url", DEFAULT_API_URL))
    fhir_base_url = str(st.session_state.get("dev-fhir-base-url", DEFAULT_FHIR_URL))
    return base_url.rstrip("/"), fhir_base_url.rstrip("/")


def render_dev_info_tab(base_url: str, fhir_base_url: str) -> None:
    """Render service configuration and every collected technical payload."""
    st.subheader("Support and developer information")
    st.caption(
        "Service settings and raw data are kept here so they do not distract from clinical work."
    )
    with st.expander("Service configuration"):
        st.text_input("API base URL", value=base_url, key="dev-api-base-url")
        st.text_input("FHIR base URL", value=fhir_base_url, key="dev-fhir-base-url")
        st.caption("API default: :8000 · local record server default: :8080/fhir")

    st.markdown("### Diagnostic data")
    snapshots = st.session_state.get(DEV_INFO_STATE_KEY, {})
    if snapshots:
        if st.button("Clear diagnostic data"):
            st.session_state[DEV_INFO_STATE_KEY] = {}
            st.rerun()
        for snapshot in snapshots.values():
            with st.expander(snapshot["label"]):
                st.json(snapshot["payload"])
    else:
        st.info("No diagnostic data has been collected yet.")

    st.markdown("### Troubleshooting")
    render_manual_load(base_url)


def render_workflow_guide() -> None:
    """Explain the three-step clinical flow before the navigation tabs."""
    create, review, records = st.columns(3)
    with create, st.container(border=True):
        st.markdown("**1 · Create**")
        st.caption("Turn the visit conversation into a draft clinical note.")
    with review, st.container(border=True):
        st.markdown("**2 · Review and sign**")
        st.caption("Check the content, make changes, and sign when accurate.")
    with records, st.container(border=True):
        st.markdown("**3 · Patient record**")
        st.caption("Send the signed note and look up saved clinical records.")


def main() -> None:
    """Entry point for clinical workflows, FHIR browsing and developer diagnostics."""
    st.set_page_config(page_title="MedCoPilot", page_icon="🩺", layout="wide")
    st.title("MedCoPilot")
    st.caption("Clinical note assistant · review every AI-generated note before signing")
    render_workflow_guide()

    base_url, fhir_base_url = configured_base_urls()
    extraction_tab, correction_tab, fhir_tab, fhir_soap_tab, dev_info_tab = st.tabs(
        [
            "1 · Create note",
            "2 · Review & sign",
            "3 · Patient records",
            "FHIR SOAP notes",
            "Support",
        ]
    )
    with extraction_tab:
        render_extraction_tab(base_url, fhir_base_url)
    with correction_tab:
        render_correction_tab(base_url, fhir_base_url)
    with fhir_tab:
        render_fhir_tab(fhir_base_url)
    with fhir_soap_tab:
        render_fhir_soap_tab(fhir_base_url)
    with dev_info_tab:
        render_dev_info_tab(base_url, fhir_base_url)


if __name__ == "__main__":
    main()
