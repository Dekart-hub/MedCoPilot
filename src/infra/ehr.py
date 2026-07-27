"""Read-only EHR adapters backing SOAP extraction and editing context."""

from __future__ import annotations

import asyncio
import html
import json
import re
from pathlib import Path
from typing import Any

import httpx
import structlog

from config.settings import Settings
from ehr.client import EhrClient

_LOG = structlog.get_logger(__name__)

BUNDLED_EHR_PATH = Path(__file__).parent / "ehr_patients.json"
_FHIR_ID = re.compile(r"^[A-Za-z0-9.-]{1,64}$")
_FHIR_HEADERS = {"Accept": "application/fhir+json"}
_HISTORY_QUERIES = (
    ("AllergyIntolerance", "patient"),
    ("Condition", "patient"),
    ("MedicationRequest", "subject"),
    ("Observation", "subject"),
)
_SECTION_LABELS = {
    "AllergyIntolerance": "Allergies",
    "Condition": "Conditions",
    "MedicationRequest": "Medications",
    "Observation": "Observations",
}
_MAX_RESOURCES_PER_TYPE = 10
_MAX_DOCUMENTS = 5
_MAX_FIELD_CHARS = 1_500


class MockEhrClient(EhrClient):
    """Serves patient context from an in-memory ``patient_id -> text`` map."""

    def __init__(self, contexts: dict[str, str]) -> None:
        self._contexts = contexts

    @classmethod
    def from_path(cls, path: Path) -> MockEhrClient:
        """Load the ``patient_id -> context`` map from a JSON object file."""
        records: dict[str, str] = json.loads(path.read_text(encoding="utf-8"))
        return cls(records)

    async def get_patient_context(self, patient_id: str) -> str:
        context = self._contexts.get(patient_id, "")
        if not context:
            _LOG.info("ehr.patient_context_missing", patient_id=patient_id)
        return context


class FhirContextError(RuntimeError):
    """Raised internally when a FHIR response cannot provide safe context."""


class FhirEhrClient(EhrClient):
    """Build bounded, provenance-labelled context from a read-only FHIR R4 server."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_seconds: float,
        max_chars: int,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._max_chars = max(1, max_chars)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=f"{base_url.rstrip('/')}/",
            timeout=timeout_seconds,
            headers=_FHIR_HEADERS,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def get_patient_context(self, patient_id: str) -> str:
        try:
            patient = await self._find_patient(patient_id)
            if patient is None:
                _LOG.info("ehr.fhir_patient_context_missing")
                return ""
            patient_ref = _patient_reference(patient)
            histories, documents = await asyncio.gather(
                self._load_histories(patient_ref),
                self._load_documents(patient, patient_ref),
            )
            return _render_context(
                patient,
                histories,
                documents,
                max_chars=self._max_chars,
            )
        except (FhirContextError, httpx.RequestError) as exc:
            _LOG.warning(
                "ehr.fhir_patient_context_unavailable",
                error=type(exc).__name__,
            )
            return ""

    async def _find_patient(self, patient_id: str) -> dict[str, Any] | None:
        candidate = patient_id.strip()
        if not candidate:
            return None
        if candidate.startswith("Patient/"):
            resource_id = _reference_id(candidate, "Patient")
            return await self._read_patient(resource_id)
        if _FHIR_ID.fullmatch(candidate):
            direct = await self._read_patient(candidate)
            if direct is not None:
                return direct
        patients = await self._search(
            "Patient",
            {"identifier": candidate, "_count": "10"},
        )
        exact = [patient for patient in patients if _patient_identifier_matches(patient, candidate)]
        matches = exact or patients
        return min(matches, key=lambda patient: str(patient.get("id") or "")) if matches else None

    async def _read_patient(self, resource_id: str) -> dict[str, Any] | None:
        resource = await self._request_json(
            f"Patient/{resource_id}",
            allow_not_found=True,
        )
        if resource is None:
            return None
        if resource.get("resourceType") != "Patient" or resource.get("id") != resource_id:
            raise FhirContextError(f"FHIR resource does not match Patient/{resource_id}")
        return resource

    async def _load_histories(
        self,
        patient_ref: str,
    ) -> dict[str, list[dict[str, Any]]]:
        patient_id = patient_ref.removeprefix("Patient/")
        results = await asyncio.gather(
            *(
                self._search(
                    resource_type,
                    {
                        parameter: patient_id if parameter == "patient" else patient_ref,
                    },
                )
                for resource_type, parameter in _HISTORY_QUERIES
            )
        )
        return {
            resource_type: _matching_history_resources(
                resources,
                resource_type,
                patient_ref,
            )
            for (resource_type, _), resources in zip(
                _HISTORY_QUERIES,
                results,
                strict=True,
            )
        }

    async def _load_documents(
        self,
        patient: dict[str, Any],
        patient_ref: str,
    ) -> list[dict[str, Any]]:
        bundles = await self._search("Bundle")
        matching = [
            bundle
            for bundle in bundles
            if bundle.get("type") == "document"
            and _bundle_belongs_to_patient(bundle, patient, patient_ref)
        ]
        return sorted(matching, key=_resource_sort_key, reverse=True)[:_MAX_DOCUMENTS]

    async def _search(
        self,
        resource_type: str,
        params: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        search_params = {"_count": "50", "_sort": "-_lastUpdated"}
        if params is not None:
            search_params.update(params)
        bundle = await self._request_json(resource_type, params=search_params)
        if bundle is None or (
            bundle.get("resourceType") != "Bundle" or bundle.get("type") != "searchset"
        ):
            raise FhirContextError(
                f"FHIR search for {resource_type} returned a non-searchset Bundle"
            )
        resources = [
            resource
            for entry in bundle.get("entry", [])
            if isinstance(entry, dict)
            and isinstance((resource := entry.get("resource")), dict)
            and resource.get("resourceType") == resource_type
        ]
        return sorted(resources, key=_resource_sort_key, reverse=True)

    async def _request_json(
        self,
        path: str,
        *,
        params: dict[str, str] | None = None,
        allow_not_found: bool = False,
    ) -> dict[str, Any] | None:
        response = await self._client.get(path, params=params)
        if allow_not_found and response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise FhirContextError(f"FHIR returned HTTP {response.status_code}")
        try:
            payload: Any = response.json()
        except ValueError as exc:
            raise FhirContextError("FHIR returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise FhirContextError("FHIR returned a non-object JSON response")
        return payload


def _reference_id(reference: str, expected_type: str) -> str:
    prefix = f"{expected_type}/"
    if not reference.startswith(prefix):
        raise FhirContextError(f"Expected {expected_type}/{{id}} reference")
    resource_id = reference.removeprefix(prefix)
    if not _FHIR_ID.fullmatch(resource_id):
        raise FhirContextError("FHIR reference has an invalid id")
    return resource_id


def _patient_reference(patient: dict[str, Any]) -> str:
    resource_id = str(patient.get("id") or "")
    if not _FHIR_ID.fullmatch(resource_id):
        raise FhirContextError("FHIR Patient has an invalid or missing id")
    return f"Patient/{resource_id}"


def _patient_identifier_matches(patient: dict[str, Any], candidate: str) -> bool:
    expected_system, separator, expected_value = candidate.partition("|")
    for identifier in patient.get("identifier", []):
        if not isinstance(identifier, dict):
            continue
        value = str(identifier.get("value") or "")
        system = str(identifier.get("system") or "")
        if separator:
            if system == expected_system and value == expected_value:
                return True
        elif value == candidate:
            return True
    return False


def _matching_history_resources(
    resources: list[dict[str, Any]],
    resource_type: str,
    patient_ref: str,
) -> list[dict[str, Any]]:
    reference_field = "patient" if resource_type == "AllergyIntolerance" else "subject"
    matching = [
        resource
        for resource in resources
        if _nested_reference(resource.get(reference_field)) == patient_ref
    ]
    return sorted(matching, key=_resource_sort_key, reverse=True)[:_MAX_RESOURCES_PER_TYPE]


def _nested_reference(value: Any) -> str | None:
    if not isinstance(value, dict):
        return None
    reference = value.get("reference")
    return reference if isinstance(reference, str) else None


def _resource_sort_key(resource: dict[str, Any]) -> tuple[str, str]:
    dates = (
        resource.get("effectiveDateTime"),
        resource.get("issued"),
        resource.get("authoredOn"),
        resource.get("recordedDate"),
        resource.get("onsetDateTime"),
        resource.get("date"),
        resource.get("timestamp"),
        resource.get("meta", {}).get("lastUpdated")
        if isinstance(resource.get("meta"), dict)
        else None,
    )
    date = next((str(value) for value in dates if value), "")
    return date, str(resource.get("id") or "")


def _bundle_belongs_to_patient(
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
    return any(
        _reference_points_to_patient(
            _nested_reference(composition.get("subject")),
            references,
            patient,
            patient_ref,
        )
        for composition in compositions
    )


def _reference_points_to_patient(
    reference: str | None,
    references: dict[str, dict[str, Any]],
    patient: dict[str, Any],
    patient_ref: str,
) -> bool:
    if reference == patient_ref:
        return True
    embedded = references.get(reference or "")
    return bool(
        embedded and embedded.get("resourceType") == "Patient" and _same_patient(embedded, patient)
    )


def _same_patient(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_id = left.get("id")
    right_id = right.get("id")
    if left_id and right_id and left_id == right_id:
        return True
    return bool(_patient_identifiers(left) & _patient_identifiers(right))


def _patient_identifiers(patient: dict[str, Any]) -> set[tuple[str, str]]:
    return {
        (str(identifier.get("system") or ""), str(identifier["value"]))
        for identifier in patient.get("identifier", [])
        if isinstance(identifier, dict) and identifier.get("value")
    }


def _render_context(
    patient: dict[str, Any],
    histories: dict[str, list[dict[str, Any]]],
    documents: list[dict[str, Any]],
    *,
    max_chars: int,
) -> str:
    patient_ref = _patient_reference(patient)
    details = [
        detail
        for detail in (
            _patient_name(patient),
            f"born {patient['birthDate']}" if patient.get("birthDate") else None,
            f"gender {patient['gender']}" if patient.get("gender") else None,
        )
        if detail
    ]
    lines = [f"[{patient_ref}] Patient: {'; '.join(details) or 'demographics unavailable'}"]
    for resource_type, _ in _HISTORY_QUERIES:
        resources = histories[resource_type]
        if not resources:
            continue
        lines.append(f"{_SECTION_LABELS[resource_type]}:")
        lines.extend(
            line for resource in resources if (line := _history_line(resource)) is not None
        )
    if documents:
        lines.append("Previous clinical documents:")
        lines.extend(
            line for document in documents if (line := _document_line(document)) is not None
        )
    return _bounded_lines(lines, max_chars)


def _patient_name(patient: dict[str, Any]) -> str | None:
    for name in patient.get("name", []):
        if not isinstance(name, dict):
            continue
        if name.get("text"):
            return str(name["text"])[:_MAX_FIELD_CHARS]
        parts = [*name.get("given", []), name.get("family")]
        rendered = " ".join(str(part) for part in parts if part)
        if rendered:
            return rendered[:_MAX_FIELD_CHARS]
    return None


def _history_line(resource: dict[str, Any]) -> str | None:
    reference = _resource_reference(resource)
    if reference is None:
        return None
    details = [
        _resource_display(resource),
        _resource_value(resource),
        _resource_reaction(resource),
        _resource_status(resource),
        _resource_date(resource),
    ]
    rendered = "; ".join(detail for detail in details if detail)
    return f"- [{reference}] {rendered or 'clinical detail unavailable'}"


def _resource_reference(resource: dict[str, Any]) -> str | None:
    resource_type = resource.get("resourceType")
    resource_id = resource.get("id")
    if (
        not isinstance(resource_type, str)
        or not isinstance(resource_id, str)
        or not _FHIR_ID.fullmatch(resource_id)
    ):
        return None
    return f"{resource_type}/{resource_id}"


def _resource_display(resource: dict[str, Any]) -> str | None:
    concept = (
        resource.get("medicationCodeableConcept")
        if resource.get("resourceType") == "MedicationRequest"
        else resource.get("code")
    )
    if isinstance(concept, dict):
        if concept.get("text"):
            return str(concept["text"])[:_MAX_FIELD_CHARS]
        for coding in concept.get("coding", []):
            if not isinstance(coding, dict):
                continue
            display = coding.get("display") or coding.get("code")
            if display:
                return str(display)[:_MAX_FIELD_CHARS]
    medication_reference = resource.get("medicationReference")
    if isinstance(medication_reference, dict) and medication_reference.get("display"):
        return str(medication_reference["display"])[:_MAX_FIELD_CHARS]
    return None


def _resource_value(resource: dict[str, Any]) -> str | None:
    quantity = resource.get("valueQuantity")
    if isinstance(quantity, dict) and quantity.get("value") is not None:
        unit = str(quantity.get("unit") or quantity.get("code") or "")
        return f"value {quantity['value']} {unit}".strip()[:_MAX_FIELD_CHARS]
    if resource.get("valueString"):
        return f"value {resource['valueString']}"[:_MAX_FIELD_CHARS]
    value_concept = resource.get("valueCodeableConcept")
    display = _concept_display(value_concept)
    return f"value {display}"[:_MAX_FIELD_CHARS] if display else None


def _resource_reaction(resource: dict[str, Any]) -> str | None:
    manifestations = [
        display
        for reaction in resource.get("reaction", [])
        if isinstance(reaction, dict)
        for manifestation in reaction.get("manifestation", [])
        if (display := _concept_display(manifestation))
    ]
    return f"reaction {', '.join(manifestations)}"[:_MAX_FIELD_CHARS] if manifestations else None


def _concept_display(concept: Any) -> str | None:
    if not isinstance(concept, dict):
        return None
    if concept.get("text"):
        return str(concept["text"])[:_MAX_FIELD_CHARS]
    for coding in concept.get("coding", []):
        if not isinstance(coding, dict):
            continue
        display = coding.get("display") or coding.get("code")
        if display:
            return str(display)[:_MAX_FIELD_CHARS]
    return None


def _resource_status(resource: dict[str, Any]) -> str | None:
    if resource.get("status"):
        return f"status {resource['status']}"[:_MAX_FIELD_CHARS]
    status = _concept_display(resource.get("clinicalStatus"))
    return f"status {status}"[:_MAX_FIELD_CHARS] if status else None


def _resource_date(resource: dict[str, Any]) -> str | None:
    fields = (
        ("effectiveDateTime", "effective"),
        ("issued", "issued"),
        ("authoredOn", "authored"),
        ("recordedDate", "recorded"),
        ("onsetDateTime", "onset"),
    )
    for field, label in fields:
        if resource.get(field):
            return f"{label} {resource[field]}"[:_MAX_FIELD_CHARS]
    return None


def _document_line(bundle: dict[str, Any]) -> str | None:
    reference = _resource_reference(bundle)
    if reference is None:
        return None
    compositions = [
        resource
        for entry in bundle.get("entry", [])
        if isinstance(entry, dict)
        and isinstance((resource := entry.get("resource")), dict)
        and resource.get("resourceType") == "Composition"
    ]
    composition = compositions[0] if compositions else {}
    details = [
        str(composition.get("title") or "Clinical document")[:_MAX_FIELD_CHARS],
        str(composition.get("date") or bundle.get("timestamp") or "")[:_MAX_FIELD_CHARS],
        _composition_narrative(composition),
    ]
    return f"- [{reference}] {'; '.join(detail for detail in details if detail)}"


def _composition_narrative(composition: dict[str, Any]) -> str | None:
    narratives: list[str] = []
    pending = list(composition.get("section", []))
    while pending:
        section = pending.pop(0)
        if not isinstance(section, dict):
            continue
        pending.extend(nested for nested in section.get("section", []) if isinstance(nested, dict))
        text = section.get("text")
        if not isinstance(text, dict) or not isinstance(text.get("div"), str):
            continue
        plain = html.unescape(re.sub(r"<[^>]+>", " ", text["div"]))
        normalized = " ".join(plain.split())
        if normalized:
            narratives.append(normalized)
    if not narratives:
        return None
    return " | ".join(narratives)[:_MAX_FIELD_CHARS]


def _bounded_lines(lines: list[str], max_chars: int) -> str:
    selected: list[str] = []
    used = 0
    for line in lines:
        normalized = " ".join(line.split())
        separator = 1 if selected else 0
        remaining = max_chars - used - separator
        if remaining <= 0:
            break
        selected.append(normalized[:remaining])
        used += separator + len(selected[-1])
        if len(normalized) > remaining:
            break
    return "\n".join(selected)


def build_ehr_client(settings: Settings) -> EhrClient:
    """Construct the configured read-only patient-context adapter."""
    if settings.ehr_context_source == "fhir":
        return FhirEhrClient(
            base_url=settings.fhir_base_url,
            timeout_seconds=settings.fhir_timeout_seconds,
            max_chars=settings.ehr_context_max_chars,
        )
    return MockEhrClient.from_path(settings.ehr_mock_path or BUNDLED_EHR_PATH)
