#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from typing import Any

import httpx

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000")
PATIENT_ID = os.environ.get("PATIENT_ID", "P001")
DOCTOR_ID = os.environ.get("DOCTOR_ID", "demo-doctor")
REQUEST_TIMEOUT = float(os.environ.get("E2E_TIMEOUT", "180"))
PUBLICATION_TIMEOUT = float(os.environ.get("PUBLICATION_TIMEOUT", "120"))
PUBLICATION_POLL_SECONDS = float(os.environ.get("PUBLICATION_POLL_SECONDS", "2"))

PATIENT_REF = "Patient/mock-patient-001"
ENCOUNTER_REF = "Encounter/mock-encounter-001"
AUTHOR_REF = "Practitioner/mock-practitioner-001"

DIALOGUE_TURNS = [
    {"speaker": "doctor", "text": "What brings you in today?"},
    {
        "speaker": "patient",
        "text": "I have had fever, a productive cough, and shortness of breath for three days.",
    },
    {"speaker": "patient", "text": "I am allergic to penicillin."},
    {
        "speaker": "doctor",
        "text": "Temperature is 38.6 C and I hear crackles over the right lower lung.",
    },
    {
        "speaker": "doctor",
        "text": (
            "This is likely community-acquired pneumonia. Start doxycycline, "
            "obtain a chest X-ray, and follow up in three days."
        ),
    },
]


def _json(response: httpx.Response) -> dict[str, Any]:
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    return payload


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _claim_texts(correction: dict[str, Any]) -> list[str]:
    return [
        str(claim["text"])
        for note in correction.get("notes", [])
        for claims in note["sections"].values()
        for claim in claims
    ]


def _review_proposal(
    client: httpx.Client,
    report_id: str,
    proposal: dict[str, Any],
) -> dict[str, Any]:
    operations = proposal.get("operations", [])
    _require(bool(operations), "MedGemma returned an empty editor proposal")
    for index, operation in enumerate(operations):
        verdict = "accept" if index == 0 else "reject"
        proposal = _json(
            client.post(
                f"/reports/{report_id}/correction/editor/proposals/"
                f"{proposal['id']}/operations/{operation['id']}/{verdict}"
            )
        )
    _require(
        all(operation["decision"] != "pending" for operation in proposal["operations"]),
        "editor proposal still has pending operations after review",
    )
    return proposal


def _wait_for_delivery(
    client: httpx.Client,
    report_id: str,
    *,
    timeout: float,
    poll_seconds: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    deadline = clock() + timeout
    while True:
        publication = _json(client.get(f"/reports/{report_id}/publication"))
        if publication["status"] == "delivered":
            return publication
        if clock() >= deadline:
            raise TimeoutError(
                f"FHIR publication remained pending after {timeout:g}s: "
                f"{publication.get('last_error') or 'no recorded error'}"
            )
        sleep(poll_seconds)


def run_workflow(
    client: httpx.Client,
    *,
    publication_timeout: float = PUBLICATION_TIMEOUT,
    poll_seconds: float = PUBLICATION_POLL_SECONDS,
) -> dict[str, Any]:
    created = _json(client.post("/dialogues", json={"turns": DIALOGUE_TURNS}))
    dialogue_id = str(created["id"])
    dialogue = _json(client.get(f"/dialogues/{dialogue_id}"))
    turn_ids = {str(turn["id"]) for turn in dialogue["turns"]}

    extracted = _json(
        client.post(
            f"/dialogues/{dialogue_id}/report",
            params={"patient_id": PATIENT_ID},
        )
    )
    report_id = str(extracted["id"])
    persisted = _json(client.get(f"/reports/{report_id}"))
    _require(bool(persisted.get("notes")), "persisted MedGemma report has no SOAP notes")
    for note in persisted["notes"]:
        for claims in note["sections"].values():
            for claim in claims:
                cited = {str(citation["turn_id"]) for citation in claim["citations"]}
                _require(cited <= turn_ids, "persisted report contains a dangling citation")

    correction = _json(client.post(f"/reports/{report_id}/correction"))
    _require(correction["status"] == "draft", "new correction is not editable")
    correction = _json(
        client.post(
            f"/reports/{report_id}/correction/notes",
            json={
                "subjective": [],
                "objective": [],
                "assessment": [],
                "plan": [
                    {
                        "text": "Follow up in three days.",
                        "citations": [{"turn_id": dialogue["turns"][-1]["id"]}],
                    }
                ],
            },
        )
    )

    proposal = _json(
        client.post(
            f"/reports/{report_id}/correction/editor/proposals",
            json={
                "user_request": (
                    "Update an existing note in place to make the penicillin allergy "
                    "explicit, preserving every unrelated clinical statement."
                ),
                "patient_id": PATIENT_ID,
            },
        )
    )
    proposal = _review_proposal(client, report_id, proposal)

    correction = _json(
        client.post(
            f"/reports/{report_id}/correction/verify",
            json={"doctor_id": DOCTOR_ID},
        )
    )
    _require(correction["status"] == "verified", "correction did not verify")
    claim_texts = [text.lower() for text in _claim_texts(correction)]
    _require(
        any("penicillin" in text for text in claim_texts),
        "editor workflow lost the penicillin allergy",
    )
    _require(
        any("productive cough" in text for text in claim_texts),
        "editor workflow lost an unrelated symptom",
    )
    _require(
        any("doxycycline" in text for text in claim_texts),
        "editor workflow lost an unrelated treatment plan",
    )
    quality = _json(client.get(f"/dialogues/{dialogue_id}/quality"))
    _require(quality["correction_id"] == correction["id"], "quality used another correction")

    publication = _json(
        client.post(
            f"/reports/{report_id}/publication",
            json={
                "patient_ref": PATIENT_REF,
                "encounter_ref": ENCOUNTER_REF,
                "author_ref": AUTHOR_REF,
            },
        )
    )
    _require(
        publication["status"] in {"pending", "delivered"},
        "publication returned an unknown state",
    )
    publication = _wait_for_delivery(
        client,
        report_id,
        timeout=publication_timeout,
        poll_seconds=poll_seconds,
    )
    correction = _json(client.get(f"/reports/{report_id}/correction"))
    _require(correction["status"] == "published", "delivered correction is not published")
    _require(
        str(publication.get("remote_reference", "")).startswith("Bundle/"),
        "delivered publication has no FHIR Bundle reference",
    )
    return {
        "dialogue_id": dialogue_id,
        "report_id": report_id,
        "correction_id": correction["id"],
        "proposal_id": proposal["id"],
        "quality": quality,
        "publication": publication,
    }


def main() -> int:
    try:
        with httpx.Client(
            base_url=f"{BASE_URL.rstrip('/')}/",
            timeout=REQUEST_TIMEOUT,
        ) as client:
            result = run_workflow(client)
    except (httpx.HTTPError, KeyError, TypeError, ValueError, RuntimeError, TimeoutError) as error:
        print(f"full workflow smoke failed: {error}", file=sys.stderr)
        return 1
    publication = result["publication"]
    print(
        "full workflow smoke passed: "
        f"report={result['report_id']} "
        f"bundle={publication['remote_reference']} "
        f"version={publication['remote_version']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
