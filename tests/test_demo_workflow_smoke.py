from __future__ import annotations

import httpx
from scripts.demo_workflow_smoke import DIALOGUE_TURNS, run_workflow


def test_full_workflow_smoke_drives_every_integrated_api_stage() -> None:
    requests: list[httpx.Request] = []
    decisions = {"operation-1": "pending", "operation-2": "pending"}

    def response(payload: dict[str, object]) -> httpx.Response:
        return httpx.Response(200, json=payload)

    def proposal() -> dict[str, object]:
        return {
            "id": "proposal-1",
            "operations": [
                {"id": operation_id, "decision": decision}
                for operation_id, decision in decisions.items()
            ],
        }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/dialogues":
            return response({"id": "dialogue-1"})
        if request.method == "GET" and path == "/dialogues/dialogue-1":
            return response(
                {
                    "id": "dialogue-1",
                    "turns": [
                        {**turn, "id": f"turn-{index}"}
                        for index, turn in enumerate(DIALOGUE_TURNS, start=1)
                    ],
                }
            )
        if request.method == "POST" and path == "/dialogues/dialogue-1/report":
            return response({"id": "report-1"})
        if request.method == "GET" and path == "/reports/report-1":
            return response(
                {
                    "id": "report-1",
                    "notes": [
                        {
                            "sections": {
                                "subjective": [
                                    {
                                        "text": "Synthetic symptom.",
                                        "citations": [{"turn_id": "turn-2"}],
                                    }
                                ],
                                "objective": [],
                                "assessment": [],
                                "plan": [],
                            }
                        }
                    ],
                }
            )
        if request.method == "POST" and path == "/reports/report-1/correction":
            return response({"id": "correction-1", "status": "draft"})
        if request.method == "POST" and path.endswith("/correction/notes"):
            return response({"id": "correction-1", "status": "draft"})
        if request.method == "POST" and path.endswith("/editor/proposals"):
            return response(proposal())
        if request.method == "POST" and "/operations/" in path:
            operation_id, verdict = path.rsplit("/", 2)[-2:]
            decisions[operation_id] = f"{verdict}ed"
            return response(proposal())
        if request.method == "POST" and path.endswith("/correction/verify"):
            return response(
                {
                    "id": "correction-1",
                    "status": "verified",
                    "notes": [
                        {
                            "sections": {
                                "subjective": [
                                    {"text": "Productive cough."},
                                    {"text": "Allergic to penicillin."},
                                ],
                                "objective": [],
                                "assessment": [],
                                "plan": [{"text": "Start doxycycline."}],
                            }
                        }
                    ],
                }
            )
        if request.method == "GET" and path == "/dialogues/dialogue-1/quality":
            return response({"correction_id": "correction-1"})
        if request.method == "POST" and path == "/reports/report-1/publication":
            return response({"status": "pending"})
        if request.method == "GET" and path == "/reports/report-1/publication":
            return response(
                {
                    "status": "delivered",
                    "remote_reference": "Bundle/bundle-1",
                    "remote_version": "1",
                }
            )
        if request.method == "GET" and path == "/reports/report-1/correction":
            return response({"id": "correction-1", "status": "published"})
        raise AssertionError(f"unexpected request: {request.method} {path}")

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://api.test", transport=transport) as client:
        result = run_workflow(client, publication_timeout=0, poll_seconds=0)

    assert result["report_id"] == "report-1"
    assert result["publication"]["remote_reference"] == "Bundle/bundle-1"
    assert decisions == {"operation-1": "accepted", "operation-2": "rejected"}
    paths = [request.url.path for request in requests]
    assert "/dialogues/dialogue-1/report" in paths
    assert "/reports/report-1/correction/editor/proposals" in paths
    assert "/dialogues/dialogue-1/quality" in paths
    assert "/reports/report-1/publication" in paths
