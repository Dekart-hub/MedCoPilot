from __future__ import annotations

import json

import httpx
import pytest
from scripts.preflight_openai_model import preflight_openai_model


def test_preflight_checks_models_and_json_schema_completion() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "medgemma-local"}]})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"ok": True}),
                        }
                    }
                ]
            },
        )

    with httpx.Client(
        base_url="http://model.test/v1/",
        transport=httpx.MockTransport(handler),
    ) as client:
        selected = preflight_openai_model(client, None)

    assert selected == "medgemma-local"
    assert [request.url.path for request in requests] == [
        "/v1/models",
        "/v1/chat/completions",
    ]
    payload = json.loads(requests[1].content)
    assert payload["model"] == "medgemma-local"
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"] is True


def test_preflight_rejects_a_configured_model_that_is_not_served() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": [{"id": "other-model"}]})
    )
    with (
        httpx.Client(base_url="http://model.test/v1/", transport=transport) as client,
        pytest.raises(ValueError, match="is not served"),
    ):
        preflight_openai_model(client, "medgemma-local")
