#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys

import httpx

_SCHEMA = {
    "type": "object",
    "properties": {"ok": {"type": "boolean", "const": True}},
    "required": ["ok"],
    "additionalProperties": False,
}


def preflight_openai_model(client: httpx.Client, model_id: str | None) -> str:
    models_response = client.get("models")
    models_response.raise_for_status()
    models = models_response.json().get("data", [])
    available = [str(model["id"]) for model in models if model.get("id")]
    if not available:
        raise ValueError("the model server returned no model ids")
    selected = model_id or available[0]
    if selected not in available:
        raise ValueError(f"configured MODEL_ID {selected!r} is not served")

    completion_response = client.post(
        "chat/completions",
        json={
            "model": selected,
            "messages": [
                {
                    "role": "system",
                    "content": "Return JSON that satisfies the supplied schema.",
                },
                {"role": "user", "content": "Confirm the synthetic preflight."},
            ],
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "medcopilot_preflight",
                    "strict": True,
                    "schema": _SCHEMA,
                },
            },
        },
    )
    completion_response.raise_for_status()
    content = completion_response.json()["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    if parsed != {"ok": True}:
        raise ValueError("the schema-guided completion did not return the expected object")
    return selected


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preflight an OpenAI-compatible model server with JSON-schema output."
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:1234/v1"),
    )
    parser.add_argument("--model", default=os.environ.get("MODEL_ID"))
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY"))
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else None
    base_url = f"{args.base_url.rstrip('/')}/"
    try:
        with httpx.Client(base_url=base_url, headers=headers, timeout=args.timeout) as client:
            selected = preflight_openai_model(client, args.model)
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
        print(f"model preflight failed: {error}", file=sys.stderr)
        return 1
    print(f"model preflight passed: {selected} at {base_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
