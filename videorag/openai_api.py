from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator


CHAT_URL = "https://api.openai.com/v1/chat/completions"
EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings"


def encode_image_data_url(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"

def enforce_no_extra_props(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively set additionalProperties=False on all object schemas."""
    if not isinstance(schema, dict):
        return schema

    schema_type = schema.get("type")
    if schema_type == "object":
        schema.setdefault("additionalProperties", False)
        props = schema.get("properties")
        if isinstance(props, dict):
            for k, v in props.items():
                props[k] = enforce_no_extra_props(v)
    elif schema_type == "array":
        if "items" in schema:
            schema["items"] = enforce_no_extra_props(schema["items"])

    # Also recurse through schema composition keywords if you ever add them
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema and isinstance(schema[key], list):
            schema[key] = [enforce_no_extra_props(s) for s in schema[key]]

    return schema


def request_chat(
    *,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    retries: int,
    json_object: bool = True,
    response_schema: dict[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_object:
        payload["response_format"] = {"type": "json_object"}
        
    if response_schema and not json_object:
        response_schema = enforce_no_extra_props(response_schema)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "response_schema",
                "schema": response_schema,
                "strict": False # allows optional fields, can make true and add missing fields to required (if gpt isn't returning all fields)
            }
        }
        payload["response_format"] = response_format

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        CHAT_URL,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )

    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            print("OpenAI HTTPError:", e.code, e.reason)
            print("Error body:", err_body)
            retryable = e.code in (408, 409, 429, 500, 502, 503, 504)
            if not retryable or attempt >= retries:
                raise
            time.sleep(min(8.0, 0.5 * (2**attempt)))
        except urllib.error.URLError:
            if attempt >= retries:
                raise
            time.sleep(min(8.0, 0.5 * (2**attempt)))
    raise RuntimeError("chat request failed")


def request_embeddings(
    *,
    api_key: str,
    model: str,
    text: str,
    timeout_s: float,
    retries: int,
) -> list[float]:
    payload = {"model": model, "input": text}
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        EMBEDDINGS_URL,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            emb = data["data"][0]["embedding"]
            if not isinstance(emb, list):
                raise ValueError("unexpected embeddings response")
            return [float(x) for x in emb]
        except urllib.error.HTTPError as e:
            retryable = e.code in (408, 409, 429, 500, 502, 503, 504)
            if not retryable or attempt >= retries:
                raise
            time.sleep(min(8.0, 0.5 * (2**attempt)))
        except urllib.error.URLError:
            if attempt >= retries:
                raise
            time.sleep(min(8.0, 0.5 * (2**attempt)))
    raise RuntimeError("embeddings request failed")
