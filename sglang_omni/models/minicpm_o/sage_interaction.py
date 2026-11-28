# SPDX-License-Identifier: Apache-2.0
"""Sage-Interaction duplex action and tool-message formats."""

import json
from functools import cache
from importlib.resources import files

SAGE_DELEGATE_TOKEN = "<|delegate|>"
SAGE_DELEGATE_UNIT_TOKENS = 256


@cache
def sage_instructions() -> str:
    """Load the InternLM Sage-Interaction frontend system prompt (Apache-2.0)."""
    return (
        files(__package__)
        .joinpath("sage_interaction_prompt.txt")
        .read_text(encoding="utf-8")
        .removesuffix("\n")
    )


def delegate_query(text: str) -> str:
    """Read a query emitted as a JSON object or directly as text."""
    text = text.strip()
    if text.startswith("{"):
        try:
            payload, _ = json.JSONDecoder().raw_decode(text)
        except json.JSONDecodeError:
            return ""
        query = payload.get("query")
        return query.strip() if isinstance(query, str) else ""
    else:
        return text


def delegate_result(call_id: str, query: str, output: str) -> str:
    """Preserve structured task events when wrapping the result for the thinker."""
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        payload = None
    result = dict(
        type="delegate_result",
        task_id=call_id,
        query=query,
        status="ok",
        content=output,
    )
    if isinstance(payload, dict) and (
        payload.get("type") == "delegate_result"
        or "content" in payload
        or "event" in payload
    ):
        result["content"] = ""
        result.update(
            {
                key: payload[key]
                for key in (
                    "task_id",
                    "query",
                    "status",
                    "content",
                    "event",
                    "event_id",
                )
                if key in payload
            }
        )
    else:
        pass
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
