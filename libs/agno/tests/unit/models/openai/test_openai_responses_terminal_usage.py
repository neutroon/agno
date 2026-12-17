"""A Responses stream that ends incomplete (max_output_tokens) or failed is billed for the usage on
its terminal event, so that usage is counted once, as a completed response's is.

The streams are the OpenAI SDK's own: it parses SSE bytes served by a mock transport into its
ResponseCreatedEvent, ResponseTextDeltaEvent and ResponseIncompleteEvent / ResponseFailedEvent.
"""

import json
from typing import Any, Dict

import httpx2
import pytest
from openai import AsyncOpenAI, OpenAI

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.openai.responses import OpenAIResponses

_MODEL = "gpt-5.6-luna"
_USAGE = {
    "input_tokens": 900,
    "input_tokens_details": {"cached_tokens": 300},
    "output_tokens": 64,
    "output_tokens_details": {"reasoning_tokens": 10},
    "total_tokens": 964,
}


def _response(status: str, usage: Any = None, **extra: Any) -> Dict[str, Any]:
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": _MODEL,
        "status": status,
        "output": [],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": usage,
        **extra,
    }


def _event(data: Dict[str, Any]) -> str:
    return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n"


def _body(terminal: Dict[str, Any]) -> str:
    created = {"type": "response.created", "sequence_number": 0, "response": _response("in_progress")}
    delta = {
        "type": "response.output_text.delta",
        "sequence_number": 1,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": "Partial",
        "logprobs": [],
    }
    return _event(created) + _event(delta) + _event({**terminal, "sequence_number": 2})


_TERMINALS = {
    "incomplete": {
        "type": "response.incomplete",
        "response": _response("incomplete", _USAGE, incomplete_details={"reason": "max_output_tokens"}),
    },
    "failed": {
        "type": "response.failed",
        "response": _response("failed", _USAGE, error={"code": "server_error", "message": "failed"}),
    },
}


def _model(body: str) -> OpenAIResponses:
    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    transport = httpx2.MockTransport(handle)
    kwargs: Dict[str, Any] = dict(api_key="test-key", max_retries=0)
    return OpenAIResponses(
        id=_MODEL,
        client=OpenAI(http_client=httpx2.Client(transport=transport), **kwargs),
        async_client=AsyncOpenAI(http_client=httpx2.AsyncClient(transport=transport), **kwargs),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", list(_TERMINALS))
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_terminal_event_other_than_completed_counts_its_usage_once(terminal, use_async):
    agent = Agent(model=_model(_body(_TERMINALS[terminal])), db=InMemoryDb(), session_id="s", telemetry=False)
    if use_async:
        async for _ in agent.arun("Question", stream=True):  # type: ignore[union-attr]
            pass
    else:
        list(agent.run("Question", stream=True))
    session = agent.get_session(session_id="s")
    assert session is not None and session.runs
    run = type(session.runs[-1]).from_dict(session.runs[-1].to_dict())
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    assert [(c.input_tokens, c.output_tokens, c.cache_read_tokens, c.reasoning_tokens) for c in calls] == [
        (900, 64, 300, 10)
    ]
    detail = run.metrics.details["model"][0]
    assert (detail.input_tokens, detail.output_tokens, detail.total_tokens) == (900, 64, 964)
