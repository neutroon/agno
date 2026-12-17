"""A non-streamed OpenAI response that reports an error (Chat Completions) or ends failed (Responses)
was still billed for the usage it carries. The usage is read from the raw response before it is
parsed, so the failed request is counted once, as its own call, when the parse raises.

The responses are the OpenAI SDK's own: it parses JSON served by a mock transport.
"""

from typing import Any, Dict

import httpx2
import pytest
from openai import AsyncOpenAI, OpenAI

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.openai.chat import OpenAIChat
from agno.models.openai.responses import OpenAIResponses

_MODEL = "gpt-5.6-luna"

_CHAT = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": _MODEL,
    "choices": [],
    "error": {"message": "upstream provider failed", "code": 502},
    "usage": {"prompt_tokens": 900, "completion_tokens": 64, "total_tokens": 964},
}

_RESPONSES = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "model": _MODEL,
    "status": "failed",
    "error": {"code": "server_error", "message": "failed"},
    "output": [],
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
    "usage": {
        "input_tokens": 900,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 64,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 964,
    },
}


def _clients(body: Dict[str, Any]) -> Dict[str, Any]:
    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=body)

    transport = httpx2.MockTransport(handle)
    kwargs: Dict[str, Any] = dict(api_key="test-key", max_retries=0)
    return dict(
        client=OpenAI(http_client=httpx2.Client(transport=transport), **kwargs),
        async_client=AsyncOpenAI(http_client=httpx2.AsyncClient(transport=transport), **kwargs),
    )


_MODELS = {
    "chat": lambda: OpenAIChat(id=_MODEL, **_clients(_CHAT)),
    "responses": lambda: OpenAIResponses(id=_MODEL, **_clients(_RESPONSES)),
    # Its status alone says it failed: checked before the parse, and counted the same way
    "responses_cancelled": lambda: OpenAIResponses(
        id=_MODEL, **_clients({**_RESPONSES, "status": "cancelled", "error": None})
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("api", list(_MODELS))
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_failed_response_counts_its_usage_once_as_its_own_call(api, use_async):
    agent = Agent(model=_MODELS[api](), db=InMemoryDb(), session_id="s", telemetry=False)
    if use_async:
        await agent.arun("Question")
    else:
        agent.run("Question")
    session = agent.get_session(session_id="s")
    assert session is not None and session.runs
    run = type(session.runs[-1]).from_dict(session.runs[-1].to_dict())
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    assert [(c.input_tokens, c.output_tokens, c.message_id) for c in calls] == [(900, 64, None)]
    detail = run.metrics.details["model"][0]
    assert (detail.input_tokens, detail.output_tokens, detail.total_tokens) == (900, 64, 964)
    assert (run.metrics.input_tokens, run.metrics.output_tokens) == (900, 64)
