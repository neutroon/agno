"""Anthropic bills its server tools per request (web search per search) and reports the counts in
the response's usage.server_tool_use. They reach the call's own usage record as numbers,
provider_metrics["web_search_requests"] and ["web_fetch_requests"], streamed or not, counted once per
request and summed in the run's details.

The responses are the Anthropic SDK's own: it parses JSON and SSE bytes served by a mock transport.
"""

import json
from typing import Any, Dict, List

import httpx2
import pytest
from anthropic import Anthropic, AsyncAnthropic

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.anthropic.claude import Claude

_MODEL = "claude-haiku-5-5"


def _usage(searches: int, output_tokens: int, server_tools: bool = True) -> Dict[str, Any]:
    usage: Dict[str, Any] = {"input_tokens": 700, "output_tokens": output_tokens}
    if server_tools:
        usage["server_tool_use"] = {"web_search_requests": searches, "web_fetch_requests": 1}
    return usage


def _message(usage: Dict[str, Any], content: List[Any]) -> Dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": _MODEL,
        "content": content,
        "stop_reason": "end_turn" if content else None,
        "stop_sequence": None,
        "usage": usage,
    }


def _event(name: str, data: Dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def _stream(searches: int) -> str:
    return (
        _event("message_start", {"type": "message_start", "message": _message(_usage(0, 1, server_tools=False), [])})
        + _event(
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        )
        + _event(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Answer."}},
        )
        + _event("content_block_stop", {"type": "content_block_stop", "index": 0})
        # message_delta carries the cumulative usage, server tool counts included
        + _event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": _usage(searches, 30),
            },
        )
        + _event("message_stop", {"type": "message_stop"})
    )


def _claude(body: str, content_type: str) -> Claude:
    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": content_type}, content=body.encode())

    transport = httpx2.MockTransport(handle)
    kwargs: Dict[str, Any] = dict(api_key="test-key", max_retries=0)
    return Claude(
        id=_MODEL,
        client=Anthropic(http_client=httpx2.Client(transport=transport), **kwargs),
        async_client=AsyncAnthropic(http_client=httpx2.AsyncClient(transport=transport), **kwargs),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
async def test_server_tool_counts_reach_the_call_and_sum_in_details(stream, use_async):
    if stream:
        model = _claude(_stream(searches=3), "text/event-stream")
    else:
        message = _message(_usage(3, 30), [{"type": "text", "text": "Answer."}])
        model = _claude(json.dumps(message), "application/json")
    agent = Agent(model=model, db=InMemoryDb(), session_id="s", telemetry=False)
    for _ in range(2):
        if use_async:
            if stream:
                async for _ in agent.arun("Question", stream=True):  # type: ignore[union-attr]
                    pass
            else:
                await agent.arun("Question")  # type: ignore[misc]
        elif stream:
            list(agent.run("Question", stream=True))
        else:
            agent.run("Question")
    session = agent.get_session(session_id="s")
    assert session is not None and len(session.runs or []) == 2
    run = type(session.runs[-1]).from_dict(session.runs[-1].to_dict())
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    assert len(calls) == 1
    metrics = calls[0].provider_metrics or {}
    assert (metrics.get("web_search_requests"), metrics.get("web_fetch_requests")) == (3, 1)
    assert metrics["server_tool_use"] == {"web_search_requests": 3, "web_fetch_requests": 1}
    assert (calls[0].input_tokens, calls[0].output_tokens) == (700, 30)
    detail = run.metrics.details["model"][0]
    assert (detail.provider_metrics or {}).get("web_search_requests") == 3


def test_server_tool_counts_sum_across_a_runs_calls():
    from anthropic.types import ServerToolUsage, Usage

    from agno.metrics import RunMetrics, accumulate_model_metrics
    from agno.models.response import ModelResponse

    claude = Claude(id=_MODEL)
    metrics = RunMetrics()
    for searches in (3, 2):
        usage = Usage(
            input_tokens=10,
            output_tokens=1,
            server_tool_use=ServerToolUsage(web_search_requests=searches, web_fetch_requests=0),
        )
        accumulate_model_metrics(ModelResponse(response_usage=claude._get_metrics(usage)), claude, "model", metrics)
    assert [(c.provider_metrics or {}).get("web_search_requests") for c in metrics.calls or []] == [3, 2]
    assert (metrics.details["model"][0].provider_metrics or {}).get("web_search_requests") == 5


def _tool_stream(searches: int, call_id: str) -> str:
    """A streamed response that asks for the lookup tool, having run searches web searches."""
    return (
        _event("message_start", {"type": "message_start", "message": _message(_usage(0, 1, server_tools=False), [])})
        + _event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": call_id, "name": "lookup", "input": {}},
            },
        )
        + _event(
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        )
        + _event("content_block_stop", {"type": "content_block_stop", "index": 0})
        + _event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": _usage(searches, 30),
            },
        )
        + _event("message_stop", {"type": "message_stop"})
    )


def lookup() -> str:
    """Look something up."""
    return "looked up"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_each_message_and_call_keeps_its_own_count_in_a_streamed_tool_loop(use_async):
    # Summing the run's details must never change a message's or a call's own count
    bodies = [_tool_stream(3, "toolu_1"), _tool_stream(2, "toolu_2"), _stream(searches=4)]
    sent: List[int] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(1)
        body = bodies[len(sent) - 1]
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    transport = httpx2.MockTransport(handle)
    kwargs: Dict[str, Any] = dict(api_key="test-key", max_retries=0)
    model = Claude(
        id=_MODEL,
        client=Anthropic(http_client=httpx2.Client(transport=transport), **kwargs),
        async_client=AsyncAnthropic(http_client=httpx2.AsyncClient(transport=transport), **kwargs),
    )
    agent = Agent(model=model, tools=[lookup], db=InMemoryDb(), session_id="s", telemetry=False)
    if use_async:
        async for _ in agent.arun("Question", stream=True):  # type: ignore[union-attr]
            pass
    else:
        list(agent.run("Question", stream=True))
    assert len(sent) == 3
    session = agent.get_session(session_id="s")
    assert session is not None and session.runs
    for run in (session.runs[-1], type(session.runs[-1]).from_dict(session.runs[-1].to_dict())):
        searches = [
            (m.metrics.provider_metrics or {}).get("web_search_requests")
            for m in run.messages or []
            if m.role == "assistant" and m.metrics is not None
        ]
        assert searches == [3, 2, 4]
        calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
        assert [(c.provider_metrics or {}).get("web_search_requests") for c in calls] == [3, 2, 4]
        assert [c.message_id for c in calls] == [m.id for m in run.messages or [] if m.role == "assistant"]
        assert (run.metrics.details["model"][0].provider_metrics or {}).get("web_search_requests") == 9
