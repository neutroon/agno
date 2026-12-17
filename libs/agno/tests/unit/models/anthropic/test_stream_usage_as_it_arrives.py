"""Claude's stream usage is read as Anthropic sends it, so a stream cut off part-way counts what it
was sent, and a whole stream adds up to the API's final usage exactly.

The streams are the Anthropic SDK's own: the SDK parses SSE bytes served by a mock transport, so
every event is the SDK's type (RawMessageStartEvent, RawMessageDeltaEvent, ParsedMessageStopEvent,
and their beta twins), in the order the API sends them.
"""

import json
from typing import Any, Dict, List, Optional, Tuple

import httpx2
import pytest
from anthropic import Anthropic, AsyncAnthropic

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.metrics import MessageMetrics, StreamedUsage
from agno.models.anthropic.claude import Claude, _ClaudeStreamUsage
from agno.run.base import RunStatus

_MODEL = "claude-haiku-5-5"
_START_USAGE = {
    "input_tokens": 1200,
    "cache_creation_input_tokens": 300,
    "cache_read_input_tokens": 5000,
    "output_tokens": 1,
}


def _event(name: str, data: Dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def _start() -> str:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": _MODEL,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": _START_USAGE,
    }
    return _event("message_start", {"type": "message_start", "message": message})


def _text(text: str) -> str:
    return _event(
        "content_block_start",
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    ) + _event(
        "content_block_delta",
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
    )


def _block_stop() -> str:
    return _event("content_block_stop", {"type": "content_block_stop", "index": 0})


def _delta(usage: Dict[str, Any], stop_reason: Optional[str] = "end_turn") -> str:
    data = {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": usage}
    return _event("message_delta", data)


def _stop() -> str:
    return _event("message_stop", {"type": "message_stop"})


def _overloaded() -> str:
    return _event("error", {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})


# Anthropic sends the output so far on message_delta; newer responses repeat the input and cache
# counts there too, which must replace rather than add to the message_start ones
_DELTA_OUTPUT_ONLY = {"output_tokens": 42}
_DELTA_REPEATING_INPUT = {
    "input_tokens": 1200,
    "cache_creation_input_tokens": 300,
    "cache_read_input_tokens": 5000,
    "output_tokens": 42,
}
# What the API reports as the message's final usage
_FINAL = (1200, 42, 5000, 300)

STREAMS: Dict[str, Tuple[str, Optional[Tuple[int, int, int, int]]]] = {
    "complete": (_start() + _text("Hello") + _block_stop() + _delta(_DELTA_OUTPUT_ONLY) + _stop(), _FINAL),
    "complete, the delta repeating the input": (
        _start() + _text("Hello") + _block_stop() + _delta(_DELTA_REPEATING_INPUT) + _stop(),
        _FINAL,
    ),
    # Cut off after message_start and some text: its input and cache usage is counted
    "cut after start and text": (_start() + _text("Hel") + _overloaded(), (1200, 1, 5000, 300)),
    # Cut off after a message_delta: the output it reported is counted too
    "cut after a delta": (
        _start() + _text("Hello") + _block_stop() + _delta(_DELTA_OUTPUT_ONLY) + _overloaded(),
        _FINAL,
    ),
}


def _handler(body: str):
    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    return handle


def _claude(body: str, beta: bool) -> Claude:
    transport = httpx2.MockTransport(_handler(body))
    kwargs: Dict[str, Any] = dict(api_key="test-key", max_retries=0)
    return Claude(
        id=_MODEL,
        betas=["context-management-2025-06-27"] if beta else None,
        client=Anthropic(http_client=httpx2.Client(transport=transport), **kwargs),
        async_client=AsyncAnthropic(http_client=httpx2.AsyncClient(transport=transport), **kwargs),
    )


def _usage(run: Any) -> List[Tuple[int, int, int, int]]:
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    return [(c.input_tokens, c.output_tokens, c.cache_read_tokens, c.cache_write_tokens) for c in calls]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", list(STREAMS))
@pytest.mark.parametrize("beta", [False, True])
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_claude_stream_counts_the_usage_it_was_sent(name, beta, use_async):
    body, expected = STREAMS[name]
    agent = Agent(model=_claude(body, beta), db=InMemoryDb(), session_id="s", telemetry=False)
    try:
        if use_async:
            async for _ in agent.arun("Question", stream=True):  # type: ignore[union-attr]
                pass
        else:
            list(agent.run("Question", stream=True))
    except Exception:
        pass
    session = agent.get_session(session_id="s")
    assert session is not None and session.runs
    run = type(session.runs[-1]).from_dict(session.runs[-1].to_dict())
    assert run.status == (RunStatus.completed if name.startswith("complete") else RunStatus.error)
    # One call, with the usage the API reported up to where the stream stopped
    assert _usage(run) == [expected]
    detail = run.metrics.details["model"][0]
    assert (detail.input_tokens, detail.output_tokens, detail.cache_read_tokens, detail.cache_write_tokens) == expected
    assert run.metrics.input_tokens == expected[0] and run.metrics.output_tokens == expected[1]
    assert run.metrics.total_tokens == expected[0] + expected[1]


def test_the_increments_add_up_to_the_final_usage_of_the_sdk_events():
    # Parsed by the SDK's own stream, event by event: the increments sum to the final usage
    from anthropic.lib.streaming import MessageStream

    body = _start() + _text("Hello") + _block_stop() + _delta(_DELTA_REPEATING_INPUT) + _stop()
    claude = _claude(body, beta=False)
    with claude.get_client().messages.stream(
        model=_MODEL, max_tokens=10, messages=[{"role": "user", "content": "Q"}]
    ) as stream:
        assert isinstance(stream, MessageStream)
        events = list(stream)
    assert [type(e).__name__ for e in events if e.type.startswith("message")] == [
        "RawMessageStartEvent",
        "RawMessageDeltaEvent",
        "ParsedMessageStopEvent",
    ]
    reader = _ClaudeStreamUsage(claude)
    total = MessageMetrics()
    for event in events:
        increment = reader.read(event)
        if increment is not None:
            total += increment
    final = events[-1].message.usage
    assert (total.input_tokens, total.output_tokens, total.cache_read_tokens, total.cache_write_tokens) == (
        final.input_tokens,
        final.output_tokens,
        final.cache_read_input_tokens,
        final.cache_creation_input_tokens,
    )


def test_streamed_usage_sends_numbers_as_increments_and_other_values_as_they_are():
    increments = StreamedUsage()
    first = increments.increment(
        MessageMetrics(input_tokens=10, cost=0.2, provider_metrics={"tier": "standard", "n": 1})
    )
    second = increments.increment(
        MessageMetrics(input_tokens=10, output_tokens=5, cost=0.5, provider_metrics={"tier": "priority", "n": 3})
    )
    total = first + second
    assert (total.input_tokens, total.output_tokens) == (10, 5) and total.cost == pytest.approx(0.5)
    assert total.provider_metrics == {"tier": "priority", "n": 3}


def test_an_event_whose_parse_raises_still_counts_its_usage(monkeypatch):
    # Claude's parser catches its own errors today; the usage is read from the raw event before the
    # parse all the same, so an error there could not drop it
    body = _start() + _text("Hello") + _block_stop() + _delta(_DELTA_OUTPUT_ONLY) + _stop()
    claude = _claude(body, beta=False)
    with claude.get_client().messages.stream(
        model=_MODEL, max_tokens=10, messages=[{"role": "user", "content": "Q"}]
    ) as stream:
        start = next(e for e in stream if e.type == "message_start")

    def broken(*args, **kwargs):
        raise ValueError("unreadable event")

    monkeypatch.setattr(claude, "_parse_provider_response_delta", broken)
    responses = claude._with_streamed_usage(start, _ClaudeStreamUsage(claude))
    first = next(responses)
    assert first.response_usage is not None
    assert (first.response_usage.input_tokens, first.response_usage.cache_read_tokens) == (1200, 5000)
    with pytest.raises(ValueError):
        next(responses)
