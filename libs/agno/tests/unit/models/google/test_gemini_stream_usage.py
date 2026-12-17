"""Gemini's stream usage is read on every chunk that reports it, so a stream cut off part-way counts
what it was sent, and a whole stream adds up to the final chunk's usage, as before.

The chunks are google-genai's own GenerateContentResponse objects, each carrying the usage so far.
"""

from types import SimpleNamespace
from typing import Any, List, Optional

import pytest
from google.genai import errors, types

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.google import Gemini
from agno.run.base import RunStatus


def _chunk(
    text: str,
    output_tokens: int,
    finish: bool = False,
    finish_reason: Optional[types.FinishReason] = None,
    prompt_tokens: int = 800,
) -> types.GenerateContentResponse:
    candidate = types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        finish_reason=finish_reason or (types.FinishReason.STOP if finish else None),
    )
    usage = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt_tokens,
        cached_content_token_count=200,
        candidates_token_count=output_tokens,
        total_token_count=prompt_tokens + output_tokens,
    )
    return types.GenerateContentResponse(candidates=[candidate], usage_metadata=usage)


def _client(chunks: List[types.GenerateContentResponse], error: Optional[Exception], *later: Any) -> Any:
    """A client whose first request streams chunks and then raises error; each later request
    streams the next list of chunks."""
    requests = [(chunks, error)] + [(more, None) for more in later]
    sent: List[int] = []

    def _next():
        sent.append(1)
        return requests[min(len(sent), len(requests)) - 1]

    def stream(**kwargs: Any):
        chunks, error = _next()
        yield from chunks
        if error is not None:
            raise error

    async def astream(**kwargs: Any):
        chunks, error = _next()

        async def generate():
            for chunk in chunks:
                yield chunk
            if error is not None:
                raise error

        return generate()

    return SimpleNamespace(
        models=SimpleNamespace(generate_content_stream=stream),
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=astream)),
    )


_OVERLOADED = errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "chunks,error,expected",
    [
        # A whole stream: the final chunk's usage, counted once
        ([_chunk("Hel", 2), _chunk("lo", 4), _chunk(".", 5, finish=True)], None, (800, 5, 200)),
        # Cut off part-way: the usage of the last chunk it was sent
        ([_chunk("Hel", 2), _chunk("lo", 4)], _OVERLOADED, (800, 4, 200)),
    ],
)
async def test_a_gemini_stream_counts_the_usage_it_was_sent(use_async, chunks, error, expected):
    model = Gemini(id="gemini-3.5-flash-lite")
    model.client = _client(chunks, error)  # type: ignore[assignment]
    agent = Agent(model=model, db=InMemoryDb(), session_id="s", telemetry=False)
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
    assert run.status == (RunStatus.completed if error is None else RunStatus.error)
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    assert [(c.input_tokens, c.output_tokens, c.cache_read_tokens) for c in calls] == [expected]
    detail = run.metrics.details["model"][0]
    assert (detail.input_tokens, detail.output_tokens, detail.cache_read_tokens) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_malformed_function_call_retried_with_guidance_counts_its_final_chunk(use_async):
    # The final chunk of the failed attempt carries its full usage and finishes with
    # MALFORMED_FUNCTION_CALL, which the parser raises on to retry with guidance: its usage is read
    # before the parse, so the failed attempt is counted in full, and the retry is its own call
    failed = [
        _chunk("Hel", 2),
        _chunk("", 9, finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL),
    ]
    retry = [_chunk("Answer", 3, prompt_tokens=850), _chunk(".", 4, finish=True, prompt_tokens=850)]
    model = Gemini(id="gemini-3.5-flash-lite")
    model.client = _client(failed, None, retry)  # type: ignore[assignment]
    agent = Agent(model=model, db=InMemoryDb(), session_id="s", telemetry=False)
    if use_async:
        async for _ in agent.arun("Question", stream=True):  # type: ignore[union-attr]
            pass
    else:
        list(agent.run("Question", stream=True))
    session = agent.get_session(session_id="s")
    assert session is not None and session.runs
    run = type(session.runs[-1]).from_dict(session.runs[-1].to_dict())
    assert run.status == RunStatus.completed
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    assert [(c.input_tokens, c.output_tokens, c.cache_read_tokens) for c in calls] == [(800, 9, 200), (850, 4, 200)]
    assert calls[0].message_id is None and calls[1].message_id is not None
    assert len({c.call_id for c in calls}) == 2
    detail = run.metrics.details["model"][0]
    assert (detail.input_tokens, detail.output_tokens, detail.cache_read_tokens) == (1650, 13, 400)
