"""A grounded Gemini request carries the number of its Google Search queries on its own usage record,
provider_metrics["web_search_queries"], so billing reads it from the call, never from the stored
messages. A request's queries are the order-preserving distinct union of every list it reported
(union_search_queries), the same list as its message's citations, whatever the shape of the
streamed lists. Counted once per request: streamed or not, whole, cut or retried. Its one limit: an
identical query run twice within one request counts once.

The responses are google-genai's own GenerateContentResponse objects with GroundingMetadata.
"""

from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import pytest
from google.genai import errors, types

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.google import Gemini
from agno.run.base import RunStatus

_KEY = "web_search_queries"


def _response(
    text: str,
    output_tokens: int,
    queries: Optional[List[str]] = None,
    finish: bool = False,
    usage: bool = True,
) -> types.GenerateContentResponse:
    candidate = types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        finish_reason=types.FinishReason.STOP if finish else None,
        grounding_metadata=types.GroundingMetadata(
            web_search_queries=queries,
            grounding_chunks=[types.GroundingChunk(web=types.GroundingChunkWeb(uri="https://example.com", title="Ex"))],
        )
        if queries is not None
        else None,
    )
    usage_metadata = (
        types.GenerateContentResponseUsageMetadata(
            prompt_token_count=500, candidates_token_count=output_tokens, total_token_count=500 + output_tokens
        )
        if usage
        else None
    )
    return types.GenerateContentResponse(candidates=[candidate], usage_metadata=usage_metadata)


_OVERLOADED = errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})

# Each request: (the whole response or the stream's chunks, an error raised after them)
_Request = Tuple[Any, Optional[Exception]]


def _client(*requests: _Request) -> Any:
    sent: List[int] = []

    def _next() -> _Request:
        sent.append(1)
        return requests[min(len(sent), len(requests)) - 1]

    def generate(**kwargs: Any):
        response, error = _next()
        if error is not None:
            raise error
        return response

    async def agenerate(**kwargs: Any):
        return generate(**kwargs)

    def stream(**kwargs: Any):
        chunks, error = _next()
        yield from chunks
        if error is not None:
            raise error

    async def astream(**kwargs: Any):
        chunks, error = _next()

        async def chunks_then_error():
            for chunk in chunks:
                yield chunk
            if error is not None:
                raise error

        return chunks_then_error()

    return SimpleNamespace(
        models=SimpleNamespace(generate_content=generate, generate_content_stream=stream),
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=agenerate, generate_content_stream=astream)),
    )


async def _run(model: Gemini, stream: bool, use_async: bool) -> Any:
    agent = Agent(model=model, db=InMemoryDb(), session_id="s", telemetry=False)
    try:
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
    except Exception:
        pass
    session = agent.get_session(session_id="s")
    assert session is not None and session.runs
    return type(session.runs[-1]).from_dict(session.runs[-1].to_dict())


def _counts(run: Any) -> List[int]:
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    return [(c.provider_metrics or {}).get(_KEY, 0) for c in calls]


def _assert_details_sum(run: Any) -> None:
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    detail = run.metrics.details["model"][0]
    assert (detail.provider_metrics or {}).get(_KEY, 0) == sum(_counts(run))
    assert detail.input_tokens == sum(c.input_tokens for c in calls)
    assert detail.output_tokens == sum(c.output_tokens for c in calls)


def _assert_counts_match_citations(run: Any) -> None:
    # Each call that produced a message counts exactly its message's citations
    messages = {m.id: m for m in run.messages or []}
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model" and c.message_id in messages]
    for call in calls:
        citations = messages[call.message_id].citations
        assert (call.provider_metrics or {}).get(_KEY, 0) == len(
            (citations.search_queries if citations else None) or []
        )


def _model(*requests: _Request, **kwargs: Any) -> Gemini:
    model = Gemini(id="gemini-3.5-flash-lite", **kwargs)
    model.client = _client(*requests)  # type: ignore[assignment]
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_grounded_request_carries_its_distinct_query_count(use_async):
    # The same rule as a stream's: a query listed twice is one query, as in the citations
    response = _response("Answer.", 20, queries=["a", "b", "a"], finish=True)
    run = await _run(_model((response, None)), stream=False, use_async=use_async)
    assert run.status == RunStatus.completed
    assert _counts(run) == [2]
    _assert_details_sum(run)
    _assert_counts_match_citations(run)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_retried_grounded_request_counts_each_attempt(use_async):
    # Not streamed: the failed request returned nothing, so it carries no queries
    model = _model((None, _OVERLOADED), (_response("Answer.", 20, queries=["q1", "q2"], finish=True), None))
    model.retries = 1
    model.delay_between_retries = 0
    run = await _run(model, stream=False, use_async=use_async)
    assert run.status == RunStatus.completed
    assert _counts(run) == [2]
    _assert_details_sum(run)
    _assert_counts_match_citations(run)


_STREAMS = {
    # The grounding metadata on the final chunk only
    "final chunk": ([_response("Ans", 3), _response("wer.", 9, queries=["q1", "q2"], finish=True)], None, [2]),
    # Each list the request's whole list so far, repeated on chunks with and without usage
    "snapshot growth": (
        [
            _response("A", 1, queries=["q1"]),
            _response("n", 2, queries=["q1", "q2"], usage=False),
            _response("s", 3, queries=["q1", "q2"]),
            _response("wer.", 9, queries=["q1", "q2", "q3"], finish=True),
        ],
        None,
        [3],
    ),
    # Each list only the chunk's new queries
    "per-chunk lists": (
        [_response("Ans", 3, queries=["q1", "q2"]), _response("wer.", 9, queries=["q3"], finish=True)],
        None,
        [3],
    ),
    # Disjoint lists, as continuation hops report them
    "disjoint lists": (
        [_response("Ans", 3, queries=["a", "b"]), _response("wer.", 9, queries=["c", "d"], finish=True)],
        None,
        [4],
    ),
    "shorter repeat": (
        [_response("Ans", 3, queries=["a", "b"]), _response("wer.", 9, queries=["a"], finish=True)],
        None,
        [2],
    ),
    # A query listed twice is one query (the rule's one limit)
    "repeat inside a list": ([_response("Answer.", 9, queries=["a", "b", "a"], finish=True)], None, [2]),
    # A later chunk whose grounding metadata lists no queries keeps the count
    "empty later list": (
        [_response("Ans", 3, queries=["q1", "q2"]), _response("wer.", 9, queries=[], finish=True)],
        None,
        [2],
    ),
    # Cut: the union it received
    "cut": (
        [_response("A", 1, queries=["q1", "q2"]), _response("n", 2, queries=["q3"], usage=False)],
        _OVERLOADED,
        [3],
    ),
    "cut after grounding without usage": (
        [_response("Ans", 3), _response("w", 5, queries=["q1", "q2"], usage=False)],
        _OVERLOADED,
        [2],
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("name", list(_STREAMS))
@pytest.mark.parametrize("on_completion", [True, False])
async def test_a_grounded_stream_counts_the_union_of_its_queries(use_async, name, on_completion):
    chunks, error, expected = _STREAMS[name]
    model = _model((chunks, error), collect_metrics_on_completion=on_completion)
    run = await _run(model, stream=True, use_async=use_async)
    assert run.status == (RunStatus.error if error else RunStatus.completed)
    assert _counts(run) == expected
    _assert_details_sum(run)
    _assert_counts_match_citations(run)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("on_completion", [True, False])
async def test_a_retried_grounded_stream_counts_each_attempt_as_its_own_call(use_async, on_completion):
    # The failed attempt ran one query before it was cut; the retry is a new request with its own
    # count, the same query again included
    failed = [_response("Ans", 3, queries=["q1"])]
    retry = [_response("Answer", 4), _response(".", 9, queries=["q1", "q2"], finish=True)]
    model = _model((failed, _OVERLOADED), (retry, None), collect_metrics_on_completion=on_completion)
    model.retries = 1
    model.delay_between_retries = 0
    run = await _run(model, stream=True, use_async=use_async)
    assert run.status == RunStatus.completed
    assert _counts(run) == [1, 2]
    _assert_details_sum(run)
    _assert_counts_match_citations(run)


def _malformed(output_tokens: int, queries: List[str]) -> types.GenerateContentResponse:
    response = _response("", output_tokens, queries=queries)
    response.candidates[0].finish_reason = types.FinishReason.MALFORMED_FUNCTION_CALL  # type: ignore[index]
    return response


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_malformed_function_call_keeps_its_usage_as_its_own_call(use_async):
    # The provider billed the request that ended with MALFORMED_FUNCTION_CALL: its tokens and its
    # two queries are counted as their own call, then the guidance retry is counted on its own
    first = _malformed(15, ["weather cairo", "cairo forecast"])
    retry = _response("Answer.", 20, queries=["weather cairo"], finish=True)
    run = await _run(_model((first, None), (retry, None)), stream=False, use_async=use_async)
    assert run.status == RunStatus.completed
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    assert [(c.input_tokens, c.output_tokens) for c in calls] == [(500, 15), (500, 20)]
    assert _counts(run) == [2, 1]
    assistant = [m for m in run.messages if m.role == "assistant"]
    assert calls[0].message_id is None and calls[1].message_id == assistant[-1].id
    _assert_details_sum(run)
    assert run.metrics.input_tokens == 1000 and run.metrics.output_tokens == 35


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_malformed_function_call_without_run_metrics_stays_on_its_message(use_async):
    # Called outside a run, the failed request's usage is added to the assistant message the retry
    # fills, so the message holds both requests' tokens and queries
    from agno.models.message import Message

    model = _model(
        (_malformed(15, ["weather cairo", "cairo forecast"]), None),
        (_response("Answer.", 20, queries=["weather cairo"], finish=True), None),
    )
    messages = [Message(role="user", content="Question")]
    if use_async:
        await model.aresponse(messages=messages)
    else:
        model.response(messages=messages)
    assistant = [m for m in messages if m.role == "assistant"]
    assert len(assistant) == 1
    metrics = assistant[0].metrics
    assert metrics is not None
    assert (metrics.input_tokens, metrics.output_tokens) == (1000, 35)
    assert (metrics.provider_metrics or {}).get(_KEY) == 3


_TRAILING_USAGE = types.GenerateContentResponse(
    usage_metadata=types.GenerateContentResponseUsageMetadata(
        prompt_token_count=500, candidates_token_count=11, total_token_count=511
    )
)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("on_completion", [True, False])
async def test_a_trailing_usage_only_chunk_keeps_each_modes_token_semantics(use_async, on_completion):
    chunks = [_response("Ans", 3), _response("wer.", 9, queries=["q1", "q2"], finish=True), _TRAILING_USAGE]
    model = _model((chunks, None), collect_metrics_on_completion=on_completion)
    run = await _run(model, stream=True, use_async=use_async)
    assert run.status == RunStatus.completed
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    tokens = [(c.input_tokens, c.output_tokens, c.total_tokens) for c in calls]
    # Both expected values were measured on the upstream base
    if on_completion:
        # The usage so far: the last report, on the usage-only chunk, is the request's usage
        assert tokens == [(500, 11, 511)]
    else:
        # Upstream's per-chunk sums: the chunks with candidates only, the trailing usage-only chunk
        # adds nothing
        assert tokens == [(1000, 12, 1012)]
    assert _counts(run) == [2]
    _assert_details_sum(run)
    _assert_counts_match_citations(run)


def test_page_tokens_of_url_context_are_counted_as_input():
    """Google counts what a built-in tool read apart from the prompt, and bills it as input."""
    from google.genai.types import GenerateContentResponseUsageMetadata

    usage = GenerateContentResponseUsageMetadata(
        prompt_token_count=27, tool_use_prompt_token_count=10309, candidates_token_count=45, total_token_count=10381
    )
    metrics = Gemini(id="gemini-test", api_key="k")._get_metrics(usage)
    assert (metrics.input_tokens, metrics.output_tokens, metrics.total_tokens) == (10336, 45, 10381)
