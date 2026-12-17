"""Every provider request whose usage a run counts is logged in RunMetrics.calls, where it is counted.

The calls add up to the run's details for every model type on every path: a tool loop, a failed
fallback attempt, a run-level retry, a stream stopped by an error, a cancel or a disconnect, an
output model, a compaction fold, a continued run and a fork. A streamed request stopped part-way
counts the usage it received before it stopped.
"""

import asyncio
import json
from typing import Any, AsyncIterator, Iterator, List, Union

import pytest

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.exceptions import ModelProviderError, ModelRateLimitError, RunCancelledException
from agno.metrics import MessageMetrics
from agno.models.base import Model
from agno.models.fallback import FallbackConfig
from agno.models.message import Message
from agno.models.response import ModelResponse, ModelResponseEvent
from agno.run.agent import RunOutput
from agno.run.base import RunStatus
from agno.team import Team


def _lookup() -> str:
    """Look something up."""
    return "looked up"


class _ScriptedModel(Model):
    """Each model call plays the next request of the script, a list of chunks:
    ('usage', (input, output)), ('tool', name or (name, arguments)), ('reasoning', text),
    ('content', text),
    ('raise', message), ('rate_limit', message), ('guidance', message) for a retry with guidance, ('cancel', None) for a run cancel raised inside the stream, or ('wait', seconds).
    It records the messages each call was sent."""

    def __init__(self, model_id: str, requests: List[List[tuple]]):
        super().__init__(id=model_id, name=model_id, provider=f"provider-{model_id}")
        self.retries = 0
        self._requests = list(requests)
        self.sent: List[List[Message]] = []

    def _next_request(self, messages: List[Message]) -> List[tuple]:
        self.sent.append(list(messages))
        return self._requests[min(len(self.sent) - 1, len(self._requests) - 1)]

    def _chunk(self, item: tuple) -> ModelResponse:
        kind, value = item
        if kind == "raise":
            raise ModelProviderError(value, model_name=self.id, model_id=self.id, status_code=503)
        if kind == "guidance":
            from agno.exceptions import RetryableModelProviderError

            error = RetryableModelProviderError(value)
            error.original_error = value
            error.retry_guidance_message = "Try again."
            raise error
        if kind == "rate_limit":
            raise ModelRateLimitError(value, model_name=self.id, model_id=self.id)
        if kind == "usage":
            usage = MessageMetrics(input_tokens=value[0], output_tokens=value[1], total_tokens=sum(value))
            return ModelResponse(role="assistant", response_usage=usage)
        if kind == "cancel":
            raise RunCancelledException()
        if kind == "reasoning":
            return ModelResponse(role="assistant", reasoning_content=value)
        if kind == "tool":
            # A tool name, or (name, arguments)
            name, arguments = value if isinstance(value, tuple) else (value, {})
            response = ModelResponse(role="assistant")
            response.tool_calls = [
                {
                    "id": f"tc-{self.id}-{len(self.sent)}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ]
            return response
        response = ModelResponse(role="assistant", content=value)
        response.event = ModelResponseEvent.assistant_response.value
        return response

    def _whole(self, messages: List[Message]) -> ModelResponse:
        whole = ModelResponse(role="assistant", response_usage=MessageMetrics())
        for item in self._next_request(messages):
            if item[0] == "wait":
                continue
            chunk = self._chunk(item)
            if chunk.response_usage is not None:
                whole.response_usage += chunk.response_usage  # type: ignore[operator]
            if chunk.tool_calls:
                whole.tool_calls = chunk.tool_calls
            if chunk.content:
                whole.content = chunk.content
                whole.event = chunk.event
        return whole

    def invoke(self, *a, messages: List[Message], **k):
        return self._whole(messages)

    async def ainvoke(self, *a, messages: List[Message], **k):
        return self._whole(messages)

    def invoke_stream(self, *a, messages: List[Message], **k) -> Iterator[ModelResponse]:
        for item in self._next_request(messages):
            if item[0] != "wait":
                yield self._chunk(item)

    async def ainvoke_stream(self, *a, messages: List[Message], **k) -> AsyncIterator[ModelResponse]:
        for item in self._next_request(messages):
            if item[0] == "wait":
                await asyncio.sleep(item[1])
                continue
            yield self._chunk(item)

    def parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()


_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "audio_input_tokens",
    "audio_output_tokens",
    "audio_total_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
)


def _entity(kind: str, model: Model, db: Any = None, **kwargs: Any) -> Union[Agent, Team]:
    common: dict = dict(model=model, db=db or InMemoryDb(), session_id="s", telemetry=False, **kwargs)
    if kind == "agent":
        return Agent(**common)
    member = Agent(name="Helper", id="helper", model=_ScriptedModel("member", [[("content", "Hi.")]]), telemetry=False)
    return Team(members=[member], **common)


def _stored_run(entity: Union[Agent, Team]) -> Any:
    session = entity.get_session(session_id="s")
    assert session is not None and session.runs
    # Read back through its dict, as a stored row is
    run = session.runs[-1]
    return type(run).from_dict(run.to_dict())


def _assert_calls_add_up(run: Any) -> List[Any]:
    """The run's calls add up to its details for every model type; each call has its own id."""
    metrics = run.metrics
    calls = metrics.calls or []
    assert len({call.call_id for call in calls}) == len(calls)
    details = metrics.details or {}
    assert {call.model_type for call in calls} <= set(details)
    for model_type, entries in details.items():
        for entry in entries:
            mine = [c for c in calls if (c.model_type, c.provider, c.id) == (model_type, entry.provider, entry.id)]
            assert mine, (model_type, entry.id)
            for field in _TOKEN_FIELDS:
                assert sum(getattr(c, field) for c in mine) == getattr(entry, field), (model_type, field)
            assert sum(c.cost or 0 for c in mine) == (entry.cost or 0)
    for field in _TOKEN_FIELDS:
        assert sum(getattr(c, field) for c in calls) == getattr(metrics, field), field
    return calls


def _model_calls(run: Any, model_type: str = "model") -> List[Any]:
    return [call for call in run.metrics.calls or [] if call.model_type == model_type]


def _run(entity: Union[Agent, Team], stream: bool, question: str = "Question") -> None:
    if stream:
        list(entity.run(question, stream=True))
    else:
        entity.run(question)


async def _arun(entity: Union[Agent, Team], stream: bool, question: str = "Question") -> None:
    if stream:
        async for _ in entity.arun(question, stream=True):  # type: ignore[union-attr]
            pass
    else:
        await entity.arun(question)  # type: ignore[misc]


async def _run_either(entity: Union[Agent, Team], stream: bool, use_async: bool) -> None:
    if use_async:
        await _arun(entity, stream)
    else:
        _run(entity, stream)


_MODES = [(stream, use_async) for stream in (False, True) for use_async in (False, True)]


# --- a run and its tool loop: one call per request, identified by its assistant message ---


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize("stream,use_async", _MODES)
async def test_a_tool_loop_logs_one_call_per_request(kind, stream, use_async):
    model = _ScriptedModel("m", [[("usage", (10, 2)), ("tool", "_lookup")], [("usage", (20, 3)), ("content", "Done.")]])
    entity = _entity(kind, model, tools=[_lookup])
    await _run_either(entity, stream, use_async)
    run = _stored_run(entity)
    _assert_calls_add_up(run)
    calls = _model_calls(run)
    assert len(calls) == len(model.sent) == 2
    assert [(c.input_tokens, c.output_tokens) for c in calls] == [(10, 2), (20, 3)]
    # Each call is identified by the assistant message it produced
    assistant_ids = [m.id for m in run.messages if m.role == "assistant"]
    assert [c.call_id for c in calls] == [c.message_id for c in calls] == assistant_ids


def test_calls_round_trip_and_rows_without_calls_load():
    from agno.metrics import ModelCall, RunMetrics

    metrics = RunMetrics(
        input_tokens=5,
        calls=[ModelCall(model_type="model", call_id="c1", message_id="c1", id="m", provider="p", input_tokens=5)],
    )
    data = metrics.to_dict()
    assert data["calls"] == [
        {"model_type": "model", "call_id": "c1", "message_id": "c1", "id": "m", "provider": "p", "input_tokens": 5}
    ]
    assert RunMetrics.from_dict(data).calls == metrics.calls
    assert "calls" not in RunMetrics().to_dict()
    assert RunMetrics.from_dict({"input_tokens": 3}).calls is None


def test_calls_are_not_carried_into_session_metrics():
    from agno.metrics import ModelCall, RunMetrics, SessionMetrics

    run = RunMetrics(input_tokens=5, calls=[ModelCall(model_type="model", call_id="c1", id="m", input_tokens=5)])
    session = SessionMetrics()
    session.accumulate_from_run(run)
    assert "calls" not in session.to_dict() and not hasattr(session, "calls")


def test_merged_run_metrics_keep_every_call():
    from agno.metrics import ModelCall, RunMetrics, merge_background_metrics

    def counted(call_id: str, tokens: int, model_type: str = "model") -> RunMetrics:
        from agno.metrics import accumulate_model_metrics

        metrics = RunMetrics()
        usage = MessageMetrics(input_tokens=tokens, total_tokens=tokens)
        accumulate_model_metrics(
            ModelResponse(response_usage=usage), _ScriptedModel("m", []), model_type, metrics, message_id=call_id
        )
        return metrics

    total = counted("a", 1) + counted("b", 2)
    assert [c.call_id for c in total.calls or []] == ["a", "b"]
    merged = counted("c", 3)
    merge_background_metrics(merged, [counted("d", 4, "memory_model")])
    _assert_calls_add_up(type("R", (), {"metrics": merged})())
    _assert_calls_add_up(type("R", (), {"metrics": total})())
    assert isinstance((merged.calls or [])[1], ModelCall)

    from agno.metrics import accumulate_eval_metrics

    evaluated = counted("e", 5)
    accumulate_eval_metrics(counted("f", 6), evaluated, prefix="eval")
    _assert_calls_add_up(type("R", (), {"metrics": evaluated})())
    assert [(c.call_id, c.model_type) for c in evaluated.calls or []] == [("e", "model"), ("f", "eval_model")]


# --- a failed fallback attempt ---


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize("stream,use_async", _MODES)
async def test_a_failed_fallback_attempt_logs_its_completed_calls(kind, stream, use_async):
    primary = _ScriptedModel("primary", [[("raise", "primary down")]])
    first = _ScriptedModel("first", [[("usage", (100, 10)), ("tool", "_lookup")], [("raise", "first down")]])
    second = _ScriptedModel("second", [[("usage", (7, 3)), ("content", "Answer.")]])
    entity = _entity(kind, primary, tools=[_lookup], fallback_config=FallbackConfig(on_error=[first, second]))
    await _run_either(entity, stream, use_async)
    run = _stored_run(entity)
    assert run.status == RunStatus.completed
    _assert_calls_add_up(run)
    # The first fallback's completed request is counted, though its attempt failed
    counted = [(c.id, c.input_tokens) for c in _model_calls(run)]
    assert counted == [("first", 100), ("second", 7)]


# --- a run-level retry ---


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize("stream,use_async", _MODES)
async def test_a_retried_run_logs_every_attempts_calls(kind, stream, use_async):
    model = _ScriptedModel(
        "m",
        [[("usage", (100, 10)), ("tool", "_lookup")], [("raise", "down")], [("usage", (7, 3)), ("content", "Answer.")]],
    )
    entity = _entity(kind, model, tools=[_lookup], retries=1, delay_between_retries=0)
    await _run_either(entity, stream, use_async)
    run = _stored_run(entity)
    assert run.status == RunStatus.completed
    _assert_calls_add_up(run)
    assert [c.input_tokens for c in _model_calls(run)] == [100, 7]


# --- a streamed request retried by the model ---


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("failure", ["raise", "guidance"])
async def test_a_retried_stream_logs_each_attempt_as_its_own_call(kind, use_async, failure):
    # Each attempt is its own provider request, priced on its own: the failed one is not merged
    # into the retry that answered
    model = _ScriptedModel(
        "m",
        [
            [("usage", (150, 0)), ("content", "Partial"), (failure, "overloaded")],
            [("usage", (150, 0)), ("usage", (0, 5)), ("content", "Answer.")],
        ],
    )
    model.retries = 1
    model.delay_between_retries = 0
    entity = _entity(kind, model)
    await _run_either(entity, True, use_async)
    run = _stored_run(entity)
    assert run.status == RunStatus.completed
    _assert_calls_add_up(run)
    calls = _model_calls(run)
    assert [(c.input_tokens, c.output_tokens) for c in calls] == [(150, 0), (150, 5)]
    assistant_ids = [m.id for m in run.messages if m.role == "assistant"]
    assert calls[0].message_id is None and calls[1].message_id == assistant_ids[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("with_run", [False, True])
async def test_a_retried_stream_without_run_metrics_keeps_both_attempts_usage_on_its_message(use_async, with_run):
    # Called directly, with no run to log calls to, the failed attempt's usage is not dropped: it
    # adds up with the retry's in the assistant message's metrics, as before
    model = _ScriptedModel(
        "m",
        [
            [("usage", (150, 0)), ("content", "Partial"), ("raise", "overloaded")],
            [("usage", (150, 0)), ("usage", (0, 5)), ("content", "Answer.")],
        ],
    )
    model.retries = 1
    model.delay_between_retries = 0
    messages = [Message(role="user", content="Question")]
    # No run at all, or a run without metrics
    kwargs: dict = {"run_response": RunOutput(run_id="r")} if with_run else {}
    if use_async:
        async for _ in model.aresponse_stream(messages=messages, **kwargs):
            pass
    else:
        for _ in model.response_stream(messages=messages, **kwargs):
            pass
    assert len(model.sent) == 2
    assistant = [m for m in messages if m.role == "assistant"]
    assert len(assistant) == 1 and assistant[0].metrics is not None
    metrics = assistant[0].metrics
    assert (metrics.input_tokens, metrics.output_tokens, metrics.total_tokens) == (300, 5, 305)
    # Timed from the first attempt, as before
    assert metrics.duration is not None and metrics.time_to_first_token is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_retried_attempt_without_usage_logs_no_call(use_async):
    # The second attempt fails before any usage: only the attempts that reported usage are calls
    model = _ScriptedModel(
        "m",
        [
            [("usage", (150, 0)), ("raise", "overloaded")],
            [("raise", "overloaded")],
            [("usage", (150, 5)), ("content", "Answer.")],
        ],
    )
    model.retries = 2
    model.delay_between_retries = 0
    entity = _entity("agent", model)
    await _run_either(entity, True, use_async)
    run = _stored_run(entity)
    assert run.status == RunStatus.completed and len(model.sent) == 3
    _assert_calls_add_up(run)
    assert [(c.input_tokens, c.output_tokens) for c in _model_calls(run)] == [(150, 0), (150, 5)]


# --- a request that fails before reporting usage ---


def _rate_limited_entity(kind: str) -> Union[Agent, Team]:
    primary = _ScriptedModel("primary", [[("rate_limit", "rate limited")]])
    fallback = _ScriptedModel("fallback", [[("usage", (12, 2)), ("content", "Answer.")]])
    return _entity(kind, primary, fallback_config=FallbackConfig(on_rate_limit=[fallback]))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_request_without_usage_logs_no_call_streamed_or_not(kind, use_async):
    # A 429 before the first chunk reports no usage: like the request that is not streamed, the
    # streamed one logs no call, and the run's calls are the fallback's alone
    logged = []
    for stream in (False, True):
        entity = _rate_limited_entity(kind)
        await _run_either(entity, stream, use_async)
        run = _stored_run(entity)
        assert run.status == RunStatus.completed
        _assert_calls_add_up(run)
        logged.append([(c.model_type, c.id, c.input_tokens, c.output_tokens) for c in run.metrics.calls or []])
        assert all(c.id != "primary" for c in run.metrics.calls or [])
        assert "primary" not in {e.id for e in (run.metrics.details or {}).get("model", [])}
    assert logged[0] == logged[1] == [("model", "fallback", 12, 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_reported_zero_usage_is_still_a_call(use_async):
    # No usage (None) is not a call; a usage chunk that reports zero tokens is one
    model = _ScriptedModel("m", [[("usage", (0, 0)), ("content", "Answer.")]])
    entity = _entity("agent", model)
    await _run_either(entity, True, use_async)
    run = _stored_run(entity)
    _assert_calls_add_up(run)
    assert [(c.input_tokens, c.output_tokens) for c in _model_calls(run)] == [(0, 0)]


# --- a stream stopped part-way: an error, a cancel, a disconnect ---

# The request reports its input tokens in its first chunk, as Anthropic's message_start does
_FAILS_MID_STREAM = [[("usage", (50, 0)), ("content", "Partial"), ("raise", "connection reset")]]
_STREAMS_SLOWLY = [[("usage", (50, 0)), ("content", "Partial"), ("content", " answer"), ("usage", (0, 5))]]


def _assert_partial_usage_counted(entity: Union[Agent, Team]) -> None:
    run = _stored_run(entity)
    _assert_calls_add_up(run)
    calls = _model_calls(run)
    assert [(c.input_tokens, c.output_tokens) for c in calls] == [(50, 0)]
    # The stopped request stored no message of its own: its call has its own id
    assert calls[0].message_id is None and calls[0].call_id


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_stream_error_counts_the_usage_received(kind, use_async):
    entity = _entity(kind, _ScriptedModel("m", _FAILS_MID_STREAM))
    try:
        await _run_either(entity, True, use_async)
    except ModelProviderError:
        pass
    assert _stored_run(entity).status == RunStatus.error
    _assert_partial_usage_counted(entity)


def _is_content(event: Any) -> bool:
    return type(event).__name__ == "RunContentEvent" and bool(getattr(event, "content", None))


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_cancel_counts_the_usage_received(kind):
    entity = _entity(kind, _ScriptedModel("m", _STREAMS_SLOWLY))
    for event in entity.run("Question", stream=True):
        if _is_content(event):
            entity.cancel_run(event.run_id)  # type: ignore[union-attr]
    assert _stored_run(entity).status == RunStatus.cancelled
    _assert_partial_usage_counted(entity)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
async def test_async_cancel_counts_the_usage_received(kind):
    entity = _entity(kind, _ScriptedModel("m", _STREAMS_SLOWLY))
    async for event in entity.arun("Question", stream=True):  # type: ignore[union-attr]
        if _is_content(event):
            await entity.acancel_run(event.run_id)  # type: ignore[union-attr]
    assert _stored_run(entity).status == RunStatus.cancelled
    _assert_partial_usage_counted(entity)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
async def test_a_disconnect_counts_the_usage_received(kind):
    entity = _entity(kind, _ScriptedModel("m", _STREAMS_SLOWLY))
    events = entity.arun("Question", stream=True)  # type: ignore[union-attr]
    async for event in events:
        if _is_content(event):
            break
    await events.aclose()
    # The cancelled run is stored on a detached task, as on a real disconnect
    for _ in range(50):
        await asyncio.sleep(0.01)
        session = entity.get_session(session_id="s")
        if session is not None and session.runs and session.runs[-1].status == RunStatus.cancelled:
            break
    assert _stored_run(entity).status == RunStatus.cancelled
    _assert_partial_usage_counted(entity)


# --- an output model ---


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize("stream,use_async", _MODES)
async def test_an_output_model_logs_its_call(kind, stream, use_async):
    main = _ScriptedModel("m", [[("usage", (30, 4)), ("content", "Main answer.")]])
    output = _ScriptedModel("output", [[("usage", (20, 3)), ("content", "Formatted answer.")]])
    entity = _entity(kind, main, output_model=output)
    await _run_either(entity, stream, use_async)
    run = _stored_run(entity)
    _assert_calls_add_up(run)
    assert [c.input_tokens for c in _model_calls(run)] == [30]
    assert sum(c.input_tokens for c in _model_calls(run, "output_model")) == sum(
        e.input_tokens for e in (run.metrics.details or {})["output_model"]
    )
    assert _model_calls(run, "output_model")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
async def test_an_output_model_stream_cancel_counts_the_usage_received(kind):
    main = _ScriptedModel("m", [[("usage", (30, 4)), ("content", "Main answer.")]])
    output = _ScriptedModel("output", [[("usage", (20, 0)), ("content", "Formatted"), ("content", " answer")]])
    entity = _entity(kind, main, output_model=output)
    async for event in entity.arun("Question", stream=True):  # type: ignore[union-attr]
        if output.sent and _is_content(event):
            await entity.acancel_run(event.run_id)  # type: ignore[union-attr]
    run = _stored_run(entity)
    assert run.status == RunStatus.cancelled
    _assert_calls_add_up(run)
    assert sum(c.input_tokens for c in run.metrics.calls if c.id == "output") >= 20


# --- a compaction fold ---


class _FoldingModel(_ScriptedModel):
    """Refuses any request over ``limit`` tokens as too long, without playing a step of its script."""

    def __init__(self, model_id: str, requests: List[List[tuple]], limit: int):
        super().__init__(model_id, requests)
        self.limit = limit

    def _next_request(self, messages: List[Message]) -> List[tuple]:
        from agno.compaction._tokens import estimate_tokens
        from agno.exceptions import ContextWindowExceededError

        if estimate_tokens(messages) > self.limit:
            raise ContextWindowExceededError("prompt is too long")
        return super()._next_request(messages)


class _Summarizer:
    id = "summarizer"

    def get_provider(self) -> str:
        return "provider-summarizer"

    def response(self, messages: List[Message], **kwargs: Any) -> ModelResponse:
        usage = MessageMetrics(input_tokens=11, output_tokens=1, total_tokens=12)
        return ModelResponse(content="SUMMARY", response_usage=usage)

    async def aresponse(self, messages: List[Message], **kwargs: Any) -> ModelResponse:
        return self.response(messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("retried", [False, True])
async def test_a_fold_logs_every_call(tmp_path, use_async, retried):
    from agno.compaction import Compaction
    from agno.db.sqlite import SqliteDb

    earlier = [[("usage", (1, 1)), ("content", f"answer {i}")] for i in range(4)]
    last = [[("usage", (100, 10)), ("tool", "_lookup")]]
    last += [[("raise", "down")]] if retried else []
    last += [[("usage", (7, 3)), ("content", "Answer.")]]
    agent = Agent(
        model=_FoldingModel("m", earlier + last, limit=2000),
        tools=[_lookup],
        db=SqliteDb(db_file=str(tmp_path / "fold.db")),
        session_id="s",
        telemetry=False,
        retries=1,
        delay_between_retries=0,
        add_history_to_context=True,
        num_history_runs=6,
        compaction=Compaction(on_context_overflow=True, uncompacted_runs=1, model=_Summarizer()),  # type: ignore[arg-type]
    )
    for i in range(4):
        question = f"question {i} " + "pad " * 300
        await agent.arun(question) if use_async else agent.run(question)
    question = "last question " + "pad " * 1200
    await agent.arun(question) if use_async else agent.run(question)
    assert agent.db.get_compactions_for_session("s")  # type: ignore[union-attr]
    run = _stored_run(agent)
    assert run.status == RunStatus.completed
    _assert_calls_add_up(run)
    assert [c.input_tokens for c in _model_calls(run)] == [100, 7]


# --- a continued run, and a fork ---


def _paused_entity(kind: str) -> Union[Agent, Team]:
    from agno.tools import tool

    @tool(requires_confirmation=True)
    def approve() -> str:
        """Approve."""
        return "approved"

    model = _ScriptedModel(
        "m",
        [
            [("usage", (50, 5)), ("tool", "approve")],
            [("usage", (7, 3)), ("content", "Answer.")],
            [("usage", (9, 1)), ("content", "Again.")],
        ],
    )
    return _entity(kind, model, tools=[approve])


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize("stream,use_async", _MODES)
async def test_a_continued_run_keeps_its_calls_and_a_fork_starts_its_own(kind, stream, use_async):
    entity = _paused_entity(kind)
    paused = await entity.arun("Question") if use_async else entity.run("Question")  # type: ignore[misc]
    for requirement in paused.requirements or []:
        requirement.confirm()
    kwargs: dict = dict(run_id=paused.run_id, session_id="s", requirements=paused.requirements)
    if use_async:
        if stream:
            async for _ in entity.acontinue_run(stream=True, **kwargs):  # type: ignore[union-attr]
                pass
        else:
            await entity.acontinue_run(**kwargs)  # type: ignore[misc]
    elif stream:
        list(entity.continue_run(stream=True, **kwargs))
    else:
        entity.continue_run(**kwargs)
    run = _stored_run(entity)
    assert run.status == RunStatus.completed and run.run_id == paused.run_id
    _assert_calls_add_up(run)
    # The continue in place keeps the paused request's call and adds its own
    assert [c.input_tokens for c in _model_calls(run)] == [50, 7]
    assistant_ids = [m.id for m in run.messages if m.role == "assistant"]
    assert [c.call_id for c in _model_calls(run)] == assistant_ids

    # A regenerated run is a fork: its metrics, calls included, are its own
    regenerate: dict = dict(run_id=paused.run_id, session_id="s", regenerate=True, replace_original=False)
    forked = await entity.acontinue_run(**regenerate) if use_async else entity.continue_run(**regenerate)  # type: ignore[misc]
    fork = next(r for r in entity.get_session(session_id="s").runs if r.run_id == forked.run_id)  # type: ignore[union-attr]
    fork = type(fork).from_dict(fork.to_dict())
    assert fork.run_id != paused.run_id
    _assert_calls_add_up(fork)
    assert [c.input_tokens for c in _model_calls(fork)] == [9]


def test_a_background_tool_loop_logs_each_assistant_message_as_its_call():
    # Memory and learning managers count their tool loop from its assistant messages afterwards.
    from agno.metrics import RunMetrics, accumulate_tool_loop_metrics

    first = Message(role="assistant", content="", metrics=MessageMetrics(input_tokens=4, total_tokens=4))
    tool = Message(role="tool", content="done", tool_call_id="t1")
    second = Message(role="assistant", content="ok", metrics=MessageMetrics(input_tokens=6, total_tokens=6))
    metrics = RunMetrics()
    accumulate_tool_loop_metrics([first, tool, second], _ScriptedModel("m", []), "memory_model", metrics)
    assert [(c.call_id, c.message_id, c.input_tokens) for c in metrics.calls or []] == [
        (first.id, first.id, 4),
        (second.id, second.id, 6),
    ]
    _assert_calls_add_up(type("R", (), {"metrics": metrics})())
