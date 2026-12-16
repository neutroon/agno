"""A team run that pauses, is cancelled or fails still stores the learning model's usage.

The learning extraction runs as a background task next to the run. Its model usage used to reach
the stored run only when the run completed: on any other ending the task was cancelled or its
result dropped, and a continue never runs it again.
"""

import asyncio
import json
import threading
from typing import Any, AsyncIterator, Iterator, List, Optional

import pytest

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.learn.machine import LearningMachine
from agno.metrics import MessageMetrics, ModelType, RunMetrics, accumulate_model_metrics
from agno.models.base import Model
from agno.models.response import ModelResponse, ModelResponseEvent
from agno.run import RunContext
from agno.run.base import RunStatus
from agno.run.cancel import cancel_run
from agno.run.team import TeamRunOutput
from agno.team import Team
from agno.tools import tool


class _ScriptedModel(Model):
    """Emits scripted turns offline: ('tool', name, args, id), ('content', text) or ('raise', message)."""

    def __init__(self, model_id: str, script: List[tuple], gate: Optional[threading.Event] = None):
        super().__init__(id=model_id, name=model_id, provider="test")
        self._script = list(script)
        self._i = 0
        # Answers only once the learning extraction has recorded its first call
        self._gate = gate

    def _wait(self) -> None:
        if self._gate is not None:
            self._gate.wait(5)

    async def _await(self) -> None:
        while self._gate is not None and not self._gate.is_set():
            await asyncio.sleep(0.01)

    def _next(self) -> ModelResponse:
        turn = self._script[min(self._i, len(self._script) - 1)]
        self._i += 1
        if turn[0] == "raise":
            raise RuntimeError(turn[1])
        if turn[0] == "tool":
            _, name, args, tcid = turn
            r = ModelResponse(role="assistant")
            r.tool_calls = [{"id": tcid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
        else:
            r = ModelResponse(content=turn[1], role="assistant")
            r.event = ModelResponseEvent.assistant_response.value
        r.response_usage = MessageMetrics(input_tokens=10, output_tokens=5, total_tokens=15)
        return r

    def invoke(self, *a, **k):
        self._wait()
        return self._next()

    async def ainvoke(self, *a, **k):
        await self._await()
        return self._next()

    def invoke_stream(self, *a, **k) -> Iterator[ModelResponse]:
        self._wait()
        yield self._next()

    async def ainvoke_stream(self, *a, **k) -> AsyncIterator[ModelResponse]:
        await self._await()
        yield self._next()

    def parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()


_LEARNING_MODEL = _ScriptedModel("m-learning", [("content", "")])

# One learning model call, as each extraction records it
_LEARNING_CALL_TOKENS = 10


class _UsageLearning(LearningMachine):
    """A learning machine whose extraction makes learning model calls without a provider.

    Every extraction makes one call at once. hang=True: then a second call, only once released, which
    a run that ends without completing does not wait for (never, for an async run).
    """

    def __init__(self, hang: bool = False):
        super().__init__()
        self.hang = hang
        self.first_call_done = threading.Event()
        self.release = threading.Event()

    def get_tools(self, *args: Any, **kwargs: Any) -> List[Any]:
        return []

    async def aget_tools(self, *args: Any, **kwargs: Any) -> List[Any]:
        return []

    def _record_call(self, run_metrics: Optional[RunMetrics]) -> None:
        usage = MessageMetrics(input_tokens=7, output_tokens=3, total_tokens=_LEARNING_CALL_TOKENS)
        accumulate_model_metrics(
            ModelResponse(response_usage=usage), _LEARNING_MODEL, ModelType.LEARNING_MODEL, run_metrics
        )

    def process(self, messages: List[Any], run_metrics: Optional[RunMetrics] = None, **kwargs: Any) -> None:
        self._record_call(run_metrics)
        self.first_call_done.set()
        if self.hang:
            self.release.wait(10)
            self._record_call(run_metrics)

    async def aprocess(self, messages: List[Any], run_metrics: Optional[RunMetrics] = None, **kwargs: Any) -> None:
        self._record_call(run_metrics)
        self.first_call_done.set()
        if self.hang:
            await asyncio.sleep(10)
            self._record_call(run_metrics)


def _stop_tool(learning: _UsageLearning, is_async: bool):
    """A tool that cancels its own run once the learning extraction has made its first call."""
    if is_async:

        @tool(name="stop_run")
        async def astop_run(run_context: RunContext) -> str:
            while not learning.first_call_done.is_set():
                await asyncio.sleep(0.01)
            cancel_run(run_context.run_id)
            return "stopping"

        return astop_run

    @tool(name="stop_run")
    def stop_run(run_context: RunContext) -> str:
        learning.first_call_done.wait(5)
        cancel_run(run_context.run_id)
        return "stopping"

    return stop_run


@tool(requires_confirmation=True)
def send_email(to: str) -> str:
    return f"Email sent to {to}"


def _build_team(db: SqliteDb, ending: str, learning: _UsageLearning, is_async: bool) -> Team:
    tools: List[Any] = []
    if ending == "pause":
        script = [
            ("tool", "delegate_task_to_member", {"member_id": "emailer", "task": "send it"}, "tc-deleg"),
            ("content", "All done."),
        ]
    elif ending == "cancel":
        script = [("tool", "stop_run", {}, "tc-stop"), ("content", "Not reached.")]
        tools = [_stop_tool(learning, is_async)]
    elif ending == "error":
        script = [("raise", "provider down")]
    else:
        script = [("content", "All done.")]
    emailer = Agent(
        name="Emailer",
        id="emailer",
        model=_ScriptedModel("m-emailer", [("tool", "send_email", {"to": "a@example.com"}, "tc-send")]),
        tools=[send_email],
        db=db,
        telemetry=False,
    )
    return Team(
        name="Comms Team",
        id="comms-team",
        model=_ScriptedModel("m-leader", script, gate=learning.first_call_done),
        members=[emailer],
        tools=tools,
        db=db,
        learning=learning,
        add_learnings_to_context=False,
        telemetry=False,
    )


def _stored_team_run(db_file: str, session_id: str) -> TeamRunOutput:
    session = SqliteDb(db_file=db_file).get_session(session_id=session_id, session_type="team")
    assert session is not None
    team_runs = [r for r in session.runs or [] if isinstance(r, TeamRunOutput)]
    assert len(team_runs) == 1
    return team_runs[0]


def _learning_tokens(metrics: Any) -> int:
    if isinstance(metrics, dict):
        metrics = RunMetrics.from_dict(metrics)
    details = (metrics.details or {}).get(ModelType.LEARNING_MODEL.value) or []
    return sum(m.total_tokens for m in details)


async def _arun_team(team: Team, session_id: str, stream: bool) -> None:
    if stream:
        async for _ in team.arun("Email a@example.com", session_id=session_id, stream=True):
            pass
    else:
        await team.arun("Email a@example.com", session_id=session_id)


def _run_team(team: Team, session_id: str, stream: bool) -> None:
    if stream:
        for _ in team.run("Email a@example.com", session_id=session_id, stream=True):
            pass
    else:
        team.run("Email a@example.com", session_id=session_id)


_EXPECTED_STATUS = {
    "pause": RunStatus.paused,
    "cancel": RunStatus.cancelled,
    "error": RunStatus.error,
    "complete": RunStatus.completed,
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ending", ["pause", "cancel", "error", "complete"])
def test_team_run_stores_learning_usage_on_every_ending(tmp_path, ending, stream):
    db_file = str(tmp_path / "team.db")
    learning = _UsageLearning(hang=ending != "complete")
    team = _build_team(SqliteDb(db_file=db_file), ending, learning, is_async=False)
    try:
        _run_team(team, "s-sync", stream)
    finally:
        learning.release.set()

    stored = _stored_team_run(db_file, "s-sync")
    assert stored.status == _EXPECTED_STATUS[ending]
    # The call that finished when the run ended; a call still in flight is not counted, nor one counted twice
    assert _learning_tokens(stored.metrics) == _LEARNING_CALL_TOKENS


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ending", ["pause", "cancel", "error", "complete"])
async def test_team_arun_stores_learning_usage_on_every_ending(tmp_path, ending, stream):
    db_file = str(tmp_path / "team.db")
    learning = _UsageLearning(hang=ending != "complete")
    team = _build_team(SqliteDb(db_file=db_file), ending, learning, is_async=True)
    await _arun_team(team, "s-async", stream)

    stored = _stored_team_run(db_file, "s-async")
    assert stored.status == _EXPECTED_STATUS[ending]
    assert _learning_tokens(stored.metrics) == _LEARNING_CALL_TOKENS


def test_learning_usage_is_merged_once():
    """A run that merged its learning usage and then fails does not count it twice."""
    from concurrent.futures import Future

    from agno.utils.agent import collect_background_metrics, merge_learning_metrics, track_learning_metrics

    collector = RunMetrics()
    _UsageLearning()._record_call(collector)
    future: Future = Future()
    future.set_result(collector)
    track_learning_metrics(future, collector)

    run_metrics = RunMetrics()
    merge_learning_metrics(run_metrics, future)
    merge_learning_metrics(run_metrics, future)
    assert collect_background_metrics(future) == []
    assert _learning_tokens(run_metrics) == _LEARNING_CALL_TOKENS


@pytest.mark.asyncio
async def test_cancelled_learning_task_keeps_finished_calls():
    from agno.utils.agent import merge_learning_metrics, track_learning_metrics

    learning = _UsageLearning(hang=True)
    collector = RunMetrics()
    task = asyncio.create_task(learning.aprocess([], run_metrics=collector))
    track_learning_metrics(task, collector)
    await asyncio.sleep(0.01)

    run_metrics = RunMetrics()
    merge_learning_metrics(run_metrics, task)
    assert _learning_tokens(run_metrics) == _LEARNING_CALL_TOKENS
    with pytest.raises(asyncio.CancelledError):
        await task


def _running_future_with_one_call():
    """A learning future still running in its thread, whose collector holds one call."""
    from concurrent.futures import Future

    from agno.utils.agent import track_learning_metrics

    collector = RunMetrics()
    _UsageLearning()._record_call(collector)
    future: Future = Future()
    track_learning_metrics(future, collector)
    return future


def test_copy_of_a_running_collector_is_retried(monkeypatch):
    """The copy of a collector a thread is writing to can fail mid-write; it is tried again."""
    import agno.utils.agent as agent_utils

    future = _running_future_with_one_call()
    real_deepcopy = agent_utils.deepcopy
    calls = {"n": 0}

    def flaky_deepcopy(obj):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("dictionary changed size during iteration")
        return real_deepcopy(obj)

    monkeypatch.setattr(agent_utils, "deepcopy", flaky_deepcopy)
    collected = agent_utils.collect_background_metrics(future)
    assert calls["n"] == 2
    assert [_learning_tokens(m) for m in collected] == [_LEARNING_CALL_TOKENS]
    # Collected once
    assert agent_utils.collect_background_metrics(future) == []


def test_failed_copy_leaves_the_collector_uncollected(monkeypatch):
    import agno.utils.agent as agent_utils

    future = _running_future_with_one_call()
    real_deepcopy = agent_utils.deepcopy

    def failing_deepcopy(obj):
        raise RuntimeError("dictionary changed size during iteration")

    monkeypatch.setattr(agent_utils, "deepcopy", failing_deepcopy)
    assert agent_utils.collect_background_metrics(future) == []

    monkeypatch.setattr(agent_utils, "deepcopy", real_deepcopy)
    collected = agent_utils.collect_background_metrics(future)
    assert [_learning_tokens(m) for m in collected] == [_LEARNING_CALL_TOKENS]
