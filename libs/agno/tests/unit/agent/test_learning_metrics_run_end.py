"""An agent run that pauses, is cancelled or fails still stores the learning model's usage.

The learning extraction runs as a background task next to the run. Its model usage used to reach
the stored run only when the run completed or paused: on cancel or error the task was cancelled
or its result dropped.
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
from agno.run.agent import RunOutput
from agno.run.base import RunStatus
from agno.run.cancel import cancel_run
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


def _build_agent(db: SqliteDb, ending: str, learning: _UsageLearning, is_async: bool) -> Agent:
    tools: List[Any] = [send_email]
    if ending == "pause":
        script = [("tool", "send_email", {"to": "a@example.com"}, "tc-send"), ("content", "Sent.")]
    elif ending == "cancel":
        script = [("tool", "stop_run", {}, "tc-stop"), ("content", "Not reached.")]
        tools.append(_stop_tool(learning, is_async))
    elif ending == "error":
        script = [("raise", "provider down")]
    else:
        script = [("content", "Done.")]
    return Agent(
        name="Emailer",
        id="emailer",
        model=_ScriptedModel("m-emailer", script, gate=learning.first_call_done),
        tools=tools,
        db=db,
        learning=learning,
        add_learnings_to_context=False,
        telemetry=False,
    )


def _stored_run(db_file: str, session_id: str) -> RunOutput:
    session = SqliteDb(db_file=db_file).get_session(session_id=session_id, session_type="agent")
    assert session is not None
    runs = [r for r in session.runs or [] if isinstance(r, RunOutput)]
    assert len(runs) == 1
    return runs[0]


def _learning_tokens(metrics: Any) -> int:
    if isinstance(metrics, dict):
        metrics = RunMetrics.from_dict(metrics)
    details = (metrics.details or {}).get(ModelType.LEARNING_MODEL.value) or []
    return sum(m.total_tokens for m in details)


_EXPECTED_STATUS = {
    "pause": RunStatus.paused,
    "cancel": RunStatus.cancelled,
    "error": RunStatus.error,
    "complete": RunStatus.completed,
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ending", ["pause", "cancel", "error", "complete"])
def test_agent_run_stores_learning_usage_on_every_ending(tmp_path, ending, stream):
    db_file = str(tmp_path / "agent.db")
    # An agent's pause already waited for the extraction to finish
    learning = _UsageLearning(hang=ending in ("cancel", "error"))
    agent = _build_agent(SqliteDb(db_file=db_file), ending, learning, is_async=False)
    try:
        if stream:
            for _ in agent.run("Email a@example.com", session_id="s-sync", stream=True):
                pass
        else:
            agent.run("Email a@example.com", session_id="s-sync")
    finally:
        learning.release.set()

    stored = _stored_run(db_file, "s-sync")
    assert stored.status == _EXPECTED_STATUS[ending]
    # The call that finished when the run ended; a call still in flight is not counted, nor one counted twice
    assert _learning_tokens(stored.metrics) == _LEARNING_CALL_TOKENS


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ending", ["pause", "cancel", "error", "complete"])
async def test_agent_arun_stores_learning_usage_on_every_ending(tmp_path, ending, stream):
    db_file = str(tmp_path / "agent.db")
    # An agent's pause already waited for the extraction to finish
    learning = _UsageLearning(hang=ending in ("cancel", "error"))
    agent = _build_agent(SqliteDb(db_file=db_file), ending, learning, is_async=True)
    if stream:
        async for _ in agent.arun("Email a@example.com", session_id="s-async", stream=True):
            pass
    else:
        await agent.arun("Email a@example.com", session_id="s-async")

    stored = _stored_run(db_file, "s-async")
    assert stored.status == _EXPECTED_STATUS[ending]
    assert _learning_tokens(stored.metrics) == _LEARNING_CALL_TOKENS
