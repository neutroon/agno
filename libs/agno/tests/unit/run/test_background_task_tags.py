"""Detached tasks are tagged with the session, run and person they work for (agno.run.background.spawn)."""

import asyncio
from typing import Any, AsyncIterator, Iterator
from uuid import uuid4

import pytest

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.base import Model
from agno.models.response import ModelResponse
from agno.run import background
from agno.run.agent import RunOutput
from agno.run.background import BackgroundTask, pending_for_session, pending_tasks, spawn
from agno.run.base import RunStatus
from agno.run.team import TeamRunOutput
from agno.session import AgentSession, TeamSession
from agno.team.team import Team


class GatedModel(Model):
    """Answers once `gate` is set."""

    def __init__(self, gate: asyncio.Event) -> None:
        super().__init__(id="gated", name="gated", provider="test")
        self.gate = gate

    def __deepcopy__(self, memo: dict) -> "GatedModel":
        return self

    def invoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        return ModelResponse(role="assistant", content="ok")

    async def ainvoke(self, *args: Any, **kwargs: Any) -> ModelResponse:
        await self.gate.wait()
        return ModelResponse(role="assistant", content="ok")

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Iterator[ModelResponse]:
        yield ModelResponse(role="assistant", content="ok")

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ModelResponse]:
        await self.gate.wait()
        yield ModelResponse(role="assistant", content="ok")

    def _parse_provider_response(self, response: Any, **kwargs: Any) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response


async def _until(check: Any, timeout: float = 5.0) -> None:
    async def poll() -> None:
        while not check():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


@pytest.mark.asyncio
async def test_a_spawned_task_is_tagged_until_it_ends():
    gate = asyncio.Event()

    async def work() -> None:
        await gate.wait()

    task = spawn(work(), session_id="s1", run_id="r1", user_id="u1")
    other = spawn(work(), session_id="s2", run_id="r2")
    assert task in background._background_tasks
    assert pending_for_session("s1") == [BackgroundTask("s1", "r1", "u1")]
    # the tag carries the task, for a caller that acts when it ends
    assert pending_for_session("s1")[0].task is task
    assert pending_for_session("s2") == [BackgroundTask("s2", "r2", None)]
    assert pending_for_session(None) == []
    assert {t.run_id for t in pending_tasks()} >= {"r1", "r2"}
    gate.set()
    await asyncio.gather(task, other)
    assert pending_for_session("s1") == [] and pending_for_session("s2") == []
    assert task not in background._task_tags and task not in background._background_tasks


def test_a_task_whose_loop_has_closed_is_not_pending():
    loop = asyncio.new_event_loop()
    try:
        task = loop.create_future()
        background._task_tags[task] = BackgroundTask("s-closed", "r-closed", task=task)
        assert pending_for_session("s-closed") != []
    finally:
        loop.close()
    try:
        assert pending_for_session("s-closed") == []
        assert all(tag.session_id != "s-closed" for tag in pending_tasks())
    finally:
        background._task_tags.pop(task, None)


@pytest.mark.asyncio
async def test_a_failed_or_cancelled_task_leaves_no_tag():
    async def fail() -> None:
        raise RuntimeError("x")

    async def wait() -> None:
        await asyncio.sleep(10)

    failed = spawn(fail(), session_id="s3", run_id="r3")
    stopped = spawn(wait(), session_id="s3", run_id="r4")
    stopped.cancel()
    await asyncio.gather(failed, stopped, return_exceptions=True)
    assert pending_for_session("s3") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_team_background_run_is_tagged_with_its_session_run_and_person(tmp_path, stream):
    gate = asyncio.Event()
    team = Team(
        id="t",
        members=[],
        model=GatedModel(gate),
        db=SqliteDb(db_file=str(tmp_path / "t.db")),
        telemetry=False,
    )
    session_id, run_id = str(uuid4()), str(uuid4())
    if stream:
        events = team.arun("hi", background=True, stream=True, session_id=session_id, user_id="11:101", run_id=run_id)
        first = asyncio.ensure_future(events.__anext__())
    else:
        pending = await team.arun("hi", background=True, session_id=session_id, user_id="11:101", run_id=run_id)
        assert pending.status == RunStatus.pending
    # the run's own task, once its start has handed over its hold
    await _until(lambda: pending_for_session(session_id))
    assert pending_for_session(session_id) == [BackgroundTask(session_id, run_id, "11:101")]
    assert pending_for_session(str(uuid4())) == []
    gate.set()
    if stream:
        await first
        async for _ in events:
            pass
    await _until(lambda: not pending_for_session(session_id))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_an_agent_background_run_is_tagged_with_its_session_run_and_person(tmp_path, stream):
    gate = asyncio.Event()
    agent = Agent(id="a", model=GatedModel(gate), db=SqliteDb(db_file=str(tmp_path / "a.db")), telemetry=False)
    session_id, run_id = str(uuid4()), str(uuid4())
    if stream:
        events = agent.arun("hi", background=True, stream=True, session_id=session_id, user_id="u", run_id=run_id)
        first = asyncio.ensure_future(events.__anext__())
    else:
        await agent.arun("hi", background=True, session_id=session_id, user_id="u", run_id=run_id)
    # the run's own task, once its start has handed over its hold
    await _until(lambda: pending_for_session(session_id))
    assert pending_for_session(session_id) == [BackgroundTask(session_id, run_id, "u")]
    gate.set()
    if stream:
        await first
        async for _ in events:
            pass
    await _until(lambda: not pending_for_session(session_id))


@pytest.mark.asyncio
async def test_the_store_of_a_cancelled_run_is_tagged(monkeypatch):
    from agno.agent._run import _persist_cancelled_run_in_background
    from agno.team._run import _persist_cancelled_team_run_in_background

    gate = asyncio.Event()

    async def held_store(*args: Any, **kwargs: Any) -> None:
        await gate.wait()

    monkeypatch.setattr("agno.agent._run.acleanup_and_store", held_store)
    monkeypatch.setattr("agno.team._run._acleanup_and_store", held_store)
    agent = Agent(id="a", telemetry=False)
    team = Team(id="t", members=[], telemetry=False)
    _persist_cancelled_run_in_background(
        agent,
        # tagged with the session the store writes, not the id the run carries
        run_response=RunOutput(run_id="ra", session_id="s-stale", user_id="u"),
        session=AgentSession(session_id="sa"),
    )
    _persist_cancelled_team_run_in_background(
        team, TeamRunOutput(run_id="rt", session_id="s-stale-t", user_id="v"), TeamSession(session_id="st")
    )
    assert pending_for_session("sa") == [BackgroundTask("sa", "ra", "u")]
    assert pending_for_session("s-stale") == []
    assert pending_for_session("st") == [BackgroundTask("st", "rt", "v")]
    assert pending_for_session("s-stale-t") == []
    gate.set()
    await _until(lambda: not pending_for_session("sa") and not pending_for_session("st"))


@pytest.mark.asyncio
async def test_the_store_of_a_cancelled_run_is_tagged_with_the_person_it_writes_under(monkeypatch):
    from agno.agent._run import _persist_cancelled_run_in_background
    from agno.team._run import _persist_cancelled_team_run_in_background

    gate = asyncio.Event()

    async def held_store(*args: Any, **kwargs: Any) -> None:
        await gate.wait()

    monkeypatch.setattr("agno.agent._run.acleanup_and_store", held_store)
    monkeypatch.setattr("agno.team._run._acleanup_and_store", held_store)
    agent = Agent(id="a", telemetry=False)
    team = Team(id="t", members=[], telemetry=False)
    # the agent's store writes under the user_id it is given first, then the run's, then the session's
    cases = [
        ("s-p1", None, "u1", "s-user", "u1"),
        ("s-p2", "r-user", "u1", "s-user", "u1"),
        ("s-p3", "r-user", None, "s-user", "r-user"),
        ("s-p4", None, None, "s-user", "s-user"),
    ]
    for session_id, run_user, given, session_user, expected in cases:
        _persist_cancelled_run_in_background(
            agent,
            run_response=RunOutput(run_id=session_id, session_id=session_id, user_id=run_user),
            session=AgentSession(session_id=session_id, user_id=session_user),
            user_id=given,
        )
        assert [t.user_id for t in pending_for_session(session_id)] == [expected], session_id
    # the team's store writes under the run's person, else the session's
    _persist_cancelled_team_run_in_background(
        team,
        TeamRunOutput(run_id="rt1", session_id="st-p1", user_id=None),
        TeamSession(session_id="st-p1", user_id="w"),
    )
    _persist_cancelled_team_run_in_background(
        team, TeamRunOutput(run_id="rt2", session_id="st-p2", user_id="v"), TeamSession(session_id="st-p2", user_id="w")
    )
    assert [t.user_id for t in pending_for_session("st-p1")] == ["w"]
    assert [t.user_id for t in pending_for_session("st-p2")] == ["v"]
    gate.set()
    await _until(lambda: not any(pending_for_session(s) for s in ("s-p1", "s-p2", "s-p3", "s-p4", "st-p1", "st-p2")))


@pytest.mark.asyncio
@pytest.mark.parametrize("component", ["team", "agent"])
async def test_a_resumable_continue_is_tagged_while_it_runs(component):
    """The producer of a background continue executes the continued run: tagged as a run."""
    import importlib
    from unittest.mock import AsyncMock, MagicMock, patch

    run_module = importlib.import_module(f"agno.{component}._run")
    storage = f"agno.{component}._storage"
    read = "_aread_or_create_session" if component == "team" else "aread_or_create_session"
    metadata = "_update_metadata" if component == "team" else "update_metadata"
    gate = asyncio.Event()
    seen: list = []

    async def held_continue(*args: Any, **kwargs: Any):
        seen.append(pending_for_session("s-c"))
        await gate.wait()
        if False:  # pragma: no cover - an async generator
            yield None

    stream = MagicMock()
    stream.register_run = AsyncMock()
    stream.set_run_status = AsyncMock()
    stream.add_event = AsyncMock(return_value=0)
    stream.complete_run = AsyncMock()
    owner = MagicMock()
    owner.db = None
    with (
        patch(f"agno.{component}._run._acontinue_run_stream", side_effect=held_continue),
        patch(f"{storage}.{read}", new_callable=AsyncMock, return_value=MagicMock()),
        patch(f"{storage}.{metadata}"),
        patch(f"agno.{component}._session.asave_session", new_callable=AsyncMock),
        patch("agno.os.event_streams.get_event_stream", return_value=stream),
    ):
        chunks = run_module._acontinue_run_background_stream(
            owner, run_context=MagicMock(), session_id="s-c", run_id="r-c", user_id="w"
        )
        reading = asyncio.ensure_future(chunks.__anext__())
        await _until(lambda: bool(seen))
        assert seen[0] == [BackgroundTask("s-c", "r-c", "w")]
        gate.set()
        try:
            await reading
            async for _ in chunks:
                pass
        except StopAsyncIteration:
            pass
    await _until(lambda: not pending_for_session("s-c"))


@pytest.mark.asyncio
async def test_an_external_agents_background_run_is_tagged(tmp_path):
    from tests.unit.agents.test_external_lifecycle import BlockingAgent

    agent = BlockingAgent(id="external", db=SqliteDb(db_file=str(tmp_path / "e.db")))
    run_id = str(uuid4())
    await agent.arun("go", background=True, run_id=run_id, session_id="s-e", user_id="x")
    await asyncio.wait_for(agent.started.wait(), 2)
    assert pending_for_session("s-e") == [BackgroundTask("s-e", run_id, "x")]
    agent.release.set()
    await _until(lambda: not pending_for_session("s-e"))
