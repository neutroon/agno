"""Which runs this process executes now (agno.run.cancel.executing_runs) and the cancel that reaches only
those (cancel_executing_run); every detached task of a run, store or session path is tagged
(agno.run.background.spawn)."""

import asyncio
import threading
from typing import Any
from uuid import uuid4

import pytest

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.run import background, cancel
from agno.run.background import pending_for_session
from agno.run.cancel import (
    ExecutingRun,
    acleanup_run,
    aregister_run,
    cancel_executing_run,
    cleanup_run,
    executing_runs,
    get_active_runs,
    is_cancelled,
    register_run,
)
from agno.team.team import Team
from tests.unit.run.test_background_task_tags import GatedModel, _until


def test_a_run_executes_from_its_registration_to_its_cleanup():
    register_run("x-1", session_id="s-x", user_id="u")
    register_run("x-2", session_id="s-y")
    try:
        assert executing_runs("s-x") == [ExecutingRun("x-1", "s-x", "u")]
        assert {r.run_id for r in executing_runs()} >= {"x-1", "x-2"}
        assert executing_runs("s-none") == []
    finally:
        cleanup_run("x-1")
        cleanup_run("x-2")
    assert executing_runs("s-x") == [] and executing_runs("s-y") == []


@pytest.mark.asyncio
async def test_the_async_registration_and_cleanup_keep_the_same_record():
    await aregister_run("x-3", session_id="s-z", user_id="v")
    assert executing_runs("s-z") == [ExecutingRun("x-3", "s-z", "v")]
    await acleanup_run("x-3")
    assert executing_runs("s-z") == []


def test_only_an_executing_run_is_cancelled_and_an_ended_one_keeps_no_intent():
    run_id = str(uuid4())
    # never started, or already ended: refused, and nothing is recorded against its next start
    assert cancel_executing_run(run_id) is False
    assert run_id not in get_active_runs() and not is_cancelled(run_id)
    register_run(run_id, session_id="s-c")
    assert cancel_executing_run(run_id) is True
    assert is_cancelled(run_id)
    cleanup_run(run_id)
    assert cancel_executing_run(run_id) is False
    assert run_id not in get_active_runs() and not is_cancelled(run_id)


def test_a_cancel_racing_the_runs_cleanup_never_outlives_it(monkeypatch):
    """The check and the cancel hold the lock the cleanup takes: a cancel that is checking when the
    run ends lands before the cleanup, which drops it."""
    run_id = str(uuid4())
    register_run(run_id, session_id="s-r")
    manager = cancel.get_cancellation_manager()
    in_cancel, release = threading.Event(), threading.Event()
    real_cancel = manager.cancel_run

    def slow_cancel(rid: str) -> bool:
        in_cancel.set()
        release.wait(5)
        return real_cancel(rid)

    monkeypatch.setattr(manager, "cancel_run", slow_cancel)
    result: list = []
    canceller = threading.Thread(target=lambda: result.append(cancel_executing_run(run_id)))
    canceller.start()
    assert in_cancel.wait(5)
    cleaner = threading.Thread(target=cleanup_run, args=(run_id,))
    cleaner.start()
    cleaner.join(0.2)
    assert cleaner.is_alive()  # the cleanup waits for the cancel in progress
    release.set()
    canceller.join(5)
    cleaner.join(5)
    assert result == [True]
    assert run_id not in get_active_runs() and executing_runs("s-r") == []


def _component(kind: str, gate: asyncio.Event, tmp_path: Any) -> Any:
    db = SqliteDb(db_file=str(tmp_path / f"{kind}.db"))
    if kind == "agent":
        return Agent(id="a", model=GatedModel(gate), db=db, telemetry=False)
    return Team(id="t", members=[], model=GatedModel(gate), db=db, telemetry=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["team", "agent"])
async def test_a_continue_of_a_completed_run_executes_under_its_new_id(tmp_path, kind):
    """A continue of a completed run forks it: the run that executes, and that a cancel reaches, is
    the fork; the completed run is never executing, so a cancel of it leaves nothing behind."""
    gate = asyncio.Event()
    gate.set()
    component = _component(kind, gate, tmp_path)
    session_id = str(uuid4())
    source = await component.arun("hi", session_id=session_id, user_id="u")
    gate.clear()
    continuing = asyncio.ensure_future(
        component.acontinue_run(run_id=source.run_id, session_id=session_id, user_id="u", requirements=[])
    )
    await _until(lambda: executing_runs(session_id))
    (running,) = executing_runs(session_id)
    assert running.run_id != source.run_id and running.user_id == "u"
    assert cancel_executing_run(source.run_id) is False
    assert not is_cancelled(source.run_id)
    gate.set()
    forked = await continuing
    assert forked.run_id == running.run_id
    assert executing_runs(session_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["team", "agent"])
async def test_a_background_run_stops_executing_before_its_bookkeeping(tmp_path, monkeypatch, kind, stream):
    """While a background run executes it is cancellable; once it has ended its task still finishes
    its bookkeeping (the requester notice, the stream's completion) and still holds its session, but
    the run is no longer executing, so a cancel then is refused and records nothing."""
    gate = asyncio.Event()
    component = _component(kind, gate, tmp_path)
    session_id, run_id = str(uuid4()), str(uuid4())
    at_bookkeeping: list = []
    real_notify = background._notify_run_requester

    def notify(run: Any, *args: Any, **kwargs: Any) -> None:
        at_bookkeeping.append(
            (executing_runs(session_id), bool(pending_for_session(session_id)), cancel_executing_run(run_id))
        )
        real_notify(run, *args, **kwargs)

    monkeypatch.setattr(background, "_notify_run_requester", notify)
    kwargs = dict(background=True, session_id=session_id, user_id="11:101", run_id=run_id)
    if stream:
        events = component.arun("hi", stream=True, **kwargs)
        first = asyncio.ensure_future(events.__anext__())
    else:
        await component.arun("hi", **kwargs)
    await _until(lambda: executing_runs(session_id))
    assert executing_runs(session_id) == [ExecutingRun(run_id, session_id, "11:101")]
    gate.set()
    if stream:
        await first
        async for _ in events:
            pass
    await _until(lambda: bool(at_bookkeeping) and not pending_for_session(session_id))
    assert at_bookkeeping == [([], True, False)]
    assert not is_cancelled(run_id) and run_id not in get_active_runs()


@pytest.mark.asyncio
async def test_a_queued_jobs_execution_is_tagged():
    from agno.job_queue.store import InMemoryQueueStore
    from tests.unit.os.test_queue_worker import FakeAgent, make_config, make_job, make_worker, wait_for_status

    seen: list = []

    class Recording(FakeAgent):
        async def arun(self, **kwargs: Any) -> Any:
            seen.append(pending_for_session("s1"))
            return await super().arun(**kwargs)

    store = InMemoryQueueStore()
    worker = make_worker(store, Recording(), make_config())
    await store.enqueue_job(make_job("job-tagged"))
    await worker.start()
    try:
        await wait_for_status(store, "job-tagged", "completed")
    finally:
        await worker.stop()
    assert [(t.session_id, t.run_id) for t in seen[0]] == [("s1", "job-tagged")]
    assert pending_for_session("s1") == []


@pytest.mark.asyncio
async def test_a_continues_final_bookkeeping_is_tagged_and_outlives_its_caller(monkeypatch):
    from agno.os import utils

    gate = asyncio.Event()

    async def held_complete(*args: Any, **kwargs: Any) -> Any:
        await gate.wait()
        return None

    monkeypatch.setattr(utils, "acomplete_continue_stream", held_complete)
    caller = asyncio.ensure_future(utils.afinalize_continue_stream(object(), "r-f", "s-f"))
    await _until(lambda: pending_for_session("s-f"))
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert [(t.session_id, t.run_id) for t in pending_for_session("s-f")] == [("s-f", "r-f")]
    gate.set()
    await _until(lambda: not pending_for_session("s-f"))


@pytest.mark.asyncio
async def test_a_requester_notice_is_tagged_with_the_conversation_it_writes(monkeypatch):
    gate = asyncio.Event()

    async def listener(requested_from: Any, work: Any, authority: Any) -> None:
        await gate.wait()

    monkeypatch.setattr(background, "_requester_listeners", [listener])
    background.notify_requester({"session_id": "s-n", "user_id": "w"}, {"kind": "run", "id": "r-n"})
    (tag,) = pending_for_session("s-n")
    assert (tag.session_id, tag.run_id, tag.user_id) == ("s-n", "r-n", "w")
    assert tag.task in background._requester_notices and tag.task not in background._background_tasks
    gate.set()
    await _until(lambda: not pending_for_session("s-n"))
    assert not background._requester_notices


@pytest.mark.asyncio
async def test_a_learning_capture_is_tagged_with_its_session(monkeypatch):
    from types import SimpleNamespace

    from agno.learn.machine import LearningMachine
    from agno.models.message import Message

    gate = asyncio.Event()

    async def held_process(self: Any, **kwargs: Any) -> None:
        await gate.wait()

    monkeypatch.setattr(LearningMachine, "aprocess", held_process)
    machine = LearningMachine()
    capture = machine.acapture_hook()
    await capture(
        run_output=SimpleNamespace(run_id="r-l", messages=[Message(role="user", content="hi")]),
        session=SimpleNamespace(session_id="s-l"),
        user_id="p",
    )
    (tag,) = pending_for_session("s-l")
    assert (tag.session_id, tag.run_id, tag.user_id) == ("s-l", "r-l", "p")
    assert tag.task in machine._capture_tasks
    gate.set()
    await _until(lambda: not pending_for_session("s-l"))
    assert not machine._capture_tasks


@pytest.mark.asyncio
async def test_a_cancel_during_a_paused_runs_bookkeeping_never_cancels_its_continue(tmp_path, monkeypatch):
    """A background run that pauses for a confirmation has stopped executing before its task's
    bookkeeping: a cancel then is refused, so the continue the person approves completes."""
    from agno.models.response import ModelResponse
    from agno.run.base import RunStatus
    from tests.unit.agent.test_continue_session_metrics import USAGE, ScriptedModel, _tool_call, delete_file

    agent = Agent(
        id="a",
        model=ScriptedModel(
            [
                _tool_call("delete_file", '{"path": "a"}'),
                ModelResponse(role="assistant", content="done", response_usage=USAGE),
            ]
        ),
        tools=[delete_file],
        db=SqliteDb(db_file=str(tmp_path / "paused.db")),
        telemetry=False,
    )
    session_id, run_id = str(uuid4()), str(uuid4())
    refused: list = []
    real_notify = background._notify_run_requester

    def notify(run: Any, *args: Any, **kwargs: Any) -> None:
        refused.append((run.status, cancel_executing_run(run_id)))
        real_notify(run, *args, **kwargs)

    monkeypatch.setattr(background, "_notify_run_requester", notify)
    await agent.arun("delete a", background=True, session_id=session_id, user_id="u", run_id=run_id)
    await _until(lambda: bool(refused) and not pending_for_session(session_id))
    assert refused == [(RunStatus.paused, False)]
    paused = await agent.aget_run_output(run_id=run_id, session_id=session_id)
    assert paused.status == RunStatus.paused
    for requirement in paused.active_requirements:
        requirement.confirm()
    resumed = await agent.acontinue_run(
        run_id=run_id, session_id=session_id, user_id="u", requirements=paused.active_requirements
    )
    assert resumed.status == RunStatus.completed


class HeldModel(GatedModel):
    """Answers once a thread-safe `gate` is set: holds sync and async runs alike."""

    def __init__(self, gate: threading.Event) -> None:
        super().__init__(asyncio.Event())
        self.held = gate

    def __deepcopy__(self, memo: dict) -> "HeldModel":
        return self

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        self.held.wait(10)
        return super().invoke(*args, **kwargs)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        while not self.held.is_set():
            await asyncio.sleep(0.01)
        from agno.models.response import ModelResponse

        return ModelResponse(role="assistant", content="ok")

    def invoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        self.held.wait(10)
        yield from super().invoke_stream(*args, **kwargs)

    async def ainvoke_stream(self, *args: Any, **kwargs: Any) -> Any:
        while not self.held.is_set():
            await asyncio.sleep(0.01)
        from agno.models.response import ModelResponse

        yield ModelResponse(role="assistant", content="ok")


def _held_component(kind: str, gate: threading.Event, tmp_path: Any, tasks: bool = False) -> Any:
    db = SqliteDb(db_file=str(tmp_path / f"{kind}-held.db"))
    if kind == "agent":
        return Agent(id="a", model=HeldModel(gate), db=db, telemetry=False)
    if tasks:
        from agno.team.mode import TeamMode

        return Team(id="t", members=[], mode=TeamMode.tasks, model=HeldModel(gate), db=db, telemetry=False)
    return Team(id="t", members=[], model=HeldModel(gate), db=db, telemetry=False)


async def _finish(call: Any, sync: bool, stream: bool) -> Any:
    if sync:
        return await asyncio.to_thread(lambda: list(call()) if stream else call())
    result = call()
    if stream:
        return [event async for event in result]
    return await result


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("kind", ["team", "team-tasks", "agent"])
async def test_every_run_registers_as_executing_for_its_session_and_person(tmp_path, kind, sync, stream):
    """Every way a run starts (sync or async, streamed or not, a team in tasks mode) registers it as
    executing for its session and person until it ends."""
    gate = threading.Event()
    component = _held_component(kind.split("-")[0], gate, tmp_path, tasks=kind == "team-tasks")
    session_id, run_id = str(uuid4()), str(uuid4())
    start = component.run if sync else component.arun
    call = asyncio.ensure_future(
        _finish(lambda: start("hi", stream=stream, session_id=session_id, user_id="u", run_id=run_id), sync, stream)
    )
    try:
        await _until(lambda: executing_runs(session_id))
        assert executing_runs(session_id) == [ExecutingRun(run_id, session_id, "u")]
    finally:
        gate.set()
        await call
    assert executing_runs(session_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("kind", ["team", "agent"])
async def test_every_continue_registers_the_run_it_executes(tmp_path, kind, sync, stream):
    """A continue of a completed run, however it is called, registers the fork it executes, for the
    run's session and person, never the completed run."""
    gate = threading.Event()
    gate.set()
    component = _held_component(kind, gate, tmp_path)
    session_id = str(uuid4())
    source = await component.arun("hi", session_id=session_id, user_id="u")
    gate.clear()
    resume = component.continue_run if sync else component.acontinue_run
    call = asyncio.ensure_future(
        _finish(
            lambda: resume(run_id=source.run_id, session_id=session_id, user_id="u", requirements=[], stream=stream),
            sync,
            stream,
        )
    )
    try:
        await _until(lambda: executing_runs(session_id))
        (running,) = executing_runs(session_id)
        assert (running.session_id, running.user_id) == (session_id, "u")
        assert running.run_id != source.run_id
    finally:
        gate.set()
        await call
    assert executing_runs(session_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["team", "agent"])
async def test_a_background_run_is_executing_from_its_dispatch(tmp_path, monkeypatch, kind, stream):
    """A background run is registered when it is accepted, before its task starts (a cancel then
    stops it before it starts), for its session and person."""

    async def not_started(*args: Any, **kwargs: Any) -> None:
        await asyncio.Event().wait()

    # its task never starts the run: what is registered is the dispatch's own registration
    monkeypatch.setattr(background, "_execute_background", not_started)
    component = _held_component(kind, threading.Event(), tmp_path)
    session_id, run_id = str(uuid4()), str(uuid4())
    kwargs = dict(background=True, session_id=session_id, user_id="u", run_id=run_id)
    if stream:
        events = component.arun("hi", stream=True, **kwargs)
        reading = asyncio.ensure_future(events.__anext__())
    else:
        await component.arun("hi", **kwargs)
    try:
        await _until(lambda: executing_runs(session_id))
        assert executing_runs(session_id) == [ExecutingRun(run_id, session_id, "u")]
    finally:
        for tag in pending_for_session(session_id):
            tag.task.cancel()
        if stream:
            reading.cancel()
            with pytest.raises((asyncio.CancelledError, StopAsyncIteration)):
                await reading
        await acleanup_run(run_id)
    assert executing_runs(session_id) == []
