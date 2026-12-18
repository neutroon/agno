"""Which runs this process executes now (agno.run.cancel.executing_runs) and the cancel that reaches only
those (cancel_executing_run); every detached task of a run, store or session path is tagged
(agno.run.background.spawn)."""

import asyncio
import contextlib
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
    acancel_executing_run,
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


def test_a_cancel_racing_the_runs_release_never_outlives_it(monkeypatch):
    """A cancel is written without holding any lock. A run released while it is being written
    stops executing at once, and the cancel, once written, cleans up after it: no intent is left
    for the run's next start, and a new registration of the id (its continue) waits for that."""
    run_id = str(uuid4())
    registration = register_run(run_id, session_id="s-r")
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
    registration.release()  # does not wait for the cancel being written
    assert executing_runs("s-r") == [] and cancel_executing_run(run_id) is False
    continuing: list = []
    continuer = threading.Thread(target=lambda: continuing.append(register_run(run_id, session_id="s-r")))
    continuer.start()
    continuer.join(0.2)
    assert continuer.is_alive()  # the continue waits for the cancel's cleanup
    release.set()
    canceller.join(5)
    continuer.join(5)
    assert result == [True]
    # the continue executes, uncancelled
    assert executing_runs("s-r") == [ExecutingRun(run_id, "s-r", None)] and not is_cancelled(run_id)
    continuing[0].release()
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


# --- A registration is an owned handle -------------------------------------------------------


def test_a_late_release_of_a_superseded_registration_leaves_the_new_one_alone():
    """A paused run released late, after its continue registered the same run id: the continue
    stays executing, cancellable, and keeps its cancellation tracking."""
    run_id = str(uuid4())
    paused = register_run(run_id, session_id="s-p", user_id="u")
    continuing = register_run(run_id, session_id="s-p", user_id="u")
    paused.release()
    assert executing_runs("s-p") == [ExecutingRun(run_id, "s-p", "u")]
    assert run_id in get_active_runs()
    assert cancel_executing_run(run_id) is True and is_cancelled(run_id)
    continuing.release()
    assert executing_runs("s-p") == [] and run_id not in get_active_runs()
    # releasing twice changes nothing
    continuing.release()
    paused.release()
    assert run_id not in get_active_runs()


@pytest.mark.asyncio
async def test_a_late_async_release_of_a_superseded_registration_leaves_the_new_one_alone():
    run_id = str(uuid4())
    paused = await aregister_run(run_id, session_id="s-pa")
    continuing = await aregister_run(run_id, session_id="s-pa")
    await paused.arelease()
    assert [r.run_id for r in executing_runs("s-pa")] == [run_id] and run_id in get_active_runs()
    assert await acancel_executing_run(run_id) is True and is_cancelled(run_id)
    await continuing.arelease()
    assert executing_runs("s-pa") == [] and run_id not in get_active_runs()


def test_a_registration_is_a_context_manager_released_on_every_exit():
    run_id = str(uuid4())
    with pytest.raises(RuntimeError):
        with register_run(run_id, session_id="s-cm"):
            assert executing_runs("s-cm")
            raise RuntimeError("boom")
    assert executing_runs("s-cm") == [] and run_id not in get_active_runs()


@pytest.mark.asyncio
async def test_an_async_registration_is_released_when_its_task_is_cancelled():
    run_id = str(uuid4())
    started = asyncio.Event()

    async def run() -> None:
        async with await aregister_run(run_id, session_id="s-ac"):
            started.set()
            await asyncio.Event().wait()

    task = asyncio.ensure_future(run())
    await started.wait()
    assert executing_runs("s-ac")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert executing_runs("s-ac") == []
    await _until(lambda: run_id not in get_active_runs())


@pytest.mark.asyncio
async def test_the_async_cancel_racing_the_runs_release_never_outlives_it(monkeypatch):
    """The async cancel holds no lock across its await: a release meanwhile ends the run at once,
    and the cancel, once written, cleans up after it."""
    run_id = str(uuid4())
    registration = await aregister_run(run_id, session_id="s-ar")
    manager = cancel.get_cancellation_manager()
    in_cancel, release = asyncio.Event(), asyncio.Event()
    real_cancel = manager.acancel_run

    async def slow_cancel(rid: str) -> bool:
        in_cancel.set()
        await release.wait()
        return await real_cancel(rid)

    monkeypatch.setattr(manager, "acancel_run", slow_cancel)
    cancelling = asyncio.ensure_future(acancel_executing_run(run_id))
    await in_cancel.wait()
    await registration.arelease()
    assert executing_runs("s-ar") == [] and await acancel_executing_run(run_id) is False
    continuing = asyncio.ensure_future(aregister_run(run_id, session_id="s-ar"))
    await asyncio.sleep(0.05)
    assert not continuing.done()  # the continue waits for the cancel's cleanup
    release.set()
    assert await cancelling is True
    resumed = await continuing
    assert not is_cancelled(run_id)
    await resumed.arelease()
    assert run_id not in get_active_runs()


@pytest.mark.asyncio
async def test_the_async_cancel_works_with_a_manager_that_has_no_sync_path(monkeypatch):
    """A manager whose sync methods raise (Redis with only an async client): the async cancel and
    release never touch the sync path."""
    from agno.run.cancellation_management.in_memory_cancellation_manager import InMemoryRunCancellationManager

    class AsyncOnly(InMemoryRunCancellationManager):
        def cancel_run(self, run_id: str) -> bool:
            raise RuntimeError("sync path used")

        def cleanup_run(self, run_id: str) -> None:
            raise RuntimeError("sync path used")

        def register_run(self, run_id: str) -> None:
            raise RuntimeError("sync path used")

    monkeypatch.setattr(cancel, "_cancellation_manager", AsyncOnly())
    run_id = str(uuid4())
    registration = await aregister_run(run_id, session_id="s-ao")
    assert await acancel_executing_run(run_id) is True
    assert await cancel.ais_cancelled(run_id)
    with pytest.raises(RuntimeError, match="sync path"):
        cancel_executing_run(run_id)
    await registration.arelease()
    assert executing_runs("s-ao") == [] and run_id not in await cancel.aget_active_runs()


def test_a_registration_never_released_expires_and_is_logged(monkeypatch):
    """A backstop for a leak: a record older than the cancellation manager's TTL is dropped, and
    the drop is logged as a leaked registration."""
    import time as clock

    warnings: list = []
    monkeypatch.setattr(cancel.logger, "warning", lambda message, *a, **k: warnings.append(message))
    monkeypatch.setattr(cancel.get_cancellation_manager(), "ttl_seconds", 60)
    # The scan's schedule is restored after the test, so its jump in time does not carry over
    monkeypatch.setattr(cancel, "_next_purge", 0.0)
    run_id = str(uuid4())
    register_run(run_id, session_id="s-ttl")
    assert executing_runs("s-ttl")
    now = clock.monotonic()
    monkeypatch.setattr(cancel.time, "monotonic", lambda: now + 61)
    assert executing_runs("s-ttl") == []
    assert any(run_id in w and "leaked" in w for w in warnings)
    assert cancel_executing_run(run_id) is False


# --- Registered where the session is known, released on every exit ----------------------------


@pytest.mark.parametrize("tasks", [False, True])
def test_a_sync_team_run_registers_with_its_resolved_session(tmp_path, tasks):
    """run_dispatch resolves the session and person before the run registers: a run started with
    no session id registers under the one it got."""
    gate = threading.Event()
    team = _held_component("team", gate, tmp_path, tasks=tasks)
    seen: list = []
    result: list = []
    runner = threading.Thread(target=lambda: result.append(team.run("hi", user_id="u")))
    runner.start()
    try:
        deadline = __import__("time").monotonic() + 5
        while not seen and __import__("time").monotonic() < deadline:
            seen = [r for r in executing_runs() if r.user_id == "u"]
    finally:
        gate.set()
        runner.join(10)
    (run,) = seen
    assert run.session_id is not None and run.session_id == result[0].session_id


@pytest.mark.parametrize("kind", ["team", "agent"])
def test_a_sync_stream_never_iterated_registers_nothing(tmp_path, kind):
    gate = threading.Event()
    gate.set()
    component = _held_component(kind, gate, tmp_path)
    session_id, run_id = str(uuid4()), str(uuid4())
    events = component.run("hi", stream=True, session_id=session_id, user_id="u", run_id=run_id)
    assert executing_runs(session_id) == [] and run_id not in get_active_runs()
    events.close()
    assert executing_runs(session_id) == [] and run_id not in get_active_runs()


@pytest.mark.parametrize("kind", ["team", "agent"])
def test_a_sync_stream_closed_early_is_released(tmp_path, kind):
    gate = threading.Event()
    gate.set()
    component = _held_component(kind, gate, tmp_path)
    session_id, run_id = str(uuid4()), str(uuid4())
    events = component.run("hi", stream=True, session_id=session_id, user_id="u", run_id=run_id)
    next(iter(events))
    assert executing_runs(session_id) == [ExecutingRun(run_id, session_id, "u")]
    events.close()
    assert executing_runs(session_id) == [] and run_id not in get_active_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["team", "agent"])
async def test_a_background_run_whose_pending_write_fails_leaves_nothing_registered(
    tmp_path, monkeypatch, kind, stream
):
    """A background run is registered only once accepted: a failure writing its PENDING row leaves
    no executing record and no cancellation tracking."""
    module = __import__(f"agno.{kind}._run", fromlist=["x"])
    name = "asave_run"

    async def failing(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("db down")

    if kind == "agent":
        monkeypatch.setattr("agno.agent._session.asave_run", failing)
    else:
        monkeypatch.setattr("agno.team._session.asave_run", failing)
    assert module is not None and name
    component = _held_component(kind, threading.Event(), tmp_path)
    session_id, run_id = str(uuid4()), str(uuid4())
    kwargs = dict(background=True, session_id=session_id, user_id="u", run_id=run_id)
    with pytest.raises(RuntimeError, match="db down"):
        if stream:
            async for _ in component.arun("hi", stream=True, **kwargs):
                pass
        else:
            await component.arun("hi", **kwargs)
    assert executing_runs(session_id) == [] and run_id not in get_active_runs()


def _background_component(kind: str, tmp_path: Any, gate: threading.Event) -> Any:
    if kind == "workflow":
        return _function_workflow(tmp_path, gate, sync=False)
    if kind == "external":
        from tests.unit.agents.test_external_lifecycle import BlockingAgent

        external = BlockingAgent(id="external", db=SqliteDb(db_file=str(tmp_path / "external.db")))
        if gate.is_set():
            external.release.set()
        return external
    return _held_component(kind, gate, tmp_path)


BACKGROUND_KINDS = ["team", "agent", "external", "workflow"]


async def _start_background(component: Any, session_id: str, run_id: str, stream: bool) -> Any:
    kwargs = dict(background=True, session_id=session_id, user_id="u", run_id=run_id)
    if stream:
        return [event async for event in component.arun("hi", stream=True, **kwargs)]
    return await component.arun("hi", **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", BACKGROUND_KINDS)
async def test_a_background_run_whose_spawn_fails_is_released(tmp_path, monkeypatch, kind, stream):
    def failing(*args: Any, **kwargs: Any) -> None:
        for arg in args:
            if asyncio.iscoroutine(arg):
                arg.close()
        raise RuntimeError("no task")

    monkeypatch.setattr(background, "_spawn_background", failing)
    monkeypatch.setattr("agno.workflow.workflow.spawn", failing)
    component = _background_component(kind, tmp_path, threading.Event())
    session_id, run_id = str(uuid4()), str(uuid4())
    with pytest.raises(RuntimeError, match="no task"):
        await _start_background(component, session_id, run_id, stream)
    assert executing_runs(session_id) == [] and run_id not in get_active_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", BACKGROUND_KINDS)
async def test_every_background_run_is_released_before_its_terminal_bookkeeping(tmp_path, monkeypatch, kind, stream):
    """A background run is released before its terminal bookkeeping (the event stream's end, the
    requester's notice): whoever learns the run ended never finds it still executing."""
    from agno.os.event_streams import get_event_stream

    session_id, run_id = str(uuid4()), str(uuid4())
    seen: list = []
    notify = background._notify_run_requester

    def notified(run: Any, **kwargs: Any) -> None:
        seen.append(("notice", executing_runs(session_id)))
        notify(run, **kwargs)

    event_stream = get_event_stream()
    complete = event_stream.complete_run

    async def completed(*args: Any, **kwargs: Any) -> Any:
        seen.append(("complete", executing_runs(session_id)))
        return await complete(*args, **kwargs)

    monkeypatch.setattr(background, "_notify_run_requester", notified)
    monkeypatch.setattr(event_stream, "complete_run", completed)
    gate = threading.Event()
    gate.set()
    component = _background_component(kind, tmp_path, gate)
    await _start_background(component, session_id, run_id, stream)
    await _until(lambda: not pending_for_session(session_id))
    assert seen and all(running == [] for _, running in seen), seen


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", ["team", "agent"])
async def test_a_background_runs_task_cancelled_before_it_starts_is_released(tmp_path, kind, stream):
    """The background task owns the registration made when the run was accepted: a cancel of the
    task (a shutdown) while it waits to start releases it."""
    from agno.run import concurrency

    component = _held_component(kind, threading.Event(), tmp_path)
    session_id, run_id = str(uuid4()), str(uuid4())
    hold = asyncio.Event()

    class HeldSlot:
        async def __aenter__(self) -> None:
            await hold.wait()

        async def __aexit__(self, *exc: Any) -> None:
            return None

    original = concurrency.background_run_slot
    concurrency_patch = pytest.MonkeyPatch()
    for module in ("agno.agent._run", "agno.team._run", "agno.run.background"):
        concurrency_patch.setattr(f"{module}.background_run_slot", lambda **kwargs: HeldSlot())
    try:
        kwargs = dict(background=True, session_id=session_id, user_id="u", run_id=run_id)
        if stream:
            events = component.arun("hi", stream=True, **kwargs)
            reading = asyncio.ensure_future(events.__anext__())
        else:
            await component.arun("hi", **kwargs)
        await _until(lambda: pending_for_session(session_id))
        assert executing_runs(session_id) == [ExecutingRun(run_id, session_id, "u")]
        for tag in pending_for_session(session_id):
            tag.task.cancel()
        await _until(lambda: not pending_for_session(session_id))
        if stream:
            reading.cancel()
            with pytest.raises((asyncio.CancelledError, StopAsyncIteration)):
                await reading
        assert executing_runs(session_id) == []
        await _until(lambda: run_id not in get_active_runs())
    finally:
        concurrency_patch.undo()
        assert original is concurrency.background_run_slot


# --- Workflows, Slack and the queue's notices ---------------------------------------------------


def _workflow(tmp_path: Any, gate: threading.Event) -> Any:
    from agno.workflow import Step, Workflow

    agent = _held_component("agent", gate, tmp_path)
    return Workflow(
        id="w", steps=[Step(name="s", agent=agent)], db=SqliteDb(db_file=str(tmp_path / "wf.db")), telemetry=False
    )


def _held_step(gate: threading.Event, sync: bool, **kwargs: Any) -> Any:
    """A function step (no agent, which would register under the workflow's run id itself) that
    runs until the gate opens."""
    from agno.workflow import Step
    from agno.workflow.types import StepOutput

    def held(step_input: Any) -> Any:
        gate.wait(10)
        return StepOutput(content="done")

    async def aheld(step_input: Any) -> Any:
        while not gate.is_set():
            await asyncio.sleep(0.01)
        return StepOutput(content="done")

    return Step(name="held", executor=held if sync else aheld, **kwargs)


def _function_workflow(tmp_path: Any, gate: threading.Event, sync: bool, **kwargs: Any) -> Any:
    from agno.workflow import Workflow

    return Workflow(
        id="wf",
        steps=[_held_step(gate, sync, **kwargs)],
        db=SqliteDb(db_file=str(tmp_path / "wf-fn.db")),
        telemetry=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sync", [False, True])
async def test_a_workflow_run_executes_for_its_session_and_person(tmp_path, sync, stream):
    gate = threading.Event()
    workflow = _function_workflow(tmp_path, gate, sync)
    session_id, run_id = str(uuid4()), str(uuid4())
    start = workflow.run if sync else workflow.arun
    call = asyncio.ensure_future(
        _finish(lambda: start("hi", stream=stream, session_id=session_id, user_id="u", run_id=run_id), sync, stream)
    )
    try:
        await _until(lambda: any(r.run_id == run_id for r in executing_runs(session_id)))
        assert executing_runs(session_id) == [ExecutingRun(run_id, session_id, "u")]
    finally:
        gate.set()
        await call
    assert executing_runs(session_id) == [] and run_id not in get_active_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("sync", [False, True])
async def test_a_workflow_continue_executes_for_its_session_and_person(tmp_path, sync, stream):
    from agno.workflow.types import HumanReview

    gate = threading.Event()
    workflow = _function_workflow(tmp_path, gate, sync, human_review=HumanReview(requires_confirmation=True))
    session_id = str(uuid4())
    paused = await asyncio.to_thread(workflow.run, "hi", session_id=session_id, user_id="u")
    assert paused.is_paused and executing_runs(session_id) == []
    paused.steps_requiring_confirmation[0].confirm()

    async def resume() -> Any:
        if sync:
            return await asyncio.to_thread(
                lambda: list(workflow.continue_run(paused, stream=True)) if stream else workflow.continue_run(paused)
            )
        if stream:
            return [event async for event in await workflow.acontinue_run(paused, stream=True)]
        return await workflow.acontinue_run(paused)

    call = asyncio.ensure_future(resume())
    try:
        await _until(lambda: executing_runs(session_id))
        assert executing_runs(session_id) == [ExecutingRun(paused.run_id, session_id, "u")]
    finally:
        gate.set()
        await call
    assert executing_runs(session_id) == [] and paused.run_id not in get_active_runs()


def test_a_workflow_stream_never_iterated_registers_nothing(tmp_path):
    gate = threading.Event()
    gate.set()
    workflow = _workflow(tmp_path, gate)
    session_id, run_id = str(uuid4()), str(uuid4())
    events = workflow.run("hi", stream=True, session_id=session_id, user_id="u", run_id=run_id)
    assert executing_runs(session_id) == [] and run_id not in get_active_runs()
    events.close()
    assert run_id not in get_active_runs()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["plain", "stream"])
async def test_a_workflow_background_run_is_tagged_and_released(tmp_path, mode):
    gate = threading.Event()
    workflow = _workflow(tmp_path, gate)
    session_id, run_id = str(uuid4()), str(uuid4())
    kwargs = dict(background=True, session_id=session_id, user_id="u", run_id=run_id)
    reading = None
    if mode == "stream":
        events = workflow.arun("hi", stream=True, **kwargs)
        reading = asyncio.ensure_future(events.__anext__())
    else:
        # A plain background workflow run takes a run id of its own
        run_id = (await workflow.arun("hi", **kwargs)).run_id
    await _until(lambda: pending_for_session(session_id))
    assert [(t.session_id, t.run_id, t.user_id) for t in pending_for_session(session_id)] == [(session_id, run_id, "u")]
    assert any(r.run_id == run_id and r.user_id == "u" for r in executing_runs(session_id))
    gate.set()
    if reading is not None:
        with pytest.raises((StopAsyncIteration, Exception)):
            while True:
                await reading
                reading = asyncio.ensure_future(events.__anext__())
    await _until(lambda: not pending_for_session(session_id))
    assert executing_runs(session_id) == []
    await _until(lambda: run_id not in get_active_runs())


@pytest.mark.asyncio
async def test_a_workflows_cancelled_run_store_is_tagged(tmp_path, monkeypatch):
    from agno.run.workflow import WorkflowRunOutput
    from agno.session.workflow import WorkflowSession

    workflow = _workflow(tmp_path, threading.Event())
    gate = asyncio.Event()

    async def held(*args: Any, **kwargs: Any) -> None:
        await gate.wait()

    monkeypatch.setattr(workflow, "_apersist_session_and_run", held)
    run = WorkflowRunOutput(run_id="r-wc", session_id="s-wc", user_id="u")
    workflow._persist_cancelled_run_in_background(run, WorkflowSession(session_id="s-wc", user_id="u"))
    (tag,) = pending_for_session("s-wc")
    assert (tag.run_id, tag.user_id) == ("r-wc", "u")
    gate.set()
    await _until(lambda: not pending_for_session("s-wc"))


@pytest.mark.asyncio
async def test_a_slack_handler_is_tagged_once_it_knows_its_session():
    from agno.os.interfaces.slack.runs import SlackRuns

    known, done = asyncio.Event(), asyncio.Event()

    async def handler() -> None:
        background.retag_current_task(session_id="s-slack", run_id="r-slack", user_id="U1")
        known.set()
        await done.wait()

    runs = SlackRuns()
    task = runs.spawn(handler())
    assert task in runs._tasks and task not in background._background_tasks
    await known.wait()
    assert [(t.run_id, t.user_id) for t in pending_for_session("s-slack")] == [("r-slack", "U1")]
    done.set()
    await task
    assert pending_for_session("s-slack") == [] and task not in runs._tasks


@pytest.mark.asyncio
async def test_a_queued_jobs_requester_notice_reads_its_ticket_on_a_tagged_task(monkeypatch):
    from agno.job_queue.store import InMemoryQueueStore
    from tests.unit.os.test_queue_worker import FakeAgent, make_config, make_worker

    gate = asyncio.Event()
    store = InMemoryQueueStore()
    worker = make_worker(store, FakeAgent(), make_config())

    async def held_get(job_id: str) -> Any:
        await gate.wait()
        return {"status": "completed"}

    async def listener(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(store, "get_job", held_get)
    monkeypatch.setattr(background, "_requester_listeners", [listener])
    monkeypatch.setattr(worker, "_requested_from", lambda job: {"session_id": "s-q", "user_id": "uq"})
    worker._notify_requester({"id": "job-q", "payload": {}})
    (tag,) = pending_for_session("s-q")
    assert (tag.run_id, tag.user_id) == ("job-q", "uq") and tag.task in background._requester_notices
    gate.set()
    await _until(lambda: not pending_for_session("s-q"))


# --- The decorator workflows use -------------------------------------------------------------


def test_a_registered_execution_is_released_on_every_exit():
    from agno.run.cancel import registered_execution

    ids = registered_execution(lambda call: (call.arguments["run_id"], "s-dec", None))

    @ids
    def fails(run_id: str) -> None:
        assert [r.run_id for r in executing_runs("s-dec")] == [run_id]
        raise ValueError(run_id)

    @ids
    def events(run_id: str) -> Any:
        yield 1
        yield 2

    with pytest.raises(ValueError):
        fails("d-1")
    assert executing_runs("s-dec") == [] and "d-1" not in get_active_runs()
    stream = events("d-2")
    assert executing_runs("s-dec") == []  # not iterated yet
    assert next(stream) == 1 and [r.run_id for r in executing_runs("s-dec")] == ["d-2"]
    stream.close()
    assert executing_runs("s-dec") == [] and "d-2" not in get_active_runs()


@pytest.mark.asyncio
async def test_an_async_registered_execution_is_released_on_every_exit():
    from agno.run.cancel import registered_execution

    ids = registered_execution(lambda call: (call.arguments["run_id"], "s-adec", None))

    @ids
    async def fails(run_id: str) -> None:
        raise ValueError(run_id)

    @ids
    async def events(run_id: str) -> Any:
        yield 1
        await asyncio.Event().wait()

    with pytest.raises(ValueError):
        await fails("d-3")
    assert executing_runs("s-adec") == []
    stream = events("d-4")
    assert await stream.__anext__() == 1 and executing_runs("s-adec")
    await stream.aclose()
    assert executing_runs("s-adec") == []
    await _until(lambda: "d-4" not in get_active_runs())


@pytest.mark.asyncio
async def test_a_task_cancelled_before_it_first_runs_releases_the_registration_it_owns():
    """A task cancelled before its first step never enters its body, so its ``finally`` never
    runs: the registration it owns is released when it ends all the same."""
    from agno.run.cancel import release_when_done

    body_ran = False

    async def owner() -> None:
        nonlocal body_ran
        body_ran = True

    registration = await aregister_run("r-unstarted", session_id="s-unstarted", user_id="u")
    task = asyncio.ensure_future(owner())
    release_when_done(task, registration)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)
    assert not body_ran
    assert executing_runs("s-unstarted") == [] and registration.released
    await _until(lambda: "r-unstarted" not in get_active_runs())


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_workflow_background_task_cancelled_at_once_is_released(tmp_path, stream):
    workflow = _workflow(tmp_path, threading.Event())
    session_id = str(uuid4())
    kwargs = dict(background=True, session_id=session_id, user_id="u", run_id=str(uuid4()))
    reading = None
    if stream:
        events = workflow.arun("hi", stream=True, **kwargs)
        reading = asyncio.ensure_future(events.__anext__())
        await _until(lambda: pending_for_session(session_id))
    else:
        await workflow.arun("hi", **kwargs)
    for tag in pending_for_session(session_id):
        tag.task.cancel()
    await _until(lambda: not pending_for_session(session_id))
    if reading is not None:
        reading.cancel()
        with pytest.raises((asyncio.CancelledError, StopAsyncIteration)):
            await reading
    await asyncio.sleep(0)
    assert executing_runs(session_id) == []


@pytest.mark.asyncio
async def test_a_nested_registration_hands_the_run_back_to_the_execution_it_ran_inside():
    """A registration made inside a held one of the same run id (a workflow's agent step under the
    workflow's run id) ends with the outer execution still executing, its cancel standing."""
    outer = await aregister_run("r-nested", session_id="s-nested", user_id="u")
    inner = register_run("r-nested", session_id="s-nested", user_id="u")
    assert cancel_executing_run("r-nested")
    inner.release()
    assert executing_runs("s-nested") == [ExecutingRun("r-nested", "s-nested", "u")]
    assert cancel.is_cancelled("r-nested")
    await outer.arelease()
    assert executing_runs("s-nested") == [] and "r-nested" not in get_active_runs()


def test_a_workflow_is_executing_after_an_agent_step_under_its_run_id(tmp_path):
    from agno.workflow import Step, Workflow

    gate, seen = threading.Event(), []
    gate.set()
    agent = _held_component("agent", gate, tmp_path)
    session_id, run_id = str(uuid4()), str(uuid4())

    def after(step_input: Any) -> Any:
        from agno.workflow.types import StepOutput

        seen.append(executing_runs(session_id))
        return StepOutput(content="done")

    workflow = Workflow(
        id="w2",
        steps=[Step(name="a", agent=agent), Step(name="b", executor=after)],
        db=SqliteDb(db_file=str(tmp_path / "wf2.db")),
        telemetry=False,
    )
    workflow.run("hi", session_id=session_id, user_id="u", run_id=run_id)
    assert seen == [[ExecutingRun(run_id, session_id, "u")]]
    assert executing_runs(session_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [True, False])
async def test_a_registration_the_manager_refuses_is_not_left_executing(monkeypatch, sync):
    def refuse(run_id: str) -> None:
        raise RuntimeError("manager down")

    async def arefuse(run_id: str) -> None:
        raise RuntimeError("manager down")

    monkeypatch.setattr(cancel._cancellation_manager, "register_run", refuse)
    monkeypatch.setattr(cancel._cancellation_manager, "aregister_run", arefuse)
    with pytest.raises(RuntimeError, match="manager down"):
        if sync:
            register_run("r-refused", session_id="s-refused", user_id="u")
        else:
            await aregister_run("r-refused", session_id="s-refused", user_id="u")
    assert executing_runs("s-refused") == []


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list = []

    async def send_text(self, text: str) -> None:
        self.sent.append(text)

    async def send_json(self, data: Any) -> None:
        self.sent.append(data)


@pytest.mark.asyncio
@pytest.mark.parametrize("spawn_fails", [False, True])
async def test_a_workflow_websocket_background_run_is_released_before_its_bookkeeping(
    tmp_path, monkeypatch, spawn_fails
):
    from agno.os.event_streams import get_event_stream

    session_id = str(uuid4())
    seen: list = []
    event_stream = get_event_stream()
    complete = event_stream.complete_run

    async def completed(*args: Any, **kwargs: Any) -> Any:
        seen.append(executing_runs(session_id))
        return await complete(*args, **kwargs)

    def failing(*args: Any, **kwargs: Any) -> None:
        for arg in args:
            if asyncio.iscoroutine(arg):
                arg.close()
        raise RuntimeError("no task")

    monkeypatch.setattr(event_stream, "complete_run", completed)
    if spawn_fails:
        monkeypatch.setattr("agno.workflow.workflow.spawn", failing)
    gate = threading.Event()
    workflow = _function_workflow(tmp_path, gate, sync=False)
    kwargs = dict(background=True, stream=True, websocket=_FakeWebSocket(), session_id=session_id, user_id="u")
    if spawn_fails:
        with pytest.raises(RuntimeError, match="no task"):
            await workflow.arun("hi", **kwargs)
        assert executing_runs(session_id) == []
        return
    await workflow.arun("hi", **kwargs)
    await _until(lambda: executing_runs(session_id))
    assert [(r.session_id, r.user_id) for r in executing_runs(session_id)] == [(session_id, "u")]
    gate.set()
    await _until(lambda: not pending_for_session(session_id))
    assert seen and all(running == [] for running in seen), seen
    assert executing_runs(session_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", [*BACKGROUND_KINDS, "workflow-websocket"])
async def test_a_background_task_cancelled_before_its_first_step_is_released(tmp_path, monkeypatch, kind, stream):
    """The detached task owns the run's registration even if it never runs a step: a shutdown
    cancels it before it starts, and the run is not left executing."""
    if kind == "workflow-websocket" and not stream:
        pytest.skip("a websocket run streams")
    real_spawn = background.spawn
    spawned: list = []

    def spawn_cancelled(coro: Any, **kwargs: Any) -> Any:
        task = real_spawn(coro, **kwargs)
        task.cancel()
        spawned.append(task)
        return task

    monkeypatch.setattr(background, "spawn", spawn_cancelled)
    monkeypatch.setattr("agno.workflow.workflow.spawn", spawn_cancelled)
    gate = threading.Event()
    component = _background_component(kind.split("-")[0], tmp_path, gate)
    session_id, run_id = str(uuid4()), str(uuid4())
    kwargs: dict = dict(background=True, session_id=session_id, user_id="u", run_id=run_id)
    if kind == "workflow-websocket":
        kwargs["websocket"] = _FakeWebSocket()
    if kind == "workflow-websocket":
        reading = asyncio.ensure_future(component.arun("hi", stream=True, **kwargs))
    elif stream:
        reading = asyncio.ensure_future(component.arun("hi", stream=True, **kwargs).__anext__())
    else:
        reading = asyncio.ensure_future(component.arun("hi", **kwargs))
    try:
        await _until(lambda: spawned and all(task.done() for task in spawned))
        await asyncio.sleep(0)
        assert executing_runs(session_id) == []
    finally:
        gate.set()
        reading.cancel()
        with contextlib.suppress(BaseException):
            await reading


@pytest.mark.asyncio
async def test_a_workflow_websocket_background_and_its_continue_are_tagged(tmp_path):
    from agno.workflow.types import HumanReview

    gate = threading.Event()
    workflow = _function_workflow(tmp_path, gate, sync=False)
    session_id = str(uuid4())
    run = await workflow.arun(
        "hi", background=True, stream=True, websocket=_FakeWebSocket(), session_id=session_id, user_id="u"
    )
    await _until(lambda: pending_for_session(session_id))
    assert [(t.session_id, t.run_id, t.user_id) for t in pending_for_session(session_id)] == [
        (session_id, run.run_id, "u")
    ]
    gate.set()
    await _until(lambda: not pending_for_session(session_id))

    held = threading.Event()
    paused_workflow = _function_workflow(
        tmp_path, held, sync=False, human_review=HumanReview(requires_confirmation=True)
    )
    paused = await paused_workflow.arun("hi", session_id=session_id, user_id="u")
    assert paused.is_paused
    paused.steps_requiring_confirmation[0].confirm()
    await paused_workflow.acontinue_run(paused, background=True, stream=True, websocket=_FakeWebSocket())
    await _until(lambda: pending_for_session(session_id))
    assert [(t.session_id, t.run_id, t.user_id) for t in pending_for_session(session_id)] == [
        (session_id, paused.run_id, "u")
    ]
    held.set()
    await _until(lambda: not pending_for_session(session_id))
    assert executing_runs(session_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_workflow_agent_turn_executes_for_its_session_and_person(monkeypatch, stream):
    from agno.agent import Agent
    from agno.run.base import RunContext
    from agno.workflow import Workflow

    workflow = Workflow(id="wfa", agent=Agent(id="inner"), telemetry=False)
    seen: list = []

    async def load(*args: Any, **kwargs: Any) -> Any:
        return None, {}

    async def turn(*args: Any, **kwargs: Any) -> str:
        seen.append(executing_runs("s-wfa"))
        return "answer"

    async def turn_stream(*args: Any, **kwargs: Any) -> Any:
        seen.append(executing_runs("s-wfa"))
        yield "answer"

    monkeypatch.setattr(workflow, "_aload_session_for_workflow_agent", load)
    monkeypatch.setattr(workflow, "_arun_workflow_agent", turn)
    monkeypatch.setattr(workflow, "_arun_workflow_agent_stream", turn_stream)
    context = RunContext(run_id="r-wfa", session_id="s-wfa", user_id="u")
    result = workflow._aexecute_workflow_agent("q", run_context=context, execution_input=None, stream=stream)
    if stream:
        assert [event async for event in result] == ["answer"]
    else:
        assert await result == "answer"
    assert seen == [[ExecutingRun("r-wfa", "s-wfa", "u")]]
    assert executing_runs("s-wfa") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_an_external_agents_background_run_executes_for_its_session_and_person(tmp_path, stream):
    component = _background_component("external", tmp_path, threading.Event())
    session_id, run_id = str(uuid4()), str(uuid4())
    kwargs = dict(background=True, session_id=session_id, user_id="u", run_id=run_id)
    if stream:
        reading = asyncio.ensure_future(_start_background(component, session_id, run_id, stream=True))
    else:
        await component.arun("hi", **kwargs)
    await asyncio.wait_for(component.started.wait(), 5)
    assert executing_runs(session_id) == [ExecutingRun(run_id, session_id, "u")]
    component.release.set()
    if stream:
        await reading
    await _until(lambda: not pending_for_session(session_id))
    assert executing_runs(session_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["plain", "stream", "websocket"])
async def test_a_workflow_background_run_waiting_for_a_slot_executes_for_its_session(tmp_path, monkeypatch, mode):
    """Accepted and waiting for a concurrency slot, a background workflow run is already the
    session's executing run: a delete then cancels it before it starts."""
    hold = asyncio.Event()

    class HeldSlot:
        async def __aenter__(self) -> None:
            await hold.wait()

        async def __aexit__(self, *exc: Any) -> None:
            return None

    monkeypatch.setattr("agno.workflow.workflow.background_run_slot", lambda **kwargs: HeldSlot())
    gate = threading.Event()
    gate.set()
    workflow = _function_workflow(tmp_path, gate, sync=False)
    session_id = str(uuid4())
    kwargs: dict = dict(background=True, session_id=session_id, user_id="u")
    reading = None
    if mode == "websocket":
        await workflow.arun("hi", stream=True, websocket=_FakeWebSocket(), **kwargs)
    elif mode == "stream":
        reading = asyncio.ensure_future(workflow.arun("hi", stream=True, **kwargs).__anext__())
    else:
        await workflow.arun("hi", **kwargs)
    try:
        await _until(lambda: pending_for_session(session_id))
        await asyncio.sleep(0.05)
        assert [(r.session_id, r.user_id) for r in executing_runs(session_id)] == [(session_id, "u")]
    finally:
        for tag in pending_for_session(session_id):
            tag.task.cancel()
        await _until(lambda: not pending_for_session(session_id))
        if reading is not None:
            reading.cancel()
            with contextlib.suppress(BaseException):
                await reading
    assert executing_runs(session_id) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind", [*BACKGROUND_KINDS, "workflow-websocket"])
async def test_an_accepted_background_run_executes_for_its_session_before_its_task_starts(
    tmp_path, monkeypatch, kind, stream
):
    """From the moment its task is spawned (before the task's first step), a background run is the
    session's executing run, with its person."""
    if kind == "workflow-websocket" and not stream:
        pytest.skip("a websocket run streams")
    real_spawn = background.spawn
    seen: list = []
    session_id = str(uuid4())

    def spawn_recording(coro: Any, **kwargs: Any) -> Any:
        task = real_spawn(coro, **kwargs)
        seen.append([(r.session_id, r.user_id) for r in executing_runs(session_id)])
        return task

    monkeypatch.setattr(background, "spawn", spawn_recording)
    monkeypatch.setattr("agno.workflow.workflow.spawn", spawn_recording)
    gate = threading.Event()
    gate.set()
    component = _background_component(kind.split("-")[0], tmp_path, gate)
    kwargs: dict = dict(background=True, session_id=session_id, user_id="u", run_id=str(uuid4()))
    if kind == "workflow-websocket":
        await component.arun("hi", stream=True, websocket=_FakeWebSocket(), **kwargs)
    elif stream:
        [event async for event in component.arun("hi", stream=True, **kwargs)]
    else:
        await component.arun("hi", **kwargs)
    await _until(lambda: not pending_for_session(session_id))
    assert seen[:1] == [[(session_id, "u")]]
    assert executing_runs(session_id) == []


def test_many_registrations_held_at_once_stay_cheap():
    """Registering stays constant-time with many runs held: the leak backstop scans the records
    once per interval, not on every registration."""
    import time as clock

    registrations = []
    started = clock.monotonic()
    for i in range(20000):
        registrations.append(register_run(f"r-many-{i}", session_id="s-many"))
    elapsed = clock.monotonic() - started
    try:
        assert len(executing_runs("s-many")) == 20000
        assert elapsed < 10, elapsed
    finally:
        for registration in registrations:
            registration.release()
    assert executing_runs("s-many") == []


def test_an_expired_registration_is_neither_listed_nor_cancelled_before_its_scan(monkeypatch):
    import time as clock

    monkeypatch.setattr(cancel.get_cancellation_manager(), "ttl_seconds", 60)
    run_id = str(uuid4())
    registration = register_run(run_id, session_id="s-ttl-wait")
    now = clock.monotonic()
    monkeypatch.setattr(cancel, "_next_purge", now + 3600)
    monkeypatch.setattr(cancel.time, "monotonic", lambda: now + 61)
    assert executing_runs("s-ttl-wait") == []
    assert cancel_executing_run(run_id) is False and not is_cancelled(run_id)
    registration.release()
    assert run_id not in get_active_runs()
