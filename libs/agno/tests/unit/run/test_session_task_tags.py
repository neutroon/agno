"""Every detached task on a run's path that may write a session is tagged with it: the sites that
go through ``agno.run.background.spawn`` besides the team and agent runs of
test_background_task_tags.py."""

import asyncio
from typing import Any
from uuid import uuid4

import pytest

from agno.db.sqlite import SqliteDb
from agno.run import background
from agno.run.background import pending_for_session
from tests.unit.run.test_background_task_tags import _until


def _workflow(tmp_path: Any, gate: asyncio.Event, **step: Any) -> Any:
    """A workflow whose one step (a function, so no agent run of its own) waits for ``gate``."""
    from agno.workflow import Step, Workflow
    from agno.workflow.types import StepOutput

    async def held(step_input: Any) -> Any:
        await gate.wait()
        return StepOutput(content="done")

    return Workflow(
        id="wf",
        steps=[Step(name="held", executor=held, **step)],
        db=SqliteDb(db_file=str(tmp_path / "wf.db")),
        telemetry=False,
    )


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent: list = []

    async def send_text(self, text: str) -> None:
        self.sent.append(text)

    async def send_json(self, data: Any) -> None:
        self.sent.append(data)


def _tags(session_id: str) -> list:
    return [(t.session_id, t.run_id, t.user_id) for t in pending_for_session(session_id)]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["plain", "stream", "websocket"])
async def test_a_workflow_background_run_is_tagged(tmp_path, mode):
    gate = asyncio.Event()
    workflow = _workflow(tmp_path, gate)
    session_id = str(uuid4())
    kwargs: dict = dict(background=True, session_id=session_id, user_id="u")
    reading = None
    if mode == "plain":
        run_id = (await workflow.arun("hi", **kwargs)).run_id
    elif mode == "websocket":
        run_id = (await workflow.arun("hi", stream=True, websocket=_FakeWebSocket(), **kwargs)).run_id
    else:
        run_id = str(uuid4())
        events = workflow.arun("hi", stream=True, run_id=run_id, **kwargs)
        reading = asyncio.ensure_future(events.__anext__())
    # the run's own task, once its start has handed over its hold
    await _until(lambda: pending_for_session(session_id))
    assert _tags(session_id) == [(session_id, run_id, "u")]
    (tag,) = pending_for_session(session_id)
    from agno.workflow.workflow import _workflow_background_tasks

    assert tag.task in _workflow_background_tasks
    assert tag.task.get_name().startswith("workflow-background")
    gate.set()
    if reading is not None:
        with pytest.raises(StopAsyncIteration):
            while True:
                await reading
                reading = asyncio.ensure_future(events.__anext__())
    await _until(lambda: not pending_for_session(session_id))


@pytest.mark.asyncio
async def test_a_workflow_background_continue_is_tagged(tmp_path):
    from agno.workflow.types import HumanReview

    gate = asyncio.Event()
    workflow = _workflow(tmp_path, gate, human_review=HumanReview(requires_confirmation=True))
    session_id = str(uuid4())
    paused = await workflow.arun("hi", session_id=session_id, user_id="u")
    assert paused.is_paused
    paused.steps_requiring_confirmation[0].confirm()
    await workflow.acontinue_run(paused, background=True, stream=True, websocket=_FakeWebSocket())
    await _until(lambda: pending_for_session(session_id))
    assert _tags(session_id) == [(session_id, paused.run_id, "u")]
    gate.set()
    await _until(lambda: not pending_for_session(session_id))


@pytest.mark.asyncio
async def test_a_workflow_background_continue_is_tagged_with_the_session_it_writes(tmp_path):
    from agno.workflow.types import HumanReview

    gate = asyncio.Event()
    workflow = _workflow(tmp_path, gate, human_review=HumanReview(requires_confirmation=True))
    session_id = str(uuid4())
    paused = await workflow.arun("hi", session_id=session_id, user_id="u")
    paused.steps_requiring_confirmation[0].confirm()
    # a run that carries no session id or person continues in the workflow's own session, and
    # writes that one, as its owner
    paused.session_id = None
    paused.user_id = None
    workflow.session_id = session_id
    await workflow.acontinue_run(paused, background=True, stream=True, websocket=_FakeWebSocket())
    await _until(lambda: pending_for_session(session_id))
    assert _tags(session_id) == [(session_id, paused.run_id, "u")]
    assert pending_for_session(None) == []
    gate.set()
    await _until(lambda: not pending_for_session(session_id))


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
    await store.enqueue_job({**make_job("job-tagged"), "user_id": "uj"})
    await worker.start()
    try:
        await wait_for_status(store, "job-tagged", "completed")
    finally:
        await worker.stop()
    assert [(t.session_id, t.run_id, t.user_id) for t in seen[0]] == [("s1", "job-tagged", "uj")]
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

    asked: dict = {}

    async def held_process(self: Any, **kwargs: Any) -> None:
        asked.update(kwargs)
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
    await _until(lambda: bool(asked))
    assert (asked["session_id"], asked["user_id"]) == ("s-l", "p")
    gate.set()
    await _until(lambda: not pending_for_session("s-l"))
    assert not machine._capture_tasks


@pytest.mark.asyncio
async def test_a_workflows_cancelled_run_store_is_tagged(tmp_path, monkeypatch):
    from agno.run.workflow import WorkflowRunOutput
    from agno.session.workflow import WorkflowSession

    workflow = _workflow(tmp_path, asyncio.Event())
    gate = asyncio.Event()

    async def held(*args: Any, **kwargs: Any) -> None:
        await gate.wait()

    monkeypatch.setattr(workflow, "_apersist_session_and_run", held)
    # tagged with the session the store writes, not the id the run carries
    run = WorkflowRunOutput(run_id="r-wc", session_id="s-stale", user_id="u")
    workflow._persist_cancelled_run_in_background(run, WorkflowSession(session_id="s-wc", user_id="u"))
    (tag,) = pending_for_session("s-wc")
    assert (tag.run_id, tag.user_id) == ("r-wc", "u")
    assert pending_for_session("s-stale") == []
    # a run with no person is tagged with the session's, the person the store writes under
    workflow._persist_cancelled_run_in_background(
        WorkflowRunOutput(run_id="r-wc2", session_id="s-wc2", user_id=None),
        WorkflowSession(session_id="s-wc2", user_id="w"),
    )
    assert [t.user_id for t in pending_for_session("s-wc2")] == ["w"]
    # and the run's own person comes first
    workflow._persist_cancelled_run_in_background(
        WorkflowRunOutput(run_id="r-wc3", session_id="s-wc3", user_id="v"),
        WorkflowSession(session_id="s-wc3", user_id="w"),
    )
    assert [t.user_id for t in pending_for_session("s-wc3")] == ["v"]
    gate.set()
    await _until(lambda: not any(pending_for_session(s) for s in ("s-wc", "s-wc2", "s-wc3")))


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
