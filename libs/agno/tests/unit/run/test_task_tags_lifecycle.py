"""The lifecycle of the tags of detached work (agno.run.background): a tag is set when ``spawn`` or
``tag_future`` starts the work and leaves when it ends or its event loop closes; ``exclude`` leaves
out the caller's own tasks; the tags are read and changed under one lock."""

import asyncio
import threading
from typing import Any

import pytest

from agno.run import background
from agno.run.background import BackgroundTask, notify_requester, pending_for_session, pending_tasks, spawn
from tests.unit.run.test_background_task_tags import _until

# --------------------------------------------------------------------------- spawn and its entries


def test_spawn_with_no_running_event_loop_raises_and_tags_nothing():
    async def work() -> None:
        return None

    coro = work()
    before = dict(background._task_tags)
    with pytest.raises(RuntimeError):
        spawn(coro, session_id="s-none", run_id="r-none")
    coro.close()
    assert background._task_tags == before

    # nor from a thread whose event loop is set but not running
    errors: list = []

    def in_thread() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        coro = work()
        try:
            spawn(coro, session_id="s-none", run_id="r-none")
        except RuntimeError as error:
            errors.append(error)
        finally:
            coro.close()
            asyncio.set_event_loop(None)
            loop.close()

    thread = threading.Thread(target=in_thread)
    thread.start()
    thread.join(5)
    assert len(errors) == 1
    assert background._task_tags == before


def test_a_task_whose_loop_closed_before_it_ended_is_pruned():
    loop = asyncio.new_event_loop()
    keep: set = set()

    async def start() -> Any:
        async def never() -> None:
            await asyncio.Event().wait()

        return spawn(never(), session_id="s-closed", run_id="r-closed", keep=keep)

    task = loop.run_until_complete(start())
    loop.close()  # with the task still pending: its done callback never runs
    assert task in background._task_tags and task in keep
    assert pending_for_session("s-closed") == []
    assert task not in background._task_tags
    # the keep set belongs to its owner, who iterates it without the lock: pruning leaves it alone
    assert keep == {task}


@pytest.mark.asyncio
async def test_a_spawn_prunes_the_entries_of_closed_loops():
    loop = asyncio.new_event_loop()

    async def start() -> Any:
        async def never() -> None:
            await asyncio.Event().wait()

        return spawn(never(), session_id="s-closed2", run_id="r", keep=None)

    stale = await asyncio.to_thread(lambda: loop.run_until_complete(start()))
    loop.close()
    assert stale in background._task_tags

    async def work() -> None:
        return None

    await spawn(work(), session_id="s-new", run_id="r-new")
    assert stale not in background._task_tags


def test_work_on_an_executor_thread_is_tagged_until_it_is_done():
    from concurrent.futures import Future, ThreadPoolExecutor

    release = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = background.tag_future(pool.submit(release.wait, 5), session_id="s-x", run_id="r-x", user_id="u")
        assert pending_for_session("s-x") == [BackgroundTask("s-x", "r-x", "u")]
        assert pending_for_session("s-x")[0].task is future
        release.set()
        future.result(5)
    assert pending_for_session("s-x") == [] and future not in background._task_tags
    # a future already done is never left tagged
    done: Future = Future()
    done.set_result(None)
    background.tag_future(done, session_id="s-x", run_id="r-y")
    assert done not in background._task_tags


def test_a_sync_learning_capture_on_the_executor_is_tagged(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from agno.learn.machine import LearningMachine
    from agno.models.message import Message

    release = threading.Event()
    asked: dict = {}

    def held_process(self: Any, **kwargs: Any) -> None:
        asked.update(kwargs)
        release.wait(5)

    monkeypatch.setattr(LearningMachine, "process", held_process)
    with ThreadPoolExecutor(max_workers=1) as pool:
        capture = LearningMachine().capture_hook()
        capture(
            run_output=SimpleNamespace(run_id="r-sc", messages=[Message(role="user", content="hi")]),
            agent=SimpleNamespace(id="a", team_id=None, background_executor=pool),
            session=SimpleNamespace(session_id="s-sc"),
            user_id="p",
        )
        (tag,) = pending_for_session("s-sc")
        assert (tag.session_id, tag.run_id, tag.user_id) == ("s-sc", "r-sc", "p")
        release.set()
    assert asked["session_id"] == "s-sc"
    assert pending_for_session("s-sc") == []


# --------------------------------------------------------------------------- the lock


@pytest.mark.asyncio
async def test_the_tags_are_read_safely_while_other_threads_add_and_remove_them():
    """``pending_tasks`` reads the tags under the same lock every change takes."""
    stop = threading.Event()
    errors: list = []

    def churn() -> None:
        async def body() -> None:
            async def work() -> None:
                await asyncio.sleep(0)

            while not stop.is_set():
                await asyncio.gather(*(spawn(work(), session_id="s-t", run_id=None) for _ in range(50)))

        try:
            asyncio.run(body())
        except BaseException as error:  # noqa: BLE001 - collected for the assertion
            errors.append(error)

    threads = [threading.Thread(target=churn) for _ in range(4)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(2000):
            pending_tasks()
    finally:
        stop.set()
        for thread in threads:
            thread.join(10)
    assert errors == []


def test_every_change_to_the_tags_takes_the_lock(monkeypatch):
    """Each add, remove and read of the tags happens with ``_tags_lock`` held."""
    held: list = []

    class Recording(dict):
        def __setitem__(self, key: Any, value: Any) -> None:
            held.append(background._tags_lock.locked())
            super().__setitem__(key, value)

        def pop(self, *args: Any) -> Any:
            held.append(background._tags_lock.locked())
            return super().pop(*args)

        def values(self) -> Any:
            held.append(background._tags_lock.locked())
            return super().values()

    monkeypatch.setattr(background, "_task_tags", Recording())

    async def scenario() -> None:
        async def work() -> None:
            await asyncio.sleep(0)

        await spawn(work(), session_id="s-l", run_id="r-l")
        pending_tasks()

    asyncio.run(scenario())
    from concurrent.futures import Future

    future: Future = Future()
    background.tag_future(future, session_id="s-l", run_id="r-f")
    count = len(held)
    future.set_result(None)
    assert len(held) == count + 1  # the future's tag left under the lock too
    assert len(held) >= 5 and all(held)


# --------------------------------------------------------------------------- requester notices


@pytest.mark.asyncio
async def test_a_company_task_notice_is_tagged_with_the_job_that_ran_it(monkeypatch):
    gate = asyncio.Event()

    async def listener(requested_from: Any, work: Any, authority: Any) -> None:
        await gate.wait()

    monkeypatch.setattr(background, "_requester_listeners", [listener])
    notify_requester(
        {"session_id": "s-c", "user_id": "w"}, {"kind": "task", "id": "task-1", "run_id": "job-1", "status": "done"}
    )
    notify_requester({"session_id": "s-r", "user_id": "w"}, {"kind": "run", "id": "run-1", "status": "COMPLETED"})
    assert pending_for_session("s-c") == [BackgroundTask("s-c", "job-1", "w")]
    assert [t.run_id for t in pending_for_session("s-r")] == ["run-1"]
    gate.set()
    await _until(lambda: not background._requester_notices)


# --------------------------------------------------------------------------- exclude


@pytest.mark.asyncio
async def test_exclude_leaves_out_only_the_tasks_it_names():
    gate = asyncio.Event()

    async def held() -> None:
        await gate.wait()

    first = spawn(held(), session_id="s-ex", run_id="r-1")
    second = spawn(held(), session_id="s-ex", run_id="r-2")
    # by default nothing is left out, not even the caller's own task
    seen: list = []

    async def inside() -> None:
        seen.append(sorted(t.run_id for t in pending_for_session("s-ex")))
        seen.append(sorted(t.run_id for t in pending_for_session("s-ex", exclude=[asyncio.current_task()])))

    own = spawn(inside(), session_id="s-ex", run_id="r-own")
    await own
    assert seen == [["r-1", "r-2", "r-own"], ["r-1", "r-2"]]
    assert [t.run_id for t in pending_for_session("s-ex", exclude=[first])] == ["r-2"]
    assert [t.run_id for t in pending_tasks(exclude=(first, second)) if t.session_id == "s-ex"] == []
    # an iterator is taken whole
    assert [t.run_id for t in pending_for_session("s-ex", exclude=iter([second]))] == ["r-1"]
    assert pending_for_session(None, exclude=[first]) == []
    gate.set()
    await _until(lambda: not pending_for_session("s-ex"))


@pytest.mark.asyncio
async def test_work_with_no_session_is_in_no_sessions_list():
    gate = asyncio.Event()

    async def held() -> None:
        await gate.wait()

    task = spawn(held(), session_id=None, run_id="r-nosession")
    assert [t.run_id for t in pending_tasks() if t.task is task] == ["r-nosession"]
    assert pending_for_session(None) == []
    gate.set()
    await task


@pytest.mark.asyncio
async def test_a_task_that_ended_is_not_listed_before_its_done_callback_runs():
    async def quick() -> None:
        return None

    task = spawn(quick(), session_id="s-ended", run_id="r-ended")
    # the task runs to its end in this step; its done callbacks run in the next
    await asyncio.sleep(0)
    assert task.done() and task in background._task_tags
    assert pending_for_session("s-ended") == []
    await asyncio.sleep(0)
    assert task not in background._task_tags
