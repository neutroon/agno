"""Shared detached run execution and resumable SSE transport."""

import asyncio
import concurrent.futures
import json
import threading
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Dict,
    Iterable,
    List,
    Optional,
    Set,
    Union,
)

from agno.exceptions import RunCancelledException
from agno.run.agent import (
    RunCancelledEvent,
    RunCompletedEvent,
    RunErrorEvent,
    RunEvent,
    RunOutput,
    RunOutputEvent,
    RunPausedEvent,
)
from agno.run.base import CancellationStage, RunStatus
from agno.run.cancel import acleanup_run, araise_if_cancelled
from agno.run.concurrency import SSE_KEEPALIVE_INTERVAL_SECONDS, background_run_slot, is_worker_managed
from agno.run.team import RunCancelledEvent as TeamRunCancelledEvent
from agno.run.team import RunCompletedEvent as TeamRunCompletedEvent
from agno.run.team import RunErrorEvent as TeamRunErrorEvent
from agno.run.team import RunPausedEvent as TeamRunPausedEvent
from agno.run.team import TeamRunEvent, TeamRunOutput, TeamRunOutputEvent, team_run_output_event_from_dict
from agno.utils.events import (
    create_run_completed_event,
    create_run_paused_event,
    create_team_run_completed_event,
    create_team_run_paused_event,
)
from agno.utils.log import log_error, log_warning

_background_tasks: set[asyncio.Task[None]] = set()

_RUN_EVENT_NAMES = frozenset({e.value for e in RunEvent} | {e.value for e in TeamRunEvent})

# The events that end a run; a stream that stops without one stopped before its run finished
TERMINAL_RUN_EVENT_TYPES = (
    RunCompletedEvent,
    RunCancelledEvent,
    RunErrorEvent,
    RunPausedEvent,
    TeamRunCompletedEvent,
    TeamRunCancelledEvent,
    TeamRunErrorEvent,
    TeamRunPausedEvent,
)


# Whether this turn was started through the AgentOS run route. A client of that route reads the
# conversation's stored runs, so a finished-work report stored there reaches the person. A chat
# interface (Slack, Telegram, WhatsApp, AG-UI, A2A, MCP) calls the component itself and shows only
# its own replies.
turn_from_run_route: ContextVar[bool] = ContextVar("agno_turn_from_run_route", default=False)
# The same fact on a queued job's payload. A queue worker runs the turn outside the request that
# accepted it, so the run route writes it here and the worker sets the marker from it.
RUN_ROUTE_PAYLOAD_KEY = "from_run_route"

# What AgentOS calls when work a conversation asked for ends. Each takes the conversation that asked,
# what ended and the saved authority of whoever started it.
_requester_listeners: List[Callable[[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]]], Awaitable[None]]] = []
_requester_notices: set[asyncio.Task[None]] = set()


def notify_requester(requested_from: Any, work: Dict[str, Any], authority: Optional[Dict[str, Any]] = None) -> None:
    """Tell the conversation that asked for a piece of work that it ended or paused for a person.

    Called by the durable queue and by a run executing in this process, after the final state is
    stored. It returns at once: each listener runs as a task of its own, so nothing a listener does
    can fail, delay or repeat the work it is told about. Work that names no conversation does nothing.
    """
    if not isinstance(requested_from, dict) or not requested_from.get("session_id") or not _requester_listeners:
        return

    async def tell(listener: Any) -> None:
        try:
            await listener(dict(requested_from), dict(work), authority)
        except Exception:
            log_error(f"Could not tell a conversation that {work.get('kind')} {work.get('id')} ended", exc_info=True)

    try:
        for listener in list(_requester_listeners):
            # A listener may write the conversation that asked (a finished-work report), so the
            # notice holds that session until it ends
            spawn(
                tell(listener),
                session_id=requested_from.get("session_id"),
                run_id=_work_run_id(work),
                user_id=requested_from.get("user_id"),
                keep=_requester_notices,
            )
    except Exception:
        log_error(f"Could not tell a conversation that {work.get('kind')} {work.get('id')} ended", exc_info=True)


def _work_run_id(work: Dict[str, Any]) -> Optional[str]:
    # The run the work ran as: a company task's notice names the task (`id`) and the queued job
    # that ran it (`run_id`); a run's notice names the run (`id`)
    for key in ("run_id", "id"):
        value = work.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _notify_run_requester(run: Any, started_with: Any = None, continued: bool = False) -> None:
    """Tell the conversation that started this in-process run, if one did, how the run ended.

    started_with is the metadata the run was started with, for a run object that holds none of its
    own: a WorkflowAgent that runs its workflow stores such a run. continued says the run was paused
    and has been continued, so a pause is a new one.
    """
    try:
        if not _requester_listeners:
            return
        from agno.db.schemas.scheduler import REQUESTED_FROM_METADATA_KEY

        requested_from = None
        for metadata in (getattr(run, "metadata", None), started_with):
            if isinstance(metadata, dict) and metadata.get(REQUESTED_FROM_METADATA_KEY):
                requested_from = metadata[REQUESTED_FROM_METADATA_KEY]
                break
        status = getattr(run.status, "value", run.status)
        if not requested_from or status not in ("COMPLETED", "ERROR", "CANCELLED", "PAUSED"):
            return
        from agno.run.authorization import authorization_snapshot

        # This task was started inside the request that started the run, so it holds that caller's authority.
        work = {"kind": "run", "id": run.run_id, "status": status, **({"continued": True} if continued else {})}
        notify_requester(requested_from, work, authorization_snapshot())
    except Exception:
        log_error("Could not tell a conversation that its background run ended", exc_info=True)


async def anotify_continued_run_requester(component: Any, run_id: str, session_id: Optional[str]) -> None:
    """After a paused run was continued in the foreground, tell the conversation that started it.

    A run continued through the durable queue is told about by the queue. One continued in the
    request that approved it ends here, so its stored state is read once, and only while something
    listens. The authority is that of the person who continued it.
    """
    if not _requester_listeners:
        return
    try:
        run = await component.aget_run_output(run_id=run_id, session_id=session_id)
        if run is not None:
            _notify_run_requester(run, continued=True)
    except Exception:
        log_error(f"Could not tell a conversation that continued run {run_id} ended", exc_info=True)


@dataclass(frozen=True)
class BackgroundTask:
    """What a detached task works for: a session, the run it was started for and a person.

    These detached tasks go through ``spawn`` and are tagged: a team's, an agent's or an external
    agent's background run; a resumable continue's producer (team and agent); the store of a
    cancelled or disconnected run (team, agent and workflow); a workflow's background run (plain,
    SSE stream, websocket) and its websocket background continue; a queued job's execution and
    the queue's requester notice for it; a continue's final bookkeeping
    (``afinalize_continue_stream``); a requester notice (``notify_requester``); a learning capture
    (async, and sync on the agent's background executor through ``tag_future``).
    While one runs it may write its session, so a caller that deletes or rewrites a session waits
    for it (``pending_for_session``).

    The start of such a run is not tagged: the session reads and PENDING writes a background run
    or continue makes before its task exists happen inside the caller's await of ``arun`` or
    ``acontinue_run``, so the caller already owns that window, and ``spawn`` tags the task before
    the start returns, so nothing falls between the two. Callers that delete sessions must also
    track their own in-flight calls; a start is covered by the caller's await.

    Not tagged: Slack event handlers (``SlackRuns.spawn``) and the Telegram and WhatsApp webhooks'
    message turns (``BackgroundTasks.add_task(process_message)``), which learn their session only
    once they run; pre- and post-hooks run in the background (``run_hooks_in_background``,
    ``@hook(run_in_background=True)``), which FastAPI's BackgroundTasks runs after the response,
    so tagging them would have to last as long as the response, which nothing here owns: a
    caller must not enable them on sessions it deletes; a durable queued job (a sandboxed external
    agent's background run among them) until a worker executes it, as it is then a stored ticket,
    not a task; and tasks awaited by the run they belong to (team member streams, memory tasks
    inside a run, the external agent's cancel watcher).

    A tag is set when the task starts and says nothing of what the task does now: the run it names
    may have ended (the task is storing it or finishing its bookkeeping), and a continue of a
    completed run executes under a new id. ``task`` is the task itself, for a caller that acts when
    it ends (``task.add_done_callback``).
    """

    session_id: Optional[str]
    run_id: Optional[str]
    user_id: Optional[str] = None
    # The asyncio task, or the future of work on an executor thread (``tag_future``)
    task: Optional[Union["asyncio.Future[Any]", "concurrent.futures.Future[Any]"]] = field(
        default=None, compare=False, repr=False
    )


# Guards `_task_tags`: tasks on any event loop and executor threads add and remove entries, and
# `pending_tasks` is read from any thread. Never held across an await.
_tags_lock = threading.Lock()
# The tags of the detached work still running, by its task (or, for work on an executor thread,
# its future). An entry leaves when the work ends, or once its event loop has closed. The dict
# also keeps a strong reference, so a task is never garbage-collected mid-way.
_task_tags: Dict[Any, BackgroundTask] = {}


def _closed(task: Any) -> bool:
    # An asyncio task whose event loop has closed never runs again, so it no longer works for anyone
    return isinstance(task, asyncio.Future) and task.get_loop().is_closed()


def _prune() -> None:
    # Under `_tags_lock`: drop the tags of tasks whose event loop closed before they ended, as
    # their done callbacks never run. A `keep` set belongs to its owner, who iterates it without
    # this lock, so it is left as it is.
    for task in [task for task in _task_tags if _closed(task)]:
        del _task_tags[task]


def spawn(
    coro: Coroutine[Any, Any, Any],
    *,
    session_id: Optional[str],
    run_id: Optional[str],
    user_id: Optional[str] = None,
    keep: Optional[Set[Any]] = _background_tasks,
    name: Optional[str] = None,
) -> "asyncio.Task[Any]":
    """Run ``coro`` on a detached task that the caller does not await, tagged with what it works for.

    ``keep`` is the set the task is kept on until it ends: ``_background_tasks`` (drained at
    AgentOS shutdown) by default, the caller's own set, or None when the caller keeps it itself.
    ``name`` names the task. Needs a running event loop, as ``asyncio.create_task`` does.
    """
    task = asyncio.get_running_loop().create_task(coro)
    if name is not None:
        task.set_name(name)
    tag = BackgroundTask(session_id=session_id, run_id=run_id, user_id=user_id, task=task)
    with _tags_lock:
        _prune()
        _task_tags[task] = tag

    def _forget(done: "asyncio.Future[Any]") -> None:
        # Runs on the task's own loop, as the owner of `keep` does
        if keep is not None:
            keep.discard(done)
        with _tags_lock:
            _task_tags.pop(done, None)

    if keep is not None:
        keep.add(task)
    task.add_done_callback(_forget)
    return task


def tag_future(
    future: "concurrent.futures.Future[Any]",
    *,
    session_id: Optional[str],
    run_id: Optional[str],
    user_id: Optional[str] = None,
) -> "concurrent.futures.Future[Any]":
    """Tag work submitted to an executor thread, which the caller does not wait for, until its
    future is done."""
    tag = BackgroundTask(session_id=session_id, run_id=run_id, user_id=user_id, task=future)
    with _tags_lock:
        _task_tags[future] = tag

    def _forget(done: "concurrent.futures.Future[Any]") -> None:
        with _tags_lock:
            _task_tags.pop(done, None)

    # Called at once when the future is already done
    future.add_done_callback(_forget)
    return future


def _running(task: Optional[Union["asyncio.Future[Any]", "concurrent.futures.Future[Any]"]]) -> bool:
    # A task whose event loop has closed was pruned with the snapshot (`_prune`)
    return task is not None and not task.done()


def pending_tasks(exclude: Iterable[Any] = ()) -> List[BackgroundTask]:
    """The tags of the detached tasks still running, except those of the tasks (or futures) in
    ``exclude``. Safe from any thread.

    These lists are for callers outside the tagged work (e.g. a delete request). Work that runs
    inside a tagged run, or that a tagged run awaits, must not wait for its own session to clear;
    it may pass its own task(s) in ``exclude``.
    """
    excluded = set(exclude)
    with _tags_lock:
        _prune()
        tags = list(_task_tags.values())
    return [tag for tag in tags if _running(tag.task) and tag.task not in excluded]


def pending_for_session(session_id: Optional[str], exclude: Iterable[Any] = ()) -> List[BackgroundTask]:
    """The tags of the detached tasks still running for this session: work that may still write
    it. ``exclude`` and the contract for callers are as in ``pending_tasks``. Safe from any
    thread."""
    if session_id is None:
        return []
    return [tag for tag in pending_tasks(exclude) if tag.session_id == session_id]


def _spawn_background(
    coro: Coroutine[Any, Any, None],
    *,
    session_id: Optional[str] = None,
    run_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> None:
    """A background run's detached task (``spawn`` on ``_background_tasks``)."""
    spawn(coro, session_id=session_id, run_id=run_id, user_id=user_id)


async def await_background_runs(timeout: Optional[float] = None) -> None:
    """Wait for every background run started on this event loop to finish its bookkeeping.

    A background run hands its final output to the attached client before it marks the event
    stream complete, so a script that exits right after consuming the stream cancels that last
    step and logs a warning. Call this before closing the loop. A server keeps its loop alive
    and does not need it.
    """
    pending = [task for task in _background_tasks if not task.done()]
    if not pending:
        return
    await asyncio.wait(pending, timeout=timeout)


async def _execute_background(
    run: Any,
    execute: Callable[[], Awaitable[None]],
    transition: Callable[[bool], Awaitable[None]],
    *,
    on_terminal: Optional[Callable[[], Awaitable[None]]] = None,
    on_running: Optional[Callable[[], Awaitable[None]]] = None,
    on_failure: Optional[Callable[[], Awaitable[None]]] = None,
    slot_factory: Any = background_run_slot,
) -> None:
    """Acquire a slot, persist RUNNING, execute, and settle exceptional exits."""
    try:
        await araise_if_cancelled(run.run_id)
        async with slot_factory(run_id=run.run_id):
            run.status = RunStatus.running
            await transition(False)
            if on_running is not None:
                await on_running()
            await execute()
    except RunCancelledException:
        run.status = RunStatus.cancelled
        run.cancellation_stage = CancellationStage.pending
        try:
            await transition(False)
            if on_failure is not None:
                await on_failure()
        except Exception:
            log_error(f"Failed to persist cancelled background run {run.run_id}", exc_info=True)
        await acleanup_run(run.run_id)
    except asyncio.CancelledError:
        if not is_worker_managed(run.run_id) and run.status != RunStatus.paused:
            with suppress(Exception):
                run.status = RunStatus.cancelled
                await transition(False)
        raise
    except Exception as error:
        log_error(f"Background run {run.run_id} failed: {error}", exc_info=True)
        run.status = RunStatus.error
        try:
            await transition(True)
            if on_failure is not None:
                await on_failure()
        except Exception:
            log_error(f"Failed to persist error for background run {run.run_id}", exc_info=True)
        await acleanup_run(run.run_id)
    finally:
        try:
            if on_terminal is not None:
                await on_terminal()
        finally:
            _notify_run_requester(run)


class _BackgroundStream:
    """Publish indexed events and feed the attached client independently."""

    def __init__(self, run: Any, *, yield_run_output: bool = False, end_at_pause: bool = False):
        from agno.os.event_streams import get_event_stream

        self.run = run
        self.event_stream = get_event_stream()
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        self.yield_run_output = yield_run_output
        # A harness's native permission request pauses a run that keeps executing: the attached client's
        # stream ends at the pause, as for an Agno agent, and the continuation follows the reopened stream.
        self.end_at_pause = end_at_pause
        self.attached = True

    async def register(self) -> None:
        with suppress(Exception):
            await self.event_stream.register_run(self.run.run_id, RunStatus.pending)

    async def running(self) -> None:
        with suppress(Exception):
            await self.event_stream.set_run_status(self.run.run_id, RunStatus.running)

    async def publish(self, event: Any) -> None:
        from agno.os.utils import format_sse_event_with_index

        index = None
        try:
            index = await self.event_stream.add_event(self.run.run_id, event)
        except Exception:
            log_warning(f"Failed to buffer event for run {self.run.run_id}")
        if self.attached:
            await self.queue.put(format_sse_event_with_index(event, event_index=index, run_id=self.run.run_id))
        if self.end_at_pause and getattr(event, "event", None) == "RunPaused":
            if self.attached:
                self.attached = False
                await self.queue.put(None)
            with suppress(Exception):
                await self.event_stream.complete_run(self.run.run_id, RunStatus.paused)

    async def complete(self) -> None:
        # Release the primary client before waiting for coordination storage.
        if self.attached:
            if self.yield_run_output:
                await self.queue.put(self.run)
            await self.queue.put(None)
        try:
            await asyncio.shield(
                self.event_stream.complete_run(self.run.run_id, self.run.status or RunStatus.completed)
            )
        except (Exception, asyncio.CancelledError):
            log_warning(f"Failed to complete event stream for run {self.run.run_id}")

    async def pump(self, keepalive: float = SSE_KEEPALIVE_INTERVAL_SECONDS) -> AsyncGenerator[Any, None]:
        try:
            while True:
                try:
                    item = await asyncio.wait_for(self.queue.get(), timeout=keepalive)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    return
                yield item
        finally:
            self.attached = False
            while not self.queue.empty():
                self.queue.get_nowait()


def terminal_run_event_from_run_output(
    run_output: Union[RunOutput, TeamRunOutput],
) -> Optional[Union[RunOutputEvent, TeamRunOutputEvent]]:
    """Get the event that ends a stored run, or None while the run has not ended."""
    if run_output.status == RunStatus.completed:
        if isinstance(run_output, TeamRunOutput):
            return create_team_run_completed_event(run_output)
        return create_run_completed_event(run_output)
    if run_output.status == RunStatus.paused:
        if isinstance(run_output, TeamRunOutput):
            return create_team_run_paused_event(
                run_output, tools=run_output.tools, requirements=run_output.requirements
            )
        return create_run_paused_event(run_output, tools=run_output.tools, requirements=run_output.requirements)
    if run_output.status == RunStatus.error:
        if isinstance(run_output, TeamRunOutput):
            return TeamRunErrorEvent(
                run_id=run_output.run_id,
                session_id=run_output.session_id,
                content=str(run_output.content or "Run failed"),
            )
        return RunErrorEvent(
            run_id=run_output.run_id, session_id=run_output.session_id, content=str(run_output.content or "Run failed")
        )
    if run_output.status == RunStatus.cancelled:
        if isinstance(run_output, TeamRunOutput):
            return TeamRunCancelledEvent(run_id=run_output.run_id, session_id=run_output.session_id)
        return RunCancelledEvent(run_id=run_output.run_id, session_id=run_output.session_id)
    return None


async def map_background_stream_to_run_events(
    event_stream: AsyncIterator[Any],
    entity: Any,
    run_id: str,
    session_id: str,
) -> AsyncIterator[Any]:
    """Map the stream of a background run back to Agno events.

    A background run streams its events as SSE strings, the form they are buffered in for
    clients that reconnect. A run that ends without a final event (one cancelled before it
    started) is given the one its stored run calls for. A transport frame that carries no
    run event (stream_expired, error) ends the stream.

    Args:
        event_stream: The async iterator from agent/team.arun(stream=True, background=True)
        entity: The Agno Agent or Team being run
        run_id: The id of the run
        session_id: The id of the session the run belongs to

    Yields:
        The Agno events of the run
    """
    is_finished = False
    try:
        async for event in event_stream:
            if isinstance(event, str):
                # Keepalive comments carry no event
                data_line = next((line for line in event.splitlines() if line.startswith("data: ")), None)
                if data_line is None:
                    continue
                data = json.loads(data_line[len("data: ") :])
                # Transport frames (stream_expired, error) carry no run event
                event_type = data.get("event", "")
                if event_type not in _RUN_EVENT_NAMES:
                    break
                event = team_run_output_event_from_dict(data)
            elif isinstance(event, (RunOutput, TeamRunOutput)):
                # Terminal RunOutput is not an SSE event; skip it like the background producer does
                continue
            if getattr(event, "run_id", None) == run_id and isinstance(event, TERMINAL_RUN_EVENT_TYPES):
                is_finished = True
            yield event
    finally:
        # Close the background stream when the caller stops reading it early
        aclose_fn = getattr(event_stream, "aclose", None)
        if aclose_fn is not None:
            await aclose_fn()

    if is_finished:
        return
    run_output = await entity.aget_run_output(run_id=run_id, session_id=session_id)
    if run_output is not None and run_output.status in (RunStatus.cancelled, RunStatus.error):
        yield terminal_run_event_from_run_output(run_output)
