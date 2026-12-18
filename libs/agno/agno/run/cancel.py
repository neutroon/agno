"""Run cancellation management."""

import asyncio
import functools
import inspect
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TypeVar, cast

from agno.run.cancellation_management.base import BaseRunCancellationManager
from agno.run.cancellation_management.in_memory_cancellation_manager import InMemoryRunCancellationManager
from agno.utils.log import logger

F = TypeVar("F", bound=Callable[..., Any])

# Global cancellation manager instance
_cancellation_manager: BaseRunCancellationManager = InMemoryRunCancellationManager()
# True once set_cancellation_manager() has been called. The import-time
# in-memory default does NOT set this - it is what lets queue wiring
# distinguish the default nobody chose (replaceable) from an explicitly
# configured manager (never replaced). An isinstance check cannot make that
# distinction for in-memory managers and their subclasses.
_cancellation_manager_explicitly_set: bool = False

# Per team run_id, the async delegate tasks the model spawned. The team's cancel
# handler awaits these before persisting so each member's post-cancel
# add_member_run lands on run_response in time.
_member_drain_tasks: Dict[str, Set[asyncio.Task]] = {}


def set_cancellation_manager(manager: BaseRunCancellationManager) -> None:
    """Set a custom cancellation manager.

    Args:
        manager: A BaseRunCancellationManager instance or subclass.

    Example:
        ```python
        class MyCustomManager(BaseRunCancellationManager):
            ....

        set_cancellation_manager(MyCustomManager())
        ```
    """
    global _cancellation_manager, _cancellation_manager_explicitly_set
    _cancellation_manager = manager
    _cancellation_manager_explicitly_set = True
    logger.info(f"Cancellation manager set to {type(manager).__name__}")


def get_cancellation_manager() -> BaseRunCancellationManager:
    """Get the current cancellation manager instance."""
    return _cancellation_manager


def cancellation_manager_explicitly_set() -> bool:
    """Whether a manager was ever installed via ``set_cancellation_manager()``.

    False means the process is running on the import-time in-memory default,
    which coordination wiring may replace.
    """
    return _cancellation_manager_explicitly_set


@dataclass(frozen=True)
class ExecutingRun:
    """A run this process executes now: registered for cancellation tracking and not yet released."""

    run_id: str
    session_id: Optional[str]
    user_id: Optional[str]


# How long an executing record may stand without its release before it is dropped and logged, when
# the cancellation manager has no TTL of its own: one day, as the built-in managers
_DEFAULT_EXECUTING_TTL_SECONDS = 60 * 60 * 24
# How long a new registration of a run id waits for the previous registration of that id to settle
# (a cancel still being written for it, then the manager's cleanup), before it goes on anyway
_SETTLE_WAIT_SECONDS = 10.0


class RunRegistration:
    """One registration of a run as executing in this process, owned by whoever registered it.

    Returned by ``register_run`` / ``aregister_run``. Releasing it (``release()`` / ``arelease()``,
    or leaving it as a context manager, sync or async) ends that registration only: when a newer
    registration of the same run id has taken over (a continue of a paused run, or a nested
    registration of the same execution), a late release of the older one changes nothing, neither
    the executing record nor the cancellation manager's state for that run id. When the newer one
    is released first, the older one, still held, owns the id again: a workflow's agent step that
    runs under the workflow's run id ends, and the workflow is still executing. Releasing twice is
    a no-op.
    """

    __slots__ = ("record", "expires_at", "released", "_cancels", "_cleanup_owed", "_settled", "_outer")

    def __init__(self, record: ExecutingRun, expires_at: float) -> None:
        self.record = record
        self.expires_at = expires_at
        self.released = False
        # Cancels of this registration still being written to the cancellation manager
        self._cancels = 0
        # Set by the owner's release while cancels are being written: the last of them cleans up
        self._cleanup_owed = False
        # Set once nothing more will be written to the manager for this registration
        self._settled = threading.Event()
        # The registration of the same run id this one took over while it was still held: the
        # execution this one runs inside (a workflow's agent step runs under the workflow's run id),
        # or a paused run whose release has not come yet
        self._outer: Optional["RunRegistration"] = None

    @property
    def run_id(self) -> str:
        return self.record.run_id

    def release(self) -> None:
        release_run(self)

    async def arelease(self) -> None:
        await arelease_run(self)

    def __enter__(self) -> "RunRegistration":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    async def __aenter__(self) -> "RunRegistration":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.arelease()


# The runs this process executes now, by run id: the registration that owns each id, from its
# register_run to its release. A run releases when it ends or pauses, before any bookkeeping after
# it, so a run here is one a cancel stops. This is local to the process whatever the cancellation
# manager: the manager also keeps the cancel of a run it does not track, as an intent that cancels
# the run's next start.
_executing: Dict[str, RunRegistration] = {}
# Released registrations whose cancellation-manager cleanup has not finished yet (their own, or the one
# a cancel being written when they were released owes), by run id: a new registration of the id (a
# continue) waits for it, so that cleanup never drops the new registration's state
# (RunRegistration._settled)
_settling: Dict[str, RunRegistration] = {}
# Guards _executing, _settling and every registration's counters. Never held across a call to the
# cancellation manager (which may be a network round trip) nor across an await.
_executing_lock = threading.Lock()


def _executing_ttl() -> float:
    ttl = getattr(_cancellation_manager, "ttl_seconds", _DEFAULT_EXECUTING_TTL_SECONDS)
    return float("inf") if ttl is None else float(ttl)


# How often, at most, the records are scanned for one whose release never came: a scan per
# registration would make many runs registered at once quadratic
_PURGE_INTERVAL_SECONDS = 60.0
_next_purge = 0.0


def _purge_expired() -> None:
    """Drop records whose release never came, once per interval at most. Must be called with
    _executing_lock held. Between scans an expired record is still left out of every answer."""
    global _next_purge
    now = time.monotonic()
    if now < _next_purge:
        return
    _next_purge = now + min(_executing_ttl(), _PURGE_INTERVAL_SECONDS)
    for run_id, registration in list(_executing.items()):
        if registration.expires_at <= now:
            del _executing[run_id]
            logger.warning(
                f"Run {run_id} was still recorded as executing {_executing_ttl():.0f}s after it registered, "
                "with no release: dropped. A run registration leaked."
            )


def _claim(run_id: str, session_id: Optional[str], user_id: Optional[str]) -> RunRegistration:
    registration = RunRegistration(
        ExecutingRun(run_id=run_id, session_id=session_id, user_id=user_id),
        expires_at=time.monotonic() + _executing_ttl(),
    )
    if run_id:
        with _executing_lock:
            _purge_expired()
            # A newer registration owns the id from here: a late release of an older one is a no-op
            registration._outer = _executing.get(run_id)
            _executing[run_id] = registration
    else:
        registration.released = True
        registration._settled.set()
    return registration


def _previous(run_id: str) -> Optional[RunRegistration]:
    with _executing_lock:
        return _settling.get(run_id)


def register_run(run_id: str, *, session_id: Optional[str] = None, user_id: Optional[str] = None) -> RunRegistration:
    """Register a run for cancellation tracking, as executing in this process for this session and
    person. Returns the registration, which the caller releases (``release_run``, or ``with``) when
    the run ends or pauses."""
    previous = _previous(run_id)
    if previous is not None and not previous._settled.is_set():
        try:
            asyncio.get_running_loop()
            # On an event loop's thread a wait would block the cleanup it waits for
            waited = False
        except RuntimeError:
            waited = previous._settled.wait(_SETTLE_WAIT_SECONDS)
        if not waited:
            logger.warning(f"Run {run_id} registered before its previous registration settled")
    # Claimed before the manager entry: a late release of an older registration then leaves it alone
    registration = _claim(run_id, session_id, user_id)
    if not run_id:
        return registration
    try:
        _cancellation_manager.register_run(run_id)
    except BaseException:
        release_run(registration)
        raise
    return registration


async def aregister_run(
    run_id: str, *, session_id: Optional[str] = None, user_id: Optional[str] = None
) -> RunRegistration:
    """Register a run for cancellation tracking (async version of ``register_run``)."""
    previous = _previous(run_id)
    if previous is not None:
        deadline = time.monotonic() + _SETTLE_WAIT_SECONDS
        while not previous._settled.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        if not previous._settled.is_set():
            logger.warning(f"Run {run_id} registered before its previous registration settled")
    registration = _claim(run_id, session_id, user_id)
    if not run_id:
        return registration
    try:
        await _cancellation_manager.aregister_run(run_id)
    except BaseException:
        await arelease_run(registration)
        raise
    return registration


RunIds = Tuple[Optional[str], Optional[str], Optional[str]]


def registered_execution(ids: Callable[[inspect.BoundArguments], RunIds]) -> Callable[[F], F]:
    """Decorate a run's execution (a function, coroutine function, generator or async generator)
    so the run is registered as executing for its whole extent and released on every exit: a
    return, an exception, a cancel, or a generator closed or collected. A generator registers only
    once it is first iterated, so one never iterated registers nothing.

    ``ids`` returns (run_id, session_id, user_id) from the call's bound arguments.
    """

    def decorate(fn: F) -> F:
        signature = inspect.signature(fn)

        def resolve(args: Any, kwargs: Any) -> RunIds:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            return ids(bound)

        if inspect.isasyncgenfunction(fn):

            @functools.wraps(fn)
            async def agen(*args: Any, **kwargs: Any) -> Any:
                run_id, session_id, user_id = resolve(args, kwargs)
                async with await aregister_run(run_id or "", session_id=session_id, user_id=user_id):
                    inner = fn(*args, **kwargs)
                    try:
                        async for item in inner:
                            yield item
                    finally:
                        await inner.aclose()

            return cast(F, agen)
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def coro(*args: Any, **kwargs: Any) -> Any:
                run_id, session_id, user_id = resolve(args, kwargs)
                async with await aregister_run(run_id or "", session_id=session_id, user_id=user_id):
                    return await fn(*args, **kwargs)

            return cast(F, coro)
        if inspect.isgeneratorfunction(fn):

            @functools.wraps(fn)
            def gen(*args: Any, **kwargs: Any) -> Any:
                run_id, session_id, user_id = resolve(args, kwargs)
                with register_run(run_id or "", session_id=session_id, user_id=user_id):
                    yield from fn(*args, **kwargs)

            return cast(F, gen)

        @functools.wraps(fn)
        def call(*args: Any, **kwargs: Any) -> Any:
            run_id, session_id, user_id = resolve(args, kwargs)
            with register_run(run_id or "", session_id=session_id, user_id=user_id):
                return fn(*args, **kwargs)

        return cast(F, call)

    return decorate


def executing_runs(session_id: Optional[str] = None) -> List[ExecutingRun]:
    """The runs this process executes now (of this session when given). Safe from any thread."""
    with _executing_lock:
        _purge_expired()
        now = time.monotonic()
        runs = [registration.record for registration in _executing.values() if registration.expires_at > now]
    return runs if session_id is None else [r for r in runs if r.session_id == session_id]


def _settle(registration: RunRegistration) -> None:
    with _executing_lock:
        registration._settled.set()
        if _settling.get(registration.run_id) is registration:
            del _settling[registration.run_id]


def _release(registration: RunRegistration) -> bool:
    """Mark the registration released; whether its release must clean up the manager now."""
    with _executing_lock:
        if registration.released:
            return False
        registration.released = True
        run_id = registration.run_id
        if _executing.get(run_id) is not registration:
            # superseded by a newer registration of the id (which owns the manager state), or expired
            registration._settled.set()
            return False
        outer = registration._outer
        registration._outer = None
        if outer is not None and not outer.released and outer.expires_at > time.monotonic():
            # A nested registration ends inside the execution it took over: that one executes
            # again, and owns the manager state (a cancel written for the run stands for it)
            _executing[run_id] = outer
            registration._settled.set()
            return False
        del _executing[run_id]
        if registration._cancels:
            # a cancel is still being written: the last one cleans up after it
            registration._cleanup_owed = True
            _settling[run_id] = registration
            return False
        _settling[run_id] = registration
        return True


def release_run(registration: Optional[RunRegistration]) -> None:
    """End this registration: the run stops executing here, and its cancellation tracking is
    cleaned up, unless a newer registration of the same run id has taken over. None is a no-op."""
    if registration is None or not _release(registration):
        return
    try:
        _cancellation_manager.cleanup_run(registration.run_id)
    finally:
        _settle(registration)


# Async cleanups of the cancellation manager still running, kept until they end
_manager_cleanups: Set["asyncio.Future[Any]"] = set()


def _start_manager_cleanup(registration: RunRegistration) -> "asyncio.Future[Any]":
    """Start cleaning up the manager's state for this registration on a task of its own (on the
    running loop); the registration settles when it ends."""
    task = asyncio.ensure_future(_cancellation_manager.acleanup_run(registration.run_id))
    _manager_cleanups.add(task)

    def done(finished: "asyncio.Future[Any]") -> None:
        _manager_cleanups.discard(finished)
        _settle(registration)
        if not finished.cancelled() and finished.exception() is not None:
            logger.warning(
                f"Could not clean up cancellation tracking of run {registration.run_id}: {finished.exception()}"
            )

    task.add_done_callback(done)
    return task


async def _amanager_cleanup(registration: RunRegistration) -> None:
    """Clean up the manager's state for this registration on a task of its own, so a cancel of the
    caller (a disconnect re-delivers its cancel at every await) cannot cut it short."""
    await asyncio.shield(_start_manager_cleanup(registration))


def release_when_done(task: "asyncio.Future[Any]", registration: Optional[RunRegistration]) -> None:
    """Release this registration when ``task`` ends, if the task has not released it itself.

    A task that owns a registration releases it in its own ``finally``; a task cancelled before it
    first runs never enters its body, so this callback is the release that always happens.
    """
    if registration is None:
        return

    def done(_: "asyncio.Future[Any]") -> None:
        if _release(registration):
            _start_manager_cleanup(registration)

    task.add_done_callback(done)


async def arelease_run(registration: Optional[RunRegistration]) -> None:
    """End this registration (async version of ``release_run``). The run stops executing at once;
    the cancellation manager's cleanup finishes even if the caller is cancelled meanwhile."""
    if registration is None or not _release(registration):
        return
    await _amanager_cleanup(registration)


def _begin_cancel(run_id: str) -> Optional[RunRegistration]:
    with _executing_lock:
        _purge_expired()
        registration = _executing.get(run_id)
        if registration is None or registration.expires_at <= time.monotonic():
            return None
        registration._cancels += 1
        return registration


def _end_cancel(registration: RunRegistration) -> bool:
    """A cancel was written; whether it must now do the cleanup its registration's release owed."""
    with _executing_lock:
        registration._cancels -= 1
        if registration._cancels or not registration._cleanup_owed:
            return False
        registration._cleanup_owed = False
        return True


def cancel_executing_run(run_id: str) -> bool:
    """Cancel this run only if this process executes it now; whether it did.

    A cancel of a run that has ended or paused would be kept by the cancellation manager as an
    intent that cancels the run's next start (its continue). A run that is released while this
    cancel is being written has its cancellation tracking cleaned up after the cancel, so the
    cancel never outlives the run, and a new registration of the run id (its continue) waits for
    that cleanup first.
    """
    registration = _begin_cancel(run_id)
    if registration is None:
        return False
    cleanup = False
    try:
        _cancellation_manager.cancel_run(run_id)
    finally:
        cleanup = _end_cancel(registration)
        if cleanup:
            try:
                _cancellation_manager.cleanup_run(run_id)
            finally:
                _settle(registration)
    return True


async def acancel_executing_run(run_id: str) -> bool:
    """Cancel this run only if this process executes it now (async version of
    ``cancel_executing_run``)."""
    registration = _begin_cancel(run_id)
    if registration is None:
        return False
    try:
        await _cancellation_manager.acancel_run(run_id)
    finally:
        if _end_cancel(registration):
            await _amanager_cleanup(registration)
    return True


def cancel_run(run_id: str) -> bool:
    """Cancel a run."""
    return _cancellation_manager.cancel_run(run_id)


async def acancel_run(run_id: str) -> bool:
    """Cancel a run (async version)."""
    return await _cancellation_manager.acancel_run(run_id)


def is_cancelled(run_id: str) -> bool:
    """Check if a run is cancelled."""
    return _cancellation_manager.is_cancelled(run_id)


async def ais_cancelled(run_id: str) -> bool:
    """Check if a run is cancelled (async version)."""
    return await _cancellation_manager.ais_cancelled(run_id)


def _current(run_id: str) -> Optional[RunRegistration]:
    with _executing_lock:
        return _executing.get(run_id)


def cleanup_run(run_id: str) -> None:
    """Clean up cancellation tracking for a completed run, whoever registered it.

    Prefer releasing the registration ``register_run`` returned (``release_run``): it leaves alone
    a newer registration of the same run id, which this does not.
    """
    registration = _current(run_id)
    if registration is not None:
        release_run(registration)
        return
    _cancellation_manager.cleanup_run(run_id)


async def acleanup_run(run_id: str) -> None:
    """Clean up cancellation tracking for a completed run, whoever registered it (async version)."""
    registration = _current(run_id)
    if registration is not None:
        await arelease_run(registration)
        return
    await _cancellation_manager.acleanup_run(run_id)


def clear_cancellation(run_id: str) -> None:
    """Drop the cancellation manager's state for a run id no registration executes now: a cancel
    kept as an intent for a run that did not start. A run id that is executing is left alone."""
    if _current(run_id) is None:
        _cancellation_manager.cleanup_run(run_id)


async def aclear_cancellation(run_id: str) -> None:
    """Drop the cancellation manager's state for a run id no registration executes now (async
    version of ``clear_cancellation``)."""
    if _current(run_id) is None:
        await _cancellation_manager.acleanup_run(run_id)


def raise_if_cancelled(run_id: str) -> None:
    """Check if a run should be cancelled and raise exception if so."""
    _cancellation_manager.raise_if_cancelled(run_id)


async def araise_if_cancelled(run_id: str) -> None:
    """Check if a run should be cancelled and raise exception if so (async version)."""
    await _cancellation_manager.araise_if_cancelled(run_id)


def get_active_runs() -> Dict[str, bool]:
    """Get all currently tracked runs and their cancellation status."""
    return _cancellation_manager.get_active_runs()


async def aget_active_runs() -> Dict[str, bool]:
    """Get all currently tracked runs and their cancellation status (async version)."""
    return await _cancellation_manager.aget_active_runs()


def register_member_run(team_run_id: str, member_run_id: str) -> None:
    """Record that a member run belongs to a team run for cancel-cascade."""
    _cancellation_manager.register_member_run(team_run_id, member_run_id)


async def aregister_member_run(team_run_id: str, member_run_id: str) -> None:
    """Record that a member run belongs to a team run for cancel-cascade (async version)."""
    await _cancellation_manager.aregister_member_run(team_run_id, member_run_id)


def get_member_run_ids(team_run_id: str) -> Set[str]:
    """Return the in-flight member run_ids of a team run."""
    return _cancellation_manager.get_member_run_ids(team_run_id)


async def aget_member_run_ids(team_run_id: str) -> Set[str]:
    """Return the in-flight member run_ids of a team run (async version)."""
    return await _cancellation_manager.aget_member_run_ids(team_run_id)


def cleanup_member_runs(team_run_id: str) -> None:
    """Drop a team run's member tracking when the team run finishes."""
    _cancellation_manager.cleanup_member_runs(team_run_id)
    _member_drain_tasks.pop(team_run_id, None)


async def acleanup_member_runs(team_run_id: str) -> None:
    """Drop a team run's member tracking when the team run finishes (async version)."""
    await _cancellation_manager.acleanup_member_runs(team_run_id)
    _member_drain_tasks.pop(team_run_id, None)


def register_member_drain_task(team_run_id: str, task: asyncio.Task) -> None:
    """Track an async delegate task so its post-cancel cleanup can be awaited."""
    _member_drain_tasks.setdefault(team_run_id, set()).add(task)

    def _discard(t: asyncio.Task) -> None:
        # Drop the finished task and the now-empty bucket so the run never leaks
        # an empty set if cleanup_member_runs is not reached.
        tasks = _member_drain_tasks.get(team_run_id)
        if tasks is not None:
            tasks.discard(t)
            if not tasks:
                _member_drain_tasks.pop(team_run_id, None)

    task.add_done_callback(_discard)


async def adrain_member_tasks(team_run_id: str, timeout: float = 5.0) -> None:
    """Await all in-flight delegate tasks for a team run, bounded by timeout."""
    tasks = {t for t in _member_drain_tasks.get(team_run_id, set()) if not t.done()}
    if not tasks:
        return
    try:
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning(f"Timed out draining {len(tasks)} member task(s) for run {team_run_id}")
