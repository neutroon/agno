"""Run cancellation management."""

import asyncio
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from agno.run.cancellation_management.base import BaseRunCancellationManager
from agno.run.cancellation_management.in_memory_cancellation_manager import InMemoryRunCancellationManager
from agno.utils.log import logger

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
    """A run this process executes now: registered for cancellation tracking and not yet cleaned up."""

    run_id: str
    session_id: Optional[str]
    user_id: Optional[str]


# The runs this process executes now, by run id: from register_run to cleanup_run. A run cleans up
# when it ends or pauses, before any bookkeeping after it, so a run here is one a cancel stops. This
# is local to the process whatever the cancellation manager: the manager also keeps the cancel of a
# run it does not track, as an intent that cancels the run's next start.
_executing: Dict[str, ExecutingRun] = {}
# Taken by a cancel of an executing run across its check and its cancel, and by a cleanup when the
# run leaves, so a cancel never lands after the run has ended (see cancel_executing_run)
_executing_lock = threading.Lock()


def _started(run_id: str, session_id: Optional[str], user_id: Optional[str]) -> None:
    if run_id:
        with _executing_lock:
            _executing[run_id] = ExecutingRun(run_id=run_id, session_id=session_id, user_id=user_id)


def _ended(run_id: str) -> None:
    with _executing_lock:
        _executing.pop(run_id, None)


def register_run(run_id: str, *, session_id: Optional[str] = None, user_id: Optional[str] = None) -> None:
    """Register a new run for cancellation tracking, as executing in this process for this session and person."""
    _cancellation_manager.register_run(run_id)
    _started(run_id, session_id, user_id)


async def aregister_run(run_id: str, *, session_id: Optional[str] = None, user_id: Optional[str] = None) -> None:
    """Register a new run for cancellation tracking (async version)."""
    await _cancellation_manager.aregister_run(run_id)
    _started(run_id, session_id, user_id)


def executing_runs(session_id: Optional[str] = None) -> List[ExecutingRun]:
    """The runs this process executes now (of this session when given). Safe from any thread."""
    with _executing_lock:
        runs = list(_executing.values())
    return runs if session_id is None else [r for r in runs if r.session_id == session_id]


def cancel_executing_run(run_id: str) -> bool:
    """Cancel this run only if this process executes it now; whether it did.

    A cancel of a run that has ended or paused would be kept by the cancellation manager as an
    intent that cancels the run's next start (its continue). The check and the cancel hold the
    lock a cleanup takes, so a run that ends meanwhile is either cancelled before its cleanup
    (which drops the cancel) or not cancelled at all. The manager's cancel runs synchronously
    under the lock.
    """
    with _executing_lock:
        if run_id not in _executing:
            return False
        _cancellation_manager.cancel_run(run_id)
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


def cleanup_run(run_id: str) -> None:
    """Clean up cancellation tracking for a completed run."""
    # It stops executing first: a cancel after this is refused, one before it is dropped below
    _ended(run_id)
    _cancellation_manager.cleanup_run(run_id)


async def acleanup_run(run_id: str) -> None:
    """Clean up cancellation tracking for a completed run (async version)."""
    _ended(run_id)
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
