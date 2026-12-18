"""A Slack handler's detached task is tagged with the session it works for once it knows it."""

import asyncio
from types import SimpleNamespace

import pytest

from agno.os.interfaces.slack.context import event_context_from_run, new_event_context, resolve_context
from agno.os.interfaces.slack.runs import SlackRuns
from agno.run.background import pending_for_session
from tests.unit.os.interfaces.conftest import make_async_client_mock, make_ctx, make_event_body


async def _tags_inside_a_handler(work) -> list:
    """Run ``work`` on a task SlackRuns spawned, and read the tags of the session it resolved."""
    seen: list = []

    async def handler() -> None:
        session_id = await work()
        seen.extend((t.session_id, t.run_id, t.user_id) for t in pending_for_session(session_id))

    task = SlackRuns().spawn(handler())
    await task
    return seen


@pytest.mark.asyncio
async def test_a_message_handler_is_tagged_once_its_context_is_resolved():
    ctx = make_ctx()
    client = make_async_client_mock()

    async def work() -> str:
        event_context = new_event_context(make_event_body(), ctx)
        resolved = await resolve_context(event_context, make_event_body(), client, ctx)
        return resolved.session_id

    seen = await _tags_inside_a_handler(work)
    assert len(seen) == 1 and seen[0][0] and seen[0][1]


@pytest.mark.asyncio
async def test_a_handler_for_a_stored_run_is_tagged_with_its_session():
    run = SimpleNamespace(run_id="run-stored", session_id="agent-1:C9:3.0", user_id="alice")

    async def work() -> str:
        event_context = await event_context_from_run(make_ctx(), run, owner="U_CARD")
        return event_context.session_id

    assert await _tags_inside_a_handler(work) == [("agent-1:C9:3.0", "run-stored", "alice")]


@pytest.mark.asyncio
async def test_a_handler_is_untagged_before_it_knows_its_session():
    started, done = asyncio.Event(), asyncio.Event()

    async def handler() -> None:
        started.set()
        await done.wait()

    runs = SlackRuns()
    task = runs.spawn(handler())
    await started.wait()
    from agno.run.background import pending_tasks

    assert [t for t in pending_tasks() if t.task is task] and all(
        t.session_id is None for t in pending_tasks() if t.task is task
    )
    done.set()
    await task
