"""A team is told when a member's continued run failed, and what the member had finished.

The approved tool ran, then the member's next model call failed. The team's model was told
"Task completed (no final output)", so it could not say what was done, or did it again.
"""

from typing import Any, List

import pytest

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.message import Message
from agno.run.base import RunStatus
from agno.run.requirement import RunRequirement
from agno.run.team import TeamRunOutput
from agno.team import Team
from tests.unit.agent.test_continue_result_order import OneTurnModel, create_product, save_picture

_DELEGATE = {"delegate_task_to_member": {"member_id": "apps", "task": "create it"}}
_CALLS = {"create_product": {"title": "x"}, "save_picture": {"url": "u"}}


def _team(db_file: str, seen: List[List[Message]], callable_members: bool, fails: Any = "boom") -> Team:
    """Built again for each call, as a process that only has the database would."""

    def members() -> List[Any]:
        model = OneTurnModel(_CALLS, [], fails=fails)
        return [Agent(name="Apps", id="apps", model=model, tools=[create_product, save_picture], telemetry=False)]

    return Team(
        id="team",
        model=OneTurnModel(_DELEGATE, seen),
        members=members if callable_members else members(),
        cache_callables=False,
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )


def _confirmed(run: TeamRunOutput) -> List[RunRequirement]:
    assert run.status == RunStatus.paused
    requirements = [RunRequirement.from_dict(r.to_dict()) for r in run.requirements or []]
    for requirement in requirements:
        requirement.confirm()
    return requirements


def _check(done: TeamRunOutput, told: List[Message]) -> None:
    assert done.status == RunStatus.completed
    result = next(m for m in told if m.role == "tool").content
    assert "[Apps]: Did not finish. Error: boom" in result
    assert "- create_product: created x" in result
    assert "no final output" not in result
    assert [m.status for m in done.member_responses] == [RunStatus.error]


@pytest.mark.parametrize("callable_members", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_the_team_is_told_of_a_failed_member(tmp_path, stream, callable_members):
    seen: List[List[Message]] = []
    db = str(tmp_path / "team.db")
    paused = _team(db, seen, callable_members).run("go", session_id="s1")
    kwargs: Any = {"run_id": paused.run_id, "session_id": "s1", "requirements": _confirmed(paused)}
    team = _team(db, seen, callable_members)
    if stream:
        events = list(team.continue_run(**kwargs, stream=True, yield_run_output=True))
        done = [e for e in events if isinstance(e, TeamRunOutput)][-1]
    else:
        done = team.continue_run(**kwargs)
    _check(done, seen[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("callable_members", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_the_team_is_told_of_a_failed_member_async(tmp_path, stream, callable_members):
    seen: List[List[Message]] = []
    db = str(tmp_path / "team.db")
    paused = await _team(db, seen, callable_members).arun("go", session_id="s1")
    kwargs: Any = {"run_id": paused.run_id, "session_id": "s1", "requirements": _confirmed(paused)}
    team = _team(db, seen, callable_members)
    if stream:
        events = [e async for e in team.acontinue_run(**kwargs, stream=True, yield_run_output=True)]
        done = [e for e in events if isinstance(e, TeamRunOutput)][-1]
    else:
        done = await team.acontinue_run(**kwargs)
    _check(done, seen[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("error, told", [(RuntimeError("no connection"), "no connection"), (TimeoutError(), "Timeout")])
async def test_the_team_is_told_of_a_member_whose_continue_raised(tmp_path, monkeypatch, error, told):
    seen: List[List[Message]] = []
    db = str(tmp_path / "team.db")
    paused = await _team(db, seen, False).arun("go", session_id="s1")
    acontinue_run = Agent.acontinue_run

    async def finish_then_fail(*args: Any, **kwargs: Any) -> None:
        await acontinue_run(*args, **kwargs)
        raise error

    monkeypatch.setattr(Agent, "acontinue_run", finish_then_fail)
    await _team(db, seen, False).acontinue_run(run_id=paused.run_id, session_id="s1", requirements=_confirmed(paused))
    result = next(m for m in seen[-1] if m.role == "tool").content
    assert f"[Apps]: Did not finish. Error: {told}" in result
    assert "- create_product: created x" in result


def test_the_team_is_told_a_tool_without_a_result_may_have_finished():
    from agno.models.response import ToolExecution
    from agno.run.agent import RunOutput
    from agno.team._run import _member_result_text

    member = Agent(name="Apps")
    paused = RunOutput(tools=[ToolExecution(tool_name="create_product", requires_confirmation=True)])
    for run in (paused, None):
        text = _member_result_text(member, run, error=ConnectionError("dropped"))
        assert "Error: dropped" in text and "may have finished" in text
