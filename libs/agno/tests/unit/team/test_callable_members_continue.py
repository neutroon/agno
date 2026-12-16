"""A team with callable members or tools can continue a paused run.

Callable members and tools were resolved only on runs, never on continue: routing a member's
requirement found no member and raised RunNotContinuableError, and an async continue ran without
the team's callable tools.
"""

import json
from typing import Any, AsyncIterator, Iterable, Iterator, List

import pytest

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse, ModelResponseEvent
from agno.run.base import RunStatus
from agno.run.requirement import RunRequirement
from agno.run.team import TeamRunOutput
from agno.team import Team
from agno.tools import tool


class _ToolThenAnswerModel(Model):
    """Calls one tool, then answers once the tool result is in the conversation.

    It keeps no state, so a member built again by the factory on continue picks up where the
    paused one stopped.
    """

    def __init__(self, model_id: str, tool_name: str, tool_args: dict, answer: str):
        super().__init__(id=model_id, name=model_id, provider="test")
        self._call_name = tool_name
        self._call_args = tool_args
        self._answer = answer

    def _next(self, messages: List[Message]) -> ModelResponse:
        if any(m.role == "tool" for m in messages):
            r = ModelResponse(content=self._answer, role="assistant")
            r.event = ModelResponseEvent.assistant_response.value
            return r
        r = ModelResponse(role="assistant")
        r.tool_calls = [
            {
                "id": f"tc-{self._call_name}",
                "type": "function",
                "function": {"name": self._call_name, "arguments": json.dumps(self._call_args)},
            }
        ]
        return r

    def invoke(self, messages: List[Message], *a, **k):
        return self._next(messages)

    async def ainvoke(self, messages: List[Message], *a, **k):
        return self._next(messages)

    def invoke_stream(self, messages: List[Message], *a, **k) -> Iterator[ModelResponse]:
        yield self._next(messages)

    async def ainvoke_stream(self, messages: List[Message], *a, **k) -> AsyncIterator[ModelResponse]:
        yield self._next(messages)

    def parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()


_SENT: List[str] = []


@tool(requires_confirmation=True)
def send_email(to: str) -> str:
    _SENT.append(to)
    return f"Email sent to {to}"


_FACTORY_CALLS: List[int] = []


def _build_team(db: SqliteDb) -> Team:
    def members() -> List[Agent]:
        # A new member on every call: the factory is called again on continue
        _FACTORY_CALLS.append(1)
        return [
            Agent(
                name="Emailer",
                id="emailer",
                model=_ToolThenAnswerModel("m-emailer", "send_email", {"to": "a@example.com"}, "Email sent."),
                tools=[send_email],
                db=db,
                telemetry=False,
            )
        ]

    return Team(
        name="Comms Team",
        id="comms-team",
        model=_ToolThenAnswerModel(
            "m-leader", "delegate_task_to_member", {"member_id": "emailer", "task": "send it"}, "All done."
        ),
        members=members,
        cache_callables=False,
        db=db,
        telemetry=False,
    )


def _confirmed(requirements: Any) -> List[RunRequirement]:
    confirmed = []
    for data in [r.to_dict() for r in requirements or []]:
        req = RunRequirement.from_dict(data)
        req.confirm()
        confirmed.append(req)
    return confirmed


def _run_output(events: Iterable[Any]) -> TeamRunOutput:
    return [e for e in events if isinstance(e, TeamRunOutput)][-1]


def _assert_paused_on_member(run: TeamRunOutput) -> None:
    assert run.status == RunStatus.paused
    assert run.requirements and run.requirements[0].member_agent_id == "emailer"
    assert _SENT == []


def _assert_completed(run: TeamRunOutput) -> None:
    assert run.status == RunStatus.completed
    assert run.content == "All done."
    assert _SENT == ["a@example.com"]


@pytest.mark.parametrize("stream", [False, True])
def test_continue_run_routes_to_a_callable_member(tmp_path, stream):
    _SENT.clear()
    team = _build_team(SqliteDb(db_file=str(tmp_path / "team.db")))
    if stream:
        paused = _run_output(team.run("Email a@example.com", session_id="s1", stream=True, yield_run_output=True))
    else:
        paused = team.run("Email a@example.com", session_id="s1")
    _assert_paused_on_member(paused)

    requirements = _confirmed(paused.requirements)
    _FACTORY_CALLS.clear()
    if stream:
        run = _run_output(
            team.continue_run(
                run_id=paused.run_id,
                session_id="s1",
                requirements=requirements,
                stream=True,
                yield_run_output=True,
            )
        )
    else:
        run = team.continue_run(run_id=paused.run_id, session_id="s1", requirements=requirements)
    _assert_completed(run)
    # Resolved once: the member the requirement went to is the one the leader then sees
    assert len(_FACTORY_CALLS) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_acontinue_run_routes_to_a_callable_member(tmp_path, stream):
    _SENT.clear()
    team = _build_team(SqliteDb(db_file=str(tmp_path / "team.db")))
    if stream:
        paused = _run_output(
            [e async for e in team.arun("Email a@example.com", session_id="s1", stream=True, yield_run_output=True)]
        )
    else:
        paused = await team.arun("Email a@example.com", session_id="s1")
    _assert_paused_on_member(paused)

    requirements = _confirmed(paused.requirements)
    _FACTORY_CALLS.clear()
    if stream:
        run = _run_output(
            [
                e
                async for e in team.acontinue_run(
                    run_id=paused.run_id,
                    session_id="s1",
                    requirements=requirements,
                    stream=True,
                    yield_run_output=True,
                )
            ]
        )
    else:
        run = await team.acontinue_run(run_id=paused.run_id, session_id="s1", requirements=requirements)
    _assert_completed(run)
    assert len(_FACTORY_CALLS) == 1


def _build_team_with_callable_tools(db: SqliteDb) -> Team:
    return Team(
        name="Comms Team",
        id="comms-team",
        model=_ToolThenAnswerModel("m-leader", "send_email", {"to": "a@example.com"}, "All done."),
        members=[],
        tools=lambda: [send_email],
        cache_callables=False,
        db=db,
        telemetry=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_acontinue_run_resolves_callable_tools(tmp_path, stream):
    _SENT.clear()
    team = _build_team_with_callable_tools(SqliteDb(db_file=str(tmp_path / "team.db")))
    paused = await team.arun("Email a@example.com", session_id="s1")
    assert paused.status == RunStatus.paused
    assert _SENT == []

    requirements = _confirmed(paused.requirements)
    if stream:
        run = _run_output(
            [
                e
                async for e in team.acontinue_run(
                    run_id=paused.run_id,
                    session_id="s1",
                    requirements=requirements,
                    stream=True,
                    yield_run_output=True,
                )
            ]
        )
    else:
        run = await team.acontinue_run(run_id=paused.run_id, session_id="s1", requirements=requirements)
    _assert_completed(run)


def _build_team_with_sub_team(db: SqliteDb) -> Team:
    def members() -> List[Any]:
        sub_team = Team(
            name="Research Team",
            id="research-team",
            model=_ToolThenAnswerModel("m-sub", "delegate_task_to_member", {"member_id": "reader"}, "Read."),
            members=[Agent(name="Reader", id="reader", telemetry=False)],
            db=db,
            telemetry=False,
        )
        emailer = Agent(
            name="Emailer",
            id="emailer",
            model=_ToolThenAnswerModel("m-emailer", "send_email", {"to": "a@example.com"}, "Email sent."),
            tools=[send_email],
            db=db,
            telemetry=False,
        )
        # The sub-team first: finding the emailer searches the sub-team's members before it
        return [sub_team, emailer]

    return Team(
        name="Comms Team",
        id="comms-team",
        model=_ToolThenAnswerModel(
            "m-leader", "delegate_task_to_member", {"member_id": "emailer", "task": "send it"}, "All done."
        ),
        members=members,
        cache_callables=False,
        db=db,
        telemetry=False,
    )


def test_continue_run_resumes_a_member_listed_after_a_sub_team(tmp_path):
    """A sub-team searched with the parent's resolved members found itself again, without end."""
    _SENT.clear()
    team = _build_team_with_sub_team(SqliteDb(db_file=str(tmp_path / "team.db")))
    paused = team.run("Email a@example.com", session_id="s1")
    _assert_paused_on_member(paused)

    run = team.continue_run(run_id=paused.run_id, session_id="s1", requirements=_confirmed(paused.requirements))
    _assert_completed(run)


@pytest.mark.asyncio
async def test_acontinue_run_resumes_a_member_listed_after_a_sub_team(tmp_path):
    _SENT.clear()
    team = _build_team_with_sub_team(SqliteDb(db_file=str(tmp_path / "team.db")))
    paused = await team.arun("Email a@example.com", session_id="s1")
    _assert_paused_on_member(paused)

    run = await team.acontinue_run(run_id=paused.run_id, session_id="s1", requirements=_confirmed(paused.requirements))
    _assert_completed(run)
