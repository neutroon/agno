"""A paused member of a team with callable members keeps its own messages until its run ends.

A save cannot call the members factory, so the member that owns a paused run was unknown there and
its run was stored without the tool calls and results it had finished. The continue then handed the
member's model a conversation with that work missing, and the model did it again.
"""

import json
from typing import Any, AsyncIterator, Iterator, List, Optional

import pytest

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse, ModelResponseEvent
from agno.run.agent import RunOutput
from agno.run.base import RunStatus
from agno.run.requirement import RunRequirement
from agno.run.team import TeamRunOutput
from agno.team import Team
from agno.tools import tool

_SEEN: List[List[Message]] = []
_DONE: List[str] = []


class _StepsModel(Model):
    """Calls each tool whose result is not in the conversation, one per turn, then answers.

    It keeps no state: a finished step missing from the conversation is done again.
    """

    def __init__(self, model_id: str, steps: List[tuple], answer: str, seen: Optional[List[List[Message]]] = None):
        super().__init__(id=model_id, name=model_id, provider="test")
        self._steps = steps
        self._answer = answer
        self._seen = seen

    def _next(self, messages: List[Message]) -> ModelResponse:
        if self._seen is not None:
            self._seen.append(list(messages))
        finished = {m.tool_call_id for m in messages if m.role == "tool"}
        for name, args in self._steps:
            if f"tc-{name}" not in finished:
                r = ModelResponse(role="assistant")
                r.tool_calls = [
                    {
                        "id": f"tc-{name}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ]
                return r
        r = ModelResponse(content=self._answer, role="assistant")
        r.event = ModelResponseEvent.assistant_response.value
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


@tool
def find_address(name: str) -> str:
    _DONE.append("find_address")
    return f"{name}@example.com"


@tool(requires_confirmation=True)
def send_email(to: str) -> str:
    _DONE.append("send_email")
    return f"Email sent to {to}"


@tool(requires_confirmation=True)
def send_sms(to: str) -> str:
    _DONE.append("send_sms")
    return f"SMS sent to {to}"


_FIND = ("find_address", {"name": "a"})
_EMAIL = ("send_email", {"to": "a@example.com"})
_SMS = ("send_sms", {"to": "+100"})


@pytest.fixture(autouse=True)
def _clear():
    _SEEN.clear()
    _DONE.clear()


def _team(db: SqliteDb, team_id: str, member_id: str, members: Any) -> Team:
    return Team(
        name=team_id,
        id=team_id,
        model=_StepsModel(
            f"m-{team_id}", [("delegate_task_to_member", {"member_id": member_id, "task": "send it"})], "All done."
        ),
        members=members,
        cache_callables=False,
        db=db,
        telemetry=False,
    )


def _build_team(db_file: str, steps: Optional[List[tuple]] = None, nested: bool = False, **member_kwargs: Any) -> Team:
    """Built again for each call, as a process that only has the database would."""
    db = SqliteDb(db_file=db_file)

    def members() -> List[Any]:
        return [
            Agent(
                name="Emailer",
                id="emailer",
                model=_StepsModel("m-emailer", steps or [_FIND, _EMAIL], "Email sent.", seen=_SEEN),
                tools=[find_address, send_email, send_sms],
                db=db,
                telemetry=False,
                **member_kwargs,
            )
        ]

    if nested:
        # The factory builds a sub-team, whose own members are a plain list
        return _team(db, "org-team", "comms-team", lambda: [_team(db, "comms-team", "emailer", members())])
    return _team(db, "comms-team", "emailer", members)


def _confirmed(run: TeamRunOutput) -> List[RunRequirement]:
    confirmed = []
    for data in [r.to_dict() for r in run.requirements or [] if not r.is_resolved()]:
        req = RunRequirement.from_dict(data)
        req.confirm()
        confirmed.append(req)
    return confirmed


def _run(team: Team, stream: bool) -> TeamRunOutput:
    if stream:
        events = list(team.run("Email a", session_id="s1", stream=True, yield_run_output=True))
        return [e for e in events if isinstance(e, TeamRunOutput)][-1]
    return team.run("Email a", session_id="s1")


def _continue(team: Team, paused: TeamRunOutput, stream: bool) -> TeamRunOutput:
    kwargs: Any = {"run_id": paused.run_id, "session_id": "s1", "requirements": _confirmed(paused)}
    if stream:
        events = list(team.continue_run(**kwargs, stream=True, yield_run_output=True))
        return [e for e in events if isinstance(e, TeamRunOutput)][-1]
    return team.continue_run(**kwargs)


async def _arun(team: Team, stream: bool) -> TeamRunOutput:
    if stream:
        events = [e async for e in team.arun("Email a", session_id="s1", stream=True, yield_run_output=True)]
        return [e for e in events if isinstance(e, TeamRunOutput)][-1]
    return await team.arun("Email a", session_id="s1")


async def _acontinue(team: Team, paused: TeamRunOutput, stream: bool) -> TeamRunOutput:
    kwargs: Any = {"run_id": paused.run_id, "session_id": "s1", "requirements": _confirmed(paused)}
    if stream:
        events = [e async for e in team.acontinue_run(**kwargs, stream=True, yield_run_output=True)]
        return [e for e in events if isinstance(e, TeamRunOutput)][-1]
    return await team.acontinue_run(**kwargs)


def _stored_team_runs(db_file: str) -> List[TeamRunOutput]:
    session = SqliteDb(db_file=db_file).get_session(session_id="s1", session_type="team")
    assert session is not None
    return [r for r in session.runs or [] if isinstance(r, TeamRunOutput)]


def _paused_member_copies(runs: List[Any]) -> List[RunOutput]:
    """The member's runs kept inside the stored team runs, at every depth."""
    found: List[RunOutput] = []
    for run in runs:
        for member_run in getattr(run, "member_responses", None) or []:
            if isinstance(member_run, RunOutput):
                found.append(member_run)
            else:
                found.extend(_paused_member_copies([member_run]))
    return found


def _tool_results(messages: Optional[List[Message]]) -> List[Any]:
    return [(m.tool_call_id, m.content) for m in messages or [] if m.role == "tool"]


def _assert_paused(run: TeamRunOutput) -> None:
    assert run.status == RunStatus.paused
    assert _DONE == ["find_address"]
    _SEEN.clear()


def _assert_resumed_with_its_own_work(run: TeamRunOutput, db_file: str) -> None:
    assert run.status == RunStatus.completed
    # The first messages the member's model receives after the approval
    assert _tool_results(_SEEN[0]) == [
        ("tc-find_address", "a@example.com"),
        ("tc-send_email", "Email sent to a@example.com"),
    ]
    calls = [call["id"] for m in _SEEN[0] if m.role == "assistant" for call in m.tool_calls or []]
    assert calls == ["tc-find_address", "tc-send_email"]
    assert _DONE == ["find_address", "send_email"], "finished work must not be repeated"
    # A completed member run is not kept inside the team run
    assert all(r.member_responses == [] for r in _stored_team_runs(db_file))


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_callable_member_resumes_with_its_finished_tool_calls(tmp_path, stream, nested):
    db_file = str(tmp_path / "team.db")
    paused = _run(_build_team(db_file, nested=nested), stream)
    _assert_paused(paused)
    run = _continue(_build_team(db_file, nested=nested), paused, stream)
    _assert_resumed_with_its_own_work(run, db_file)


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_callable_member_resumes_with_its_finished_tool_calls_async(tmp_path, stream, nested):
    db_file = str(tmp_path / "team.db")
    paused = await _arun(_build_team(db_file, nested=nested), stream)
    _assert_paused(paused)
    run = await _acontinue(_build_team(db_file, nested=nested), paused, stream)
    _assert_resumed_with_its_own_work(run, db_file)


def test_saving_a_loaded_paused_run_again_keeps_the_members_messages(tmp_path):
    """A paused run read back from the database is saved again, e.g. when a continue starts."""
    db_file = str(tmp_path / "team.db")
    paused = _run(_build_team(db_file), stream=False)
    _assert_paused(paused)

    team = _build_team(db_file)
    session = team.get_session(session_id="s1")
    assert session is not None
    team.save_session(session)
    from agno.team._session import save_run

    for stored in [r for r in session.runs or [] if isinstance(r, TeamRunOutput)]:
        save_run(team, run=stored, session_id="s1")

    run = _continue(_build_team(db_file), paused, stream=False)
    _assert_resumed_with_its_own_work(run, db_file)


def _assert_second_pause_stored_without_tool_results(run: TeamRunOutput, db_file: str) -> None:
    assert run.status == RunStatus.paused
    assert _DONE == ["send_email"]
    copies = _paused_member_copies(_stored_team_runs(db_file))
    assert copies
    for copy in copies:
        assert _tool_results(copy.messages) == []
        calls = [call["id"] for m in copy.messages or [] if m.role == "assistant" for call in m.tool_calls or []]
        assert calls == ["tc-send_sms"], "the pending call stays, for the resume"


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_callable_member_that_stores_no_tool_messages_is_still_honoured(tmp_path, stream, nested):
    db_file = str(tmp_path / "team.db")
    options: Any = {"steps": [_EMAIL, _SMS], "nested": nested, "store_tool_messages": False}
    paused = _run(_build_team(db_file, **options), stream)
    run = _continue(_build_team(db_file, **options), paused, stream)
    _assert_second_pause_stored_without_tool_results(run, db_file)


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_callable_member_that_stores_no_tool_messages_is_still_honoured_async(tmp_path, stream, nested):
    db_file = str(tmp_path / "team.db")
    options: Any = {"steps": [_EMAIL, _SMS], "nested": nested, "store_tool_messages": False}
    paused = await _arun(_build_team(db_file, **options), stream)
    run = await _acontinue(_build_team(db_file, **options), paused, stream)
    _assert_second_pause_stored_without_tool_results(run, db_file)
