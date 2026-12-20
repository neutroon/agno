"""A rejection note sent on the requirement reaches the rejected tool call.

A client that continues a paused run and rejects a gated tool may send the
note on the requirement (``confirmation_note``) while it sets ``confirmed:
false`` on the nested tool_execution, on the requirement, or on both. The
rejected call's message to the model and the stored run read only
``tool_execution.confirmation_note``, so the note has to reach it there; a note
set on tool_execution itself stays authoritative.

Covers RunRequirement.from_dict, the team's merge of the wire decision onto the
stored requirement, and end-to-end continues of a team and an agent (sync,
async, streaming and not) with a scripted model and no network.
"""

import json
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

import pytest

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse, ModelResponseEvent, ToolExecution
from agno.run.agent import RunOutput
from agno.run.requirement import RunRequirement
from agno.run.team import TeamRunOutput
from agno.team import Team
from agno.tools import tool

STOCK_NOTE = "Tool call was rejected"

# =============================================================================
# Helpers
# =============================================================================


def _requirement_dict(**overrides: Any) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "id": "req-1",
        "tool_execution": {
            "tool_name": "delete_file",
            "tool_args": {"path": "/tmp/x"},
            "tool_call_id": "call-1",
            "requires_confirmation": True,
        },
    }
    te_overrides = overrides.pop("tool_execution", {})
    data.update(overrides)
    data["tool_execution"].update(te_overrides)
    return data


def _paused_requirement() -> RunRequirement:
    return RunRequirement(
        tool_execution=ToolExecution(
            tool_name="delete_file",
            tool_args={"path": "/tmp/x"},
            tool_call_id="call-1",
            requires_confirmation=True,
        ),
        id="req-1",
    )


# =============================================================================
# RunRequirement.from_dict
# =============================================================================


class TestFromDict:
    def test_note_on_requirement_reaches_tool_rejected_at_both_levels(self):
        """The reported payload: confirmed false at both levels, note on the requirement."""
        req = RunRequirement.from_dict(
            _requirement_dict(confirmation=False, confirmation_note="Not today", tool_execution={"confirmed": False})
        )
        assert req.tool_execution is not None
        assert req.tool_execution.confirmed is False
        assert req.tool_execution.confirmation_note == "Not today"

    def test_note_on_requirement_reaches_tool_rejected_only_on_tool(self):
        req = RunRequirement.from_dict(
            _requirement_dict(confirmation_note="Not today", tool_execution={"confirmed": False})
        )
        assert req.tool_execution is not None
        assert req.tool_execution.confirmation_note == "Not today"

    def test_note_on_requirement_reaches_tool_rejected_only_on_requirement(self):
        req = RunRequirement.from_dict(_requirement_dict(confirmation=False, confirmation_note="Not today"))
        assert req.tool_execution is not None
        assert req.tool_execution.confirmed is False
        assert req.tool_execution.confirmation_note == "Not today"

    def test_nested_note_stays_authoritative(self):
        req = RunRequirement.from_dict(
            _requirement_dict(
                confirmation=False,
                confirmation_note="outer",
                tool_execution={"confirmed": False, "confirmation_note": "inner"},
            )
        )
        assert req.tool_execution is not None
        assert req.tool_execution.confirmation_note == "inner"

    def test_nested_note_stays_authoritative_when_rejected_only_on_requirement(self):
        req = RunRequirement.from_dict(
            _requirement_dict(
                confirmation=False, confirmation_note="outer", tool_execution={"confirmation_note": "inner"}
            )
        )
        assert req.tool_execution is not None
        assert req.tool_execution.confirmed is False
        assert req.tool_execution.confirmation_note == "inner"

    def test_note_not_copied_onto_a_confirmed_tool(self):
        req = RunRequirement.from_dict(
            _requirement_dict(confirmation=True, confirmation_note="go", tool_execution={"confirmed": True})
        )
        assert req.tool_execution is not None
        assert req.tool_execution.confirmation_note is None

    def test_note_not_copied_when_the_requirement_says_confirmed(self):
        """A stale nested rejection under a requirement-level confirm does not take its note."""
        req = RunRequirement.from_dict(
            _requirement_dict(confirmation=True, confirmation_note="go", tool_execution={"confirmed": False})
        )
        assert req.tool_execution is not None
        assert req.tool_execution.confirmation_note is None

    def test_note_not_copied_onto_an_undecided_tool(self):
        req = RunRequirement.from_dict(_requirement_dict(confirmation_note="hm"))
        assert req.tool_execution is not None
        assert req.tool_execution.confirmed is None
        assert req.tool_execution.confirmation_note is None

    def test_reject_round_trip_keeps_the_note(self):
        req = _paused_requirement()
        req.reject("Not today")
        restored = RunRequirement.from_dict(req.to_dict())
        assert restored.tool_execution is not None
        assert restored.tool_execution.confirmed is False
        assert restored.tool_execution.confirmation_note == "Not today"

    def test_reject_without_note_leaves_tool_note_empty(self):
        req = _paused_requirement()
        req.reject()
        assert req.tool_execution is not None
        assert req.tool_execution.confirmation_note is None
        restored = RunRequirement.from_dict(req.to_dict())
        assert restored.tool_execution is not None
        assert restored.tool_execution.confirmation_note is None


# =============================================================================
# Team: merging the wire decision onto the stored requirement
# =============================================================================


class TestTeamApplyPayload:
    """The team binds the wire decision onto the stored requirement, then carries it onto tool_execution."""

    def _apply(self, wire: Any, stored: bool = True) -> RunRequirement:
        from agno.team._run import _apply_requirements_payload

        run_response = TeamRunOutput(run_id="run-1", session_id="s-1")
        if stored:
            run_response.requirements = [_paused_requirement()]
            assert run_response.requirements[0].tool_execution is not None
            run_response.tools = [run_response.requirements[0].tool_execution]
        _apply_requirements_payload(run_response, [wire])
        assert run_response.requirements and len(run_response.requirements) == 1
        return run_response.requirements[0]

    def test_requirement_note_reaches_stored_tool_rejected_at_both_levels(self):
        wire = RunRequirement.from_dict(
            _requirement_dict(confirmation=False, confirmation_note="Not today", tool_execution={"confirmed": False})
        )
        stored = self._apply(wire)
        assert stored is not wire
        assert stored.confirmation_note == "Not today"
        assert stored.tool_execution is not None
        assert stored.tool_execution.confirmed is False
        assert stored.tool_execution.confirmation_note == "Not today"

    @pytest.mark.parametrize("nested_confirmed", [False, None])
    def test_object_payload_rejected_on_requirement(self, nested_confirmed):
        """A RunRequirement object built by the caller never passes through from_dict."""
        wire = _paused_requirement()
        wire.confirmation = False
        wire.confirmation_note = "Not today"
        assert wire.tool_execution is not None
        wire.tool_execution.confirmed = nested_confirmed
        stored = self._apply(wire)
        assert stored.tool_execution is not None
        assert stored.tool_execution.confirmed is False
        assert stored.tool_execution.confirmation_note == "Not today"

    def test_object_payload_confirmed_on_requirement(self):
        wire = _paused_requirement()
        wire.confirmation = True
        stored = self._apply(wire)
        assert stored.tool_execution is not None
        assert stored.tool_execution.confirmed is True
        assert stored.tool_execution.confirmation_note is None

    def test_payload_without_stored_requirements(self):
        """A bare run object keeps the payload as-is; the note still reaches its tool."""
        wire = _paused_requirement()
        wire.confirmation = False
        wire.confirmation_note = "Not today"
        kept = self._apply(wire, stored=False)
        assert kept is wire
        assert kept.tool_execution is not None
        assert kept.tool_execution.confirmed is False
        assert kept.tool_execution.confirmation_note == "Not today"

    def test_nested_note_stays_authoritative(self):
        wire = RunRequirement.from_dict(
            _requirement_dict(
                confirmation=False,
                confirmation_note="outer",
                tool_execution={"confirmed": False, "confirmation_note": "inner"},
            )
        )
        stored = self._apply(wire)
        assert stored.tool_execution is not None
        assert stored.tool_execution.confirmation_note == "inner"

    def test_confirmed_tool_takes_no_note(self):
        wire = RunRequirement.from_dict(
            _requirement_dict(confirmation=True, confirmation_note="go", tool_execution={"confirmed": True})
        )
        stored = self._apply(wire)
        assert stored.tool_execution is not None
        assert stored.tool_execution.confirmed is True
        assert stored.tool_execution.confirmation_note is None

    def test_refused_payload_leaves_stored_requirement_untouched(self):
        """A payload that binds to no stored requirement is refused, and nothing is carried."""
        from agno.exceptions import RunNotContinuableError
        from agno.team._run import _apply_requirements_payload

        run_response = TeamRunOutput(run_id="run-1", session_id="s-1")
        stored = _paused_requirement()
        run_response.requirements = [stored]
        wire = RunRequirement(
            tool_execution=ToolExecution(tool_name="other", tool_args={}, tool_call_id="call-x"), id="req-x"
        )
        wire.confirmation = False
        wire.confirmation_note = "Not today"
        with pytest.raises(RunNotContinuableError):
            _apply_requirements_payload(run_response, [wire])
        assert run_response.requirements == [stored]
        assert stored.tool_execution is not None
        assert stored.tool_execution.confirmed is None
        assert stored.tool_execution.confirmation_note is None


# =============================================================================
# End to end: continue a paused team or agent run with a rejection
# =============================================================================


class _ScriptedModel(Model):
    """Calls the gated tool on the first turn, then answers; records the messages it is sent."""

    def __init__(self, model_id: str, script: List[tuple]):
        super().__init__(id=model_id, name=model_id, provider="test")
        self._script = list(script)
        self._i = 0
        self.seen: List[List[Message]] = []

    def _next(self, kwargs: Dict[str, Any]) -> ModelResponse:
        self.seen.append(list(kwargs.get("messages") or []))
        turn = self._script[min(self._i, len(self._script) - 1)]
        self._i += 1
        if turn[0] == "tool":
            _, name, args, tcid = turn
            r = ModelResponse(role="assistant")
            r.tool_calls = [{"id": tcid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]
        else:
            r = ModelResponse(content=turn[1], role="assistant")
            r.event = ModelResponseEvent.assistant_response.value
        return r

    def invoke(self, *a, **k):
        return self._next(k)

    async def ainvoke(self, *a, **k):
        return self._next(k)

    def invoke_stream(self, *a, **k) -> Iterator[ModelResponse]:
        yield self._next(k)

    async def ainvoke_stream(self, *a, **k) -> AsyncIterator[ModelResponse]:
        yield self._next(k)

    def _parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()


_EXECUTED: List[str] = []


@tool(requires_confirmation=True)
def delete_file(path: str) -> str:
    """Delete a file."""
    _EXECUTED.append(path)
    return f"Deleted {path}"


def _model(model_id: str) -> _ScriptedModel:
    return _ScriptedModel(model_id, [("tool", "delete_file", {"path": "/tmp/x"}, "tc-del"), ("content", "Okay.")])


# The payload shapes a client may send. Each is the stored requirement's wire
# form with the decision applied.
def _reject_at_both_levels(data: Dict[str, Any]) -> Dict[str, Any]:
    data["confirmation"] = False
    data["confirmation_note"] = "Not today"
    data["tool_execution"]["confirmed"] = False
    return data


def _reject_on_tool_note_on_requirement(data: Dict[str, Any]) -> Dict[str, Any]:
    data["confirmation_note"] = "Not today"
    data["tool_execution"]["confirmed"] = False
    return data


def _reject_on_requirement(data: Dict[str, Any]) -> Dict[str, Any]:
    data["confirmation"] = False
    data["confirmation_note"] = "Not today"
    return data


def _nested_note_wins(data: Dict[str, Any]) -> Dict[str, Any]:
    data["confirmation"] = False
    data["confirmation_note"] = "outer"
    data["tool_execution"]["confirmed"] = False
    data["tool_execution"]["confirmation_note"] = "Not today"
    return data


PAYLOADS = [_reject_at_both_levels, _reject_on_tool_note_on_requirement, _reject_on_requirement, _nested_note_wins]
MODES = ["sync", "sync_stream", "async", "async_stream"]


def _wire(requirements: Optional[List[RunRequirement]], shape) -> List[Dict[str, Any]]:
    assert requirements and len(requirements) == 1
    return [shape(requirements[0].to_dict())]


async def _continue(entity: Any, mode: str, **kwargs: Any) -> None:
    if mode == "sync":
        entity.continue_run(**kwargs)
    elif mode == "sync_stream":
        for _ in entity.continue_run(stream=True, **kwargs):
            pass
    elif mode == "async":
        await entity.acontinue_run(**kwargs)
    else:
        async for _ in entity.acontinue_run(stream=True, **kwargs):
            pass


def _rejection_message(model: _ScriptedModel) -> Message:
    assert model.seen, "the model was not called on continue"
    tool_messages = [m for m in model.seen[-1] if m.role == "tool"]
    assert len(tool_messages) == 1
    return tool_messages[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", PAYLOADS, ids=lambda f: f.__name__.lstrip("_"))
async def test_team_continue_rejection_carries_the_note(tmp_path, mode, shape):
    _EXECUTED.clear()
    db_file = str(tmp_path / "team.db")
    team = Team(
        name="Ops",
        id="ops",
        model=_model("m-team"),
        members=[],
        tools=[delete_file],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )
    paused = team.run("Delete /tmp/x", session_id="s-team")
    assert paused.is_paused

    resumed_model = _ScriptedModel("m-team-2", [("content", "Okay.")])
    fresh = Team(
        name="Ops",
        id="ops",
        model=resumed_model,
        members=[],
        tools=[delete_file],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )
    await _continue(
        fresh, mode, run_id=paused.run_id, session_id="s-team", requirements=_wire(paused.requirements, shape)
    )

    assert _EXECUTED == []
    assert "Not today" in str(_rejection_message(resumed_model).content)

    stored = SqliteDb(db_file=db_file).get_run(paused.run_id)
    assert isinstance(stored, TeamRunOutput)
    rejected = [t for t in stored.tools or [] if t.tool_name == "delete_file"]
    assert len(rejected) == 1
    assert rejected[0].confirmed is False
    assert rejected[0].confirmation_note == "Not today"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", PAYLOADS, ids=lambda f: f.__name__.lstrip("_"))
async def test_agent_continue_rejection_carries_the_note(tmp_path, mode, shape):
    _EXECUTED.clear()
    db_file = str(tmp_path / "agent.db")
    agent = Agent(
        name="Ops",
        id="ops",
        model=_model("m-agent"),
        tools=[delete_file],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )
    paused = agent.run("Delete /tmp/x", session_id="s-agent")
    assert paused.is_paused

    resumed_model = _ScriptedModel("m-agent-2", [("content", "Okay.")])
    fresh = Agent(
        name="Ops", id="ops", model=resumed_model, tools=[delete_file], db=SqliteDb(db_file=db_file), telemetry=False
    )
    requirements = [RunRequirement.from_dict(d) for d in _wire(paused.requirements, shape)]
    await _continue(fresh, mode, run_id=paused.run_id, session_id="s-agent", requirements=requirements)

    assert _EXECUTED == []
    assert "Not today" in str(_rejection_message(resumed_model).content)

    stored = SqliteDb(db_file=db_file).get_run(paused.run_id)
    assert isinstance(stored, RunOutput)
    rejected = [t for t in stored.tools or [] if t.tool_name == "delete_file"]
    assert len(rejected) == 1
    assert rejected[0].confirmed is False
    assert rejected[0].confirmation_note == "Not today"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("nested_confirmed", [False, None])
async def test_agent_continue_rejection_from_an_object_payload(tmp_path, mode, nested_confirmed):
    """A caller-built RunRequirement (no from_dict) with the note on the requirement only."""
    _EXECUTED.clear()
    db_file = str(tmp_path / "agent-obj.db")
    agent = Agent(
        name="Ops",
        id="ops",
        model=_model("m-agent"),
        tools=[delete_file],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )
    paused = agent.run("Delete /tmp/x", session_id="s-agent-obj")
    assert paused.is_paused and paused.requirements

    req = paused.requirements[0]
    req.confirmation = False
    req.confirmation_note = "Not today"
    assert req.tool_execution is not None
    req.tool_execution.confirmed = nested_confirmed

    resumed_model = _ScriptedModel("m-agent-2", [("content", "Okay.")])
    fresh = Agent(
        name="Ops", id="ops", model=resumed_model, tools=[delete_file], db=SqliteDb(db_file=db_file), telemetry=False
    )
    await _continue(fresh, mode, run_id=paused.run_id, session_id="s-agent-obj", requirements=[req])

    assert _EXECUTED == []
    assert "Not today" in str(_rejection_message(resumed_model).content)
    stored = SqliteDb(db_file=db_file).get_run(paused.run_id)
    assert isinstance(stored, RunOutput)
    assert [t.confirmation_note for t in stored.tools or [] if t.tool_name == "delete_file"] == ["Not today"]


def _member_team(db_file: str, resuming: bool) -> Team:
    member_script = [("content", "Okay.")] if resuming else [("tool", "delete_file", {"path": "/tmp/x"}, "tc-del")]
    leader_script = (
        [("content", "Done.")]
        if resuming
        else [("tool", "delegate_task_to_member", {"member_id": "deleter", "task": "delete it"}, "tc-deleg")]
    )
    member = Agent(
        name="Deleter",
        id="deleter",
        model=_ScriptedModel("m-member", member_script),
        tools=[delete_file],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )
    return Team(
        name="Ops",
        id="ops",
        model=_ScriptedModel("m-leader", leader_script),
        members=[member],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_team_member_continue_rejection_carries_the_note(tmp_path, mode):
    """A member's paused tool, rejected through the team with the note on the requirement."""
    _EXECUTED.clear()
    db_file = str(tmp_path / "member.db")
    paused = _member_team(db_file, resuming=False).run("Delete /tmp/x", session_id="s-member")
    assert paused.is_paused

    fresh = _member_team(db_file, resuming=True)
    member_model = fresh.members[0].model
    assert isinstance(member_model, _ScriptedModel)
    await _continue(
        fresh,
        mode,
        run_id=paused.run_id,
        session_id="s-member",
        requirements=_wire(paused.requirements, _reject_at_both_levels),
    )

    assert _EXECUTED == []
    assert "Not today" in str(_rejection_message(member_model).content)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_agent_continue_confirmation_from_an_object_payload(tmp_path, mode):
    """A caller-built RunRequirement confirmed on the requirement alone runs the tool."""
    _EXECUTED.clear()
    db_file = str(tmp_path / "agent-ok.db")
    agent = Agent(
        name="Ops",
        id="ops",
        model=_model("m-agent"),
        tools=[delete_file],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )
    paused = agent.run("Delete /tmp/x", session_id="s-agent-ok")
    assert paused.is_paused and paused.requirements

    req = paused.requirements[0]
    req.confirmation = True

    fresh = Agent(
        name="Ops",
        id="ops",
        model=_ScriptedModel("m-agent-2", [("content", "Okay.")]),
        tools=[delete_file],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )
    await _continue(fresh, mode, run_id=paused.run_id, session_id="s-agent-ok", requirements=[req])
    assert _EXECUTED == ["/tmp/x"]


class TestOnlyPendingConfirmations:
    def test_executed_call_is_not_rewritten(self):
        req = _paused_requirement()
        assert req.tool_execution is not None
        req.tool_execution.result = "Deleted /tmp/x"
        req.confirmation = False
        req.confirmation_note = "Not today"
        req.apply_confirmation_to_tool_execution()
        assert req.tool_execution.confirmed is None
        assert req.tool_execution.confirmation_note is None

    def test_call_that_needs_no_confirmation_is_not_rewritten(self):
        req = RunRequirement(
            tool_execution=ToolExecution(
                tool_name="run_query", tool_args={}, tool_call_id="call-2", requires_confirmation=False
            )
        )
        req.confirmation = False
        req.confirmation_note = "Not today"
        req.apply_confirmation_to_tool_execution()
        assert req.tool_execution is not None
        assert req.tool_execution.confirmed is None
        assert req.tool_execution.confirmation_note is None

    def test_agent_apply_leaves_an_executed_shared_call_alone(self):
        from agno.agent._run import _apply_requirement_tools

        executed = ToolExecution(
            tool_name="run_query",
            tool_args={},
            tool_call_id="call-2",
            external_execution_required=True,
            result="42",
        )
        req = RunRequirement(tool_execution=executed)
        req.confirmation = False
        req.confirmation_note = "Not today"
        run_response = RunOutput(run_id="run-1", session_id="s-1", tools=[executed])
        _apply_requirement_tools(run_response, [req])
        assert run_response.tools == [executed]
        assert executed.confirmed is None
        assert executed.confirmation_note is None


def test_from_dict_minimal_tool_execution_takes_the_decision():
    """A payload whose tool_execution omits requires_confirmation still carries the decision."""
    req = RunRequirement.from_dict(
        {
            "id": "req-1",
            "confirmation": False,
            "confirmation_note": "Not today",
            "tool_execution": {"tool_name": "delete_file", "tool_call_id": "call-1"},
        }
    )
    assert req.tool_execution is not None
    assert req.tool_execution.confirmed is False
    assert req.tool_execution.confirmation_note == "Not today"
    confirmed = RunRequirement.from_dict(
        {"id": "req-1", "confirmation": True, "tool_execution": {"tool_name": "delete_file", "tool_call_id": "call-1"}}
    )
    assert confirmed.tool_execution is not None
    assert confirmed.tool_execution.confirmed is True


# =============================================================================
# Team: a refused continue with no stored requirements leaves the run's tools as they were
# =============================================================================


def _refusing_gate(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("Approval is still pending. Resolve the approval before continuing this run.")


async def _arefusing_gate(*args: Any, **kwargs: Any) -> None:
    _refusing_gate()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", MODES)
async def test_team_refused_payload_without_stored_requirements_is_undone(tmp_path, mode):
    """A payload kept as-is (nothing stored) shares the run's tool objects; a refusal undoes its decision.

    The payload wraps the run's own paused tool call and confirms it on the
    requirement alone. The approval gate refuses (still pending). The decision
    carried onto the shared tool call must be undone, or a retry with no
    payload would resume with the call confirmed and run it.
    """
    from unittest.mock import patch

    _EXECUTED.clear()
    db_file = str(tmp_path / "refused.db")
    team = Team(
        name="Ops",
        id="ops",
        model=_model("m-team"),
        members=[],
        tools=[delete_file],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )
    paused = team.run("Delete /tmp/x", session_id="s-refused")
    assert paused.is_paused and paused.tools
    gated = [t for t in paused.tools if t.tool_name == "delete_file"]
    assert len(gated) == 1
    shared_tool = gated[0]
    paused.requirements = None

    req = RunRequirement(tool_execution=shared_tool)
    req.confirmation = True

    fresh = Team(
        name="Ops",
        id="ops",
        model=_ScriptedModel("m-team-2", [("content", "Okay.")]),
        members=[],
        tools=[delete_file],
        db=SqliteDb(db_file=db_file),
        telemetry=False,
    )
    with (
        patch("agno.run.approval.check_and_apply_approval_resolution", _refusing_gate),
        patch("agno.run.approval.acheck_and_apply_approval_resolution", _arefusing_gate),
    ):
        with pytest.raises(ValueError, match="still pending"):
            await _continue(fresh, mode, run_response=paused, session_id="s-refused", requirements=[req])

        assert shared_tool.confirmed is None
        assert shared_tool.confirmation_note is None
        assert _EXECUTED == []

        # A retry with no payload must not run the call whose approval is still pending.
        try:
            await _continue(fresh, mode, run_response=paused, session_id="s-refused")
        except Exception:
            pass
    assert _EXECUTED == []
