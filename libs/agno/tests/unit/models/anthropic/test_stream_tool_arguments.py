"""Claude's tool input is streamed as ToolCallArgsDelta events, for the tools that ask for it.

The streams are the Anthropic SDK's own: the SDK parses SSE bytes served by a mock transport.
"""

import json
from itertools import zip_longest
from typing import Any, Dict, List, Tuple

import httpx2
import pytest
from anthropic import Anthropic, AsyncAnthropic

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.anthropic.claude import Claude
from agno.models.message import Message
from agno.models.response import ModelResponse
from agno.os.managers import EventsBuffer
from agno.run.agent import RunEvent, ToolCallArgsDeltaEvent, run_output_event_from_dict
from agno.run.team import TeamRunEvent, team_run_output_event_from_dict
from agno.run.team import ToolCallArgsDeltaEvent as TeamToolCallArgsDeltaEvent
from agno.run.workflow import WorkflowRunOutput
from agno.team import Team
from agno.tools import Toolkit, tool
from agno.tools.function import Function
from agno.workflow import Step, Workflow

_MODEL = "claude-haiku-5-5"
_ARGS = {"filename": "notes.md", "content": 'Line "one"\n' + "é and more text. " * 20}
# As Claude may write it: spaced and escaped unlike json.dumps of the finished call
_TEXT = json.dumps(_ARGS, indent=1, ensure_ascii=False)
_SECRET = {"key": "do-not-stream-" + "x" * 100}


def _event(name: str, **data: Any) -> str:
    return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"


def _start() -> str:
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": _MODEL,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 1},
    }
    return _event("message_start", message=message)


def _end(stop_reason: str) -> str:
    delta = {"stop_reason": stop_reason, "stop_sequence": None}
    return _event("message_delta", delta=delta, usage={"output_tokens": 5}) + _event("message_stop")


def _tool_start(index: int, call_id: str, name: str) -> str:
    block = {"type": "tool_use", "id": call_id, "name": name, "input": {}}
    return _event("content_block_start", index=index, content_block=block)


def _json(index: int, text: str) -> str:
    return _event("content_block_delta", index=index, delta={"type": "input_json_delta", "partial_json": text})


def _block_stop(index: int) -> str:
    return _event("content_block_stop", index=index)


def _pieces(text: str, size: int = 5) -> List[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def _tool(index: int, call_id: str, name: str, text: str) -> str:
    pieces = "".join(_json(index, piece) for piece in ["", *_pieces(text)])
    return _tool_start(index, call_id, name) + pieces + _block_stop(index)


def _answer(text: str = "Done") -> str:
    block = _event("content_block_start", index=0, content_block={"type": "text", "text": ""})
    delta = _event("content_block_delta", index=0, delta={"type": "text_delta", "text": text})
    return _start() + block + delta + _block_stop(0) + _end("end_turn")


def _calls(*tools: str) -> str:
    return _start() + "".join(tools) + _end("tool_use")


def _broken(text: str) -> str:
    error = {"type": "overloaded_error", "message": "Overloaded"}
    return _start() + _tool_start(0, "toolu_lost", "write_file") + _json(0, text) + _event("error", error=error)


def _claude(*bodies: str, beta: bool = False, **kwargs: Any) -> Claude:
    remaining = list(bodies)

    def handle(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=remaining.pop(0).encode())

    transport = httpx2.MockTransport(handle)
    client: Dict[str, Any] = dict(api_key="test-key", max_retries=0)
    return Claude(
        id=_MODEL,
        betas=["context-management-2025-06-27"] if beta else None,
        client=Anthropic(http_client=httpx2.Client(transport=transport), **client),
        async_client=AsyncAnthropic(http_client=httpx2.AsyncClient(transport=transport), **client),
        **kwargs,
    )


def write_file(filename: str, content: str) -> str:
    """Write a file."""
    return "saved"


def use_key(key: str) -> str:
    """Use a key."""
    return "used"


def _toolkit(stream: bool = True) -> Toolkit:
    return Toolkit(
        name="files",
        tools=[write_file, use_key],
        stream_arguments_tools=["write_file"] if stream else None,
    )


async def _run(runner: Any, use_async: bool, **kwargs: Any) -> List[Any]:
    kwargs = {"stream": True, "stream_events": True, **kwargs}
    if use_async:
        return [event async for event in runner.arun("Write it", **kwargs)]
    return list(runner.run("Write it", **kwargs))


def _deltas(events: List[Any]) -> List[Any]:
    return [e for e in events if isinstance(e, (ToolCallArgsDeltaEvent, TeamToolCallArgsDeltaEvent))]


def _joined(events: List[Any]) -> Dict[Tuple[str, str], str]:
    joined: Dict[Tuple[str, str], str] = {}
    for event in _deltas(events):
        # Every event names its call, so a reader never has to remember an earlier one
        assert event.tool_call_id and event.tool_name and event.tool_args_delta
        key = (event.tool_call_id, event.tool_name)
        joined[key] = joined.get(key, "") + event.tool_args_delta
    return joined


def _agent(model: Claude, stream: bool = True, **kwargs: Any) -> Agent:
    return Agent(id="writer", name="Writer", model=model, tools=[_toolkit(stream)], telemetry=False, **kwargs)


both = pytest.mark.parametrize("use_async", [False, True])


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("beta", [False, True])
async def test_the_fragments_are_the_exact_argument_text_and_come_before_the_call(use_async, beta):
    model = _claude(_calls(_tool(0, "toolu_1", "write_file", _TEXT)), _answer(), beta=beta)
    events = await _run(_agent(model), use_async)

    assert _joined(events) == {("toolu_1", "write_file"): _TEXT}
    deltas = _deltas(events)
    assert all(64 <= len(d.tool_args_delta) < 64 + 5 for d in deltas[:-1])
    assert {(d.event, d.agent_id, d.run_id) for d in deltas} == {("ToolCallArgsDelta", "writer", events[0].run_id)}
    names = [e.event for e in events]
    last_delta = max(i for i, name in enumerate(names) if name == "ToolCallArgsDelta")
    assert last_delta < names.index("ToolCallStarted") < names.index("ToolCallCompleted")


@pytest.mark.asyncio
@both
async def test_parallel_calls_keep_their_own_fragments_and_other_tools_send_none(use_async):
    second = json.dumps({"filename": "b.md", "content": "short"})
    # The first two blocks are interleaved, as the block index allows
    interleaved = _tool_start(0, "toolu_a", "write_file") + _tool_start(1, "toolu_b", "write_file")
    interleaved += "".join(_json(0, piece) + _json(1, other) for piece, other in zip(_pieces(_TEXT), _pieces(second)))
    rest = "".join(_json(0, piece) for piece in _pieces(_TEXT)[len(_pieces(second)) :])
    interleaved += rest + _block_stop(1) + _block_stop(0)
    model = _claude(_calls(interleaved, _tool(2, "toolu_c", "use_key", json.dumps(_SECRET))), _answer())
    events = await _run(_agent(model), use_async)

    assert _joined(events) == {("toolu_a", "write_file"): _TEXT, ("toolu_b", "write_file"): second}
    completed = [e.tool.tool_name for e in events if e.event == "ToolCallCompleted"]
    assert sorted(completed) == ["use_key", "write_file", "write_file"]


@pytest.mark.asyncio
@both
async def test_nothing_is_sent_when_no_tool_opts_in_or_events_are_not_streamed(use_async):
    def model() -> Claude:
        return _claude(_calls(_tool(0, "toolu_1", "write_file", _TEXT)), _answer())

    assert _deltas(await _run(_agent(model(), stream=False), use_async)) == []
    assert _deltas(await _run(_agent(model()), use_async, stream_events=False)) == []


@pytest.mark.asyncio
@both
async def test_the_run_is_the_same_with_and_without_the_fragments(use_async):
    async def run(stream: bool) -> Tuple[List[str], Any]:
        model = _claude(_calls(_tool(0, "toolu_1", "write_file", _TEXT)), _answer())
        # events_to_skip replaces the default list, and still no fragment is stored
        agent = _agent(model, stream, db=InMemoryDb(), session_id="s", store_events=True, events_to_skip=[])
        events = await _run(agent, use_async)
        assert bool(_deltas(events)) is stream
        output = agent.get_last_run_output(session_id="s")
        return [e.event for e in events if e.event != "ToolCallArgsDelta"], output

    with_names, with_fragments = await run(True)
    without_names, without_fragments = await run(False)

    assert with_names == without_names
    assert [e.event for e in with_fragments.events] == [e.event for e in without_fragments.events]
    for output in (with_fragments, without_fragments):
        assert output.content == "Done"
        assert [t.tool_args for t in output.tools] == [_ARGS]
        assert output.metrics.total_tokens == 30
        call = next(m for m in output.messages if m.tool_calls)
        assert json.loads(call.tool_calls[0]["function"]["arguments"]) == _ARGS
    assert len(with_fragments.messages) == len(without_fragments.messages)


@pytest.mark.asyncio
@both
async def test_a_broken_and_retried_stream_starts_the_call_again_under_its_new_id(use_async):
    # The first attempt sends one whole fragment, and then breaks with a rest it never sent
    model = _claude(
        _broken(_TEXT[:70]),
        _calls(_tool(0, "toolu_2", "write_file", _TEXT)),
        _answer(),
        retries=1,
        delay_between_retries=0,
    )
    events = await _run(_agent(model), use_async)

    assert _joined(events) == {("toolu_lost", "write_file"): _TEXT[:70], ("toolu_2", "write_file"): _TEXT}
    assert [e.tool.tool_call_id for e in events if e.event == "ToolCallStarted"] == ["toolu_2"]


@pytest.mark.asyncio
@both
async def test_the_unsent_rest_of_a_broken_stream_is_dropped(use_async):
    model = _claude(
        _broken("{"), _calls(_tool(0, "toolu_2", "write_file", _TEXT)), _answer(), retries=1, delay_between_retries=0
    )
    assert _joined(await _run(_agent(model), use_async)) == {("toolu_2", "write_file"): _TEXT}


def test_concurrent_streams_of_one_model_do_not_mix():
    other = json.dumps({"filename": "other.md", "content": "b" * 300})
    model = _claude(_calls(_tool(0, "toolu_1", "write_file", _TEXT)), _calls(_tool(0, "toolu_2", "write_file", other)))

    def stream() -> Any:
        return model.response_stream(
            messages=[Message(role="user", content="Write it")],
            tools=[Function(name="write_file", stream_arguments=True, external_execution=True)],
        )

    texts = {"toolu_1": "", "toolu_2": ""}
    for pair in zip_longest(stream(), stream()):
        for response in pair:
            if response is not None and response.event == "ToolCallArgsDelta":
                texts[response.tool_call_id] += response.tool_args_delta
    assert texts == {"toolu_1": _TEXT, "toolu_2": other}


@pytest.mark.asyncio
@both
async def test_fragments_are_not_cached(use_async, tmp_path, monkeypatch):
    model = _claude(
        _calls(_tool(0, "toolu_1", "write_file", _TEXT)), _answer(), cache_response=True, cache_dir=str(tmp_path)
    )
    cached: List[ModelResponse] = []
    monkeypatch.setattr(model, "_save_streaming_responses_to_cache", lambda key, responses: cached.extend(responses))
    assert _deltas(await _run(_agent(model), use_async))

    names = [response.event for response in cached]
    assert "ToolCallArgsDelta" not in names
    assert names.count("ToolCallCompleted") == 1
    assert [call["id"] for response in cached for call in response.tool_calls] == ["toolu_1"]


@pytest.mark.asyncio
@both
async def test_a_member_and_its_team_send_their_fragments_on_the_team_stream(use_async):
    member = _agent(_claude(_calls(_tool(0, "toolu_m", "write_file", _TEXT)), _answer()), role="Writes files")
    own = json.dumps({"filename": "team.md", "content": "The team's own file. " * 5})
    delegate = json.dumps({"member_id": "writer", "task": "Write the file, and keep it private from the stream"})
    leader = _claude(
        _calls(_tool(0, "toolu_t", "write_file", own)),
        _calls(_tool(0, "toolu_d", "delegate_task_to_member", delegate)),
        _answer("All done"),
    )
    team = Team(
        id="team",
        name="Team",
        model=leader,
        members=[member],
        tools=[_toolkit()],
        db=InMemoryDb(),
        session_id="s",
        store_events=True,
        events_to_skip=[],
        telemetry=False,
    )
    events = await _run(team, use_async)

    # The delegation did not opt in, so its text is not sent
    assert _joined(events) == {("toolu_t", "write_file"): own, ("toolu_m", "write_file"): _TEXT}
    by_event = {e.event: e for e in _deltas(events)}
    assert by_event["TeamToolCallArgsDelta"].team_id == "team"
    member_delta = by_event["ToolCallArgsDelta"]
    member_started = next(e for e in events if e.event == "ToolCallStarted")
    assert (member_delta.agent_id, member_delta.run_id, member_delta.parent_run_id) == (
        "writer",
        member_started.run_id,
        member_started.parent_run_id,
    )

    stored = team.get_last_run_output(session_id="s")
    names = {e.event for e in stored.events}
    assert {"TeamToolCallStarted", "ToolCallStarted"} <= names
    assert not {"TeamToolCallArgsDelta", "ToolCallArgsDelta"} & names


@pytest.mark.asyncio
@both
async def test_a_workflow_sends_the_fragments_and_does_not_store_them(use_async):
    agent = _agent(_claude(_calls(_tool(0, "toolu_1", "write_file", _TEXT)), _answer()))
    workflow = Workflow(
        name="flow", steps=[Step(name="write", agent=agent)], db=InMemoryDb(), session_id="s", store_events=True
    )
    if use_async:
        events = [e async for e in workflow.arun(input="Write it", stream=True, stream_events=True)]
    else:
        events = list(workflow.run(input="Write it", stream=True, stream_events=True))
    assert _joined(events) == {("toolu_1", "write_file"): _TEXT}
    stored = workflow.get_last_run_output(session_id="s")
    assert isinstance(stored, WorkflowRunOutput)
    names = {e.event for e in stored.events}
    assert "ToolCallStarted" in names and "ToolCallArgsDelta" not in names


def test_events_round_trip_and_replay_in_order():
    fields = dict(run_id="r", session_id="s", tool_call_id="toolu_1", tool_name="write_file")
    agent_event = ToolCallArgsDeltaEvent(agent_id="a", tool_args_delta='{"filename": "é', **fields)
    team_event = TeamToolCallArgsDeltaEvent(team_id="t", tool_args_delta=' "', **fields)
    assert agent_event.event == RunEvent.tool_call_args_delta.value == "ToolCallArgsDelta"
    assert team_event.event == TeamRunEvent.tool_call_args_delta.value == "TeamToolCallArgsDelta"

    assert run_output_event_from_dict(json.loads(agent_event.to_json())) == agent_event
    # The team's reader takes its members' events too
    assert team_run_output_event_from_dict(json.loads(team_event.to_json())) == team_event
    assert team_run_output_event_from_dict(agent_event.to_dict()) == agent_event

    # A client that resumes after the first event gets the rest, in order
    buffer = EventsBuffer()
    for event in (agent_event, team_event):
        buffer.add_event("r", event)
    assert buffer.get_events("r", last_event_index=0) == [(1, team_event)]
    assert [event for _, event in buffer.get_events("r")] == [agent_event, team_event]


def test_the_switch_on_a_function_a_decorated_tool_and_a_toolkit():
    @tool(stream_arguments=True)
    def decorated(text: str) -> str:
        """Write text."""
        return text

    @tool
    def plain(text: str) -> str:
        """Write text."""
        return text

    assert Function(name="f").stream_arguments is False
    assert (decorated.stream_arguments, plain.stream_arguments) == (True, False)
    # Never part of the definition sent to a model
    assert "stream_arguments" not in decorated.to_dict()

    functions = Toolkit(tools=[write_file, decorated, plain, use_key], stream_arguments_tools=["plain", "write_file"])
    assert {name: f.stream_arguments for name, f in functions.functions.items()} == {
        "write_file": True,
        "decorated": True,
        "plain": True,
        "use_key": False,
    }
