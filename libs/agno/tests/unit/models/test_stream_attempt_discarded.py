"""A streamed model request that breaks and is made again leaves nothing of the broken attempt in the run.

Its text, reasoning and half-written tool calls leave the run, the assistant message, a team leader's tool
result and the response cache, a ModelAttemptDiscarded event says so, and its usage stays counted.
"""

import asyncio
import importlib
from types import SimpleNamespace
from typing import Any, List, Optional

import pytest

from agno.agent import Agent
from agno.db.base import SessionType
from agno.db.in_memory import InMemoryDb
from agno.exceptions import ModelProviderError, RetryableModelProviderError
from agno.media import Audio, Image
from agno.metrics import MessageMetrics
from agno.models.base import MessageData, Model
from agno.models.fallback import FallbackConfig
from agno.models.message import Message
from agno.models.response import ModelResponse, ModelResponseEvent
from agno.run.agent import ModelAttemptDiscardedEvent, RunEvent, run_output_event_from_dict
from agno.run.team import ModelAttemptDiscardedEvent as TeamModelAttemptDiscardedEvent
from agno.run.team import TeamRunEvent, team_run_output_event_from_dict
from agno.team import Team
from agno.team.mode import TeamMode
from agno.tools import tool
from agno.tools.function import ToolResult
from agno.utils.streamed_output import StreamedText

BROKEN = "Hello, your ord"
ANSWER = "Hello, your order is on its way."
DOWN = ModelProviderError("down", status_code=503)


def text(content: str) -> ModelResponse:
    return ModelResponse(content=content)


def usage(tokens: int) -> ModelResponse:
    return ModelResponse(response_usage=MessageMetrics(input_tokens=tokens, output_tokens=1, total_tokens=tokens + 1))


def call(name: str, arguments: str = "{}", call_id: str = "call") -> ModelResponse:
    function = {"name": name, "arguments": arguments}
    return ModelResponse(tool_calls=[{"id": call_id, "type": "function", "function": function}])


def args_delta(name: str, piece: str, call_id: str = "call") -> ModelResponse:
    return ModelResponse(
        event=ModelResponseEvent.tool_call_args_delta.value, tool_call_id=call_id, tool_name=name, tool_args_delta=piece
    )


class Scripted(Model):
    """Each request streams its next script; an exception in it breaks the stream there."""

    def __init__(self, *scripts: List[Any], id: str = "scripted", **kwargs: Any) -> None:
        super().__init__(id=id, name="Scripted", provider="Test", delay_between_retries=0, **kwargs)
        self.scripts = list(scripts)
        self.seen: List[List[Message]] = []

    def _next(self, messages: List[Message]):
        self.seen.append(list(messages))
        for part in self.scripts.pop(0):
            if isinstance(part, Exception):
                raise part
            yield part

    def invoke_stream(self, messages, *args, **kwargs):
        yield from self._next(messages)

    async def ainvoke_stream(self, messages, *args, **kwargs):
        for part in self._next(messages):
            await asyncio.sleep(0)
            yield part

    def _parse_provider_response_delta(self, response):
        return response

    def _parse_provider_response(self, response, **kwargs):
        return response

    def invoke(self, *args, **kwargs):
        raise NotImplementedError

    async def ainvoke(self, *args, **kwargs):
        raise NotImplementedError


def run(runner: Any, mode: str, **kwargs: Any):
    """The run's events and its output."""
    options = {"stream": True, "stream_events": True, "yield_run_output": True, **kwargs}
    if mode == "sync":
        events = list(runner.run("hi", **options))
    else:

        async def collect():
            return [event async for event in runner.arun("hi", **options)]

        events = asyncio.run(collect())
    return events[:-1], events[-1]


def discards(events: List[Any]) -> List[Any]:
    return [e for e in events if isinstance(e, (ModelAttemptDiscardedEvent, TeamModelAttemptDiscardedEvent))]


def shown(events: List[Any], prefix: str) -> str:
    """The answer as a client that follows the events shows it."""
    answer = ""
    for event in events:
        if event.event == f"{prefix}RunContent":
            answer += event.content or ""
        elif event.event == f"{prefix}ModelAttemptDiscarded":
            assert answer == event.remaining_content + event.discarded_content
            answer = event.remaining_content
    return answer


def assistant_texts(output: Any) -> List[Optional[str]]:
    return [m.content for m in output.messages if m.role == "assistant"]


def build(kind: str, via: str, first: List[Any], *rest: List[Any], **kwargs: Any):
    """An agent or a team whose first model request breaks, answered by a retry or by a fallback model."""
    if via == "retry":
        models: dict = {"model": Scripted(first, *rest, retries=1)}
    else:
        models = {"model": Scripted(first), "fallback_models": [Scripted(*rest, id="fallback")]}
    if kind == "agent":
        return Agent(**models, **kwargs), ""
    return Team(members=[], **models, **kwargs), "Team"


each_kind = pytest.mark.parametrize("kind", ["agent", "team"])
each_mode = pytest.mark.parametrize("mode", ["sync", "async"])
each_via = pytest.mark.parametrize("via", ["retry", "fallback"])


@each_kind
@each_mode
@each_via
def test_break_in_the_middle_of_the_text(kind, mode, via):
    runner, prefix = build(kind, via, [text("Hello, "), text("your ord"), DOWN], [text(ANSWER)])
    events, output = run(runner, mode)
    assert output.content == ANSWER
    assert assistant_texts(output) == [ANSWER]
    (event,) = discards(events)
    assert event.event == f"{prefix}ModelAttemptDiscarded"
    assert (event.discarded_content, event.remaining_content) == (BROKEN, "")
    assert event.run_id == output.run_id
    assert shown(events, prefix) == ANSWER


@each_kind
@each_mode
@each_via
def test_break_in_the_middle_of_a_tool_call(kind, mode, via):
    ran = []

    @tool(stream_arguments=True)
    def look_up(order: int) -> str:
        """Look an order up."""
        ran.append(order)
        return "on its way"

    broken = [text("Let me l"), args_delta("look_up", '{"ord'), call("look_up", '{"order": 1}', "old"), DOWN]
    runner, prefix = build(
        kind, via, broken, [text("Looking. "), call("look_up", '{"order": 2}', "new")], [text(ANSWER)], tools=[look_up]
    )
    events, output = run(runner, mode)
    assert ran == [2]
    assert [t.tool_call_id for t in output.tools] == ["new"]
    assert output.content == "Looking. " + ANSWER
    first, last = [m for m in output.messages if m.role == "assistant"]
    assert first.content == "Looking. " and [c["id"] for c in first.tool_calls] == ["new"]
    assert last.content == ANSWER
    assert len(discards(events)) == 1
    assert shown(events, prefix) == output.content


@each_kind
@each_mode
@each_via
def test_a_break_after_only_a_half_written_tool_call_is_announced(kind, mode, via):
    @tool(stream_arguments=True)
    def write(body: str) -> str:
        """Write a file."""
        return "ok"

    runner, _ = build(kind, via, [args_delta("write", '{"bo'), DOWN], [text(ANSWER)], tools=[write])
    events, output = run(runner, mode)
    assert output.content == ANSWER and not output.tools
    (event,) = discards(events)
    assert (event.discarded_content, event.remaining_content) == ("", "")


@each_kind
@each_mode
@each_via
def test_break_before_the_first_chunk(kind, mode, via):
    runner, prefix = build(kind, via, [DOWN], [text(ANSWER)])
    events, output = run(runner, mode)
    assert output.content == ANSWER
    assert assistant_texts(output) == [ANSWER]
    assert discards(events) == []  # nothing had been streamed
    assert shown(events, prefix) == ANSWER


@each_kind
@each_mode
@each_via
def test_what_earlier_requests_of_the_run_wrote_stays(kind, mode, via):
    def look_up() -> str:
        """Look the order up."""
        return "on its way"

    first = [text("Looking. "), ModelResponse(reasoning_content="think "), call("look_up")]
    broken = [ModelResponse(reasoning_content="half"), text(BROKEN), DOWN]
    good = [ModelResponse(reasoning_content="again"), text(ANSWER)]
    if via == "retry":
        models: dict = {"model": Scripted(first, broken, good, retries=1)}
    else:
        models = {"model": Scripted(first, broken), "fallback_models": [Scripted(good, id="fallback")]}
    runner = Agent(tools=[look_up], **models) if kind == "agent" else Team(members=[], tools=[look_up], **models)
    events, output = run(runner, mode)
    assert output.content == "Looking. " + ANSWER
    assert output.reasoning_content == "think again"
    assert assistant_texts(output) == ["Looking. ", ANSWER]
    (event,) = discards(events)
    assert (event.discarded_content, event.remaining_content) == (BROKEN, "Looking. ")
    assert event.remaining_reasoning_content == "think "
    assert shown(events, "" if kind == "agent" else "Team") == output.content


@each_kind
@each_mode
@each_via
def test_a_later_request_that_breaks_before_its_first_chunk_drops_nothing(kind, mode, via):
    def look_up() -> str:
        """Look the order up."""
        return "on its way"

    first = [text("Looking. "), call("look_up")]
    if via == "retry":
        models: dict = {"model": Scripted(first, [DOWN], [text(ANSWER)], retries=1)}
    else:
        models = {"model": Scripted(first, [DOWN]), "fallback_models": [Scripted([text(ANSWER)], id="fallback")]}
    runner = Agent(tools=[look_up], **models) if kind == "agent" else Team(members=[], tools=[look_up], **models)
    events, output = run(runner, mode)
    assert output.content == "Looking. " + ANSWER == shown(events, "" if kind == "agent" else "Team")
    assert discards(events) == []


@each_kind
@each_mode
def test_the_next_fallback_model_drops_all_the_first_one_wrote(kind, mode):
    def look_up() -> str:
        """Look the order up."""
        return "on its way"

    models = {
        "model": Scripted([text("Prim"), DOWN]),
        "fallback_models": [
            Scripted([text("First. "), call("look_up")], [text("Fir"), DOWN], id="first"),
            Scripted([text(ANSWER)], id="second"),
        ],
    }
    runner = Agent(tools=[look_up], **models) if kind == "agent" else Team(members=[], tools=[look_up], **models)
    events, output = run(runner, mode)
    assert output.content == ANSWER
    assert assistant_texts(output) == [ANSWER]
    assert [e.discarded_content for e in discards(events)] == ["Prim", "First. Fir"]
    assert shown(events, "" if kind == "agent" else "Team") == ANSWER


@each_kind
@each_mode
def test_a_retry_with_guidance_drops_the_broken_attempt(kind, mode):
    error = RetryableModelProviderError(original_error="bad call", retry_guidance_message="Write it properly")
    model = Scripted([text(BROKEN), error], [text(ANSWER)])
    runner = Agent(model=model) if kind == "agent" else Team(members=[], model=model)
    events, output = run(runner, mode)
    assert output.content == ANSWER
    assert assistant_texts(output) == [ANSWER]
    assert [e.discarded_content for e in discards(events)] == [BROKEN]


CUT = RetryableModelProviderError(original_error="cut", retry_guidance_message="Go on from there", keep_streamed=True)


@each_kind
@each_mode
def test_a_reply_that_goes_on_from_where_it_was_cut_keeps_its_text(kind, mode):
    ran = []

    def save(part: int) -> str:
        """Save a part."""
        ran.append(part)
        return "saved"

    model = Scripted([text("Part one, "), call("save", '{"part": 1}'), CUT], [text("part two.")])
    runner = Agent(model=model, tools=[save]) if kind == "agent" else Team(members=[], model=model, tools=[save])
    events, output = run(runner, mode)
    assert output.content == "Part one, part two." == shown(events, "" if kind == "agent" else "Team")
    assert assistant_texts(output) == ["Part one, part two."]
    assert discards(events) == [] and ran == []


@each_kind
@each_mode
def test_a_break_after_a_cut_drops_only_what_came_after_it(kind, mode):
    model = Scripted([text("Part one, "), CUT], [text("part t"), DOWN], [text("part two.")], retries=1)
    runner = Agent(model=model) if kind == "agent" else Team(members=[], model=model)
    events, output = run(runner, mode)
    assert output.content == "Part one, part two." == shown(events, "" if kind == "agent" else "Team")
    assert assistant_texts(output) == ["Part one, part two."]
    assert [e.discarded_content for e in discards(events)] == ["part t"]


@each_kind
@each_mode
def test_what_a_cut_attempt_left_is_not_added_to_by_a_broken_one(kind, mode):
    def blocks(name: str) -> ModelResponse:
        return ModelResponse(content="x", provider_data={"server_tool_blocks": [name]})

    runner = Agent if kind == "agent" else (lambda **settings: Team(members=[], **settings))
    model = Scripted([blocks("kept"), CUT], [blocks("BROKEN"), DOWN], [blocks("good")], retries=1)
    _, output = run(runner(model=model), mode)
    assert output.content == "xx"
    assert output.messages[-1].provider_data == {"server_tool_blocks": ["kept", "good"]}


@each_kind
@each_mode
def test_a_fallback_model_after_a_cut_starts_the_answer_over(kind, mode):
    models: dict = {
        "model": Scripted([text("Part one, "), CUT], [text("part t"), DOWN]),
        "fallback_models": [Scripted([text(ANSWER)], id="fallback")],
    }
    runner = Agent(**models) if kind == "agent" else Team(members=[], **models)
    events, output = run(runner, mode)
    assert output.content == ANSWER == shown(events, "" if kind == "agent" else "Team")
    assert assistant_texts(output) == [ANSWER]


@each_kind
@each_mode
@each_via
def test_the_broken_attempts_usage_stays_counted(kind, mode, via):
    runner, _ = build(kind, via, [usage(10), text(BROKEN), DOWN], [usage(20), text(ANSWER)])
    _, output = run(runner, mode)
    assert output.metrics.input_tokens == 30
    assert [c.input_tokens for c in output.metrics.calls] == [10, 20]
    (answer,) = [m for m in output.messages if m.role == "assistant"]
    assert answer.metrics.input_tokens == 20


@each_kind
@each_mode
def test_the_last_attempt_breaking_too_keeps_its_text_and_fails(kind, mode):
    runner, _ = build(kind, "retry", [text("One"), DOWN], [text("Two"), DOWN])
    prefix = "" if kind == "agent" else "Team"
    events, error = run(runner, mode)
    assert [e.discarded_content for e in discards(events)] == ["One"]
    assert shown(events, prefix) == "Two"
    assert error.event == f"{prefix}RunError"


@each_kind
@each_mode
def test_a_caller_that_streams_only_content_is_told_too(kind, mode):
    runner, prefix = build(kind, "retry", [text(BROKEN), DOWN], [text(ANSWER)])
    events, _ = run(runner, mode, stream_events=False)
    assert len(discards(events)) == 1
    assert shown(events, prefix) == ANSWER


@each_mode
@each_via
def test_an_output_model_takes_only_the_answer_of_its_last_attempt(mode, via):
    if via == "retry":
        agent = Agent(
            model=Scripted([text("notes")]), output_model=Scripted([text(BROKEN), DOWN], [text(ANSWER)], retries=1)
        )
    else:  # the model before it breaks: that text is not the run's answer, so nothing is taken back
        agent = Agent(
            model=Scripted([text("no"), DOWN], [text("notes")], retries=1), output_model=Scripted([text(ANSWER)])
        )
    events, output = run(agent, mode)
    assert output.content == ANSWER
    assert [e.discarded_content for e in discards(events)] == ([BROKEN] if via == "retry" else [])


@each_mode
@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_half_written_tool_call_is_announced_before_an_output_model_too(kind, mode):
    @tool(stream_arguments=True)
    def write(body: str = "") -> str:
        """Write it."""
        return "written"

    model = Scripted([text("no"), args_delta("write", '{"bo'), DOWN], [text("notes")], retries=1)
    settings: Any = dict(model=model, output_model=Scripted([text(ANSWER)]), tools=[write])
    events, output = run(Agent(**settings) if kind == "agent" else Team(members=[], **settings), mode)
    assert output.content == ANSWER
    [event] = discards(events)
    assert (event.discarded_content, event.remaining_content) == ("", "")


@each_mode
@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_tools_image_stays_and_a_broken_attempts_image_goes(kind, mode):
    @tool
    def draw() -> ToolResult:
        """Draw it."""
        return ToolResult(content="drawn", images=[Image(url="http://x/tool.png")])

    broken = ModelResponse(images=[Image(url="http://x/broken.png")])
    settings: Any = dict(
        model=Scripted([DOWN]),
        fallback_models=[Scripted([call("draw")], [broken, DOWN], id="one"), Scripted([text(ANSWER)], id="two")],
        tools=[draw],
    )
    _, output = run(Agent(**settings) if kind == "agent" else Team(members=[], **settings), mode)
    assert output.content == ANSWER
    assert [image.url for image in output.images or []] == ["http://x/tool.png"]


@each_mode
@pytest.mark.parametrize("kind", ["agent", "team"])
def test_an_attempt_that_sent_only_its_usage_is_not_announced(kind, mode):
    runner, _ = build(kind, "retry", [usage(3), DOWN], [text(ANSWER)])
    events, output = run(runner, mode)
    assert output.content == ANSWER
    assert discards(events) == []


@each_mode
def test_the_reasoning_of_earlier_steps_remains(mode):
    @tool
    def think(thought: str) -> str:
        """Think."""
        return "ok"

    model = Scripted(
        [call("think", '{"title": "T", "thought": "my plan"}')], [text(BROKEN), DOWN], [text(ANSWER)], retries=1
    )
    events, output = run(Agent(model=model, tools=[think]), mode)
    [event] = discards(events)
    assert "my plan" in event.remaining_reasoning_content
    assert output.reasoning_content == event.remaining_reasoning_content


@pytest.mark.parametrize(
    "module, name",
    [(m, m) for m in ("anthropic", "deepseek", "gemini", "groq", "moonshot", "ollama", "openai", "vertexai")]
    + [("azure_ai_foundry", "ai_foundry")],
)
@each_mode
def test_a_reasoning_models_broken_attempt_is_no_part_of_the_reasoning(module, name, mode):
    reasoning = importlib.import_module(f"agno.reasoning.{module}")

    def reason(delta):
        model = Scripted([delta("BROKEN "), DOWN], [delta("good")], retries=1)
        messages = [Message(role="user", content="q")]
        if mode == "sync":
            return list(getattr(reasoning, f"get_{name}_reasoning_stream")(Agent(model=model), messages))

        async def collect():
            return [i async for i in getattr(reasoning, f"aget_{name}_reasoning_stream")(Agent(model=model), messages)]

        return asyncio.run(collect())

    assert reason(lambda t: ModelResponse(reasoning_content=t))[-1][1].reasoning_content == "good"
    if name in ("ai_foundry", "groq", "ollama", "openai"):  # their models can reason in the answer's text
        assert reason(text)[-1][1].reasoning_content == "good"


# ---------------------------------------------------------------------------
# A member of a team
# ---------------------------------------------------------------------------


def delegate(member_id: str, call_id: str = "call") -> ModelResponse:
    return call("delegate_task_to_member", f'{{"member_id": "{member_id}", "task": "answer"}}', call_id)


@each_mode
def test_the_leader_reads_only_the_members_answer(mode):
    member = Agent(id="helper", name="Helper", model=Scripted([text(BROKEN), DOWN], [text(ANSWER)], retries=1))
    leader = Scripted([delegate("helper")], [text("Done.")])
    events, output = run(Team(members=[member], model=leader), mode)
    (result,) = [m for m in leader.seen[1] if m.role == "tool"]
    assert result.content == ANSWER
    assert output.tools[0].result == ANSWER
    assert output.member_responses[0].content == ANSWER
    (event,) = discards(events)
    assert event.event == "ModelAttemptDiscarded"
    assert event.run_id == output.member_responses[0].run_id and event.parent_run_id == output.run_id
    assert output.content == "Done."


@each_mode
def test_members_that_answer_at_the_same_time_are_told_apart(mode):
    members = [
        Agent(id="one", name="One", model=Scripted([text("a"), text("b"), DOWN], [text("One.")], retries=1)),
        Agent(id="two", name="Two", model=Scripted([text("T"), text("w"), text("o"), text(".")])),
    ]
    leader = Scripted([delegate("one", "c1"), delegate("two", "c2")], [text("Done.")])
    _, output = run(Team(members=members, model=leader), mode)
    assert {m.tool_call_id: m.content for m in leader.seen[1] if m.role == "tool"} == {"c1": "One.", "c2": "Two."}


@each_mode
@pytest.mark.parametrize("member_events", [True, False])
def test_a_leader_reads_no_broken_text_from_a_team_whose_members_answer_at_the_same_time(mode, member_events):
    one = Agent(id="one", name="One", model=Scripted([text("BRO"), text("KEN"), DOWN], [text("One.")], retries=1))
    two = Agent(id="two", name="Two", model=Scripted([text(c) for c in "Two......"]))
    sub = Team(
        id="sub",
        name="Sub",
        members=[one, two],
        mode=TeamMode.route,
        stream_member_events=member_events,
        model=Scripted([delegate("one", "c1"), delegate("two", "c2")]),
    )
    leader = Scripted([delegate("sub")], [text("Done.")])
    events, output = run(Team(members=[sub], model=leader), mode)
    [read] = [m.content for m in leader.seen[1] if m.role == "tool"]
    assert output.content == "Done."
    assert "One." in "".join(c for c in read if c in "One.") and not set("BRK") & set(read)
    assert not set("BRK") & set(output.member_responses[0].content)
    for event in discards(events):
        assert event.discarded_content == "BROKEN"


@each_mode
def test_a_route_teams_answer_is_the_members_last_attempt(mode):
    member = Agent(id="helper", name="Helper", model=Scripted([text(BROKEN), DOWN], [text(ANSWER)], retries=1))
    team = Team(members=[member], mode=TeamMode.route, model=Scripted([text("Asking. "), delegate("helper")]))
    events, output = run(team, mode)
    assert output.content == "Asking. " + ANSWER
    assert {e.event for e in discards(events)} == {"ModelAttemptDiscarded", "TeamModelAttemptDiscarded"}
    assert shown(events, "Team") == output.content


@each_mode
def test_a_team_that_fails_before_it_writes_keeps_only_the_members_answer(mode):
    """Until the leader writes, the team's content holds what its members stream."""
    member = Agent(id="helper", name="Helper", model=Scripted([text(BROKEN), DOWN], [text(ANSWER)], retries=1))
    db = InMemoryDb()
    team = Team(members=[member], model=Scripted([delegate("helper")], [DOWN]), db=db)
    _, error = run(team, mode, session_id="s")
    assert error.event == "TeamRunError"
    stored = db.get_session("s", SessionType.TEAM)
    assert next(r for r in stored.runs if r.run_id == error.run_id).content == ANSWER


# ---------------------------------------------------------------------------
# The pieces
# ---------------------------------------------------------------------------


@each_mode
def test_a_broken_attempt_is_not_cached(mode, tmp_path):
    def agent(*scripts):
        return Agent(model=Scripted(*scripts, retries=1, cache_response=True, cache_dir=str(tmp_path)))

    run(agent([text(BROKEN), DOWN], [text(ANSWER)]), mode)
    events, output = run(agent(), mode)  # no script: only the cache can answer
    assert output.content == ANSWER
    assert discards(events) == []


def test_discarding_clears_all_an_attempt_gathered_but_its_usage():
    metrics = MessageMetrics(input_tokens=3)
    data = MessageData(
        response_role="assistant",
        response_content="a",
        response_reasoning_content="b",
        response_tool_calls=[{"id": "1"}],
        response_audio=Audio(id="a", content=b"x"),
        response_provider_data={"signature": "old"},
        extra={"tool_call_ids": ["1"]},
        response_metrics=metrics,
        usage_received=True,
    )
    # OpenAI's Responses API writes its tool calls to the message as they stream
    message = Message(role="assistant", tool_calls=[{"id": "1"}])
    Model._discard_stream_attempt(data, message)
    assert data == MessageData(response_metrics=metrics, usage_received=True)
    assert message.tool_calls is None


def test_the_event_is_stored_only_beside_the_content_events_it_takes_back():
    def stored(**kwargs):
        agent = Agent(model=Scripted([text(BROKEN), DOWN], [text(ANSWER)], retries=1), store_events=True, **kwargs)
        _, output = run(agent, "sync")
        return [e.event for e in output.events or []]

    assert "ModelAttemptDiscarded" not in stored()  # content events are skipped by default
    assert "ModelAttemptDiscarded" in stored(events_to_skip=[RunEvent.run_started])


@pytest.mark.parametrize(
    "event, parse",
    [
        (
            ModelAttemptDiscardedEvent(agent_id="a", discarded_content="b", remaining_content="a"),
            run_output_event_from_dict,
        ),
        (TeamModelAttemptDiscardedEvent(team_id="t", discarded_content="b"), team_run_output_event_from_dict),
    ],
)
def test_the_event_survives_its_json_form(event, parse):
    assert event.content is None  # so a client that adds up every event's content adds nothing
    assert parse(event.to_dict()) == event
    assert event.event in {RunEvent.model_attempt_discarded.value, TeamRunEvent.model_attempt_discarded.value}


def test_streamed_text_replaces_one_runs_text_only():
    streamed = StreamedText()
    for run_id, piece in (("a", "one "), ("b", "two "), ("a", "three "), ("b", "four")):
        streamed.add(piece, run_id)
    assert streamed.replace("a", "o")
    assert streamed.text == "otwo four"
    assert streamed.replace("b", "two fo")
    assert streamed.text == "otwo fo"
    assert not streamed.replace("c", "")
    assert not streamed.replace("a", "o")


def test_streamed_text_replaces_only_what_a_run_added_since_it_was_cleared():
    streamed = StreamedText()
    streamed.add("first ", "a")
    streamed.clear()
    streamed.add("second", "a")
    assert streamed.copy().replace("a", "first sec") and streamed.text == "second"
    streamed.replace("a", "first sec")
    assert streamed.text == "sec"
    streamed.replace("a", "fir")
    assert streamed.text == ""


@each_mode
def test_a_context_overflow_in_the_middle_of_a_stream(mode):
    """The request is shrunk and sent again: what the refused one had streamed goes."""
    from agno.models.fallback import acall_model_stream_with_fallback, call_model_stream_with_fallback

    overflow = ModelProviderError("maximum context length exceeded", status_code=400)
    model = Scripted([text(BROKEN), overflow], [text(ANSWER)])
    kwargs = {"recover_from_overflow": lambda: True, "messages": [Message(role="user", content="hi")]}
    if mode == "sync":
        responses = list(call_model_stream_with_fallback(model, FallbackConfig(), **kwargs))
    else:

        async def collect():
            return [r async for r in acall_model_stream_with_fallback(model, FallbackConfig(), **kwargs)]

        responses = asyncio.run(collect())
    names = [SimpleNamespace(event=r.event, content=r.content) for r in responses]
    at = next(i for i, r in enumerate(names) if r.event == ModelResponseEvent.model_request_discarded.value)
    assert [r.content for r in names[:at] if r.content] == [BROKEN]
    assert [r.content for r in names[at:] if r.content] == [ANSWER]
