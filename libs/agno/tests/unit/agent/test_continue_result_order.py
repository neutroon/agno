"""A result that arrives on a continue goes beside its own tool call.

A model can call, in one turn, a tool that needs a person and one that runs at once. When the second
returns a picture, its "user" message with the picture was between the turn's results once the first
one's result arrived, and Anthropic refused the request: every result of a turn must directly follow it.
"""

import json
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

import pytest

from agno.agent import Agent
from agno.media import Image
from agno.models.base import Model
from agno.models.message import Message
from agno.models.response import ModelResponse, ModelResponseEvent
from agno.run.agent import RunOutput
from agno.run.base import RunStatus
from agno.tools import tool
from agno.tools.function import ToolResult


class OneTurnModel(Model):
    """Makes all its calls in its first turn, then answers, or fails."""

    def __init__(self, calls: Dict[str, Dict[str, Any]], seen: List[List[Message]], fails: Optional[str] = None):
        super().__init__(id="one-turn", name="one-turn", provider="test")
        self._calls = calls
        self._seen = seen
        self._fails = fails

    def _next(self, messages: List[Message]) -> ModelResponse:
        self._seen.append(list(messages))
        if any(m.role == "tool" for m in messages):
            if self._fails:
                raise RuntimeError(self._fails)
            return ModelResponse(
                content="All done.", role="assistant", event=ModelResponseEvent.assistant_response.value
            )
        response = ModelResponse(role="assistant")
        response.tool_calls = [
            {"id": f"tc-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for name, args in self._calls.items()
        ]
        return response

    def invoke(self, messages: List[Message], *a, **k):
        return self._next(messages)

    async def ainvoke(self, messages: List[Message], *a, **k):
        return self._next(messages)

    def invoke_stream(self, messages: List[Message], *a, **k) -> Iterator[ModelResponse]:
        yield self._next(messages)

    async def ainvoke_stream(self, messages: List[Message], *a, **k) -> AsyncIterator[ModelResponse]:
        yield self._next(messages)

    def _parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response


@tool
def save_picture(url: str) -> ToolResult:
    return ToolResult(content="saved", images=[Image(id="p1", content=b"PICTURE", mime_type="image/png")])


@tool(requires_confirmation=True)
def create_product(title: str) -> str:
    return f"created {title}"


@tool(requires_confirmation=True)
def create_page(title: str) -> str:
    return f"created page {title}"


@tool(external_execution=True)
def run_outside(command: str) -> str:
    return "never called"


@tool(requires_user_input=True, user_input_fields=["to"])
def send_note(text: str, to: str) -> str:
    return f"sent to {to}"


PICTURE = {"save_picture": {"url": "u"}}
TOOLS = [save_picture, create_product, create_page, run_outside, send_note]
FEEDBACK = {
    "ask_user": {
        "questions": [
            {
                "question": "Which?",
                "header": "Pick",
                "options": [{"label": "A", "description": "a"}, {"label": "B", "description": "b"}],
            }
        ]
    }
}


def _tools() -> List[Any]:
    from agno.tools.user_feedback import UserFeedbackTools

    return [*TOOLS, UserFeedbackTools()]


def _resolve(run: RunOutput, reject: bool) -> None:
    assert run.status == RunStatus.paused
    for requirement in run.active_requirements:
        if requirement.needs_confirmation:
            requirement.reject("no") if reject else requirement.confirm()
        elif requirement.needs_external_execution:
            requirement.set_external_execution_result("ran outside")
        elif requirement.needs_user_feedback:
            requirement.provide_user_feedback({"Which?": ["A"]})
        elif requirement.needs_user_input:
            requirement.provide_user_input({"to": "them"})


def _check(messages: List[Message], calls: Dict[str, Any]) -> None:
    """Every result directly follows the turn that asked for it, then the picture."""
    turn = next(i for i, m in enumerate(messages) if m.tool_calls)
    after = messages[turn + 1 :]
    assert {m.tool_call_id for m in after[: len(calls)]} == {f"tc-{name}" for name in calls}
    assert [m.role for m in after] == ["tool"] * len(calls) + ["user"]
    assert after[-1].images


CASES = {
    "approved": ({"create_product": {"title": "x"}, **PICTURE}, False),
    "approved, picture first": ({**PICTURE, "create_product": {"title": "x"}}, False),
    "two approved": ({"create_product": {"title": "x"}, **PICTURE, "create_page": {"title": "y"}}, False),
    "rejected": ({"create_product": {"title": "x"}, **PICTURE}, True),
    "external": ({"run_outside": {"command": "c"}, **PICTURE}, False),
    "user input": ({"send_note": {"text": "t"}, **PICTURE}, False),
    "user feedback": ({**FEEDBACK, **PICTURE}, False),
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_results_of_a_continue_follow_their_turn(case, stream):
    calls, reject = CASES[case]
    seen: List[List[Message]] = []
    agent = Agent(model=OneTurnModel(calls, seen), tools=_tools(), telemetry=False)
    run = agent.run("go")
    _resolve(run, reject)
    if stream:
        done = [e for e in agent.continue_run(run, stream=True, yield_run_output=True) if isinstance(e, RunOutput)][-1]
    else:
        done = agent.continue_run(run)
    assert done.status == RunStatus.completed
    assert done.content == "All done."
    _check(seen[-1], calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("case", CASES)
async def test_results_of_a_continue_follow_their_turn_async(case, stream):
    calls, reject = CASES[case]
    seen: List[List[Message]] = []
    agent = Agent(model=OneTurnModel(calls, seen), tools=_tools(), telemetry=False)
    run = await agent.arun("go")
    _resolve(run, reject)
    if stream:
        events = [e async for e in agent.acontinue_run(run, stream=True, yield_run_output=True)]
        done = [e for e in events if isinstance(e, RunOutput)][-1]
    else:
        done = await agent.acontinue_run(run)
    assert done.status == RunStatus.completed
    assert done.content == "All done."
    _check(seen[-1], calls)


def _failing() -> Agent:
    calls = {"create_product": {"title": "x"}}
    return Agent(model=OneTurnModel(calls, [], fails="boom"), tools=_tools(), telemetry=False)


@pytest.mark.parametrize("stream", [False, True])
def test_a_failed_continue_gives_its_output(stream):
    agent = _failing()
    run = agent.run("go")
    _resolve(run, False)
    if stream:
        done = list(agent.continue_run(run, stream=True, yield_run_output=True))[-1]
    else:
        done = agent.continue_run(run)
    assert isinstance(done, RunOutput)
    assert done.status == RunStatus.error
    assert done.content == "boom"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_failed_continue_gives_its_output_async(stream):
    agent = _failing()
    run = await agent.arun("go")
    _resolve(run, False)
    if stream:
        done = [e async for e in agent.acontinue_run(run, stream=True, yield_run_output=True)][-1]
    else:
        done = await agent.acontinue_run(run)
    assert isinstance(done, RunOutput)
    assert done.status == RunStatus.error
    assert done.content == "boom"
