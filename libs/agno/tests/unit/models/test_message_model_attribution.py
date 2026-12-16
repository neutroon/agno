"""Each assistant message records the model that produced it.

A run's model is set once, to the primary model. When a fallback serves part of a run's tool loop,
the messages are the only record of which model answered each call.
"""

import json
from typing import Any, AsyncIterator, Iterator, List

import pytest

from agno.agent import Agent
from agno.exceptions import ModelProviderError
from agno.models.base import Model
from agno.models.fallback import FallbackConfig
from agno.models.message import Message
from agno.models.response import ModelResponse, ModelResponseEvent
from agno.run.agent import RunOutput


def _lookup() -> str:
    """Look something up."""
    return "looked up"


class _ScriptedModel(Model):
    """Emits scripted turns offline: ('tool', name), ('content', text) or ('raise', message)."""

    def __init__(self, model_id: str, provider: str, script: List[tuple]):
        super().__init__(id=model_id, name=model_id, provider=provider)
        self._script = list(script)
        self._i = 0

    def _next(self) -> ModelResponse:
        from agno.metrics import MessageMetrics

        turn = self._script[min(self._i, len(self._script) - 1)]
        self._i += 1
        if turn[0] == "raise":
            raise ModelProviderError(turn[1], model_name=self.id, model_id=self.id)
        if turn[0] == "tool":
            r = ModelResponse(role="assistant")
            r.tool_calls = [
                {"id": f"tc-{self._i}", "type": "function", "function": {"name": turn[1], "arguments": json.dumps({})}}
            ]
        else:
            r = ModelResponse(content=turn[1], role="assistant")
            r.event = ModelResponseEvent.assistant_response.value
        r.response_usage = MessageMetrics(input_tokens=10, output_tokens=5, total_tokens=15)
        return r

    def invoke(self, *a, **k):
        return self._next()

    async def ainvoke(self, *a, **k):
        return self._next()

    def invoke_stream(self, *a, **k) -> Iterator[ModelResponse]:
        yield self._next()

    async def ainvoke_stream(self, *a, **k) -> AsyncIterator[ModelResponse]:
        yield self._next()

    def parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()


def _fallback_agent() -> Agent:
    # The primary answers the first call of the tool loop, then fails; the fallback finishes the loop
    primary = _ScriptedModel("m-primary", "provider-a", [("tool", "_lookup"), ("raise", "overloaded")])
    fallback = _ScriptedModel("m-fallback", "provider-b", [("content", "Answer.")])
    return Agent(
        model=primary,
        fallback_config=FallbackConfig(on_error=[fallback]),
        tools=[_lookup],
        retries=0,
        telemetry=False,
    )


def _last_output(events: Any) -> RunOutput:
    return [e for e in events if isinstance(e, RunOutput)][-1]


def _assert_attribution(run: RunOutput) -> None:
    assistant = [(m.model, m.model_provider) for m in run.messages or [] if m.role == "assistant"]
    assert assistant == [("m-primary", "provider-a"), ("m-fallback", "provider-b")]
    assert run.content == "Answer."


@pytest.mark.parametrize("stream", [False, True])
def test_fallback_mid_tool_loop_records_each_message_model(stream):
    agent = _fallback_agent()
    if stream:
        run = _last_output(agent.run("Question", stream=True, yield_run_output=True))
    else:
        run = agent.run("Question")
    _assert_attribution(run)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_async_fallback_mid_tool_loop_records_each_message_model(stream):
    agent = _fallback_agent()
    if stream:
        run = _last_output([e async for e in agent.arun("Question", stream=True, yield_run_output=True)])
    else:
        run = await agent.arun("Question")
    _assert_attribution(run)


def test_plain_model_sets_both_fields():
    agent = Agent(model=_ScriptedModel("m-plain", "provider-a", [("content", "Hi.")]), telemetry=False)
    run = agent.run("Hello")
    assistant = [m for m in run.messages or [] if m.role == "assistant"]
    assert [(m.model, m.model_provider) for m in assistant] == [("m-plain", "provider-a")]
    # Stored with the message, and read back
    restored = Message.from_dict(assistant[0].to_dict())
    assert (restored.model, restored.model_provider) == ("m-plain", "provider-a")


def test_message_stored_before_the_fields_still_loads():
    old_row = {"id": "m-1", "role": "assistant", "content": "Hi.", "created_at": 1}
    message = Message.from_dict(dict(old_row))
    assert message.model is None and message.model_provider is None
    # Not written when unknown
    assert "model" not in message.to_dict() and "model_provider" not in message.to_dict()
