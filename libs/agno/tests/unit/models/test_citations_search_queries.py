"""Each assistant message keeps the search queries of the model call that produced it.

A streamed chunk whose grounding metadata has no queries (Gemini sends these) used to replace the
queries an earlier chunk of the same call reported, so the message lost them. A stream restarted by a
retry used to keep the queries of the failed attempt. Only the search queries are persisted.
"""

import json
from typing import Any, AsyncIterator, Iterator, List, Optional

import pytest

from agno.agent import Agent
from agno.exceptions import ModelProviderError
from agno.models.base import Model, _keep_earlier_search_queries
from agno.models.fallback import FallbackConfig
from agno.models.message import Citations, Message, UrlCitation
from agno.models.response import ModelResponse, ModelResponseEvent
from agno.run.agent import RunOutput


def _citations(queries: Optional[List[str]], url: str = "https://a.example") -> Citations:
    return Citations(
        raw={"grounding_metadata": {"web_search_queries": queries}},
        search_queries=queries,
        urls=[UrlCitation(url=url, title=url)],
    )


def _lookup() -> str:
    """Look something up."""
    return "looked up"


class _ScriptedModel(Model):
    """Each model call plays the next request of the script, a list of chunks:
    ('cite', queries), ('tool', name), ('content', text) or ('raise', message)."""

    def __init__(self, model_id: str, requests: List[List[tuple]]):
        super().__init__(id=model_id, name=model_id, provider="test")
        self._requests = list(requests)
        self._calls = 0

    def _next_request(self) -> List[tuple]:
        request = self._requests[min(self._calls, len(self._requests) - 1)]
        self._calls += 1
        return request

    def _chunk(self, item: tuple) -> ModelResponse:
        kind, value = item
        if kind == "raise":
            raise ModelProviderError(value, model_name=self.id, model_id=self.id, status_code=503)
        if kind == "cite":
            return ModelResponse(role="assistant", citations=_citations(value))
        if kind == "tool":
            response = ModelResponse(role="assistant")
            response.tool_calls = [
                {
                    "id": f"tc-{self._calls}",
                    "type": "function",
                    "function": {"name": value, "arguments": json.dumps({})},
                }
            ]
            return response
        response = ModelResponse(role="assistant", content=value)
        response.event = ModelResponseEvent.assistant_response.value
        return response

    def _whole(self) -> ModelResponse:
        """A non-streamed call returns one response that carries its call's citations as they are."""
        whole = ModelResponse(role="assistant")
        for item in self._next_request():
            chunk = self._chunk(item)
            if chunk.tool_calls:
                whole.tool_calls = chunk.tool_calls
            if chunk.content:
                whole.content = chunk.content
                whole.event = chunk.event
            if chunk.citations is not None and whole.citations is None:
                whole.citations = chunk.citations
        return whole

    def invoke(self, *a, **k):
        return self._whole()

    async def ainvoke(self, *a, **k):
        return self._whole()

    def invoke_stream(self, *a, **k) -> Iterator[ModelResponse]:
        for item in self._next_request():
            yield self._chunk(item)

    async def ainvoke_stream(self, *a, **k) -> AsyncIterator[ModelResponse]:
        for item in self._next_request():
            yield self._chunk(item)

    def parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response(self, response: Any, **k) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        return response if isinstance(response, ModelResponse) else ModelResponse()


async def _arun(agent: Agent, stream: bool) -> RunOutput:
    if stream:
        events = [e async for e in agent.arun("Question", stream=True, yield_run_output=True)]
        return [e for e in events if isinstance(e, RunOutput)][-1]
    return await agent.arun("Question")  # type: ignore[return-value]


def _run(agent: Agent, stream: bool) -> RunOutput:
    if stream:
        return [e for e in agent.run("Question", stream=True, yield_run_output=True) if isinstance(e, RunOutput)][-1]
    return agent.run("Question")  # type: ignore[return-value]


def _assistant_queries(run: RunOutput) -> List[Optional[List[str]]]:
    return [
        m.citations.search_queries if m.citations is not None else None
        for m in run.messages or []
        if m.role == "assistant"
    ]


# Two calls in a tool loop: a tool call grounded on 'q1', then an answer grounded on 'q2' and 'q1'
# whose last streamed chunk has grounding metadata without queries
_TOOL_LOOP = [
    [("cite", ["q1"]), ("tool", "_lookup")],
    [("cite", ["q2", "q1"]), ("content", "Answer."), ("cite", [])],
]


def test_keep_earlier_search_queries_unions_in_order():
    later = _citations(["q2", "q3"], "https://b.example")
    kept = _keep_earlier_search_queries(_citations(["q1", "q2"]), later)
    assert kept.search_queries == ["q1", "q2", "q3"]
    assert [u.url for u in kept.urls or []] == ["https://b.example"]
    # The chunk's own citations are not changed
    assert later.search_queries == ["q2", "q3"]


def test_keep_earlier_search_queries_through_an_empty_chunk():
    later = _citations([])
    assert _keep_earlier_search_queries(_citations(["q1"]), later).search_queries == ["q1"]
    assert later.search_queries == []
    assert _keep_earlier_search_queries(None, later) is later


@pytest.mark.parametrize("stream", [False, True])
def test_each_call_of_a_tool_loop_keeps_its_own_queries(stream):
    agent = Agent(model=_ScriptedModel("m", _TOOL_LOOP), tools=[_lookup], telemetry=False)
    run = _run(agent, stream)
    assert run.content == "Answer."
    assert _assistant_queries(run) == [["q1"], ["q2", "q1"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_async_each_call_of_a_tool_loop_keeps_its_own_queries(stream):
    agent = Agent(model=_ScriptedModel("m", _TOOL_LOOP), tools=[_lookup], telemetry=False)
    run = await _arun(agent, stream)
    assert run.content == "Answer."
    assert _assistant_queries(run) == [["q1"], ["q2", "q1"]]


def _restart_model() -> _ScriptedModel:
    # The first attempt reports 'stale' and fails mid-stream; the retry restarts the stream
    model = _ScriptedModel(
        "m", [[("cite", ["stale"]), ("raise", "overloaded")], [("cite", ["q1"]), ("content", "Answer.")]]
    )
    model.retries = 1
    model.delay_between_retries = 0
    return model


def test_stream_restart_drops_the_failed_attempts_queries():
    run = _run(Agent(model=_restart_model(), telemetry=False), stream=True)
    assert run.content == "Answer."
    assert _assistant_queries(run) == [["q1"]]


@pytest.mark.asyncio
async def test_async_stream_restart_drops_the_failed_attempts_queries():
    run = await _arun(Agent(model=_restart_model(), telemetry=False), stream=True)
    assert run.content == "Answer."
    assert _assistant_queries(run) == [["q1"]]


def _fallback_agent() -> Agent:
    primary = _ScriptedModel("m-primary", [[("cite", ["stale"]), ("raise", "overloaded")]])
    fallback = _ScriptedModel("m-fallback", [[("cite", ["q1"]), ("content", "Answer.")]])
    return Agent(model=primary, fallback_config=FallbackConfig(on_error=[fallback]), retries=0, telemetry=False)


@pytest.mark.parametrize("stream", [False, True])
def test_fallback_does_not_keep_the_failed_streams_queries(stream):
    run = _run(_fallback_agent(), stream)
    assert run.content == "Answer."
    assert _assistant_queries(run) == [["q1"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_async_fallback_does_not_keep_the_failed_streams_queries(stream):
    run = await _arun(_fallback_agent(), stream)
    assert run.content == "Answer."
    assert _assistant_queries(run) == [["q1"]]


@pytest.mark.parametrize("stream", [False, True])
def test_run_citations_are_unchanged(stream):
    """The run's citations are still those of the latest response or chunk that carried any."""
    run = _run(Agent(model=_ScriptedModel("m", _TOOL_LOOP), tools=[_lookup], telemetry=False), stream)
    assert run.citations is not None
    assert run.citations.search_queries == ([] if stream else ["q2", "q1"])


def test_to_dict_keeps_only_the_search_queries():
    message = Message(role="assistant", content="Answer.", citations=_citations(["q1", "q2"]))
    data = message.to_dict()
    assert data["citations"] == {"search_queries": ["q1", "q2"]}

    restored = Message.from_dict(data)
    assert isinstance(restored.citations, Citations)
    assert restored.citations.search_queries == ["q1", "q2"]
    assert restored.citations.raw is None and restored.citations.urls is None


@pytest.mark.parametrize("citations", [None, Citations(), Citations(search_queries=[], urls=[UrlCitation(url="u")])])
def test_to_dict_omits_citations_without_queries(citations):
    assert "citations" not in Message(role="assistant", content="Answer.", citations=citations).to_dict()


def test_old_row_without_citations_loads():
    message = Message.from_dict({"role": "assistant", "content": "Answer.", "created_at": 1})
    assert message.citations is None


def test_a_chunk_listing_a_query_twice_lists_it_once():
    # One definition of a request's queries (union_search_queries), from its first chunk on
    later = _citations(["a", "b", "a"])
    assert _keep_earlier_search_queries(None, later).search_queries == ["a", "b"]
    assert later.search_queries == ["a", "b", "a"]
