"""An interaction that ends failed, cancelled or incomplete was still billed for the usage it carries.
The usage is read from the interaction before it is parsed, so the failed request is counted once,
as its own call, when the parse raises.

The interactions are google-genai's own Interaction objects.
"""

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai.interactions import Interaction

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.google.gemini_interactions import GeminiInteractions


def _model(status: str) -> GeminiInteractions:
    interaction = Interaction.model_validate(
        {
            "id": "interaction_1",
            "status": status,
            "usage": {"total_input_tokens": 900, "total_output_tokens": 64, "total_tokens": 964},
        }
    )

    def create(**kwargs: Any) -> Interaction:
        return interaction

    async def acreate(**kwargs: Any) -> Interaction:
        return interaction

    model = GeminiInteractions(api_key="test-key")
    model.client = SimpleNamespace(  # type: ignore[assignment]
        interactions=SimpleNamespace(create=create), aio=SimpleNamespace(interactions=SimpleNamespace(create=acreate))
    )
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "cancelled", "incomplete"])
@pytest.mark.parametrize("use_async", [False, True])
async def test_a_failed_interaction_counts_its_usage_once_as_its_own_call(status, use_async):
    agent = Agent(model=_model(status), db=InMemoryDb(), session_id="s", telemetry=False)
    if use_async:
        await agent.arun("Question")
    else:
        agent.run("Question")
    session = agent.get_session(session_id="s")
    assert session is not None and session.runs
    run = type(session.runs[-1]).from_dict(session.runs[-1].to_dict())
    calls = [c for c in run.metrics.calls or [] if c.model_type == "model"]
    assert [(c.input_tokens, c.output_tokens, c.message_id) for c in calls] == [(900, 64, None)]
    detail = run.metrics.details["model"][0]
    assert (detail.input_tokens, detail.output_tokens, detail.total_tokens) == (900, 64, 964)
