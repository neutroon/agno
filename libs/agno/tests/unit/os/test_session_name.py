"""The derived name of an unnamed session is what the person sent, on every session schema."""

import pytest

from agno.models.message import Message
from agno.os.manager.finished_work import FINISHED_WORK_LABEL
from agno.os.schema import AgentSessionDetailSchema, SessionSchema, TeamSessionDetailSchema
from agno.os.utils import get_session_name
from agno.run.agent import RunInput, RunOutput
from agno.run.base import RunStatus
from agno.run.team import TeamRunInput, TeamRunOutput
from agno.session import AgentSession, TeamSession

TEXT = "أهلا، عايز تقرير المبيعات"
# What a component with add_dependencies_to_context=True sends the model as the user message.
SENT = f'{TEXT}\n\n<additional context>\n{{"business_name": "x"}}\n</additional context>'


def _messages():
    return [Message(role="system", content="prompt"), Message(role="user", content=SENT)]


def _agent_session(input_content, *, finished, session_data=None):
    run = RunOutput(
        run_id="r1",
        agent_id="a",
        session_id="s",
        status=RunStatus.completed if finished else RunStatus.running,
        input=None if input_content is None else RunInput(input_content=input_content),
        messages=_messages() if finished else None,
    )
    return AgentSession(session_id="s", agent_id="a", runs=[run], session_data=session_data, created_at=1)


def _team_session(input_content, *, finished, session_data=None):
    member = RunOutput(run_id="m1", agent_id="a", parent_run_id="r1", input=RunInput(input_content="delegated task"))
    run = TeamRunOutput(
        run_id="r1",
        team_id="t",
        session_id="s",
        status=RunStatus.completed if finished else RunStatus.running,
        input=None if input_content is None else TeamRunInput(input_content=input_content),
        messages=_messages() if finished else None,
    )
    return TeamSession(session_id="s", team_id="t", runs=[member, run], session_data=session_data, created_at=1)


BUILDERS = {
    "agent": (_agent_session, AgentSessionDetailSchema),
    "team": (_team_session, TeamSessionDetailSchema),
}


def _names(kind, input_content, **kwargs):
    """The name on the list row and on the detail body."""
    build, detail = BUILDERS[kind]
    session = build(input_content, **kwargs)
    row = SessionSchema.from_dict({**session.to_dict(), "session_type": kind})
    return {row.session_name, detail.from_session(session).session_name}


@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize("finished", [False, True], ids=["running", "finished"])
@pytest.mark.parametrize(
    "input_content",
    [
        TEXT,
        Message(role="user", content=TEXT),
        [Message(role="model", content="earlier"), Message(role="user", content=TEXT)],
        [{"role": "user", "content": [{"type": "text", "text": TEXT}, {"type": "image_url", "image_url": "u"}]}],
        [TEXT],
        [{"type": "text", "text": TEXT}, {"type": "audio_url", "audio_url": {"url": "data:audio/ogg;base64,AAAA"}}],
    ],
    ids=["str", "message", "messages", "content-parts", "strings", "text-and-audio"],
)
def test_name_is_what_the_person_sent(kind, finished, input_content):
    assert _names(kind, input_content, finished=finished) == {TEXT}


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_structured_input_is_shown_without_its_container(kind):
    assert _names(kind, {"topic": "x"}, finished=False) == {'{\n  "topic": "x"\n}'}
    # finished: the message the model got, as before
    assert _names(kind, {"topic": "x"}, finished=True) == {SENT}


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_run_without_input_falls_back_to_its_first_user_message(kind):
    assert _names(kind, None, finished=True) == {SENT}


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_an_input_with_nothing_written_never_shows_the_added_context(kind):
    assert _names(kind, "", finished=True) == {""}


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_set_name_wins(kind):
    assert _names(kind, TEXT, finished=True, session_data={"session_name": "Mine"}) == {"Mine"}


def _named(*runs):
    return get_session_name({"session_type": "team", "runs": list(runs) or None})


def test_the_first_run_with_something_written_names_the_session():
    nothing = {"team_id": "t", "input": {"input_content": "", "images": [{"url": "u"}]}, "messages": []}
    asked = {"team_id": "t", "input": {"input_content": TEXT}}
    assert _named() == "" and _named(nothing) == ""
    assert _named(nothing, asked) == TEXT
    assert _named({"team_id": "t", "input": TEXT}) == TEXT  # stored without its container


@pytest.mark.parametrize("metadata", [{"agno_finished_work_report": {"id": "x"}}, None], ids=["marked", "queued"])
def test_a_report_agentos_wrote_is_never_the_name(metadata):
    nothing = {"team_id": "t", "input": {"input_content": ""}}
    report = {"team_id": "t", "input": {"input_content": f"{FINISHED_WORK_LABEL} ..."}, "metadata": metadata}
    assert _named(nothing, report, {"team_id": "t", "input": {"input_content": TEXT}}) == TEXT


@pytest.mark.parametrize("content", [[{"type": "image_url", "image_url": {"url": "u"}}], {"a": 1}, None])
def test_a_message_without_text_does_not_break_the_list(content):
    message = {"role": "user", "content": content}
    for run in ({"input": {"input_content": [message]}}, {"messages": [message]}):
        session = {"session_id": "s", "session_type": "team", "runs": [{"team_id": "t", **run}]}
        assert SessionSchema.from_dict(session).session_name == ""


def test_a_stored_message_of_parts_gives_its_text():
    message = {"role": "user", "content": [{"type": "text", "text": TEXT}, {"type": "image_url", "image_url": {}}]}
    assert _named({"team_id": "t", "messages": [message]}) == TEXT
