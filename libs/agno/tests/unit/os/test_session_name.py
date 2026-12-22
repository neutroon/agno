"""The derived name of an unnamed session is what the person sent, on every session schema."""

import json

import pytest

from agno.media import Image
from agno.models.message import Message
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
        [Message(role="assistant", content="earlier"), Message(role="user", content=TEXT)],
        [{"role": "user", "content": [{"type": "text", "text": TEXT}, {"type": "image_url", "image_url": "u"}]}],
        [TEXT],
    ],
    ids=["str", "message", "messages", "content-parts", "strings"],
)
def test_name_is_what_the_person_sent(kind, finished, input_content):
    assert _names(kind, input_content, finished=finished) == {TEXT}


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_structured_input_stays_readable(kind):
    assert _names(kind, {"topic": TEXT}, finished=False) == {'{"topic": "' + TEXT + '"}'}


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_run_without_input_falls_back_to_its_first_user_message(kind):
    assert _names(kind, None, finished=True) == {SENT}


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_a_set_name_wins(kind):
    assert _names(kind, TEXT, finished=True, session_data={"session_name": "Mine"}) == {"Mine"}


def test_no_runs_and_a_run_with_nothing_to_show():
    assert get_session_name({"session_type": "team", "runs": None}) == ""
    empty = {"team_id": "t", "input": {"input_content": ""}, "messages": []}
    named = {"team_id": "t", "input": {"input_content": TEXT}}
    assert get_session_name({"session_type": "team", "runs": [empty]}) == ""
    assert get_session_name({"session_type": "team", "runs": [empty, named]}) == TEXT
    only_media = {"team_id": "t", "input": {"images": [{"url": "u"}]}}
    assert get_session_name({"session_type": "team", "runs": [only_media, named]}) == TEXT


def test_an_input_stored_without_its_container():
    assert get_session_name({"session_type": "agent", "runs": [{"agent_id": "a", "input": TEXT}]}) == TEXT


@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize(
    "input_content",
    [
        "",
        Message(role="user", images=[Image(content=b"png")]),
        [Message(role="user", images=[Image(content=b"png")])],
        [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
        Message(role="user"),
        [Message(role="user")],
    ],
    ids=["empty", "message", "messages", "part", "unstored-media", "unstored-media-list"],
)
def test_an_input_with_no_text_never_shows_the_added_context_or_the_media(kind, input_content):
    assert _names(kind, input_content, finished=True) == {""}


@pytest.mark.parametrize("kind", ["agent", "team"])
def test_an_empty_stored_input_counts_as_none(kind):
    session = BUILDERS[kind][0](None, finished=True)
    session.runs[-1].input = (RunInput if kind == "agent" else TeamRunInput)(input_content=None)
    data = json.loads(json.dumps({**session.to_dict(), "session_type": kind}))
    assert SessionSchema.from_dict(data).session_name == SENT


@pytest.mark.parametrize("kind", ["agent", "team"])
@pytest.mark.parametrize(
    "record",
    [
        {"name": "Sara", "role": "manager"},
        {"name": "Sara", "role": "user"},
        {"role": "manager", "content": "x"},
        {"role": "user", "content": {"topic": "x"}},
        {"type": "document", "title": "Q3 report"},
        {"type": "file", "name": "x.csv"},
        {"type": "article", "source": "web", "title": "Q3"},
        {"type": "review", "text": "good", "stars": 5},
        {"role": "user", "files": ["a.csv"], "name": "Sara"},
    ],
    ids=str,
)
def test_a_callers_own_records_are_not_messages_or_content_parts(kind, record):
    assert _names(kind, record, finished=True) == {json.dumps(record)}
    assert _names(kind, [record, record], finished=True) == {json.dumps([record, record])}


def test_an_input_json_cannot_hold_does_not_break_the_list():
    stored = {"agent_id": "a", "input": {"input_content": [{(2026, 1): 5}]}}
    assert get_session_name({"session_type": "agent", "runs": [stored]}) == "[{(2026, 1): 5}]"


def test_a_list_that_does_not_start_with_a_message_is_shown_whole():
    mixed = [{"name": "brief"}, {"role": "user", "content": "Sara"}]
    assert _names("agent", mixed, finished=True) == {json.dumps(mixed)}


def test_a_cut_emoji_in_a_structured_input_can_be_sent():
    stored = {"agent_id": "a", "input": {"input_content": {"q": "\ud83d"}}}
    assert get_session_name({"session_type": "agent", "runs": [stored]}) == '{"q": "?"}'


def test_a_report_agentos_wrote_is_never_the_name():
    image = {"agent_id": "a", "input": {"images": [{"url": "u"}]}}
    report = {
        "agent_id": "a",
        "input": {"input_content": "Finished work report"},
        "metadata": {"agno_finished_work_report": {"id": "x"}},
    }
    asked = {"agent_id": "a", "input": {"input_content": TEXT}}
    assert get_session_name({"session_type": "agent", "runs": [image, report, asked]}) == TEXT
