"""A paused member of a team with callable members still sees its pictures after the continue.

The run is stored with references to the team's media storage, not bytes. The factory builds the
member again for the continue, and a member that was not bound to its team could not find that
storage, so its model was sent the conversation without the pictures.
"""

from typing import Any, List

import pytest

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.media import Image
from agno.media.storage.local import AsyncLocalMediaStorage, LocalMediaStorage
from agno.models.message import Message
from agno.models.response import ModelResponse
from agno.run.base import RunStatus
from agno.run.requirement import RunRequirement
from agno.run.team import TeamRunOutput
from agno.team import Team
from tests.unit.team.test_callable_members_pause_storage import _EMAIL, _StepsModel, send_email

PICTURE = b"REAL-PICTURE-BYTES"


class _PictureModel(_StepsModel):
    """Notes the bytes of the pictures each call can send, as a provider's formatter reads them."""

    def __init__(self, seen: List[List[Any]]):
        super().__init__("m-emailer", [_EMAIL], "Email sent.")
        self._pictures = seen

    def _next(self, messages: List[Message]) -> ModelResponse:
        self._pictures.append([i.content or i.url for m in messages for i in m.images or []])
        return super()._next(messages)


def _team(db_file: str, storage: Any, seen: List[List[Any]], callable_members: bool, **kwargs: Any) -> Team:
    """Built again for each call, as a process that only has the database would."""
    db = SqliteDb(db_file=db_file)

    def members() -> List[Any]:
        return [Agent(name="Emailer", id="emailer", model=_PictureModel(seen), tools=[send_email], telemetry=False)]

    return Team(
        id="comms-team",
        model=_StepsModel(
            "m-leader", [("delegate_task_to_member", {"member_id": "emailer", "task": "send it"})], "All done."
        ),
        members=members if callable_members else members(),
        cache_callables=False,
        db=db,
        media_storage=storage,
        telemetry=False,
        **kwargs,
    )


def _picture() -> Image:
    return Image(id="p1", content=PICTURE, mime_type="image/png")


def _confirmed(run: TeamRunOutput) -> List[RunRequirement]:
    assert run.status == RunStatus.paused
    requirements = [RunRequirement.from_dict(r.to_dict()) for r in run.requirements or []]
    for requirement in requirements:
        requirement.confirm()
    return requirements


@pytest.mark.parametrize("callable_members", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_a_continued_member_still_sees_its_pictures(tmp_path, stream, callable_members):
    seen: List[List[Any]] = []

    def team() -> Team:
        storage = LocalMediaStorage(base_path=str(tmp_path / "media"))
        return _team(str(tmp_path / "team.db"), storage, seen, callable_members)

    paused = team().run("Email this", images=[_picture()], session_id="s1")
    kwargs: Any = {"run_id": paused.run_id, "session_id": "s1", "requirements": _confirmed(paused)}
    if stream:
        events = list(team().continue_run(**kwargs, stream=True, yield_run_output=True))
        done = [e for e in events if isinstance(e, TeamRunOutput)][-1]
    else:
        done = team().continue_run(**kwargs)
    assert done.status == RunStatus.completed
    assert seen == [[PICTURE], [PICTURE]]


@pytest.mark.asyncio
@pytest.mark.parametrize("callable_members", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_a_continued_member_still_sees_its_pictures_async(tmp_path, stream, callable_members):
    seen: List[List[Any]] = []

    def team() -> Team:
        storage = AsyncLocalMediaStorage(base_path=str(tmp_path / "media"))
        return _team(str(tmp_path / "team.db"), storage, seen, callable_members)

    paused = await team().arun("Email this", images=[_picture()], session_id="s1")
    kwargs: Any = {"run_id": paused.run_id, "session_id": "s1", "requirements": _confirmed(paused)}
    if stream:
        events = [e async for e in team().acontinue_run(**kwargs, stream=True, yield_run_output=True)]
        done = [e for e in events if isinstance(e, TeamRunOutput)][-1]
    else:
        done = await team().acontinue_run(**kwargs)
    assert done.status == RunStatus.completed
    assert seen == [[PICTURE], [PICTURE]]


def test_a_continued_member_keeps_media_from_its_model_as_the_team_says(tmp_path):
    storage = LocalMediaStorage(base_path=str(tmp_path / "media"))
    built: List[Agent] = []

    def team() -> Team:
        made = _team(str(tmp_path / "team.db"), storage, [], True, send_media_to_model=False)
        factory: Any = made.members

        def members() -> List[Any]:
            built.extend(factory())
            return built[-1:]

        made.members = members
        return made

    paused = team().run("Email this", images=[_picture()], session_id="s1")
    team().continue_run(run_id=paused.run_id, session_id="s1", requirements=_confirmed(paused))
    assert [m.send_media_to_model for m in built] == [False, False]
