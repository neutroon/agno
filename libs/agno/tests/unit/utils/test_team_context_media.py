"""Media shared with the next team member (share_member_interactions) leaves out a medium a member's
tool already offloaded to media storage: it has no bytes, URL or path to hand on, and reading its
reference back would send the stored file to the next member's model."""

from agno.media import File, Image
from agno.media.reference import MediaReference
from agno.run.agent import RunOutput
from agno.utils.team import get_team_run_context_files, get_team_run_context_images


def _offloaded_file() -> File:
    made = File(id="f1", filename="orders.csv", mime_type="text/csv", content=b"a,b")
    made.media_reference = MediaReference(media_id="f1", storage_key="k/f1", storage_backend="s3")
    made.content = None
    return made


def test_offloaded_media_is_not_shared_with_the_next_member():
    readable = File(id="f2", filename="notes.txt", mime_type="text/plain", content=b"hi")
    picture = Image(id="i1", content=b"\x89PNG", mime_type="image/png")
    offloaded_picture = Image(id="i2", content=b"\x89PNG", mime_type="image/png")
    offloaded_picture.media_reference = MediaReference(media_id="i2", storage_key="k/i2", storage_backend="s3")
    offloaded_picture.content = None
    context = {
        "member_responses": [
            {
                "member_name": "reports",
                "task": "export",
                "run_response": RunOutput(
                    run_id="r1", files=[_offloaded_file(), readable], images=[picture, offloaded_picture]
                ),
            }
        ]
    }

    assert [f.id for f in get_team_run_context_files(context)] == ["f2"]
    assert [i.id for i in get_team_run_context_images(context)] == ["i1"]


def test_only_offloaded_media_shares_nothing():
    context = {
        "member_responses": [
            {"member_name": "m", "task": "t", "run_response": RunOutput(run_id="r1", files=[_offloaded_file()])}
        ]
    }
    assert get_team_run_context_files(context) == []


def test_media_without_a_reference_is_always_handed_on():
    """A provider upload (`external`) or a provider id, with no reference, is not an offloaded file."""
    from agno.utils.media_offload import has_model_payload

    provider_file = File(id="g1", external=object())
    assert has_model_payload(provider_file)
    assert has_model_payload(File(id="only-id"))
    offloaded = _offloaded_file()
    assert not has_model_payload(offloaded)
    offloaded.external = object()
    assert has_model_payload(offloaded)
