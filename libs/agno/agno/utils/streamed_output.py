"""What a model streams into a run, kept so that a thrown-away attempt can be taken back out of it."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

from agno.media import Audio, Image
from agno.models.response import ModelResponse
from agno.run.agent import RunOutput
from agno.run.team import TeamRunOutput


class StreamedText:
    """Text joined from the pieces of one or more runs, in which one run can take the end of its text back.

    Runs can stream at the same time (a team's members), so what one of them takes back is not
    always the end of the text.
    """

    def __init__(self, pieces: Optional[List[Tuple[Optional[str], str]]] = None) -> None:
        self._pieces: List[Tuple[Optional[str], str]] = list(pieces or [])
        # What each run had added before the text was cleared
        self._cleared: Dict[Optional[str], str] = {}

    def __len__(self) -> int:
        return len(self._pieces)

    @property
    def text(self) -> str:
        return "".join(text for _, text in self._pieces)

    def add(self, text: str, run_id: Optional[str] = None) -> None:
        if not isinstance(text, str):
            raise TypeError(f"Streamed text must be str, not {type(text).__name__}")
        if text:
            self._pieces.append((run_id, text))

    def clear(self) -> None:
        for run_id, text in self._pieces:
            self._cleared[run_id] = self._cleared.get(run_id, "") + text
        self._pieces = []

    def replace(self, run_id: Optional[str], remaining: str) -> bool:
        """What `run_id` added is `remaining` now; whether that changed anything.

        (Not "drop its last characters": a team's text holds its members' texts side by side, so what one
        of them took back can lie in the middle of it.)
        """
        cleared = self._cleared.get(run_id, "")
        if cleared.startswith(remaining):
            remaining = ""
        elif remaining.startswith(cleared):
            remaining = remaining[len(cleared) :]
        pieces: List[Tuple[Optional[str], str]] = []
        changed_at: Optional[int] = None
        for piece_run_id, text in self._pieces:
            if piece_run_id != run_id:
                pieces.append((piece_run_id, text))
            elif changed_at is None and remaining.startswith(text):
                pieces.append((run_id, text))
                remaining = remaining[len(text) :]
            elif changed_at is None:
                changed_at = len(pieces)
        if changed_at is None:
            return False
        if remaining:
            pieces.insert(changed_at, (run_id, remaining))
        self._pieces = pieces
        return True

    def copy(self) -> "StreamedText":
        copied = StreamedText(self._pieces)
        copied._cleared = dict(self._cleared)
        return copied

    def since(self, earlier: "StreamedText") -> str:
        """The text added since `earlier`, a copy of this one."""
        return "".join(text for _, text in self._pieces[len(earlier) :])


@dataclass
class DiscardedOutput:
    """What a ModelAttemptDiscarded event reports."""

    discarded_content: str
    remaining_content: str
    remaining_reasoning_content: str


@dataclass
class _Checkpoint:
    text: StreamedText
    content: Any
    reasoning_content: Optional[str]
    audio: Optional[Audio]
    images: Optional[list]
    run_content: Any
    run_reasoning_content: Optional[str]
    run_audio: Optional[Audio]
    streamed_images: int
    run_citations: Any
    run_provider_data: Any
    member_text: StreamedText
    before_members: Any
    shown: int


class StreamedOutput:
    """The output of one model loop as it streams into a run.

    The stream handlers add to `run_response` and `model_response` (their accumulator) as chunks come.
    This remembers both as they were when the current model request started (and its current attempt, which
    may go on from an earlier one), and when the current fallback model took over, to put them back when that
    attempt is thrown away: the model is asked again from the start of the request, so what the broken attempt
    streamed is not part of the answer. Metrics are not touched: the broken attempt was billed.
    """

    def __init__(
        self,
        run_response: Union[RunOutput, TeamRunOutput],
        model_response: ModelResponse,
        intermediate: bool = False,
    ) -> None:
        # Whether an output model writes the run's answer from this output
        self.intermediate = intermediate
        self.run_response = run_response
        self.model_response = model_response
        self._text = StreamedText()
        # A team's content also holds what its members stream, until the team itself writes
        self._member_text = StreamedText()
        self._before_members: Any = None
        self._images: List[Image] = []
        self._shown = 0
        self._initial = self._request = self._attempt = self._checkpoint()
        self._fallback: Optional[_Checkpoint] = None

    def start_request(self) -> None:
        """A model request starts: what came before it stays, whatever happens to it."""
        self._request = self._attempt = self._checkpoint()

    def keep_attempt(self) -> None:
        """The model is asked to go on from what the current attempt streamed: it stays if the next one breaks."""
        self._attempt = self._checkpoint()

    def show(self, tool_call: bool = False) -> None:
        """Something of the current attempt was sent to the caller (`tool_call`: a piece of a tool call)."""
        # (With an output model, the text this model streams is not the run's answer: nothing to take back)
        if tool_call or not self.intermediate:
            self._shown += 1

    def add_images(self, images: List[Image]) -> None:
        """The model streamed these images into the run (a tool's images are not its attempt's)."""
        self._images.extend(images)

    def add(self, content: Any, run_id: Optional[str] = None) -> None:
        """A chunk was added to the run's content (`run_id`: by a tool that shows that run's answer)."""
        if isinstance(content, str):
            self._text.add(content, run_id)
        self._member_text.clear()

    def add_member(self, content: str, run_id: Optional[str]) -> None:
        """A member's chunk is about to be added to the team's content."""
        if not len(self._member_text):
            self._before_members = self.run_response.content
        self._member_text.add(content, run_id)

    def discard_attempt(self) -> Optional[DiscardedOutput]:
        """The current attempt is made again: drop what it streamed. None when it had streamed nothing."""
        return self._restore(self._attempt)

    def discard_request(self) -> Optional[DiscardedOutput]:
        """The current request starts from the beginning: drop what all its attempts streamed."""
        self._attempt = self._request
        return self._restore(self._request)

    def start_fallback(self) -> Optional[DiscardedOutput]:
        """A fallback model takes over; None when nothing streamed is dropped.

        The first one goes on after the turns the primary model finished, so only the broken request is
        dropped. The next one starts again where the first did (each has its own copy of the messages),
        so everything the first one wrote is.
        """
        discarded = self._restore(self._fallback or self._request)
        self._request = self._attempt = self._fallback = self._checkpoint()
        return discarded

    def discard_shown(self, run_id: Optional[str], discarded: str, remaining: str) -> Optional[DiscardedOutput]:
        """A tool that shows a run's answer reports that the run dropped `discarded`, and has `remaining` left."""
        if not self._text.replace(run_id, remaining):
            return None
        after = self._text.text
        has_text = len(self._text) > 0
        self.model_response.content = after if has_text else self._initial.content
        self.run_response.content = after if has_text else self._initial.run_content
        self._member_text.clear()
        return None if self.intermediate else self._discarded(discarded)

    def discard_member(self, run_id: Optional[str], remaining: str) -> None:
        """A member dropped the end of its answer, and has `remaining` left: the team's content follows."""
        if self._member_text.replace(run_id, remaining):
            text = self._member_text.text
            before = self._before_members
            self.run_response.content = (before or "") + text if text else before

    def _discarded(self, text: str) -> DiscardedOutput:
        remaining = self.model_response.content
        if self.intermediate:
            text, remaining = "", ""
        return DiscardedOutput(
            discarded_content=text,
            remaining_content=remaining if isinstance(remaining, str) else "",
            # (The run's: a reasoning tool or model may have added to it too)
            remaining_reasoning_content=self.run_response.reasoning_content or "",
        )

    def _checkpoint(self) -> _Checkpoint:
        run, model = self.run_response, self.model_response
        return _Checkpoint(
            text=self._text.copy(),
            content=model.content,
            reasoning_content=model.reasoning_content,
            # (Audio grows in place)
            audio=model.audio.model_copy() if model.audio is not None else None,
            images=list(model.images) if model.images is not None else None,
            run_content=run.content,
            run_reasoning_content=run.reasoning_content,
            run_audio=run.response_audio.model_copy() if run.response_audio is not None else None,
            streamed_images=len(self._images),
            run_citations=run.citations,
            run_provider_data=run.model_provider_data,
            member_text=self._member_text.copy(),
            before_members=self._before_members,
            shown=self._shown,
        )

    def _restore(self, at: _Checkpoint) -> Optional[DiscardedOutput]:
        run, model = self.run_response, self.model_response
        text = self._text.since(at.text)
        self._text = at.text.copy()
        self._member_text = at.member_text.copy()
        self._before_members = at.before_members
        model.content = at.content
        model.reasoning_content = at.reasoning_content
        model.audio = at.audio.model_copy() if at.audio is not None else None
        model.images = list(at.images) if at.images is not None else None
        run.content = at.run_content
        run.reasoning_content = at.run_reasoning_content
        run.response_audio = at.run_audio
        dropped = {id(image) for image in self._images[at.streamed_images :]}
        if dropped and run.images:
            run.images = [image for image in run.images if id(image) not in dropped] or None
        del self._images[at.streamed_images :]
        run.citations = at.run_citations
        run.model_provider_data = at.run_provider_data
        if self._shown == at.shown:
            return None
        at.shown = self._shown
        return self._discarded(text)
