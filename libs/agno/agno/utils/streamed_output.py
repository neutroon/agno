"""What a model streams into a run, kept so that a thrown-away attempt can be taken back out of it."""

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Union

from agno.media import Audio
from agno.models.response import ModelResponse
from agno.run.agent import RunOutput
from agno.run.team import TeamRunOutput


class StreamedText:
    """Text joined from the pieces of one or more runs, from which one run's last characters can be dropped.

    Runs can stream at the same time (a team's members), so what one of them takes back is not
    always the end of the text.
    """

    def __init__(self, pieces: Optional[List[Tuple[Optional[str], str]]] = None) -> None:
        self._pieces: List[Tuple[Optional[str], str]] = list(pieces or [])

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

    def drop(self, run_id: Optional[str], length: int) -> bool:
        """Drop the last `length` characters that `run_id` added; whether any were there."""
        dropped = False
        index = len(self._pieces) - 1
        while length > 0 and index >= 0:
            piece_run_id, text = self._pieces[index]
            if piece_run_id == run_id:
                dropped = True
                if len(text) > length:
                    self._pieces[index] = (run_id, text[:-length])
                else:
                    del self._pieces[index]
                length -= len(text)
            index -= 1
        return dropped

    def copy(self) -> "StreamedText":
        return StreamedText(self._pieces)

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
    run_images: Optional[list]
    run_citations: Any
    run_provider_data: Any
    member_text: StreamedText
    before_members: Any
    shown: int


class StreamedOutput:
    """The output of one model loop as it streams into a run.

    The stream handlers add to `run_response` and `model_response` (their accumulator) as chunks come.
    This remembers both as they were when the current model request started (and its current attempt, which
    may go on from an earlier one), and when the current
    fallback model took over, to put them back when that attempt is thrown away: the model is asked
    again from the start of the request, so what the broken attempt streamed is not part of the answer.
    Metrics are not touched: the broken attempt was billed.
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
        self._shown = 0
        self._initial = self._request = self._attempt = self._checkpoint()
        self._fallback: Optional[_Checkpoint] = None

    def start_request(self) -> None:
        """A model request starts: what came before it stays, whatever happens to it."""
        self._request = self._attempt = self._checkpoint()

    def keep_attempt(self) -> None:
        """The model is asked to go on from what the current attempt streamed: it stays if the next one breaks."""
        self._attempt = self._checkpoint()

    def show(self) -> None:
        """Something of the current attempt was sent to the caller."""
        self._shown += 1

    def add(self, content: Any, run_id: Optional[str] = None) -> None:
        """A chunk was added to the run's content (`run_id`: by a tool that shows that run's answer)."""
        if isinstance(content, str):
            self._text.add(content, run_id)
        self._member_text = StreamedText()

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

    def discard_shown(self, run_id: Optional[str], length: int) -> Optional[DiscardedOutput]:
        """A tool that shows a run's answer reports that the run dropped its last `length` characters."""
        before = self._text.text
        if not self._text.drop(run_id, length):
            return None
        after = self._text.text
        has_text = len(self._text) > 0
        self.model_response.content = after if has_text else self._initial.content
        self.run_response.content = after if has_text else self._initial.run_content
        self._member_text = StreamedText()
        # (The text dropped is the end of `before` unless another run was streaming beside it.)
        return self._discarded(before[len(after) :] if before.startswith(after) else "")

    def discard_member(self, run_id: Optional[str], length: int) -> None:
        """A member dropped its last `length` characters: they leave the team's content too."""
        if self._member_text.drop(run_id, length):
            text = self._member_text.text
            before = self._before_members
            self.run_response.content = (before or "") + text if text else before

    def _discarded(self, text: str) -> DiscardedOutput:
        remaining = self.model_response.content
        return DiscardedOutput(
            discarded_content=text,
            remaining_content=remaining if isinstance(remaining, str) else "",
            remaining_reasoning_content=self.model_response.reasoning_content or "",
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
            run_images=list(run.images) if run.images is not None else None,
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
        run.images = list(at.run_images) if at.run_images is not None else None
        run.citations = at.run_citations
        run.model_provider_data = at.run_provider_data
        if self._shown == at.shown:
            return None
        at.shown = self._shown
        return self._discarded(text)
