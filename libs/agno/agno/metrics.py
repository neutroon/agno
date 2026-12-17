from dataclasses import dataclass, is_dataclass
from dataclasses import fields as dc_fields
from enum import Enum
from time import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union
from uuid import uuid4

from agno.utils.timer import Timer


def _copy_data(value: Any) -> Any:
    """A copy of a metrics value: plain containers (dict, list, tuple) are copied, recursively.

    Metrics values are serialisable data. Copying their containers means metrics objects never share
    mutable state, so summing into one object later can never change another. Any other value is
    kept as it is, as upstream did: it is never deep-copied, so a value that cannot be copied (an
    object holding a lock) cannot break a run.
    """
    if isinstance(value, dict):
        return {key: _copy_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_data(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_data(item) for item in value)
    return value


def _as_data(obj: Any) -> Any:
    """dataclasses.asdict without its deep copy: dataclasses become dicts, containers are copied
    (_copy_data), and every other value is kept as it is."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {field.name: _as_data(getattr(obj, field.name)) for field in dc_fields(obj)}
    if isinstance(obj, dict):
        return {key: _as_data(item) for key, item in obj.items()}
    if isinstance(obj, list):
        return [_as_data(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_as_data(item) for item in obj)
    return obj


def _merge_numbers(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    """Merge source into target: numbers are summed, other values replace target's, copied
    (_copy_data), so the two never share mutable state."""
    for key, value in source.items():
        if key in target and isinstance(value, (int, float)) and isinstance(target[key], (int, float)):
            target[key] += value
        else:
            target[key] = _copy_data(value)


class ModelType(str, Enum):
    """Identifies the functional role of a model within an agent run."""

    MODEL = "model"
    OUTPUT_MODEL = "output_model"
    PARSER_MODEL = "parser_model"
    MEMORY_MODEL = "memory_model"
    REASONING_MODEL = "reasoning_model"
    SESSION_SUMMARY_MODEL = "session_summary_model"
    LEARNING_MODEL = "learning_model"
    COMPRESSION_MODEL = "compression_model"
    COMPACTION_MODEL = "compaction_model"
    FOLLOWUP_MODEL = "followup_model"


if TYPE_CHECKING:
    from agno.models.base import Model
    from agno.models.decision.base import DecisionModel
    from agno.models.message import Message
    from agno.models.response import ModelResponse


# ---------------------------------------------------------------------------
# Base Metrics
# ---------------------------------------------------------------------------


@dataclass
class BaseMetrics:
    """Token consumption metrics shared across all metric types."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    audio_input_tokens: int = 0
    audio_output_tokens: int = 0
    audio_total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    cost: Optional[float] = None


# ---------------------------------------------------------------------------
# Model Metrics
# ---------------------------------------------------------------------------


@dataclass
class ModelMetrics(BaseMetrics):
    """Metrics for a specific model, aggregated by (provider, id).

    At run level: one entry per unique model in details[model_type].
    At session level: same structure, tokens summed across runs.
    """

    id: str = ""
    provider: str = ""
    provider_metrics: Optional[Dict[str, Any]] = None

    def accumulate(self, other: "ModelMetrics") -> None:
        """Add token counts and cost from another ModelMetrics into this one."""
        self.input_tokens += other.input_tokens or 0
        self.output_tokens += other.output_tokens or 0
        self.total_tokens += other.total_tokens or 0
        self.audio_input_tokens += other.audio_input_tokens or 0
        self.audio_output_tokens += other.audio_output_tokens or 0
        self.audio_total_tokens += other.audio_total_tokens or 0
        self.cache_read_tokens += other.cache_read_tokens or 0
        self.cache_write_tokens += other.cache_write_tokens or 0
        self.reasoning_tokens += other.reasoning_tokens or 0
        if other.cost is not None:
            self.cost = (self.cost or 0) + other.cost
        # Merge provider_metrics (sum numeric values, keep latest for others)
        if other.provider_metrics is not None:
            if self.provider_metrics is None:
                self.provider_metrics = {}
            _merge_numbers(self.provider_metrics, other.provider_metrics)

    def to_dict(self) -> Dict[str, Any]:
        metrics_dict = _as_data(self)
        return {
            k: v
            for k, v in metrics_dict.items()
            if v is not None and (not isinstance(v, int) or v != 0) and (not isinstance(v, dict) or len(v) > 0)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelMetrics":
        valid = {f.name for f in dc_fields(cls)}
        return cls(**{k: _copy_data(v) for k, v in data.items() if k in valid})


# ---------------------------------------------------------------------------
# Model Calls
# ---------------------------------------------------------------------------


@dataclass
class ModelCall(ModelMetrics):
    """The usage of one provider request, as counted into a run's metrics.

    RunMetrics.calls holds one per request whose usage is counted, appended where it is counted
    (accumulate_model_metrics), so a run's calls add up to its details for every model type,
    whatever the run later does with its messages.

    call_id is the id of the assistant message the request produced, when it produced one, and
    a new id otherwise; message_id is that message's id, when there is one.
    """

    model_type: str = ""
    call_id: str = ""
    message_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        metrics_dict = _as_data(self)
        return {
            k: v
            for k, v in metrics_dict.items()
            if v is not None and (not isinstance(v, int) or v != 0) and (not isinstance(v, dict) or len(v) > 0)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelCall":
        valid = {f.name for f in dc_fields(cls)}
        return cls(**{k: _copy_data(v) for k, v in data.items() if k in valid})

    def copy(self, model_type: Optional[str] = None) -> "ModelCall":
        """A copy of this call, under another model type if given."""
        call = ModelCall.from_dict(self.to_dict())
        if model_type is not None:
            call.model_type = model_type
        return call


def _copy_calls(calls: Optional[List[ModelCall]], prefix: Optional[str] = None) -> List[ModelCall]:
    """Copies of calls, their model types prefixed as their details are (accumulate_eval_metrics)."""
    copies = []
    for call in calls or []:
        model_type = call.model_type
        if prefix is not None and not model_type.startswith(f"{prefix}_"):
            model_type = f"{prefix}_{model_type}"
        copies.append(call.copy(model_type))
    return copies


class StreamedUsage:
    """Turns the usage a provider reports so far, on several events of one stream, into increments.

    A stream's usage is the sum of its chunks' usage (Model._populate_stream_data). A provider that
    reports the usage so far more than once (Anthropic on message_start, message_delta and
    message_stop; Gemini on every chunk) would be counted once per report, so each report is turned
    into what it adds to the reports before it. The increments then add up to the last report,
    wherever the stream stops. Use one per provider request.
    """

    _FIELDS = tuple(f.name for f in dc_fields(BaseMetrics) if f.name != "cost")

    def __init__(self) -> None:
        self._reported: Optional["MessageMetrics"] = None

    def increment(self, so_far: "MessageMetrics") -> "MessageMetrics":
        """The part of the usage reported so far that no earlier report of this request carried."""
        before = self._reported
        increment = MessageMetrics(
            **{name: getattr(so_far, name) - (getattr(before, name) if before else 0) for name in self._FIELDS}
        )
        if so_far.cost is not None:
            increment.cost = so_far.cost - ((before.cost if before else None) or 0)
        if so_far.provider_metrics:
            # Numbers are summed when usage is added and other values replaced, so numbers are sent
            # as increments too, and other values as they are now
            earlier = (before.provider_metrics if before else None) or {}
            increment.provider_metrics = {
                key: value - earlier.get(key, 0)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else _copy_data(value)
                for key, value in so_far.provider_metrics.items()
            }
        self._reported = so_far
        return increment


# ---------------------------------------------------------------------------
# Tool Call Metrics
# ---------------------------------------------------------------------------


@dataclass
class ToolCallMetrics:
    """Metrics for tool execution - only time-related fields."""

    timer: Optional[Timer] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    duration: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        metrics_dict = _as_data(self)
        metrics_dict.pop("timer", None)
        return {k: v for k, v in metrics_dict.items() if v is not None and (not isinstance(v, int) or v != 0)}

    def start_timer(self):
        """Start the timer and record start time."""
        if self.timer is None:
            self.timer = Timer()
        self.timer.start()
        if self.start_time is None:
            self.start_time = time()

    def stop_timer(self, set_duration: bool = True):
        """Stop the timer and record end time."""
        if self.timer is not None:
            self.timer.stop()
            if set_duration:
                self.duration = self.timer.elapsed
        if self.end_time is None:
            self.end_time = time()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolCallMetrics":
        """Create ToolCallMetrics from dict, handling ISO format strings for start_time and end_time."""
        from datetime import datetime

        metrics_data = data.copy()

        for field_name in ("start_time", "end_time"):
            if field_name in metrics_data and isinstance(metrics_data[field_name], str):
                try:
                    metrics_data[field_name] = datetime.fromisoformat(metrics_data[field_name]).timestamp()
                except (ValueError, AttributeError):
                    try:
                        metrics_data[field_name] = float(metrics_data[field_name])
                    except (ValueError, TypeError):
                        metrics_data[field_name] = None

        valid_fields = {f.name for f in dc_fields(cls)}
        metrics_data = {k: v for k, v in metrics_data.items() if k in valid_fields}
        return cls(**metrics_data)


# ---------------------------------------------------------------------------
# Message Metrics
# ---------------------------------------------------------------------------


@dataclass
class MessageMetrics(BaseMetrics):
    """Message-level metrics — token counts and timing. Used by Message.metrics."""

    timer: Optional[Timer] = None
    duration: Optional[float] = None
    time_to_first_token: Optional[float] = None
    # Transit field: set by providers, consumed by accumulate_model_metrics → ModelMetrics
    provider_metrics: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        metrics_dict = _as_data(self)
        metrics_dict.pop("timer", None)
        return {
            k: v
            for k, v in metrics_dict.items()
            if v is not None and (not isinstance(v, int) or v != 0) and (not isinstance(v, dict) or len(v) > 0)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MessageMetrics":
        valid = {f.name for f in dc_fields(cls)} - {"timer"}
        return cls(**{k: _copy_data(v) for k, v in data.items() if k in valid})

    def __add__(self, other: "MessageMetrics") -> "MessageMetrics":
        result = MessageMetrics(
            input_tokens=self.input_tokens + getattr(other, "input_tokens", 0),
            output_tokens=self.output_tokens + getattr(other, "output_tokens", 0),
            total_tokens=self.total_tokens + getattr(other, "total_tokens", 0),
            audio_input_tokens=self.audio_input_tokens + getattr(other, "audio_input_tokens", 0),
            audio_output_tokens=self.audio_output_tokens + getattr(other, "audio_output_tokens", 0),
            audio_total_tokens=self.audio_total_tokens + getattr(other, "audio_total_tokens", 0),
            cache_read_tokens=self.cache_read_tokens + getattr(other, "cache_read_tokens", 0),
            cache_write_tokens=self.cache_write_tokens + getattr(other, "cache_write_tokens", 0),
            reasoning_tokens=self.reasoning_tokens + getattr(other, "reasoning_tokens", 0),
        )
        # Sum cost
        self_cost = self.cost
        other_cost = getattr(other, "cost", None)
        if self_cost is not None and other_cost is not None:
            result.cost = self_cost + other_cost
        elif self_cost is not None:
            result.cost = self_cost
        elif other_cost is not None:
            result.cost = other_cost
        # Sum duration
        self_duration = self.duration
        other_duration = getattr(other, "duration", None)
        if self_duration is not None and other_duration is not None:
            result.duration = self_duration + other_duration
        elif self_duration is not None:
            result.duration = self_duration
        elif other_duration is not None:
            result.duration = other_duration
        # Preserve timer from self
        if self.timer is not None:
            result.timer = self.timer
        # Keep first non-None TTFT
        self_ttft = self.time_to_first_token
        other_ttft = getattr(other, "time_to_first_token", None)
        if self_ttft is not None:
            result.time_to_first_token = self_ttft
        elif other_ttft is not None:
            result.time_to_first_token = other_ttft
        # Merge provider_metrics (sum numeric values, keep latest for others)
        self_provider_metrics = self.provider_metrics
        other_provider_metrics = getattr(other, "provider_metrics", None)
        if self_provider_metrics is not None or other_provider_metrics is not None:
            merged_pm: Dict[str, Any] = _copy_data(self_provider_metrics) if self_provider_metrics else {}
            if other_provider_metrics:
                _merge_numbers(merged_pm, other_provider_metrics)
            result.provider_metrics = merged_pm
        return result

    def __radd__(self, other: Any) -> "MessageMetrics":
        if other == 0:
            return self
        return self + other

    def start_timer(self):
        if self.timer is None:
            self.timer = Timer()
        self.timer.start()

    def stop_timer(self, set_duration: bool = True):
        if self.timer is not None:
            self.timer.stop()
            if set_duration:
                self.duration = self.timer.elapsed

    def set_time_to_first_token(self):
        if self.timer is not None and self.time_to_first_token is None:
            self.time_to_first_token = self.timer.elapsed


# ---------------------------------------------------------------------------
# Run Metrics
# ---------------------------------------------------------------------------


@dataclass
class RunMetrics(BaseMetrics):
    """Run-level metrics with per-model breakdown.

    Used by RunOutput.metrics and TeamRunOutput.metrics.
    """

    timer: Optional[Timer] = None
    time_to_first_token: Optional[float] = None
    duration: Optional[float] = None

    # Per-model metrics breakdown
    # Keys: "model", "output_model", "memory_model", "eval_model", etc.
    # Values: List of ModelMetrics (one per unique provider+id)
    details: Optional[Dict[str, List[ModelMetrics]]] = None

    # Any additional metrics (e.g., eval_duration)
    additional_metrics: Optional[Dict[str, Any]] = None

    # One entry per provider request whose usage is counted, in the order counted. Append-only: the
    # calls add up to details for every model type. Not carried into session metrics.
    calls: Optional[List[ModelCall]] = None

    def to_dict(self) -> Dict[str, Any]:
        calls = [call.to_dict() for call in self.calls or []]
        metrics_dict = _as_data(self)
        metrics_dict.pop("timer", None)
        metrics_dict["calls"] = calls
        # Convert details dicts properly
        if metrics_dict.get("details") is not None:
            details_dict = {}
            valid_model_metrics_fields = {f.name for f in dc_fields(ModelMetrics)}
            for model_type, model_metrics_list in metrics_dict["details"].items():
                details_dict[model_type] = [
                    {
                        k: v
                        for k, v in model_metric.items()
                        if k in valid_model_metrics_fields and v is not None and (not isinstance(v, int) or v != 0)
                    }
                    for model_metric in model_metrics_list
                ]
            metrics_dict["details"] = details_dict
        return {
            k: v
            for k, v in metrics_dict.items()
            if v is not None and (not isinstance(v, int) or v != 0) and (not isinstance(v, (dict, list)) or len(v) > 0)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunMetrics":
        """Create RunMetrics from a dict, filtering to valid fields and converting details."""
        valid = {f.name for f in dc_fields(cls)} - {"timer"}
        filtered = {k: v for k, v in data.items() if k in valid}
        # Convert details dicts to ModelMetrics objects
        if "details" in filtered and filtered["details"] is not None:
            converted_details: Dict[str, List[ModelMetrics]] = {}
            for model_type, model_metrics_list in filtered["details"].items():
                converted_details[model_type] = [
                    ModelMetrics.from_dict(model_metric if isinstance(model_metric, dict) else model_metric.to_dict())
                    for model_metric in model_metrics_list
                ]
            filtered["details"] = converted_details
        if filtered.get("calls") is not None:
            filtered["calls"] = [
                ModelCall.from_dict(call if isinstance(call, dict) else call.to_dict()) for call in filtered["calls"]
            ] or None
        if filtered.get("additional_metrics") is not None:
            filtered["additional_metrics"] = _copy_data(filtered["additional_metrics"])
        return cls(**filtered)

    def __add__(self, other: "RunMetrics") -> "RunMetrics":
        result = RunMetrics(
            input_tokens=self.input_tokens + getattr(other, "input_tokens", 0),
            output_tokens=self.output_tokens + getattr(other, "output_tokens", 0),
            total_tokens=self.total_tokens + getattr(other, "total_tokens", 0),
            audio_input_tokens=self.audio_input_tokens + getattr(other, "audio_input_tokens", 0),
            audio_output_tokens=self.audio_output_tokens + getattr(other, "audio_output_tokens", 0),
            audio_total_tokens=self.audio_total_tokens + getattr(other, "audio_total_tokens", 0),
            cache_read_tokens=self.cache_read_tokens + getattr(other, "cache_read_tokens", 0),
            cache_write_tokens=self.cache_write_tokens + getattr(other, "cache_write_tokens", 0),
            reasoning_tokens=self.reasoning_tokens + getattr(other, "reasoning_tokens", 0),
        )
        # Preserve timer from self
        if self.timer is not None:
            result.timer = self.timer

        # Merge details — aggregate by (model_type, provider, id)
        self_details = self.details
        other_details = getattr(other, "details", None)
        if self_details or other_details:
            lookup: Dict[str, Dict[Tuple[str, str], ModelMetrics]] = {}

            for source_details in (self_details, other_details):
                if source_details:
                    for model_type, model_metrics_list in source_details.items():
                        if model_type not in lookup:
                            lookup[model_type] = {}
                        for mm in model_metrics_list:
                            key = (mm.provider, mm.id)
                            if key in lookup[model_type]:
                                lookup[model_type][key].accumulate(mm)
                            else:
                                lookup[model_type][key] = ModelMetrics.from_dict(mm.to_dict())

            result.details = {model_type: list(entries.values()) for model_type, entries in lookup.items()}

        # The calls of both, so they still add up to the merged details
        calls = _copy_calls(self.calls) + _copy_calls(getattr(other, "calls", None))
        result.calls = calls or None

        # Sum durations
        self_duration = self.duration
        other_duration = getattr(other, "duration", None)
        if self_duration is not None and other_duration is not None:
            result.duration = self_duration + other_duration
        elif self_duration is not None:
            result.duration = self_duration
        elif other_duration is not None:
            result.duration = other_duration

        # Keep earliest TTFT
        self_ttft = self.time_to_first_token
        other_ttft = getattr(other, "time_to_first_token", None)
        if self_ttft is not None and other_ttft is not None:
            result.time_to_first_token = min(self_ttft, other_ttft)
        elif self_ttft is not None:
            result.time_to_first_token = self_ttft
        elif other_ttft is not None:
            result.time_to_first_token = other_ttft

        # Sum cost
        self_cost = self.cost
        other_cost = getattr(other, "cost", None)
        if self_cost is not None and other_cost is not None:
            result.cost = self_cost + other_cost
        elif self_cost is not None:
            result.cost = self_cost
        elif other_cost is not None:
            result.cost = other_cost

        # Merge additional_metrics (sum numeric values, keep latest for others)
        self_am = self.additional_metrics
        other_am = getattr(other, "additional_metrics", None)
        if self_am is not None or other_am is not None:
            result.additional_metrics = _copy_data(self_am) if self_am else {}
            if other_am:
                _merge_numbers(result.additional_metrics, other_am)

        return result

    def __radd__(self, other: Any) -> "RunMetrics":
        if other == 0:
            return self
        return self + other

    def start_timer(self):
        if self.timer is None:
            self.timer = Timer()
        self.timer.start()

    def resume_timer(self, created_at: Optional[int] = None):
        """Start the timer again for a run that continues, so its duration runs from the run's start to its end.

        A run continued in the process that started it keeps its timer. A run read back has no timer, so it counts
        from created_at, which is in whole seconds.
        """
        if self.timer is not None and self.timer.start_time is not None:
            # Running again: the timer measures from the run's start up to now
            self.timer.end_time = None
            self.timer.elapsed_time = None
            return
        self.timer = Timer()
        self.timer.start()
        if created_at is not None and self.timer.start_time is not None:
            self.timer.start_time -= max(time() - created_at, 0)

    def stop_timer(self, set_duration: bool = True):
        if self.timer is not None:
            self.timer.stop()
            if set_duration:
                self.duration = self.timer.elapsed

    def set_time_to_first_token(self):
        if self.timer is not None and self.time_to_first_token is None:
            self.time_to_first_token = self.timer.elapsed


# ---------------------------------------------------------------------------
# Session metrics – aggregated across runs
# ---------------------------------------------------------------------------


@dataclass
class SessionMetrics(BaseMetrics):
    """Session-level aggregated metrics across runs.

    details has the same type as RunMetrics.details: Dict[str, List[ModelMetrics]].
    Tokens in each ModelMetrics entry are summed across all runs.
    """

    # Same type as RunMetrics.details — Dict keyed by model type
    details: Optional[Dict[str, List[ModelMetrics]]] = None

    # Carried from runs
    additional_metrics: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        metrics_dict = _as_data(self)
        if metrics_dict.get("details") is not None:
            valid_model_metrics_fields = {f.name for f in dc_fields(ModelMetrics)}
            details_dict = {}
            for model_type, model_metrics_list in metrics_dict["details"].items():
                details_dict[model_type] = [
                    {
                        k: v
                        for k, v in model_metric.items()
                        if k in valid_model_metrics_fields and v is not None and (not isinstance(v, int) or v != 0)
                    }
                    for model_metric in model_metrics_list
                ]
            metrics_dict["details"] = details_dict
        return {
            k: v
            for k, v in metrics_dict.items()
            if v is not None and (not isinstance(v, int) or v != 0) and (not isinstance(v, (dict, list)) or len(v) > 0)
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SessionMetrics":
        """Create SessionMetrics from a dict, converting details dicts to ModelMetrics objects."""
        valid = {f.name for f in dc_fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}

        if "details" in filtered and filtered["details"] is not None:
            details_raw = filtered["details"]
            if isinstance(details_raw, dict):
                converted: Dict[str, List[ModelMetrics]] = {}
                for model_type, model_metrics_list in details_raw.items():
                    if isinstance(model_metrics_list, list):
                        converted[model_type] = [
                            ModelMetrics.from_dict(
                                model_metric if isinstance(model_metric, dict) else model_metric.to_dict()
                            )
                            for model_metric in model_metrics_list
                        ]
                filtered["details"] = converted if converted else None
            else:
                filtered.pop("details", None)
        if filtered.get("additional_metrics") is not None:
            filtered["additional_metrics"] = _copy_data(filtered["additional_metrics"])

        return cls(**filtered)

    def accumulate_from_run(self, run_metrics: "RunMetrics") -> None:
        """Accumulate run-level RunMetrics into this SessionMetrics."""
        # Accumulate token metrics
        self.input_tokens += run_metrics.input_tokens
        self.output_tokens += run_metrics.output_tokens
        self.total_tokens += run_metrics.total_tokens
        self.audio_input_tokens += run_metrics.audio_input_tokens
        self.audio_output_tokens += run_metrics.audio_output_tokens
        self.audio_total_tokens += run_metrics.audio_total_tokens
        self.cache_read_tokens += run_metrics.cache_read_tokens
        self.cache_write_tokens += run_metrics.cache_write_tokens
        self.reasoning_tokens += run_metrics.reasoning_tokens

        # Accumulate cost
        if run_metrics.cost is not None:
            self.cost = (self.cost or 0) + run_metrics.cost

        # Merge additional_metrics (sum numeric values, keep latest for others)
        if run_metrics.additional_metrics is not None:
            if self.additional_metrics is None:
                self.additional_metrics = {}
            _merge_numbers(self.additional_metrics, run_metrics.additional_metrics)

        # Merge per-model details: Dict[str, List[ModelMetrics]] -> Dict[str, List[ModelMetrics]]
        if run_metrics.details:
            if self.details is None:
                self.details = {}

            for model_type, model_metrics_list in run_metrics.details.items():
                if model_type not in self.details:
                    self.details[model_type] = []
                existing_list = self.details[model_type]

                for model_metrics in model_metrics_list:
                    # Find existing entry by (provider, id)
                    found = False
                    for existing in existing_list:
                        if existing.provider == model_metrics.provider and existing.id == model_metrics.id:
                            existing.accumulate(model_metrics)
                            found = True
                            break
                    if not found:
                        # Create a copy so we don't alias the run-level entry
                        existing_list.append(ModelMetrics.from_dict(model_metrics.to_dict()))

    def __add__(self, other: "SessionMetrics") -> "SessionMetrics":
        """Sum two SessionMetrics objects."""

        # Merge details dicts — aggregate by (model_type, provider, id)
        merged_details: Optional[Dict[str, List[ModelMetrics]]] = None
        other_details = getattr(other, "details", None)
        if self.details or other_details:
            # Build lookup: model_type -> (provider, id) -> ModelMetrics
            lookup: Dict[str, Dict[Tuple[str, str], ModelMetrics]] = {}

            for source_details in (self.details, other_details):
                if source_details:
                    for model_type, model_metrics_list in source_details.items():
                        if model_type not in lookup:
                            lookup[model_type] = {}
                        for mm in model_metrics_list:
                            key = (mm.provider, mm.id)
                            if key in lookup[model_type]:
                                lookup[model_type][key].accumulate(mm)
                            else:
                                lookup[model_type][key] = ModelMetrics.from_dict(mm.to_dict())

            merged_details = {mt: list(entries.values()) for mt, entries in lookup.items()}

        # Sum cost
        cost = None
        other_cost = getattr(other, "cost", None)
        if self.cost is not None and other_cost is not None:
            cost = self.cost + other_cost
        elif self.cost is not None:
            cost = self.cost
        elif other_cost is not None:
            cost = other_cost

        # Merge additional_metrics (sum numeric values, keep latest for others)
        merged_am = None
        other_am = getattr(other, "additional_metrics", None)
        if self.additional_metrics is not None or other_am is not None:
            merged_am = _copy_data(self.additional_metrics) if self.additional_metrics else {}
            if other_am:
                _merge_numbers(merged_am, other_am)

        return SessionMetrics(
            input_tokens=self.input_tokens + getattr(other, "input_tokens", 0),
            output_tokens=self.output_tokens + getattr(other, "output_tokens", 0),
            total_tokens=self.total_tokens + getattr(other, "total_tokens", 0),
            audio_input_tokens=self.audio_input_tokens + getattr(other, "audio_input_tokens", 0),
            audio_output_tokens=self.audio_output_tokens + getattr(other, "audio_output_tokens", 0),
            audio_total_tokens=self.audio_total_tokens + getattr(other, "audio_total_tokens", 0),
            cache_read_tokens=self.cache_read_tokens + getattr(other, "cache_read_tokens", 0),
            cache_write_tokens=self.cache_write_tokens + getattr(other, "cache_write_tokens", 0),
            reasoning_tokens=self.reasoning_tokens + getattr(other, "reasoning_tokens", 0),
            cost=cost,
            details=merged_details,
            additional_metrics=merged_am,
        )

    def __radd__(self, other: Any) -> "SessionMetrics":
        if other == 0:
            return self
        return self + other


# ---------------------------------------------------------------------------
# Accumulation helpers
# ---------------------------------------------------------------------------


def accumulate_model_metrics(
    model_response: "ModelResponse",
    model: "Union[Model, DecisionModel]",
    model_type: "Union[ModelType, str]",
    run_metrics: Optional[RunMetrics] = None,
    message_id: Optional[str] = None,
) -> None:
    """Accumulate metrics from a model response into run_metrics.

    Finds or creates a ModelMetrics entry in details[model_type] by (provider, id).
    Sums tokens into the existing entry if found, otherwise creates a new one.
    Also accumulates top-level token counts and cost, and logs the request in run_metrics.calls,
    identified by message_id, the id of the assistant message it produced, when there is one.
    """
    if run_metrics is None or model_response.response_usage is None:
        return

    usage = model_response.response_usage

    metrics = run_metrics

    if metrics.details is None:
        metrics.details = {}

    # Coerce token values
    input_tokens = usage.input_tokens or 0
    output_tokens = usage.output_tokens or 0
    total_tokens = usage.total_tokens or 0
    audio_input_tokens = usage.audio_input_tokens or 0
    audio_output_tokens = usage.audio_output_tokens or 0
    audio_total_tokens = usage.audio_total_tokens or 0
    cache_read_tokens = usage.cache_read_tokens or 0
    cache_write_tokens = usage.cache_write_tokens or 0
    reasoning_tokens = usage.reasoning_tokens or 0

    model_id = model.id
    model_provider = model.get_provider()

    # Create ModelMetrics entry
    model_metrics = ModelMetrics(
        id=model_id,
        provider=model_provider,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        audio_input_tokens=audio_input_tokens,
        audio_output_tokens=audio_output_tokens,
        audio_total_tokens=audio_total_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
        cost=usage.cost,
        provider_metrics=_copy_data(usage.provider_metrics),
    )

    # Find-and-add by (provider, id), or append new entry
    _model_type_key = model_type.value if isinstance(model_type, ModelType) else model_type
    entries = metrics.details.get(_model_type_key)
    if entries is None:
        metrics.details[_model_type_key] = [model_metrics]
    else:
        for entry in entries:
            if entry.id == model_id and entry.provider == model_provider:
                entry.accumulate(model_metrics)
                break
        else:
            entries.append(model_metrics)

    # Log the request: the calls add up to details by construction
    if metrics.calls is None:
        metrics.calls = []
    metrics.calls.append(
        ModelCall(
            model_type=_model_type_key,
            call_id=message_id or str(uuid4()),
            message_id=message_id,
            id=model_id,
            provider=model_provider,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            audio_input_tokens=audio_input_tokens,
            audio_output_tokens=audio_output_tokens,
            audio_total_tokens=audio_total_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            reasoning_tokens=reasoning_tokens,
            cost=usage.cost,
            provider_metrics=_copy_data(usage.provider_metrics) if usage.provider_metrics else None,
        )
    )

    # Accumulate top-level token counts
    metrics.input_tokens += input_tokens
    metrics.output_tokens += output_tokens
    metrics.total_tokens += total_tokens
    metrics.audio_input_tokens += audio_input_tokens
    metrics.audio_output_tokens += audio_output_tokens
    metrics.audio_total_tokens += audio_total_tokens
    metrics.cache_read_tokens += cache_read_tokens
    metrics.cache_write_tokens += cache_write_tokens
    metrics.reasoning_tokens += reasoning_tokens

    # Accumulate cost
    if usage.cost is not None:
        metrics.cost = (metrics.cost or 0) + usage.cost


def accumulate_tool_loop_metrics(
    messages: "List[Message]",
    model: "Model",
    model_type: "Union[ModelType, str]",
    run_metrics: Optional[RunMetrics] = None,
) -> None:
    """Accumulate every model call of a tool loop, one per assistant message it added, into run_metrics."""
    if run_metrics is None:
        return

    from agno.models.response import ModelResponse

    for message in messages:
        if message.role == "assistant" and message.metrics.total_tokens:
            accumulate_model_metrics(
                ModelResponse(response_usage=message.metrics), model, model_type, run_metrics, message_id=message.id
            )


def accumulate_eval_metrics(
    eval_metrics: Optional[RunMetrics] = None,
    run_metrics: Optional[RunMetrics] = None,
    prefix: str = "eval",
) -> None:
    """Accumulate child agent/eval metrics into run_metrics.

    Merges a child agent's metrics under "{prefix}_model" keys in details.
    """
    if run_metrics is None or eval_metrics is None:
        return

    if run_metrics.details is None:
        run_metrics.details = {}

    # Copy over model details under "{prefix}_<model_type>" keys
    if eval_metrics.details:
        for model_type, model_metrics_list in eval_metrics.details.items():
            prefixed_key = f"{prefix}_{model_type}" if not model_type.startswith(f"{prefix}_") else model_type
            if prefixed_key not in run_metrics.details:
                run_metrics.details[prefixed_key] = []

            # Find-and-add by (provider, id) into the prefixed list
            for mm in model_metrics_list:
                found = False
                for existing in run_metrics.details[prefixed_key]:
                    if existing.provider == mm.provider and existing.id == mm.id:
                        existing.accumulate(mm)
                        found = True
                        break
                if not found:
                    run_metrics.details[prefixed_key].append(ModelMetrics.from_dict(mm.to_dict()))
    if eval_metrics.calls:
        run_metrics.calls = (run_metrics.calls or []) + _copy_calls(eval_metrics.calls, prefix)

    # Accumulate top-level token counts
    run_metrics.input_tokens += eval_metrics.input_tokens
    run_metrics.output_tokens += eval_metrics.output_tokens
    run_metrics.total_tokens += eval_metrics.total_tokens
    run_metrics.audio_input_tokens += eval_metrics.audio_input_tokens
    run_metrics.audio_output_tokens += eval_metrics.audio_output_tokens
    run_metrics.audio_total_tokens += eval_metrics.audio_total_tokens
    run_metrics.cache_read_tokens += eval_metrics.cache_read_tokens
    run_metrics.cache_write_tokens += eval_metrics.cache_write_tokens
    run_metrics.reasoning_tokens += eval_metrics.reasoning_tokens

    # Accumulate cost
    if eval_metrics.cost is not None:
        run_metrics.cost = (run_metrics.cost if run_metrics.cost is not None else 0) + eval_metrics.cost

    # Track eval duration separately
    if prefix == "eval" and eval_metrics.duration is not None:
        if run_metrics.additional_metrics is None:
            run_metrics.additional_metrics = {}
        existing = run_metrics.additional_metrics.get("eval_duration", 0)
        run_metrics.additional_metrics["eval_duration"] = existing + eval_metrics.duration


def merge_background_metrics(
    run_metrics: Optional[RunMetrics],
    background_metrics: "Sequence[Optional[RunMetrics]]",
) -> None:
    """Merge the metrics of a child or background run into run_metrics on the main thread.

    Each background task (memory, learning) accumulates metrics into its
    own isolated RunMetrics collector. After all tasks complete, this function
    merges those collectors into the real run_metrics — avoiding concurrent
    mutation of shared state.
    """
    if run_metrics is None:
        return

    for bg_metrics in background_metrics:
        if bg_metrics is None:
            continue

        metrics = run_metrics

        # Accumulate top-level token counts
        metrics.input_tokens += bg_metrics.input_tokens
        metrics.output_tokens += bg_metrics.output_tokens
        metrics.total_tokens += bg_metrics.total_tokens
        metrics.audio_input_tokens += bg_metrics.audio_input_tokens
        metrics.audio_output_tokens += bg_metrics.audio_output_tokens
        metrics.audio_total_tokens += bg_metrics.audio_total_tokens
        metrics.cache_read_tokens += bg_metrics.cache_read_tokens
        metrics.cache_write_tokens += bg_metrics.cache_write_tokens
        metrics.reasoning_tokens += bg_metrics.reasoning_tokens

        # Accumulate cost
        if bg_metrics.cost is not None:
            metrics.cost = (metrics.cost or 0) + bg_metrics.cost

        # Merge per-model details
        if bg_metrics.details:
            if metrics.details is None:
                metrics.details = {}
            for model_type, model_metrics_list in bg_metrics.details.items():
                if model_type not in metrics.details:
                    metrics.details[model_type] = []
                for mm in model_metrics_list:
                    found = False
                    for existing in metrics.details[model_type]:
                        if existing.provider == mm.provider and existing.id == mm.id:
                            existing.accumulate(mm)
                            found = True
                            break
                    if not found:
                        metrics.details[model_type].append(ModelMetrics.from_dict(mm.to_dict()))
        if bg_metrics.calls:
            metrics.calls = (metrics.calls or []) + _copy_calls(bg_metrics.calls)

        # Merge additional_metrics (sum numeric values, keep latest for others)
        if bg_metrics.additional_metrics:
            if metrics.additional_metrics is None:
                metrics.additional_metrics = {}
            _merge_numbers(metrics.additional_metrics, bg_metrics.additional_metrics)
