"""Metrics objects never share mutable state: a dict taken from another metrics object (or from the
dict it was loaded from) is copied, so summing into one object later never changes the other."""

import threading

from agno.metrics import (
    MessageMetrics,
    ModelCall,
    ModelMetrics,
    ModelType,
    RunMetrics,
    SessionMetrics,
    StreamedUsage,
    accumulate_model_metrics,
    merge_background_metrics,
)
from agno.models.response import ModelResponse


class _Model:
    id = "m"

    def get_provider(self) -> str:
        return "p"


def _usage(searches: int) -> MessageMetrics:
    return MessageMetrics(
        input_tokens=10, output_tokens=5, total_tokens=15, provider_metrics={"searches": searches, "nested": {"a": 1}}
    )


def test_each_call_and_the_details_entry_keep_their_own_counts():
    metrics = RunMetrics()
    usages = [_usage(3), _usage(2), _usage(4)]
    for usage in usages:
        accumulate_model_metrics(ModelResponse(response_usage=usage), _Model(), ModelType.MODEL, metrics)
    assert [u.provider_metrics["searches"] for u in usages] == [3, 2, 4]  # type: ignore[index]
    assert [c.provider_metrics["searches"] for c in metrics.calls] == [3, 2, 4]  # type: ignore[index,union-attr]
    assert metrics.details["model"][0].provider_metrics["searches"] == 9  # type: ignore[index]
    metrics.details["model"][0].provider_metrics["nested"]["a"] = 99  # type: ignore[index]
    assert usages[0].provider_metrics["nested"] == {"a": 1}  # type: ignore[index]
    assert metrics.calls[0].provider_metrics["nested"] == {"a": 1}  # type: ignore[index]
    usages[0].provider_metrics["searches"] = 100  # type: ignore[index]
    usages[0].provider_metrics["nested"]["a"] = 100  # type: ignore[index]
    assert metrics.calls[0].provider_metrics == {"searches": 3, "nested": {"a": 1}}  # type: ignore[union-attr]


def test_a_streamed_increment_shares_nothing_with_the_report():
    so_far = MessageMetrics(input_tokens=5, provider_metrics={"searches": 2, "nested": {"a": 1}})
    increment = StreamedUsage().increment(so_far)
    increment.provider_metrics["nested"]["a"] = 99  # type: ignore[index]
    assert so_far.provider_metrics == {"searches": 2, "nested": {"a": 1}}


def test_accumulate_copies_what_it_takes():
    target = ModelMetrics(provider_metrics={})
    source = ModelMetrics(provider_metrics={"nested": {"a": 1}})
    target.accumulate(source)
    target.provider_metrics["nested"]["a"] = 2  # type: ignore[index]
    assert source.provider_metrics == {"nested": {"a": 1}}


def test_message_sum_shares_nothing_with_its_operands():
    first, second = _usage(3), _usage(2)
    total = first + second
    assert total.provider_metrics["searches"] == 5  # type: ignore[index]
    total.provider_metrics["searches"] = 0  # type: ignore[index]
    total.provider_metrics["nested"]["a"] = 99  # type: ignore[index]
    assert first.provider_metrics == {"searches": 3, "nested": {"a": 1}}
    assert second.provider_metrics == {"searches": 2, "nested": {"a": 1}}


def test_run_and_session_sums_share_no_additional_metrics():
    first = RunMetrics(additional_metrics={"n": 1, "nested": {"a": 1}})
    second = RunMetrics(additional_metrics={"n": 2, "nested": {"a": 2}})
    total = first + second
    total.additional_metrics["nested"]["a"] = 99  # type: ignore[index]
    total.additional_metrics["n"] = 0  # type: ignore[index]
    assert first.additional_metrics == {"n": 1, "nested": {"a": 1}}
    assert second.additional_metrics == {"n": 2, "nested": {"a": 2}}

    session = SessionMetrics()
    session.accumulate_from_run(first)
    session.additional_metrics["nested"]["a"] = 99  # type: ignore[index]
    assert first.additional_metrics == {"n": 1, "nested": {"a": 1}}

    left = SessionMetrics(additional_metrics={"nested": {"a": 1}})
    right = SessionMetrics(additional_metrics={"other": {"b": 1}})
    summed = left + right
    summed.additional_metrics["nested"]["a"] = 99  # type: ignore[index]
    summed.additional_metrics["other"]["b"] = 99  # type: ignore[index]
    assert left.additional_metrics == {"nested": {"a": 1}}
    assert right.additional_metrics == {"other": {"b": 1}}


def test_a_background_merge_copies_what_it_takes():
    metrics = RunMetrics()
    background = RunMetrics(additional_metrics={"nested": {"a": 1}})
    merge_background_metrics(metrics, [background])
    metrics.additional_metrics["nested"]["a"] = 99  # type: ignore[index]
    assert background.additional_metrics == {"nested": {"a": 1}}


def test_loading_from_a_dict_shares_nothing_with_it():
    data = {"input_tokens": 1, "provider_metrics": {"nested": {"a": 1}}}
    for cls in (ModelMetrics, ModelCall, MessageMetrics):
        loaded = cls.from_dict(data)  # type: ignore[attr-defined]
        loaded.provider_metrics["nested"]["a"] = 99
        assert data["provider_metrics"] == {"nested": {"a": 1}}

    run_data = {
        "additional_metrics": {"nested": {"a": 1}},
        "details": {"model": [ModelMetrics(provider_metrics={"n": 1})]},
    }
    run = RunMetrics.from_dict(run_data)
    run.additional_metrics["nested"]["a"] = 99  # type: ignore[index]
    run.details["model"][0].provider_metrics["n"] = 99  # type: ignore[index]
    assert run_data["additional_metrics"] == {"nested": {"a": 1}}
    assert run_data["details"]["model"][0].provider_metrics == {"n": 1}  # type: ignore[index]

    session = SessionMetrics.from_dict(run_data)
    session.additional_metrics["nested"]["a"] = 99  # type: ignore[index]
    session.details["model"][0].provider_metrics["n"] = 99  # type: ignore[index]
    assert run_data["additional_metrics"] == {"nested": {"a": 1}}
    assert run_data["details"]["model"][0].provider_metrics == {"n": 1}  # type: ignore[index]


def test_a_value_that_cannot_be_copied_merges_and_round_trips():
    # Metrics values are data: containers are copied, any other value is kept as it is
    lock = threading.Lock()
    first = RunMetrics(additional_metrics={"guard": lock, "nested": {"a": 1}})
    second = RunMetrics(additional_metrics={"guard": lock, "n": 1})
    total = first + second
    assert total.additional_metrics["guard"] is lock  # type: ignore[index]
    total.additional_metrics["nested"]["a"] = 99  # type: ignore[index]
    assert first.additional_metrics["nested"] == {"a": 1}  # type: ignore[index]

    session = SessionMetrics()
    session.accumulate_from_run(first)
    merged = session + SessionMetrics(additional_metrics={"guard": lock})
    assert merged.additional_metrics["guard"] is lock  # type: ignore[index]

    background = RunMetrics()
    merge_background_metrics(background, [first])
    assert background.additional_metrics["guard"] is lock  # type: ignore[index]

    loaded = RunMetrics.from_dict(first.to_dict())
    assert loaded.additional_metrics["guard"] is lock  # type: ignore[index]
    loaded.additional_metrics["nested"]["a"] = 99  # type: ignore[index]
    assert first.additional_metrics["nested"] == {"a": 1}  # type: ignore[index]
    assert SessionMetrics.from_dict(session.to_dict()).additional_metrics["guard"] is lock  # type: ignore[index]

    usage = MessageMetrics(provider_metrics={"guard": lock, "nested": {"a": 1}})
    copied = MessageMetrics.from_dict((usage + MessageMetrics()).to_dict())
    assert copied.provider_metrics["guard"] is lock  # type: ignore[index]
    copied.provider_metrics["nested"]["a"] = 99  # type: ignore[index]
    assert usage.provider_metrics["nested"] == {"a": 1}  # type: ignore[index]
    metrics = RunMetrics()
    accumulate_model_metrics(ModelResponse(response_usage=usage), _Model(), ModelType.MODEL, metrics)
    call = metrics.calls[0].copy()  # type: ignore[index]
    assert call.provider_metrics["guard"] is lock  # type: ignore[index]
