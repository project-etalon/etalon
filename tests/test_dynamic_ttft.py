import json

import pytest

from etalon.config.config import DeadlineConfig, MetricsConfig, PrefillProfilerConfig
from etalon.metrics.metric_store import MetricStore
from etalon.metrics.request_metrics import RequestMetrics


def make_store(predictions=None):
    profiler = PrefillProfilerConfig(use_predictions_for_ttft=predictions is not None)
    profiler.predictions = predictions
    return MetricStore(
        timeout=10,
        max_requests=2,
        deadline_config=DeadlineConfig(
            ttft_deadline=0.1, ttft_slack=0.025, tbt_deadline=0.05
        ),
        metrics_config=MetricsConfig(),
        prefill_profiler_config=profiler,
    )


def record(store, times, prompt_tokens=8):
    store.register_launched_request()
    store.add_request_metrics(
        RequestMetrics(
            request_dispatched_at=0,
            inter_token_times=times,
            num_prompt_tokens=prompt_tokens,
            num_output_tokens=len(times),
        )
    )


@pytest.mark.parametrize("output_tokens", [1, 3])
def test_output_length_cannot_relax_first_token_deadline(output_tokens):
    store = make_store({8: 0.1, 9: 0.3, 11: 0.4})
    record(store, [0.15] + [0.01] * (output_tokens - 1))
    expected = 1 / output_tokens
    assert store.request_level_metrics.deadline_miss_rate == [expected]
    assert store.summaries["deadline_miss_rate"].last_data == expected
    assert store.get_aggregated_summary()["Deadline Miss Rate"] == expected


def test_dynamic_deadline_includes_slack_in_summary_and_request_metrics():
    store = make_store({8: 0.1, 9: 0.1})
    record(store, [0.12])
    assert store.request_level_metrics.deadline_miss_rate == [0]
    assert store.summaries["deadline_miss_rate"].last_data == 0
    assert store.service_level_missed_deadlines == 0


def test_prediction_table_only_needs_prompt_length():
    store = make_store({8: 0.1})
    record(store, [0.12, 0.01])
    assert store.request_level_metrics.deadline_miss_rate == [0]
    assert store.summaries["min_tbt_deadline_to_meet"].last_data == (
        store.request_level_metrics.min_tbt_deadline_to_meet[0]
    )


def test_static_deadline_ignores_slack_and_weights_by_deadline_count():
    store = make_store()
    record(store, [0.12])
    record(store, [0.09, 0.01, 0.01])
    assert store.request_level_metrics.deadline_miss_rate == [1, 0]
    assert store.get_aggregated_summary()["Deadline Miss Rate"] == 0.25


def test_saved_metrics_follow_each_prompt_deadline(tmp_path):
    store = make_store({8: 0.1, 16: 0.2})
    record(store, [0.15], prompt_tokens=8)
    record(store, [0.15, 0.01, 0.01], prompt_tokens=16)
    store.request_level_metrics.save(tmp_path)
    metrics = json.loads((tmp_path / "request_level_metrics.json").read_text())
    assert metrics["deadline_miss_rate"] == [1, 0]
    assert store.summaries["deadline_miss_rate"].last_data == 0
    assert store.get_aggregated_summary()["Deadline Miss Rate"] == 0.25
