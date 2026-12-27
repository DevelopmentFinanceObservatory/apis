from threading import Event
from time import monotonic

import pytest

from dfo_apis.search.runtime.degraded_reads import note_lost_read, recording_degraded_reads
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.datacommons.graph.read_policy import ReadPolicy
from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics


def test_graph_hedges_once_with_same_absolute_deadline():
    policy = ReadPolicy(bound_reads=True, hedge_p90_ms={"/v2/node": 5})
    calls = []
    release = Event()

    def read(end):
        calls.append(end)
        if len(calls) == 1:
            release.wait(1)
            return "slow"
        return "fast"

    metrics = RequestMetrics()
    token = current_metrics.set(metrics)
    try:
        assert policy.run("/v2/node", None, read, GraphDeadlineExceededError) == "fast"
    finally:
        release.set()
        current_metrics.reset(token)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert metrics.reads[0]["hedged"] and not metrics.reads[0]["cut"]


def test_graph_budget_marks_cut_without_overriding_shorter_caller_deadline():
    policy = ReadPolicy(bound_reads=True)

    def timeout(end):
        assert 0 < end - monotonic() <= 2.5
        raise GraphDeadlineExceededError()

    with recording_degraded_reads() as lost:
        with pytest.raises(GraphDeadlineExceededError) as caught:
            policy.run("/v2/node", None, timeout, GraphDeadlineExceededError)
        note_lost_read("node", caught.value)
        assert lost.cut == ["node"] and not lost.reads
        with pytest.raises(GraphDeadlineExceededError) as short:
            policy.run("/v2/node", monotonic() + 1, timeout, GraphDeadlineExceededError)
        assert not short.value.read_budget_exhausted


def test_graph_default_keeps_calling_thread_and_deadline():
    policy = ReadPolicy()
    assert policy.run("/v2/node", None, lambda end: end, GraphDeadlineExceededError) is None
