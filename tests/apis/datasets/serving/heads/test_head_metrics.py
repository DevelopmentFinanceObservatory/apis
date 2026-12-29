from dfo_data_tools.platform.telemetry.request_metrics import RequestMetrics, current_metrics
from tests.apis.datasets.serving.heads.test_head_freshness import _MAX_AGE_PAST, _Rig


def test_rematerialising_the_same_head_does_not_restart_the_cohort(version_store):
    rig = _Rig(version_store, dated=True)
    first, _ = rig.serve()
    rig.clock.at += _MAX_AGE_PAST
    metrics = RequestMetrics()
    token = current_metrics.set(metrics)
    try:
        again, _ = rig.serve()
    finally:
        current_metrics.reset(token)
    assert again.trace["served_from"] == "materialise"
    assert first.content_version == again.content_version
    assert "built_version" not in metrics.fields


def test_losing_the_head_race_does_not_count_a_build(version_store, monkeypatch):
    rig = _Rig(version_store, dated=True)
    metrics = RequestMetrics()
    token = current_metrics.set(metrics)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(type(rig.deps.head_store), "advance_head", lambda *args, **kwargs: None)
            rig.serve()
        assert "built_version" not in metrics.fields
        # A retry can win the head with an already recorded version.
        rig.serve()
    finally:
        current_metrics.reset(token)
    assert "built_version" not in metrics.fields
