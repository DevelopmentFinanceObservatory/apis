"""The exit status of `age-operations` and `recover` when a step fails
(`dfo_apis.maintenance.upkeep`), with every store and client replaced."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from dfo_apis.maintenance import upkeep


def _lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _raise(*_: object, **__: object) -> int:
    raise RuntimeError("the step lost its connection")


@pytest.mark.parametrize(
    ("failing", "event"),
    [
        (None, None),
        ("run_v2_retention", None),
        ("delete_expired_memos", "datasets_memo_cleanup_failed"),
        ("delete_aged_daily_counts", "datasets_daily_count_cleanup_failed"),
    ],
    ids=["clean", "v2-retention", "memo-cleanup", "daily-count-cleanup"],
)
def test_age_operations_exits_1_when_any_step_fails(monkeypatch, capsys, failing, event):
    monkeypatch.delenv("PRESENTATION_STORE_RUNTIME_DB_USER", raising=False)
    monkeypatch.setattr(
        upkeep, "OperationAgeingSettings", lambda: SimpleNamespace(operation_deadline_seconds=60)
    )
    monkeypatch.setattr(upkeep, "shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: object())
    monkeypatch.setattr(upkeep, "run_age_operations", lambda **_: 0)
    monkeypatch.setattr(upkeep, "delete_expired_memos", lambda store: 0)
    monkeypatch.setattr(upkeep, "delete_aged_daily_counts", lambda *, store: 0)
    monkeypatch.setattr(upkeep, "run_v2_retention", lambda *, store: 0)
    if failing == "run_v2_retention":
        monkeypatch.setattr(upkeep, "run_v2_retention", lambda *, store: 1)
    elif failing is not None:
        monkeypatch.setattr(upkeep, failing, _raise)

    assert upkeep.age_operations() == (0 if failing is None else 1)

    events = [line["event"] for line in _lines(capsys)]
    if event is not None:
        assert event in events


class _Artifacts:
    def named_copies(self, *, source: object, target: object) -> None:
        return None

    def named_objects(self, tier: object) -> None:
        return None


def test_recover_counts_a_failed_component_mapping_and_still_reports(monkeypatch, capsys):
    """The legacy component mapping raises: the run writes its failure line, then its counts
    line and its takedown checks, and counts the failure."""
    monkeypatch.setattr(upkeep, "LiveArtifactStore", _Artifacts)
    monkeypatch.setattr(
        upkeep,
        "recover_keeps",
        lambda store, copies: SimpleNamespace(finished=0, expired=0, failed=0),
    )
    monkeypatch.setattr(
        upkeep,
        "recover_jobs",
        lambda **_: SimpleNamespace(
            dispatched=0,
            failed=0,
            undispatched=0,
            retried=0,
            inserted=0,
            skipped=0,
            lookups=0,
            failed_lookups=0,
            denied_lookups=0,
            timed_out_lookups=0,
            unasked=0,
            failed_listings=(),
            cut_short=False,
            lookups_denied=False,
            lookups_unavailable=False,
            denied_queues=(),
        ),
    )
    monkeypatch.setattr(upkeep, "live_slot_pass_enabled", lambda: False)
    monkeypatch.setattr(upkeep, "_repair_component_writes", lambda store: upkeep.Recovery())
    monkeypatch.setattr(upkeep, "mapping_enabled", lambda: True)
    monkeypatch.setattr(upkeep, "_map_legacy_period", _raise)
    monkeypatch.setattr(
        upkeep,
        "reconcile_withdrawn",
        lambda *_, **__: SimpleNamespace(late=[], failed=[], purged=[], unpurged=[], found=[]),
    )
    revocation_checks: list[object] = []
    monkeypatch.setattr(
        upkeep, "unwithdrawn_revocations", lambda store: revocation_checks.append(store) or []
    )

    failures = upkeep.run_recover(store=object(), artifact_store=_Artifacts(), task_client=None)

    assert failures == 1
    lines = _lines(capsys)
    assert [line["event"] for line in lines] == [
        "datasets_component_mapping_failed",
        "datasets_recovered",
    ]
    assert lines[1]["failed_legacy_mapping"] == 1
    assert len(revocation_checks) == 1
