"""The refresh a refill queues for each derived frame computed from the version it refilled
(`operations.derived_facts_refresh`), over `LiveRootSource` and the real doors and stores:
`test_analysis_stored_roots`'s fixture, a cut root whose frame-layout file's facts a render
deferred."""

from __future__ import annotations

import dataclasses
import json
import logging
from typing import Any

import pytest

import datasets_api.analysis_roots as analysis_roots
import datasets_api.operations.derived_facts_refresh as refresh
from datasets_api.analysis import AnalysisPending, RootExpired, derived_facts_stamp
from datasets_api.current import DefinitionDeps
from datasets_api.doors.mint_errors import MintBackpressure
from datasets_api.manifest_models import deferred_move_facts
from datasets_api.move_facts import facts_stamp
from datasets_api.operation_store import Operation
from datasets_api.operations.move_facts_refill import (
    RefillOutcome,
    RefillTarget,
    refill_move_facts,
)
from datasets_api.operations.worker import OperationTransientFailure, run_operation
from datasets_api.recipe_store import FROZEN_MARK, LiveRecipeStore
from datasets_api.version_store import LiveVersionRecordWriter

from .test_analysis_cut_sums import _code_index
from .test_analysis_stored_roots import (
    _derived,
    _evaluations,
    _pair_link,
    _post,
    _Rig,
    _root_link,
    _states_one_record,
    _store_link,
)

_LOGGER = "datasets_api.operations.derived_facts_refresh"


def _captured(monkeypatch: pytest.MonkeyPatch) -> list[DefinitionDeps]:
    """The retrieval deps of every `LiveRootSource` a request builds from here on."""
    seen: list[DefinitionDeps] = []
    init = analysis_roots.LiveRootSource.__init__

    def capturing(self: Any, *, deps: DefinitionDeps, **kwargs: Any) -> None:
        seen.append(deps)
        init(self, deps=deps, **kwargs)

    monkeypatch.setattr(analysis_roots.LiveRootSource, "__init__", capturing)
    return seen


def _deferred_root(rig: _Rig) -> dict[str, Any]:
    """Store a deferred read of the cut file's facts on its link, as a render that skipped them
    does, and return the link as it was."""
    root = _root_link(rig)
    _store_link(
        rig,
        root,
        deferred_move_facts(
            artifact_digest=root["artifact_digest"],
            stamp=facts_stamp(_code_index()),
            attempts=0,
            graph=False,
        ),
    )
    return root


def _refresh_rows(rig: _Rig) -> list[dict[str, Any]]:
    """The request identity of each refresh operation on record."""
    with rig.store.transaction() as tx:
        rows = tx.fetch_all("SELECT request_identity FROM datasets.operation", ())
    return [
        dict(row["request_identity"])
        for row in rows
        if refresh.REFRESH_MARKER in row["request_identity"]
    ]


def _slots(rig: _Rig) -> list[Operation]:
    """Each refresh operation on record, by its slot."""
    with rig.store.transaction() as tx:
        rows = tx.fetch_all("SELECT id, request_identity FROM datasets.operation", ())
    found = {
        row["request_identity"]["refresh_slot"]: rig.operations.get(row["id"])
        for row in rows
        if refresh.REFRESH_MARKER in row["request_identity"]
    }
    return [operation for _slot, operation in sorted(found.items()) if operation is not None]


def _claimed(rig: _Rig, operation: Operation, *, final: bool = False) -> Operation:
    claimed = rig.operations.claim(
        operation.id,
        submission_count=operation.submission_count,
        lease_seconds=60,
        final_delivery=final,
    )
    assert claimed is not None
    return claimed


def _refill(rig: _Rig, deps: DefinitionDeps, root: dict[str, Any]) -> RefillOutcome:
    return refill_move_facts(
        subject_id=rig.spec_id,
        content_version=rig.cut,
        target=RefillTarget(
            rendering_key=root["rendering_key"],
            artifact_digest=root["artifact_digest"],
            stamp=facts_stamp(deps.code_index),
        ),
        deps=deps,
        final=False,
    )


def _deferred_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_Rig, DefinitionDeps, dict[str, Any], dict[str, Any]]:
    """A rig whose pair was computed while its root's facts were deferred, the worker's deps,
    the root's link as it was, and the pair's member."""
    rig = _Rig(monkeypatch)
    seen = _captured(monkeypatch)
    root = _deferred_root(rig)
    first = _post(rig)
    assert _states_one_record(rig, first)["dimensionless"] is None
    deps = dataclasses.replace(seen[-1], recipe_reader=LiveRecipeStore(store=rig.store))
    return rig, deps, root, first.json()["ref"]["members"][0]


def _outcomes(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage().split()[1]
        for record in caplog.records
        if record.name == _LOGGER and record.getMessage().startswith("datasets_derived_facts")
    ]


def test_a_refill_refreshes_each_derived_frame_computed_from_its_version(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A pair computed while its root's facts were deferred records them unknown. The refill
    that reads the root's facts queues one refresh of the pair; until it runs the GET states the
    record as it was. The refresh computes the pair again, so the GET states the facts a repeat
    states, and the repeat, finding the record standing, computes nothing."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig = _Rig(monkeypatch)
    seen = _captured(monkeypatch)
    root = _deferred_root(rig)
    first = _post(rig)
    stale = _states_one_record(rig, first)
    assert stale is not None and stale["dimensionless"] is None
    member = first.json()["ref"]["members"][0]
    pair = {"subject_id": member["spec"]["spec_id"], "content_version": member["content_version"]}
    deps = dataclasses.replace(seen[-1], recipe_reader=LiveRecipeStore(store=rig.store))
    stamp = derived_facts_stamp(deps.code_index)

    refilled = refill_move_facts(
        subject_id=rig.spec_id,
        content_version=rig.cut,
        target=RefillTarget(
            rendering_key=root["rendering_key"],
            artifact_digest=root["artifact_digest"],
            stamp=facts_stamp(deps.code_index),
        ),
        deps=deps,
        final=False,
    )

    assert refilled is RefillOutcome.STORED
    assert _root_link(rig)["move_facts"]["facts"]["dimensionless"] is False
    assert _refresh_rows(rig) == [refresh.refresh_identity(**pair, stamp=stamp)]
    assert _outcomes(caplog) == ["outcome=queued"]
    assert _derived(rig, member).json()["move_facts"] == stale

    outcome = refresh.refresh_derived_facts(**pair, stamp=stamp, deps=deps)

    assert outcome is refresh.RefreshOutcome.REFRESHED
    assert _outcomes(caplog)[-1] == "outcome=refreshed"
    fresh = _derived(rig, member).json()["move_facts"]
    assert fresh["dimensionless"] is False
    evaluations = _evaluations(monkeypatch)
    assert _states_one_record(rig, _post(rig)) == fresh
    assert evaluations == []


def test_the_refresh_queue_dedupes_by_pair_and_stops_at_its_cap(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A pair already queued shares its live row, logged `live`; a pair past the cap is left,
    logged `over_cap`, and queues nothing."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig = _Rig(monkeypatch)
    seen = _captured(monkeypatch)
    assert _post(rig).status_code == 200
    deps = seen[-1]

    refresh.queue_derived_refreshes(deps, spec_id=rig.spec_id, content_version=rig.cut)
    refresh.queue_derived_refreshes(deps, spec_id=rig.spec_id, content_version=rig.cut)
    monkeypatch.setattr(refresh, "REFRESH_MAX_PAIRS", 0)
    with rig.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.operation", ())
    refresh.queue_derived_refreshes(deps, spec_id=rig.spec_id, content_version=rig.cut)

    assert _outcomes(caplog) == ["outcome=queued", "outcome=live", "outcome=over_cap"]
    assert _refresh_rows(rig) == []


def test_a_refresh_of_a_frame_no_run_computed_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pair holding no recipe, as one a client published, computes nothing and its link is
    left as it is."""
    rig = _Rig(monkeypatch)
    seen = _captured(monkeypatch)
    first = _post(rig)
    member = first.json()["ref"]["members"][0]
    with rig.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.frame_recipe", ())
    link = _pair_link(rig, member)
    deps = dataclasses.replace(seen[-1], recipe_reader=LiveRecipeStore(store=rig.store))

    outcome = refresh.refresh_derived_facts(
        subject_id=member["spec"]["spec_id"],
        content_version=member["content_version"],
        stamp=derived_facts_stamp(deps.code_index),
        deps=deps,
    )

    assert outcome is refresh.RefreshOutcome.NO_RECIPE
    assert _pair_link(rig, member) == link


def test_a_read_landing_while_the_refresh_runs_queues_one_that_runs_after_it(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The root gains its facts while the pair's refresh computes from the deferred read. The
    refill finds that slot running and queues the other, which waits while the first runs;
    another read finds it pending and queues nothing. The first writes the record it computed,
    unknown, and the second, run after it, writes the facts the root carries, so the record
    ends stating them."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig, deps, root, member = _deferred_pair(monkeypatch)
    refresh.queue_derived_refreshes(deps, spec_id=rig.spec_id, content_version=rig.cut)
    (first,) = _slots(rig)
    running = _claimed(rig, first)
    compute = refresh.compute_analysis
    waited: list[type[BaseException]] = []

    def computed_then_refilled(*args: Any, **kwargs: Any) -> Any:
        result = compute(*args, **kwargs)
        assert _refill(rig, deps, root) is RefillOutcome.STORED
        refresh.queue_derived_refreshes(deps, spec_id=rig.spec_id, content_version=rig.cut)
        _, follow_up = _slots(rig)
        assert follow_up.state == "pending"
        with pytest.raises(OperationTransientFailure) as raised:
            run_operation(
                operation=_claimed(rig, follow_up), deps=deps, operation_store=rig.operations
            )
        waited.append(raised.type)
        return result

    monkeypatch.setattr(refresh, "compute_analysis", computed_then_refilled)
    run_operation(operation=running, deps=deps, operation_store=rig.operations)
    monkeypatch.setattr(refresh, "compute_analysis", compute)

    assert waited == [OperationTransientFailure]
    done, follow_up = _slots(rig)
    assert (done.state, follow_up.state) == ("done", "pending")
    assert _derived(rig, member).json()["move_facts"]["dimensionless"] is None
    assert [line for line in _outcomes(caplog) if line != "outcome=refreshed"] == [
        "outcome=queued",
        "outcome=queued",
        "outcome=live",
    ]

    run_operation(operation=_claimed(rig, follow_up), deps=deps, operation_store=rig.operations)

    assert _slots(rig)[1].state == "done"
    assert _derived(rig, member).json()["move_facts"]["dimensionless"] is False


@pytest.mark.parametrize(
    ("raised", "final", "state", "outcome"),
    [
        (AnalysisPending(operations=(), retry_after_s=1.0), False, "pending", "transient"),
        (MintBackpressure(), False, "pending", "transient"),
        (AnalysisPending(operations=(), retry_after_s=1.0), True, "failed", "transient"),
        (
            RootExpired(spec_id="spec_x", content_version="cv_x", reason="it aged out"),
            False,
            "done",
            "unreadable",
        ),
    ],
)
def test_a_refresh_hands_back_a_failure_a_later_delivery_may_clear(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    raised: Exception,
    final: bool,
    state: str,
    outcome: str,
) -> None:
    """A root still building or a full ledger hands the row back before its last delivery and
    fails it retryable on that delivery; a root whose stored frame aged out completes it,
    since no delivery stores the frame again."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig, deps, _root, _member = _deferred_pair(monkeypatch)
    refresh.queue_derived_refreshes(deps, spec_id=rig.spec_id, content_version=rig.cut)
    (queued,) = _slots(rig)

    def failing(*_args: Any, **_kwargs: Any) -> Any:
        raise raised

    monkeypatch.setattr(refresh, "compute_analysis", failing)
    running = _claimed(rig, queued, final=final)
    if state == "pending":
        with pytest.raises(OperationTransientFailure):
            run_operation(operation=running, deps=deps, operation_store=rig.operations)
    else:
        run_operation(
            operation=running,
            deps=deps,
            operation_store=rig.operations,
            is_final_attempt=final,
        )

    (after,) = _slots(rig)
    assert after.state == state
    if state == "failed":
        assert after.retryable is True
    assert _outcomes(caplog)[-1] == f"outcome={outcome}"


def test_a_refresh_of_a_recipe_a_storing_run_refuses_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recipe the owner accepted as frozen is one no run that stores its answer expands, so
    its refresh computes nothing and the pair's link is left as it is."""
    rig, deps, _root, member = _deferred_pair(monkeypatch)
    with rig.store.transaction() as tx:
        row = tx.fetch_one("SELECT subject_id, recipe FROM datasets.frame_recipe", ())
        assert row is not None
        recipe = row["recipe"] if isinstance(row["recipe"], dict) else json.loads(row["recipe"])
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
            ({**recipe, FROZEN_MARK: "accepted"}, row["subject_id"]),
        )
    link = _pair_link(rig, member)

    outcome = refresh.refresh_derived_facts(
        subject_id=member["spec"]["spec_id"],
        content_version=member["content_version"],
        stamp=derived_facts_stamp(deps.code_index),
        deps=deps,
    )

    assert outcome is refresh.RefreshOutcome.GATED
    assert _pair_link(rig, member) == link


def test_a_record_read_earlier_never_replaces_one_read_later(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Two runs of the pair write in the reverse order of their reads: the first reads the
    root's deferred facts, the root gains them, and the second reads and writes them before the
    first writes. The first run's write finds a record whose run read every root fact it read,
    leaves it, and logs `superseded`, so the record states the facts the root carries."""
    caplog.set_level(logging.INFO, logger="datasets_api.version_store")
    rig, deps, root, member = _deferred_pair(monkeypatch)
    pair = {"subject_id": member["spec"]["spec_id"], "content_version": member["content_version"]}
    stamp = derived_facts_stamp(deps.code_index)
    compute = refresh.compute_analysis
    later: list[refresh.RefreshOutcome] = []

    def computed_then_overtaken(*args: Any, **kwargs: Any) -> Any:
        result = compute(*args, **kwargs)
        if not later:
            monkeypatch.setattr(refresh, "compute_analysis", compute)
            assert _refill(rig, deps, root) is RefillOutcome.STORED
            later.append(refresh.refresh_derived_facts(**pair, stamp=stamp, deps=deps))
            assert _derived(rig, member).json()["move_facts"]["dimensionless"] is False
        return result

    monkeypatch.setattr(refresh, "compute_analysis", computed_then_overtaken)

    refresh.refresh_derived_facts(**pair, stamp=stamp, deps=deps)

    assert later == [refresh.RefreshOutcome.REFRESHED]
    assert _derived(rig, member).json()["move_facts"]["dimensionless"] is False
    assert [
        record.getMessage().split()[1]
        for record in caplog.records
        if record.getMessage().startswith("datasets_derived_facts_record")
    ] == ["outcome=superseded"]


def test_the_record_of_the_run_that_read_newer_facts_wins_whichever_run_began_first(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The first run to begin waits while a second begins, reads the root's deferred facts and
    holds its write. The root gains its facts, and the first run reads them and writes. The
    second run's write, last to land, finds a record read from newer facts and leaves it."""
    caplog.set_level(logging.INFO, logger="datasets_api.version_store")
    rig, deps, root, member = _deferred_pair(monkeypatch)
    pair = {"subject_id": member["spec"]["spec_id"], "content_version": member["content_version"]}
    stamp = derived_facts_stamp(deps.code_index)
    write = LiveVersionRecordWriter.store_derived_facts
    held: list[dict[str, Any]] = []

    def holding_the_first_write(self: LiveVersionRecordWriter, **kwargs: Any) -> Any:
        if not held:
            held.append(kwargs)
            return None
        return write(self, **kwargs)

    compute = refresh.compute_analysis

    def overtaken_before_reading(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(refresh, "compute_analysis", compute)
        assert refresh.refresh_derived_facts(**pair, stamp=stamp, deps=deps) is (
            refresh.RefreshOutcome.REFRESHED
        )
        assert _refill(rig, deps, root) is RefillOutcome.STORED
        return compute(*args, **kwargs)

    monkeypatch.setattr(LiveVersionRecordWriter, "store_derived_facts", holding_the_first_write)
    monkeypatch.setattr(refresh, "compute_analysis", overtaken_before_reading)

    refresh.refresh_derived_facts(**pair, stamp=stamp, deps=deps)

    (late,) = held
    assert late["move_facts"]["facts"]["dimensionless"] is None
    newer = _derived(rig, member).json()["move_facts"]
    assert newer["dimensionless"] is False
    stored = write(deps.version_writer, **late)
    assert stored is not None and stored["facts"] == newer
    assert _derived(rig, member).json()["move_facts"] == newer
    assert [
        record.getMessage().split()[1]
        for record in caplog.records
        if record.getMessage().startswith("datasets_derived_facts_record")
    ] == ["outcome=superseded"]
