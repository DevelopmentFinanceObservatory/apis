"""The worker's reconcile of derived frames' move facts records with their roots' links
(`operations.derived_facts_reconcile`), over `LiveRootSource` and the real doors and stores:
`test_analysis_stored_roots`'s fixture, a cut root whose frame-layout file's facts a render
deferred."""

from __future__ import annotations

import contextvars
import dataclasses
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

import datasets_api.analysis_roots as analysis_roots
import datasets_api.operations.derived_facts_reconcile as reconcile
from datasets_api.analysis import (
    AnalysisPending,
    HeadsUnsettled,
    RootExpired,
    derived_facts_stamp,
)
from datasets_api.current import DefinitionDeps
from datasets_api.doors.mint_errors import MintBackpressure
from datasets_api.manifest_models import ROOTS_HELD, deferred_move_facts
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

_LOGGER = "datasets_api.operations.derived_facts_reconcile"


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


def _operations(rig: _Rig, marker: str) -> list[Operation]:
    """Each reconcile operation of `marker` on record."""
    with rig.store.transaction() as tx:
        rows = tx.fetch_all("SELECT id, request_identity FROM datasets.operation", ())
    found = [rig.operations.get(row["id"]) for row in rows if marker in row["request_identity"]]
    return [operation for operation in found if operation is not None]


def _readers(rig: _Rig) -> list[Operation]:
    """The reconcile of the cut root version's readers, when one is on record."""
    return [
        operation
        for operation in _operations(rig, reconcile.READERS_MARKER)
        if operation.request_identity["content_version"] == rig.cut
    ]


def _run(rig: _Rig, deps: DefinitionDeps, operation: Operation, *, final: bool = False) -> None:
    claimed = rig.operations.claim(
        operation.id,
        submission_count=operation.submission_count,
        lease_seconds=60,
        final_delivery=final,
    )
    assert claimed is not None
    run_operation(
        operation=claimed, deps=deps, operation_store=rig.operations, is_final_attempt=final
    )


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


def _pair(member: dict[str, Any]) -> dict[str, str]:
    return {"subject_id": member["spec"]["spec_id"], "content_version": member["content_version"]}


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


def _behind_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_Rig, DefinitionDeps, dict[str, Any], dict[str, Any]]:
    """`_deferred_pair` with the root's facts refilled, so the pair's record is behind."""
    rig, deps, root, member = _deferred_pair(monkeypatch)
    assert _refill(rig, deps, root) is RefillOutcome.STORED
    return rig, deps, root, member


def _mark_behind(rig: _Rig, member: dict[str, Any]) -> None:
    """Make the pair's record hold root links other than its roots hold, as one a reconcile
    wrote before they moved."""
    link = _pair_link(rig, member)
    _store_link(rig, link, {**link["move_facts"], ROOTS_HELD: []})


def _outcomes(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage().split()[1]
        for record in caplog.records
        if record.name == _LOGGER and record.getMessage().startswith("datasets_derived_facts")
    ]


def _superseded(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage().split()[1]
        for record in caplog.records
        if record.getMessage().startswith("datasets_derived_facts_record")
    ]


def test_a_refill_reconciles_each_derived_frame_whose_record_is_behind(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A pair computed while its root's facts were deferred records them unknown. The refill
    that reads the root's facts queues one reconcile of the root's readers, which finds the
    pair's record behind and queues the pair's reconcile; until it runs the GET states the
    record as it was. It computes the pair again, so the GET states the facts a repeat states,
    and the repeat, finding the record standing, computes nothing."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig, deps, _root, member = _behind_pair(monkeypatch)
    stamp = derived_facts_stamp(deps.code_index)

    (readers,) = _readers(rig)
    assert dict(readers.request_identity) == reconcile.readers_identity(
        spec_id=rig.spec_id, content_version=rig.cut, stamp=stamp
    )
    assert _derived(rig, member).json()["move_facts"]["dimensionless"] is None
    _run(rig, deps, readers)
    (pair,) = _operations(rig, reconcile.PAIR_MARKER)
    assert dict(pair.request_identity) == reconcile.pair_identity(**_pair(member), stamp=stamp)
    assert _outcomes(caplog) == ["outcome=queued"]

    _run(rig, deps, pair)

    assert _outcomes(caplog)[-1] == "outcome=reconciled"
    fresh = _derived(rig, member).json()["move_facts"]
    assert fresh["dimensionless"] is False
    evaluations = _evaluations(monkeypatch)
    assert _states_one_record(rig, _post(rig)) == fresh
    assert evaluations == []


def test_a_render_whose_facts_the_records_cover_queues_no_pair(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A pair computed over its root's facts holds a record that covers them, so a reconcile
    of the root's readers, which a render of the root's file queues, logs the pair `current`
    and queues nothing for it."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig = _Rig(monkeypatch)
    seen = _captured(monkeypatch)
    assert _post(rig).status_code == 200
    deps = dataclasses.replace(seen[-1], recipe_reader=LiveRecipeStore(store=rig.store))
    reconcile.queue_reconcile_readers(
        deps,
        spec_id=rig.spec_id,
        content_version=rig.cut,
        facts=_root_link(rig)["move_facts"]["facts"],
    )
    (readers,) = _readers(rig)

    _run(rig, deps, readers)

    assert _outcomes(caplog) == ["outcome=current"]
    assert _operations(rig, reconcile.PAIR_MARKER) == []


def test_a_root_read_makes_one_task_create_while_its_reconcile_is_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each read that gives the root's link facts queues the reconcile of its readers, one
    operation for the version and not one for each frame read from it: a second read while
    the first's is pending creates no task."""
    rig, deps, _root, _member = _deferred_pair(monkeypatch)
    facts = {"dimensionless": False, "periods": {"complete_through": None}}
    rig.tasks.enqueued.clear()
    with rig.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.operation", ())

    for _ in range(2):
        reconcile.queue_reconcile_readers(
            deps, spec_id=rig.spec_id, content_version=rig.cut, facts=facts
        )

    (readers,) = _readers(rig)
    assert [operation_id for operation_id, _ in rig.tasks.enqueued] == [readers.id]
    assert _operations(rig, reconcile.PAIR_MARKER) == []


def test_the_readers_queue_dedupes_by_pair_and_stops_at_its_cap(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A pair already queued shares its live row, logged `live`; a pair past the cap is left,
    and one `over_cap` line says more are left."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig, deps, _root, _member = _behind_pair(monkeypatch)
    stamp = derived_facts_stamp(deps.code_index)

    def readers() -> None:
        reconcile.reconcile_readers(
            spec_id=rig.spec_id, content_version=rig.cut, stamp=stamp, deps=deps
        )

    readers()
    readers()
    monkeypatch.setattr(reconcile, "REFRESH_MAX_PAIRS", 0)
    with rig.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.operation", ())
    readers()

    assert _outcomes(caplog) == ["outcome=queued", "outcome=live", "outcome=over_cap"]
    assert _operations(rig, reconcile.PAIR_MARKER) == []


def test_a_reconcile_of_a_frame_no_run_computed_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pair holding no recipe, as one a client published, computes nothing and its link is
    left as it is."""
    rig, deps, _root, member = _behind_pair(monkeypatch)
    with rig.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.frame_recipe", ())
    link = _pair_link(rig, member)

    outcome, _ = reconcile.reconcile_pair(
        **_pair(member), stamp=derived_facts_stamp(deps.code_index), deps=deps
    )

    assert outcome is reconcile.PairOutcome.NO_RECIPE
    assert _pair_link(rig, member) == link


def test_a_write_landing_while_the_pair_computes_is_reconciled_by_its_final_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The root gains its facts while the pair's reconcile computes from the deferred read.
    The pass writes what it read, finds the roots' links moved since, and computes again, so
    the record ends stating the facts the root carries."""
    rig, deps, root, member = _deferred_pair(monkeypatch)
    _mark_behind(rig, member)
    compute = reconcile.compute_analysis

    def computed_then_refilled(*args: Any, **kwargs: Any) -> Any:
        result = compute(*args, **kwargs)
        monkeypatch.setattr(reconcile, "compute_analysis", compute)
        assert _refill(rig, deps, root) is RefillOutcome.STORED
        return result

    monkeypatch.setattr(reconcile, "compute_analysis", computed_then_refilled)

    outcome, _ = reconcile.reconcile_pair(
        **_pair(member), stamp=derived_facts_stamp(deps.code_index), deps=deps
    )

    assert outcome is reconcile.PairOutcome.RECONCILED
    assert _derived(rig, member).json()["move_facts"]["dimensionless"] is False


def test_a_write_landing_between_a_requests_read_and_its_record_is_reconciled(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The root gains its facts after a request's run read them deferred and before it writes
    its record, which is the first read of the root on record, so the refill finds no reader
    to reconcile. The request reads its roots' links once its body is built, finds a fact its
    run did not read, and queues the pair's reconcile, which leaves the record stating the
    facts the root carries."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig = _Rig(monkeypatch)
    seen = _captured(monkeypatch)
    root = _deferred_root(rig)
    write = LiveVersionRecordWriter.store_derived_facts
    # The refill runs in the test's context, outside the request's ledger reservation.
    outside = contextvars.copy_context()

    def refilled_then_written(self: LiveVersionRecordWriter, **kwargs: Any) -> Any:
        monkeypatch.setattr(LiveVersionRecordWriter, "store_derived_facts", write)
        with ThreadPoolExecutor(max_workers=1) as pool:
            refilled = pool.submit(outside.run, _refill, rig, seen[-1], root).result()
        assert refilled is RefillOutcome.STORED
        return write(self, **kwargs)

    monkeypatch.setattr(LiveVersionRecordWriter, "store_derived_facts", refilled_then_written)

    response = _post(rig)

    assert _states_one_record(rig, response)["dimensionless"] is None
    assert _readers(rig) == []
    (pair,) = _operations(rig, reconcile.PAIR_MARKER)
    member = response.json()["ref"]["members"][0]
    deps = dataclasses.replace(seen[-1], recipe_reader=LiveRecipeStore(store=rig.store))
    assert dict(pair.request_identity) == reconcile.pair_identity(
        **_pair(member), stamp=derived_facts_stamp(deps.code_index)
    )
    _run(rig, deps, pair)
    assert _outcomes(caplog) == ["outcome=queued", "outcome=reconciled"]
    assert _derived(rig, member).json()["move_facts"]["dimensionless"] is False


def test_a_root_that_needs_a_rendering_made_resolves_and_writes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root whose file aged out resolves with renders deferred to a rendering to make. The
    reconcile resolves it again rendering the file, as the analysis door does, computes and
    writes the record."""
    rig, deps, root, member = _behind_pair(monkeypatch)
    with rig.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
            ("2000-01-01T00:00:00+00:00", root["artifact_digest"]),
        )

    outcome, _ = reconcile.reconcile_pair(
        **_pair(member), stamp=derived_facts_stamp(deps.code_index), deps=deps
    )

    assert outcome is reconcile.PairOutcome.RECONCILED
    assert _derived(rig, member).json()["move_facts"]["dimensionless"] is False


@pytest.mark.parametrize(
    ("raised", "final", "state", "outcome"),
    [
        (AnalysisPending(operations=(), retry_after_s=1.0), False, "pending", "transient"),
        (MintBackpressure(), False, "pending", "transient"),
        (HeadsUnsettled({"spec_x": "spec_x"}), False, "pending", "transient"),
        (AnalysisPending(operations=(), retry_after_s=1.0), True, "failed", "transient"),
        (
            RootExpired(spec_id="spec_x", content_version="cv_x", reason="it aged out"),
            False,
            "done",
            "unreadable",
        ),
    ],
    ids=["pending", "backpressure", "heads", "pending-final", "expired"],
)
def test_a_reconcile_hands_back_a_failure_a_later_delivery_may_clear(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    raised: Exception,
    final: bool,
    state: str,
    outcome: str,
) -> None:
    """A root still building, a head to settle or a full ledger hands the row back before its
    last delivery and fails it retryable on that delivery; a root whose stored frame aged out
    completes it, since no delivery stores the frame again."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig, deps, _root, _member = _behind_pair(monkeypatch)
    (readers,) = _readers(rig)
    _run(rig, deps, readers)
    (queued,) = _operations(rig, reconcile.PAIR_MARKER)

    def failing(*_args: Any, **_kwargs: Any) -> Any:
        raise raised

    monkeypatch.setattr(reconcile, "compute_analysis", failing)
    if state == "pending":
        with pytest.raises(OperationTransientFailure):
            _run(rig, deps, queued, final=final)
    else:
        _run(rig, deps, queued, final=final)

    (after,) = _operations(rig, reconcile.PAIR_MARKER)
    assert after.state == state
    if state == "failed":
        assert after.retryable is True
    assert _outcomes(caplog)[-1] == f"outcome={outcome}"


def test_a_reconcile_of_a_recipe_a_storing_run_refuses_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recipe the owner accepted as frozen is one no run that stores its answer expands, so
    its reconcile computes nothing and the pair's link is left as it is."""
    rig, deps, _root, member = _behind_pair(monkeypatch)
    with rig.store.transaction() as tx:
        row = tx.fetch_one("SELECT subject_id, recipe FROM datasets.frame_recipe", ())
        assert row is not None
        recipe = row["recipe"] if isinstance(row["recipe"], dict) else json.loads(row["recipe"])
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
            ({**recipe, FROZEN_MARK: "accepted"}, row["subject_id"]),
        )
    link = _pair_link(rig, member)

    outcome, _ = reconcile.reconcile_pair(
        **_pair(member), stamp=derived_facts_stamp(deps.code_index), deps=deps
    )

    assert outcome is reconcile.PairOutcome.GATED
    assert _pair_link(rig, member) == link


def test_a_record_read_earlier_never_replaces_one_read_later(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Two runs of the pair write in the reverse order of their reads: the first reads the
    root's deferred facts, the root gains them, and the second reads and writes them before the
    first writes. The first run's write finds a record whose run read every root fact it read,
    leaves it, and logs `superseded`, so the record states the facts the root carries. One pass
    each, so no final check computes again."""
    caplog.set_level(logging.INFO, logger="datasets_api.version_store")
    monkeypatch.setattr(reconcile, "RECONCILE_PASSES", 1)
    rig, deps, root, member = _deferred_pair(monkeypatch)
    _mark_behind(rig, member)
    stamp = derived_facts_stamp(deps.code_index)
    compute = reconcile.compute_analysis

    def computed_then_overtaken(*args: Any, **kwargs: Any) -> Any:
        result = compute(*args, **kwargs)
        monkeypatch.setattr(reconcile, "compute_analysis", compute)
        assert _refill(rig, deps, root) is RefillOutcome.STORED
        later, _ = reconcile.reconcile_pair(**_pair(member), stamp=stamp, deps=deps)
        assert later is reconcile.PairOutcome.RECONCILED
        assert _derived(rig, member).json()["move_facts"]["dimensionless"] is False
        return result

    monkeypatch.setattr(reconcile, "compute_analysis", computed_then_overtaken)

    reconcile.reconcile_pair(**_pair(member), stamp=stamp, deps=deps)

    assert _derived(rig, member).json()["move_facts"]["dimensionless"] is False
    assert _superseded(caplog) == ["outcome=superseded"]


def test_the_record_of_the_run_that_read_newer_facts_wins_whichever_run_began_first(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The first run to begin waits while a second begins, reads the root's deferred facts and
    holds its write. The root gains its facts, and the first run reads them and writes. The
    second run's write, last to land, finds a record read from newer facts and leaves it."""
    caplog.set_level(logging.INFO, logger="datasets_api.version_store")
    monkeypatch.setattr(reconcile, "RECONCILE_PASSES", 1)
    rig, deps, root, member = _deferred_pair(monkeypatch)
    _mark_behind(rig, member)
    stamp = derived_facts_stamp(deps.code_index)
    write = LiveVersionRecordWriter.store_derived_facts
    held: list[dict[str, Any]] = []

    def holding_the_first_write(self: LiveVersionRecordWriter, **kwargs: Any) -> Any:
        if not held:
            held.append(kwargs)
            return None
        return write(self, **kwargs)

    compute = reconcile.compute_analysis

    def overtaken_before_reading(*args: Any, **kwargs: Any) -> Any:
        monkeypatch.setattr(reconcile, "compute_analysis", compute)
        earlier, _ = reconcile.reconcile_pair(**_pair(member), stamp=stamp, deps=deps)
        assert earlier is reconcile.PairOutcome.RECONCILED
        assert _refill(rig, deps, root) is RefillOutcome.STORED
        return compute(*args, **kwargs)

    monkeypatch.setattr(LiveVersionRecordWriter, "store_derived_facts", holding_the_first_write)
    monkeypatch.setattr(reconcile, "compute_analysis", overtaken_before_reading)

    reconcile.reconcile_pair(**_pair(member), stamp=stamp, deps=deps)

    (late,) = held
    assert late["move_facts"]["facts"]["dimensionless"] is None
    newer = _derived(rig, member).json()["move_facts"]
    assert newer["dimensionless"] is False
    stored = write(deps.version_writer, **late)
    assert stored is not None and stored["facts"] == newer
    assert _derived(rig, member).json()["move_facts"] == newer
    assert _superseded(caplog) == ["outcome=superseded"]
