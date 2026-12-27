"""`normalise-recipes`, its survey and dry run, and `restore-recipes` against a real Postgres:
the row locks, the per-row savepoint, the partial unique index on live replay keys, the dry
run's rollback and the pre-image written in the sweep's transaction, which the SQLite double
in `test_normalise_recipes.py` and `test_restore_recipes.py` only imitates. Skipped unless
DFO_DATASET_STORE_LIVE_DSN is set, as `tests/apis/stores/database/test_live.py` is."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any, cast

import pytest

from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_apis.datasets.analysis.recipes import forms, normal_form
from dfo_apis.maintenance.recipes import upgrades
from dfo_apis.maintenance.recipes.restore import (
    run_rekey_left_out_recipes,
    run_restore_recipes,
    run_survey_recipes,
)
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate
from tests.apis.datasets._analysis_doubles import Stores
from tests.apis.datasets.analysis.runner.test_normalise_recipes import (
    _AXES,
    _CONSTANT,
    _DAC,
    _FLOW,
    _FRAME_LAYOUT,
    _IDS,
    _PLACE,
    _RECIPIENT_SIDE,
    _UNHELD,
    _hashes,
    _kind_recipe,
    _legacy_root,
    _mint_copy,
    _op,
    _pinned,
    _root,
    _run,
    _store_recipe,
    _store_version,
)
from tests.apis.maintenance.recipes.test_restore_recipes import (
    _BLOCKED,
    _FORMER,
    _HOLDER,
    _LINKED,
    _NONE_LEFT_OUT,
    _PRESENT,
    _REKEYED,
    _WRONG_FORM,
    _WRONG_KEY,
    _cycle,
    _refusals,
    _seed_left_out,
    _swept_chain,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live dataset_store tests"
    ),
]

# A row recorded before the runner first wrote, the instant the run takes, and every other row.
_EARLY = datetime(2026, 1, 1, tzinfo=UTC)
_RUNNER_SINCE = datetime(2026, 6, 1, tzinfo=UTC)
_NOW = datetime(2026, 10, 28, tzinfo=UTC)

_NORMALISED = ("ops_a", "ocv_a")
_SUPERSEDED = ("ops_b", "ocv_b")
_UNCHANGED = ("ops_c", "ocv_c")
_UNREPRODUCIBLE = ("ops_unreproducible", "ocv_unreproducible")
_UNCOUNTED = ("ops_uncounted", "ocv_uncounted")
_UNRESOLVED = ("ops_unresolved", "ocv_unresolved")
_ANCHOR = ("ops_anchor", "ocv_anchor")
_PINNED = ("ops_pinned", "ocv_pinned")
_UNREACHED = ("ops_unreached", "ocv_unreached")
_RACED = ("ops_raced", "ocv_raced")
# The pair the analysis route stores the raced row's computation under while the sweep runs.
_ROUTE = ("ops_route", "ocv_route")
_WRITTEN = (_NORMALISED, _SUPERSEDED, _UNCHANGED)
_SKIPS = {
    _UNREPRODUCIBLE: "unreproducible",
    _UNCOUNTED: "count_unrecorded",
    _UNRESOLVED: "root_unresolved",
    _ANCHOR: "anchor_undetermined",
    _PINNED: "basis_undetermined",
    _UNREACHED: "form_unreached",
    _RACED: "replay_key_held",
}
# The top node frame of the tree whose rolling roots the engine refuses.
_ANCHOR_REFUSED = {"spec_id": "ops_anchor_refused", "content_version": "ocv_anchor_refused"}


class _LiveStores:
    """The members of `Stores` the seeding helpers read, over a live dataset store."""

    def __init__(self, store: LiveDatasetStore) -> None:
        self.store = store
        self.now = _NOW
        self.snapshot_reader = LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW)


@pytest.fixture
def live_store() -> Iterator[LiveDatasetStore]:
    pool = ConnectionPool(connect=connect_live, size=2)
    try:
        yield LiveDatasetStore(connections=pool)
    finally:
        pool.close_all()


@pytest.fixture
def stores(live_store: LiveDatasetStore) -> Stores:
    return cast(Stores, _LiveStores(live_store))


def _hold_pair(stores: Stores, pair: tuple[str, str]) -> None:
    """Record the pair's version, which its recipe row's foreign key names."""
    _store_version(stores, *pair, {})


def _rehashed(recipe: Mapping[str, Any], **changes: Any) -> dict[str, Any]:
    """`recipe` with `changes`, under the hashes it then gives."""
    hashes = ("normal_form_hash", "replay_key")
    body = {key: value for key, value in recipe.items() if key not in hashes} | changes
    normal, key = _hashes(body)
    return {**body, "normal_form_hash": normal, "replay_key": key}


def _seed(stores: Stores) -> None:
    """Store a row the sweep rewrites, a twin it retires beside it, one whose marks alone it
    leaves, and one row for each reason it skips a row."""
    for pair in (*_WRITTEN, *_SKIPS, _ROUTE):
        _hold_pair(stores, pair)
    rewritten = _kind_recipe(
        stores, [_legacy_root(_PLACE, ["party_kind", "kind"])], pair=_NORMALISED
    )
    # The hashes leave `schema_version` out, so a body may state 1 or nothing.
    _store_recipe(stores, *_NORMALISED, {**rewritten, "schema_version": 1})
    _kind_recipe(stores, [_legacy_root(_PLACE, ["kind", "party_kind"])], pair=_SUPERSEDED)
    runner = {
        key: value for key, value in _legacy_root(_PLACE, []).items() if key != "stat_var_count"
    }
    _kind_recipe(stores, [{**runner, "options": dict(_FRAME_LAYOUT)}], pair=_UNCHANGED)
    unreproducible = _kind_recipe(stores, [_legacy_root(_AXES, ["kind"])], pair=_UNREPRODUCIBLE)
    _store_recipe(stores, *_UNREPRODUCIBLE, {**unreproducible, "replay_key": "rpk_" + "0" * 32})
    stores.now = _EARLY
    uncounted = {key: value for key, value in _mint_copy().items() if key != "stat_var_count"}
    _kind_recipe(stores, [uncounted], pair=_UNCOUNTED)
    stores.now = _NOW
    _kind_recipe(stores, [_legacy_root(_UNHELD, ["kind"])], pair=_UNRESOLVED)
    anchored = _kind_recipe(stores, [_legacy_root(_PLACE, ["observationAbout_type"])], pair=_ANCHOR)
    tree = {**anchored["tree"], "frame": _ANCHOR_REFUSED}
    _store_recipe(stores, *_ANCHOR, _rehashed(anchored, tree=tree))
    _pinned(
        stores,
        _op(
            "aggregate",
            {"frame_ref": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)})},
            unit=_CONSTANT,
        ),
        [_DAC, _IDS],
    )
    _kind_recipe(stores, [_legacy_root(_RECIPIENT_SIDE, ["kind"])], pair=_UNREACHED)
    _kind_recipe(stores, [_legacy_root(_FLOW, ["kind"])], pair=_RACED)


@pytest.fixture
def unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the engine refuse the anchor tree's rolling roots, and the rewrite miss the
    canonical form on the one-sided flow row, so those rows skip as `anchor_undetermined` and
    `form_unreached`."""
    anchors = forms.anchor_roots_of

    def refusing(tree: Mapping[str, Any]) -> Any:
        if tree.get("frame") == _ANCHOR_REFUSED:
            raise AnalysisRefused(Refusal.op_spec_invalid(detail="a predicate must be an object"))
        return anchors(tree)

    monkeypatch.setattr(forms, "anchor_roots_of", refusing)
    rewrite = normal_form.normalised_recipe

    def missing(recipe: Mapping[str, Any], **kwargs: Any) -> Any:
        found = rewrite(recipe, **kwargs)
        if recipe["roots"][0]["dataset"]["spec_id"] != _RECIPIENT_SIDE:
            return found
        # A rewrite missing a rule leaves the legacy `kind` column.
        return dataclasses.replace(found, recipe=recipe)

    monkeypatch.setattr(normal_form, "normalised_recipe", missing)


def _rows(stores: Stores) -> dict[tuple[str, str], dict[str, Any]]:
    """Every recipe row by pair, its body as the text Postgres prints for the stored jsonb."""
    with stores.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, normal_form_hash, replay_key, "
            "recipe::text AS recipe_text, superseded_at, recorded_at FROM datasets.frame_recipe",
            (),
        )
    return {(row["subject_id"], row["content_version"]): dict(row) for row in rows}


def _preimages(stores: Stores) -> list[tuple[str, str, str, int | None]]:
    with stores.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT run_id, subject_id, content_version, schema_version "
            "FROM datasets.frame_recipe_preimage ORDER BY run_id, subject_id",
            (),
        )
    return [
        (row["run_id"], row["subject_id"], row["content_version"], row["schema_version"])
        for row in rows
    ]


def _lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _one(lines: list[dict[str, Any]], event: str) -> dict[str, Any]:
    (line,) = [line for line in lines if line["event"] == event]
    return line


def _sweep(
    stores: Stores, capsys: pytest.CaptureFixture[str], *, skipped: int, dry_run: bool = False
) -> list[dict]:
    assert _run(stores, runner_since=_RUNNER_SINCE, dry_run=dry_run) == skipped
    return _lines(capsys)


def _race(stores: Stores, monkeypatch: pytest.MonkeyPatch, route: LiveDatasetStore) -> None:
    """Have the analysis route store the raced row's computation under its own pair, from its
    own connection and committed, while the sweep holds its transaction open, just before the
    sweep writes that row."""
    write = upgrades.write_upgrade

    def raced(tx: Any, plan: Any, **kwargs: Any) -> Any:
        if (plan.spec_id, plan.content_version) == _RACED:
            with route.transaction() as other:
                other.execute(
                    "INSERT INTO datasets.frame_recipe (subject_id, content_version, "
                    "normal_form_hash, replay_key, recipe, recorded_at) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    (
                        *_ROUTE,
                        plan.upgraded["normal_form_hash"],
                        plan.upgraded["replay_key"],
                        plan.upgraded,
                        stores.now,
                    ),
                )
        return write(tx, plan, **kwargs)

    monkeypatch.setattr(upgrades, "write_upgrade", raced)


@pytest.mark.usefixtures("unreachable")
def test_the_sweep_survey_dry_run_and_restore_over_postgres_rows(
    stores: Stores, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """The survey and the dry run change nothing and keep no pre-image. The sweep writes a
    normalisable row, retires its twin under the partial unique index, leaves a row as stored
    for each skip reason, and leaves alone the row whose new key the route took from another
    connection mid-run, its savepoint rolling back that write and its pre-image. A restore of
    the run gives each written row back its stored jsonb, hashes and `superseded_at`."""
    _seed(stores)
    before = _rows(stores)

    assert run_survey_recipes(datasets=stores.store, runner_since=_RUNNER_SINCE) == 0
    survey = _one(_lines(capsys), "datasets_recipes_surveyed")
    assert {key: survey[key] for key in ("recipes", "current", "uncounted_before_runner")} == {
        "recipes": len(before),
        "current": 0,
        "uncounted_before_runner": 1,
    }
    assert survey["newest_copied_recorded_at"] == _NOW.isoformat()

    # With no race the dry run writes the raced row too.
    dry_lines = _sweep(stores, capsys, skipped=len(_SKIPS) - 1, dry_run=True)
    dry = _one(dry_lines, "datasets_recipes_normalised")
    assert (dry["run_id"], dry["normalised"], dry["replay_key_held"]) == (None, 2, 0)
    assert _rows(stores) == before
    assert _preimages(stores) == []

    pool = ConnectionPool(connect=connect_live, size=1)
    try:
        _race(stores, monkeypatch, LiveDatasetStore(connections=pool))
        lines = _sweep(stores, capsys, skipped=len(_SKIPS))
    finally:
        pool.close_all()

    summary = _one(lines, "datasets_recipes_normalised")
    outcomes = {key: summary[key] for key in ("normalised", "superseded", "unchanged")}
    assert outcomes == {"normalised": 1, "superseded": 1, "unchanged": 1}
    skips = {
        (line["spec_id"], line["content_version"]): line
        for line in lines
        if line["event"] == "datasets_recipe_normalise_skipped"
    }
    assert {pair: line["reason"] for pair, line in skips.items()} == _SKIPS
    assert skips[_RACED]["holder"] == "@".join(_ROUTE)
    swept = _rows(stores)
    for pair in _SKIPS:
        assert swept[pair] == before[pair]
    for pair in _WRITTEN:
        assert swept[pair] != before[pair]
    assert swept[_SUPERSEDED]["replay_key"] == swept[_NORMALISED]["replay_key"]
    assert swept[_SUPERSEDED]["superseded_at"] is not None
    run_id = summary["run_id"]
    assert _preimages(stores) == [
        (run_id, *_NORMALISED, 1),
        (run_id, *_SUPERSEDED, None),
        (run_id, *_UNCHANGED, None),
    ]

    assert run_restore_recipes(datasets=stores.store, run_id=run_id) == 0

    restored = _one(_lines(capsys), "datasets_recipes_restored")
    assert (restored["restored"], restored["refused"]) == (3, 0)
    after = _rows(stores)
    assert {pair: after[pair] for pair in before} == before


def test_a_restore_refuses_a_row_changed_since_the_run_unless_forced(
    stores: Stores, capsys: pytest.CaptureFixture[str]
):
    for pair in _WRITTEN:
        _hold_pair(stores, pair)
    _kind_recipe(stores, [_legacy_root(_PLACE, ["party_kind", "kind"])], pair=_NORMALISED)
    _kind_recipe(stores, [_legacy_root(_PLACE, ["kind", "party_kind"])], pair=_SUPERSEDED)
    before = _rows(stores)
    assert _run(stores, runner_since=_RUNNER_SINCE) == 0
    run_id = _one(_lines(capsys), "datasets_recipes_normalised")["run_id"]
    # A later supersede retires the written row, a change since the run.
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET superseded_at = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (_NOW, *_NORMALISED),
        )
    changed = _rows(stores)[_NORMALISED]

    assert run_restore_recipes(datasets=stores.store, run_id=run_id) == 1

    lines = _lines(capsys)
    refused = _one(lines, "datasets_recipe_restore_row_refused")
    assert (refused["spec_id"], refused["reason"]) == (_NORMALISED[0], "changed_since_run")
    assert _rows(stores)[_NORMALISED] == changed
    assert _rows(stores)[_SUPERSEDED] == before[_SUPERSEDED]

    assert run_restore_recipes(datasets=stores.store, run_id=run_id, force=True) == 0
    assert _one(_lines(capsys), "datasets_recipes_restored")["forced"] == 1
    assert _rows(stores) == before


def test_a_restore_takes_off_the_accept_mark_the_run_wrote(
    stores: Stores, capsys: pytest.CaptureFixture[str]
):
    """The `--accept` mark's pre-image rides in the run's transaction: a dry run keeps neither
    the mark nor its pre-image, and a restore of the real run gives the row back its stored
    jsonb byte for byte."""
    _hold_pair(stores, _PINNED)
    _pinned(
        stores,
        _op(
            "aggregate",
            {"frame_ref": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)})},
            unit=_CONSTANT,
        ),
        [_DAC, _IDS],
    )
    before = _rows(stores)
    accepts = ["@".join(_PINNED)]

    assert _run(stores, runner_since=_RUNNER_SINCE, dry_run=True, accepts=accepts) == 0
    assert _one(_lines(capsys), "datasets_recipes_normalised")["run_id"] is None
    assert _rows(stores) == before
    assert _preimages(stores) == []

    assert _run(stores, runner_since=_RUNNER_SINCE, accepts=accepts) == 0
    run_id = _one(_lines(capsys), "datasets_recipes_normalised")["run_id"]
    assert json.loads(_rows(stores)[_PINNED]["recipe_text"])["frozen"] == "basis_undetermined"
    assert _preimages(stores) == [(run_id, *_PINNED, None)]

    assert run_restore_recipes(datasets=stores.store, run_id=run_id) == 0
    restored = _one(_lines(capsys), "datasets_recipes_restored")
    assert (restored["restored"], restored["refused"]) == (1, 0)
    assert _rows(stores) == before


def test_a_failed_sweep_transaction_leaves_no_preimage(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
):
    """Postgres rolls the whole transaction back, so a write that fails after the first row's
    leaves neither that row's rewrite nor its pre-image."""
    for pair in _WRITTEN:
        _hold_pair(stores, pair)
    _kind_recipe(stores, [_legacy_root(_PLACE, ["party_kind", "kind"])], pair=_NORMALISED)
    _kind_recipe(stores, [_legacy_root(_FLOW, ["kind"])], pair=_UNCHANGED)
    before = _rows(stores)
    write = upgrades.write_upgrade
    calls: list[str] = []

    def failing(tx: Any, plan: Any, **kwargs: Any) -> Any:
        calls.append(plan.pair)
        if len(calls) == 2:
            raise RuntimeError("the store went away")
        return write(tx, plan, **kwargs)

    monkeypatch.setattr(upgrades, "write_upgrade", failing)

    with pytest.raises(RuntimeError):
        _run(stores, runner_since=_RUNNER_SINCE)

    assert len(calls) == 2
    assert _preimages(stores) == []
    assert _rows(stores) == before


@pytest.mark.parametrize("mover_first", [True, False], ids=["mover-first", "taker-first"])
def test_a_restore_gives_back_a_key_the_run_moved_from_one_row_to_another(
    stores: Stores,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    mover_first: bool,
):
    """Postgres checks the partial unique index on each restore's UPDATE, so the mover, whose
    old key the taker holds, waits for the taker whichever the restore reads first."""
    for pair in _LINKED[:2]:
        _hold_pair(stores, pair)
    run_id, before = _swept_chain(stores, monkeypatch, mover_first=mover_first, rows=_rows)
    capsys.readouterr()

    assert run_restore_recipes(datasets=stores.store, run_id=run_id) == 0

    restored = _one(_lines(capsys), "datasets_recipes_restored")
    assert (restored["restored"], restored["refused"]) == (2, 0)
    assert _rows(stores) == before


def test_a_restore_refuses_every_row_of_a_key_cycle(
    stores: Stores, capsys: pytest.CaptureFixture[str]
):
    for pair in _LINKED:
        _hold_pair(stores, pair)
    _cycle(stores, "run_cycle")
    before = _rows(stores)

    assert run_restore_recipes(datasets=stores.store, run_id="run_cycle") == 3

    assert _refusals(capsys) == [
        ("ops_a", "replay_key_held", "ops_b@ocv_b"),
        ("ops_b", "replay_key_held", "ops_c@ocv_c"),
        ("ops_c", "replay_key_held", "ops_a@ocv_a"),
    ]
    assert _rows(stores) == before


# Rows already at schema version 2, which a run counts and never reads.
_CURRENT = [(f"ops_current_{index}", f"ocv_current_{index}") for index in range(3)]


def _seed_written_and_current(stores: Stores) -> None:
    """Store two rows a run rewrites, a twin it retires, and `_CURRENT` rows stating schema
    version 2 under keys no run touches."""
    for pair in (*_WRITTEN, *_CURRENT):
        _hold_pair(stores, pair)
    _kind_recipe(stores, [_legacy_root(_PLACE, ["party_kind", "kind"])], pair=_NORMALISED)
    _kind_recipe(stores, [_legacy_root(_PLACE, ["kind", "party_kind"])], pair=_SUPERSEDED)
    _kind_recipe(stores, [_legacy_root(_FLOW, ["kind"])], pair=_UNCHANGED)
    for spec_id, content_version in _CURRENT:
        key = f"rpk_{spec_id}"
        _store_recipe(
            stores,
            spec_id,
            content_version,
            {"schema_version": 2, "normal_form_hash": f"rnf_{spec_id}", "replay_key": key},
        )


class _ReadRows:
    """A dataset store that records the pair of every row a statement returns."""

    def __init__(self, store: LiveDatasetStore) -> None:
        self._store = store
        self.pairs: set[tuple[object, object]] = set()

    @contextmanager
    def transaction(self, *, deadline: float | None = None) -> Iterator[Any]:
        with self._store.transaction() as tx:
            yield _ReadTransaction(tx, self.pairs)


class _ReadTransaction:
    def __init__(self, tx: Any, pairs: set[tuple[object, object]]) -> None:
        self._tx = tx
        self._pairs = pairs

    def execute(self, sql: str, params: Any = ()) -> None:
        self._tx.execute(sql, params)

    def fetch_one(self, sql: str, params: Any = ()) -> Any:
        rows = self.fetch_all(sql, params)
        return rows[0] if rows else None

    def fetch_all(self, sql: str, params: Any = ()) -> Any:
        rows = self._tx.fetch_all(sql, params)
        self._pairs.update((row.get("subject_id"), row.get("content_version")) for row in rows)
        return rows


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry", "real"])
def test_a_run_never_reads_a_row_already_at_version_2(
    stores: Stores, capsys: pytest.CaptureFixture[str], dry_run: bool
):
    """The run counts the rows at schema version 2 in the database and no statement of it
    returns one, so their bodies never reach the run."""
    _seed_written_and_current(stores)
    read = _ReadRows(cast(LiveDatasetStore, stores.store))
    reading = cast(Stores, _LiveStores(cast(LiveDatasetStore, read)))

    assert _run(reading, runner_since=_RUNNER_SINCE, dry_run=dry_run) == 0

    summary = _one(_lines(capsys), "datasets_recipes_normalised")
    assert (summary["recipes"], summary["current"]) == (len(_WRITTEN), len(_CURRENT))
    assert set(_WRITTEN) <= read.pairs
    assert read.pairs.isdisjoint(_CURRENT)


def test_a_dry_run_locks_no_stored_row_and_its_lines_are_the_real_runs(
    stores: Stores, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """While a dry run writes, another connection can lock every row it plans without waiting,
    and the real run then writes what the dry run reported."""
    _seed_written_and_current(stores)
    before = _rows(stores)
    write = upgrades.write_upgrade
    refused: list[str | None] = []
    pool = ConnectionPool(connect=connect_live, size=1)
    other = LiveDatasetStore(connections=pool)

    def probing(tx: Any, plan: Any, **kwargs: Any) -> Any:
        written = write(tx, plan, **kwargs)
        try:
            with other.transaction() as probe:
                probe.fetch_all(
                    "SELECT subject_id FROM datasets.frame_recipe "
                    "WHERE subject_id IN (%s, %s, %s) FOR UPDATE NOWAIT",
                    tuple(spec_id for spec_id, _ in _WRITTEN),
                )
        except Exception as exc:
            refused.append(extract_sqlstate(exc))
        return written

    monkeypatch.setattr(upgrades, "write_upgrade", probing)
    try:
        assert _run(stores, runner_since=_RUNNER_SINCE, dry_run=True) == 0
    finally:
        pool.close_all()
    monkeypatch.setattr(upgrades, "write_upgrade", write)
    dry = _one(_lines(capsys), "datasets_recipes_normalised")

    assert refused == []
    assert _rows(stores) == before
    assert _preimages(stores) == []
    assert _run(stores, runner_since=_RUNNER_SINCE) == 0
    real = _one(_lines(capsys), "datasets_recipes_normalised")
    assert {key: value for key, value in dry.items() if key not in ("dry_run", "run_id")} == {
        key: value for key, value in real.items() if key not in ("dry_run", "run_id")
    }
    assert (real["normalised"], real["superseded"], real["unchanged"]) == (2, 1, 0)


def test_a_rekey_and_its_restore_round_trip_on_postgres(
    stores: Stores, capsys: pytest.CaptureFixture[str]
):
    """The dry run's temporary copy, the key's partial unique index beside a retired twin, and
    the jsonb pre-image give the restored rows back byte for byte."""
    unwritten = (_PRESENT, _WRONG_KEY, _WRONG_FORM, _BLOCKED, _HOLDER, _NONE_LEFT_OUT)
    for pair in (*_REKEYED, *unwritten):
        _hold_pair(stores, pair)
    _seed_left_out(stores)
    before = _rows(stores)

    assert run_rekey_left_out_recipes(datasets=stores.store, dry_run=True) == 3
    planned = _one(_lines(capsys), "datasets_recipes_rekeyed")
    assert (_rows(stores), _preimages(stores)) == (before, [])

    assert run_rekey_left_out_recipes(datasets=stores.store) == 3
    summary = _one(_lines(capsys), "datasets_recipes_rekeyed")
    outcomes = ("rekeyed", "superseded", "current", "unreproducible", "replay_key_held")
    assert [summary[key] for key in outcomes] == [planned[key] for key in outcomes]
    assert [summary[key] for key in outcomes] == [2, 1, 1, 2, 1]
    after = _rows(stores)
    assert {pair for pair in before if after[pair] != before[pair]} == set(_REKEYED)
    assert after[_FORMER]["superseded_at"] is None

    assert run_restore_recipes(datasets=stores.store, run_id=summary["run_id"]) == 0
    assert _rows(stores) == before
