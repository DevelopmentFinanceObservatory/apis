"""`maintenance rekey-left-out-recipes` and
`maintenance restore-recipes`: each row a `normalise-recipes` run rewrote gets back, from the
pre-image the run wrote in its own transaction, the body, hashes and `superseded_at` it held,
over the SQLite dataset store double. `test_normalise_recipes_live.py` runs the same paths on
Postgres."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping
from typing import Any

import pytest

from dfo_apis.datasets.analysis.recipes import normal_form
from dfo_apis.datasets.analysis.recipes.forms import recipe_hashes
from dfo_apis.maintenance import descriptions, references, render_ahead, upkeep
from dfo_apis.maintenance.cli import main
from dfo_apis.maintenance.recipes import restore, upgrades
from dfo_apis.maintenance.recipes.restore import (
    run_rekey_left_out_recipes,
    run_restore_recipes,
)
from tests.apis.datasets._analysis_doubles import Stores
from tests.apis.datasets.analysis.runner.test_normalise_recipes import (
    _ACCEPTED,
    _FRAME_LAYOUT,
    _HASHES,
    _PLACE,
    _UNHELD,
    _hashes,
    _kind_recipe,
    _legacy_root,
    _op,
    _root,
    _run,
    _store_recipe,
    _two_bases,
)

# The pairs `_seed` stores, each taking one outcome of the sweep.
_NORMALISED = ("ops_a", "ocv_a")
_SUPERSEDED = ("ops_b", "ocv_b")
_UNCHANGED = ("ops_c", "ocv_c")
_SKIPPED = ("ops_e", "ocv_e")


def _seed(stores: Stores) -> None:
    """Store one row the sweep rewrites, a twin of it the sweep retires beside it, one whose
    marks alone the sweep leaves, and one it skips."""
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
    _kind_recipe(stores, [_legacy_root(_UNHELD, ["kind"])], pair=_SKIPPED)


def _rows(stores: Stores) -> dict[tuple[str, str], dict[str, Any]]:
    """Every recipe row by pair, its body as the text the store holds."""
    with stores.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, normal_form_hash, replay_key, "
            "recipe AS recipe_text, superseded_at, recorded_at FROM datasets.frame_recipe",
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


def _line(capsys: pytest.CaptureFixture[str], event: str) -> dict[str, Any]:
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (line,) = [line for line in lines if line["event"] == event]
    return line


def _restored(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    line = _line(capsys, "datasets_recipes_restored")
    keys = ("preimages", "restored", "forced", "already_restored", "refused")
    return {key: line[key] for key in keys}


def _swept(stores: Stores, capsys: pytest.CaptureFixture[str]) -> str:
    """Run the sweep, check it wrote its three rows, and return its run id."""
    assert _run(stores) == 1
    summary = _line(capsys, "datasets_recipes_normalised")
    outcomes = ("normalised", "superseded", "unchanged", "root_unresolved")
    assert {key: summary[key] for key in outcomes} == dict.fromkeys(outcomes, 1)
    return summary["run_id"]


def test_a_sweep_then_a_restore_gives_back_each_row_and_its_hashes(
    capsys: pytest.CaptureFixture[str],
):
    """A dry run keeps no pre-image. The real run keeps one per row it writes, the retired
    twin's included, and a restore of the run gives each row back its body as stored, its
    hashes and its `superseded_at`. A second restore changes nothing, and a restore of one pair
    of a later run gives back that row alone."""
    stores = Stores()
    _seed(stores)
    before = _rows(stores)

    assert _run(stores, dry_run=True) == 1
    assert _line(capsys, "datasets_recipes_normalised")["run_id"] is None
    assert _preimages(stores) == []

    run_id = _swept(stores, capsys)
    swept = _rows(stores)
    assert _preimages(stores) == [
        (run_id, *_NORMALISED, 1),
        (run_id, *_SUPERSEDED, None),
        (run_id, *_UNCHANGED, None),
    ]
    for pair in (_NORMALISED, _SUPERSEDED, _UNCHANGED):
        assert swept[pair] != before[pair]
    assert before[_SUPERSEDED]["superseded_at"] is None
    assert swept[_SUPERSEDED]["superseded_at"] is not None

    assert run_restore_recipes(datasets=stores.store, run_id=run_id) == 0
    assert _restored(capsys) == {
        "preimages": 3,
        "restored": 3,
        "forced": 0,
        "already_restored": 0,
        "refused": 0,
    }
    assert _rows(stores) == before

    assert run_restore_recipes(datasets=stores.store, run_id=run_id) == 0
    assert _restored(capsys)["already_restored"] == 3
    assert _rows(stores) == before

    again = _swept(stores, capsys)
    assert run_restore_recipes(datasets=stores.store, run_id=again, pair=_UNCHANGED) == 0
    assert _restored(capsys) == {
        "preimages": 1,
        "restored": 1,
        "forced": 0,
        "already_restored": 0,
        "refused": 0,
    }
    rows = _rows(stores)
    assert rows[_UNCHANGED] == before[_UNCHANGED]
    assert rows[_NORMALISED] == swept[_NORMALISED]


def test_a_restore_takes_off_the_accept_mark_the_run_wrote(capsys: pytest.CaptureFixture[str]):
    """An `--accept` mark is a rewrite of the run, so its pre-image rides in the run's
    transaction: a dry run keeps neither, and a restore of the real run gives the row back its
    body as stored, byte for byte."""
    stores = Stores()
    _two_bases(stores)
    before = _rows(stores)

    assert _run(stores, dry_run=True, accepts=[_ACCEPTED]) == 0
    assert _line(capsys, "datasets_recipes_normalised")["run_id"] is None
    assert _preimages(stores) == []
    assert _rows(stores) == before

    assert _run(stores, accepts=[_ACCEPTED]) == 0
    run_id = _line(capsys, "datasets_recipes_normalised")["run_id"]
    marked = _rows(stores)[("ops_pinned", "ocv_pinned")]
    assert json.loads(marked["recipe_text"])["frozen"] == "basis_undetermined"
    assert _preimages(stores) == [(run_id, "ops_pinned", "ocv_pinned", None)]

    assert run_restore_recipes(datasets=stores.store, run_id=run_id) == 0
    assert _restored(capsys) == {
        "preimages": 1,
        "restored": 1,
        "forced": 0,
        "already_restored": 0,
        "refused": 0,
    }
    assert _rows(stores) == before


def test_a_restore_refuses_a_row_changed_since_the_run_unless_forced(
    capsys: pytest.CaptureFixture[str],
):
    stores = Stores()
    _seed(stores)
    before = _rows(stores)
    run_id = _swept(stores, capsys)
    changed = {**json.loads(_rows(stores)[_NORMALISED]["recipe_text"]), "note": "edited"}
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (changed, *_NORMALISED),
        )
    edited = _rows(stores)[_NORMALISED]

    assert run_restore_recipes(datasets=stores.store, run_id=run_id) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (refused,) = [line for line in lines if line["event"] == "datasets_recipe_restore_row_refused"]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_restored"]
    assert {key: refused[key] for key in ("spec_id", "content_version", "reason")} == {
        "spec_id": _NORMALISED[0],
        "content_version": _NORMALISED[1],
        "reason": "changed_since_run",
    }
    assert (summary["restored"], summary["refused"]) == (2, 1)
    rows = _rows(stores)
    assert rows[_NORMALISED] == edited
    assert rows[_SUPERSEDED] == before[_SUPERSEDED]

    assert run_restore_recipes(datasets=stores.store, run_id=run_id, force=True) == 0
    assert _restored(capsys) == {
        "preimages": 3,
        "restored": 1,
        "forced": 1,
        "already_restored": 2,
        "refused": 0,
    }
    assert _rows(stores) == before


def test_a_restore_leaves_a_row_whose_old_replay_key_another_live_row_holds(
    capsys: pytest.CaptureFixture[str],
):
    stores = Stores()
    _seed(stores)
    before = _rows(stores)
    run_id = _swept(stores, capsys)
    swept = _rows(stores)
    old_key = before[_NORMALISED]["replay_key"]
    assert swept[_NORMALISED]["replay_key"] != old_key
    with stores.store.transaction() as tx:
        recipe = tx.fetch_one(
            "SELECT recipe FROM datasets.frame_recipe WHERE subject_id = %s", (_SKIPPED[0],)
        )
    assert recipe is not None
    _store_recipe(stores, "ops_taker", "ocv_taker", {**recipe["recipe"], "replay_key": old_key})

    assert run_restore_recipes(datasets=stores.store, run_id=run_id, pair=_NORMALISED) == 1

    refused = _line(capsys, "datasets_recipe_restore_row_refused")
    assert {key: refused[key] for key in ("spec_id", "reason", "holder")} == {
        "spec_id": _NORMALISED[0],
        "reason": "replay_key_held",
        "holder": "ops_taker@ocv_taker",
    }
    assert _rows(stores)[_NORMALISED] == swept[_NORMALISED]


# The pairs of a key chain or cycle, in the order a restore reads them.
_LINKED = (("ops_a", "ocv_a"), ("ops_b", "ocv_b"), ("ops_c", "ocv_c"))


type _Rows = Callable[[Stores], dict[tuple[str, str], dict[str, Any]]]


def _swept_chain(
    stores: Stores, monkeypatch: pytest.MonkeyPatch, *, mover_first: bool, rows: _Rows = _rows
) -> tuple[str, dict[tuple[str, str], dict[str, Any]]]:
    """Sweep two rows so that one moves off its key K1 and the other takes K1, the mover first
    in the order a restore reads or second, and return the run id and the rows as `rows` reads
    them before the run."""
    mover, taker = _LINKED[:2] if mover_first else _LINKED[1::-1]
    moved = _kind_recipe(stores, [_legacy_root(_PLACE, ["observationAbout_type"])], pair=mover)
    _kind_recipe(stores, [_legacy_root(_PLACE, ["observationAbout_label"])], pair=taker)
    before = rows(stores)
    body = {key: value for key, value in moved.items() if key not in _HASHES}
    real = normal_form.normalised_recipe

    def scripted(recipe: Mapping[str, Any], **kwargs: Any) -> Any:
        # The mover takes a key of its own, and the taker's rewrite is the mover as stored.
        rewrite = (
            {**body, "execution_identity": "engine-2"}
            if recipe["replay_key"] == moved["replay_key"]
            else body
        )
        return dataclasses.replace(real(recipe, **kwargs), recipe=rewrite, rewritten=True)

    monkeypatch.setattr(normal_form, "normalised_recipe", scripted)
    assert _run(stores) == 0
    monkeypatch.setattr(normal_form, "normalised_recipe", real)
    swept = _rows(stores)
    assert swept[taker]["replay_key"] == before[mover]["replay_key"]
    assert swept[mover]["replay_key"] != before[mover]["replay_key"]
    with stores.store.transaction() as tx:
        (row,) = tx.fetch_all("SELECT DISTINCT run_id FROM datasets.frame_recipe_preimage", ())
    return row["run_id"], before


def _cycle(stores: Stores, run_id: str) -> None:
    """Store three rows and a pre-image of each under `run_id` whose old replay key is the one
    the next row holds now, the last row's the first's, so each row waits on the next."""
    for columns, pair in zip(
        ([], ["observationAbout_type"], ["observationAbout_label"]), _LINKED, strict=True
    ):
        _kind_recipe(stores, [_legacy_root(_PLACE, columns)], pair=pair)
    keys = [_rows(stores)[pair]["replay_key"] for pair in _LINKED]
    with stores.store.transaction() as tx:
        for pair, old_key in zip(_LINKED, keys[1:] + keys[:1], strict=True):
            tx.execute(
                "INSERT INTO datasets.frame_recipe_preimage (run_id, run_at, subject_id, "
                "content_version, schema_version, recipe, normal_form_hash, replay_key, "
                "superseded_at, swept_recipe, swept_normal_form_hash, swept_replay_key, "
                "swept_superseded_at) SELECT %s, recorded_at, subject_id, content_version, 1, "
                "recipe, normal_form_hash, %s, superseded_at, recipe, normal_form_hash, "
                "replay_key, superseded_at FROM datasets.frame_recipe "
                "WHERE subject_id = %s AND content_version = %s",
                (run_id, old_key, *pair),
            )


def _refusals(capsys: pytest.CaptureFixture[str]) -> list[tuple[str, str, str]]:
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    return [
        (line["spec_id"], line["reason"], line["holder"])
        for line in lines
        if line["event"] == "datasets_recipe_restore_row_refused"
    ]


@pytest.mark.parametrize("mover_first", [True, False], ids=["mover-first", "taker-first"])
def test_a_restore_gives_back_a_key_the_run_moved_from_one_row_to_another(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, mover_first: bool
):
    """A run moved one row off K1 and gave K1 to another. Whichever row the restore reads
    first, the mover waits until the taker is back on its own key, so one restore puts both
    back."""
    stores = Stores()
    run_id, before = _swept_chain(stores, monkeypatch, mover_first=mover_first)
    capsys.readouterr()

    assert run_restore_recipes(datasets=stores.store, run_id=run_id) == 0

    assert _restored(capsys) == {
        "preimages": 2,
        "restored": 2,
        "forced": 0,
        "already_restored": 0,
        "refused": 0,
    }
    assert _rows(stores) == before


def test_a_restore_refuses_every_row_of_a_key_cycle(capsys: pytest.CaptureFixture[str]):
    """Three rows each wait on the key the next holds, so no pass restores one: each is refused
    as `replay_key_held` naming the next, and every row is left as it is."""
    stores = Stores()
    _cycle(stores, "run_cycle")
    before = _rows(stores)

    assert run_restore_recipes(datasets=stores.store, run_id="run_cycle") == 3

    assert _refusals(capsys) == [
        ("ops_a", "replay_key_held", "ops_b@ocv_b"),
        ("ops_b", "replay_key_held", "ops_c@ocv_c"),
        ("ops_c", "replay_key_held", "ops_a@ocv_a"),
    ]
    assert _rows(stores) == before


def test_a_failed_sweep_transaction_leaves_no_preimage(monkeypatch: pytest.MonkeyPatch):
    """The pre-images ride in the sweep's transaction, so a write that fails after the first
    row's leaves neither that row's rewrite nor its pre-image."""
    stores = Stores()
    _seed(stores)
    before = _rows(stores)
    real = upgrades.write_upgrade
    calls: list[str] = []

    def failing(tx: Any, plan: Any, **kwargs: Any) -> Any:
        calls.append(plan.pair)
        if len(calls) == 2:
            raise RuntimeError("the store went away")
        return real(tx, plan, **kwargs)

    monkeypatch.setattr(upgrades, "write_upgrade", failing)

    with pytest.raises(RuntimeError):
        _run(stores)

    assert len(calls) == 2
    assert _preimages(stores) == []
    assert _rows(stores) == before


def test_a_restore_of_a_run_holding_no_preimage_is_refused(capsys: pytest.CaptureFixture[str]):
    stores = Stores()
    _seed(stores)

    assert run_restore_recipes(datasets=stores.store, run_id="0" * 32) == 1

    line = _line(capsys, "datasets_recipes_restore_no_preimage")
    assert (line["reason"], line["pair"]) == ("preimage_not_held", None)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--run", "r1"], {"run_id": "r1", "pair": None, "force": False}),
        (
            ["--run", "r1", "--pair", "ops_a@ocv_a", "--force"],
            {"run_id": "r1", "pair": ("ops_a", "ocv_a"), "force": True},
        ),
    ],
    ids=["run", "pair-forced"],
)
def test_restore_recipes_exits_non_zero_when_it_refuses_a_row(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: dict[str, Any]
):
    ran: list[dict[str, Any]] = []

    def run(**kwargs: Any) -> int:
        ran.append(kwargs)
        return 1

    monkeypatch.setattr(restore, "run_restore_recipes", run)
    monkeypatch.setattr(descriptions, "shared_pool", lambda: None)
    monkeypatch.setattr(restore, "shared_pool", lambda: None)
    monkeypatch.setattr(references, "shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "shared_pool", lambda: None)
    monkeypatch.setattr(descriptions, "close_shared_pool", lambda: None)
    monkeypatch.setattr(restore, "close_shared_pool", lambda: None)
    monkeypatch.setattr(references, "close_shared_pool", lambda: None)
    monkeypatch.setattr(render_ahead, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)

    assert main(["restore-recipes", *argv]) == 1
    (kwargs,) = ran
    assert {key: kwargs[key] for key in expected} == expected


@pytest.mark.parametrize("argv", [[], ["--run", "r1", "--pair", "ops_a"]], ids=["no-run", "pair"])
def test_restore_recipes_refuses_a_flag_it_cannot_read(argv: list[str]):
    with pytest.raises(SystemExit) as exited:
        main(["restore-recipes", *argv])

    assert exited.value.code == 2


# The pairs `_seed_left_out` stores, by what the re-key makes of each.
_FORMER = ("ops_former", "ocv_former")
_RETIRED = ("ops_retired", "ocv_retired")
_TWINNED = ("ops_twinned", "ocv_twinned")
_PRESENT = ("ops_present", "ocv_present")
_WRONG_KEY = ("ops_wrong_key", "ocv_wrong_key")
_WRONG_FORM = ("ops_wrong_form", "ocv_wrong_form")
_BLOCKED = ("ops_blocked", "ocv_blocked")
_HOLDER = ("ops_holder", "ocv_holder")
_NONE_LEFT_OUT = ("ops_whole", "ocv_whole")
_REKEYED = (_FORMER, _RETIRED, _TWINNED)


def _left_out(member: str | None, *, former: bool) -> dict[str, Any]:
    """A version 2 recipe of a sum leaving `member` out, or none, one level below its top node,
    under the key without what `member` covered when `former`, else the present one."""
    left_out = {
        "leave_out": [
            {
                "column": "reporter",
                "values": [member],
                "covered": {member: {"refs": ["country/FRA"], "group": True}},
            }
        ]
    }
    summed = _op("aggregate", {"frame_ref": _root(0)}, **({} if member is None else left_out))
    body = {
        "schema_version": 2,
        "tree": _op("compare", {"frame_ref": summed}),
        "roots": [_legacy_root(_PLACE, [])],
        "execution_identity": "engine-1",
    }
    normal, key = _hashes(body) if former else recipe_hashes(body)
    return {**body, "normal_form_hash": normal, "replay_key": key}


def _seed_left_out(stores: Stores) -> None:
    """Store a row for each outcome of the re-key, and one that leaves no member out."""
    _store_recipe(stores, *_FORMER, _left_out("g7", former=True))
    _store_recipe(stores, *_RETIRED, _left_out("dac", former=True))
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET superseded_at = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (stores.now, *_RETIRED),
        )
    _store_recipe(stores, *_TWINNED, _left_out("eu", former=True))
    _store_recipe(stores, *_PRESENT, _left_out("eu", former=False))
    _store_recipe(
        stores, *_WRONG_KEY, {**_left_out("g20", former=True), "replay_key": "rpk_" + "0" * 32}
    )
    _store_recipe(
        stores, *_WRONG_FORM, {**_left_out("oecd", former=True), "normal_form_hash": "rnf_0"}
    )
    _store_recipe(stores, *_BLOCKED, _left_out("un", former=True))
    whole = _left_out(None, former=True)
    taken = _left_out("un", former=False)["replay_key"]
    _store_recipe(stores, *_HOLDER, {**whole, "replay_key": taken})
    _store_recipe(stores, *_NONE_LEFT_OUT, whole)


def _rekeyed(capsys: pytest.CaptureFixture[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The summary, and the reason and holder of each row left, by `spec_id`."""
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_rekeyed"]
    skipped = {
        line["spec_id"]: (line["reason"], line.get("holder"))
        for line in lines
        if line["event"] == "datasets_recipe_rekey_skipped"
    }
    return summary, skipped


def test_a_rekey_gives_present_keys_and_a_restore_puts_the_former_ones_back(
    capsys: pytest.CaptureFixture[str],
):
    """A row is re-keyed only where its body gives its stored hashes without the coverage, a
    dry run counts the same and writes nothing, and a restore gives each row back whole."""
    stores = Stores()
    _seed_left_out(stores)
    before = _rows(stores)
    counts = {
        "recipes": 9,
        "leaving_out": 7,
        "rekeyed": 2,
        "superseded": 1,
        "current": 1,
        "unreproducible": 2,
        "replay_key_held": 1,
    }
    left = {
        _WRONG_KEY[0]: ("unreproducible", None),
        _WRONG_FORM[0]: ("unreproducible", None),
        _BLOCKED[0]: ("replay_key_held", "@".join(_HOLDER)),
    }

    assert run_rekey_left_out_recipes(datasets=stores.store, dry_run=True) == 3
    planned, skipped = _rekeyed(capsys)
    assert ({key: planned[key] for key in counts}, skipped) == (counts, left)
    assert planned["run_id"] is None
    assert (_rows(stores), _preimages(stores)) == (before, [])

    assert run_rekey_left_out_recipes(datasets=stores.store) == 3
    summary, skipped = _rekeyed(capsys)
    assert ({key: summary[key] for key in counts}, skipped) == (counts, left)
    after = _rows(stores)
    assert {pair for pair in before if after[pair] != before[pair]} == set(_REKEYED)
    for pair in _REKEYED:
        body = json.loads(after[pair]["recipe_text"])
        former = json.loads(before[pair]["recipe_text"])
        stored = (after[pair]["normal_form_hash"], after[pair]["replay_key"])
        assert stored == recipe_hashes(body) == (body["normal_form_hash"], body["replay_key"])
        assert body == {**former, "replay_key": body["replay_key"]}
    assert after[_FORMER]["superseded_at"] is None
    assert after[_RETIRED]["superseded_at"] == before[_RETIRED]["superseded_at"]
    assert after[_TWINNED]["superseded_at"] is not None

    assert run_rekey_left_out_recipes(datasets=stores.store) == 3
    again, _ = _rekeyed(capsys)
    assert (again["rekeyed"], again["superseded"], again["current"]) == (0, 0, 4)

    assert run_restore_recipes(datasets=stores.store, run_id=summary["run_id"]) == 0
    assert _restored(capsys)["restored"] == 3
    assert _rows(stores) == before


def test_a_rekey_writes_nothing_beside_a_row_it_cannot_read(
    capsys: pytest.CaptureFixture[str],
):
    stores = Stores()
    _store_recipe(stores, *_FORMER, _left_out("g7", former=True))
    unread = _left_out("eu", former=True)
    del unread["execution_identity"]
    _store_recipe(stores, *_WRONG_FORM, unread)
    before = _rows(stores)

    assert run_rekey_left_out_recipes(datasets=stores.store) == 1

    refused = _line(capsys, "datasets_recipes_rekey_refused")
    assert refused["unreadable"] == [{"pair": "@".join(_WRONG_FORM), "error": "KeyError"}]
    assert (_rows(stores), _preimages(stores)) == (before, [])


@pytest.mark.parametrize(("argv", "left"), [([], 0), (["--dry-run"], 1)], ids=["run", "dry-run"])
def test_rekey_left_out_recipes_exits_non_zero_when_it_leaves_a_row(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], left: int
):
    ran: list[bool] = []

    def run(*, datasets: Any, dry_run: bool) -> int:
        ran.append(dry_run)
        return left

    monkeypatch.setattr(restore, "run_rekey_left_out_recipes", run)
    monkeypatch.setattr(restore, "shared_pool", lambda: None)
    monkeypatch.setattr(restore, "close_shared_pool", lambda: None)

    assert main(["rekey-left-out-recipes", *argv]) == left
    assert ran == [bool(argv)]
