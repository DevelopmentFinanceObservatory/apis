"""`maintenance normalise-recipes`: a recipe stored at schema version 1 outside the canonical
form, such as with its root columns or `groupby.by` out of order, gets the recipe, hashes and
schema version 2 the analysis route stores for the same tree, in one transaction of the SQLite
dataset store double, and the card revisions drawing its frame are left as they are in the
Presentation store fake."""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, get_args

import pytest
import rfc8785

from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_analysis_engine.spec.op_spec import OpSpec, PinnedUnit
from dfo_analysis_engine.spec.recipe import (
    derived_nodes,
    normal_form,
    normal_form_hash,
    replay_key,
    root_identity,
)
from dfo_apis.datasets.analysis.recipes import forms
from dfo_apis.datasets.analysis.recipes import normal_form as recipes_normal_form
from dfo_apis.datasets.analysis.recipes import store as recipe_store
from dfo_apis.datasets.analysis.recipes.replay_verdict import Frozen, FrozenReason, replay_verdict
from dfo_apis.datasets.analysis.roots.frame_refs import frame_ref_under
from dfo_apis.datasets.analysis.runner.answers import (
    prepare_analysis,
    run_analysis,
    stored_answer,
)
from dfo_apis.datasets.analysis.runner.computing import (
    compute_analysis,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    RecipeNotMigrated,
)
from dfo_apis.datasets.identities.surgery import apply_scope_surgery
from dfo_apis.datasets.serving.heads.kinds.spec_id import served_identity
from dfo_apis.datasets.wire.models.mint import Scope
from dfo_apis.datasets.wire.models.publish import recipe_body_bytes
from dfo_apis.maintenance.cli import main
from dfo_apis.maintenance.recipes import restore, upgrades
from dfo_apis.maintenance.recipes.restore import run_normalise_recipes
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.dataset_records import snapshot
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests._json_fields import json_fields
from tests.apis.datasets._analysis_doubles import (
    AID,
    AID_V1,
    AID_V2,
    POPULATION,
    POPULATION_V1,
    Stores,
    aid_frame,
    dataset,
    source,
    step,
)
from tests.apis.datasets.doors.computed.test_recipe_door import _AUTH_HEADERS as _DOOR_HEADERS
from tests.apis.datasets.doors.computed.test_recipe_door import (
    _CONTENT_VERSION as _DOOR_CONTENT_VERSION,
)
from tests.apis.datasets.doors.computed.test_recipe_door import _SPEC_ID as _DOOR_SPEC_ID
from tests.apis.datasets.doors.computed.test_recipe_door import _Deps as _DoorDeps
from tests.apis.presentation.store.conftest import FakePresentationStore
from tests.data_tools.indexes.code_index.aid_identity import (
    AID_TYPE,
    IMPUTED_PROVENANCE,
    imputed_education_aid_identity,
)

# Every flow enrichment column, out of order: a flow root's request the run only sorts.
_COLUMNS = [
    "party_whole",
    "party_kind",
    "party_class",
    "financingRecipient_type",
    "financingProvider_type",
]
_BY = ["time_period", "origin"]


def _summed(rendering: dict[str, Any]) -> dict[str, Any]:
    return step(
        "aggregate",
        {**dataset(AID, AID_V1), "rendering": rendering},
        aggregation="sum",
        group_by=["destination"],
    )


_SUMMED = _summed({"columns": _COLUMNS})


def _stored(stores: Stores) -> list[dict[str, Any]]:
    with stores.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT subject_id, content_version, normal_form_hash, replay_key, recipe "
            "FROM datasets.frame_recipe ORDER BY subject_id, content_version"
        )
    return [dict(row) for row in rows]


def _hashes(recipe: dict[str, Any]) -> tuple[str, str]:
    """The hashes of `recipe`, computed independently of the task under test."""
    normal = normal_form_hash(normal_form(recipe["tree"], recipe["roots"]))
    roots = [
        root_identity(r["dataset"], enrichment_stamp=r.get("enrichment_stamp"))
        for r in recipe["roots"]
    ]
    return normal, replay_key(
        normal_form_hash=normal,
        root_datasets=roots,
        execution_identities=[recipe["execution_identity"]],
    )


def _unsorted(recipe: dict[str, Any]) -> dict[str, Any]:
    """`recipe` as data-mcp stored it: its root columns and any `groupby.by` in the order a
    client sent them."""
    (root,) = recipe["roots"]
    assert root["options"]["columns"] == sorted(_COLUMNS)
    options: dict[str, Any] = {**root["options"], "columns": _COLUMNS}
    if "groupby" in options:
        assert options["groupby"]["by"] == sorted(_BY)
        options = {**options, "groupby": {**options["groupby"], "by": _BY}}
    old = {**recipe, "schema_version": 1, "roots": [{**root, "options": options}]}
    normal, key = _hashes(old)
    return {**old, "normal_form_hash": normal, "replay_key": key}


def _store_recipe(stores: Stores, spec_id: str, content_version: str, recipe: dict) -> None:
    """Hold `recipe` under the pair in place of any recipe stored there."""
    with stores.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.frame_recipe WHERE subject_id = %s AND content_version = %s",
            (spec_id, content_version),
        )
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
            "replay_key, recipe, recorded_at) VALUES (%s, %s, %s, %s, %s, %s)",
            (
                spec_id,
                content_version,
                recipe["normal_form_hash"],
                recipe["replay_key"],
                recipe,
                stores.now,
            ),
        )


def _hold_aid(stores: Stores) -> None:
    """Record the aid versions the doubles serve, holding both flow sides as `_COLUMNS` names
    them, so the run reads the roles their roots' flow columns follow."""
    for content_version in (AID_V1, AID_V2):
        if stores.snapshot_reader.read_version(AID, content_version) is None:
            _store_version(stores, AID, content_version, _roles_coverage(_ROLES[_FLOW]))


def _analysed(stores: Stores, tree: dict[str, Any] = _SUMMED) -> dict[str, Any]:
    """The recipe row the analysis route stores for `tree`, its aid versions recorded."""
    _hold_aid(stores)
    run_analysis(
        AnalysisRequest.model_validate({"tree": tree}),
        source=source(stores),
        stores=stores.analysis(),
    )
    (row,) = _stored(stores)
    return row


def _revision(spec_id: str, content_version: str, normal_hash: str, revision: int) -> dict:
    return {
        "revision": revision,
        "stored_intent": {"frame_ref": {"spec_id": spec_id, "content_version": content_version}},
        "frame_rendering": {"normal_form_hash": normal_hash},
    }


_OUTCOMES = (
    "normalised",
    "superseded",
    "unchanged",
    "unreproducible",
    "count_unrecorded",
    "root_unresolved",
    "scope_unverified",
    "anchor_undetermined",
    "basis_undetermined",
    "form_unreached",
    "replay_key_held",
    "over_size",
    "rolling_entry_invalid",
)
# Before every row the doubles record (`Stores.now`), so each reads as the runner's or a copy's.
_RUNNER_SINCE = datetime(2026, 1, 1, tzinfo=UTC)
# The members of every root request the analysis route writes.
_FRAME_LAYOUT = {"format": "parquet", "bundle": False, "layout": "frame"}
_COUNTS = (
    "normalised",
    "unchanged",
    "replay_key_held",
    "unreproducible",
    "over_size",
    "basis_undetermined",
)


def _summary(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    """The summary's counts, once its outcome counts are checked to add up to its recipes."""
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert sum(summary[key] for key in _OUTCOMES) == summary["recipes"], summary
    return {key: summary[key] for key in _COUNTS}


def _cards(presentation: FakePresentationStore) -> str:
    # A fake transaction replaces the state's mappings when it commits.
    return json.dumps(presentation.state.component_revisions, sort_keys=True)


def _upgraded(recipe: dict[str, Any]) -> dict[str, Any]:
    """`recipe` at schema version 2 under the hashes it gives, as the run writes a row."""
    body = {key: value for key, value in recipe.items() if key not in _HASHES}
    normal, key = _hashes(body)
    return {**body, "schema_version": 2, "normal_form_hash": normal, "replay_key": key}


def _rewritten(root: Mapping[str, Any], options: Mapping[str, Any]) -> dict[str, Any]:
    """`root` with its request rewritten to `options`, as the run writes it: the options it
    found, `null` read as `{}`, kept in `read_options` unless they are `options` already."""
    found = root.get("options")
    found = {} if found is None else found
    if found == options:
        return dict(root)
    return {**root, "options": dict(options), "read_options": found}


def _framed(recipe: dict[str, Any]) -> dict[str, Any]:
    """`recipe` with each root's options stating the frame-layout file, as the route's request
    for options stating the rendering alone states it."""
    roots = [_rewritten(root, {**_FRAME_LAYOUT, **root["options"]}) for root in recipe["roots"]]
    return {**recipe, "roots": roots}


@pytest.mark.parametrize(
    "rendering",
    [{"columns": _COLUMNS}, {"columns": _COLUMNS, "groupby": {"by": _BY, "op": "sum"}}],
    ids=["columns", "groupby"],
)
def test_a_recipe_stored_unsorted_gets_the_analysis_routes_recipe_and_its_cards_stay(
    capsys: pytest.CaptureFixture[str], rendering: dict[str, Any]
):
    """The run writes the route's own row, schema version 2 included, its root keeping the
    options it found in `read_options`, and moves no card: the render door reads a derived
    frame's identity from the recipe rows."""
    stores = Stores()
    analysed = _analysed(stores, _summed(rendering))
    assert analysed["recipe"]["schema_version"] == 2
    spec_id, content_version = analysed["subject_id"], analysed["content_version"]
    old = {**_unsorted(analysed["recipe"]), "schema_version": 1}
    _store_recipe(stores, spec_id, content_version, old)
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision(spec_id, content_version, old["normal_form_hash"], 1)
    ]
    cards = _cards(presentation)
    before = _stored(stores)
    counts = {
        "normalised": 1,
        "unchanged": 0,
        "replay_key_held": 0,
        "unreproducible": 0,
        "over_size": 0,
        "basis_undetermined": 0,
    }

    assert (_run(stores, presentation, dry_run=True), _summary(capsys)) == (0, counts)
    assert _stored(stores) == before

    assert (_run(stores, presentation), _summary(capsys)) == (0, counts)
    (row,) = _stored(stores)
    (found,) = old["roots"]
    (written,) = analysed["recipe"]["roots"]
    assert {key: row[key] for key in ("normal_form_hash", "replay_key", "recipe")} == {
        **{key: analysed[key] for key in ("normal_form_hash", "replay_key")},
        "recipe": {**analysed["recipe"], "roots": [_rewritten(found, written["options"])]},
    }
    assert _cards(presentation) == cards

    after = _stored(stores)
    assert _run(stores, presentation) == 0
    assert _summary(capsys) == {**counts, "normalised": 0}
    assert _stored(stores) == after


@pytest.mark.parametrize("reason", ["replay_key_held", "unreproducible"])
def test_a_recipe_it_cannot_normalise_safely_is_reported_and_left_as_it_is(
    capsys: pytest.CaptureFixture[str], reason: str
):
    stores = Stores()
    analysed = _analysed(stores)
    old = {**_unsorted(analysed["recipe"]), "schema_version": 1}
    if reason == "unreproducible":
        # A key computed over identities the stored recipe does not name.
        old = {**old, "replay_key": "rpk_" + "0" * 32}
    # The same tree stored unsorted under an earlier frame of its own.
    _store_recipe(stores, "ops_earlier", "ocv_earlier", old)
    if reason == "replay_key_held":
        # A version 2 holder whose body does not reproduce its hashes is no proof the two rows
        # store one recipe, so the earlier row is not retired beside it.
        holder = {**analysed["recipe"], "execution_identity": "engine-other"}
        _store_recipe(stores, analysed["subject_id"], analysed["content_version"], holder)
    if reason == "unreproducible":
        with stores.store.transaction() as tx:
            tx.execute(
                "DELETE FROM datasets.frame_recipe WHERE subject_id = %s",
                (analysed["subject_id"],),
            )
    before = _stored(stores)

    skipped = _run(stores)

    assert skipped == 1
    assert _summary(capsys) == {
        "normalised": 0,
        "unchanged": 0,
        "replay_key_held": int(reason == "replay_key_held"),
        "unreproducible": int(reason == "unreproducible"),
        "over_size": 0,
        "basis_undetermined": 0,
    }
    assert _stored(stores) == before


@pytest.mark.parametrize(
    ("op_spec", "at"),
    [
        pytest.param(
            lambda op_spec: {
                **op_spec,
                "parameters": {
                    **op_spec["parameters"],
                    "rolling": {"window_end": {"anchor": "latest", "offset": 0}},
                },
            },
            "tree.op_spec.parameters.rolling.window_end",
            id="rolling-entry-without-rule",
        ),
        pytest.param(
            lambda op_spec: {
                **op_spec,
                "parameters": {**op_spec["parameters"], "predicates": ["gte"]},
            },
            "tree.op_spec.parameters.predicates.0",
            id="predicate-not-an-object",
        ),
    ],
)
def test_a_recipe_whose_rolling_entry_does_not_parse_is_skipped_naming_where(
    capsys: pytest.CaptureFixture[str], op_spec: Callable[[dict], dict], at: str
):
    """A corrupt rolling entry, or a predicate that is no object, skips its recipe under
    `rolling_entry_invalid` alone, naming where, and leaves it as it is."""
    stores = Stores()
    analysed = _analysed(stores)
    tree = analysed["recipe"]["tree"]
    corrupt = {
        **analysed["recipe"],
        "schema_version": 1,
        "tree": {**tree, "op_spec": op_spec(tree["op_spec"])},
        "replay_key": "rpk_" + "c" * 32,
    }
    _store_recipe(stores, "ops_corrupt", "ocv_corrupt", corrupt)
    before = _stored(stores)

    skipped = _run(stores)

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert {key: skip.get(key) for key in ("spec_id", "reason", "reasons", "at")} == {
        "spec_id": "ops_corrupt",
        "reason": "rolling_entry_invalid",
        "reasons": ["rolling_entry_invalid"],
        "at": at,
    }
    assert "replay_key" not in skip
    assert (summary["recipes"], summary["rolling_entry_invalid"]) == (1, 1)
    assert sum(summary[key] for key in _OUTCOMES) == summary["recipes"]
    # The runner cannot walk the tree either (`replay_verdict`), so the row is frozen and
    # leaves the exit status alone.
    assert (skipped, skip["verdict"]) == (0, "frozen")
    assert _stored(stores) == before


def test_a_rewrite_that_keeps_its_own_replay_key_is_normalised(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    stores = Stores()
    analysed = _analysed(stores)
    old = _unsorted(analysed["recipe"])
    _store_recipe(stores, "ops_earlier", "ocv_earlier", {**old, "schema_version": 1})
    with stores.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.frame_recipe WHERE subject_id = %s", (analysed["subject_id"],)
        )
    # A rewrite the normal form ignores: the recipe's own row holds the key it computes.
    monkeypatch.setattr(
        upgrades, "recipe_hashes", lambda _: (old["normal_form_hash"], old["replay_key"])
    )
    monkeypatch.setattr(
        recipes_normal_form, "recipe_hashes", lambda _: (old["normal_form_hash"], old["replay_key"])
    )

    skipped = _run(stores)

    assert skipped == 0
    assert _summary(capsys)["normalised"] == 1
    (row,) = _stored(stores)
    assert row["recipe"]["roots"][0]["options"]["columns"] == sorted(_COLUMNS)
    assert row["replay_key"] == old["replay_key"]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            ["--dry-run", "--runner-since", "2026-01-01T00:00:00Z"],
            {"dry_run": True, "bases": [], "shared": []},
        ),
        (
            [
                "--runner-since",
                "2026-01-01T00:00:00+00:00",
                "--basis",
                "ops_a@ocv_a=donor",
                "--basis",
                "ops_b@ocv_b:unit=recipient",
                "--shared",
                "ops_c@ocv_c=true",
                "--shared",
                "ops_d@ocv_d=false",
            ],
            {
                "dry_run": False,
                "bases": [("ops_a@ocv_a", None, "donor"), ("ops_b@ocv_b", "unit", "recipient")],
                "shared": [("ops_c@ocv_c", True), ("ops_d@ocv_d", False)],
            },
        ),
    ],
    ids=["dry-run", "flags"],
)
def test_normalise_recipes_exits_non_zero_when_it_skips_a_recipe(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: dict[str, Any]
):
    ran: list[dict[str, Any]] = []

    def run(**kwargs: Any) -> int:
        ran.append(kwargs)
        return 1

    monkeypatch.setattr("dfo_apis.maintenance.recipes.restore.run_normalise_recipes", run)
    monkeypatch.setattr("dfo_apis.maintenance.descriptions.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.recipes.restore.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.references.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.render_ahead.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.upkeep.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.descriptions.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.recipes.restore.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.references.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.render_ahead.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.upkeep.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.presentation.store.provider.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.presentation.store.provider.close_shared_pool", lambda: None)

    assert main(["normalise-recipes", *argv]) == 1
    (kwargs,) = ran
    assert {key: kwargs[key] for key in expected} == expected
    assert kwargs["runner_since"] == _RUNNER_SINCE


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--runner-since", "2026-01-01T00:00:00"],
        ["--runner-since", "2026-01-01T00:00:00Z", "--basis", "ops_a@ocv_a=market"],
        ["--runner-since", "2026-01-01T00:00:00Z", "--basis", "ops_a=donor"],
        ["--runner-since", "2026-01-01T00:00:00Z", "--shared", "ops_a@ocv_a=yes"],
        ["--runner-since", "2026-01-01T00:00:00Z", "--shared", "ops_a=true"],
    ],
    ids=[
        "no-runner-since",
        "no-offset",
        "unknown-basis",
        "no-content-version",
        "unknown-mark",
        "shared-no-content-version",
    ],
)
def test_normalise_recipes_refuses_a_flag_it_cannot_read(argv: list[str]):
    with pytest.raises(SystemExit) as exited:
        main(["normalise-recipes", *argv])

    assert exited.value.code == 2


# Pins of a constant-price unit without its deflation basis.

_DAC = "spec_" + "d" * 32
_IDS = "spec_" + "e" * 32
_POP = "spec_" + "f" * 32
_UNRECORDED = "spec_" + "0" * 32
_UNKNOWN_RECIPE = "spec_" + "1" * 32
_NO_DEFLATOR_ROLE = "spec_" + "2" * 32
# A root whose version the store does not hold.
_UNHELD = "spec_" + "3" * 32
_CV = "cv_" + "9" * 32
_CONSTANT = {"currency": "NGN", "prices": "constant", "base_year": 2024}
# What each root's mint converted: the recipe and the declared roles of each series.
_ROOT_SERIES: dict[str, tuple[str | None, list[tuple[str, str]]]] = {
    _DAC: ("ConversionRecipeDAC", [("financingProvider", "country/DEU")]),
    _IDS: ("ConversionRecipeIDS", [("financingRecipient", "country/NGA")]),
    _POP: (None, []),
    _UNRECORDED: ("", []),
    _UNKNOWN_RECIPE: ("ConversionRecipeRetired", [("financingProvider", "country/DEU")]),
    # The IDS recipe deflates on the recipient alone.
    _NO_DEFLATOR_ROLE: ("ConversionRecipeIDS", [("financingProvider", "country/DEU")]),
}


def _store_root(stores: Stores, spec_id: str) -> None:
    """Record the version `_CV` of the root `spec_id` as its mint stores it: a constant-price
    unit request and one conversion record per series (`_ROOT_SERIES`), `_POP` asking no unit
    and `_UNRECORDED` storing no series record."""
    recipe_id, roles = _ROOT_SERIES[spec_id]
    unit = {} if recipe_id is None else {"unit": {"request": _CONSTANT}}
    series = None
    if recipe_id:
        series = [
            {
                "stat_var": "dcid:Amount",
                "roles": [list(pair) for pair in roles],
                "recipe_id": recipe_id,
                "table_provenance_id": "dcid:Tables",
                "exchange_rate_table_version": "rates",
                "deflator_table_version": "deflators",
                "fallback_count": 0,
                "fallback_examples": [],
                "projected_count": 0,
                "projected_examples": [],
            }
        ]
    with stores.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at, prepared_at, definition, coverage, "
            "citation, trace, warnings, series_conversions) "
            "VALUES (%s, 'spec', %s, 1, '{}', %s, %s, %s, %s, '{}', '{}', '[]', %s)",
            (
                spec_id,
                _CV,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                json.dumps({"identity": {"facets": unit}}),
                # Both flow sides, so the run reads the roles a flow root's columns follow.
                json.dumps(_roles_coverage(_ROLES[_FLOW])),
                None if series is None else json.dumps(series),
            ),
        )


def _root(index: int) -> dict[str, Any]:
    return {"frame": {"spec_id": "spec_frame", "content_version": "cv_frame"}, "root": index}


def _op(verb: str, inputs: dict[str, Any], **parameters: Any) -> dict[str, Any]:
    """A derived node of `verb` over `inputs`, its slots also named in its parameters. An
    `aggregate` node sums unless `parameters` name its aggregation, so the engine parses it."""
    slots = {slot: {"spec_id": "ops_in", "content_version": "ocv_in"} for slot in inputs}
    if verb == "aggregate":
        parameters.setdefault("aggregation", "sum")
    return {
        "frame": {"spec_id": "ops_node", "content_version": "ocv_node"},
        "op_spec": {
            "identity_version": 1,
            "verb": verb,
            "frame_ref": slots.pop("frame_ref"),
            "parameters": {**slots, **parameters},
        },
        "inputs": inputs,
    }


def _pinned(
    stores: Stores,
    tree: dict[str, Any],
    roots: list[str],
    options: dict[str, Any] | None = None,
    *,
    replay_key: str | None = None,
) -> dict[str, Any]:
    """Store, under `ops_pinned`, the recipe of `tree` over the `_CV` versions of `roots`,
    each root with `options`, recording each root, and return it. `replay_key` replaces the
    key its hashes give."""
    for spec_id in dict.fromkeys(roots):
        if spec_id != _UNHELD:
            _store_root(stores, spec_id)
    recipe = {
        "tree": tree,
        "roots": [
            {
                "dataset": {"spec_id": spec_id, "content_version": _CV},
                "options": options or {"columns": ["observationAbout_type"]},
            }
            for spec_id in roots
        ],
        "execution_identity": "engine-1",
    }
    normal, key = _hashes(recipe)
    recipe = {**recipe, "normal_form_hash": normal, "replay_key": replay_key or key}
    _store_recipe(stores, "ops_pinned", "ocv_pinned", recipe)
    return recipe


def _with(unit: dict[str, Any], basis: str) -> dict[str, Any]:
    return {**unit, "deflation_basis": basis}


_COMPOSED = {"numerator": _CONSTANT, "denominator": {"stat_var": "dcid:Count_Person"}}


@pytest.mark.parametrize(
    ("tree", "roots", "migrated"),
    [
        (
            _op(
                "compare",
                {"frame_ref": _root(0), "right_frame_ref": _root(1)},
                left_unit=_CONSTANT,
                right_unit=_CONSTANT,
            ),
            [_DAC, _IDS],
            {"left_unit": _with(_CONSTANT, "donor"), "right_unit": _with(_CONSTANT, "recipient")},
        ),
        (
            _op(
                "share_of",
                {"frame_ref": _root(0), "denominator_frame_ref": _root(1)},
                numerator_unit=_CONSTANT,
                denominator_unit=_CONSTANT,
            ),
            [_IDS, _DAC],
            {
                "numerator_unit": _with(_CONSTANT, "recipient"),
                "denominator_unit": _with(_CONSTANT, "donor"),
            },
        ),
        (
            # The other side is a second slice of `frame_ref`.
            _op("compare", {"frame_ref": _root(0)}, right_unit=_CONSTANT),
            [_IDS],
            {"right_unit": _with(_CONSTANT, "recipient")},
        ),
        (
            # A composed unit's converted side takes the basis, its StatVar side stays.
            _op(
                "aggregate",
                {
                    "frame_ref": _op(
                        "quotient_of", {"frame_ref": _root(0), "denominator_frame_ref": _root(1)}
                    )
                },
                unit=_COMPOSED,
            ),
            [_DAC, _POP],
            {"unit": {**_COMPOSED, "numerator": _with(_CONSTANT, "donor")}},
        ),
    ],
    ids=["compare-sides", "share-of-sides", "second-slice", "composed"],
)
def test_a_pin_without_its_basis_gets_the_basis_of_the_roots_feeding_it(
    capsys: pytest.CaptureFixture[str],
    tree: dict[str, Any],
    roots: list[str],
    migrated: dict[str, Any],
):
    stores = Stores()
    old = _pinned(stores, tree, roots)
    before = _stored(stores)
    counts = {
        "normalised": 1,
        "unchanged": 0,
        "replay_key_held": 0,
        "unreproducible": 0,
        "over_size": 0,
        "basis_undetermined": 0,
    }

    assert (_run(stores, dry_run=True), _summary(capsys)) == (0, counts)
    assert _stored(stores) == before

    assert _run(stores) == 0
    (row,) = _stored(stores)
    parameters = row["recipe"]["tree"]["op_spec"]["parameters"]
    assert {name: parameters[name] for name in migrated} == migrated
    expected = _upgraded(_framed({**old, "tree": row["recipe"]["tree"]}))
    assert row["recipe"] == expected
    assert (row["normal_form_hash"], row["replay_key"]) == (
        expected["normal_form_hash"],
        expected["replay_key"],
    )
    assert expected["normal_form_hash"] != old["normal_form_hash"]
    capsys.readouterr()

    after = _stored(stores)

    assert _run(stores) == 0
    assert _summary(capsys)["normalised"] == 0
    assert _stored(stores) == after


_EVERY_BASIS = ["donor", "national", "recipient"]


def test_a_rewrite_past_the_recipe_bound_is_skipped_and_left_as_it_is(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """A recipe at the bound gains a pin's basis, which would store it past the bound."""
    stores = Stores()
    old = _pinned(stores, _op("compare", {"frame_ref": _root(0)}, right_unit=_CONSTANT), [_IDS])
    monkeypatch.setattr(recipes_normal_form, "MAX_RECIPE_BYTES", recipe_body_bytes(old))
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision("ops_pinned", "ocv_pinned", old["normal_form_hash"], 1)
    ]
    before = (_stored(stores), json.dumps(presentation.state.component_revisions))

    skipped = _run(stores, presentation)

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert (skipped, skip["reason"]) == (1, "over_size")
    assert {key: summary[key] for key in _COUNTS} == {
        "normalised": 0,
        "unchanged": 0,
        "replay_key_held": 0,
        "unreproducible": 0,
        "over_size": 1,
        "basis_undetermined": 0,
    }
    assert (_stored(stores), json.dumps(presentation.state.component_revisions)) == before


@pytest.mark.parametrize(
    ("roots", "inputs", "cause", "unread", "candidates"),
    [
        (
            [_DAC, _IDS],
            {"frame_ref": _root(0), "right_frame_ref": _root(1)},
            "several_bases",
            [],
            ["donor", "recipient"],
        ),
        ([_UNRECORDED], {"frame_ref": _root(0)}, "no_series_record", [_UNRECORDED], _EVERY_BASIS),
        ([_POP], {"frame_ref": _root(0)}, "no_basis", [], _EVERY_BASIS),
        # A root whose version cannot tell is named as unread, and the readable root's basis
        # is the one candidate.
        (
            [_DAC, _UNHELD],
            {"frame_ref": _root(0), "right_frame_ref": _root(1)},
            "root_unread",
            [_UNHELD],
            ["donor"],
        ),
        (
            [_UNKNOWN_RECIPE],
            {"frame_ref": _root(0)},
            "unknown_recipe",
            [_UNKNOWN_RECIPE],
            _EVERY_BASIS,
        ),
        (
            [_NO_DEFLATOR_ROLE],
            {"frame_ref": _root(0)},
            "no_single_deflator_role",
            [_NO_DEFLATOR_ROLE],
            _EVERY_BASIS,
        ),
    ],
    ids=[
        "two-bases",
        "no-series-record",
        "no-basis",
        "root-unread",
        "unknown-recipe",
        "no-single-deflator-role",
    ],
)
def test_a_pin_whose_roots_give_no_single_basis_is_listed_with_what_settles_it(
    capsys: pytest.CaptureFixture[str],
    roots: list[str],
    inputs: dict[str, Any],
    cause: str,
    unread: list[str],
    candidates: list[str],
):
    """The dry run lists the row with its pair and the pin, with every root feeding it, those
    whose version cannot tell, the cause and the bases a `--basis` may give it, and a real run
    leaves it at version 1. Given one of those bases, the run writes the row at version 2 with
    the pin naming it."""
    stores = Stores()
    # `unit` reads every root under its op-spec.
    old = _pinned(
        stores, _op("aggregate", {"frame_ref": _op("compare", inputs)}, unit=_CONSTANT), roots
    )
    before = _stored(stores)

    skipped = _run(stores, dry_run=True)

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert (skipped, {key: summary[key] for key in _COUNTS}) == (
        1,
        {
            "normalised": 0,
            "unchanged": 0,
            "replay_key_held": 0,
            "unreproducible": 0,
            "over_size": 0,
            "basis_undetermined": 1,
        },
    )
    assert {key: skip[key] for key in ("spec_id", "content_version", "reason", "pins")} == {
        "spec_id": "ops_pinned",
        "content_version": "ocv_pinned",
        "reason": "basis_undetermined",
        "pins": [
            {
                "pin": "unit",
                "roots": [f"{spec_id}@{_CV}" for spec_id in sorted(roots)],
                "unread_roots": [
                    {"root": f"{spec_id}@{_CV}", "cause": cause} for spec_id in unread
                ],
                "cause": cause,
                "candidate_bases": candidates,
            }
        ],
    }
    assert "--basis" in skip["settle"]
    assert "replay_key" not in skip
    assert _stored(stores) == before

    assert _run(stores) == 1
    capsys.readouterr()
    assert _stored(stores) == before

    assert _run(stores, bases=[("ops_pinned@ocv_pinned", "unit", candidates[-1])]) == 0
    assert _summary(capsys)["normalised"] == 1
    (row,) = _stored(stores)
    pin = row["recipe"]["tree"]["op_spec"]["parameters"]["unit"]
    assert pin == _with(_CONSTANT, candidates[-1])
    assert row["recipe"] == _upgraded(_framed({**old, "tree": row["recipe"]["tree"]}))


_PAIR = "ops_pinned@ocv_pinned"


@pytest.mark.parametrize(
    ("bases", "refusals"),
    [
        ([("ops_other@ocv_other", None, "donor")], ["pair_not_held"]),
        # The pins' roots deflated on the donor's and the recipient's prices alone.
        ([(_PAIR, None, "national")], ["basis_not_candidate"]),
        ([(_PAIR, "unit", "national")], ["basis_not_candidate"]),
        ([(_PAIR, "right_unit", "donor")], ["pin_not_held"]),
        # Either would settle the pin, and the run takes neither over the other.
        ([(_PAIR, None, "donor"), (_PAIR, None, "recipient")], ["pair_repeated"] * 2),
        ([(_PAIR, "unit", "donor"), (_PAIR, "unit", "recipient")], ["pair_repeated"] * 2),
        ([(_PAIR, None, "donor"), (_PAIR, "unit", "donor")], ["pair_repeated"] * 2),
    ],
    ids=[
        "pair-not-held",
        "basis-not-candidate",
        "pin-basis-not-candidate",
        "pin-not-held",
        "pair-repeated",
        "pin-repeated",
        "whole-and-by-pin",
    ],
)
def test_a_basis_the_run_cannot_apply_refuses_the_run_before_it_writes(
    capsys: pytest.CaptureFixture[str],
    bases: list[tuple[str, str | None, str]],
    refusals: list[str],
):
    stores = Stores()
    _pinned(
        stores,
        _op(
            "aggregate",
            {"frame_ref": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)})},
            unit=_CONSTANT,
        ),
        [_DAC, _IDS],
    )
    before = _stored(stores)

    assert _run(stores, bases=bases) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    events = {line["event"]: line for line in lines}
    assert events["datasets_recipes_normalise_refused"]["bases_refused"] == [
        {"pair": pair, **({} if pin is None else {"pin": pin}), "basis": basis, "reason": refusal}
        for (pair, pin, basis), refusal in zip(bases, refusals, strict=True)
    ]
    assert "datasets_recipes_normalised" not in events
    assert _stored(stores) == before


def test_a_basis_for_a_row_whose_pins_need_none_refuses_the_run(
    capsys: pytest.CaptureFixture[str],
):
    stores = Stores()
    _pinned(stores, _op("compare", {"frame_ref": _root(0)}, right_unit=_CONSTANT), [_IDS])

    assert _run(stores, bases={"ops_pinned@ocv_pinned": "donor"}) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (refused,) = [line for line in lines if line["event"] == "datasets_recipes_normalise_refused"]
    assert refused["bases_refused"][0]["reason"] == "basis_unneeded"


@pytest.mark.parametrize("sort", ["written", "unreproducible"])
def test_a_recipe_whose_pin_basis_is_undetermined_takes_one_outcome(
    capsys: pytest.CaptureFixture[str], sort: str
):
    """The sort of a root's options and the pin's basis are rewrites of one upgrade, and a
    recipe takes one outcome. With unsorted columns and a pin its roots give two bases, it is
    left whole as `basis_undetermined`, its line naming no replay key. A sort it cannot take
    leaves it under that reason, its line naming the pin too."""
    stores = Stores()
    tree = _op(
        "aggregate",
        {"frame_ref": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)})},
        unit=_CONSTANT,
    )
    # A key computed over identities the stored recipe does not name.
    stored_key = "rpk_" + "0" * 32 if sort == "unreproducible" else None
    options = {**_FRAME_LAYOUT, "columns": _COLUMNS}
    _pinned(stores, tree, [_DAC, _IDS], options=options, replay_key=stored_key)
    before = _stored(stores)

    skipped = _run(stores)

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert sum(summary[key] for key in _OUTCOMES) == summary["recipes"] == 1
    assert skipped == 1
    assert {key: summary[key] for key in _COUNTS} == {
        "normalised": 0,
        "unchanged": 0,
        "replay_key_held": 0,
        "unreproducible": int(sort == "unreproducible"),
        "over_size": 0,
        "basis_undetermined": int(sort == "written"),
    }
    reasons = ["unreproducible"] if sort == "unreproducible" else []
    assert {k: skip.get(k) for k in ("reasons", "replay_key")} == {
        "reasons": [*reasons, "basis_undetermined"],
        "replay_key": None,
    }
    assert [(pin["pin"], pin["cause"]) for pin in skip["pins"]] == [("unit", "several_bases")]
    assert _stored(stores) == before


# The `PinnedUnit` fields each op-spec model declares.
_PINS = {
    "AggregateOpSpec": ("unit",),
    "CompareOpSpec": ("left_unit", "right_unit"),
    "GrowthOpSpec": ("unit",),
    "RankOpSpec": ("unit",),
    "ShareOfOpSpec": ("numerator_unit", "denominator_unit"),
    "JoinOpSpec": ("left_unit", "right_unit"),
    "SumOfOpSpec": ("left_unit", "right_unit"),
    "QuotientOfOpSpec": ("numerator_unit", "denominator_unit"),
}


def test_every_unit_pin_of_an_op_spec_names_the_slot_feeding_it():
    """The migration rewrites the pins `_PINS` lists, and each names a frame slot the models
    that declare it hold, so a new `PinnedUnit` field fails here until it has one."""
    models = {model.__name__: model for model in get_args(get_args(OpSpec)[0])}
    declared = {
        name: tuple(
            n for n, field in model.model_fields.items() if field.annotation == PinnedUnit | None
        )
        for name, model in models.items()
    }

    assert {name: pins for name, pins in declared.items() if pins} == _PINS
    assert set(forms.PIN_SLOTS) == {pin for pins in _PINS.values() for pin in pins}
    for name, pins in _PINS.items():
        for pin in pins:
            slot = forms.PIN_SLOTS[pin]
            assert slot is None or slot in models[name].model_fields, (name, pin, slot)


# Root requests the analysis route would write otherwise, the legacy `kind` column first.

_FLOW = "spec_" + "4" * 32
_PLACE = "spec_" + "5" * 32
# A root whose stored coverage does not validate, so it cannot say its roles.
_NO_COVERAGE = "spec_" + "6" * 32
# A root whose version row holds no facts, so reading it raises `VersionFactsMissing`.
_NO_FACTS = "spec_" + "d" * 32
# A flow version holding one side, and one whose sides are spelt as the flow axes.
_RECIPIENT_SIDE = "spec_" + "9" * 32
_AXES = "spec_" + "c" * 32
_ROLES = {
    _FLOW: ["financingProvider", "financingRecipient", "years"],
    _PLACE: ["observationAbout", "years"],
    _RECIPIENT_SIDE: ["financingRecipient", "years"],
    _AXES: ["destination", "origin", "years"],
}
_KINDS = ["party_class", "party_kind", "party_whole"]
# The type column of each flow party role: the axis labels and the graph roles placed on them.
_EVERY_PARTY_TYPE = [
    f"{role}_type"
    for role in (
        "creditor",
        "debtor",
        "destination",
        "financingExtender",
        "financingProvider",
        "financingRecipient",
        "origin",
        "provider",
        "recipient",
        "source",
        "target",
    )
]


def _store_version(
    stores: Stores,
    spec_id: str,
    content_version: str,
    coverage: dict[str, Any],
    *,
    trace: dict[str, Any] | None = None,
    base: str | None = None,
) -> None:
    """Record the version `{spec_id, content_version}` with `coverage`, `trace` and no file,
    a collapse of `base` when one is given."""
    with stores.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at, prepared_at, definition, coverage, "
            "citation, trace, warnings, base_content_version, frame_summed) "
            "VALUES (%s, 'spec', %s, 1, '{}', %s, %s, '{}', %s, '{}', %s, '[]', %s, %s)",
            (
                spec_id,
                content_version,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                json.dumps(coverage),
                json.dumps(trace or {}),
                base,
                None if base is None else True,
            ),
        )


def _roles_coverage(roles: list[str]) -> dict[str, Any]:
    return {"rows": 1, "dimensions": [{"label": role, "count": 1} for role in roles]}


def _legacy_root(spec_id: str, columns: list[str], **options: Any) -> dict[str, Any]:
    """The mint record data-mcp's publish path copied of a root of the `_CV` version of
    `spec_id` read with `columns`: its frame named by the digest of the file it read, which it
    also carries, no enrichment stamp, and a count of two StatVars, already judged to state its
    own rendering, so the rendering marks leave it alone."""
    return {
        "schema_version": 1,
        "frame": {"spec_id": spec_id, "content_version": "cv_" + "7" * 32},
        "dataset": {"spec_id": spec_id, "content_version": _CV},
        "options": {**_FRAME_LAYOUT, **options, "columns": columns},
        "scope": {},
        "stat_var_count": 2,
        "artifact_digest": "8" * 64,
        "rendering_shared": False,
    }


def _kind_recipe(
    stores: Stores,
    roots: list[dict[str, Any]],
    *,
    unit: dict[str, Any] | None = None,
    pair: tuple[str, str] = ("ops_pinned", "ocv_pinned"),
) -> dict[str, Any]:
    """Store, under `pair`, a sum over `roots`, recording each root version in `_ROLES` and
    `_NO_COVERAGE` with no file, and `_NO_FACTS` with no facts, and return it. `unit` pins the
    sum's unit."""
    if _NO_FACTS in {root["dataset"]["spec_id"] for root in roots}:
        with stores.store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
                "schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, %s, %s)",
                (_NO_FACTS, _CV, json.dumps({"revision": "first"}), "2026-01-01T00:00:00+00:00"),
            )
    held = {root["dataset"]["spec_id"] for root in roots} & {*_ROLES, _NO_COVERAGE}
    for spec_id in sorted(held):
        if stores.snapshot_reader.read_version(spec_id, _CV) is None:
            coverage = {} if spec_id == _NO_COVERAGE else _roles_coverage(_ROLES[spec_id])
            _store_version(stores, spec_id, _CV, coverage)
    inputs = {"frame_ref": _root(0)} | ({"right_frame_ref": _root(1)} if len(roots) > 1 else {})
    pins = {} if unit is None else {"unit": unit}
    recipe = {
        "tree": _op("aggregate", {"frame_ref": _op("compare", inputs)}, **pins),
        "roots": roots,
        "execution_identity": "engine-1",
    }
    normal, key = _hashes(recipe)
    recipe = {**recipe, "normal_form_hash": normal, "replay_key": key}
    _store_recipe(stores, *pair, recipe)
    return recipe


def _kind_summary(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert sum(summary[key] for key in _OUTCOMES) == summary["recipes"], summary
    keys = ("recipes", "normalised", "unchanged", "kind_roots", "kind_recipes")
    widened = ("widened_roots", "widened_recipes")
    return {key: summary[key] for key in (*keys, "root_unresolved", "anchor_recipes", *widened)}


def _run(
    stores: Stores,
    presentation: Any = None,
    *,
    dry_run: bool = False,
    allow_moved_periods: bool = False,
    runner_since: datetime = _RUNNER_SINCE,
    bases: dict[str, Any] | Sequence[tuple[Any, ...]] = (),
    shared: Sequence[tuple[str, bool]] = (),
    accepts: Sequence[str] = (),
) -> int:
    return run_normalise_recipes(
        datasets=stores.store,
        presentation=FakePresentationStore() if presentation is None else presentation,
        runner_since=runner_since,
        dry_run=dry_run,
        allow_moved_periods=allow_moved_periods,
        # A pair's basis alone is the pair-wide form.
        bases=[
            (pair, None, basis) if len(flag) == 2 else flag
            for flag in (bases.items() if isinstance(bases, dict) else bases)
            for pair, basis in [(flag[0], flag[-1])]
        ],
        shared=shared,
        accepts=accepts,
    )


_FLOW_COLUMNS = sorted(_COLUMNS)


@pytest.mark.parametrize(
    ("roots", "options", "widened"),
    [
        (
            [
                _legacy_root(_FLOW, ["kind", "financingRecipient_type"]),
                _legacy_root(_PLACE, ["observationAbout_type"]),
            ],
            [{**_FRAME_LAYOUT, "columns": _FLOW_COLUMNS}, None],
            0,
        ),
        # A kind token beside a current one is listed once, and `groupby.by` is sorted.
        (
            [
                _legacy_root(
                    _FLOW,
                    ["party_kind", "kind"],
                    groupby={"by": ["time_period", "financingProvider"], "op": "sum"},
                )
            ],
            [
                {
                    **_FRAME_LAYOUT,
                    "columns": _FLOW_COLUMNS,
                    "groupby": {"by": ["financingProvider", "time_period"], "op": "sum"},
                }
            ],
            0,
        ),
        # A version holding no flow party role takes no kind columns, and lists none.
        ([_legacy_root(_PLACE, ["kind"])], [dict(_FRAME_LAYOUT)], 0),
        # A root the sort alone rewrites.
        ([_legacy_root(_FLOW, _COLUMNS)], [{**_FRAME_LAYOUT, "columns": _FLOW_COLUMNS}], 0),
        # The requests data-mcp's former replay widened on a flow root: no columns, a type
        # selection, and a bare `party_kind`.
        ([_legacy_root(_FLOW, [])], [{**_FRAME_LAYOUT, "columns": _FLOW_COLUMNS}], 1),
        (
            [_legacy_root(_FLOW, ["financingRecipient_type"])],
            [{**_FRAME_LAYOUT, "columns": _FLOW_COLUMNS}],
            1,
        ),
        ([_legacy_root(_FLOW, ["party_kind"])], [{**_FRAME_LAYOUT, "columns": _FLOW_COLUMNS}], 1),
        # Every kind column but one party type: the replay added the other side's.
        (
            [_legacy_root(_FLOW, ["financingRecipient_type", *_KINDS])],
            [{**_FRAME_LAYOUT, "columns": _FLOW_COLUMNS}],
            1,
        ),
        # A version holding one side gains that side's type column alone.
        (
            [_legacy_root(_RECIPIENT_SIDE, [])],
            [{**_FRAME_LAYOUT, "columns": ["financingRecipient_type", *_KINDS]}],
            1,
        ),
        # Sides spelt as the flow axes are flow party roles, as the mint door reads them.
        (
            [_legacy_root(_AXES, ["kind"])],
            [{**_FRAME_LAYOUT, "columns": ["destination_type", "origin_type", *_KINDS]}],
            0,
        ),
        # A version that cannot say its roles, whose rewrite is the sort on any it may hold:
        # its columns hold the type column of every flow party role the mint door admits.
        (
            [_legacy_root(_NO_COVERAGE, [*reversed(_EVERY_PARTY_TYPE), *_KINDS])],
            [{**_FRAME_LAYOUT, "columns": sorted([*_EVERY_PARTY_TYPE, *_KINDS])}],
            0,
        ),
        # A cut asking for kinds alone reads the three kind columns.
        (
            [_legacy_root(_FLOW, ["party_kind"], without_party_totals=True)],
            [{**_FRAME_LAYOUT, "columns": _KINDS, "without_party_totals": True}],
            1,
        ),
        # The replay widened every flow root, a label-only selection as any other.
        (
            [_legacy_root(_FLOW, ["financingRecipient_label"])],
            [{**_FRAME_LAYOUT, "columns": sorted(["financingRecipient_label", *_COLUMNS])}],
            1,
        ),
        # A selection of other role columns and labels keeps them and gains the enrichment.
        (
            [_legacy_root(_FLOW, ["financingProvider_label", "years_label"])],
            [
                {
                    **_FRAME_LAYOUT,
                    "columns": sorted(["financingProvider_label", "years_label", *_COLUMNS]),
                }
            ],
            1,
        ),
        # A cut whose columns are not kinds alone is widened as any other flow selection.
        (
            [_legacy_root(_FLOW, ["financingRecipient_label"], without_party_totals=True)],
            [
                {
                    **_FRAME_LAYOUT,
                    "columns": sorted(["financingRecipient_label", *_COLUMNS]),
                    "without_party_totals": True,
                }
            ],
            1,
        ),
    ],
    ids=[
        "flow-root",
        "beside-party-kind",
        "no-party-role",
        "sorted-only",
        "flow-no-columns",
        "flow-type-selection",
        "flow-bare-party-kind",
        "flow-one-party-type",
        "one-sided-no-columns",
        "axis-roles",
        "roles-unread-sorted",
        "flow-cut-kinds",
        "flow-label-only",
        "flow-other-labels",
        "flow-cut-labels",
    ],
)
def test_a_roots_request_is_rewritten_and_its_reading_kept(
    capsys: pytest.CaptureFixture[str],
    roots: list[dict[str, Any]],
    options: list[dict[str, Any] | None],
    widened: int,
):
    """Each root's options become the analysis route's request for them, and every other
    member, its reading, stays field for field, though its version holds no file."""
    stores = Stores()
    old = _kind_recipe(stores, roots)
    expected_roots = [
        root if new is None else _rewritten(root, new)
        for root, new in zip(roots, options, strict=True)
    ]
    expected = _upgraded({**old, "roots": expected_roots})
    before = _stored(stores)
    kinds = sum("kind" in root["options"]["columns"] for root in roots)
    counts = {
        "recipes": 1,
        "normalised": 1,
        "unchanged": 0,
        "kind_roots": kinds,
        "kind_recipes": int(kinds > 0),
        "root_unresolved": 0,
        "anchor_recipes": 0,
        "widened_roots": widened,
        "widened_recipes": int(widened > 0),
    }

    assert (_run(stores, dry_run=True), _kind_summary(capsys)) == (0, counts)
    assert _stored(stores) == before

    assert (_run(stores), _kind_summary(capsys)) == (0, counts)
    (row,) = _stored(stores)
    assert row["recipe"] == expected
    assert (row["normal_form_hash"], row["replay_key"]) == (
        expected["normal_form_hash"],
        expected["replay_key"],
    )
    assert expected["normal_form_hash"] != old["normal_form_hash"]

    after = _stored(stores)

    assert (_run(stores), _kind_summary(capsys)) == (
        0,
        dict.fromkeys(counts, 0),
    )
    assert _stored(stores) == after


_HASHES = ("normal_form_hash", "replay_key")


def test_a_rewritten_kind_recipes_hashes_name_its_new_request_and_its_old_reading():
    """The hashes of a rewritten one-root sum, computed here from their literal preimages
    (`dfo_analysis_engine.spec.recipe`)."""
    stores = Stores()
    _store_version(stores, _FLOW, _CV, _roles_coverage(_ROLES[_FLOW]))
    root = _legacy_root(_FLOW, ["kind"])
    recipe = {
        "tree": _op("aggregate", {"frame_ref": _root(0)}),
        "roots": [root],
        "execution_identity": "engine-1",
    }
    normal, key = _hashes(recipe)
    _store_recipe(
        stores,
        "ops_pinned",
        "ocv_pinned",
        {**recipe, "normal_form_hash": normal, "replay_key": key},
    )

    _run(stores)

    request = {**_FRAME_LAYOUT, "columns": _FLOW_COLUMNS}
    normal_form = {
        "identity_version": 1,
        "verb": "aggregate",
        "parameters": {"aggregation": "sum"},
        "inputs": {"frame_ref": {"spec_id": _FLOW, "rendering": request}},
    }
    digest = hashlib.sha256(
        rfc8785.dumps({"identity_version": "rnf1", "recipe": normal_form})
    ).hexdigest()
    expected_normal = "rnf_" + digest[:32]
    # The root's identity is its stored pair: it had no stamp and gains none.
    digest = hashlib.sha256(
        rfc8785.dumps(
            {
                "identity_version": "rpk1",
                "normal_form_hash": expected_normal,
                "roots": [{"spec_id": _FLOW, "content_version": _CV}],
                "execution_identities": ["engine-1"],
            }
        )
    ).hexdigest()
    (row,) = _stored(stores)
    assert (row["normal_form_hash"], row["replay_key"]) == (expected_normal, "rpk_" + digest[:32])
    assert row["recipe"]["roots"] == [_rewritten(root, request)]


def test_a_kind_recipe_gets_the_hashes_the_route_gives_the_same_request():
    """A recipe the analysis route stored for the kind columns, stored with the mint record
    data-mcp copied with the legacy token, is rewritten to the route's own request and
    hashes."""
    stores = Stores()
    # The aid frame's sides are `financingRecipient` and `origin`.
    request = ["party_whole", "origin_type", "party_kind", "financingRecipient_type", "party_class"]
    _store_version(stores, AID, AID_V1, _roles_coverage(["financingRecipient", "origin", "years"]))
    analysed = _analysed(stores, _summed({"columns": request}))
    (root,) = analysed["recipe"]["roots"]
    legacy = {
        **root,
        "options": {**root["options"], "columns": ["kind", "financingRecipient_type"]},
        "stat_var_count": 2,
        "rendering_shared": False,
    }
    old = {k: v for k, v in analysed["recipe"].items() if k not in _HASHES} | {
        "roots": [legacy],
        "schema_version": 1,
    }
    normal, key = _hashes(old)
    _store_recipe(
        stores,
        analysed["subject_id"],
        analysed["content_version"],
        {**old, "normal_form_hash": normal, "replay_key": key},
    )

    assert _run(stores) == 0
    (row,) = _stored(stores)
    assert (row["normal_form_hash"], row["replay_key"]) == (
        analysed["normal_form_hash"],
        analysed["replay_key"],
    )
    assert row["recipe"]["roots"] == [_rewritten(legacy, root["options"])]


@pytest.mark.parametrize(
    ("roots", "unit", "unresolved", "cause"),
    [
        (
            [
                _legacy_root(_UNHELD, ["kind"]),
                _legacy_root(_NO_COVERAGE, ["financingRecipient_type"]),
            ],
            None,
            [(_UNHELD, "roles_unread"), (_NO_COVERAGE, "roles_unread")],
            None,
        ),
        # Both data-mcp sides' type and kind columns: a version spelling its sides `origin`
        # and `destination` would gain their type columns.
        ([_legacy_root(_NO_COVERAGE, _COLUMNS)], None, [(_NO_COVERAGE, "roles_unread")], None),
        # A request the route's request cannot say.
        (
            [_legacy_root(_FLOW, ["kind"], format="csv")],
            None,
            [(_FLOW, "rendering_unparsed")],
            None,
        ),
        # The undetermined pin is named on the same line, under `pins`.
        (
            [_legacy_root(_FLOW, ["kind"]), _legacy_root(_UNHELD, ["kind"])],
            _CONSTANT,
            [(_UNHELD, "roles_unread")],
            "root_unread",
        ),
        # A version row holding no facts says no roles, no basis and no contributors.
        (
            [
                {
                    key: value
                    for key, value in _legacy_root(_NO_FACTS, ["kind"]).items()
                    if key != "rendering_shared"
                }
            ],
            _CONSTANT,
            [(_NO_FACTS, "roles_unread")],
            "root_unread",
        ),
    ],
    ids=[
        "roles-unread",
        "axis-sides-unread",
        "rendering-unparsed",
        "with-undetermined-pin",
        "version-without-facts",
    ],
)
def test_a_kind_root_it_cannot_rewrite_is_reported_and_left_as_it_is(
    capsys: pytest.CaptureFixture[str],
    roots: list[dict[str, Any]],
    unit: dict | None,
    unresolved: list[tuple[str, str]],
    cause: str | None,
):
    stores = Stores()
    old = _kind_recipe(stores, roots, unit=unit)
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision("ops_pinned", "ocv_pinned", old["normal_form_hash"], 1)
    ]
    before = (_stored(stores), json.dumps(presentation.state.component_revisions))

    skipped = _run(stores, presentation)

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert sum(summary[key] for key in _OUTCOMES) == summary["recipes"] == 1
    # A root the runner does not read, as a CSV request, freezes the row, which leaves the
    # exit status alone; every other row is one an operator may still settle.
    unread = any(root_cause == "rendering_unparsed" for _, root_cause in unresolved)
    assert (skipped, summary["root_unresolved"], summary["kind_roots"]) == (int(not unread), 1, 0)
    assert skip["verdict"] == ("frozen" if unread else "settleable")
    reasons = ["root_unresolved", *(["basis_undetermined"] if cause else [])]
    assert {key: skip.get(key) for key in ("reason", "reasons", "unresolved_roots")} == {
        "reason": "root_unresolved",
        "reasons": reasons,
        "unresolved_roots": [
            {"root": f"{spec_id}@{_CV}", "cause": root_cause} for spec_id, root_cause in unresolved
        ],
    }
    assert [pin["cause"] for pin in skip.get("pins", [])] == ([cause] if cause else [])
    assert "replay_key" not in skip
    assert (_stored(stores), json.dumps(presentation.state.component_revisions)) == before


@pytest.mark.parametrize("dry_run", [True, False])
def test_twins_that_normalise_to_one_replay_key_keep_the_first_and_retire_the_second(
    capsys: pytest.CaptureFixture[str], dry_run: bool
):
    """Two recipes whose requests differ only in order take one replay key once rewritten.
    The run writes the first at version 2 and finds the second's key held by that row of the
    same recipe, so it retires the second beside it; the dry run, the same transaction rolled
    back, says so too."""
    stores = Stores()
    first = _kind_recipe(
        stores,
        [_legacy_root(_PLACE, ["party_kind", "observationAbout_type"])],
        pair=("ops_first", "ocv_first"),
    )
    second = _kind_recipe(
        stores,
        [_legacy_root(_PLACE, ["observationAbout_type", "party_kind", "party_kind"])],
        pair=("ops_second", "ocv_second"),
    )
    assert first["replay_key"] != second["replay_key"]
    before = _stored(stores)

    assert _run(stores, dry_run=dry_run) == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert {key: summary[key] for key in ("normalised", "superseded", "replay_key_held")} == {
        "normalised": 1,
        "superseded": 1,
        "replay_key_held": 0,
    }
    if dry_run:
        assert _stored(stores) == before
        return
    rows = {row["subject_id"]: row for row in _stored(stores)}
    assert rows["ops_second"]["replay_key"] == rows["ops_first"]["replay_key"]
    assert stores.recipe_store.read_replay(replay_key=rows["ops_first"]["replay_key"]) == (
        recipe_store.ReplayedFrame(spec_id="ops_first", content_version="ocv_first")
    )


def test_options_naming_no_frame_layout_file_take_the_routes_request(
    capsys: pytest.CaptureFixture[str],
):
    """A root naming no `kind` whose options state no frame-layout member, which the runner
    reads as the bare frame-layout Parquet (`root_options.record_rendering`), takes the route's
    request for them: the frame-layout file stated, its columns sorted and listed once and
    `groupby.by` sorted (`root_options.canonical_options`)."""
    options = {
        "columns": ["b", "a", "a"],
        "groupby": {"by": ["time_period", "origin"], "op": "sum"},
    }
    stores = Stores()
    root = {**_legacy_root(_PLACE, []), "options": options}
    old = _kind_recipe(stores, [root])
    expected = {
        **_FRAME_LAYOUT,
        **options,
        "columns": ["a", "b"],
        "groupby": {"by": ["origin", "time_period"], "op": "sum"},
    }

    assert _run(stores) == 0
    assert _kind_summary(capsys)["normalised"] == 1
    (row,) = _stored(stores)
    assert row["recipe"] == _upgraded({**old, "roots": [_rewritten(root, expected)]})


def test_options_outside_the_routes_request_leave_the_row_frozen_at_version_1(
    capsys: pytest.CaptureFixture[str],
):
    """A root whose options name a member outside the route's request states a rendering the
    runner does not read (`root_options.record_rendering`), so the rewrite reaches no canonical
    form and the row stays as stored, frozen (`root_not_read`), which leaves the exit status
    alone."""
    options = {**_FRAME_LAYOUT, "pivot": "time_period", "columns": ["b", "a", "a"]}
    stores = Stores()
    root = {**_legacy_root(_PLACE, []), "options": options}
    old = _kind_recipe(stores, [root])
    before = _stored(stores)

    assert _run(stores) == 0

    lines = _lines(capsys)
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert {key: skip[key] for key in ("reason", "faults", "verdict", "frozen")} == {
        "reason": "form_unreached",
        "faults": ["root_not_read"],
        "verdict": "frozen",
        "frozen": "root_not_read",
    }
    assert (summary["left_frozen"], summary["left_settleable"]) == (1, 0)
    assert _stored(stores) == before
    assert old in [row["recipe"] for row in before]


@pytest.mark.parametrize(
    ("spec_id", "columns"),
    [
        (_RECIPIENT_SIDE, ["financingRecipient_type", *_KINDS]),
        (_FLOW, sorted(_COLUMNS)),
        # A label beside every flow enrichment column.
        (_FLOW, sorted(["financingRecipient_label", *_COLUMNS])),
    ],
    ids=["one-sided-full", "two-sided-full", "labels-and-full"],
)
def test_a_flow_request_the_replay_sends_as_it_is_stays(
    capsys: pytest.CaptureFixture[str], spec_id: str, columns: list[str]
):
    """A flow root's request holding every column the replay adds on its version replays as
    recorded, so the run leaves its recipe alone."""
    stores = Stores()
    old = _kind_recipe(stores, [_legacy_root(spec_id, columns)])

    assert _run(stores) == 0
    summary = _kind_summary(capsys)
    assert (summary["unchanged"], summary["widened_roots"]) == (1, 0)
    (row,) = _stored(stores)
    assert row["recipe"] == {**old, "schema_version": 2}


def test_a_non_flow_root_recorded_with_no_columns_stays(capsys: pytest.CaptureFixture[str]):
    """A root reading a version whose frame holds no flow party role with no columns reads its
    stored frame, as data-mcp's former replay sent it."""
    stores = Stores()
    root = {**_legacy_root(_PLACE, []), "options": dict(_FRAME_LAYOUT)}
    old = _kind_recipe(stores, [root])

    assert _run(stores) == 0
    summary = _kind_summary(capsys)
    assert (summary["unchanged"], summary["widened_roots"]) == (1, 0)
    (row,) = _stored(stores)
    assert row["recipe"] == {**old, "schema_version": 2}


def _supersede(stores: Stores, spec_id: str) -> None:
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET superseded_at = %s WHERE subject_id = %s",
            (stores.now, spec_id),
        )


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_superseded_twin_neither_claims_a_key_nor_is_held_out_of_one(
    capsys: pytest.CaptureFixture[str], dry_run: bool
):
    """A superseded and a live recipe of one computation both take its key: the replay key's
    unique index covers live rows alone, so the superseded row read first claims nothing."""
    stores = Stores()
    columns = ["party_kind", "observationAbout_type"]
    _kind_recipe(stores, [_legacy_root(_PLACE, columns)], pair=("ops_first", "ocv_first"))
    _kind_recipe(
        stores, [_legacy_root(_PLACE, [*columns, "party_kind"])], pair=("ops_second", "ocv_second")
    )
    _supersede(stores, "ops_first")

    assert _run(stores, dry_run=dry_run) == 0
    summary = _kind_summary(capsys)
    assert (summary["normalised"], summary["unchanged"]) == (2, 0)


def test_a_superseded_recipe_whose_new_key_a_live_row_holds_is_rewritten(
    capsys: pytest.CaptureFixture[str],
):
    stores = Stores()
    canonical = {**_FRAME_LAYOUT, "columns": ["observationAbout_type", "party_kind"]}
    live = _kind_recipe(
        stores,
        [{**_legacy_root(_PLACE, []), "options": canonical}],
        pair=("ops_live", "ocv_live"),
    )
    _kind_recipe(
        stores,
        [_legacy_root(_PLACE, ["party_kind", "observationAbout_type"])],
        pair=("ops_old", "ocv_old"),
    )
    _supersede(stores, "ops_old")

    assert _run(stores) == 0
    assert _kind_summary(capsys)["normalised"] == 1
    rows = {row["subject_id"]: row for row in _stored(stores)}
    assert rows["ops_old"]["replay_key"] == rows["ops_live"]["replay_key"] == live["replay_key"]


# Rolling trees naming no `anchor_roots`.

_LATEST = {"anchor": "latest", "offset": 0}
_RANKED = step(
    "rank",
    {**dataset(AID, AID_V1), "rendering": {"columns": _COLUMNS}},
    rank_by=["destination"],
    window_start=_LATEST,
    window_end=_LATEST,
    rolling={"population": [{"spec_id": AID, "bindings": {}}]},
)


def _routed(stores: Stores, request: dict[str, Any]) -> dict[str, Any]:
    """The recipe row the analysis route stores for `request`, alone in the store, its aid
    versions recorded."""
    _hold_aid(stores)
    with stores.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.frame_recipe", ())
    run_analysis(
        AnalysisRequest.model_validate(request), source=source(stores), stores=stores.analysis()
    )
    (row,) = _stored(stores)
    return row


# The anchor root names the root `_RANKED` reads, as data-mcp's rolling calls name it.
_ANCHOR = {**dataset(AID, AID_V1), "rendering": {"columns": _COLUMNS}}


def _stored_without_anchor_roots(stores: Stores, row: dict[str, Any]) -> dict[str, Any]:
    """Hold `row`'s recipe as the analysis route stored a rolling tree naming no
    `anchor_roots` before it gave such a tree its rolling roots, and return that row."""
    recipe = {key: value for key, value in row["recipe"].items() if key not in _HASHES}
    recipe["tree"] = {key: value for key, value in recipe["tree"].items() if key != "anchor_roots"}
    recipe["schema_version"] = 1
    normal, key = _hashes(recipe)
    recipe = {**recipe, "normal_form_hash": normal, "replay_key": key}
    _store_recipe(stores, row["subject_id"], row["content_version"], recipe)
    (stored,) = _stored(stores)
    return stored


def test_a_rolling_request_naming_no_anchor_roots_stores_the_recipe_of_one_naming_them():
    """The route gives a rolling tree naming no `anchor_roots` the roots its rolling periods
    are taken over, so a bare request and one naming those roots store one recipe."""
    stores = Stores()

    anchored = _routed(stores, {"tree": _RANKED, "anchor_roots": [_ANCHOR]})
    bare = _routed(stores, {"tree": _RANKED})

    assert bare["recipe"]["tree"]["anchor_roots"] == [
        {"frame": bare["recipe"]["roots"][0]["frame"], "root": 0}
    ]
    assert bare == anchored


def test_a_rolling_tree_naming_no_anchor_roots_gets_the_routes_anchor_roots(
    capsys: pytest.CaptureFixture[str],
):
    """A rolling recipe stored with no `anchor_roots` gets the ones a request naming the roots
    its rolling periods read stores, and the hashes of that request's recipe, and the bare
    request run again afterwards stores that recipe where the old one stood."""
    stores = Stores()
    anchored = _routed(stores, {"tree": _RANKED, "anchor_roots": [_ANCHOR]})
    bare = _stored_without_anchor_roots(stores, _routed(stores, {"tree": _RANKED}))
    assert bare["normal_form_hash"] != anchored["normal_form_hash"]
    before = _stored(stores)
    counts = {
        "recipes": 1,
        "normalised": 1,
        "unchanged": 0,
        "kind_roots": 0,
        "kind_recipes": 0,
        "root_unresolved": 0,
        "anchor_recipes": 1,
        "widened_roots": 0,
        "widened_recipes": 0,
    }

    assert (_run(stores, dry_run=True), _kind_summary(capsys)) == (0, counts)
    assert _stored(stores) == before

    assert (_run(stores), _kind_summary(capsys)) == (0, counts)
    (row,) = _stored(stores)
    assert {key: row[key] for key in ("normal_form_hash", "replay_key", "recipe")} == {
        key: anchored[key] for key in ("normal_form_hash", "replay_key", "recipe")
    }

    run_analysis(
        AnalysisRequest.model_validate({"tree": _RANKED}),
        source=source(stores),
        stores=stores.analysis(),
    )
    assert _stored(stores) == [row]


def test_the_route_accepts_a_stored_rolling_recipe_lacking_only_its_derived_anchor_roots():
    """A rolling recipe stored before the route gave a tree naming no `anchor_roots` its
    rolling roots names the frame the route now computes, so the same request runs against it
    and leaves the row as stored, for `normalise-recipes` to rewrite with its cards. The ref it
    answers names the stored row's hashes, which a replay finds."""
    stores = Stores()
    routed = _routed(stores, {"tree": _RANKED})
    bare = _stored_without_anchor_roots(stores, routed)
    assert "anchor_roots" not in bare["recipe"]["tree"]
    assert bare["replay_key"] != routed["replay_key"]

    result = run_analysis(
        AnalysisRequest.model_validate({"tree": _RANKED}),
        source=source(stores),
        stores=stores.analysis(),
    )

    assert _stored(stores) == [bare]
    (member,) = result.ref()["members"]
    assert member["spec"]["recipe"] == {
        "normal_form_hash": bare["normal_form_hash"],
        "replay_key": bare["replay_key"],
    }


def test_a_stored_row_whose_recipe_hashes_as_the_write_does_once_anchored_stands():
    """The write path compares hashes, as a repeat write does: a stored anchorless row over
    copied mint records with another `left_out` accepts the anchored write, returns as an
    identical write does, and keeps its row."""
    stores = Stores()
    anchored = _routed(stores, {"tree": _RANKED})
    recipe = {key: value for key, value in anchored["recipe"].items() if key not in _HASHES}
    tree = recipe["tree"]
    recipe["tree"] = {key: value for key, value in tree.items() if key != "anchor_roots"}
    recipe["roots"] = [
        {**root, "stat_var_count": 1, "artifact_digest": "8" * 64} for root in recipe["roots"]
    ]
    recipe["left_out"] = {"series": [], "count": 0}
    normal, key = _hashes(recipe)
    _store_recipe(
        stores,
        anchored["subject_id"],
        anchored["content_version"],
        {**recipe, "normal_form_hash": normal, "replay_key": key},
    )
    before = _stored(stores)

    created = stores.recipe_store.write_recipe(
        forms.RecipeRecord(
            spec_id=anchored["subject_id"],
            content_version=anchored["content_version"],
            normal_form_hash=anchored["normal_form_hash"],
            replay_key=anchored["replay_key"],
            body=anchored["recipe"],
        )
    )

    assert created == recipe_store.RecipeWritten(
        created=False, normal_form_hash=normal, replay_key=key
    )
    assert _stored(stores) == before


def test_the_runner_form_keeps_the_first_entry_of_an_anchor_root_named_twice():
    """Of two entries naming one root, the runner form keeps the first, as `with_root_index`
    does, so a write carrying that first entry and the row listing both place one entry."""
    stores = Stores()
    anchored = _routed(stores, {"tree": _RANKED})
    recipe = {key: value for key, value in anchored["recipe"].items() if key not in _HASHES}
    (anchor,) = recipe["tree"]["anchor_roots"]
    first = {**anchor, "label": "first"}
    second = {**anchor, "label": "second"}
    stored = {**recipe, "tree": {**recipe["tree"], "anchor_roots": [first, second]}}
    written = {**recipe, "tree": {**recipe["tree"], "anchor_roots": [first]}}

    assert forms.runner_form(stored) == forms.runner_form(written)
    assert forms.runner_form(stored)["tree"]["anchor_roots"] == [first]


@pytest.mark.parametrize(
    "stored", ["other-member", "root-options", "anchor-roots-subset", "anchor-roots-superset"]
)
def test_a_stored_recipe_differing_by_more_than_its_derived_anchor_roots_diverges(stored: str):
    stores = Stores()
    anchored = _routed(stores, {"tree": _RANKED})
    recipe = {key: value for key, value in anchored["recipe"].items() if key not in _HASHES}
    tree = recipe["tree"]
    body = anchored["recipe"]
    hashes = (anchored["normal_form_hash"], anchored["replay_key"])
    if stored == "root-options":
        unanchored = {key: value for key, value in tree.items() if key != "anchor_roots"}
        (root,) = recipe["roots"]
        options = {**root["options"], "columns": ["financingRecipient_type"]}
        recipe |= {"tree": unanchored, "roots": [{**root, "options": options}]}
    elif stored in ("anchor-roots-subset", "anchor-roots-superset"):
        (anchor,) = tree["anchor_roots"]
        (root,) = recipe["roots"]
        options = {**root["options"], "columns": ["financingRecipient_type"]}
        wide = {
            **recipe,
            "tree": {**tree, "anchor_roots": [anchor, {**anchor, "root": 1}]},
            "roots": [root, {**root, "options": options}],
        }
        if stored == "anchor-roots-superset":
            recipe = wide
        else:
            hashes = _hashes(wide)
            body = {**wide, "normal_form_hash": hashes[0], "replay_key": hashes[1]}
    else:
        unanchored = {key: value for key, value in tree.items() if key != "anchor_roots"}
        recipe |= {"tree": unanchored, "execution_identity": "engine-0"}
    normal, key = _hashes(recipe)
    _store_recipe(
        stores,
        anchored["subject_id"],
        anchored["content_version"],
        {**recipe, "normal_form_hash": normal, "replay_key": key},
    )

    with pytest.raises(recipe_store.RecipeDiverges):
        stores.recipe_store.write_recipe(
            forms.RecipeRecord(
                spec_id=anchored["subject_id"],
                content_version=anchored["content_version"],
                normal_form_hash=hashes[0],
                replay_key=hashes[1],
                body=body,
            )
        )


@pytest.mark.parametrize(
    ("stored_pins", "incoming_pin", "matches"),
    [
        (["file-a", "file-a"], "file-b", False),
        (["file-a"], "file-b", False),
        (["file-a", "file-a"], "file-a", True),
        ([None, None], "file-b", True),
    ],
)
def test_a_repeat_write_names_the_file_a_stored_root_pins(
    stored_pins: list[str | None], incoming_pin: str, matches: bool
):
    stores = Stores()
    anchored = _routed(stores, {"tree": _RANKED})
    recipe = {key: value for key, value in anchored["recipe"].items() if key not in _HASHES}
    (root,) = recipe["roots"]

    def pinned(file: str | None) -> dict[str, Any]:
        return root if file is None else {**root, forms.PINNED_FILE: file}

    stored = {**recipe, "roots": [pinned(file) for file in stored_pins]}
    incoming = {**recipe, "roots": [pinned(incoming_pin)]}
    stored_hashes = _hashes(stored)
    incoming_hashes = _hashes(incoming)

    same = forms.names_same_recipe(
        stored,
        stored_hashes=stored_hashes,
        record=forms.RecipeRecord(
            spec_id=anchored["subject_id"],
            content_version=anchored["content_version"],
            normal_form_hash=incoming_hashes[0],
            replay_key=incoming_hashes[1],
            body=incoming,
        ),
    )

    assert same is matches


def test_a_rolling_tree_whose_rolling_roots_the_engine_refuses_is_left_as_it_is(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    stores = Stores()
    _stored_without_anchor_roots(stores, _routed(stores, {"tree": _RANKED}))
    before = _stored(stores)

    def refused(tree: object) -> list[Any]:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail="a predicate must be an object"))

    monkeypatch.setattr(forms, "anchor_roots_of", refused)

    skipped = _run(stores)

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert skipped == 1
    assert {key: skip.get(key) for key in ("reason", "reasons", "anchor_cause", "cause")} == {
        "reason": "anchor_undetermined",
        "reasons": ["anchor_undetermined"],
        "anchor_cause": "rolling_roots_refused",
        "cause": None,
    }
    assert _stored(stores) == before


# Roots whose recorded options may be another request's (`maintenance._rendering_shared`).

_SHARED = "spec_" + "7" * 32
_SUM_BY = {"by": ["time_period", "origin"], "op": "sum"}
_LONG_BY = {"by": ["time_period", "e", "d", "c", "b"], "op": "sum"}


def _trace(*counts: int | None) -> dict[str, Any]:
    return {
        "resolved_stat_vars": [
            {"ref": f"dcid:sv{index}", "observation_count": count}
            for index, count in enumerate(counts)
        ]
    }


def _mint_copy(
    *, count: int | None = 1, groupby: dict[str, Any] | None = _SUM_BY, **members: Any
) -> dict[str, Any]:
    """A root a recipe copied from a data-mcp mint record of the `_CV` version of `_SHARED`,
    held under the version's own pair, as before data-mcp named a groupby."""
    options = {**_FRAME_LAYOUT, "columns": ["observationAbout_type"]}
    if groupby is not None:
        options["groupby"] = groupby
    dataset = {"spec_id": _SHARED, "content_version": _CV}
    return {
        "schema_version": 1,
        "frame": dict(dataset),
        "dataset": dataset,
        "options": options,
        "scope": {},
        "stat_var_count": count,
    } | members


def _named(root: dict[str, Any], *, by: list[str], digest: str | None = None) -> dict[str, Any]:
    """`root` with its frame held under the pair data-mcp names its options by, `by` as the
    order of the groupby's axes, with `digest` as the preimage's `artifact_digest`."""
    options = root["options"]
    preimage = {
        "columns": sorted(options["columns"]),
        "content_version": _CV,
        "groupby": {**options["groupby"], "by": by},
    }
    if digest is not None:
        preimage["artifact_digest"] = digest
    name = hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]
    return {**root, "frame": {"spec_id": _SHARED, "content_version": f"cv_{name}"}}


def _shared_summary(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    return {
        key: summary[key] for key in ("normalised", "unchanged", "shared_roots", "judged_roots")
    }


@pytest.mark.parametrize(
    ("root", "trace", "base", "shared"),
    [
        (_mint_copy(), _trace(5), None, True),
        # A record written before the count was kept.
        (_mint_copy(count=None), _trace(5), None, True),
        (_mint_copy(count=2), _trace(5), None, False),
        # A trace that counts nothing, which only the stored frame could resolve.
        (_mint_copy(), _trace(None, None), None, True),
        # A StatVar the trace resolved with no observations does not contribute.
        (_mint_copy(), _trace(5, 0), None, True),
        (_mint_copy(), _trace(5, 3), None, False),
        # A collapse of a raw version.
        (_mint_copy(), _trace(5), "cv_" + "b" * 32, False),
        # A pair that names the groupby, in the sorted order, the recorded order, or with
        # the file's digest.
        (_named(_mint_copy(), by=["origin", "time_period"]), _trace(5), None, False),
        (_named(_mint_copy(), by=["time_period", "origin"]), _trace(5), None, False),
        # A `by` too long for every order, named in its recorded one.
        (_named(_mint_copy(groupby=_LONG_BY), by=_LONG_BY["by"]), _trace(5), None, False),
        (
            _named(
                _mint_copy(artifact_digest="8" * 64), by=["origin", "time_period"], digest="8" * 64
            ),
            _trace(5),
            None,
            False,
        ),
        # A pair named without the groupby, by its columns alone.
        (
            _mint_copy(frame={"spec_id": _SHARED, "content_version": "cv_" + "a" * 32}),
            _trace(5),
            None,
            True,
        ),
        # A record holding no groupby: the sibling's may have.
        (_mint_copy(groupby=None), _trace(5), None, True),
    ],
    ids=[
        "single",
        "count-unkept",
        "count-two",
        "trace-uncounted",
        "empty-second",
        "two-contributing",
        "derived-version",
        "pair-names-sorted-by",
        "pair-names-recorded-by",
        "pair-names-recorded-long-by",
        "pair-names-digest",
        "pair-misses",
        "no-groupby",
    ],
)
def test_a_mint_copy_whose_rendering_its_pair_may_share_is_marked(
    capsys: pytest.CaptureFixture[str],
    root: dict[str, Any],
    trace: dict[str, Any],
    base: str | None,
    shared: bool,
):
    stores = Stores()
    if base is not None:
        _store_version(stores, _SHARED, base, _roles_coverage(_ROLES[_PLACE]), trace=trace)
    _store_version(stores, _SHARED, _CV, _roles_coverage(_ROLES[_PLACE]), trace=trace, base=base)
    _kind_recipe(stores, [root])

    assert _run(stores) == 0
    (row,) = _stored(stores)
    (stored,) = row["recipe"]["roots"]
    # The run also sorts the groupby's `by`, which the mark reads as recorded.
    request = ("options", "read_options")
    reading = {key: value for key, value in root.items() if key not in request}
    assert {key: value for key, value in stored.items() if key not in request} == {
        **reading,
        "rendering_shared": shared,
    }
    summary = _shared_summary(capsys)
    assert (summary["shared_roots"], summary["judged_roots"]) == (int(shared), 1)
    # The mark is a reading fact, which the normal form leaves out.
    unmarked = [{key: value for key, value in stored.items() if key != "rendering_shared"}]
    assert (row["normal_form_hash"], row["replay_key"]) == _hashes(
        {**row["recipe"], "roots": unmarked}
    )


def test_a_mint_copy_whose_version_is_not_held_is_listed_unmarked(
    capsys: pytest.CaptureFixture[str],
):
    """A copy's request takes the replay's columns, which its version's roles decide, so a
    copy on a version not held is listed as `roles_unread` and takes no mark."""
    stores = Stores()
    _kind_recipe(stores, [_mint_copy()])

    assert _run(stores, dry_run=True) == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert skip["unresolved_roots"] == [{"root": f"{_SHARED}@{_CV}", "cause": "roles_unread"}]
    assert (summary["root_unresolved"], summary["judged_roots"]) == (1, 0)


def test_a_runner_root_is_never_marked_whatever_its_members(
    capsys: pytest.CaptureFixture[str],
):
    """A root with no `stat_var_count` is the runner's, as is every root of a row recorded
    after the runner first wrote, so it is never judged, whatever members it holds."""
    stores = Stores()
    sorted_by = {"by": ["origin", "time_period"], "op": "sum"}
    copy = _mint_copy(groupby=sorted_by)
    runner = {key: value for key, value in copy.items() if key != "stat_var_count"}
    digested = {**runner, "artifact_digest": "8" * 64}
    _kind_recipe(stores, [runner, digested])

    assert _run(stores) == 0
    # The copy naming a file stays a root of its own (`recipe_store.root_merge_key`), so the
    # row is already in the form the run writes.
    assert _shared_summary(capsys) == {
        "normalised": 0,
        "unchanged": 1,
        "shared_roots": 0,
        "judged_roots": 0,
    }
    (row,) = _stored(stores)
    assert row["recipe"]["roots"] == [runner, digested]


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_row_from_before_the_count_is_listed_and_left_at_version_1(
    capsys: pytest.CaptureFixture[str], dry_run: bool
):
    """A row recorded before the runner first wrote whose roots carry no `stat_var_count` is a
    data-mcp row from before the count, whose copied roots the run cannot judge. A row of the
    same shape recorded after is the runner's and is written."""
    stores = Stores()
    sorted_by = {"by": ["origin", "time_period"], "op": "sum"}
    uncounted = {k: v for k, v in _mint_copy(groupby=sorted_by).items() if k != "stat_var_count"}
    _kind_recipe(stores, [uncounted])
    before = _stored(stores)

    skipped = _run(stores, dry_run=dry_run, runner_since=stores.now + timedelta(days=1))

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert (skipped, summary["count_unrecorded"], summary["judged_roots"]) == (1, 1, 0)
    assert {key: skip[key] for key in ("spec_id", "reason", "settle")} == {
        "spec_id": "ops_pinned",
        "reason": "count_unrecorded",
        "settle": upgrades.SETTLES[recipes_normal_form.RecipeSkip.COUNT_UNRECORDED],
    }
    assert _stored(stores) == before

    assert _run(stores, dry_run=dry_run, runner_since=stores.now) == 0
    capsys.readouterr()
    assert (_stored(stores) == before) is dry_run


@pytest.mark.parametrize("shared", [True, False])
def test_a_row_from_before_the_count_is_settled_by_the_mark_its_flag_gives(
    capsys: pytest.CaptureFixture[str], shared: bool
):
    """`--shared` gives a `count_unrecorded` row's roots their `rendering_shared` mark, and
    the row is written at version 2 with it, as a copy of a data-mcp mint record."""
    stores = Stores()
    _store_version(stores, _SHARED, _CV, _roles_coverage(_ROLES[_PLACE]), trace=_trace(3))
    sorted_by = {"by": ["origin", "time_period"], "op": "sum"}
    uncounted = {k: v for k, v in _mint_copy(groupby=sorted_by).items() if k != "stat_var_count"}
    old = _kind_recipe(stores, [uncounted])
    runner_since = stores.now + timedelta(days=1)

    assert _run(stores, runner_since=runner_since, shared=[("ops_pinned@ocv_pinned", shared)]) == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert (summary["count_unrecorded"], summary["shared_applied"]) == (0, 1)
    assert summary["frozen_recipes"] == int(shared)
    (row,) = _stored(stores)
    assert [root["rendering_shared"] for root in row["recipe"]["roots"]] == [shared]
    assert row["recipe"]["schema_version"] == 2
    assert forms.form_faults(row["recipe"]) == []
    assert row["recipe"]["normal_form_hash"] == old["normal_form_hash"]


@pytest.mark.parametrize(
    ("shared", "runner_days", "refusals"),
    [
        ([("ops_other@ocv_other", True)], 1, ["pair_not_held"]),
        # Recorded after the runner first wrote, the row is the runner's own.
        ([("ops_pinned@ocv_pinned", True)], 0, ["shared_unneeded"]),
        (
            [("ops_pinned@ocv_pinned", True), ("ops_pinned@ocv_pinned", False)],
            1,
            ["pair_repeated", "pair_repeated"],
        ),
    ],
    ids=["pair-not-held", "shared-unneeded", "pair-repeated"],
)
def test_a_shared_mark_the_run_cannot_apply_refuses_the_run_before_it_writes(
    capsys: pytest.CaptureFixture[str],
    shared: list[tuple[str, bool]],
    runner_days: int,
    refusals: list[str],
):
    stores = Stores()
    uncounted = {k: v for k, v in _mint_copy().items() if k != "stat_var_count"}
    _kind_recipe(stores, [uncounted])
    before = _stored(stores)

    runner_since = stores.now + timedelta(days=runner_days)
    assert _run(stores, runner_since=runner_since, shared=shared) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    events = {line["event"]: line for line in lines}
    assert events["datasets_recipes_normalise_refused"]["shared_refused"] == [
        {"pair": pair, "shared": mark, "reason": refusal}
        for (pair, mark), refusal in zip(shared, refusals, strict=True)
    ]
    assert "datasets_recipes_normalised" not in events
    assert _stored(stores) == before


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize(
    ("malformed", "error", "verdict"),
    [
        (
            lambda recipe: {
                **recipe,
                "tree": {**recipe["tree"], "inputs": {"frame_ref": _root(5)}},
            },
            "IndexError",
            "frozen",
        ),
        (
            lambda recipe: {**recipe, "roots": [{**recipe["roots"][0], "dataset": None}]},
            "TypeError",
            "frozen",
        ),
        (
            lambda recipe: {
                **recipe,
                "tree": _op("aggregate", {"frame_ref": _root(0)}, unit={"currency": 7}),
            },
            "FrameError",
            "frozen",
        ),
        # A jsonb row that is no object.
        (lambda recipe: [recipe], "TypeError", "frozen"),
        # A recipe holding no tree has no rolling entry to name (`rolling_entry_invalid`).
        (lambda recipe: {k: v for k, v in recipe.items() if k != "tree"}, "KeyError", "frozen"),
        # The rolling-entry check skips a tree the runner does not walk.
        (
            lambda recipe: {
                **recipe,
                "tree": {
                    **recipe["tree"],
                    "op_spec": {"verb": recipe["tree"]["op_spec"]["verb"]},
                },
            },
            "KeyError",
            "frozen",
        ),
    ],
    ids=[
        "root-index-out-of-range",
        "root-dataset-null",
        "pin-unparsed",
        "not-an-object",
        "no-tree",
        "op-spec-without-parameters",
    ],
)
def test_a_row_the_rewrite_cannot_read_is_listed_and_the_others_run(
    capsys: pytest.CaptureFixture[str], dry_run: bool, malformed: Any, error: str, verdict: str
):
    """One malformed row takes `form_unreached`, naming the class of what reading it raised,
    and stays as stored, while the run writes every other row. A body the runner cannot walk,
    or one holding an op-spec the engine does not parse, such as a pin that is no unit, is
    frozen (`body_unreadable`), which leaves the exit status alone."""
    stores = Stores()
    good = _kind_recipe(
        stores,
        [_legacy_root(_PLACE, ["kind", "observationAbout_type"])],
        pair=("ops_good", "ocv_good"),
    )
    bad = malformed(_kind_recipe(stores, [_legacy_root(_PLACE, ["kind"])]))
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
            (bad, "ops_pinned"),
        )

    assert _run(stores, dry_run=dry_run) == int(verdict == "settleable")

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert skip["spec_id"] == "ops_pinned"
    assert (skip["reasons"][-1], skip["error"], skip["verdict"]) == (
        "form_unreached",
        error,
        verdict,
    )
    assert (summary["recipes"], summary["normalised"]) == (2, 1)
    rows = {row["subject_id"]: row for row in _stored(stores)}
    assert rows["ops_pinned"]["recipe"] == bad
    assert (rows["ops_good"]["recipe"] == good) is dry_run


def test_a_judged_root_keeps_its_decision_so_a_second_run_changes_nothing(
    capsys: pytest.CaptureFixture[str],
):
    """The first run judges each mint-record copy from its options as stored and writes the
    decision. A flow root whose pair names its groupby under the legacy `kind` columns is
    marked false, though under its rewritten columns its pair names nothing; the second run
    reads both decisions and judges no root again."""
    stores = Stores()
    _store_version(stores, _SHARED, _CV, _roles_coverage(_ROLES[_FLOW]), trace=_trace(5))
    named = _named(
        {**_mint_copy(), "options": {**_mint_copy()["options"], "columns": ["kind"]}},
        by=["origin", "time_period"],
    )
    _kind_recipe(stores, [named], pair=("ops_named", "ocv_named"))
    _kind_recipe(stores, [_mint_copy()], pair=("ops_shared", "ocv_shared"))

    assert _run(stores) == 0
    summary = _shared_summary(capsys)
    assert (summary["shared_roots"], summary["judged_roots"]) == (1, 2)
    rows = {row["subject_id"]: row for row in _stored(stores)}
    (rewritten,) = rows["ops_named"]["recipe"]["roots"]
    assert rewritten["rendering_shared"] is False
    assert "kind" not in rewritten["options"]["columns"]
    assert rows["ops_shared"]["recipe"]["roots"][0]["rendering_shared"] is True
    after = _stored(stores)

    assert _run(stores) == 0
    assert _shared_summary(capsys) == {
        "normalised": 0,
        "unchanged": 0,
        "shared_roots": 0,
        "judged_roots": 0,
    }
    assert _stored(stores) == after


def test_data_mcps_sorted_name_is_frame_ref_under_with_no_format_or_sum_rule():
    """The pair the mark matches a groupby against is `frame_ref_under` with no render format
    and no sum rule when `by` is sorted and the preimage names no file."""
    columns = ["financingRecipient_type", "party_kind"]
    under = frame_ref_under(
        spec_id=_SHARED,
        content_version=_CV,
        columns=columns,
        groupby=_SUM_BY,
        without_party_totals=True,
        enrichment_stamp="stamp",
        render_format=None,
        sum_rule=None,
    )

    assert (
        recipes_normal_form.data_mcp_frame(
            spec_id=_SHARED,
            content_version=_CV,
            columns=columns,
            groupby={**_SUM_BY, "by": sorted(_SUM_BY["by"])},
            without_party_totals=True,
            enrichment_stamp="stamp",
            artifact_digest=None,
        )
        == under.model_dump()
    )


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_recipe_skipped_with_roots_pending_takes_no_marks_until_they_migrate(
    capsys: pytest.CaptureFixture[str], dry_run: bool
):
    """A mark records a migrated root, so a recipe whose roots the run cannot yet rewrite keeps
    them without one. Once the roots' roles read, the run judges the root from its options as
    stored and rewrites it in the same pass."""
    stores = Stores()
    root = {
        **_mint_copy(groupby={"by": ["origin", "time_period"], "op": "sum"}),
        "options": {**_FRAME_LAYOUT, "columns": ["financingRecipient_type"]},
    }
    _kind_recipe(stores, [root])
    before = _stored(stores)

    assert _run(stores, dry_run=dry_run) == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert {key: summary[key] for key in ("root_unresolved", "judged_roots")} == {
        "root_unresolved": 1,
        "judged_roots": 0,
    }
    assert _stored(stores) == before

    _store_version(stores, _SHARED, _CV, _roles_coverage(_ROLES[_RECIPIENT_SIDE]))
    assert _run(stores) == 0
    (row,) = _stored(stores)
    (migrated,) = row["recipe"]["roots"]
    assert migrated["rendering_shared"] is True
    assert migrated["options"]["columns"] == ["financingRecipient_type", *_KINDS]


def test_a_skipped_recipe_takes_no_marks(capsys: pytest.CaptureFixture[str]):
    """Marks are written with the rest of a row's upgrade or not at all, so a row skipped for
    stored hashes its recipe does not reproduce keeps its copied roots unjudged."""
    stores = Stores()
    # A rolling recipe stored anchorless over a copied mint record, under a replay key its
    # recipe does not give.
    bare = _stored_without_anchor_roots(stores, _routed(stores, {"tree": _RANKED}))
    pair = (bare["subject_id"], bare["content_version"])
    recipe = {key: value for key, value in bare["recipe"].items() if key not in _HASHES}
    recipe["roots"] = [{**root, "stat_var_count": 1} for root in recipe["roots"]]
    normal, _key = _hashes(recipe)
    _store_recipe(
        stores, *pair, {**recipe, "normal_form_hash": normal, "replay_key": "rpk_" + "0" * 32}
    )
    before = _stored(stores)

    assert _run(stores) == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    keys = ("unreproducible", "normalised", "judged_roots", "frozen_recipes")
    assert {key: summary[key] for key in keys} == {
        "unreproducible": 1,
        "normalised": 0,
        "judged_roots": 0,
        "frozen_recipes": 0,
    }
    assert _stored(stores) == before


def test_a_root_whose_definition_pins_one_stat_var_is_judged_false(
    capsys: pytest.CaptureFixture[str],
):
    """A version whose definition pins one StatVar holds it and no other in every version of
    its spec, so its summed and unsummed renderings never differ."""
    stores = Stores()
    with stores.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at, prepared_at, definition, coverage, "
            "citation, trace, warnings) "
            "VALUES (%s, 'spec', %s, 1, '{}', %s, %s, %s, %s, '{}', %s, '[]')",
            (
                _SHARED,
                _CV,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                json.dumps({"identity": {"shape": {"kind": "stat_var", "id": "Amount"}}}),
                json.dumps(_roles_coverage(_ROLES[_PLACE])),
                json.dumps(_trace(5)),
            ),
        )
    _kind_recipe(stores, [_mint_copy()])

    assert _run(stores) == 0
    (row,) = _stored(stores)
    assert row["recipe"]["roots"][0]["rendering_shared"] is False
    assert _shared_summary(capsys)["shared_roots"] == 0


def test_a_runner_root_with_no_columns_on_a_flow_version_stays(
    capsys: pytest.CaptureFixture[str],
):
    """The runner reads its own roots as they state their rendering, so only a copied mint
    record takes the flow enrichment data-mcp's former replay gave it."""
    stores = Stores()
    runner = {
        key: value
        for key, value in _legacy_root(_FLOW, []).items()
        if key not in ("stat_var_count", "artifact_digest", "rendering_shared")
    }
    runner["options"] = dict(_FRAME_LAYOUT)
    old = _kind_recipe(stores, [runner])

    assert _run(stores) == 0
    assert _kind_summary(capsys)["unchanged"] == 1
    (row,) = _stored(stores)
    assert row["recipe"] == {**old, "schema_version": 2}


def test_a_recipe_its_marks_alone_change_counts_unchanged_and_moves_no_card(
    capsys: pytest.CaptureFixture[str],
):
    stores = Stores()
    _store_version(stores, _SHARED, _CV, _roles_coverage(_ROLES[_PLACE]), trace=_trace(3))
    root = _mint_copy(groupby={"by": ["origin", "time_period"], "op": "sum"})
    old = _kind_recipe(stores, [root])
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision("ops_pinned", "ocv_pinned", old["normal_form_hash"], 1)
    ]
    cards = json.dumps(presentation.state.component_revisions, sort_keys=True)

    assert _run(stores, presentation) == 0
    assert _shared_summary(capsys) == {
        "normalised": 0,
        "unchanged": 1,
        "shared_roots": 1,
        "judged_roots": 1,
    }
    (row,) = _stored(stores)
    assert row["recipe"] == {
        **old,
        "schema_version": 2,
        "roots": [{**root, "rendering_shared": True}],
    }
    assert json.dumps(presentation.state.component_revisions, sort_keys=True) == cards


@pytest.mark.parametrize("mover_first", [True, False], ids=["mover-first", "claimer-first"])
@pytest.mark.parametrize("dry_run", [True, False])
def test_a_key_an_earlier_rewrite_frees_is_free_on_the_dry_run_too(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    dry_run: bool,
    mover_first: bool,
):
    """When one recipe moves from K1 to K2 and another's rewrite takes K1, the row taking K1
    waits for the row holding it, whatever the table order, so one run migrates both, and the
    dry run, the same transaction rolled back, counts the same."""
    stores = Stores()
    pairs = [("ops_a", "ocv_a"), ("ops_b", "ocv_b")]
    if not mover_first:
        pairs.reverse()
    first = _kind_recipe(stores, [_legacy_root(_PLACE, ["observationAbout_type"])], pair=pairs[0])
    second = _kind_recipe(stores, [_legacy_root(_PLACE, ["observationAbout_label"])], pair=pairs[1])
    body = {key: value for key, value in first.items() if key not in _HASHES}
    # The earlier recipe moves to a key of its own; the later one's rewrite is the earlier
    # recipe as stored, under its key K1.
    rewrites = {
        first["replay_key"]: {**body, "execution_identity": "engine-2"},
        second["replay_key"]: body,
    }
    real = recipes_normal_form.normalised_recipe

    def scripted(recipe: Mapping[str, Any], **kwargs: Any) -> Any:
        return dataclasses.replace(
            real(recipe, **kwargs), recipe=rewrites[recipe["replay_key"]], rewritten=True
        )

    monkeypatch.setattr(recipes_normal_form, "normalised_recipe", scripted)

    assert _run(stores, dry_run=dry_run) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert (summary["normalised"], summary["replay_key_held"]) == (2, 0)
    if not dry_run:
        rows = {row["subject_id"]: row for row in _stored(stores)}
        assert rows[pairs[1][0]]["replay_key"] == first["replay_key"]
        assert rows[pairs[0][0]]["replay_key"] != first["replay_key"]


# Anchor roots on the top node alone.


def _rolling(root: dict[str, Any]) -> dict[str, Any]:
    return step(
        "rank",
        root,
        rank_by=["destination"],
        window_start=_LATEST,
        window_end=_LATEST,
        rolling={"population": [{"spec_id": AID, "bindings": {}}]},
    )


def _aid(content_version: str) -> dict[str, Any]:
    return {**dataset(AID, content_version), "rendering": {"columns": _COLUMNS}}


def _derive(stores: Stores, request: dict[str, Any]) -> dict[str, str]:
    """The derived root naming the frame the analysis route stores for `request`."""
    ref = run_analysis(
        AnalysisRequest.model_validate(request), source=source(stores), stores=stores.analysis()
    ).evaluation.ref
    return {"spec_id": ref.spec_id, "content_version": ref.content_version}


def _over(derived: dict[str, str], content_version: str) -> dict[str, Any]:
    """A quotient of `derived` by a rolling path over its own aid root."""
    return step(
        "quotient_of",
        derived,
        _rolling(_aid(content_version)),
        on={"destination": "destination"},
    )


def _over_rolling(stores: Stores) -> dict[str, Any]:
    """A rolling path of its own over a derived rolling root, which takes its period over
    the root its tree reads."""
    return {"tree": _over(_derive(stores, {"tree": _rolling(_aid(AID_V1))}), AID_V2)}


def _over_stated(stores: Stores) -> dict[str, Any]:
    """A rolling path of its own over a derived rolling root whose request named an anchor
    root outside its tree."""
    stated = {"tree": _rolling(_aid(AID_V1)), "anchor_roots": [_aid(AID_V1), _aid(AID_V2)]}
    return {"tree": _over(_derive(stores, stated), AID_V1)}


_ROUTE_WRITES: dict[str, Any] = {
    "flow-columns": lambda stores: {"tree": _SUMMED},
    "flow-groupby": lambda stores: {
        "tree": _summed({"columns": _COLUMNS, "groupby": {"by": _BY, "op": "sum"}})
    },
    "default-columns": lambda stores: {"tree": _summed({})},
    "stored-frame": lambda stores: {"tree": _summed({"columns": []})},
    "without-party-totals": lambda stores: {"tree": _summed({"without_party_totals": True})},
    "non-flow": lambda stores: {
        "tree": step(
            "quotient_of",
            dataset(AID, AID_V1),
            dataset(POPULATION, POPULATION_V1),
            on={"destination": "place"},
        )
    },
    "rolling": lambda stores: {"tree": _RANKED},
    "rolling-anchored": lambda stores: {"tree": _RANKED, "anchor_roots": [_ANCHOR]},
    "fixed-over-derived": lambda stores: {
        "tree": step(
            "aggregate",
            _derive(stores, {"tree": _SUMMED}),
            aggregation="sum",
            group_by=["destination"],
        )
    },
    "rolling-over-derived-rolling": _over_rolling,
    "stated-anchors-over-derived": _over_stated,
}


@pytest.mark.parametrize("write", list(_ROUTE_WRITES), ids=list(_ROUTE_WRITES))
def test_every_recipe_the_route_writes_is_at_version_2_and_a_fixed_point_of_the_task(
    write: str, capsys: pytest.CaptureFixture[str]
):
    stores = Stores()
    _hold_aid(stores)
    request = _ROUTE_WRITES[write](stores)
    result = run_analysis(
        AnalysisRequest.model_validate(request), source=source(stores), stores=stores.analysis()
    )
    snapshots = snapshot.LiveSnapshotReader(store=stores.store, facts_stamp=EVERY_FACTS_ROW)

    rows = _stored(stores)

    # The tree the route evaluated and answers with is the one it stores.
    (own,) = [row for row in rows if row["subject_id"] == result.evaluation.ref.spec_id]
    answered = {key: value for key, value in result.evaluation.tree.items() if key != "frame"}
    stored = {key: value for key, value in own["recipe"]["tree"].items() if key != "frame"}
    assert answered == stored, write
    for row in rows:
        assert row["recipe"]["schema_version"] == 2, write
        assert forms.form_faults(row["recipe"]) == [], write
        found = recipes_normal_form.normalised_recipe(
            row["recipe"],
            root_bases=functools.partial(recipes_normal_form.root_deflation_bases, snapshots),
            root_roles=functools.partial(recipes_normal_form.root_role_columns, snapshots),
            raw_single=functools.partial(recipes_normal_form.raw_single_variable, snapshots),
            # The route records every root with the empty scope, which no fixed point decides.
            scope_verified=lambda *_: pytest.fail("a root the route records states no scope"),
        )
        assert (found.rewritten, found.recipe) == (False, row["recipe"]), write
        tree = row["recipe"]["tree"]
        if "root" not in tree:
            inner = [
                node for node in derived_nodes(tree) if node is not tree and "anchor_roots" in node
            ]
            assert inner == [], write
    assert _run(stores) == 0
    assert _summary(capsys) == dict.fromkeys(_COUNTS, 0)


def _top_anchor_frames(row: dict[str, Any]) -> list[str]:
    roots = row["recipe"]["roots"]
    return [
        roots[node["root"]]["dataset"]["content_version"]
        for node in row["recipe"]["tree"]["anchor_roots"]
    ]


@pytest.mark.parametrize(
    ("write", "frames"),
    [
        # The derived root's own anchor and the path over the second version.
        ("rolling-over-derived-rolling", [AID_V1, AID_V2]),
        # The derived root's stated anchors, the second version outside its tree included,
        # and the path over the first version.
        ("stated-anchors-over-derived", [AID_V1, AID_V2]),
    ],
)
def test_a_tree_over_a_derived_rolling_root_anchors_each_rolling_path(
    write: str, frames: list[str]
):
    stores = Stores()
    _hold_aid(stores)

    row = _routed_after(stores, _ROUTE_WRITES[write])

    assert _top_anchor_frames(row) == frames


def _routed_after(stores: Stores, write: Any) -> dict[str, Any]:
    """The row the analysis route stores for the request `write` builds, beside the rows of
    the derived roots it builds first."""
    request = write(stores)
    before = {(row["subject_id"], row["content_version"]) for row in _stored(stores)}
    run_analysis(
        AnalysisRequest.model_validate(request), source=source(stores), stores=stores.analysis()
    )
    (row,) = [
        row for row in _stored(stores) if (row["subject_id"], row["content_version"]) not in before
    ]
    return row


def _apart(recipe: dict[str, Any]) -> dict[str, Any]:
    """`recipe` as the route stored it while it kept apart the roots of one record that two
    request roots read: each input reach after the first of a root reads a copy of it, which
    the top node's anchor roots name beside the root wherever they name the root, numbered
    by the route's walk."""
    roots = list(recipe["roots"])
    reached: set[int] = set()
    copies: dict[int, list[int]] = {}

    def split(node: dict[str, Any]) -> dict[str, Any]:
        if "root" in node:
            if node["root"] not in reached:
                reached.add(node["root"])
                return node
            roots.append(roots[node["root"]])
            copies.setdefault(node["root"], []).append(len(roots) - 1)
            return {**node, "root": len(roots) - 1}
        slots = sorted(node["inputs"], key=lambda slot: (slot != "frame_ref", slot))
        return {**node, "inputs": {slot: split(node["inputs"][slot]) for slot in slots}}

    tree = split(recipe["tree"])
    if "anchor_roots" in tree:
        tree["anchor_roots"] = [
            {**anchor, "root": root}
            for anchor in tree["anchor_roots"]
            for root in (anchor["root"], *copies.get(anchor["root"], ()))
        ]
    return dict(forms.canonical_recipe({**recipe, "tree": tree, "roots": roots}))


def _inner_anchored(row: dict[str, Any], inner: list[int]) -> dict[str, Any]:
    """`row`'s recipe as the route stored it while it kept a derived root's anchor roots on
    the derived root's node, and the roots of one record two request roots read apart
    (`_apart`), `inner` the roots they named, and its roots numbered by a walk reaching them
    there: the top node names none."""
    recipe = _apart({key: value for key, value in row["recipe"].items() if key not in _HASHES})
    roots = recipe["roots"]
    tree = {key: value for key, value in recipe["tree"].items() if key != "anchor_roots"}
    derived = tree["inputs"]["frame_ref"]
    anchors = [{"frame": roots[index]["frame"], "root": index} for index in inner]
    tree["inputs"] = {**tree["inputs"], "frame_ref": {**derived, "anchor_roots": anchors}}
    order: list[int] = []
    numbered = forms.numbered_roots(tree, order)
    recipe |= {"tree": numbered, "roots": [roots[index] for index in order], "schema_version": 1}
    normal, key = _hashes(recipe)
    return {**recipe, "normal_form_hash": normal, "replay_key": key}


@pytest.mark.parametrize(
    ("write", "inner", "moved", "hoisted"),
    [
        # The period was taken over the derived root's anchor alone, not the other path's.
        ("rolling-over-derived-rolling", [0], 1, 1),
        # The stated anchors already named every frame the other path reads.
        ("stated-anchors-over-derived", [0, 2], 0, 1),
        # An empty `anchor_roots` on the derived root's node names no root to hoist.
        ("rolling-over-derived-rolling", [], 0, 0),
    ],
)
def test_a_derived_roots_anchor_roots_stored_on_its_node_are_hoisted_to_the_routes_recipe(
    capsys: pytest.CaptureFixture[str], write: str, inner: list[int], moved: int, hoisted: int
):
    """A tree the route stored with a derived root's `anchor_roots` on that root's node, the
    top node naming none, is rewritten to the recipe the route now stores for its request, and
    its cards stay; the run counts the hoist, and the period move where the roots its period
    is taken over change."""
    stores = Stores()
    _hold_aid(stores)
    request = _ROUTE_WRITES[write](stores)
    routed = _routed_after(stores, lambda stores: request)
    pair = (routed["subject_id"], routed["content_version"])
    legacy = _inner_anchored(routed, inner)
    assert legacy["roots"] != routed["recipe"]["roots"] or inner in ([0], [])
    _store_recipe(stores, *pair, legacy)

    assert _run(stores, allow_moved_periods=True) == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    keys = ("normalised", "anchor_recipes", "anchors_hoisted", "periods_moved")
    assert {key: summary[key] for key in keys} == {
        "normalised": 1,
        "anchor_recipes": 0,
        "anchors_hoisted": hoisted,
        "periods_moved": moved,
    }
    row = next(
        row for row in _stored(stores) if (row["subject_id"], row["content_version"]) == pair
    )
    assert row == routed
    before = _stored(stores)
    run_analysis(
        AnalysisRequest.model_validate(request), source=source(stores), stores=stores.analysis()
    )
    assert _stored(stores) == before


def _window(stores: Stores) -> tuple[dict[str, Any], dict[str, Any]]:
    """The route's canonical row for `_RANKED`, stored again by the route beside an anchorless
    legacy row under an earlier pair, as a run between the route's deploy and the task's
    stores it, and that legacy recipe."""
    canonical = _routed(stores, {"tree": _RANKED})
    legacy = {key: value for key, value in canonical["recipe"].items() if key not in _HASHES}
    legacy["tree"] = {k: v for k, v in legacy["tree"].items() if k != "anchor_roots"}
    legacy["schema_version"] = 1
    normal, key = _hashes(legacy)
    legacy |= {"normal_form_hash": normal, "replay_key": key}
    with stores.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.frame_recipe", ())
    _store_recipe(stores, "ops_earlier", "ocv_earlier", legacy)
    # The window: the route misses the legacy key and stores the canonical recipe again.
    run_analysis(
        AnalysisRequest.model_validate({"tree": _RANKED}),
        source=source(stores),
        stores=stores.analysis(),
    )
    rows = {row["subject_id"]: row for row in _stored(stores)}
    assert rows[canonical["subject_id"]] == canonical
    return canonical, legacy


def test_a_holder_whose_body_does_not_give_its_own_hashes_keeps_the_held_skip(
    capsys: pytest.CaptureFixture[str],
):
    """A holder retires another row only when its stored body gives its own hashes, so a row
    whose body is the legacy recipe under the canonical hashes proves nothing."""
    stores = Stores()
    canonical, legacy = _window(stores)
    body = {**legacy, **{key: canonical[key] for key in _HASHES}}
    _store_recipe(stores, canonical["subject_id"], canonical["content_version"], body)

    assert _run(stores) == 2

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert (summary["superseded"], summary["replay_key_held"]) == (0, 1)


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_row_the_route_stored_again_under_the_canonical_key_is_retired_beside_it(
    capsys: pytest.CaptureFixture[str], dry_run: bool
):
    """Between the route's deploy and the task's run, a rolling request whose anchorless row
    sits under an earlier pair misses its replay key, so the route stores the canonical recipe
    again under its own pair. The task then finds the old row's new key held by a row storing
    the same recipe at version 2: it retires the old row under that recipe, and a second run
    changes nothing."""
    stores = Stores()
    canonical, _legacy = _window(stores)
    before = _stored(stores)

    assert _run(stores, dry_run=dry_run) == 0

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    keys = ("recipes", "current", "superseded", "normalised", "unchanged", "replay_key_held")
    assert {key: summary[key] for key in keys} == {
        "recipes": 1,
        "current": 1,
        "superseded": 1,
        "normalised": 0,
        "unchanged": 0,
        "replay_key_held": 0,
    }
    if dry_run:
        assert _stored(stores) == before
        return
    with stores.store.transaction() as tx:
        retired = tx.fetch_one(
            "SELECT normal_form_hash, replay_key, recipe, superseded_at "
            "FROM datasets.frame_recipe WHERE subject_id = %s",
            ("ops_earlier",),
        )
    assert retired is not None
    assert retired["superseded_at"] is not None
    assert (retired["normal_form_hash"], retired["replay_key"]) == (
        canonical["normal_form_hash"],
        canonical["replay_key"],
    )
    assert retired["recipe"] == canonical["recipe"]
    assert stores.recipe_store.read_replay(replay_key=canonical["replay_key"]) == (
        recipe_store.ReplayedFrame(
            spec_id=canonical["subject_id"], content_version=canonical["content_version"]
        )
    )
    settled = _stored(stores)
    assert _run(stores) == 0
    assert _stored(stores) == settled


@pytest.mark.parametrize("missing", ["options", "frame"])
def test_a_root_missing_its_options_or_frame_names_no_groupby(missing: str):
    root = {
        "dataset": dataset(AID, AID_V1),
        "frame": dataset(AID, "cv_" + "9" * 32),
        "options": {"groupby": {"by": _BY, "op": "sum"}},
    }
    del root[missing]

    assert recipes_normal_form.names_its_groupby(root) is False


@pytest.mark.parametrize(
    "mode", ["dry-run", "stopped", "superseded", "dry-run-allowed", "allowed", "skipped"]
)
def test_a_run_stops_before_writing_while_a_hoist_moves_a_period(
    capsys: pytest.CaptureFixture[str], mode: str
):
    """A hoist that changes the roots a tree's latest period is taken over leaves its stored
    frame under another period, which a rerun of its request diverges from under the same
    pair. A run refuses before it writes anything unless the override is given, a superseded
    row's as a live one's, since a card can draw either, and the dry run refuses with the same
    line. A row the run skips counts apart and stops nothing."""
    stores = Stores()
    _hold_aid(stores)
    routed = _routed_after(stores, _ROUTE_WRITES["rolling-over-derived-rolling"])
    legacy = _inner_anchored(routed, [0])
    if mode == "skipped":
        # Stored hashes its recipe does not give skip it as unreproducible.
        legacy = {**legacy, "replay_key": "rpk_" + "0" * 32}
    _store_recipe(stores, routed["subject_id"], routed["content_version"], legacy)
    if mode == "superseded":
        _supersede(stores, routed["subject_id"])
    before = _stored(stores)

    dry_run = mode.startswith("dry-run")
    skipped = _run(stores, dry_run=dry_run, allow_moved_periods=mode.endswith("allowed"))

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    events = {line["event"]: line for line in lines}
    if mode in ("dry-run", "stopped", "superseded"):
        assert skipped == 1
        refused = events["datasets_recipes_normalise_refused"]
        assert (refused["periods_moved"], refused["periods_moved_skipped"]) == (1, 0)
        assert refused["dry_run"] is dry_run
        assert "datasets_recipes_normalised" not in events
        assert _stored(stores) == before
        return
    summary = events["datasets_recipes_normalised"]
    if mode == "skipped":
        assert skipped == 1
        assert (summary["periods_moved"], summary["periods_moved_skipped"]) == (0, 1)
        assert _stored(stores) == before
        return
    assert skipped == 0
    assert (summary["periods_moved"], summary["periods_moved_skipped"]) == (1, 0)
    assert (_stored(stores) == before) is dry_run


# Per-recipient years where the half rule's latest period over the first version alone is
# 2022 and over both versions 2021: two of three recipients lack 2022 in the second.
_BOTH = ("2021", "2022")
_MOVING_YEARS = {
    AID_V1: {"country/GHA": _BOTH, "country/KEN": _BOTH, "country/NGA": _BOTH},
    AID_V2: {"country/GHA": ("2021",), "country/KEN": _BOTH, "country/NGA": ("2021",)},
}


def _moving_source(stores: Stores) -> Any:
    return source(
        stores,
        frames={
            (AID, version): aid_frame(recipient_years=years, scale=float(index + 1))
            for index, (version, years) in enumerate(_MOVING_YEARS.items())
        },
    )


@pytest.mark.parametrize("refuse", [True, False], ids=["strict", "lenient"])
def test_a_hoisted_row_whose_period_moves_refuses_an_exact_read_and_moves_on_refresh(
    capsys: pytest.CaptureFixture[str], refuse: bool
):
    """A row the route stored with a derived rolling root's anchors on that root's node took
    its period over the derived root's version alone, 2022. Hoisted, its anchors also name
    the other path's version, over which the period is 2021, while its op-specs keep 2022.
    An exact read of the frame refuses `literal_differs` from the engine's deploy, before the
    task runs and after. The dry run counts the row under `periods_moved`; once the run is
    allowed, a refresh on the newest data computes 2021 under a new pair, leaving the stored
    frame where it is. Both versions are of one dataset, so the refresh reads the second
    version on both paths."""
    stores = Stores()
    _hold_aid(stores)
    moving = _moving_source(stores)

    def run(request: dict[str, Any]) -> Any:
        return run_analysis(
            AnalysisRequest.model_validate(request),
            source=moving,
            stores=stores.analysis(),
            bounds=AnalysisBounds(refuse_unmigrated_recipes=refuse),
        )

    derived_run = run({"tree": _rolling(_aid(AID_V1))})
    assert derived_run.evaluation.resolved_periods.period == "2022"
    ref = derived_run.evaluation.ref
    tree = _over({"spec_id": ref.spec_id, "content_version": ref.content_version}, AID_V2)
    # The period the former rule took: over the derived root's own anchor alone.
    old = run({"tree": tree, "anchor_roots": [_aid(AID_V1)]})
    assert old.evaluation.resolved_periods.period == "2022"
    pair = (old.evaluation.ref.spec_id, old.evaluation.ref.content_version)
    (stored_old,) = [row for row in _stored(stores) if row["subject_id"] == pair[0]]
    legacy = _inner_anchored(stored_old, [0])
    _store_recipe(stores, *pair, legacy)
    before = _stored(stores)

    frame = {"spec_id": pair[0], "content_version": pair[1]}
    # The engine takes the period by path from its deploy, so an exact read refuses before the
    # task runs as after. Before it the row states version 1, which a run that stores its
    # answer expands only with the refusal of unmigrated recipes off, so the strict read before
    # is one that stores nothing.
    if refuse:
        with pytest.raises(RecipeNotMigrated):
            run({"tree": frame, "latest": False})
    else:
        with pytest.raises(AnalysisRefused) as stored_read:
            run({"tree": frame, "latest": False})
        assert stored_read.value.refusal.fix["detail"] == "literal_differs"
    with pytest.raises(AnalysisRefused) as unhoisted:
        compute_analysis(
            AnalysisRequest.model_validate({"tree": frame, "latest": False}), source=moving
        )
    assert unhoisted.value.refusal.fix["detail"] == "literal_differs"
    assert _stored(stores) == before

    assert _run(stores, dry_run=True, allow_moved_periods=True) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert (summary["periods_moved"], summary["anchors_hoisted"]) == (1, 1)
    assert _stored(stores) == before

    assert _run(stores, allow_moved_periods=True) == 0
    capsys.readouterr()
    (hoisted,) = [row for row in _stored(stores) if row["subject_id"] == pair[0]]
    assert hoisted["recipe"] != legacy
    assert hoisted["recipe"]["schema_version"] == 2

    with pytest.raises(AnalysisRefused) as refused:
        run({"tree": frame, "latest": False})
    assert refused.value.code.value == "rolling_anchor_unresolved"
    assert refused.value.refusal.fix["detail"] == "literal_differs"

    refreshed = run({"tree": frame, "latest": True})
    assert refreshed.evaluation.resolved_periods.period == "2021"
    moved = (refreshed.evaluation.ref.spec_id, refreshed.evaluation.ref.content_version)
    assert moved != pair
    (member,) = refreshed.ref()["members"]
    assert (member["spec"]["spec_id"], member["content_version"]) == moved
    rows = {(row["subject_id"], row["content_version"]): row for row in _stored(stores)}
    assert rows[pair] == hoisted
    assert moved in rows


@pytest.mark.parametrize("fence", [False, True])
@pytest.mark.parametrize("route", ["publish", "recipe"])
def test_a_written_recipe_whose_hoist_moves_its_period_is_kept_at_version_1(
    route: str, fence: bool, caplog: pytest.LogCaptureFixture
):
    """A version 1 recipe whose anchor hoist changes the roots its latest period is taken over,
    which the sweep writes only under `--allow-moved-periods`, is stored as sent by a publish
    and by the recipe route, logged with `periods_moved`. With the write fence on it is
    refused naming that reason, and nothing is written."""
    stores = Stores()
    _hold_aid(stores)
    routed = _routed_after(stores, _ROUTE_WRITES["rolling-over-derived-rolling"])
    # A posted recipe states no `left_out`, which only the run computing the frame derives.
    legacy = {
        key: value for key, value in _inner_anchored(routed, [0]).items() if key != "left_out"
    }
    if route == "publish":
        pair = (_DOOR_SPEC_ID, _DOOR_CONTENT_VERSION)
    else:
        pair = (routed["subject_id"], routed["content_version"])
    # The route's own row would stand as the stored twin of the write.
    with stores.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.frame_recipe WHERE subject_id = %s AND content_version = %s",
            (routed["subject_id"], routed["content_version"]),
        )
    door = _DoorDeps(store=stores.store, write_fence=fence)
    client = door.client()

    with caplog.at_level("WARNING"):
        if route == "publish":
            response = door.publish(client, recipe=legacy)
        else:
            response = client.put(
                f"/api/datasets/frames/{pair[0]}/{pair[1]}/recipe",
                json=legacy,
                headers=_DOOR_HEADERS,
            )

    stored = door.recipe_store.read_recipe(spec_id=pair[0], content_version=pair[1])
    if fence:
        assert (response.status_code, response.json()["code"]) == (400, "request_invalid")
        assert "periods_moved" in response.json()["detail"], response.text
        assert stored is None
        assert (stores.snapshot_reader.read_version(*pair) is None) is (route == "publish")
        return
    assert response.status_code == 200, response.text
    assert stored is not None
    assert stored.body["schema_version"] == 1
    assert (stored.normal_form_hash, stored.replay_key) == (
        legacy["normal_form_hash"],
        legacy["replay_key"],
    )
    (logged,) = [
        line
        for line in json_fields(caplog, "event")
        if line["event"] == "datasets_recipe_stored_unnormalised"
    ]
    assert (logged["reasons"], logged["route"]) == (["periods_moved"], route)


def _answered(stores: Stores, request: dict[str, Any]) -> dict[str, Any] | None:
    prepared = prepare_analysis(AnalysisRequest.model_validate(request), source=source(stores))
    return stored_answer(prepared, stores=stores.analysis())


def test_an_answer_cached_before_the_task_misses_after_it_and_is_computed_again(
    capsys: pytest.CaptureFixture[str],
):
    """A bare request run before the task against an anchorless row caches a ref naming that
    row's hashes. The task leaves cached answers as they are, so the same request then finds
    a ref naming hashes its pair no longer holds, a miss, and computes the answer again under
    the rewritten hashes."""
    stores = Stores()
    routed = _routed(stores, {"tree": _RANKED})
    bare = _stored_without_anchor_roots(stores, routed)
    with stores.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.analysis_answer", ())
    run_analysis(
        AnalysisRequest.model_validate({"tree": _RANKED}),
        source=source(stores),
        stores=stores.analysis(),
    )
    before = _answered(stores, {"tree": _RANKED})
    assert before is not None
    (member,) = before["ref"]["members"]
    assert member["spec"]["recipe"]["replay_key"] == bare["replay_key"]

    assert _run(stores) == 0
    assert _kind_summary(capsys)["normalised"] == 1

    assert _answered(stores, {"tree": _RANKED}) is None
    result = run_analysis(
        AnalysisRequest.model_validate({"tree": _RANKED}),
        source=source(stores),
        stores=stores.analysis(),
    )
    (member,) = result.ref()["members"]
    hashes = {"normal_form_hash": routed["normal_form_hash"], "replay_key": routed["replay_key"]}
    assert member["spec"]["recipe"] == hashes
    after = _answered(stores, {"tree": _RANKED})
    assert after is not None
    assert after["ref"]["members"][0]["spec"]["recipe"] == hashes


@pytest.mark.parametrize("held", ["other", "none"])
def test_a_cached_answer_naming_hashes_its_pair_does_not_hold_is_a_miss(held: str):
    stores = Stores()
    routed = _routed(stores, {"tree": _RANKED})
    assert _answered(stores, {"tree": _RANKED}) is not None
    with stores.store.transaction() as tx:
        if held == "none":
            tx.execute("DELETE FROM datasets.frame_recipe", ())
        else:
            tx.execute(
                "UPDATE datasets.frame_recipe SET replay_key = %s WHERE subject_id = %s",
                ("rpk_" + "0" * 32, routed["subject_id"]),
            )

    assert _answered(stores, {"tree": _RANKED}) is None


def test_a_tree_with_no_rolling_step_takes_its_root_rewrites_whatever_its_predicates(
    capsys: pytest.CaptureFixture[str],
):
    """A tree with no rolling op-spec takes no period, so a predicate the period walk does not
    read, a `category_match` with no rolling reference, leaves its `kind` and sort rewrites to
    land."""
    stores = Stores()
    recipe = _kind_recipe(stores, [_legacy_root(_PLACE, ["observationAbout_type", "kind"])])
    tree = _op(
        "filter",
        {"frame_ref": recipe["tree"]},
        predicates=[
            {"kind": "category_match", "column": "observationAbout", "values": ["country/KEN"]}
        ],
    )
    body = {key: value for key, value in recipe.items() if key not in _HASHES} | {"tree": tree}
    normal, key = _hashes(body)
    _store_recipe(
        stores, "ops_pinned", "ocv_pinned", {**body, "normal_form_hash": normal, "replay_key": key}
    )

    assert _run(stores) == 0

    summary = _kind_summary(capsys)
    assert (summary["normalised"], summary["kind_recipes"]) == (1, 1)
    (row,) = _stored(stores)
    (root,) = row["recipe"]["roots"]
    assert "kind" not in root["options"]["columns"]


@pytest.mark.parametrize("basis", ["determined", "undetermined"])
def test_a_recipe_rewritten_with_a_root_marked_shared_counts_as_frozen_after_the_run(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, basis: str
):
    """The frozen counts name the cards of the rows the run writes holding a root it marks
    shared, each card's head and every revision drawing the frame, whatever rendering a
    revision recorded. A row the run skips writes no mark and counts nothing."""
    if basis == "undetermined":
        real = recipes_normal_form.normalised_recipe
        undetermined = recipes_normal_form.UndeterminedPin(
            pin="unit",
            roots=(),
            unread=(),
            cause=recipes_normal_form.BasisCause.NO_BASIS,
            candidates=frozenset({"donor"}),
        )

        def scripted(recipe: Mapping[str, Any], **kwargs: Any) -> Any:
            return dataclasses.replace(real(recipe, **kwargs), undetermined=(undetermined,))

        monkeypatch.setattr(recipes_normal_form, "normalised_recipe", scripted)
    stores = Stores()
    bare = _stored_without_anchor_roots(stores, _routed(stores, {"tree": _RANKED}))
    pair = (bare["subject_id"], bare["content_version"])
    recipe = {key: value for key, value in bare["recipe"].items() if key not in _HASHES}
    recipe["roots"] = [{**root, "stat_var_count": 1} for root in recipe["roots"]]
    normal, key = _hashes(recipe)
    _store_recipe(stores, *pair, {**recipe, "normal_form_hash": normal, "replay_key": key})
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision(*pair, normal, 1),
        {**_revision(*pair, normal, 2), "frame_rendering": None},
    ]
    presentation.state.component_revisions["cmp_other"] = [
        _revision("ops_other", "ocv_other", normal, 1)
    ]

    skipped = basis == "undetermined"
    assert _run(stores, presentation, dry_run=True) == int(skipped)

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    keys = ("normalised", "frozen_recipes", "frozen_cards", "frozen_revisions")
    assert {key: summary[key] for key in keys} == {
        "normalised": int(not skipped),
        "frozen_recipes": int(not skipped),
        "frozen_cards": int(not skipped),
        "frozen_revisions": 2 * int(not skipped),
    }


@pytest.mark.parametrize("presentation_answers", [True, False])
def test_the_frozen_cards_are_read_before_the_run_commits_and_unknown_when_unread(
    capsys: pytest.CaptureFixture[str], presentation_answers: bool
):
    """The run reads the cards drawing its frozen rows while those rows are still unswept, so
    a Presentation database that cannot answer never fails a run after its commit: the run
    writes its rows and states their cards unknown."""
    stores = Stores()
    bare = _stored_without_anchor_roots(stores, _routed(stores, {"tree": _RANKED}))
    pair = (bare["subject_id"], bare["content_version"])
    recipe = {key: value for key, value in bare["recipe"].items() if key not in _HASHES}
    recipe["roots"] = [{**root, "stat_var_count": 1} for root in recipe["roots"]]
    normal, key = _hashes(recipe)
    _store_recipe(stores, *pair, {**recipe, "normal_form_hash": normal, "replay_key": key})
    before = _stored(stores)
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [_revision(*pair, normal, 1)]
    seen: list[list[dict[str, Any]]] = []

    class Reading:
        """The Presentation store, recording the Datasets rows each time it is read."""

        def transaction(self, *, deadline: float | None = None) -> Any:
            seen.append(_stored(stores))
            if not presentation_answers:
                raise PoolTimeoutError("no connection free")
            return presentation.transaction()

    assert _run(stores, Reading()) == 0

    assert seen == [before]
    (written,) = [row for row in _stored(stores) if row["subject_id"] == pair[0]]
    assert written["recipe"]["schema_version"] == 2
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    keys = ("frozen_recipes", "frozen_cards", "frozen_revisions")
    expected = (1, 1, 1) if presentation_answers else (1, None, None)
    assert tuple(summary[key] for key in keys) == expected
    assert summary.get("presentation_error") == (
        None if presentation_answers else "PoolTimeoutError"
    )


# A root A read on its own and again under a rolling path, beside a root B that path reads:
# `quotient_of(A, rank[rolling](sum_of(B, A)))`, whose period is taken over B and A. B reads
# the stored frame, so its normal form differs from A's and the order of the anchors counts.
_COPY_ANCHORED = step(
    "quotient_of",
    _aid(AID_V1),
    _rolling(
        step(
            "sum_of",
            {**dataset(AID, AID_V2), "rendering": {"columns": []}},
            _aid(AID_V1),
            on={"destination": "destination"},
        )
    ),
    on={"destination": "destination"},
)


def _copy_anchored(recipe: dict[str, Any]) -> dict[str, Any]:
    """`recipe` stored apart (`_apart`), its roots `[A, B, A]`, with the top node's anchor roots
    naming only the roots the rolling path reads, `[1, 2]`, as the route stored them before it
    merged the two reaches of A."""
    apart = _apart(recipe)
    tree = apart["tree"]
    anchors = sorted(
        (anchor for anchor in tree["anchor_roots"] if anchor["root"] != 0),
        key=lambda anchor: anchor["root"],
    )
    assert [anchor["root"] for anchor in anchors] == [1, 2]
    assert apart["roots"][0] == apart["roots"][2] != apart["roots"][1]
    return {**apart, "tree": {**tree, "anchor_roots": anchors}}


# The roots `_COPY_ANCHORED` reads under its rolling path, B and then A.
_STATED_ANCHORS = [{**dataset(AID, AID_V2), "rendering": {"columns": []}}, _aid(AID_V1)]


def test_merging_a_copy_anchored_recipe_reaches_the_routes_recipe():
    """The route and the merge renumber stated anchor roots by one rule
    (`recipe_store.with_root_index`): a row stored apart, its roots `[A, B, A]` and its anchor
    roots `[1, 2]`, merged by the task hashes as the route's own write of the request stating
    them, which merges its roots before it numbers them."""
    stores = Stores()
    canonical = _routed(stores, {"tree": _COPY_ANCHORED, "anchor_roots": _STATED_ANCHORS})
    body = _copy_anchored({k: v for k, v in canonical["recipe"].items() if k not in _HASHES})

    merged = forms.canonical_recipe(forms.merged_recipe(body))

    assert [anchor["root"] for anchor in merged["tree"]["anchor_roots"]] == [1, 0]
    assert forms.recipe_hashes(merged) == (
        canonical["normal_form_hash"],
        canonical["replay_key"],
    )


_OTHER_FILE = "sha256:" + "d" * 64


@pytest.mark.parametrize(
    ("second", "first_pin", "merged"),
    [
        # A mint record's count, and `read_options` equal to the options, locate the file the
        # first root's options locate.
        (lambda root: {**root, "stat_var_count": 3}, None, True),
        (lambda root: {**root, "read_options": root["options"]}, None, True),
        (lambda root: {**root, "artifact_digest": _OTHER_FILE}, _OTHER_FILE, True),
        # Other `read_options`, or a copy's `artifact_digest`, locate another file, whether
        # the first root names another file or none.
        (lambda root: {**root, "read_options": {"columns": None}}, None, False),
        (lambda root: {**root, "artifact_digest": _OTHER_FILE}, None, False),
        (lambda root: {**root, "artifact_digest": _OTHER_FILE}, "sha256:" + "e" * 64, False),
    ],
    ids=[
        "counted",
        "read-options-as-stated",
        "pinned-to-one-file",
        "other-read-options",
        "pinned-beside-unpinned",
        "pinned-to-other-files",
    ],
)
def test_stored_roots_are_one_root_where_they_locate_one_file(
    second: Callable[[dict[str, Any]], dict[str, Any]], first_pin: str | None, merged: bool
):
    """`merged_recipe` merges two roots alike in every member a read of the root locates its
    file by (`recipe_store.root_merge_key`), keeping the first root's other members, and keeps
    two roots apart that would locate two files."""
    stores = Stores()
    canonical = _routed(stores, {"tree": _COPY_ANCHORED})
    body = _apart({k: v for k, v in canonical["recipe"].items() if k not in _HASHES})
    if first_pin is not None:
        body["roots"][0] = {**body["roots"][0], "artifact_digest": first_pin}
    body["roots"][2] = second(body["roots"][2])

    roots = forms.merged_recipe(body)["roots"]

    # B, beside A once merged.
    assert len(roots) == (2 if merged else 3)
    assert roots[0] == body["roots"][0]


def test_a_merged_root_keeps_a_copy_s_rendering_shared_mark_so_the_row_stays_frozen(
    capsys: pytest.CaptureFixture[str],
):
    """A version 1 row whose root 0 the route wrote and whose root 2 is a data-mcp copy of
    the same record judged `rendering_shared` merges the two into one root marked
    `rendering_shared`, so the rewritten row stays frozen."""
    stores = Stores()
    canonical = _routed(stores, {"tree": _COPY_ANCHORED})
    body = _apart({k: v for k, v in canonical["recipe"].items() if k not in _HASHES})
    body["roots"][2] = {**body["roots"][2], "stat_var_count": 3, "rendering_shared": True}
    body["schema_version"] = 1
    normal, key = _hashes(body)
    pair = (canonical["subject_id"], canonical["content_version"])
    _store_recipe(stores, *pair, {**body, "normal_form_hash": normal, "replay_key": key})

    assert _run(stores) == 0

    (row,) = _stored(stores)
    assert row["recipe"]["schema_version"] == 2
    assert [root.get("rendering_shared") for root in row["recipe"]["roots"]] == [True, None]
    assert replay_verdict(row["recipe"]) == Frozen(FrozenReason.RENDERING_SHARED, root=0)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert summary["frozen_recipes"] == 1


def _legacy_and_canonical(stores: Stores, legacy: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A route-stored canonical row and the body a writer from before the canonical form
    sends for its frame: `anchorless`, a rolling tree naming no anchor roots,
    `inner-anchored`, a derived root's anchors on its node and roots numbered there, out of
    the route's walk order, or `apart`, the canonical form with its anchors hoisted and the
    roots of one record two request roots read kept apart, as the route stored it before it
    merged them, so the hoist ran before the merge, or `copy-anchored`, a tree reading one
    root on its own and again under a rolling path, stored apart with only the copy the
    rolling path reads anchored (`_copy_anchored`), or `doubled-anchors`, the canonical form
    at version 2 with its top anchor roots naming its first root twice, as the route stored a
    request stating that anchor root twice before it named each merged root once."""
    if legacy == "anchorless":
        canonical = _routed(stores, {"tree": _RANKED})
        body = {key: value for key, value in canonical["recipe"].items() if key not in _HASHES}
        body["tree"] = {k: v for k, v in body["tree"].items() if k != "anchor_roots"}
        body["schema_version"] = 1
        normal, key = _hashes(body)
        return canonical, {**body, "normal_form_hash": normal, "replay_key": key}
    _hold_aid(stores)
    if legacy == "copy-anchored":
        canonical = _routed(stores, {"tree": _COPY_ANCHORED})
        body = _copy_anchored({k: v for k, v in canonical["recipe"].items() if k not in _HASHES})
        normal, key = _hashes(body)
        return canonical, {**body, "normal_form_hash": normal, "replay_key": key}
    canonical = _routed_after(stores, _ROUTE_WRITES["stated-anchors-over-derived"])
    if legacy == "doubled-anchors":
        body = copy.deepcopy({k: v for k, v in canonical["recipe"].items() if k not in _HASHES})
        first, *others = body["tree"]["anchor_roots"]
        body["tree"]["anchor_roots"] = [first, first, *others]
        normal, key = _hashes(body)
        return canonical, {**body, "normal_form_hash": normal, "replay_key": key}
    if legacy == "apart":
        body = _apart({k: v for k, v in canonical["recipe"].items() if k not in _HASHES})
        assert forms.form_faults(body) == []
        normal, key = _hashes(body)
        return canonical, {**body, "normal_form_hash": normal, "replay_key": key}
    body = _inner_anchored(canonical, [0, 2])
    assert body["roots"] != canonical["recipe"]["roots"]
    return canonical, body


@pytest.mark.parametrize(
    "legacy", ["anchorless", "inner-anchored", "apart", "copy-anchored", "doubled-anchors"]
)
@pytest.mark.parametrize("stored_form", ["canonical", "legacy"])
def test_a_legacy_and_a_canonical_write_of_one_recipe_meet_in_either_order(
    legacy: str, stored_form: str
):
    """The write path compares both bodies in canonical form, so a writer still sending the
    form from before the canonical rule meets a row the task rewrote, and a canonical write
    meets a row stored in that form; the write answers the stored row's hashes and leaves the
    row as it is."""
    stores = Stores()
    canonical, legacy_body = _legacy_and_canonical(stores, legacy)
    pair = (canonical["subject_id"], canonical["content_version"])
    stored, incoming = (
        (canonical["recipe"], legacy_body)
        if stored_form == "canonical"
        else (legacy_body, canonical["recipe"])
    )
    _store_recipe(stores, *pair, dict(stored))
    before = _stored(stores)

    written = stores.recipe_store.write_recipe(
        forms.RecipeRecord(
            spec_id=pair[0],
            content_version=pair[1],
            normal_form_hash=incoming["normal_form_hash"],
            replay_key=incoming["replay_key"],
            body=incoming,
        )
    )

    assert incoming["replay_key"] != stored["replay_key"]
    assert written == recipe_store.RecipeWritten(
        created=False,
        normal_form_hash=stored["normal_form_hash"],
        replay_key=stored["replay_key"],
    )
    assert _stored(stores) == before


def test_an_anchor_root_the_rule_does_not_read_is_never_resolved():
    """A derived root's stored tree whose node below the top names anchor roots the top's own
    anchors shadow reads none of them, so their root is never resolved and a run waits on no
    build of its dataset."""
    stores = Stores()
    _hold_aid(stores)
    routed = _routed_after(stores, _ROUTE_WRITES["rolling-over-derived-rolling"])
    recipe = {key: value for key, value in routed["recipe"].items() if key not in _HASHES}
    population = dataset(POPULATION, POPULATION_V1)
    shadowed = {
        "schema_version": 1,
        "frame": population,
        "dataset": population,
        "options": {},
        "scope": {},
    }
    recipe["roots"] = [*recipe["roots"], shadowed]
    inner = recipe["tree"]["inputs"]["frame_ref"]
    anchor = {"frame": shadowed["frame"], "root": len(recipe["roots"]) - 1}
    recipe["tree"] = {
        **recipe["tree"],
        "inputs": {**recipe["tree"]["inputs"], "frame_ref": {**inner, "anchor_roots": [anchor]}},
    }
    normal, key = _hashes(recipe)
    pair = (routed["subject_id"], routed["content_version"])
    _store_recipe(stores, *pair, {**recipe, "normal_form_hash": normal, "replay_key": key})
    pending = source(stores, pending={POPULATION: "op_population"})

    run_analysis(
        AnalysisRequest.model_validate(
            {"tree": {"spec_id": pair[0], "content_version": pair[1]}, "latest": True}
        ),
        source=pending,
        stores=stores.analysis(),
    )

    assert POPULATION not in {spec_id for spec_id, _given, _latest in pending.resolved}


def test_rows_whose_new_keys_each_other_hold_are_left_naming_each_other(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """Two rows whose rewrites swap their replay keys wait for each other, so a pass changes
    nothing and both are left at version 1, each naming the other as the holder."""
    stores = Stores()
    first = _kind_recipe(
        stores, [_legacy_root(_PLACE, ["observationAbout_type"])], pair=("ops_a", "ocv_a")
    )
    second = _kind_recipe(
        stores, [_legacy_root(_PLACE, ["observationAbout_label"])], pair=("ops_b", "ocv_b")
    )
    bodies = {
        recipe["replay_key"]: {key: value for key, value in recipe.items() if key not in _HASHES}
        for recipe in (first, second)
    }
    rewrites = {
        first["replay_key"]: bodies[second["replay_key"]],
        second["replay_key"]: bodies[first["replay_key"]],
    }
    real = recipes_normal_form.normalised_recipe

    def scripted(recipe: Mapping[str, Any], **kwargs: Any) -> Any:
        return dataclasses.replace(
            real(recipe, **kwargs), recipe=rewrites[recipe["replay_key"]], rewritten=True
        )

    monkeypatch.setattr(recipes_normal_form, "normalised_recipe", scripted)
    before = _stored(stores)

    assert _run(stores) == 2

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    skips = {
        line["spec_id"]: line["holder"]
        for line in lines
        if line["event"] == "datasets_recipe_normalise_skipped"
    }
    assert skips == {"ops_a": "ops_b@ocv_b", "ops_b": "ops_a@ocv_a"}
    assert _stored(stores) == before


def test_a_row_another_run_swept_after_this_one_planned_stops_this_run_whole(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """The run locks each row it would write and finds one at version 2: a second run wrote
    it after this one read it. The run's transaction rolls back, so the other row it planned
    is left as it was too."""
    stores = Stores()
    first = _kind_recipe(stores, [_legacy_root(_PLACE, ["kind"])], pair=("ops_a", "ocv_a"))
    second = _kind_recipe(
        stores, [_legacy_root(_PLACE, ["observationAbout_type", "kind"])], pair=("ops_b", "ocv_b")
    )
    real = upgrades.bases_refused

    def then_swept(*args: Any) -> Any:
        with stores.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
                ({**first, "schema_version": 2}, "ops_a"),
            )
        return real(*args)

    monkeypatch.setattr(restore, "bases_refused", then_swept)

    assert _run(stores) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    events = {line["event"]: line for line in lines}
    assert events["datasets_recipes_normalise_refused"]["swept_elsewhere"] == "ops_a@ocv_a"
    rows = {row["subject_id"]: row for row in _stored(stores)}
    assert rows["ops_b"]["recipe"] == second


def _lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    """The run's lines, the `dry_run` flag and the `run_id`, null on a dry run, left out."""
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    return [
        {key: value for key, value in line.items() if key not in ("dry_run", "run_id")}
        for line in lines
    ]


def test_a_dry_run_writes_the_lines_the_real_run_writes(capsys: pytest.CaptureFixture[str]):
    """The dry run is the real run's transaction rolled back, so over rows taking every kind of
    outcome, a twin retired beside a row the run writes among them, its lines are the real
    run's, and it changes nothing."""
    stores = Stores()
    _kind_recipe(stores, [_legacy_root(_PLACE, ["party_kind", "kind"])], pair=("ops_a", "ocv_a"))
    _kind_recipe(stores, [_legacy_root(_PLACE, ["kind", "party_kind"])], pair=("ops_b", "ocv_b"))
    runner = {
        key: value for key, value in _legacy_root(_PLACE, []).items() if key != "stat_var_count"
    }
    _kind_recipe(stores, [{**runner, "options": dict(_FRAME_LAYOUT)}], pair=("ops_c", "ocv_c"))
    _kind_recipe(stores, [_legacy_root(_UNHELD, ["kind"])], pair=("ops_e", "ocv_e"))
    _pinned(
        stores,
        _op(
            "aggregate",
            {"frame_ref": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)})},
            unit=_CONSTANT,
        ),
        [_DAC, _IDS],
    )
    before = _stored(stores)

    dry = _run(stores, dry_run=True)
    dry_lines = _lines(capsys)
    assert _stored(stores) == before
    real = _run(stores)
    real_lines = _lines(capsys)

    assert (dry, dry_lines) == (real, real_lines)
    (summary,) = [line for line in real_lines if line["event"] == "datasets_recipes_normalised"]
    outcomes = {key: summary[key] for key in _OUTCOMES if summary[key]}
    assert outcomes == {
        "normalised": 1,
        "superseded": 1,
        "unchanged": 1,
        "root_unresolved": 1,
        "basis_undetermined": 1,
    }
    assert _stored(stores) != before


def test_the_survey_counts_copied_rows_and_rows_from_before_the_count(
    capsys: pytest.CaptureFixture[str],
):
    stores = Stores()
    _kind_recipe(stores, [_legacy_root(_PLACE, ["kind"])], pair=("ops_copied", "ocv_copied"))
    runner = {
        key: value for key, value in _legacy_root(_PLACE, []).items() if key != "stat_var_count"
    }
    _kind_recipe(stores, [runner], pair=("ops_uncounted", "ocv_uncounted"))
    # A row of the same shape already at version 2 waits on no mark.
    swept = _kind_recipe(
        stores, [{**runner, "options": dict(_FRAME_LAYOUT)}], pair=("ops_swept", "ocv_swept")
    )
    _store_recipe(stores, "ops_swept", "ocv_swept", {**swept, "schema_version": 2})
    before = _stored(stores)

    survey = restore.run_survey_recipes(
        datasets=stores.store, runner_since=stores.now + timedelta(days=1)
    )

    (line,) = _lines(capsys)
    assert survey == 0
    assert {
        key: line[key] for key in ("event", "recipes", "current", "uncounted_before_runner")
    } == {
        "event": "datasets_recipes_surveyed",
        "recipes": 3,
        "current": 1,
        "uncounted_before_runner": 1,
    }
    assert line["newest_copied_recorded_at"] == stores.now.isoformat()
    assert _stored(stores) == before


@pytest.mark.parametrize(
    ("change", "fault"),
    [
        (
            lambda body: {
                **body,
                "roots": [{**body["roots"][0], "options": {**_FRAME_LAYOUT, "columns": ["kind"]}}],
            },
            "kind_column",
        ),
        (
            lambda body: {**body, "roots": [{**body["roots"][0], "stat_var_count": 1}]},
            "mint_copy_unjudged",
        ),
        (
            lambda body: {
                **body,
                "tree": {
                    **body["tree"],
                    "op_spec": {
                        **body["tree"]["op_spec"],
                        "parameters": {**body["tree"]["op_spec"]["parameters"], "unit": _CONSTANT},
                    },
                },
            },
            "pin_without_basis",
        ),
        (lambda body: {**body, "roots": [*body["roots"], body["roots"][0]]}, "tree_not_canonical"),
        # The form test leaves op-specs to the engine, so a verb it does not parse is no fault.
        (
            lambda body: {
                **body,
                "tree": {**body["tree"], "op_spec": {**body["tree"]["op_spec"], "verb": "median"}},
            },
            None,
        ),
        (
            lambda body: {
                **body,
                "roots": [
                    {
                        **body["roots"][0],
                        "options": {**body["roots"][0]["options"], "pivot": "time_period"},
                    }
                ],
            },
            "root_not_read",
        ),
        (
            lambda body: {**body, "roots": [{**body["roots"][0], "scope": _SCOPE}]},
            "root_scoped",
        ),
        (lambda body: {**body, "frozen": "unreproducible"}, "frozen_marked"),
    ],
    ids=[
        "kind",
        "unjudged-copy",
        "pin-without-basis",
        "unreached-root",
        "verb-unsupported",
        "unread-option",
        "scoped",
        "frozen-mark",
    ],
)
def test_the_form_test_names_each_way_a_recipe_falls_short(change: Any, fault: str | None):
    stores = Stores()
    routed = _analysed(stores)
    assert forms.form_faults(routed["recipe"]) == []

    found = forms.form_faults(change(routed["recipe"]))
    assert [str(fault) for fault in found] == ([] if fault is None else [fault])


@pytest.mark.parametrize(
    ("change", "fault"),
    [
        (lambda body: {**body, "frozen": "unreproducible"}, "frozen_marked"),
        (lambda body: {**body, "roots": [{**body["roots"][0], "scope": _SCOPE}]}, "root_scoped"),
    ],
    ids=["frozen-mark", "scoped"],
)
def test_the_store_refuses_a_version_2_body_holding_a_mark_or_a_scope(change: Any, fault: str):
    """Only a version 1 row carries the owner's mark, and a version 2 root states no scope, so
    `write_recipe` refuses a body stating version 2 with either, under the hashes it gives."""
    stores = Stores()
    routed = _analysed(stores)
    body = change(routed["recipe"])
    record = forms.RecipeRecord(
        spec_id=routed["subject_id"],
        content_version=routed["content_version"],
        normal_form_hash=routed["normal_form_hash"],
        replay_key=routed["replay_key"],
        body=body,
    )

    assert forms.recipe_hashes(body) == forms.recipe_hashes(routed["recipe"])
    with pytest.raises(forms.RecipeFormRefused) as refused:
        stores.recipe_store.write_recipe(record)
    assert [str(found) for found in refused.value.faults] == [fault]


def test_a_rewrite_that_misses_the_canonical_form_is_listed_with_its_faults(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """The run writes version 2 only on a body the form test passes, so a rewrite that leaves a
    `kind` column, as one missing a rewrite rule would, leaves the row at version 1 with the
    faults named."""
    stores = Stores()
    old = _kind_recipe(stores, [_legacy_root(_PLACE, ["kind", "observationAbout_type"])])
    real = recipes_normal_form.normalised_recipe

    def missed(recipe: Mapping[str, Any], **kwargs: Any) -> Any:
        return dataclasses.replace(real(recipe, **kwargs), recipe=recipe)

    monkeypatch.setattr(recipes_normal_form, "normalised_recipe", missed)
    before = _stored(stores)

    assert _run(stores) == 1

    (skip,) = [
        line for line in _lines(capsys) if line["event"] == "datasets_recipe_normalise_skipped"
    ]
    assert {key: skip[key] for key in ("reason", "faults")} == {
        "reason": "form_unreached",
        "faults": ["kind_column"],
    }
    assert _stored(stores) == before
    assert old in [row["recipe"] for row in before]


def _swapped(node: dict[str, Any]) -> dict[str, Any]:
    """`node` with root indices 0 and 1 exchanged, its anchor roots included."""
    if "root" in node:
        return {**node, "root": 1 - node["root"]}
    swapped = {**node, "inputs": {slot: _swapped(child) for slot, child in node["inputs"].items()}}
    if "anchor_roots" in node:
        swapped["anchor_roots"] = [_swapped(anchor) for anchor in node["anchor_roots"]]
    return swapped


@pytest.mark.parametrize("stated", ["absent", "empty"])
def test_an_empty_anchor_roots_names_none_as_an_absent_one_does(stated: str):
    """A top node stating `anchor_roots: []` over roots stored out of walk order takes the
    derived anchor roots in root order, as one stating none does, so both hash as the route's
    row."""
    stores = Stores()
    request = {
        "tree": step(
            "quotient_of",
            _rolling(_aid(AID_V1)),
            _rolling(_aid(AID_V2)),
            on={"destination": "destination"},
        )
    }
    routed = _routed(stores, request)["recipe"]
    assert len(routed["tree"]["anchor_roots"]) == 2
    tree = {key: value for key, value in routed["tree"].items() if key != "anchor_roots"}
    if stated == "empty":
        tree["anchor_roots"] = []
    legacy = {**routed, "tree": _swapped(tree), "roots": routed["roots"][::-1]}

    canonical = forms.canonical_recipe(legacy)

    assert canonical["tree"] == routed["tree"]
    assert canonical["roots"] == routed["roots"]
    assert forms.recipe_hashes(canonical) == forms.recipe_hashes(routed)


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_key_the_route_takes_after_the_holder_check_leaves_that_row_held(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, dry_run: bool
):
    """A live row that takes a row's new replay key between the run's holder check and its
    write trips the key's unique index. The run rolls that row's write back alone, lists it
    as `replay_key_held` naming the row that took the key, and writes the others."""
    stores = Stores()
    raced = _kind_recipe(stores, [_legacy_root(_PLACE, ["kind"])])
    _kind_recipe(
        stores,
        [_legacy_root(_PLACE, ["kind", "observationAbout_type"])],
        pair=("ops_other", "ocv_other"),
    )
    real = upgrades.write_upgrade

    def raced_write(tx: Any, plan: Any, **kwargs: Any) -> Any:
        if plan.spec_id == "ops_pinned":
            # The analysis route stores the same computation under its own pair.
            tx.execute(
                "INSERT INTO datasets.frame_recipe (subject_id, content_version, "
                "normal_form_hash, replay_key, recipe, recorded_at) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (
                    "ops_route",
                    "ocv_route",
                    plan.upgraded["normal_form_hash"],
                    plan.upgraded["replay_key"],
                    plan.upgraded,
                    stores.now,
                ),
            )
        return real(tx, plan, **kwargs)

    monkeypatch.setattr(upgrades, "write_upgrade", raced_write)

    assert _run(stores, dry_run=dry_run) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert {key: skip[key] for key in ("spec_id", "reason", "holder")} == {
        "spec_id": "ops_pinned",
        "reason": "replay_key_held",
        "holder": "ops_route@ocv_route",
    }
    assert (summary["normalised"], summary["replay_key_held"]) == (1, 1)
    rows = {row["subject_id"]: row for row in _stored(stores)}
    assert rows["ops_pinned"]["recipe"] == raced
    assert rows["ops_other"]["recipe"].get("schema_version") == (None if dry_run else 2)


def test_a_root_a_shared_mark_settles_is_widened_as_a_copied_mint_record_is(
    capsys: pytest.CaptureFixture[str],
):
    """A `--shared` row's roots are copies of data-mcp mint records, so a flow root recorded
    with no columns gains the flow enrichment data-mcp's former replay sent for it, where a
    runner root would keep its columns."""
    stores = Stores()
    copy = _legacy_root(_FLOW, [])
    uncounted = {k: v for k, v in copy.items() if k not in ("stat_var_count", "rendering_shared")}
    _kind_recipe(stores, [uncounted])
    runner_since = stores.now + timedelta(days=1)

    assert _run(stores, runner_since=runner_since, shared=[("ops_pinned@ocv_pinned", False)]) == 0

    capsys.readouterr()
    (row,) = _stored(stores)
    (root,) = row["recipe"]["roots"]
    assert (root["options"].get("columns"), root["rendering_shared"]) == (_FLOW_COLUMNS, False)


def test_a_basis_contradicting_a_pins_readable_roots_refuses_the_run(
    capsys: pytest.CaptureFixture[str],
):
    """A pin over a root whose version cannot tell and a root deflated on the donor's prices
    takes the donor's basis alone, so a `--basis` naming another refuses the run, and one
    naming it writes the row."""
    stores = Stores()
    tree = _op(
        "aggregate",
        {"frame_ref": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)})},
        unit=_CONSTANT,
    )
    _pinned(stores, tree, [_DAC, _UNHELD])
    before = _stored(stores)

    assert _run(stores, bases=[(_PAIR, "unit", "recipient")]) == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (refused,) = [line for line in lines if line["event"] == "datasets_recipes_normalise_refused"]
    assert refused["bases_refused"][0]["reason"] == "basis_not_candidate"
    assert _stored(stores) == before

    assert _run(stores, bases=[(_PAIR, "unit", "donor")]) == 0
    capsys.readouterr()
    (row,) = _stored(stores)
    assert row["recipe"]["tree"]["op_spec"]["parameters"]["unit"] == _with(_CONSTANT, "donor")


def _two_pins() -> dict[str, Any]:
    """A comparison whose left pin reads the donor-deflated root beside an unread one, and
    whose right pin the recipient-deflated root beside it."""
    return _op(
        "compare",
        {
            "frame_ref": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)}),
            "right_frame_ref": _op("compare", {"frame_ref": _root(2), "right_frame_ref": _root(1)}),
        },
        left_unit=_CONSTANT,
        right_unit=_CONSTANT,
    )


def test_pins_needing_different_bases_are_listed_each_with_its_candidates(
    capsys: pytest.CaptureFixture[str],
):
    """Each undetermined pin is listed with its own candidates. The pair-wide `--basis` fits
    no basis to both and refuses the run; one `--basis` per pin settles the row."""
    stores = Stores()
    _pinned(stores, _two_pins(), [_DAC, _UNHELD, _IDS])
    before = _stored(stores)

    assert _run(stores, dry_run=True) == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert [(pin["pin"], pin["candidate_bases"]) for pin in skip["pins"]] == [
        ("left_unit", ["donor"]),
        ("right_unit", ["recipient"]),
    ]

    assert _run(stores, bases=[(_PAIR, None, "donor")]) == 1
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (refused,) = [line for line in lines if line["event"] == "datasets_recipes_normalise_refused"]
    assert refused["bases_refused"] == [
        {"pair": _PAIR, "basis": "donor", "reason": "basis_not_candidate"}
    ]
    assert _stored(stores) == before

    flags = [(_PAIR, "left_unit", "donor"), (_PAIR, "right_unit", "recipient")]
    assert _run(stores, bases=flags) == 0
    capsys.readouterr()
    (row,) = _stored(stores)
    parameters = row["recipe"]["tree"]["op_spec"]["parameters"]
    assert (parameters["left_unit"], parameters["right_unit"]) == (
        _with(_CONSTANT, "donor"),
        _with(_CONSTANT, "recipient"),
    )


def test_a_pair_wide_basis_settles_every_pin_it_fits(capsys: pytest.CaptureFixture[str]):
    """Pins whose readable roots all deflated on one basis take the pair-wide form."""
    stores = Stores()
    _pinned(stores, _two_pins(), [_DAC, _UNHELD, _DAC])

    assert _run(stores, bases=[(_PAIR, None, "donor")]) == 0
    capsys.readouterr()
    (row,) = _stored(stores)
    parameters = row["recipe"]["tree"]["op_spec"]["parameters"]
    assert parameters["left_unit"] == parameters["right_unit"] == _with(_CONSTANT, "donor")


def test_a_pin_name_is_its_parameter_or_its_path_where_the_tree_repeats_it():
    """A tree pinning `unit` on two op-specs names each by the slots leading to it."""
    tree = _op(
        "aggregate",
        {"frame_ref": _op("aggregate", {"frame_ref": _root(0)}, unit=_CONSTANT)},
        unit=_CONSTANT,
        right_unit=_CONSTANT,
    )

    assert sorted(recipes_normal_form.pin_names(tree).values()) == [
        "right_unit",
        "unit",
        "unit/frame_ref",
    ]


def test_a_shared_mark_for_a_row_the_rewrite_cannot_read_refuses_the_run(
    capsys: pytest.CaptureFixture[str],
):
    stores = Stores()
    uncounted = {k: v for k, v in _mint_copy().items() if k != "stat_var_count"}
    recipe = _kind_recipe(stores, [uncounted])
    broken = {**recipe, "tree": {**recipe["tree"], "inputs": {"frame_ref": _root(5)}}}
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
            (broken, "ops_pinned"),
        )
    before = _stored(stores)

    runner_since = stores.now + timedelta(days=1)
    assert _run(stores, runner_since=runner_since, shared=[(_PAIR, True)]) == 1

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (refused,) = [line for line in lines if line["event"] == "datasets_recipes_normalise_refused"]
    assert refused["shared_refused"] == [
        {"pair": _PAIR, "shared": True, "reason": "recipe_unreadable"}
    ]
    assert _stored(stores) == before


def _two_bases(stores: Stores) -> dict[str, Any]:
    """Store, under `ops_pinned`, a sum pinning a constant-price unit over roots that deflated
    on two bases, a row the run leaves as `basis_undetermined`, and return it."""
    inputs = {"frame_ref": _root(0), "right_frame_ref": _root(1)}
    return _pinned(
        stores,
        _op("aggregate", {"frame_ref": _op("compare", inputs)}, unit=_CONSTANT),
        [_DAC, _IDS],
    )


_ACCEPTED = "ops_pinned@ocv_pinned"


def test_an_accepted_row_is_marked_frozen_and_keeps_its_hashes_and_version(
    capsys: pytest.CaptureFixture[str],
):
    """`--accept` writes the owner's mark, the row's first skip reason, on a row the run leaves
    at version 1. The hashes read no such member and the version stays, so the row's columns
    stand, and the row then reads as frozen: its line says so and the run exits 0. A later
    run leaves the mark as it is."""
    stores = Stores()
    old = _two_bases(stores)

    assert _run(stores) == 1
    capsys.readouterr()

    assert _run(stores, accepts=[_ACCEPTED]) == 0
    (skip,) = [
        line for line in _lines(capsys) if line["event"] == "datasets_recipe_normalise_skipped"
    ]
    (row,) = _stored(stores)
    assert row["recipe"] == {**old, "frozen": "basis_undetermined"}
    assert (row["normal_form_hash"], row["replay_key"]) == (
        old["normal_form_hash"],
        old["replay_key"],
    )
    assert forms.recipe_hashes(row["recipe"]) == forms.recipe_hashes(old)
    assert {key: skip[key] for key in ("reason", "verdict", "frozen", "accepted")} == {
        "reason": "basis_undetermined",
        "verdict": "frozen",
        "frozen": "accepted",
        "accepted": "basis_undetermined",
    }

    assert _run(stores) == 0
    capsys.readouterr()
    assert _stored(stores) == [row]


def test_a_later_run_that_settles_an_accepted_row_writes_it_without_the_mark(
    capsys: pytest.CaptureFixture[str],
):
    """Acceptance never holds a row back: a run that brings a marked row to the canonical
    form, here once `--basis` settles its pin, writes version 2 without the mark."""
    stores = Stores()
    old = _two_bases(stores)
    _run(stores, accepts=[_ACCEPTED])
    capsys.readouterr()

    assert _run(stores, bases=[(_ACCEPTED, "unit", "recipient")]) == 0

    assert _summary(capsys)["normalised"] == 1
    (row,) = _stored(stores)
    assert "frozen" not in row["recipe"]
    assert row["recipe"] == _upgraded(_framed({**old, "tree": row["recipe"]["tree"]}))


@pytest.mark.parametrize(
    ("accepts", "reasons"),
    [
        # A row the run writes at version 2 leaves nothing to mark.
        (["ops_routed@ocv_routed"], ["row_normalised"]),
        # A pair holding a version 2 row.
        (["current"], ["pair_not_held"]),
        ([_ACCEPTED, _ACCEPTED], ["pair_repeated", "pair_repeated"]),
        # A jsonb row that is no object holds no body to mark.
        (["ops_array@ocv_array"], ["recipe_unreadable"]),
    ],
    ids=["row-normalised", "version-2-row", "repeated", "not-an-object"],
)
def test_an_accept_the_run_cannot_apply_stops_it_before_it_writes_and_exits_2(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    accepts: list[str],
    reasons: list[str],
):
    stores = Stores()
    _two_bases(stores)
    _kind_recipe(
        stores,
        [_legacy_root(_PLACE, ["kind", "observationAbout_type"])],
        pair=("ops_routed", "ocv_routed"),
    )
    current = _kind_recipe(
        stores, [_legacy_root(_FLOW, sorted(_COLUMNS))], pair=("ops_current", "ocv_current")
    )
    _store_recipe(stores, "ops_current", "ocv_current", {**current, "schema_version": 2})
    array = _kind_recipe(stores, [_legacy_root(_PLACE, ["kind"])], pair=("ops_array", "ocv_array"))
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
            ([array], "ops_array"),
        )
    named = ["ops_current@ocv_current" if pair == "current" else pair for pair in accepts]
    before = _stored(stores)

    with pytest.raises(upgrades.AcceptRefused):
        _run(stores, accepts=named)

    (refused,) = _lines(capsys)
    assert refused["event"] == "datasets_recipes_normalise_refused"
    assert [entry["reason"] for entry in refused["accepts_refused"]] == reasons
    assert _stored(stores) == before

    def refuse(**_: Any) -> int:
        raise upgrades.AcceptRefused

    monkeypatch.setattr("dfo_apis.maintenance.recipes.restore.run_normalise_recipes", refuse)
    monkeypatch.setattr("dfo_apis.maintenance.descriptions.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.recipes.restore.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.references.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.render_ahead.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.upkeep.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.descriptions.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.recipes.restore.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.references.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.render_ahead.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.maintenance.upkeep.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.presentation.store.provider.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.presentation.store.provider.close_shared_pool", lambda: None)
    argv = ["normalise-recipes", f"--runner-since={_RUNNER_SINCE.isoformat()}"]
    assert main([*argv, f"--accept={named[0]}"]) == 2


def _drawing_presentation(pair: tuple[str, str]) -> FakePresentationStore:
    """A Presentation store where two card heads and two live share slots draw `pair`: an
    earlier revision, a snapshot share and an earlier share revision drawing it count for
    nothing."""
    other = ("ops_other", "ocv_other")
    presentation = FakePresentationStore()
    revisions = presentation.state.component_revisions
    revisions["cmp_a"] = [_revision(*pair, "rnf_a", 1)]
    revisions["cmp_b"] = [_revision(*other, "rnf_b", 1), _revision(*pair, "rnf_b", 2)]
    revisions["cmp_c"] = [_revision(*pair, "rnf_c", 1), _revision(*other, "rnf_c", 2)]
    slot = {"component_id": "cmp_a", "component_revision": 1}
    framed = {**slot, "frame_spec_id": pair[0], "frame_content_version": pair[1]}
    elsewhere = {**slot, "frame_spec_id": other[0], "frame_content_version": other[1]}
    shares = {
        "Sh_live": ("live", [[framed, framed]]),
        "Sh_moved": ("live", [[framed], [elsewhere]]),
        "Sh_snap": ("snapshot", [[framed]]),
    }
    state = presentation.state
    for share_id, (mode, revisions_slots) in shares.items():
        state.shares[share_id] = {"id": share_id, "mode": mode, "deleted_at": None}
        state.share_revisions[share_id] = []
        for revision, slots in enumerate(revisions_slots, start=1):
            state.share_revisions[share_id].append({"revision": revision})
            state.share_slots[(share_id, revision)] = [
                {"slot": number, **row} for number, row in enumerate(slots, start=1)
            ]
    return presentation


@pytest.mark.parametrize(
    ("down", "answers"),
    [(None, True), ("accepts", False), ("frozen-cards", False)],
    ids=["presentation", "presentation-down", "frozen-card-count-down"],
)
def test_an_accept_names_the_cards_and_live_slots_whose_analysis_it_ends(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    down: str | None,
    answers: bool,
):
    """Accepting a row as frozen ends every later analysis on the cards drawing its frame, so
    the run names, for each row it marks, the card heads and live share slots drawing it, and
    their totals on the summary: unknown, with the failure's class, when Presentation cannot
    answer, the frozen-card count failing first included."""
    stores = Stores()
    _two_bases(stores)
    presentation = _drawing_presentation(("ops_pinned", "ocv_pinned"))

    class Down:
        def transaction(self, *, deadline: float | None = None) -> Any:
            raise PoolTimeoutError("no connection free")

    if down == "frozen-cards":
        monkeypatch.setattr(restore, "drawing_cards", lambda *_: ({}, PoolTimeoutError.__name__))
    assert _run(stores, Down() if down == "accepts" else presentation, accepts=[_ACCEPTED]) == 0

    lines = _lines(capsys)
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    counts = (2, 2) if answers else (None, None)
    assert (skip["card_heads"], skip["share_slots"]) == counts
    assert (summary["accepted_card_heads"], summary["accepted_share_slots"]) == counts
    assert summary.get("presentation_error") == (None if answers else "PoolTimeoutError")
    (row,) = _stored(stores)
    assert row["recipe"]["frozen"] == "basis_undetermined"


def test_an_accept_is_judged_once_the_write_set_is_settled(capsys: pytest.CaptureFixture[str]):
    """A row the run plans to write but leaves, its new replay key held by a version 2 row
    that does not reproduce its hashes, takes the owner's mark, and the run exits 0."""
    stores = Stores()
    analysed = _analysed(stores)
    old = {**_unsorted(analysed["recipe"]), "schema_version": 1}
    _store_recipe(stores, "ops_earlier", "ocv_earlier", old)
    holder = {**analysed["recipe"], "execution_identity": "engine-other"}
    _store_recipe(stores, analysed["subject_id"], analysed["content_version"], holder)

    assert _run(stores, accepts=["ops_earlier@ocv_earlier"]) == 0

    lines = _lines(capsys)
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert {key: skip[key] for key in ("reason", "verdict", "frozen", "accepted")} == {
        "reason": "replay_key_held",
        "verdict": "frozen",
        "frozen": "accepted",
        "accepted": "replay_key_held",
    }
    assert (summary["accepted"], summary["left_settleable"]) == (1, 0)
    rows = {row["subject_id"]: row["recipe"] for row in _stored(stores)}
    assert rows["ops_earlier"] == {**old, "frozen": "replay_key_held"}


def test_a_skip_line_names_the_mark_the_summary_counts(capsys: pytest.CaptureFixture[str]):
    """An accepted row whose verdict an earlier rule decides, here a root the runner does not
    read, still names the mark it holds on its line, as the summary counts it, in the run that
    writes the mark and in a later one."""
    options = {**_FRAME_LAYOUT, "pivot": "time_period", "columns": ["a"]}
    stores = Stores()
    _kind_recipe(stores, [{**_legacy_root(_PLACE, []), "options": options}])
    (row,) = _stored(stores)
    pair = f"{row['subject_id']}@{row['content_version']}"

    for accepts in ([pair], []):
        assert _run(stores, accepts=accepts) == 0
        lines = _lines(capsys)
        (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
        (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
        assert (skip["frozen"], skip["accepted"], summary["accepted"]) == (
            "root_not_read",
            "form_unreached",
            1,
        )


def test_a_survey_refuses_an_accept_it_would_not_apply_and_exits_2(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """`--survey` writes nothing, so an `--accept` beside it is refused before any store is
    read, and the task exits 2."""

    def unreached() -> None:
        pytest.fail("a refused survey opens no pool")

    monkeypatch.setattr("dfo_apis.maintenance.descriptions.shared_pool", unreached)
    monkeypatch.setattr("dfo_apis.maintenance.recipes.restore.shared_pool", unreached)
    monkeypatch.setattr("dfo_apis.maintenance.references.shared_pool", unreached)
    monkeypatch.setattr("dfo_apis.maintenance.render_ahead.shared_pool", unreached)
    monkeypatch.setattr("dfo_apis.maintenance.upkeep.shared_pool", unreached)
    argv = ["normalise-recipes", f"--runner-since={_RUNNER_SINCE.isoformat()}", "--survey"]

    assert main([*argv, f"--accept={_ACCEPTED}"]) == 2

    (refused,) = _lines(capsys)
    assert refused["event"] == "datasets_recipes_normalise_refused"
    assert refused["accepts_refused"] == [{"pair": _ACCEPTED, "reason": "survey_reads"}]


def _scoped_identity() -> tuple[dict[str, Any], dict[str, Any]]:
    """A dataset identity and the identity a mint of it under `_SCOPE` serves."""
    base = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "Person",
            "measured_property": "count",
        },
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    served = apply_scope_surgery(base, scope=Scope.model_validate(_SCOPE))
    return base, served


_SCOPE = {"entities": {"observationAbout": ["country/KEN"]}}


def _scoped_row(stores: Stores, *, registered: dict[str, Any], spec_id: str) -> dict[str, Any]:
    """Register `registered` and store, under `ops_pinned`, a sum over one root of `spec_id`
    the runner recorded under `_SCOPE`, and return the recipe."""
    recomputed = recompute_identity(registered)
    with stores.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry "
            "(spec_id, identity_version, identity_bytes, identity_digest) VALUES (%s, %s, %s, %s)",
            (recomputed.spec_id, "spec1", recomputed.identity_bytes, recomputed.identity_digest),
        )
        tx.execute(
            "INSERT INTO datasets.spec_definition (spec_id, schema_version, definition) "
            "VALUES (%s, %s, %s)",
            (recomputed.spec_id, 1, json.dumps({"identity": recomputed.identity})),
        )
    root = {
        "schema_version": 1,
        "frame": {"spec_id": spec_id, "content_version": _CV},
        "dataset": {"spec_id": spec_id, "content_version": _CV},
        "options": dict(_FRAME_LAYOUT),
        "scope": _SCOPE,
    }
    recipe = {
        "schema_version": 1,
        "tree": _op("aggregate", {"frame_ref": _root(0)}),
        "roots": [root],
        "execution_identity": "engine-1",
    }
    normal, key = _hashes(recipe)
    recipe = {**recipe, "normal_form_hash": normal, "replay_key": key}
    _store_recipe(stores, "ops_pinned", "ocv_pinned", recipe)
    return recipe


def test_a_scope_that_is_a_fixed_point_of_its_roots_spec_is_cleared_and_no_hash_moves(
    capsys: pytest.CaptureFixture[str],
):
    """A root whose `spec_id` names the identity a mint served under its scope, the registered
    definition that scope leaves as it is, reads the rows the scope kept by its spec alone, so
    the run clears the scope and writes version 2 under the stored hashes."""
    stores = Stores()
    _, served = _scoped_identity()
    old = _scoped_row(stores, registered=served, spec_id=recompute_identity(served).spec_id)

    assert _run(stores) == 0

    assert _summary(capsys)["normalised"] == 1
    (row,) = _stored(stores)
    assert row["recipe"]["roots"][0]["scope"] == {}
    assert row["recipe"]["schema_version"] == 2
    assert (row["normal_form_hash"], row["replay_key"]) == (
        old["normal_form_hash"],
        old["replay_key"],
    )


def _posted_aid_identity() -> dict[str, Any]:
    """The fixture aid identity with its type-of-flow and aid-type slots unbound, which the
    code index's canonical form binds (`dfo_data_tools.indexes.code_index.views.members.canonical_identity`), so its served
    id differs from the scope's surgery alone."""
    identity = imputed_education_aid_identity(source=IMPUTED_PROVENANCE)
    for slot in identity["slots"]:
        if slot["property"] in ("crsTypeOfFlow", AID_TYPE):
            slot["binding"] = {"state": "unbound"}
    return identity


def test_a_get_data_root_naming_the_served_scoped_id_has_its_scope_cleared(
    capsys: pytest.CaptureFixture[str],
):
    """data-mcp's `get_data` records a scoped root's `dataset.spec_id` as the id the mint served
    (`kinds.spec_id.served_identity`: the scope applied, then the code index's canonical form,
    which here binds two slots). That served definition is a fixed point of the recorded scope,
    so the run clears the scope and writes the row at version 2 under its stored hashes."""
    stores = Stores()
    posted = recompute_identity(_posted_aid_identity())
    scope = Scope.model_validate(_SCOPE)
    served = served_identity(posted.identity, scope=scope, code_index=get_index())
    assert served is not None
    assert (
        served.spec_id
        != recompute_identity(apply_scope_surgery(posted.identity, scope=scope)).spec_id
    )
    old = _scoped_row(stores, registered=dict(served.identity), spec_id=served.spec_id)

    assert _run(stores) == 0

    assert _summary(capsys)["normalised"] == 1
    (row,) = _stored(stores)
    assert row["recipe"]["roots"][0]["scope"] == {}
    assert row["recipe"]["schema_version"] == 2
    assert (row["normal_form_hash"], row["replay_key"]) == (
        old["normal_form_hash"],
        old["replay_key"],
    )


@pytest.mark.parametrize("registered", [True, False], ids=["base-registered", "unregistered"])
def test_a_scope_its_roots_spec_does_not_prove_leaves_the_row_scope_unverified(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, registered: bool
):
    """A root whose `spec_id` is the definition the scope narrows, not the one the mint
    served, would read every member, so the run leaves its row at version 1 as
    `scope_unverified`, an operator's to settle, which a bare replay refuses as retryable
    `recipe_not_migrated` (`_verdict_cases`). So does a root whose spec is not registered."""
    stores = Stores()
    base, _ = _scoped_identity()
    spec_id = recompute_identity(base).spec_id
    if registered:
        _scoped_row(stores, registered=base, spec_id=spec_id)
    else:
        _scoped_row(stores, registered=_scoped_identity()[1], spec_id=spec_id)
    before = _stored(stores)

    assert _run(stores) == 1

    (skip,) = [
        line for line in _lines(capsys) if line["event"] == "datasets_recipe_normalise_skipped"
    ]
    assert {key: skip[key] for key in ("reason", "unverified_scopes", "verdict")} == {
        "reason": "scope_unverified",
        "unverified_scopes": [f"{spec_id}@{_CV}"],
        "verdict": "settleable",
    }
    assert _stored(stores) == before


def test_a_root_stating_a_scope_leaves_the_row_scope_unverified(
    capsys: pytest.CaptureFixture[str],
):
    """The runner reads a root by its dataset alone, so a root stating a scope would read every
    member its dataset holds unless its `spec_id` already names the scoped identity. A row
    holding one stays at version 1, whole, as `scope_unverified`, naming the root, whose scope
    the run cannot show its spec applies."""
    stores = Stores()
    root = {
        **_legacy_root(_PLACE, []),
        "options": dict(_FRAME_LAYOUT),
        "scope": {"entities": {"observationAbout": ["country/KEN"]}},
    }
    _kind_recipe(stores, [root])
    before = _stored(stores)

    assert _run(stores) == 1

    (skip,) = [
        line for line in _lines(capsys) if line["event"] == "datasets_recipe_normalise_skipped"
    ]
    assert {key: skip[key] for key in ("reason", "unverified_scopes")} == {
        "reason": "scope_unverified",
        "unverified_scopes": [f"{_PLACE}@{_CV}"],
    }
    assert _stored(stores) == before


def test_a_root_stored_with_null_options_takes_the_routes_bare_request(
    capsys: pytest.CaptureFixture[str],
):
    """Options stored as `null` read as `{}`, as the runner reads them
    (`root_options.record_rendering`), so the root takes the route's bare request: the
    frame-layout file and no columns."""
    stores = Stores()
    root = {**_legacy_root(_PLACE, []), "options": None}
    old = _kind_recipe(stores, [root])

    assert _run(stores) == 0
    assert _kind_summary(capsys)["normalised"] == 1
    (row,) = _stored(stores)
    assert row["recipe"] == _upgraded({**old, "roots": [_rewritten(root, _FRAME_LAYOUT)]})
