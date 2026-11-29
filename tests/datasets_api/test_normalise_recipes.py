"""`maintenance normalise-recipes`: a recipe stored with its root columns or `groupby.by` out of
order gets the
recipe and hashes the analysis route stores for the same tree, and the card revisions drawing
its frame move to the new `normal_form_hash`, over the SQLite dataset store double and the
Presentation store fake."""

from __future__ import annotations

import hashlib
import json
from typing import Any, get_args

import pytest
import rfc8785

from artifact_store import Tier
from datasets_api import analysis_roots, maintenance
from datasets_api.analysis import AnalysisRequest, run_analysis
from datasets_api.maintenance import main, run_normalise_recipes
from datasets_api.mint_models import MintOptions
from datasets_api.render import STATISTICS_MEDIA_TYPE, artifact_rendering
from datasets_api.version_store import LiveVersionRecordWriter
from datasets_api.versions import RENDER_FORMAT, ArtifactRecord
from dfo_analysis_engine.op_spec import OpSpec, PinnedUnit
from dfo_analysis_engine.recipe import normal_form, normal_form_hash, replay_key, root_identity
from dfo_analysis_engine.rolling import PairingKeysUnstatedError
from materialise.formats import FRAME1_MEDIA_TYPE
from tests.presentation_store.conftest import FakePresentationStore

from ._analysis_doubles import AID, AID_V1, Stores, dataset, source, step
from ._render_inputs import SITE

_COLUMNS = ["party_kind", "financingRecipient_type"]
# The serving code index's enrichment digest each run reads.
_DIGEST = "e" * 64


_FRAME_LAYOUT = {"format": "parquet", "bundle": False, "layout": "frame"}


def _digest() -> str:
    return _DIGEST


def _link_file(
    stores: Stores,
    spec_id: str,
    content_version: str,
    options: dict[str, Any],
    *,
    digest: str | None,
) -> None:
    """Link to the version a file of `options`, its frame-layout file when they name columns,
    else its stored frame, under the key `digest` salts (`version_store.enriched_rendering_key`)."""
    stored = stores.artifact_store.put(f"{spec_id}{options}".encode(), tier=Tier.working)
    if options.get("columns"):
        rendering = artifact_rendering(MintOptions.model_validate(options), site=SITE)
        media_type = STATISTICS_MEDIA_TYPE
    else:
        rendering, media_type = {}, FRAME1_MEDIA_TYPE
    LiveVersionRecordWriter(store=stores.store, now=lambda: stores.now).record_artifact(
        subject_id=spec_id,
        content_version=content_version,
        artifact=ArtifactRecord(
            artifact_digest=stored.digest,
            rendering=rendering,
            media_type=media_type,
            enrichment_digest=digest,
        ),
    )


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
    old = {**recipe, "roots": [{**root, "options": options}]}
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


def _store_version(
    stores: Stores, spec_id: str, content_version: str, coverage: dict[str, Any]
) -> None:
    """Record the version `{spec_id, content_version}` with `coverage`."""
    with stores.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at, prepared_at, definition, coverage, "
            "citation, trace, warnings) "
            "VALUES (%s, 'spec', %s, 1, '{}', %s, %s, '{}', %s, '{}', '{}', '[]')",
            (
                spec_id,
                content_version,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                json.dumps(coverage),
            ),
        )


def _roles_coverage(roles: list[str]) -> dict[str, Any]:
    return {"rows": 1, "dimensions": [{"label": role, "count": 1} for role in roles]}


def _route_recorded(recipe: dict[str, Any]) -> dict[str, Any]:
    """`recipe` with each root recorded as the analysis route's `_root` records it, from a file
    the serving code index stamped, and its hashes computed again. The doubles' root source
    names each root's frame by its dataset version."""
    roots = [
        analysis_roots._root(
            spec_id=root["dataset"]["spec_id"],
            content_version=root["dataset"]["content_version"],
            options=root["options"],
            artifact=None,
            rows=1,
            source=None,
            stamp=_DIGEST,
        ).record
        for root in recipe["roots"]
    ]
    rebuilt = {key: value for key, value in recipe.items() if key not in _HASH_KEYS}
    rebuilt["roots"] = roots
    rebuilt["tree"] = _framed(rebuilt["tree"], roots)
    normal, key = _hashes(rebuilt)
    return {**rebuilt, "normal_form_hash": normal, "replay_key": key}


_HASH_KEYS = ("normal_form_hash", "replay_key")


def _framed(node: dict[str, Any], roots: list[dict[str, Any]]) -> dict[str, Any]:
    """`node` with each root node naming its record's frame, as the analysis route computes a
    tree (`dfo_analysis_engine.evaluate`)."""
    if "root" in node:
        return {**node, "frame": roots[node["root"]]["frame"]} if "frame" in node else node
    framed = {
        **node,
        "inputs": {slot: _framed(child, roots) for slot, child in node["inputs"].items()},
    }
    if "anchor_roots" in node:
        framed["anchor_roots"] = [_framed(anchor, roots) for anchor in node["anchor_roots"]]
    return framed


def _analysed(stores: Stores, tree: dict[str, Any] = _SUMMED) -> dict[str, Any]:
    """The recipe row the analysis route stores for `tree`, its roots recorded as `_root`
    records them, over an aid version whose frame holds a party role."""
    run_analysis(
        AnalysisRequest.model_validate({"tree": tree}),
        source=source(stores),
        stores=stores.analysis(),
    )
    (row,) = _stored(stores)
    recipe = _route_recorded(row["recipe"])
    _store_recipe(stores, row["subject_id"], row["content_version"], recipe)
    _store_version(stores, AID, AID_V1, _roles_coverage(["financingRecipient", "origin", "years"]))
    for root in recipe["roots"]:
        _link_file(stores, AID, AID_V1, root["options"], digest=_DIGEST)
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
    "unchanged",
    "replay_key_held",
    "unreproducible",
    "basis_undetermined",
    "root_unresolved",
    "anchor_undetermined",
)
_COUNTS = ("normalised", "revisions", "replay_key_held", "unreproducible", "basis_undetermined")


def _summary(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    """The summary's counts, once its outcome counts are checked to add up to its recipes."""
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert sum(summary[key] for key in _OUTCOMES) == summary["recipes"], summary
    return {key: summary[key] for key in _COUNTS}


@pytest.mark.parametrize(
    "rendering",
    [{"columns": _COLUMNS}, {"columns": _COLUMNS, "groupby": {"by": _BY, "op": "sum"}}],
    ids=["columns", "groupby"],
)
def test_a_recipe_stored_unsorted_gets_the_analysis_routes_recipe_and_its_cards_follow(
    capsys: pytest.CaptureFixture[str], rendering: dict[str, Any]
):
    stores = Stores()
    analysed = _analysed(stores, _summed(rendering))
    spec_id, content_version = analysed["subject_id"], analysed["content_version"]
    old = _unsorted(analysed["recipe"])
    _store_recipe(stores, spec_id, content_version, old)
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision(spec_id, content_version, old["normal_form_hash"], 1),
        _revision(spec_id, content_version, old["normal_form_hash"], 2),
    ]
    # Another frame's card under the same hash moves only when that frame's recipe does.
    presentation.state.component_revisions["cmp_other"] = [
        _revision("ops_other", "ocv_other", old["normal_form_hash"], 1)
    ]

    def revisions() -> dict[str, list[dict]]:
        # A fake transaction replaces the state's mappings when it commits.
        return presentation.state.component_revisions

    before = (_stored(stores), json.dumps(revisions(), sort_keys=True))

    dry = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=presentation,
        dry_run=True,
    )

    assert (dry, _summary(capsys)) == (
        0,
        {
            "normalised": 1,
            "revisions": 2,
            "replay_key_held": 0,
            "unreproducible": 0,
            "basis_undetermined": 0,
        },
    )
    assert (_stored(stores), json.dumps(revisions(), sort_keys=True)) == before

    skipped = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=presentation,
    )

    assert (skipped, _summary(capsys)) == (
        0,
        {
            "normalised": 1,
            "revisions": 2,
            "replay_key_held": 0,
            "unreproducible": 0,
            "basis_undetermined": 0,
        },
    )
    (row,) = _stored(stores)
    assert {key: row[key] for key in ("normal_form_hash", "replay_key", "recipe")} == {
        key: analysed[key] for key in ("normal_form_hash", "replay_key", "recipe")
    }
    assert [r["frame_rendering"] for r in revisions()["cmp_drawn"]] == [
        {"normal_form_hash": analysed["normal_form_hash"]}
    ] * 2
    assert revisions()["cmp_other"][0]["frame_rendering"] == {
        "normal_form_hash": old["normal_form_hash"]
    }

    after = (_stored(stores), json.dumps(revisions(), sort_keys=True))
    again = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=presentation,
    )

    assert (again, _summary(capsys)) == (
        0,
        {
            "normalised": 0,
            "revisions": 0,
            "replay_key_held": 0,
            "unreproducible": 0,
            "basis_undetermined": 0,
        },
    )
    assert (_stored(stores), json.dumps(revisions(), sort_keys=True)) == after


@pytest.mark.parametrize("reason", ["replay_key_held", "unreproducible"])
def test_a_recipe_it_cannot_normalise_safely_is_reported_and_left_as_it_is(
    capsys: pytest.CaptureFixture[str], reason: str
):
    stores = Stores()
    analysed = _analysed(stores)
    old = _unsorted(analysed["recipe"])
    if reason == "unreproducible":
        # A key computed over identities the stored recipe does not name.
        old = {**old, "replay_key": "rpk_" + "0" * 32}
    # The same tree stored unsorted under an earlier frame of its own.
    _store_recipe(stores, "ops_earlier", "ocv_earlier", old)
    if reason == "unreproducible":
        with stores.store.transaction() as tx:
            tx.execute(
                "DELETE FROM datasets.frame_recipe WHERE subject_id = %s",
                (analysed["subject_id"],),
            )
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_earlier"] = [
        _revision("ops_earlier", "ocv_earlier", old["normal_form_hash"], 1)
    ]
    before = (_stored(stores), json.dumps(presentation.state.component_revisions))

    skipped = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=presentation,
    )

    assert skipped == 1
    assert _summary(capsys) == {
        "normalised": 0,
        "revisions": 0,
        "replay_key_held": int(reason == "replay_key_held"),
        "unreproducible": int(reason == "unreproducible"),
        "basis_undetermined": 0,
    }
    assert (_stored(stores), json.dumps(presentation.state.component_revisions)) == before


def test_a_rewrite_that_keeps_its_own_replay_key_is_normalised(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    stores = Stores()
    analysed = _analysed(stores)
    old = _unsorted(analysed["recipe"])
    _store_recipe(stores, "ops_earlier", "ocv_earlier", old)
    with stores.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.frame_recipe WHERE subject_id = %s", (analysed["subject_id"],)
        )
    # A rewrite the normal form ignores: the recipe's own row holds the key it computes.
    monkeypatch.setattr(
        maintenance, "_recipe_hashes", lambda _: (old["normal_form_hash"], old["replay_key"])
    )

    skipped = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=FakePresentationStore(),
    )

    assert skipped == 0
    assert _summary(capsys) == {
        "normalised": 1,
        "revisions": 0,
        "replay_key_held": 0,
        "unreproducible": 0,
        "basis_undetermined": 0,
    }
    (row,) = _stored(stores)
    assert row["recipe"]["roots"][0]["options"]["columns"] == sorted(_COLUMNS)


def test_normalise_recipes_exits_non_zero_when_it_skips_a_recipe(monkeypatch):
    ran: list[bool] = []

    def run(
        *, datasets: object, presentation: object, enrichment_digest: object, dry_run: bool
    ) -> int:
        ran.append(dry_run)
        return 1

    monkeypatch.setattr("datasets_api.maintenance.run_normalise_recipes", run)
    monkeypatch.setattr("datasets_api.maintenance.shared_pool", lambda: None)
    monkeypatch.setattr("datasets_api.maintenance.close_shared_pool", lambda: None)
    monkeypatch.setattr("presentation_store.provider.shared_pool", lambda: None)
    monkeypatch.setattr("presentation_store.provider.close_shared_pool", lambda: None)

    assert main(["normalise-recipes", "--dry-run"]) == 1
    assert ran == [True]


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
            "VALUES (%s, 'spec', %s, 1, '{}', %s, %s, %s, '{}', '{}', '{}', '[]', %s)",
            (
                spec_id,
                _CV,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                json.dumps({"identity": {"facets": unit}}),
                None if series is None else json.dumps(series),
            ),
        )


def _root(index: int) -> dict[str, Any]:
    return {"frame": {"spec_id": "spec_frame", "content_version": "cv_frame"}, "root": index}


def _op(verb: str, inputs: dict[str, Any], **parameters: Any) -> dict[str, Any]:
    """A derived node of `verb` over `inputs`, its slots also named in its parameters."""
    slots = {slot: {"spec_id": "ops_in", "content_version": "ocv_in"} for slot in inputs}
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
    for spec_id in roots:
        if spec_id != _UNHELD:
            _store_root(stores, spec_id)
    recipe = {
        "tree": tree,
        "roots": [
            {"dataset": {"spec_id": spec_id, "content_version": _CV}, "options": options or {}}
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
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision("ops_pinned", "ocv_pinned", old["normal_form_hash"], 1)
    ]

    def state() -> tuple[list[dict[str, Any]], str]:
        # A fake transaction replaces the state's mappings when it commits.
        return _stored(stores), json.dumps(presentation.state.component_revisions, sort_keys=True)

    before = state()

    dry = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=presentation,
        dry_run=True,
    )

    assert (dry, _summary(capsys)) == (
        0,
        {
            "normalised": 1,
            "revisions": 1,
            "replay_key_held": 0,
            "unreproducible": 0,
            "basis_undetermined": 0,
        },
    )
    assert state() == before

    assert (
        run_normalise_recipes(
            datasets=stores.store,
            enrichment_digest=_digest,
            now=lambda: stores.now,
            presentation=presentation,
        )
        == 0
    )
    (row,) = _stored(stores)
    parameters = row["recipe"]["tree"]["op_spec"]["parameters"]
    assert {name: parameters[name] for name in migrated} == migrated
    expected = {**old, "tree": row["recipe"]["tree"]}
    del expected["normal_form_hash"], expected["replay_key"]
    normal, key = _hashes(expected)
    assert (row["normal_form_hash"], row["replay_key"]) == (normal, key)
    assert (row["recipe"]["normal_form_hash"], row["recipe"]["replay_key"]) == (normal, key)
    assert normal != old["normal_form_hash"]
    assert presentation.state.component_revisions["cmp_drawn"][0]["frame_rendering"] == {
        "normal_form_hash": normal
    }
    capsys.readouterr()

    after = state()

    assert (
        run_normalise_recipes(
            datasets=stores.store,
            enrichment_digest=_digest,
            now=lambda: stores.now,
            presentation=presentation,
        )
        == 0
    )
    assert _summary(capsys)["normalised"] == 0
    assert state() == after


@pytest.mark.parametrize(
    ("roots", "inputs", "cause", "named"),
    [
        (
            [_DAC, _IDS],
            {"frame_ref": _root(0), "right_frame_ref": _root(1)},
            "several_bases",
            [_DAC, _IDS],
        ),
        ([_UNRECORDED], {"frame_ref": _root(0)}, "no_series_record", [_UNRECORDED]),
        ([_POP], {"frame_ref": _root(0)}, "no_basis", [_POP]),
        # A root whose version cannot tell is named alone.
        (
            [_DAC, _UNHELD],
            {"frame_ref": _root(0), "right_frame_ref": _root(1)},
            "root_unread",
            [_UNHELD],
        ),
        ([_UNKNOWN_RECIPE], {"frame_ref": _root(0)}, "unknown_recipe", [_UNKNOWN_RECIPE]),
        (
            [_NO_DEFLATOR_ROLE],
            {"frame_ref": _root(0)},
            "no_single_deflator_role",
            [_NO_DEFLATOR_ROLE],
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
def test_a_pin_whose_roots_give_no_single_basis_is_reported_and_left_as_it_is(
    capsys: pytest.CaptureFixture[str],
    roots: list[str],
    inputs: dict[str, Any],
    cause: str,
    named: list[str],
):
    stores = Stores()
    # `unit` reads every root under its op-spec.
    old = _pinned(
        stores, _op("aggregate", {"frame_ref": _op("compare", inputs)}, unit=_CONSTANT), roots
    )
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision("ops_pinned", "ocv_pinned", old["normal_form_hash"], 1)
    ]
    before = (_stored(stores), json.dumps(presentation.state.component_revisions))

    skipped = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=presentation,
    )

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert (skipped, {key: summary[key] for key in _COUNTS}) == (
        1,
        {
            "normalised": 0,
            "revisions": 0,
            "replay_key_held": 0,
            "unreproducible": 0,
            "basis_undetermined": 1,
        },
    )
    assert {key: skip[key] for key in ("reason", "parameter", "roots", "cause")} == {
        "reason": "basis_undetermined",
        "parameter": "unit",
        "roots": [f"{spec_id}@{_CV}" for spec_id in named],
        "cause": cause,
    }
    assert (_stored(stores), json.dumps(presentation.state.component_revisions)) == before


@pytest.mark.parametrize("sort", ["written", "unreproducible"])
def test_a_recipe_whose_pin_basis_is_undetermined_takes_one_outcome(
    capsys: pytest.CaptureFixture[str], sort: str
):
    """The sort of a root's options and the pin's basis are separate rewrites, and a recipe
    takes one outcome. With unsorted columns and a pin its roots give two bases, it is sorted
    and counted `basis_undetermined` under the replay key the run writes. A sort it cannot
    take leaves it whole and counted under that reason alone, its line naming the pin."""
    stores = Stores()
    tree = _op(
        "aggregate",
        {"frame_ref": _op("compare", {"frame_ref": _root(0), "right_frame_ref": _root(1)})},
        unit=_CONSTANT,
    )
    # A key computed over identities the stored recipe does not name.
    stored_key = "rpk_" + "0" * 32 if sort == "unreproducible" else None
    options = {**_FRAME_LAYOUT, "columns": _COLUMNS}
    old = _pinned(stores, tree, [_DAC, _IDS], options=options, replay_key=stored_key)
    sorted_options = {**options, "columns": sorted(_COLUMNS)}
    for spec_id in (_DAC, _IDS):
        _link_file(stores, spec_id, _CV, sorted_options, digest=None)
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision("ops_pinned", "ocv_pinned", old["normal_form_hash"], 1)
    ]
    before = _stored(stores)

    skipped = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=presentation,
    )

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert sum(summary[key] for key in _OUTCOMES) == summary["recipes"] == 1
    assert skipped == 1
    assert {key: summary[key] for key in _COUNTS} == {
        "normalised": 0,
        "revisions": int(sort == "written"),
        "replay_key_held": 0,
        "unreproducible": int(sort == "unreproducible"),
        "basis_undetermined": int(sort == "written"),
    }
    sorted_roots = [{**root, "options": sorted_options} for root in old["roots"]]
    _normal, key = _hashes({**old, "roots": sorted_roots})
    reasons = {"basis_undetermined": "several_bases"}
    if sort == "unreproducible":
        reasons = {"unreproducible": "stored_hashes_differ", **reasons}
    assert {k: skip[k] for k in ("reason", "cause", "reasons", "replay_key", "parameter")} == {
        "reason": next(iter(reasons)),
        "cause": next(iter(reasons.values())),
        "reasons": reasons,
        "replay_key": key,
        "parameter": "unit",
    }
    if sort == "unreproducible":
        assert _stored(stores) == before
        return
    (row,) = _stored(stores)
    assert [root["options"] for root in row["recipe"]["roots"]] == [sorted_options] * 2
    assert row["recipe"]["tree"] == _framed(tree, row["recipe"]["roots"])
    assert row["replay_key"] == key
    assert presentation.state.component_revisions["cmp_drawn"][0]["frame_rendering"] == {
        "normal_form_hash": row["normal_form_hash"]
    }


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
    assert set(maintenance._PIN_SLOTS) == {pin for pins in _PINS.values() for pin in pins}
    for name, pins in _PINS.items():
        for pin in pins:
            slot = maintenance._PIN_SLOTS[pin]
            assert slot is None or slot in models[name].model_fields, (name, pin, slot)


# Roots naming the legacy `kind` column.

_FLOW = "spec_" + "4" * 32
_PLACE = "spec_" + "5" * 32
# A root whose stored coverage does not validate, so it cannot say its roles.
_NO_COVERAGE = "spec_" + "6" * 32
_ROLES = {
    _FLOW: ["financingProvider", "financingRecipient", "years"],
    _PLACE: ["observationAbout", "years"],
}


def _store_coverage_root(stores: Stores, spec_id: str) -> None:
    """Record the version `_CV` of the root `spec_id` with coverage over its `_ROLES`, and
    `_NO_COVERAGE` with an empty coverage body."""
    coverage = {} if spec_id == _NO_COVERAGE else _roles_coverage(_ROLES[spec_id])
    _store_version(stores, spec_id, _CV, coverage)


def _legacy_root(spec_id: str, columns: list[str], **options: Any) -> dict[str, Any]:
    """The record data-mcp's publish path stored of a root of the `_CV` version of `spec_id`
    read with `columns`: its frame named by the digest of the file it read, which it also
    carries, and no enrichment stamp."""
    return {
        "schema_version": 1,
        "frame": {"spec_id": spec_id, "content_version": "cv_" + "7" * 32},
        "dataset": {"spec_id": spec_id, "content_version": _CV},
        "options": {**_FRAME_LAYOUT, **options, "columns": columns},
        "scope": {},
        "artifact_digest": "8" * 64,
    }


def _kind_recipe(
    stores: Stores, roots: list[dict[str, Any]], *, unit: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Store, under `ops_pinned`, a sum over `roots`, recording each root version but
    `_UNHELD`'s, and return it. `unit` pins the sum's unit."""
    for spec_id in sorted({root["dataset"]["spec_id"] for root in roots} - {_UNHELD}):
        _store_coverage_root(stores, spec_id)
    inputs = {"frame_ref": _root(0)} | ({"right_frame_ref": _root(1)} if len(roots) > 1 else {})
    pins = {} if unit is None else {"unit": unit}
    recipe = {
        "tree": _op("aggregate", {"frame_ref": _op("compare", inputs)}, **pins),
        "roots": roots,
        "execution_identity": "engine-1",
    }
    normal, key = _hashes(recipe)
    recipe = {**recipe, "normal_form_hash": normal, "replay_key": key}
    _store_recipe(stores, "ops_pinned", "ocv_pinned", recipe)
    return recipe


def _fresh_root(spec_id: str, options: dict[str, Any]) -> dict[str, Any]:
    """The record the analysis route's `_root` writes today of a root of the `_CV` version of
    `spec_id` read with `options` from a file the serving code index stamped."""
    return analysis_roots._root(
        spec_id=spec_id,
        content_version=_CV,
        options=options,
        artifact=None,
        rows=1,
        source=None,
        stamp=_DIGEST if "financingProvider" in _ROLES.get(spec_id, ()) else None,
    ).record


def _kind_summary(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    assert sum(summary[key] for key in _OUTCOMES) == summary["recipes"], summary
    keys = ("normalised", "unchanged", "revisions", "kind_roots", "kind_recipes")
    return {key: summary[key] for key in (*keys, "root_unresolved", "anchor_recipes")}


_KINDS = ["party_class", "party_kind", "party_whole"]


@pytest.mark.parametrize(
    ("roots", "fresh"),
    [
        (
            [
                _legacy_root(_FLOW, ["kind", "financingRecipient_type"]),
                _legacy_root(_PLACE, ["observationAbout_type"]),
            ],
            [
                _fresh_root(
                    _FLOW, {**_FRAME_LAYOUT, "columns": ["financingRecipient_type", *_KINDS]}
                ),
                None,
            ],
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
                _fresh_root(
                    _FLOW,
                    {
                        **_FRAME_LAYOUT,
                        "columns": _KINDS,
                        "groupby": {"by": ["financingProvider", "time_period"], "op": "sum"},
                    },
                )
            ],
        ),
        # A version holding no flow party role takes no kind columns, and lists none.
        ([_legacy_root(_PLACE, ["kind"])], [_fresh_root(_PLACE, dict(_FRAME_LAYOUT))]),
        # A root the sort alone rewrites is named and stamped again too.
        (
            [_legacy_root(_FLOW, ["party_kind", "financingRecipient_type"])],
            [
                _fresh_root(
                    _FLOW, {**_FRAME_LAYOUT, "columns": ["financingRecipient_type", "party_kind"]}
                )
            ],
        ),
        (
            [
                _legacy_root(
                    _PLACE,
                    ["observationAbout_type"],
                    groupby={"by": ["time_period", "observationAbout"], "op": "sum"},
                )
            ],
            [
                _fresh_root(
                    _PLACE,
                    {
                        **_FRAME_LAYOUT,
                        "columns": ["observationAbout_type"],
                        "groupby": {"by": ["observationAbout", "time_period"], "op": "sum"},
                    },
                )
            ],
        ),
    ],
    ids=["flow-root", "beside-party-kind", "no-party-role", "sorted-kinds", "sorted-groupby"],
)
def test_a_rewritten_root_is_recorded_as_the_analysis_route_records_it_today(
    capsys: pytest.CaptureFixture[str],
    roots: list[dict[str, Any]],
    fresh: list[dict[str, Any] | None],
):
    stores = Stores()
    old = _kind_recipe(stores, roots)
    for new in fresh:
        if new is not None:
            dataset = new["dataset"]
            _link_file(
                stores,
                dataset["spec_id"],
                dataset["content_version"],
                new["options"],
                digest=new.get("enrichment_stamp"),
            )
    # A root naming no `kind` in sorted options stays as it is stored.
    expected_roots = [root if new is None else new for root, new in zip(roots, fresh, strict=True)]
    expected = {**old, "roots": expected_roots, "tree": _framed(old["tree"], expected_roots)}
    del expected["normal_form_hash"], expected["replay_key"]
    normal, key = _hashes(expected)
    expected = {**expected, "normal_form_hash": normal, "replay_key": key}
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision("ops_pinned", "ocv_pinned", old["normal_form_hash"], 1)
    ]

    def state() -> tuple[list[dict[str, Any]], str]:
        # A fake transaction replaces the state's mappings when it commits.
        return _stored(stores), json.dumps(presentation.state.component_revisions, sort_keys=True)

    before = state()
    kinds = sum("kind" in root["options"]["columns"] for root in roots)
    counts = {
        "normalised": 1,
        "unchanged": 0,
        "revisions": 1,
        "kind_roots": kinds,
        "kind_recipes": int(kinds > 0),
        "root_unresolved": 0,
        "anchor_recipes": 0,
    }

    dry = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=presentation,
        dry_run=True,
    )

    assert (dry, _kind_summary(capsys)) == (0, counts)
    assert state() == before

    assert (
        run_normalise_recipes(
            datasets=stores.store,
            enrichment_digest=_digest,
            now=lambda: stores.now,
            presentation=presentation,
        )
        == 0
    )
    assert _kind_summary(capsys) == counts
    (row,) = _stored(stores)
    assert row["recipe"] == expected
    assert (row["normal_form_hash"], row["replay_key"]) == (normal, key)
    assert normal != old["normal_form_hash"]
    assert presentation.state.component_revisions["cmp_drawn"][0]["frame_rendering"] == {
        "normal_form_hash": normal
    }

    after = state()

    assert (
        run_normalise_recipes(
            datasets=stores.store,
            enrichment_digest=_digest,
            now=lambda: stores.now,
            presentation=presentation,
        )
        == 0
    )
    assert _kind_summary(capsys) == {
        **counts,
        "normalised": 0,
        "unchanged": 1,
        "revisions": 0,
        "kind_roots": 0,
        "kind_recipes": 0,
    }
    assert state() == after


def test_a_rewritten_roots_frame_pair_names_its_columns_stamp_and_render_format():
    """The pair of a rewritten flow root, computed here from its literal preimage
    (`analysis_roots.frame_ref_for`)."""
    stores = Stores()
    _kind_recipe(stores, [_legacy_root(_FLOW, ["kind", "financingRecipient_type"])])
    columns = ["financingRecipient_type", *_KINDS]
    _link_file(stores, _FLOW, _CV, {**_FRAME_LAYOUT, "columns": columns}, digest=_DIGEST)

    run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=FakePresentationStore(),
    )

    preimage = {
        "columns": columns,
        "content_version": _CV,
        "enrichment_stamp": _DIGEST,
        "render_format": RENDER_FORMAT,
    }
    digest = hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:32]
    (row,) = _stored(stores)
    (root,) = row["recipe"]["roots"]
    assert root["frame"] == {"spec_id": _FLOW, "content_version": f"cv_{digest}"}
    assert root["enrichment_stamp"] == _DIGEST
    assert "artifact_digest" not in root


@pytest.mark.parametrize(
    ("roots", "linked", "unit", "unresolved", "pin"),
    [
        (
            [_legacy_root(_UNHELD, ["kind"]), _legacy_root(_NO_COVERAGE, ["kind"])],
            [],
            None,
            [(_UNHELD, "roles_unread"), (_NO_COVERAGE, "roles_unread")],
            None,
        ),
        # The undetermined pin is named on the same line.
        (
            [_legacy_root(_FLOW, ["kind"]), _legacy_root(_UNHELD, ["kind"])],
            [_FLOW],
            _CONSTANT,
            [(_UNHELD, "roles_unread")],
            "root_unread",
        ),
        # A sort alone needs the file its new record reads.
        (
            [_legacy_root(_FLOW, ["party_kind", "financingRecipient_type"])],
            [],
            None,
            [(_FLOW, "file_not_held")],
            None,
        ),
        # No replay reads a scoped root.
        (
            [{**_legacy_root(_FLOW, ["kind"]), "scope": {"financingRecipient": ["country/KEN"]}}],
            [_FLOW],
            None,
            [(_FLOW, "scoped")],
            None,
        ),
    ],
    ids=["roles-unread", "with-undetermined-pin", "file-not-held", "scoped"],
)
def test_a_root_it_cannot_record_again_is_reported_and_left_as_it_is(
    capsys: pytest.CaptureFixture[str],
    roots: list[dict[str, Any]],
    linked: list[str],
    unit: dict | None,
    unresolved: list[tuple[str, str]],
    pin: str | None,
):
    stores = Stores()
    old = _kind_recipe(stores, roots, unit=unit)
    for spec_id in linked:
        _link_file(
            stores, spec_id, _CV, {**_FRAME_LAYOUT, "columns": sorted(_KINDS)}, digest=_DIGEST
        )
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision("ops_pinned", "ocv_pinned", old["normal_form_hash"], 1)
    ]
    before = (_stored(stores), json.dumps(presentation.state.component_revisions))

    skipped = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_digest,
        now=lambda: stores.now,
        presentation=presentation,
    )

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert sum(summary[key] for key in _OUTCOMES) == summary["recipes"] == 1
    assert (skipped, summary["root_unresolved"], summary["kind_roots"]) == (1, 1, 0)
    reasons = {"root_unresolved": unresolved[0][1]}
    if pin is not None:
        reasons["basis_undetermined"] = pin
    assert {key: skip[key] for key in ("reason", "cause", "reasons", "unresolved_roots")} == {
        "reason": "root_unresolved",
        "cause": unresolved[0][1],
        "reasons": reasons,
        "unresolved_roots": [
            {"root": f"{spec_id}@{_CV}", "cause": cause} for spec_id, cause in unresolved
        ],
    }
    assert "replay_key" not in skip
    assert (_stored(stores), json.dumps(presentation.state.component_revisions)) == before


def _no_digest() -> str:
    raise AssertionError("no root asks for party kinds, so no code index is read")


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_recipe_naming_no_kind_in_sorted_options_reads_nothing_and_is_left_as_it_is(
    capsys: pytest.CaptureFixture[str], dry_run: bool
):
    stores = Stores()
    # Its root's version is not held, so a read of its roles or files would skip the recipe.
    _kind_recipe(stores, [_legacy_root(_UNHELD, ["financingRecipient_type", "party_kind"])])
    before = _stored(stores)

    skipped = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_no_digest,
        now=lambda: stores.now,
        presentation=FakePresentationStore(),
        dry_run=dry_run,
    )

    assert (skipped, _kind_summary(capsys)) == (
        0,
        {
            "normalised": 0,
            "unchanged": 1,
            "revisions": 0,
            "kind_roots": 0,
            "kind_recipes": 0,
            "root_unresolved": 0,
            "anchor_recipes": 0,
        },
    )
    assert _stored(stores) == before


# Rolling trees naming no `anchor_roots`.

_LATEST = {"anchor": "latest", "offset": 0}
_RANKED = step(
    "rank",
    dataset(AID, AID_V1),
    rank_by=["destination"],
    window_start=_LATEST,
    window_end=_LATEST,
    rolling={"population": [{"spec_id": AID, "bindings": {}}]},
)


def _routed(stores: Stores, request: dict[str, Any]) -> dict[str, Any]:
    """The recipe row the analysis route stores for `request`, alone in the store."""
    with stores.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.frame_recipe", ())
    run_analysis(
        AnalysisRequest.model_validate(request), source=source(stores), stores=stores.analysis()
    )
    (row,) = _stored(stores)
    return row


def test_a_rolling_tree_naming_no_anchor_roots_gets_the_routes_anchor_roots(
    capsys: pytest.CaptureFixture[str],
):
    """A rolling recipe stored with no `anchor_roots` gets the ones a request naming the roots
    its rolling periods read stores, and the hashes of that request's recipe."""
    stores = Stores()
    anchored = _routed(stores, {"tree": _RANKED, "anchor_roots": [dataset(AID, AID_V1)]})
    bare = _routed(stores, {"tree": _RANKED})
    assert "anchor_roots" not in bare["recipe"]["tree"]
    presentation = FakePresentationStore()
    presentation.state.component_revisions["cmp_drawn"] = [
        _revision(bare["subject_id"], bare["content_version"], bare["normal_form_hash"], 1)
    ]
    before = _stored(stores)
    counts = {
        "normalised": 1,
        "unchanged": 0,
        "revisions": 1,
        "kind_roots": 0,
        "kind_recipes": 0,
        "root_unresolved": 0,
        "anchor_recipes": 1,
    }

    dry = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_no_digest,
        now=lambda: stores.now,
        presentation=presentation,
        dry_run=True,
    )

    assert (dry, _kind_summary(capsys)) == (0, counts)
    assert _stored(stores) == before

    run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_no_digest,
        now=lambda: stores.now,
        presentation=presentation,
    )

    assert _kind_summary(capsys) == counts
    (row,) = _stored(stores)
    assert row["recipe"]["tree"]["anchor_roots"] == anchored["recipe"]["tree"]["anchor_roots"]
    assert row["recipe"]["roots"] == anchored["recipe"]["roots"]
    assert (row["normal_form_hash"], row["replay_key"]) == (
        anchored["normal_form_hash"],
        anchored["replay_key"],
    )
    assert presentation.state.component_revisions["cmp_drawn"][0]["frame_rendering"] == {
        "normal_form_hash": anchored["normal_form_hash"]
    }


def test_a_rolling_tree_whose_rolling_roots_the_engine_refuses_is_left_as_it_is(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    stores = Stores()
    _routed(stores, {"tree": _RANKED})
    before = _stored(stores)

    def refused(tree: object) -> list[Any]:
        raise PairingKeysUnstatedError

    monkeypatch.setattr(maintenance, "rolling_roots", refused)

    skipped = run_normalise_recipes(
        datasets=stores.store,
        enrichment_digest=_no_digest,
        now=lambda: stores.now,
        presentation=FakePresentationStore(),
    )

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    (skip,) = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    assert skipped == 1
    assert {key: skip[key] for key in ("reason", "cause", "reasons")} == {
        "reason": "anchor_undetermined",
        "cause": "rolling_roots_refused",
        "reasons": {"anchor_undetermined": "rolling_roots_refused"},
    }
    assert _stored(stores) == before
