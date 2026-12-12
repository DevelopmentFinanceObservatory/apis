"""Stored recipe bodies and the verdict each takes (`replay_verdict.replay_verdict`), for every
surface that reads a stored recipe to judge whether it replays: the analysis route's bare
replay, the `normalise-recipes` sweep, and the frame-reference list and the survey above them.

Each case changes the recipe the analysis route stores for its tree, `TREE` over the doubles'
aid root unless it names `COLUMNS_TREE`, a canonical body at schema version 2 (`routed`), and
names the verdict of the changed body,
the code a bare replay of it answers, the code a computation storing nothing answers, as
`diff-recipes` and `verify` run, and what the sweep does with it: `current` for a row at
version 2, which it does not read, `written` for one it brings to version 2, and `left` for one
it leaves at version 1, listed with the case's verdict."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import pytest

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.analysis.recipes import forms
from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    Frozen,
    Replayable,
    Settleable,
    Verdict,
)
from dfo_apis.datasets.analysis.runner.answers import run_analysis
from dfo_apis.datasets.analysis.runner.requests import AnalysisRequest
from tests.apis.datasets._analysis_doubles import AID, AID_V1, FakeRootSource, Stores, dataset, step

TREE = step("aggregate", dataset(AID, AID_V1), aggregation="sum")
# The same sum over the aid root read with an enrichment column, which the route records as a
# root request stating `columns` beside the frame-layout file.
COLUMNS_TREE = step(
    "aggregate",
    {**dataset(AID, AID_V1), "rendering": {"columns": ["party_kind"]}},
    aggregation="sum",
)

# A mint scope no registered definition of the aid spec is a fixed point of, so the sweep
# cannot clear it (`maintenance._scope_fixed_point`).
SCOPE = {"entities": {"observationAbout": ["country/KEN"]}}

type Kind = tuple[Literal["replayable", "settleable", "frozen"], str | None]


def kind_of(verdict: Verdict) -> Kind:
    """`verdict` as its kind and, for `Frozen`, its reason."""
    match verdict:
        case Replayable():
            return ("replayable", None)
        case Settleable():
            return ("settleable", None)
        case Frozen(reason=reason):
            return ("frozen", reason.value)


@dataclass(frozen=True)
class VerdictCase:
    """`change` turns the routed body into the case's body; `kind` is its verdict, `code` what
    a bare replay of it answers, `None` for 200, `computed` what a computation storing nothing
    answers, `None` when it computes, `swept` what the sweep does with it, and `tree` the tree
    the route ran. `diverges` marks a `Settleable` body whose own hashes are not those of the
    recipe a run computes from it, so a bare replay that reads it stores another recipe under
    the row's pair and refuses `internal_error` (`analysis.AnalysisStoreDiverges`)."""

    id: str
    change: Callable[[dict[str, Any]], dict[str, Any]]
    kind: Kind
    code: str | None
    computed: str | None
    swept: Literal["current", "written", "left"]
    tree: dict[str, Any] = field(default_factory=lambda: TREE)
    diverges: bool = False


def _version_1(body: dict[str, Any]) -> dict[str, Any]:
    return {**body, "schema_version": 1}


def _first_root(body: dict[str, Any], **members: Any) -> dict[str, Any]:
    first, *others = body["roots"]
    return {**body, "roots": [{**first, **members}, *others]}


def _first_options(body: dict[str, Any], **options: Any) -> dict[str, Any]:
    return _first_root(body, options={**body["roots"][0]["options"], **options})


def _scoped(body: dict[str, Any]) -> dict[str, Any]:
    return _version_1(_first_root(body, scope=SCOPE))


def _reproducing(body: dict[str, Any]) -> dict[str, Any]:
    """`body` at version 1 under the hashes its own tree and roots give, as data-mcp wrote a
    row."""
    normal, key = forms.recipe_hashes(body)
    return {**body, "schema_version": 1, "normal_form_hash": normal, "replay_key": key}


def _first_options_as(body: dict[str, Any], options: Any) -> dict[str, Any]:
    """`body` with its first root's options replaced by `options`, under its own hashes."""
    return _reproducing(_first_root(body, options=options))


def _without_options(body: dict[str, Any]) -> dict[str, Any]:
    first, *others = body["roots"]
    unstated = {key: value for key, value in first.items() if key != "options"}
    return _version_1({**body, "roots": [unstated, *others]})


def _rendering_alone(body: dict[str, Any]) -> dict[str, Any]:
    """`body` with its first root's options stating the rendering members alone."""
    options = body["roots"][0]["options"]
    rendering = {key: value for key, value in options.items() if key not in _FILE_MEMBERS}
    return _first_options_as(body, rendering)


_FILE_MEMBERS = ("format", "bundle", "layout")


CASES: tuple[VerdictCase, ...] = (
    VerdictCase("canonical", lambda body: body, ("replayable", None), None, None, "current"),
    VerdictCase(
        "unmigrated", _version_1, ("settleable", None), "recipe_not_migrated", None, "written"
    ),
    # A root data-mcp recorded with empty or null options, or with the rendering alone, reads
    # the bare frame-layout Parquet, and the sweep writes the route's request for it.
    VerdictCase(
        "options-empty",
        lambda body: _first_options_as(body, {}),
        ("settleable", None),
        "recipe_not_migrated",
        None,
        "written",
        diverges=True,
    ),
    VerdictCase(
        "options-null",
        lambda body: _first_options_as(body, None),
        ("settleable", None),
        "recipe_not_migrated",
        None,
        "written",
        diverges=True,
    ),
    VerdictCase(
        "columns-alone",
        _rendering_alone,
        ("settleable", None),
        "recipe_not_migrated",
        None,
        "written",
        tree=COLUMNS_TREE,
        diverges=True,
    ),
    # A root with no `options` member reads the same, but the normal form reads each root's
    # `options`, so its row has no hashes to reproduce and the sweep leaves it
    # `unreproducible` (`dfo_analysis_engine.spec.recipe.normal_form`).
    VerdictCase(
        "options-left-out",
        _without_options,
        ("settleable", None),
        "recipe_not_migrated",
        None,
        "left",
    ),
    # A scope no run reads until the sweep proves and clears it, storing or not. A row the
    # sweep left `scope_unverified` stays so, so no retry clears it.
    VerdictCase(
        "scope-unverified",
        _scoped,
        ("settleable", None),
        "rendering_not_recorded",
        "rendering_not_recorded",
        "left",
    ),
    VerdictCase(
        "accepted",
        lambda body: {**_scoped(body), "frozen": "scope_unverified"},
        ("frozen", "accepted"),
        "recipe_frozen",
        "recipe_frozen",
        "left",
    ),
    VerdictCase(
        "scoped-at-version-2",
        lambda body: _first_root(body, scope=SCOPE),
        ("frozen", "root_not_read"),
        "rendering_not_recorded",
        "rendering_not_recorded",
        "current",
    ),
    VerdictCase(
        "rendering-shared",
        lambda body: _version_1(_first_root(body, rendering_shared=True)),
        ("frozen", "rendering_shared"),
        "rendering_not_recorded",
        None,
        # A marked root is a mint-record copy, whose rewrite needs its version's roles, which
        # the doubles record none of.
        "left",
    ),
    VerdictCase(
        "pivot",
        lambda body: _version_1(_first_options(body, pivot={"index": "time_period"})),
        ("frozen", "root_not_read"),
        "rendering_not_recorded",
        "rendering_not_recorded",
        "left",
    ),
    # A groupby the runner does not parse names no rendering it reads.
    VerdictCase(
        "groupby-unparsed",
        lambda body: _version_1(_first_options(body, groupby={"axis": "x"})),
        ("frozen", "root_not_read"),
        "rendering_not_recorded",
        "rendering_not_recorded",
        "left",
    ),
    VerdictCase(
        "csv-at-version-2",
        lambda body: _first_options(body, format="csv"),
        ("frozen", "root_not_read"),
        "rendering_not_recorded",
        "rendering_not_recorded",
        "current",
    ),
    # A verb the engine does not parse, so a replay refuses `op_spec_invalid` whatever data it
    # reads.
    VerdictCase(
        "verb-unsupported",
        lambda body: {
            **body,
            "tree": {**body["tree"], "op_spec": {**body["tree"]["op_spec"], "verb": "median"}},
        },
        ("frozen", "body_unreadable"),
        "recipe_frozen",
        "recipe_frozen",
        "current",
    ),
    VerdictCase(
        "root-index-past-roots",
        lambda body: _version_1(
            {**body, "tree": {**body["tree"], "inputs": {"frame_ref": {"root": 1}}}}
        ),
        ("frozen", "body_unreadable"),
        "recipe_frozen",
        "recipe_frozen",
        "left",
    ),
)

IDS = [case.id for case in CASES]

# The setting a run that stores its answer reads the refusal of a `Settleable` recipe from
# (`config.DatasetsBuildSettings.analysis_refuse_unmigrated_recipes`), each way.
REFUSALS = pytest.mark.parametrize("refuse", [True, False], ids=["strict", "lenient"])


def stored_code(case: VerdictCase, *, refuse: bool) -> str | None:
    """What a run that stores its answer answers for `case`'s body: its `code`, or, with the
    refusal of a `Settleable` recipe off, a `Settleable` body's `computed`, since such a run
    then reads it as a computation storing nothing does, unless the recipe it stores
    `diverges` from the row's."""
    if refuse or case.kind[0] != "settleable":
        return case.code
    return "internal_error" if case.diverges else case.computed


def routed(
    stores: Stores, roots: FakeRootSource, tree: dict[str, Any] = TREE
) -> tuple[FrameRef, dict[str, Any]]:
    """The frame the analysis route stores for `tree` and the recipe body it stores with it."""
    frame = run_analysis(
        AnalysisRequest.model_validate({"tree": tree}), source=roots, stores=stores.analysis()
    ).evaluation.ref
    record = stores.recipe_store.read_recipe(
        spec_id=frame.spec_id, content_version=frame.content_version
    )
    assert record is not None
    assert record.body["schema_version"] == 2
    return frame, dict(record.body)


def hold(stores: Stores, frame: FrameRef, body: dict[str, Any]) -> None:
    """Hold `body` as the stored recipe of `frame`'s row, under the hashes `body` states."""
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s, normal_form_hash = %s, replay_key = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (
                body,
                body["normal_form_hash"],
                body["replay_key"],
                frame.spec_id,
                frame.content_version,
            ),
        )
