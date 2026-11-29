"""Stored recipe bodies and the verdict each takes (`replay_verdict.replay_verdict`), for every
surface that reads a stored recipe to judge whether it replays: the analysis route's bare
replay, the `normalise-recipes` sweep, and the frame-reference list and the survey above them.

Each case changes the recipe the analysis route stores for `TREE` over the doubles' aid root,
a canonical body at schema version 2 (`routed`), and names the verdict of the changed body,
the code a bare replay of it answers, the code a computation storing nothing answers, as
`diff-recipes` and `verify` run, and what the sweep does with it: `current` for a row at
version 2, which it does not read, `written` for one it brings to version 2, and `left` for one
it leaves at version 1, listed with the case's verdict."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from datasets_api.analysis import AnalysisRequest, run_analysis
from datasets_api.replay_verdict import Frozen, Replayable, Settleable, Verdict
from dfo_analysis_engine.frame_ref import FrameRef

from ._analysis_doubles import AID, AID_V1, FakeRootSource, Stores, dataset, step

TREE = step("aggregate", dataset(AID, AID_V1), aggregation="sum")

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
    answers, `None` when it computes, and `swept` what the sweep does with it."""

    id: str
    change: Callable[[dict[str, Any]], dict[str, Any]]
    kind: Kind
    code: str | None
    computed: str | None
    swept: Literal["current", "written", "left"]


def _version_1(body: dict[str, Any]) -> dict[str, Any]:
    return {**body, "schema_version": 1}


def _first_root(body: dict[str, Any], **members: Any) -> dict[str, Any]:
    first, *others = body["roots"]
    return {**body, "roots": [{**first, **members}, *others]}


def _first_options(body: dict[str, Any], **options: Any) -> dict[str, Any]:
    return _first_root(body, options={**body["roots"][0]["options"], **options})


def _scoped(body: dict[str, Any]) -> dict[str, Any]:
    return _version_1(_first_root(body, scope=SCOPE))


def _without_options(body: dict[str, Any]) -> dict[str, Any]:
    first, *others = body["roots"]
    unstated = {key: value for key, value in first.items() if key != "options"}
    return _version_1({**body, "roots": [unstated, *others]})


CASES: tuple[VerdictCase, ...] = (
    VerdictCase("canonical", lambda body: body, ("replayable", None), None, None, "current"),
    VerdictCase(
        "unmigrated", _version_1, ("settleable", None), "recipe_not_migrated", None, "written"
    ),
    # A root data-mcp recorded with no options reads the bare frame-layout Parquet. The row
    # keeps the hashes of the options it held, so the sweep leaves it as `unreproducible`.
    VerdictCase(
        "options-left-out",
        _without_options,
        ("settleable", None),
        "recipe_not_migrated",
        None,
        "left",
    ),
    # A scope no run reads until the sweep proves and clears it, storing or not.
    VerdictCase(
        "scope-unverified",
        _scoped,
        ("settleable", None),
        "recipe_not_migrated",
        "recipe_not_migrated",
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
    VerdictCase(
        "csv-at-version-2",
        lambda body: _first_options(body, format="csv"),
        ("frozen", "root_not_read"),
        "rendering_not_recorded",
        "rendering_not_recorded",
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


def routed(stores: Stores, roots: FakeRootSource) -> tuple[FrameRef, dict[str, Any]]:
    """The frame the analysis route stores for `TREE` and the recipe body it stores with it."""
    frame = run_analysis(
        AnalysisRequest.model_validate({"tree": TREE}), source=roots, stores=stores.analysis()
    ).evaluation.ref
    record = stores.recipe_store.read_recipe(
        spec_id=frame.spec_id, content_version=frame.content_version
    )
    assert record is not None
    assert record.body["schema_version"] == 2
    return frame, dict(record.body)


def hold(stores: Stores, frame: FrameRef, body: dict[str, Any]) -> None:
    """Hold `body` as the stored recipe of `frame`'s row, under the row's own hashes."""
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (body, frame.spec_id, frame.content_version),
        )
