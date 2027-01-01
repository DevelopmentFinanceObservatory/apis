"""`replay_verdict` is total over any JSON value and reads the same through each surface."""

from __future__ import annotations

import copy
import io
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from dfo_apis.datasets.analysis.recipes.replay_verdict import (
    Frozen,
    FrozenReason,
    Replayable,
    Settleable,
    recorded_roots,
    replay_verdict,
)
from dfo_apis.datasets.analysis.recipes.root_options import (
    BASE_OPTIONS,
    DatasetRoot,
    RootRendering,
    record_rendering,
)
from dfo_apis.datasets.analysis.runner.computing import (
    compute_analysis,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisRequest,
    RecipeFrozen,
    RootRenderingUnreadable,
)
from dfo_apis.datasets.analysis.runner.verification import (
    verify_analysis,
)
from dfo_apis.maintenance.recipes.restore import (
    run_normalise_recipes,
)
from dfo_apis.maintenance.recipes.upgrades import (
    run_diff_recipes,
    run_record_recipe_golden,
)
from tests.apis.datasets._analysis_doubles import AID, AID_V1, Stores, source
from tests.apis.datasets._verdict_cases import (
    CASES,
    IDS,
    VerdictCase,
    hold,
    kind_of,
    routed,
)
from tests.apis.presentation.store.conftest import FakePresentationStore

# Before every recorded row, so none reads as a data-mcp row from before the count.
_RUNNER_SINCE = datetime(2026, 1, 1, tzinfo=UTC)

_PAIR = {"spec_id": AID, "content_version": AID_V1}
_BODY: dict[str, Any] = {
    "schema_version": 2,
    "execution_identity": "engine-1",
    "tree": {
        "op_spec": {"verb": "aggregate", "parameters": {"aggregation": "sum"}},
        "inputs": {"frame_ref": {"root": 0}},
    },
    "roots": [{"frame": _PAIR, "dataset": _PAIR, "options": dict(BASE_OPTIONS), "scope": {}}],
}


def _with_root(**members: Any) -> dict[str, Any]:
    return {**_BODY, "roots": [{**_BODY["roots"][0], **members}]}


# Only a `latest` run fills its end year.
_GROWTH_TO_THE_LATEST_YEAR = {
    "op_spec": {
        "verb": "growth",
        "parameters": {
            "window_start": "2021",
            "entity_by": ["destination"],
            "rolling": {
                "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
                "population": [{"spec_id": AID, "bindings": {}}],
            },
        },
    },
    "inputs": {"frame_ref": {"root": 0}},
}


@pytest.mark.parametrize(
    ("body", "verdict"),
    [
        (_BODY, Replayable((DatasetRoot(**_PAIR, rendering=RootRendering(columns=())),))),
        (
            {**_BODY, "tree": _GROWTH_TO_THE_LATEST_YEAR},
            Replayable((DatasetRoot(**_PAIR, rendering=RootRendering(columns=())),)),
        ),
        ({**_BODY, "schema_version": 1}, Settleable()),
        (
            {**_BODY, "schema_version": 1, "frozen": "unreproducible"},
            Frozen(FrozenReason.ACCEPTED, accepted="unreproducible"),
        ),
        ({**_BODY, "frozen": 5}, Frozen(FrozenReason.BODY_UNREADABLE)),
        (_with_root(options=5), Frozen(FrozenReason.ROOT_NOT_READ, root=0)),
        (_with_root(options="pivot"), Frozen(FrozenReason.ROOT_NOT_READ, root=0)),
        (
            _with_root(options={**BASE_OPTIONS, "columns": "ab"}),
            Frozen(FrozenReason.ROOT_NOT_READ, root=0),
        ),
        (
            {**_BODY, "roots": [_BODY["roots"][0], {**_BODY["roots"][0], "options": 5}]},
            Frozen(FrozenReason.ROOT_NOT_READ, root=1),
        ),
        (
            {**_BODY, "tree": {**_BODY["tree"], "inputs": {"frame_ref": {"root": 1}}}},
            Frozen(FrozenReason.BODY_UNREADABLE),
        ),
        (
            {**_BODY, "tree": {**_BODY["tree"], "inputs": {"frame_ref": {"root": True}}}},
            Frozen(FrozenReason.BODY_UNREADABLE),
        ),
        ({**_BODY, "roots": {}}, Frozen(FrozenReason.BODY_UNREADABLE)),
        (
            _with_root(dataset={**_PAIR, "spec_id": "ops_" + "a" * 32}),
            Frozen(FrozenReason.BODY_UNREADABLE),
        ),
        # An unread root outranks a shared one, and a shared one the mark.
        (
            {**_with_root(options=5, rendering_shared=True), "frozen": "unreproducible"},
            Frozen(FrozenReason.ROOT_NOT_READ, root=0),
        ),
        (
            {**_with_root(rendering_shared=True), "frozen": "unreproducible"},
            Frozen(FrozenReason.RENDERING_SHARED, root=0),
        ),
        # A version 1 scope waits for the sweep to clear it.
        (
            {**_with_root(scope={"window": {"kind": "all"}}), "schema_version": 1},
            Settleable(scoped=0),
        ),
        (_with_root(scope={"window": {"kind": "all"}}), Frozen(FrozenReason.ROOT_NOT_READ, root=0)),
    ],
    ids=[
        "canonical",
        "latest-year-left-out",
        "version-1",
        "accepted",
        "mark-not-text",
        "options-a-number",
        "options-a-string",
        "columns-a-string",
        "second-root-unread",
        "root-index-past-roots",
        "root-index-a-boolean",
        "roots-an-object",
        "root-a-derived-pair",
        "unread-before-shared",
        "shared-before-accepted",
        "scoped-version-1",
        "scoped-version-2",
    ],
)
def test_a_body_takes_the_verdict_of_the_first_rule_it_matches(body: object, verdict: Any) -> None:
    assert replay_verdict(body) == verdict


@pytest.mark.parametrize(
    ("options", "rendering"),
    [
        (dict(BASE_OPTIONS), RootRendering(columns=())),
        (
            {**BASE_OPTIONS, "groupby": {"by": ["time_period"], "op": "sum"}},
            RootRendering(columns=(), groupby={"by": ["time_period"], "op": "sum"}),
        ),
        ({**BASE_OPTIONS, "pivot": {"index": "time_period", "columns": "stat_var"}}, None),
        ({**BASE_OPTIONS, "groupby": {"axis": "x"}}, None),
        ({**BASE_OPTIONS, "format": "csv"}, None),
        ({"format": "csv"}, None),
        ({"columns": ["a"]}, RootRendering(columns=("a",))),
        ({"layout": "frame"}, RootRendering(columns=())),
        ({}, RootRendering(columns=())),
        (None, RootRendering(columns=())),
    ],
    ids=[
        "frame-layout",
        "summed",
        "pivot",
        "groupby-unparsed",
        "csv",
        "csv-alone",
        "no-frame-layout",
        "some-frame-layout",
        "empty",
        "null",
    ],
)
def test_a_root_record_states_a_rendering_only_in_options_the_runner_reads(
    options: dict[str, Any] | None, rendering: RootRendering | None
) -> None:
    assert record_rendering({"dataset": _PAIR, "options": options}) == rendering


def test_a_root_record_with_no_options_reads_the_bare_frame_layout() -> None:
    assert record_rendering({"dataset": _PAIR}) == RootRendering(columns=())


@pytest.mark.parametrize(
    ("body", "roots"),
    [
        (
            {**_BODY, "schema_version": 1},
            (DatasetRoot(**_PAIR, rendering=RootRendering(columns=())),),
        ),
        (
            {**_with_root(rendering_shared=True), "frozen": "unreproducible"},
            (DatasetRoot(**_PAIR, rendering=RootRendering(columns=())),),
        ),
        (
            {**_with_root(scope={"window": {"kind": "all"}}), "schema_version": 1},
            Settleable(scoped=0),
        ),
        (
            {
                **_with_root(scope={"window": {"kind": "all"}}),
                "schema_version": 1,
                "frozen": "scope_unverified",
            },
            Frozen(FrozenReason.ACCEPTED, accepted="scope_unverified"),
        ),
        (_with_root(options="pivot"), Frozen(FrozenReason.ROOT_NOT_READ, root=0)),
    ],
    ids=["version-1", "shared-accepted", "scoped", "scoped-accepted", "unread"],
)
def test_a_run_storing_nothing_reads_every_root_it_reads_and_none_scoped(
    body: object, roots: object
) -> None:
    """A scoped root is answered with its verdict, so no run reads an uncleared scope."""
    assert recorded_roots(body) == roots


def _json(rng: random.Random, depth: int) -> object:
    leaves: list[object] = [None, True, False, 0, 1, -1, 2, 2.0, 5, "", "pivot", "root", "x"]
    keys = ["tree", "roots", "root", "op_spec", "inputs", "parameters", "verb", "dataset",
            "spec_id", "content_version", "options", "scope", "frozen", "rendering_shared",
            "schema_version", "anchor_roots", "format", "columns", "groupby", "by"]  # fmt: skip
    roll = rng.random()
    if depth == 0 or roll < 0.4:
        return rng.choice(leaves)
    if roll < 0.7:
        return [_json(rng, depth - 1) for _ in range(rng.randrange(4))]
    return {rng.choice(keys): _json(rng, depth - 1) for _ in range(rng.randrange(5))}


def _mutated(rng: random.Random, body: object) -> object:
    copied = copy.deepcopy(body)
    holder: Any = copied
    path: list[object] = []
    while isinstance(holder, dict | list) and holder and rng.random() < 0.8:
        key = rng.choice(list(holder)) if isinstance(holder, dict) else rng.randrange(len(holder))
        path.append(key)
        if not isinstance(holder[key], dict | list) or not holder[key]:
            break
        holder = holder[key]
    if not path:
        return _json(rng, 3)
    parent: Any = copied
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = _json(rng, 2)
    return copied


def test_the_verdict_is_total_over_any_json_value() -> None:
    rng = random.Random(20261129)
    bodies: list[object] = [_json(rng, 5) for _ in range(2000)]
    bodies += [_mutated(rng, _BODY) for _ in range(2000)]
    for case in CASES:
        stores = Stores()
        _, body = routed(stores, source(stores), case.tree)
        bodies.append(json.loads(json.dumps(case.change(body))))

    for body in bodies:
        verdict = replay_verdict(body)
        assert isinstance(verdict, Replayable | Settleable | Frozen), body
        roots = recorded_roots(body)
        assert isinstance(roots, tuple | Settleable | Frozen), body
        if isinstance(verdict, Replayable):
            assert verdict.roots == roots


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_each_case_body_takes_its_verdict(case: VerdictCase) -> None:
    stores = Stores()
    _, body = routed(stores, source(stores), case.tree)

    assert kind_of(replay_verdict(case.change(body))) == case.kind


_REFUSED_UNSTORED = {
    "recipe_frozen": RecipeFrozen,
    "rendering_not_recorded": RootRenderingUnreadable,
}


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_computation_storing_nothing_reads_a_recipe_its_verdict_lets_it(
    case: VerdictCase,
) -> None:
    stores = Stores()
    roots = source(stores)
    frame, body = routed(stores, roots, case.tree)
    hold(stores, frame, case.change(body))
    pair = {"spec_id": frame.spec_id, "content_version": frame.content_version}
    request = AnalysisRequest.model_validate({"tree": pair, "latest": False})

    if case.computed is None:
        assert compute_analysis(request, source=roots).output_digest
        return
    with pytest.raises(_REFUSED_UNSTORED[case.computed]) as raised:
        compute_analysis(request, source=roots)
    assert raised.value.code == case.computed


@pytest.mark.parametrize(
    "case", [case for case in CASES if case.computed is None], ids=lambda case: case.id
)
def test_verify_answers_a_match_over_a_root_marked_rendering_shared_as_unproven(
    case: VerdictCase,
) -> None:
    """A `rendering_shared` root's recorded options may be another request's, so a match proves
    nothing and answers `rendering_unproven`.
    """
    stores = Stores()
    roots = source(stores)
    frame, body = routed(stores, roots, case.tree)
    hold(stores, frame, case.change(body))
    pair = {"spec_id": frame.spec_id, "content_version": frame.content_version}
    shared = case.kind == ("frozen", "rendering_shared")

    verified = verify_analysis(
        AnalysisRequest.model_validate({"tree": pair, "verify": True}),
        source=roots,
        stores=stores.analysis(),
    )

    assert verified.frame_content_version == verified.stored_frame_content_version
    assert verified.outcome == ("rendering_unproven" if shared else "same")
    assert verified.unproven_roots == (((AID, AID_V1),) if shared else ())


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_the_sweep_lists_a_row_it_leaves_with_its_verdict_and_exits_by_it(
    capsys: pytest.CaptureFixture[str], case: VerdictCase
) -> None:
    """The run exits 1 only for a `Settleable` row left, one an operator may still settle."""
    stores = Stores()
    frame, body = routed(stores, source(stores), case.tree)
    hold(stores, frame, case.change(body))

    exit_status = run_normalise_recipes(
        datasets=stores.store,
        presentation=FakePresentationStore(),
        runner_since=_RUNNER_SINCE,
        dry_run=True,
    )

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    skips = [line for line in lines if line["event"] == "datasets_recipe_normalise_skipped"]
    (summary,) = [line for line in lines if line["event"] == "datasets_recipes_normalised"]
    swept = "current" if summary["current"] else "left" if skips else "written"
    assert swept == case.swept
    if case.swept != "left":
        assert exit_status == 0
        return
    (skip,) = skips
    kind, reason = case.kind
    assert (skip["verdict"], skip.get("frozen")) == (kind, reason)
    assert exit_status == int(kind == "settleable")


@pytest.mark.parametrize(
    "case", [case for case in CASES if case.computed is not None], ids=lambda case: case.id
)
def test_the_maintenance_replays_list_a_recipe_its_verdict_refuses_and_carry_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: VerdictCase
) -> None:
    stores = Stores()
    frame, body = routed(stores, source(stores), case.tree)
    hold(stores, frame, case.change(body))

    report = io.StringIO()
    differs = run_diff_recipes(
        store=stores.store,
        artifact_store=stores.artifact_store,
        report=report,
        now=lambda: stores.now,
    )
    run_record_recipe_golden(
        store=stores.store,
        artifact_store=stores.artifact_store,
        out=tmp_path,
        limit=50,
        max_bytes=2_000_000,
        origin="test",
        now=lambda: stores.now,
    )

    (line,) = [json.loads(line) for line in report.getvalue().splitlines()]
    assert (differs, line["outcome"]) == (0, "roots_unreadable")
    (recorded,) = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if "datasets_recipe_golden_recorded" in line
    ]
    assert (recorded["written"], recorded["skipped_by"]["not_held"]) == (0, 1)


@pytest.mark.parametrize(
    "case", [case for case in CASES if case.swept == "written"], ids=lambda case: case.id
)
def test_a_row_the_sweep_writes_takes_the_routes_request_and_replay_key(case: VerdictCase) -> None:
    stores = Stores()
    frame, body = routed(stores, source(stores), case.tree)
    hold(stores, frame, case.change(body))

    assert (
        run_normalise_recipes(
            datasets=stores.store,
            presentation=FakePresentationStore(),
            runner_since=_RUNNER_SINCE,
        )
        == 0
    )

    record = stores.recipe_store.read_recipe(
        spec_id=frame.spec_id, content_version=frame.content_version
    )
    assert record is not None
    assert record.body["schema_version"] == 2
    assert [root["options"] for root in record.body["roots"]] == [
        root["options"] for root in body["roots"]
    ]
    assert (record.replay_key, record.body["replay_key"]) == (body["replay_key"],) * 2
