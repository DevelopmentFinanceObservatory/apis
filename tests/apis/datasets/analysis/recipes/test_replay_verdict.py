"""`replay_verdict.replay_verdict`: a stored recipe body's verdict, total over any JSON value,
and the same verdict read through each surface that reads it, the analysis route's bare replay
and the `normalise-recipes` sweep (`_verdict_cases.CASES`)."""

from __future__ import annotations

import copy
import io
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from dfo_analysis_engine.spec.frame_ref import FrameRef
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
from dfo_apis.datasets.analysis.runner.answers import (
    run_analysis,
)
from dfo_apis.datasets.analysis.runner.computing import (
    compute_analysis,
)
from dfo_apis.datasets.analysis.runner.requests import (
    RECIPE_SETTLE_RETRY_AFTER_S,
    AnalysisBounds,
    AnalysisRequest,
    RecipeFrozen,
    RecipeNotMigrated,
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
from tests.apis.datasets._analysis_doubles import AID, AID_V1, Stores, source, step
from tests.apis.datasets._verdict_cases import (
    CASES,
    IDS,
    REFUSALS,
    VerdictCase,
    hold,
    kind_of,
    routed,
    stored_code,
)
from tests.apis.datasets.doors.computed.test_analysis_door import _client
from tests.apis.presentation.store.conftest import FakePresentationStore

_PATH = "/api/datasets/analysis"
# Before every row the doubles record, so no row reads as a data-mcp row from before the count.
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


# A growth from a fixed 2021 to the latest year, which only a `latest` run fills.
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
        # The verdict names the first root it does not read.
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
        # A root the runner does not read outranks a shared one, and a shared one the mark.
        (
            {**_with_root(options=5, rendering_shared=True), "frozen": "unreproducible"},
            Frozen(FrozenReason.ROOT_NOT_READ, root=0),
        ),
        (
            {**_with_root(rendering_shared=True), "frozen": "unreproducible"},
            Frozen(FrozenReason.RENDERING_SHARED, root=0),
        ),
        # A version 1 scope waits for the sweep to prove and clear it; the form holds none.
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
        # A frame-layout member left out reads as the bare frame-layout Parquet's.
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
    """`recorded_roots` reads the roots of any recipe whose roots rules 1 and 2 read, and
    answers a body holding a scoped root with its verdict, so no run reads a scope the sweep
    has not cleared."""
    assert recorded_roots(body) == roots


def _json(rng: random.Random, depth: int) -> object:
    """A JSON value of at most `depth` levels, its leaves and keys drawn from values a recipe
    holds and values it never does."""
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
    """`body` with one value at a random place replaced by a random JSON value."""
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
    """Random JSON values, and random one-place changes to a recipe body and to the bodies the
    shared cases hold, each answer a verdict, and nothing raises. 4,000 bodies, from one seed,
    so a failure reproduces."""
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


@REFUSALS
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_bare_replay_answers_by_its_recipes_verdict(
    monkeypatch: pytest.MonkeyPatch, case: VerdictCase, refuse: bool
) -> None:
    """A run that stores its answer expands a derived root from a `Replayable` verdict: with
    `analysis_refuse_unmigrated_recipes` on, a `Settleable` recipe refuses retryable
    `recipe_not_migrated`, and with it off it reads as a computation storing nothing reads it.
    Either way a root the runner does not reproduce, a scoped one among them, refuses
    `rendering_not_recorded`, and an
    accepted or unreadable recipe `recipe_frozen`, which no retry clears."""
    stores = Stores()
    roots = source(stores)
    frame, body = routed(stores, roots, case.tree)
    hold(stores, frame, case.change(body))
    pair = {"spec_id": frame.spec_id, "content_version": frame.content_version}
    code = stored_code(case, refuse=refuse)

    with _client(stores, roots, monkeypatch, analysis_refuse_unmigrated_recipes=refuse) as client:
        replayed = client.post(_PATH, json={"tree": pair, "latest": False})

    if code is None:
        assert replayed.status_code == 200, replayed.text
        return
    problem = replayed.json()
    assert (replayed.status_code, problem["code"]) == (
        {"recipe_not_migrated": 503, "internal_error": 500}.get(code, 422),
        code,
    ), replayed.text
    assert problem["retryable"] is (code == "recipe_not_migrated")
    if code == "internal_error":
        # The run stored nothing under the row's pair, which keeps its frame and recipe.
        return
    advice = (problem["retry_mode"], problem["fix"])
    if code == "recipe_not_migrated":
        assert advice == ("retry_after_delay", {})
        assert replayed.headers["retry-after"] == str(RECIPE_SETTLE_RETRY_AFTER_S)
    else:
        # A refusal no version clears names no `latest` fix.
        assert advice == ("do_not_retry", {})
    if code == "rendering_not_recorded":
        # The refusal names the root the recipe cannot read, never the derived pair.
        with pytest.raises(RootRenderingUnreadable) as raised:
            run_analysis(
                AnalysisRequest.model_validate({"tree": pair, "latest": False}),
                source=roots,
                stores=stores.analysis(),
            )
        assert (raised.value.spec_id, raised.value.content_version) == (AID, AID_V1)


_REFUSED_UNSTORED = {
    "recipe_not_migrated": RecipeNotMigrated,
    "recipe_frozen": RecipeFrozen,
    "rendering_not_recorded": RootRenderingUnreadable,
}


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_computation_storing_nothing_reads_a_recipe_its_verdict_lets_it(
    case: VerdictCase,
) -> None:
    """A computation that stores nothing, as `diff-recipes` and `verify` run, reads the roots of
    any recipe whose roots the runner reads, and refuses one holding a scoped root by its
    verdict, as a run that stores its answer does."""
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
    """`verify` answers a computation matching the stored frame `same`, unless a root is marked
    `rendering_shared`: its recorded options may be another request's, so the match proves
    nothing about the stored frame's rendering, and it answers `rendering_unproven`, naming
    that root and keeping the comparison."""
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
    """A row the sweep leaves at version 1 is listed with its verdict, and the run exits 1
    only when it leaves a `Settleable` row, one an operator may still settle."""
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
    """`diff-recipes` reports a recipe a computation storing nothing refuses by its verdict as
    `roots_unreadable`, and `record-recipe-golden` skips it as `not_held`; neither stops."""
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
    """A row the sweep brings to version 2 holds the root options the analysis route writes for
    the same tree and the replay key a route run computes, so its answer and a route run's are
    one stored answer."""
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


def _over(frame: FrameRef) -> dict[str, Any]:
    pair = {"spec_id": frame.spec_id, "content_version": frame.content_version}
    return step("aggregate", pair, aggregation="sum")


@REFUSALS
def test_a_version_1_recipe_refuses_as_a_derived_input_and_computes_where_nothing_is_stored(
    monkeypatch: pytest.MonkeyPatch, refuse: bool
) -> None:
    """With `analysis_refuse_unmigrated_recipes` on, a run that stores its answer expands no
    version 1 recipe at any depth, since a recipe stored over it would record roots nobody
    judged; with it off, such a run reads it over its recorded roots. A computation that stores
    nothing, as `diff-recipes` and `verify` run, reads it either way."""
    stores = Stores()
    roots = source(stores)
    frame, body = routed(stores, roots)
    hold(stores, frame, {**body, "schema_version": 1})
    request = AnalysisRequest.model_validate({"tree": _over(frame), "latest": False})
    bounds = AnalysisBounds(refuse_unmigrated_recipes=refuse)

    computed = compute_analysis(request, source=roots)
    assert computed.output_digest
    with _client(stores, roots, monkeypatch, analysis_refuse_unmigrated_recipes=refuse) as client:
        nested = client.post(_PATH, json={"tree": _over(frame), "latest": False})
    if refuse:
        with pytest.raises(RecipeNotMigrated):
            run_analysis(request, source=roots, stores=stores.analysis(), bounds=bounds)
        assert (nested.status_code, nested.json()["code"]) == (503, "recipe_not_migrated")
        return
    assert nested.status_code == 200, nested.text
    assert nested.json()["output_digest"] == computed.output_digest
