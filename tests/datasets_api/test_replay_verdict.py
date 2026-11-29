"""`replay_verdict.replay_verdict`: a stored recipe body's verdict, total over any JSON value,
and the same verdict read through each surface that reads it, the analysis route's bare replay
and the `normalise-recipes` sweep (`_verdict_cases.CASES`)."""

from __future__ import annotations

import copy
import json
import random
from datetime import UTC, datetime
from typing import Any

import pytest

from datasets_api.analysis import (
    AnalysisRequest,
    RecipeNotMigrated,
    compute_analysis,
    run_analysis,
)
from datasets_api.maintenance import run_normalise_recipes
from datasets_api.replay_verdict import (
    Frozen,
    FrozenReason,
    Replayable,
    Settleable,
    recorded_roots,
    replay_verdict,
)
from datasets_api.root_options import BASE_OPTIONS, DatasetRoot, RootRendering, record_rendering
from dfo_analysis_engine.frame_ref import FrameRef
from tests.presentation_store.conftest import FakePresentationStore

from ._analysis_doubles import AID, AID_V1, Stores, source, step
from ._verdict_cases import CASES, IDS, VerdictCase, hold, kind_of, routed
from .test_analysis_door import _client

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


@pytest.mark.parametrize(
    ("body", "verdict"),
    [
        (_BODY, Replayable((DatasetRoot(**_PAIR, rendering=RootRendering(columns=())),))),
        ({**_BODY, "schema_version": 1}, Settleable()),
        (
            {**_BODY, "schema_version": 1, "frozen": "unreproducible"},
            Frozen(FrozenReason.ACCEPTED, accepted="unreproducible"),
        ),
        ({**_BODY, "frozen": 5}, Frozen(FrozenReason.BODY_UNREADABLE)),
        (_with_root(options=5), Frozen(FrozenReason.ROOT_NOT_READ)),
        (_with_root(options="pivot"), Frozen(FrozenReason.ROOT_NOT_READ)),
        (_with_root(options={**BASE_OPTIONS, "columns": "ab"}), Frozen(FrozenReason.ROOT_NOT_READ)),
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
            Frozen(FrozenReason.ROOT_NOT_READ),
        ),
        (
            {**_with_root(rendering_shared=True), "frozen": "unreproducible"},
            Frozen(FrozenReason.RENDERING_SHARED),
        ),
        # A scope leaves the verdict to the form, which a version 2 row holds without it.
        ({**_with_root(scope={"window": {"kind": "all"}}), "schema_version": 1}, Settleable()),
    ],
    ids=[
        "canonical",
        "version-1",
        "accepted",
        "mark-not-text",
        "options-a-number",
        "options-a-string",
        "columns-a-string",
        "root-index-past-roots",
        "root-index-a-boolean",
        "roots-an-object",
        "root-a-derived-pair",
        "unread-before-shared",
        "shared-before-accepted",
        "scoped-version-1",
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
        ({"columns": ["a"]}, None),
    ],
    ids=["frame-layout", "summed", "pivot", "groupby-unparsed", "csv", "no-frame-layout"],
)
def test_a_root_record_states_a_rendering_only_in_options_the_runner_reads(
    options: dict[str, Any], rendering: RootRendering | None
) -> None:
    assert record_rendering({"dataset": _PAIR, "options": options}) == rendering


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
    bodies += [json.loads(json.dumps(case.change(copy.deepcopy(_BODY)))) for case in CASES]

    for body in bodies:
        verdict = replay_verdict(body)
        assert isinstance(verdict, Replayable | Settleable | Frozen), body
        roots = recorded_roots(body)
        assert isinstance(roots, tuple | Frozen), body
        if isinstance(verdict, Replayable):
            assert verdict.roots == roots


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_each_case_body_takes_its_verdict(case: VerdictCase) -> None:
    stores = Stores()
    _, body = routed(stores, source(stores))

    assert kind_of(replay_verdict(case.change(body))) == case.kind


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_bare_replay_answers_by_its_recipes_verdict(
    monkeypatch: pytest.MonkeyPatch, case: VerdictCase
) -> None:
    """A run that stores its answer expands a derived root only from a `Replayable` verdict:
    a `Settleable` recipe refuses retryable `recipe_not_migrated`, a root the runner does not
    reproduce `rendering_not_recorded`, and an accepted or unreadable recipe `recipe_frozen`,
    which no retry clears."""
    stores = Stores()
    roots = source(stores)
    frame, body = routed(stores, roots)
    hold(stores, frame, case.change(body))
    pair = {"spec_id": frame.spec_id, "content_version": frame.content_version}

    with _client(stores, roots, monkeypatch) as client:
        replayed = client.post(_PATH, json={"tree": pair, "latest": False})

    if case.code is None:
        assert replayed.status_code == 200, replayed.text
        return
    problem = replayed.json()
    assert (replayed.status_code, problem["code"]) == (
        {"recipe_not_migrated": 503}.get(case.code, 422),
        case.code,
    ), replayed.text
    assert problem["retryable"] is (case.code == "recipe_not_migrated")
    if case.code == "recipe_frozen":
        assert (problem["retry_mode"], problem["fix"]) == ("do_not_retry", {})


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_the_sweep_lists_a_row_it_leaves_with_its_verdict_and_exits_by_it(
    capsys: pytest.CaptureFixture[str], case: VerdictCase
) -> None:
    """A row the sweep leaves at version 1 is listed with its verdict, and the run exits 1
    only when it leaves a `Settleable` row, one an operator may still settle."""
    stores = Stores()
    frame, body = routed(stores, source(stores))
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


def _over(frame: FrameRef) -> dict[str, Any]:
    pair = {"spec_id": frame.spec_id, "content_version": frame.content_version}
    return step("aggregate", pair, aggregation="sum")


def test_a_version_1_recipe_refuses_as_a_derived_input_and_computes_where_nothing_is_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that stores its answer expands no version 1 recipe at any depth, since a recipe
    stored over it would record roots nobody judged; a computation that stores nothing, as
    `diff-recipes` and `verify` run, reads it."""
    stores = Stores()
    roots = source(stores)
    frame, body = routed(stores, roots)
    hold(stores, frame, {**body, "schema_version": 1})
    request = AnalysisRequest.model_validate({"tree": _over(frame), "latest": False})

    with pytest.raises(RecipeNotMigrated):
        run_analysis(request, source=roots, stores=stores.analysis())
    with _client(stores, roots, monkeypatch) as client:
        nested = client.post(_PATH, json={"tree": _over(frame), "latest": False})

    assert (nested.status_code, nested.json()["code"]) == (503, "recipe_not_migrated")
    computed = compute_analysis(request, source=roots)
    assert computed.output_digest
