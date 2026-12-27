"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from typing import Any

import pytest

from dfo_analysis_engine.spec.frame_ref import FrameRef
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
    RecipeNotMigrated,
    RootRenderingUnreadable,
)
from tests.apis.datasets._analysis_doubles import AID, AID_V1, Stores, source, step
from tests.apis.datasets._verdict_cases import (
    CASES,
    IDS,
    REFUSALS,
    VerdictCase,
    hold,
    routed,
    stored_code,
)
from tests.apis.datasets.doors.computed.test_analysis_door import _client

_PATH = "/api/datasets/analysis"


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
