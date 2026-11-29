"""The replay lookup (`doors.recipe.lookup_replay`) names the key the analysis runner stores a
replay under: over each recorded recipe of `tests/fixtures/analysis_golden`, and over a recipe
the runner stores and then replays on its datasets' newest versions."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from datasets_api import analysis
from datasets_api.analysis import AnalysisRequest, DerivedRoot, compute_analysis, run_analysis
from datasets_api.doors.recipe import (
    RecipeNotFound,
    ReplayFrame,
    ReplayRoot,
    ReplayRootsMismatch,
    lookup_replay,
)
from datasets_api.recipe_golden import CASE_FILE, FixtureRootSource, cases
from datasets_api.recipe_store import RecipeRecord, ReplayedFrame
from dfo_analysis_engine.frame_ref import FrameRef

from ._analysis_doubles import (
    AID,
    AID_V1,
    AID_V2,
    POPULATION,
    POPULATION_V1,
    Stores,
    dataset,
    source,
    step,
)

_CASES = cases(Path(__file__).parents[1] / "fixtures" / "analysis_golden")


@dataclass
class _OneRecipe:
    """A recipe store holding one recipe and no replay index entry."""

    record: RecipeRecord

    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None:
        held = (self.record.spec_id, self.record.content_version)
        return self.record if held == (spec_id, content_version) else None

    def read_replay(self, *, replay_key: str) -> ReplayedFrame | None:
        return None


def _roots(records: Sequence[Mapping[str, Any]]) -> list[ReplayRoot]:
    """Each root record's identity, as a lookup names it."""
    return [
        ReplayRoot(
            spec_id=record["dataset"]["spec_id"],
            content_version=record["dataset"]["content_version"],
            enrichment_stamp=record.get("enrichment_stamp"),
        )
        for record in records
    ]


def _frame(ref: FrameRef) -> ReplayFrame:
    return ReplayFrame(spec_id=ref.spec_id, content_version=ref.content_version)


@pytest.mark.parametrize("case", _CASES, ids=lambda case: case.name)
def test_the_lookup_names_the_key_the_runner_computes_for_a_recorded_recipe(case: Path) -> None:
    body = json.loads((case / CASE_FILE).read_text())
    recipe = body["recipe"]
    store = _OneRecipe(
        RecipeRecord(
            spec_id=body["spec_id"],
            content_version=body["content_version"],
            normal_form_hash=recipe["normal_form_hash"],
            replay_key=recipe["replay_key"],
            body=recipe,
        )
    )
    computed = compute_analysis(
        AnalysisRequest(
            tree=DerivedRoot(spec_id=body["spec_id"], content_version=body["content_version"])
        ),
        source=FixtureRootSource.load(case),
    )

    looked_up = lookup_replay(
        frame=ReplayFrame(spec_id=body["spec_id"], content_version=body["content_version"]),
        roots=_roots([root.record for root in computed.roots]),
        recipe_store=store,
    )

    runner = analysis._recipe_hashes(computed.evaluation, computed.roots)
    assert runner["normal_form_hash"] == recipe["normal_form_hash"]
    assert looked_up.replay_key == runner["replay_key"]
    assert looked_up.frame is None


def _stored_quotient(stores: Stores) -> tuple[FrameRef, RecipeRecord]:
    """Run a quotient over the aid and population roots and return its pair and recipe."""
    tree = step(
        "quotient_of",
        dataset(AID, AID_V1),
        dataset(POPULATION, POPULATION_V1),
        on={"destination": "place"},
    )
    ref = run_analysis(
        AnalysisRequest.model_validate({"tree": tree}),
        source=source(stores),
        stores=stores.analysis(),
    ).evaluation.ref
    recipe = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert recipe is not None
    return ref, recipe


def test_the_lookup_names_the_key_and_frame_of_a_replay_on_the_newest_versions() -> None:
    """The stored frame under its own roots, a miss on the newest versions before the replay,
    and the replay after it, under the key the replay's recipe stores: the loop a live refresh
    runs."""
    stores = Stores()
    first, stored = _stored_quotient(stores)
    newest = [
        ReplayRoot(spec_id=AID, content_version=AID_V2),
        ReplayRoot(spec_id=POPULATION, content_version=POPULATION_V1),
    ]

    same = lookup_replay(
        frame=_frame(first), roots=_roots(stored.body["roots"]), recipe_store=stores.recipe_store
    )
    before = lookup_replay(frame=_frame(first), roots=newest, recipe_store=stores.recipe_store)
    replay = run_analysis(
        AnalysisRequest.model_validate({"tree": _frame(first).model_dump(), "latest": True}),
        source=source(stores),
        stores=stores.analysis(),
    ).evaluation.ref
    after = lookup_replay(frame=_frame(first), roots=newest, recipe_store=stores.recipe_store)

    replayed = stores.recipe_store.read_recipe(
        spec_id=replay.spec_id, content_version=replay.content_version
    )
    assert replayed is not None
    assert _roots(replayed.body["roots"]) == newest
    assert same.replay_key == stored.replay_key
    assert same.frame is not None and same.frame.model_dump() == _frame(first).model_dump()
    assert replay != first
    assert (before.replay_key, before.frame) == (replayed.replay_key, None)
    assert after.replay_key == replayed.replay_key
    assert after.frame is not None and after.frame.model_dump() == _frame(replay).model_dump()


def test_a_lookup_of_a_frame_with_no_recipe_or_another_root_count_refuses() -> None:
    stores = Stores()
    first, stored = _stored_quotient(stores)
    roots = _roots(stored.body["roots"])
    unknown = ReplayFrame(spec_id="ops_" + "c" * 32, content_version="ocv_" + "c" * 32)

    with pytest.raises(RecipeNotFound):
        lookup_replay(frame=unknown, roots=roots, recipe_store=stores.recipe_store)
    for named in (roots[:1], [*roots, roots[0]]):
        with pytest.raises(ReplayRootsMismatch):
            lookup_replay(frame=_frame(first), roots=named, recipe_store=stores.recipe_store)
