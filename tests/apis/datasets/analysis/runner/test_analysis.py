"""The analysis runner over a double root source, its stored recipes read back: a two-sided tree,
latest and exact roots on one path, derived roots, rolling periods, and the bounds."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import pytest
import rfc8785
from dfo_frame_grammar import Frame

from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.run.evaluate import RootFrame, evaluate
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import ParameterInvalid
from dfo_analysis_engine.spec.recipe import derived_nodes
from dfo_apis.datasets.analysis.recipes.forms import form_faults, recipe_hashes
from dfo_apis.datasets.analysis.recipes.output_digest import output_digest
from dfo_apis.datasets.analysis.recipes.replay_verdict import Frozen, FrozenReason, replay_verdict
from dfo_apis.datasets.analysis.roots import frame_refs
from dfo_apis.datasets.analysis.roots import rendering as roots_rendering
from dfo_apis.datasets.analysis.roots.source import LiveRootSource
from dfo_apis.datasets.analysis.runner import computing, planning
from dfo_apis.datasets.analysis.runner.planning import (
    column_for,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    AnalysisTooLarge,
    RecipeFrozen,
    RootRecipeMissing,
    RootSource,
    SeveralMembers,
)
from dfo_apis.datasets.models.manifest import ArtifactEntryModel, MoveFactsModel
from dfo_apis.datasets.render import renditions
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES
from dfo_apis.maintenance.recipes.replay import StoredRootSource
from dfo_data_tools.materialise.frames.frame_build import build_frame
from tests.apis.datasets._analysis_doubles import (
    AID,
    AID_V1,
    AID_V2,
    POPULATION,
    POPULATION_V1,
    FakeRootSource,
    Stores,
    aid_frame,
    dataset,
    population_frame,
    ref_of,
    source,
    step,
    strip_rolling_rule,
)
from tests.apis.datasets._deps_doubles import Unwired
from tests.apis.datasets._description_doubles import read_record
from tests.apis.datasets._v1_runs import V1Run, run_analysis


def _run(stores: Stores, tree: dict, *, latest: bool = False, **kwargs: object):
    request = AnalysisRequest.model_validate({"tree": tree, "latest": latest})
    return run_analysis(
        request,
        source=kwargs.pop("root_source", None) or source(stores),  # ty: ignore[invalid-argument-type]
        stores=stores,
        **kwargs,  # ty: ignore[invalid-argument-type]
    )


def _latest(result: V1Run) -> tuple[str, str]:
    """The latest period the run's rolling steps count from, and the rule that gave it."""
    periods = result.evaluation.resolved_periods
    assert periods is not None
    return periods.period, periods.rule


def _stored_frame_of(stores: Stores, ref: FrameRef) -> Frame:
    """The stored frame of the pair `ref`."""
    frame = renditions.linked_stored_frame(
        stores.snapshot_reader.read_artifact_locations(ref.spec_id, ref.content_version),
        artifact_store=stores.artifact_store,
        now=stores.now,
    )
    assert frame is not None
    return frame


_PER_PERSON = step(
    "quotient_of",
    dataset(AID, AID_V1),
    dataset(POPULATION, POPULATION_V1),
    on={"destination": "place"},
)


def test_a_two_sided_tree_pairs_roles_by_column_and_stores_its_frame() -> None:
    stores = Stores()

    result = _run(stores, _PER_PERSON)

    expected = evaluate(
        {
            "op_spec": {
                "verb": "quotient_of",
                "parameters": {
                    "numerator_by": ["financingRecipient"],
                    "denominator_by": {"financingRecipient": "observationAbout"},
                },
            },
            "inputs": {"frame_ref": {"root": 0}, "denominator_frame_ref": {"root": 1}},
        },
        {
            0: RootFrame(ref=FrameRef(spec_id=AID, content_version=AID_V1), frame=aid_frame()),
            1: RootFrame(
                ref=FrameRef(spec_id=POPULATION, content_version=POPULATION_V1),
                frame=population_frame(),
            ),
        },
    )
    assert result.evaluation.ref == expected.ref
    named = {expected.ref.spec_id: "mv_d355e59c50ff8cf07e86a4da12b64297"}
    assert result.output_digest == output_digest(expected.frame, named)
    assert [root.dataset.spec_id for root in result.roots] == [AID, POPULATION]
    assert result.evaluation.resolved_periods is None
    stored = stores.recipe_store.read_recipe(
        spec_id=expected.ref.spec_id, content_version=expected.ref.content_version
    )
    assert stored is not None
    assert form_faults(stored.body) == []
    assert recipe_hashes(stored.body) == (stored.normal_form_hash, stored.replay_key)


def test_a_derived_record_names_each_step_and_the_inputs_its_roots_retrieve() -> None:
    """The record of a computed frame holds a step per operation, its inputs naming earlier
    steps, and a `retrieve` step per root, so its inputs are named versions."""
    stores = Stores()
    summed = step(
        "aggregate",
        dataset(AID, AID_V1),
        aggregation="sum",
        group_by=["destination", "time_period"],
    )
    tree = step(
        "quotient_of",
        summed,
        dataset(POPULATION, POPULATION_V1),
        on={"destination": "place"},
    )

    result = _run(stores, tree)

    record = read_record(
        stores.store,
        subject_id=result.evaluation.ref.spec_id,
        content_version=result.evaluation.ref.content_version,
    )
    assert record is not None and record.steps is not None and record.computed is not None
    steps = [
        step.model_dump(mode="json", include={"id", "op", "input", "inputs"})
        for step in record.steps
    ]
    assert steps == [
        {"id": "s1", "op": "retrieve", "input": {"id": AID, "content_version": AID_V1}},
        {"id": "s2", "op": "aggregate", "input": "s1"},
        {
            "id": "s3",
            "op": "retrieve",
            "input": {"id": POPULATION, "content_version": POPULATION_V1},
        },
        {"id": "s4", "op": "quotient", "inputs": {"numerator": "s2", "denominator": "s3"}},
    ]
    assert record.steps[-1].stat_var == result.evaluation.ref.spec_id
    assert [(one.id, one.content_version) for one in record.computed.inputs] == [
        (AID, AID_V1),
        (POPULATION, POPULATION_V1),
    ]


def _stored_steps(stores: Stores, result) -> list[dict] | None:
    record = read_record(
        stores.store,
        subject_id=result.evaluation.ref.spec_id,
        content_version=result.evaluation.ref.content_version,
    )
    assert record is not None
    if record.steps is None:
        return None
    return [step.model_dump(mode="json", exclude_unset=True) for step in record.steps]


def test_a_step_list_over_the_byte_bound_sheds_its_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    whole_stores = Stores()
    whole = _stored_steps(whole_stores, _run(whole_stores, _PER_PERSON))
    assert whole is not None and "period_coverage" in whole[-1]
    bound = len(rfc8785.dumps(whole)) - 1
    monkeypatch.setattr(planning, "MAX_STEPS_BYTES", bound)
    stores = Stores()

    steps = _stored_steps(stores, _run(stores, _PER_PERSON))

    shed = {name: value for name, value in whole[-1].items() if name != "period_coverage"}
    assert steps == [*whole[:-1], shed]
    assert len(rfc8785.dumps(steps)) <= bound


def test_compare_gives_data_minus_other() -> None:
    stores = Stores()

    result = _run(
        stores,
        step(
            "compare",
            dataset(AID, AID_V2),
            dataset(AID, AID_V1),
            on=["destination", "origin"],
        ),
    )

    values = sorted(
        _stored_frame_of(stores, result.evaluation.ref).table.column("value").to_pylist()
    )
    assert values == [10.0, 12.0, 20.0, 30.0]
    assert result.evaluation.steps[0].sides == {"data": "right", "other": "left"}


def test_latest_and_exact_roots_run_one_path() -> None:
    stores = Stores()
    tree = step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["destination"])
    newest = step("aggregate", dataset(AID, AID_V2), aggregation="sum", group_by=["destination"])
    roots = source(stores)

    latest = _run(stores, tree, latest=True, root_source=roots)
    exact = _run(stores, newest)
    older = _run(stores, tree)

    assert roots.resolved == [(AID, AID_V1, True)]
    assert latest.evaluation.ref == exact.evaluation.ref
    assert latest.roots[0].dataset.content_version == AID_V2
    assert older.evaluation.ref != exact.evaluation.ref


def test_columns_listed_in_another_order_name_the_same_frame_and_recipe() -> None:
    """The frame pair sorts a root's columns, so its record and normal form must as well, or the
    second run's recipe diverges from the one stored under the same pair."""
    stores = Stores()

    def summed(columns: list[str]) -> dict:
        root = {**dataset(AID, AID_V1), "rendering": {"columns": columns}}
        return step("aggregate", root, aggregation="sum", group_by=["destination"])

    first = _run(stores, summed(["party_kind", "financingRecipient_type", "party_kind"]))
    again = _run(stores, summed(["financingRecipient_type", "party_kind"]))

    assert again.names == first.names
    (root,) = first.roots
    assert root.rendering["columns"] == ["financingRecipient_type", "party_kind"]


class _NamedRootSource(FakeRootSource):
    """`FakeRootSource` whose roots are named as `analysis_roots.LiveRootSource` names them
    (`rendering.resolved_root`), each frame-layout file stamped with `_STAMP` and stating
    `move_facts`."""

    move_facts: MoveFactsModel | None = None

    def resolve(self, root, *, latest, trace_id, path_words=None):
        resolved = super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)
        artifact = SimpleNamespace(
            enrichment_stamp=_STAMP,
            move_facts=self.move_facts,
            rendering={"layout": "frame", "format": "parquet", "bundle": False},
            move_facts_stamp=None if self.move_facts is None else _STAMP,
            move_facts_judged=_STAMP,
        )
        named = roots_rendering.resolved_root(
            spec_id=resolved.dataset.spec_id,
            content_version=resolved.dataset.content_version,
            options=resolved.record["options"],
            artifact=cast(ArtifactEntryModel, artifact),
            rows=resolved.rows,
            source=None,
        )
        return dataclasses.replace(
            resolved, frame=named.frame, record=named.record, carried=named.carried
        )


_STAMP = "e" * 64


def test_an_analysis_over_a_kind_column_root_is_a_new_frame_after_a_render_format_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root read with party-kind columns whose cells a new render format rewrites, at an
    unchanged dataset version and code index, is a new frame, so an analysis over it has a new
    output pair."""
    stores = Stores()
    kinds_root = {
        "spec_id": AID,
        "content_version": AID_V1,
        "rendering": {"columns": ["party_kind"]},
    }
    tree = step("aggregate", kinds_root, aggregation="sum")
    first = _run(stores, tree, root_source=_NamedRootSource(**_frames_of(stores)))
    monkeypatch.setattr(frame_refs, "RENDER_FORMAT", "another_format")
    rewritten = _frames_of(stores)
    rewritten["frames"][(AID, AID_V1)] = aid_frame(scale=2.0)

    again = _run(stores, tree, root_source=_NamedRootSource(**rewritten))

    assert again.evaluation.ref != first.evaluation.ref
    assert again.frame_content_version != first.frame_content_version


class _StatingRootSource(_NamedRootSource):
    """`_NamedRootSource` whose files state an additive measure complete through 2021."""

    move_facts = MoveFactsModel.model_validate(
        {
            "rows": 4,
            "periods": {"count": 2, "first": "2021", "last": "2022", "complete_through": "2021"},
            "units": 1,
            "stat_vars": 1,
            "facets_uniform": True,
            "additive_across_entities": True,
            "dimensionless": False,
            "ordinal": False,
            "composed_unit": False,
            "summed_read": None,
            "sum_all": None,
            "roles": [],
            "version": 2,
            "calls": [],
        }
    )


def test_a_result_states_move_facts_carried_from_the_root_file() -> None:
    stores = Stores()
    root = {"spec_id": AID, "content_version": AID_V1, "rendering": {"columns": ["party_kind"]}}
    tree = step("aggregate", root, aggregation="sum", group_by=["time_period"])

    result = _run(stores, tree, root_source=_StatingRootSource(**_frames_of(stores)))

    facts = result.evaluation.shape.move_facts
    assert facts is not None
    assert facts.additive_across_entities is True
    assert facts.dimensionless is False
    assert dataclasses.asdict(facts.periods) == {
        "count": 2,
        "first": "2021",
        "last": "2022",
        "complete_through": "2021",
    }


def _frames_of(stores: Stores) -> dict:
    """The keyword arguments of `source(stores)`."""
    held = source(stores)
    return {"frames": held.frames, "newest": held.newest, "recipes": held.recipes}


@pytest.mark.parametrize(
    "rendering",
    [{}, {"columns": ["financingRecipient_party_kind"], "without_party_totals": True}],
    ids=["default", "columns"],
)
def test_a_derived_root_runs_as_the_chain_it_was_computed_by(rendering: dict) -> None:
    """A derived root expands into its recipe's roots read in their recorded rendering, so it
    gives the frame of the chain it was computed by."""
    stores = Stores()
    root = {**dataset(AID, AID_V1), "rendering": rendering}
    summed = step("aggregate", root, aggregation="sum", group_by=["destination"])
    stored = _run(stores, summed).evaluation.ref

    chained = _run(stores, step("rank", summed, rank_by=["destination"], limit=1))
    from_derived = _run(stores, step("rank", stored.model_dump(), rank_by=["destination"], limit=1))

    assert from_derived.evaluation.ref == chained.evaluation.ref
    assert from_derived.names == chained.names


def test_a_derived_root_without_a_stored_recipe_refuses() -> None:
    stores = Stores()
    missing = {"spec_id": "ops_" + "c" * 32, "content_version": "ocv_" + "d" * 32}

    with pytest.raises(RootRecipeMissing) as raised:
        _run(stores, step("rank", missing, rank_by=["destination"]), latest=True)
    # No version of its roots gives the frame a recipe, so `latest` is no fix.
    assert (raised.value.fix, raised.value.retry_mode.value) == ({}, "do_not_retry")


def test_rolling_window_bounds_take_the_latest_period_and_their_populations() -> None:
    stores = Stores()
    tree = step(
        "growth",
        dataset(AID, AID_V1),
        entity_by=["destination"],
        window_start={"anchor": "latest", "offset": -1},
        window_end={"anchor": "latest", "offset": 0},
    )

    result = _run(stores, tree)

    parameters = result.evaluation.tree["op_spec"]["parameters"]
    assert (parameters["window_start"], parameters["window_end"]) == ("2021", "2022")
    assert parameters["rolling"]["population"] == [{"spec_id": AID, "bindings": {}}]
    assert parameters["rolling"]["window_start"] == {**_A_YEAR_BACK, "rule": "half1"}
    assert parameters["rolling"]["window_end"] == _ROLLING_LATEST
    assert _latest(result) == ("2022", "half1")


def test_anchor_roots_take_the_latest_period_over_roots_the_tree_does_not_read() -> None:
    """A rank over the aid data whose period the anchor route took over aid and population
    answers from the year both hold, 2021, and a replay of its stored recipe takes the period
    over the same roots. Without the anchor roots the tree reads no population root."""
    stores = Stores()
    roots = source(
        stores,
        frames={
            (AID, AID_V1): aid_frame(),
            (POPULATION, POPULATION_V1): population_frame(years=("2021",)),
        },
    )
    latest = {"anchor": "latest", "offset": 0}
    tree = step(
        "rank",
        dataset(AID, AID_V1),
        rank_by=["destination"],
        window_start=latest,
        window_end=latest,
        rolling={
            "population": [
                {"spec_id": AID, "bindings": {}},
                {"spec_id": POPULATION, "bindings": {}},
            ]
        },
    )
    anchor_roots = [dataset(AID, AID_V1), dataset(POPULATION, POPULATION_V1)]

    with pytest.raises(AnalysisRefused) as raised:
        _run(stores, tree, root_source=roots)
    result = run_analysis(
        AnalysisRequest.model_validate({"tree": tree, "anchor_roots": anchor_roots}),
        source=roots,
        stores=stores,
    )
    replayed = _run(stores, result.evaluation.ref.model_dump(), root_source=roots)

    assert raised.value.code is RefusalCode.ROLLING_ANCHOR_UNRESOLVED
    assert raised.value.refusal.fix["detail"] == "population_without_root"
    parameters = result.evaluation.tree["op_spec"]["parameters"]
    assert (parameters["window_start"], parameters["window_end"]) == ("2021", "2021")
    assert [root.dataset.spec_id for root in result.roots] == [AID, POPULATION]
    assert replayed.evaluation.ref == result.evaluation.ref
    assert replayed.names == result.names


def test_rolling_steps_over_different_populations_refuse_before_any_verb() -> None:
    stores = Stores()
    first = {"spec_id": AID, "bindings": {}}
    second = {"spec_id": AID, "bindings": {"origin": ["country/DEU"]}}
    inner = step(
        "growth",
        dataset(AID, AID_V1),
        entity_by=["destination"],
        window_start="2021",
        window_end="2022",
        rolling={
            "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
            "population": [first],
        },
    )
    tree = step(
        "rank",
        inner,
        rank_by=["destination"],
        window_start="2021/2022",
        window_end="2021/2022",
        rolling={
            "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
            "population": [second],
        },
    )

    with pytest.raises(AnalysisRefused) as raised:
        _run(stores, tree)
    assert raised.value.code is RefusalCode.ROLLING_POPULATIONS_DIFFER


_LATEST_YEAR = {"anchor": "latest", "offset": 0}


def _rolling_rank(root: dict, by: str) -> dict:
    return step("rank", root, rank_by=[by], window_start=_LATEST_YEAR, window_end=_LATEST_YEAR)


def _rolling_pair(stores: Stores):
    """The aid data, latest 2022, and the population data, latest 2021, each ranked over its own
    latest year and stored, and a join of the two stored frames."""
    roots = source(
        stores,
        frames={
            (AID, AID_V1): aid_frame(),
            (POPULATION, POPULATION_V1): population_frame(years=("2021",)),
        },
    )
    aid = _run(stores, _rolling_rank(dataset(AID, AID_V1), "destination"), root_source=roots)
    people = _run(
        stores, _rolling_rank(dataset(POPULATION, POPULATION_V1), "place"), root_source=roots
    )
    joined = step(
        "join",
        aid.evaluation.ref.model_dump(),
        people.evaluation.ref.model_dump(),
        on={"destination": "place"},
    )
    return roots, (aid, people), joined


def test_derived_rolling_inputs_of_different_latest_years_follow_the_tree_under_rolling_tree() -> (
    None
):
    stores = Stores()
    roots, (aid, people), joined = _rolling_pair(stores)

    result = run_analysis(
        AnalysisRequest.model_validate({"tree": joined, "rolling": "tree"}),
        source=roots,
        stores=stores,
    )

    ref = result.evaluation.ref
    recipe = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert recipe is not None
    ranks = [
        node["op_spec"]["parameters"]
        for node in derived_nodes(recipe.body["tree"])
        if node["op_spec"]["verb"] == "rank"
    ]
    own = [r.evaluation.tree["op_spec"]["parameters"]["window_end"] for r in (aid, people)]
    assert own == ["2022", "2021"]
    assert [(rank["window_start"], rank["window_end"]) for rank in ranks] == [("2021", "2021")] * 2
    # The tree pairs the two sides by recipient, so its one population is that pairing.
    assert [rank["rolling"]["population"] for rank in ranks] == [
        [
            {
                "pair": [
                    [{"spec_id": AID, "bindings": {}}],
                    [{"spec_id": POPULATION, "bindings": {}}],
                ],
                "keys": {"financingRecipient": "observationAbout"},
            }
        ]
    ] * 2
    assert _latest(result) == ("2021", "half1")


def test_rolling_tree_counts_both_sides_of_a_join_that_leaves_its_keys_to_the_engine() -> None:
    """The right side's latest year holds the period back, as a left-only count would not."""
    stores = Stores()
    other = aid_frame(stat_var="dcid:Other", years=("2021",))
    roots = source(stores, frames={(AID, AID_V1): aid_frame(), (POPULATION, POPULATION_V1): other})
    tree = step(
        "join",
        _rolling_rank(dataset(AID, AID_V1), "financingRecipient"),
        _rolling_rank(dataset(POPULATION, POPULATION_V1), "financingRecipient"),
    )

    result = run_analysis(
        AnalysisRequest.model_validate({"tree": tree, "rolling": "tree"}),
        source=roots,
        stores=stores,
    )

    ref = result.evaluation.ref
    recipe = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert recipe is not None
    ranks = [
        node["op_spec"]["parameters"]
        for node in derived_nodes(recipe.body["tree"])
        if node["op_spec"]["verb"] == "rank"
    ]
    assert [rank["rolling"]["population"] for rank in ranks] == [
        [{"spec_id": spec_id, "bindings": {}} for spec_id in sorted((AID, POPULATION))]
    ] * 2
    assert _latest(result) == ("2021", "half1")


def _recipient_frame(stat_var: str, series: dict[str, tuple[str, ...]]) -> Frame:
    rows = [
        {
            "stat_var": stat_var,
            "financingRecipient": recipient,
            "origin": "country/DEU",
            "time_period": year,
            "value": 1.0,
            "unit": "USDollar",
        }
        for recipient, years in series.items()
        for year in years
    ]
    return build_frame(role_keys=["financingRecipient", "origin"], rows=rows)


def test_a_filter_above_a_join_that_leaves_its_keys_to_the_engine_narrows_both_sides() -> None:
    """Three recipients of the right side stop at 2021, but the filter keeps Kenya alone, so
    they cannot hold the period back."""
    stores = Stores()
    both_years = ("2021", "2022")
    right = {
        "country/KEN": both_years,
        "country/NGA": ("2021",),
        "country/TZA": ("2021",),
        "country/UGA": ("2021",),
    }
    roots = source(
        stores,
        frames={
            (AID, AID_V1): _recipient_frame("dcid:Aid", {"country/KEN": both_years}),
            (POPULATION, POPULATION_V1): _recipient_frame("dcid:Other", right),
        },
    )
    tree = step(
        "filter",
        step("join", dataset(AID, AID_V1), dataset(POPULATION, POPULATION_V1)),
        predicates=[
            {"kind": "category_match", "column": "financingRecipient", "values": ["country/KEN"]},
            {
                "kind": "ordered_threshold",
                "column": "time_period",
                "op": "gte",
                "value": _LATEST_YEAR,
            },
        ],
    )

    result = run_analysis(
        AnalysisRequest.model_validate({"tree": tree, "rolling": "tree"}),
        source=roots,
        stores=stores,
    )

    assert _latest(result) == ("2022", "half1")


def test_derived_rolling_inputs_of_different_populations_refuse_without_rolling_tree() -> None:
    stores = Stores()
    roots, _, joined = _rolling_pair(stores)

    with pytest.raises(AnalysisRefused) as raised:
        _run(stores, joined, root_source=roots)
    assert raised.value.code is RefusalCode.ROLLING_POPULATIONS_DIFFER


def test_rolling_tree_leaves_a_tree_without_rolling_as_it_is() -> None:
    stores = Stores()
    summed = _run(
        stores, step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["destination"])
    )
    tree = step("rank", summed.evaluation.ref.model_dump(), rank_by=["destination"], limit=1)
    roots = source(stores)

    def ran(**fields: object):
        request = AnalysisRequest.model_validate({"tree": tree, **fields})
        return run_analysis(request, source=roots, stores=stores)

    plain, flagged = ran(), ran(rolling="tree")
    assert flagged.evaluation.tree == plain.evaluation.tree
    assert flagged.names == plain.names


def test_an_input_holding_several_readings_refuses_naming_the_call_that_takes_one() -> None:
    stores = Stores()
    tree = step(
        "quotient_of",
        {"ref": ref_of((AID, AID_V1), (POPULATION, POPULATION_V1))},
        dataset(POPULATION, POPULATION_V1),
    )

    with pytest.raises(SeveralMembers) as raised:
        _run(stores, tree)
    assert raised.value.fix == {
        "parameter": "data",
        "call": "fetch",
        "spec_ids": [AID, POPULATION],
    }


def test_a_ref_of_one_member_reads_as_that_member() -> None:
    stores = Stores()
    from_ref = _run(
        stores,
        step(
            "aggregate", {"ref": ref_of((AID, AID_V1))}, aggregation="sum", group_by=["destination"]
        ),
    )
    direct = _run(
        stores, step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["destination"])
    )

    assert from_ref.evaluation.ref == direct.evaluation.ref


@pytest.mark.parametrize(
    "rendering",
    [{"party_totals": False}, {"party_totals": False, "without_party_totals": True}],
    ids=["party-totals", "both-agreeing"],
)
def test_a_ref_naming_the_cut_as_party_totals_reads_as_without_party_totals(
    rendering: dict,
) -> None:
    def aggregate(rendering: dict) -> object:
        ref = ref_of((AID, AID_V1))
        ref["members"][0]["artifact"]["rendering"].update(rendering)
        tree = step("aggregate", {"ref": ref}, aggregation="sum", group_by=["destination"])
        return _run(Stores(), tree).names

    cut = aggregate({"without_party_totals": True})

    assert aggregate(rendering) == cut != aggregate({})


@pytest.mark.parametrize(
    ("bounds", "ceiling_kind"),
    [
        pytest.param(AnalysisBounds(max_nodes=2), "analysis_nodes", id="nodes"),
        pytest.param(AnalysisBounds(max_root_rows=7), "analysis_root_rows", id="root-rows"),
    ],
)
def test_a_tree_past_a_bound_refuses_before_it_computes(
    bounds: AnalysisBounds, ceiling_kind: str
) -> None:
    stores = Stores()

    with pytest.raises(AnalysisTooLarge) as raised:
        _run(stores, _PER_PERSON, bounds=bounds)
    assert raised.value.ceiling_kind == ceiling_kind
    assert stores.version_count() == 0


@pytest.mark.parametrize(
    ("recorded", "cap", "reads"),
    [
        pytest.param(True, 7, 0, id="recorded-counts-refuse-before-any-read"),
        pytest.param(False, 3, 1, id="unrecorded-counts-stop-at-the-first-frame-past"),
    ],
)
def test_root_rows_past_the_bound_refuse_before_reading_past_it(
    recorded: bool, cap: int, reads: int
) -> None:
    """Each root holds 4 rows."""
    stores = Stores()
    roots = source(stores, recorded_rows=recorded)

    with pytest.raises(AnalysisTooLarge) as raised:
        _run(stores, _PER_PERSON, root_source=roots, bounds=AnalysisBounds(max_root_rows=cap))

    assert raised.value.ceiling_kind == "analysis_root_rows"
    assert roots.reads == reads


def test_a_frame_past_the_output_rows_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    monkeypatch.setattr(computing, "MAX_OUTPUT_ROWS", 1)

    with pytest.raises(AnalysisTooLarge) as raised:
        _run(stores, _PER_PERSON)

    assert (raised.value.ceiling_kind, raised.value.cap) == ("analysis_output_rows", 1)
    assert stores.version_count() == 0


def test_a_join_past_its_row_bound_refuses() -> None:
    stores = Stores()
    tree = step(
        "join",
        dataset(AID, AID_V1),
        dataset(POPULATION, POPULATION_V1),
        on={"destination": "place"},
    )

    with pytest.raises(AnalysisRefused) as raised:
        _run(stores, tree, bounds=AnalysisBounds(max_join_rows=1))
    assert raised.value.code is RefusalCode.FRAME_TOO_LARGE


@pytest.mark.parametrize(
    ("word", "columns", "column"),
    [
        pytest.param("place", ["financingRecipient"], "observationAbout", id="place"),
        pytest.param(
            "destination", ["financingRecipient", "origin"], "financingRecipient", id="flow-axis"
        ),
        pytest.param("origin", ["financingRecipient", "origin"], "origin", id="column-itself"),
        pytest.param(
            "destination_type", ["financingRecipient"], "financingRecipient_type", id="types"
        ),
        pytest.param("place_type", ["observationAbout"], "observationAbout_type", id="place-types"),
        pytest.param("sector", ["financingRecipient"], "sector", id="other-words-pass"),
    ],
)
def test_a_role_word_names_its_column(word: str, columns: list[str], column: str) -> None:
    assert column_for(word, columns, parameter="group_by") == column


def test_a_role_two_columns_fill_refuses_role_ambiguous() -> None:
    with pytest.raises(AnalysisRefused) as raised:
        column_for("destination", ["financingRecipient", "recipient"], parameter="group_by")
    assert raised.value.code is RefusalCode.ROLE_AMBIGUOUS


def test_a_tree_past_its_node_bound_refuses_at_the_first_node_over_it() -> None:
    """Nodes are counted as the plan walks, so the refusal names the first node past the bound
    and no derived root after it has its recipe read."""
    stores = Stores()
    summed = step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["destination"])
    derived = _run(stores, summed).evaluation.ref.model_dump()
    roots = source(stores)
    read: list[dict] = []
    held = roots.recipe

    def recipe(**pair: str):
        read.append(pair)
        return held(**pair)

    roots.recipe = recipe  # ty: ignore[invalid-assignment]

    with pytest.raises(AnalysisTooLarge) as raised:
        _run(
            stores,
            step("quotient_of", derived, derived, on={"destination": "destination"}),
            root_source=roots,
            bounds=AnalysisBounds(max_nodes=2),
        )

    assert (raised.value.count, raised.value.cap) == (3, 2)
    assert len(read) == 1


_LATEST = {"anchor": "latest", "offset": 0}
_A_YEAR_BACK = {"anchor": "latest", "offset": -1}


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({"window_start": None, "window_end": _LATEST}, id="one-sided-window"),
        pytest.param(
            {"window_start": {"anchor": "latest", "offset": "one"}, "window_end": _LATEST},
            id="offset-not-an-integer",
        ),
        pytest.param(
            {"rolling": [], "window_start": _A_YEAR_BACK, "window_end": _LATEST},
            id="rolling-not-an-object",
        ),
        pytest.param(
            {"window_start": _A_YEAR_BACK, "window_end": _LATEST, "predicates": ["gte"]},
            id="predicate-not-an-object",
        ),
    ],
)
def test_a_rolling_argument_of_the_wrong_shape_refuses_op_spec_invalid(arguments: dict) -> None:
    stores = Stores()
    tree = step("growth", dataset(AID, AID_V1), entity_by=["destination"], **arguments)

    with pytest.raises(AnalysisRefused) as raised:
        _run(stores, tree)

    assert raised.value.code is RefusalCode.OP_SPEC_INVALID


_ROLLING_LATEST = {"anchor": "latest", "offset": 0, "rule": "half1"}


def _growth_with(**arguments: object) -> dict:
    return step("growth", dataset(AID, AID_V1), entity_by=["destination"], **arguments)


def _growth_from(start: dict) -> dict:
    return _growth_with(window_start=start, window_end=_LATEST)


_THRESHOLD = {"kind": "ordered_threshold", "column": "time_period", "op": "gte"}


def _filter_with(**threshold: object) -> dict:
    predicate = {**_THRESHOLD, **threshold}
    return step("filter", dataset(AID, AID_V1), predicates=[predicate])


@pytest.mark.parametrize(
    ("tree", "at"),
    [
        pytest.param(
            _growth_from({**_A_YEAR_BACK, "rule": "half1"}), "window_start", id="rule-stated"
        ),
        pytest.param(_growth_from({"anchor": "latest"}), "window_start", id="no-offset"),
        pytest.param(_growth_from({"anchor": "latest", "offset": 1}), "window_start", id="forward"),
        pytest.param(
            _filter_with(value={**_A_YEAR_BACK, "rule": "half1"}),
            "predicates.0.value",
            id="threshold-rule-stated",
        ),
        pytest.param(
            _growth_with(
                window_start="2021",
                window_end=None,
                rolling={"window_end": {"anchor": "latest", "offset": 0}},
            ),
            "rolling.window_end",
            id="overlay-without-rule",
        ),
        pytest.param(
            _growth_with(
                window_start="2021",
                window_end="2022",
                rolling={"window_end": {"anchor": "latest", "rule": "half1"}},
            ),
            "rolling.window_end",
            id="overlay-without-offset",
        ),
        pytest.param(
            _growth_with(
                window_start=_A_YEAR_BACK,
                window_end=_LATEST,
                rolling={"window_end": _ROLLING_LATEST},
            ),
            "rolling.window_end",
            id="relative-bound-the-overlay-names",
        ),
        pytest.param(
            _growth_with(
                window_start=_A_YEAR_BACK, window_end=_LATEST, rolling={"window_end": "latest"}
            ),
            "rolling.window_end",
            id="relative-bound-beside-a-non-object-overlay-entry",
        ),
        pytest.param(
            _filter_with(value=_A_YEAR_BACK, rolling=_ROLLING_LATEST),
            "predicates.0",
            id="relative-threshold-beside-rolling",
        ),
        pytest.param(
            _filter_with(column="value", value=_A_YEAR_BACK),
            "predicates.0",
            id="relative-threshold-off-time-period",
        ),
    ],
)
def test_a_rolling_argument_the_engines_models_refuse_names_where(tree: dict, at: str) -> None:
    """A period given as an object is a `RelativeYear`, `{anchor: "latest", offset: n}` with
    `n <= 0` and no rule, and an overlay entry is a `RollingRef`. A relative year lifts into
    the overlay only where the op-spec's rules take one, so nothing the caller stated is
    overwritten."""
    stores = Stores()

    with pytest.raises(AnalysisRefused) as raised:
        _run(stores, tree)

    assert raised.value.code is RefusalCode.OP_SPEC_INVALID
    assert isinstance(raised.value.__cause__, ParameterInvalid)
    assert raised.value.__cause__.at == at


@pytest.mark.parametrize(
    ("verb", "arguments", "at"),
    [
        pytest.param(
            "aggregate",
            {"aggregation": "sum", "group_by": ["destination"], "window_start": _A_YEAR_BACK},
            "window_start",
            id="window-bound",
        ),
        pytest.param(
            "aggregate",
            {"aggregation": "sum", "predicates": [{**_THRESHOLD, "value": _A_YEAR_BACK}]},
            "predicates.0.value",
            id="threshold",
        ),
    ],
)
def test_a_relative_year_where_the_verb_declares_no_period_refuses_before_any_read(
    verb: str, arguments: dict, at: str
) -> None:
    """A relative year lifts into the overlay only where the verb's op-spec declares the
    period it stands in for."""
    stores = Stores()
    roots = source(stores)

    with pytest.raises(AnalysisRefused) as raised:
        _run(stores, step(verb, dataset(AID, AID_V1), **arguments), root_source=roots)

    assert raised.value.code is RefusalCode.OP_SPEC_INVALID
    assert isinstance(raised.value.__cause__, ParameterInvalid)
    assert raised.value.__cause__.at == at
    assert roots.reads == 0


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        pytest.param("latest", TypeError, id="non-object"),
        pytest.param(_ROLLING_LATEST, ValueError, id="a-rolling-reference"),
    ],
)
def test_an_overlay_entry_beside_a_relative_bound_is_refused_at_the_entry(
    entry: object, error: type[Exception]
) -> None:
    tree = _growth_with(
        window_start=_A_YEAR_BACK, window_end=_LATEST, rolling={"window_end": entry}
    )

    with pytest.raises(AnalysisRefused) as raised:
        _run(Stores(), tree)

    assert raised.value.code is RefusalCode.OP_SPEC_INVALID
    invalid = raised.value.__cause__
    assert isinstance(invalid, ParameterInvalid) and invalid.at == "rolling.window_end"
    assert type(invalid.error) is error


def test_an_overlay_entry_stating_the_frame_grammars_rule_runs() -> None:
    """A rolling overlay entry is a `RollingRef`, which states `rule: "half1"` as every
    entry dfo-ai's compiler writes does. The rule is in the `ops_` hash, so the entry runs,
    where a rule in a relative year written in place of a period is refused."""
    tree = _growth_with(
        window_start="2021", window_end="2022", rolling={"window_end": _ROLLING_LATEST}
    )

    evaluation = _run(Stores(), tree).evaluation

    assert evaluation.ref.spec_id.startswith("ops_")


@pytest.mark.parametrize("accepted", [False, True], ids=["unmarked", "owner-accepted"])
def test_a_stored_recipe_whose_rolling_entry_does_not_parse_is_refused_recipe_frozen(
    accepted: bool,
) -> None:
    """The verdict is read before the tree is checked, so a body whose rolling entry does not
    parse is no recipe the runner walks (`body_unreadable`), and a run refuses it
    `recipe_frozen`, which no retry clears, marked by its owner or not."""
    stores = Stores()
    ref = _run(stores, _growth_with(window_start=_A_YEAR_BACK, window_end=_LATEST)).evaluation.ref
    strip_rolling_rule(stores, spec_id=ref.spec_id, content_version=ref.content_version)
    if accepted:
        record = stores.recipe_store.read_recipe(
            spec_id=ref.spec_id, content_version=ref.content_version
        )
        assert record is not None
        with stores.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
                ({**record.body, "frozen": "unreproducible"}, ref.spec_id),
            )

    with pytest.raises(RecipeFrozen) as raised:
        _run(stores, ref.model_dump())

    assert (raised.value.code, raised.value.spec_id) == ("recipe_frozen", ref.spec_id)


def _relative_bound_stored(parameters: dict) -> None:
    """Put a relative year back in `window_start`, where the door lifted it from, and drop
    its overlay entry."""
    parameters["window_start"] = _A_YEAR_BACK
    del parameters["rolling"]["window_start"]


def _relative_threshold_stored(parameters: dict) -> None:
    """Put a relative year back in the threshold's `value` and drop the predicate's
    `rolling`."""
    (predicate,) = parameters["predicates"]
    predicate["value"] = _A_YEAR_BACK
    del predicate["rolling"]


@pytest.mark.parametrize(
    ("tree", "stored_relative"),
    [
        pytest.param(
            _growth_with(window_start=_A_YEAR_BACK, window_end=_LATEST),
            _relative_bound_stored,
            id="window-bound",
        ),
        pytest.param(_filter_with(value=_A_YEAR_BACK), _relative_threshold_stored, id="threshold"),
    ],
)
def test_a_stored_recipe_holding_a_relative_year_is_refused_recipe_frozen(
    tree: dict, stored_relative: Callable[[dict], None]
) -> None:
    """Only a request states a relative year, so a stored op-spec holding one as a window
    bound or threshold is no recipe the runner walks (`body_unreadable`), and a run refuses
    it `recipe_frozen`."""
    stores = Stores()
    ref = _run(stores, tree).evaluation.ref
    record = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert record is not None
    body = copy.deepcopy(dict(record.body))
    stored_relative(body["tree"]["op_spec"]["parameters"])
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
            (body, ref.spec_id),
        )

    assert replay_verdict(body) == Frozen(FrozenReason.BODY_UNREADABLE)
    with pytest.raises(RecipeFrozen) as raised:
        _run(stores, ref.model_dump())

    assert (raised.value.code, raised.value.spec_id) == ("recipe_frozen", ref.spec_id)


@pytest.mark.parametrize(
    "root_source",
    [
        pytest.param(
            lambda stores: LiveRootSource(deps=Unwired("deps"), recipes=stores.recipe_store),
            id="analysis-door",
        ),
        pytest.param(
            lambda stores: StoredRootSource(
                snapshot_reader=stores.snapshot_reader,
                artifact_store=stores.artifact_store,
                recipes=stores.recipe_store,
                now=lambda: stores.now,
                frame1_max_bytes=DEFAULT_FRAME1_DECODE_MAX_BYTES,
            ),
            id="recipe-replay",
        ),
    ],
)
def test_a_root_source_reads_a_stored_recipe_whose_rolling_entry_does_not_parse_as_stored(
    root_source: Callable[[Stores], RootSource],
) -> None:
    """A source leaves the body to the verdict, which the run reads first."""
    stores = Stores()
    ref = _run(stores, _growth_with(window_start=_A_YEAR_BACK, window_end=_LATEST)).evaluation.ref
    strip_rolling_rule(stores, spec_id=ref.spec_id, content_version=ref.content_version)
    record = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert record is not None

    read = root_source(stores).recipe(spec_id=ref.spec_id, content_version=ref.content_version)

    assert read == record.body


def test_null_predicates_beside_a_rolling_window_refuse_op_spec_invalid() -> None:
    stores = Stores()
    tree = _growth_with(window_start=_A_YEAR_BACK, window_end=_LATEST, predicates=None)

    with pytest.raises(AnalysisRefused) as raised:
        _run(stores, tree)

    assert raised.value.code is RefusalCode.OP_SPEC_INVALID


def test_a_null_rolling_overlay_reads_as_none_given() -> None:
    stores = Stores()
    bounds = {"window_start": _A_YEAR_BACK, "window_end": _LATEST}
    tree = step("growth", dataset(AID, AID_V1), entity_by=["destination"], **bounds)

    with_null = _run(stores, {**tree, "arguments": {**tree["arguments"], "rolling": None}})

    assert with_null.names == _run(stores, tree).names


def test_a_step_the_engine_could_not_build_leaves_the_frame_without_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = computing.evaluate

    def without_steps(*args, **kwargs):
        evaluation = built(*args, **kwargs)
        steps = tuple(dataclasses.replace(one, step=None) for one in evaluation.steps)
        return dataclasses.replace(evaluation, steps=steps)

    monkeypatch.setattr(computing, "evaluate", without_steps)
    stores = Stores()

    result = _run(stores, _PER_PERSON)

    assert _stored_steps(stores, result) is None


class _PopulationSumRefused(FakeRootSource):
    """`FakeRootSource` reading every population root with a sum the datasets door refused."""

    def resolve(self, root, *, latest, trace_id, path_words=None):
        resolved = super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)
        if root.spec_id != POPULATION:
            return resolved
        refused = {"axis": "stat_var", "precondition": "no_summable_axis"}
        return dataclasses.replace(resolved, sum_refused=refused)


def _two_stat_var_aid_frame() -> Frame:
    rows = [
        {
            "stat_var": stat_var,
            "financingRecipient": "country/KEN",
            "financingRecipient_party_kind": "party",
            "origin": "country/DEU",
            "time_period": "2021",
            "value": 1.0,
            "unit": "USDollar",
        }
        for stat_var in ("dcid:Amount_A", "dcid:Amount_B")
    ]
    return build_frame(
        role_keys=["financingRecipient", "financingRecipient_party_kind", "origin"], rows=rows
    )


@pytest.mark.parametrize(
    ("data", "summed_read"),
    [
        pytest.param(
            step(
                "rank",
                dataset(AID, AID_V2),
                rank_by=["financingRecipient"],
                aggregation="sum",
                window_start="1990",
                window_end="1991",
            ),
            False,
            id="an-empty-window",
        ),
        pytest.param(
            step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["origin"]),
            True,
            id="another-root-s-stat-vars",
        ),
    ],
)
def test_a_refused_sum_is_named_only_on_a_refusal_of_the_root_it_belongs_to(
    data: dict, summed_read: bool
) -> None:
    """The population's sum was refused. A refusal of the aid side, for an empty window over
    one StatVar or for another aid frame's two StatVars, names no refused sum; the second
    names the summed read of the aid root, whose StatVars it is about."""
    stores = Stores()
    roots = source(
        stores,
        frames={
            (AID, AID_V1): _two_stat_var_aid_frame(),
            (AID, AID_V2): aid_frame(),
            (POPULATION, POPULATION_V1): population_frame(),
        },
    )
    roots.__class__ = _PopulationSumRefused
    tree = step(
        "quotient_of",
        data,
        dataset(POPULATION, POPULATION_V1),
        on={"financingRecipient": "observationAbout"},
    )

    with pytest.raises(AnalysisRefused) as refused:
        _run(stores, tree, root_source=roots)

    assert refused.value.code is RefusalCode.STAT_VAR_UNRESOLVED
    assert "groupby_refused" not in refused.value.refusal.fix
    assert ("groupby" in refused.value.refusal.fix) is summed_read
