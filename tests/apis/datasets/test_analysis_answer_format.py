"""The format of a stored answer follows the members of its body."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from typing import Any

from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_apis.datasets.analysis.runner import computing
from dfo_apis.datasets.analysis.runner.answers import run_analysis
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisRequest,
    AnalysisResult,
    ResolvedRoot,
    RootSource,
)
from tests.apis.datasets._analysis_doubles import (
    AID,
    AID_V1,
    AID_V2,
    CarryingRootSource,
    Stores,
    aid_frame,
    dataset,
    source,
    step,
)
from tests.apis.datasets.analysis.runner.test_analysis_reporters_summed import (
    _SUMMED as LEDGER_SUM,
)
from tests.apis.datasets.analysis.runner.test_analysis_reporters_summed import (
    _ledger_source as ledger_source,
)

# The member paths of stored answer bodies and of the move facts records of their frames, over the
# analyses below, for the format named beside them. Re-pin them together when either gains or
# loses a member.
_PINNED_FORMAT = "analysis_answer/17"
_PINNED_MEMBERS = {
    "/derived_roots",
    "/derived_roots/[]/base_content_version",
    "/derived_roots/[]/content_version",
    "/derived_roots/[]/spec_id",
    "/execution_identity",
    "/execution_identity/engine_version",
    "/execution_identity/frame_grammar_version",
    "/execution_identity/reduction_policy_version",
    "/frame_content_version",
    "/one_year_members",
    "/one_year_members/[]/end_is_latest",
    "/one_year_members/[]/frame",
    "/one_year_members/[]/frame/content_version",
    "/one_year_members/[]/frame/spec_id",
    "/one_year_members/[]/groups",
    "/one_year_members/[]/groups/[]/end_only",
    "/one_year_members/[]/groups/[]/end_only/amount",
    "/one_year_members/[]/groups/[]/end_only/count",
    "/one_year_members/[]/groups/[]/end_only/largest",
    "/one_year_members/[]/groups/[]/key",
    "/one_year_members/[]/groups/[]/key/origin",
    "/one_year_members/[]/groups/[]/start_only",
    "/one_year_members/[]/groups/[]/start_only/amount",
    "/one_year_members/[]/groups/[]/start_only/count",
    "/one_year_members/[]/groups/[]/start_only/largest",
    "/one_year_members/[]/groups/[]/start_only/largest/[]/amount",
    "/one_year_members/[]/groups/[]/start_only/largest/[]/member",
    "/one_year_members/[]/groups/[]/value_end",
    "/one_year_members/[]/groups/[]/value_start",
    "/one_year_members/[]/groups_compared",
    "/one_year_members/[]/groups_omitted",
    "/one_year_members/[]/role",
    "/one_year_members/[]/roots",
    "/one_year_members/[]/roots/[]/content_version",
    "/one_year_members/[]/roots/[]/spec_id",
    "/one_year_members/[]/unit",
    "/one_year_members/[]/window_end",
    "/one_year_members/[]/window_start",
    "/output_digest",
    "/ref",
    "/ref/format_version",
    "/ref/members",
    "/ref/members/[]/artifact",
    "/ref/members/[]/artifact/digest",
    "/ref/members/[]/artifact/rendering",
    "/ref/members/[]/artifact/rendering/bundle",
    "/ref/members/[]/artifact/rendering/format",
    "/ref/members/[]/artifact/rendering/layout",
    "/ref/members/[]/content_version",
    "/ref/members/[]/execution_identity",
    "/ref/members/[]/output_digest",
    "/ref/members/[]/parts",
    "/ref/members/[]/resolved_periods",
    "/ref/members/[]/resolved_periods/[]/anchor",
    "/ref/members/[]/resolved_periods/[]/offset",
    "/ref/members/[]/resolved_periods/[]/period",
    "/ref/members/[]/resolved_periods/[]/rule",
    "/ref/members/[]/roots",
    "/ref/members/[]/roots/[]/content_version",
    "/ref/members/[]/roots/[]/rendering",
    "/ref/members/[]/roots/[]/rendering/bundle",
    "/ref/members/[]/roots/[]/rendering/format",
    "/ref/members/[]/roots/[]/rendering/layout",
    "/ref/members/[]/roots/[]/spec_id",
    "/ref/members/[]/sentence",
    "/ref/members/[]/spec",
    "/ref/members/[]/spec/recipe",
    "/ref/members/[]/spec/recipe/normal_form_hash",
    "/ref/members/[]/spec/recipe/replay_key",
    "/ref/members/[]/spec/spec_id",
    "/resolved_periods",
    "/resolved_periods/[]/anchor",
    "/resolved_periods/[]/offset",
    "/resolved_periods/[]/period",
    "/resolved_periods/[]/rule",
    "/role_keys",
    "/rows",
    "/stat_var_count",
    "/stat_vars_summed",
    "/stat_vars_summed/[]/content_version",
    "/stat_vars_summed/[]/count",
    "/stat_vars_summed/[]/spec_id",
    "/status",
    "/time",
    "/time/absent",
    "/time/absent_count",
    "/time/contiguous",
    "/time/end",
    "/time/kind",
    "/time/start",
    "/warnings",
    "/warnings/[]/code",
    "/warnings/[]/message",
    "/warnings/[]/reporting_organisation_count",
    "/warnings/[]/severity",
}
_PINNED_RECORD_MEMBERS = {
    "/additive_across_entities",
    "/calls",
    "/calls/[]/arguments",
    "/calls/[]/arguments/aggregation",
    "/calls/[]/arguments/change",
    "/calls/[]/arguments/entity_by",
    "/calls/[]/arguments/rank_by",
    "/calls/[]/arguments/window_end",
    "/calls/[]/arguments/window_start",
    "/calls/[]/code",
    "/calls/[]/verb",
    "/composed_unit",
    "/dimensionless",
    "/facets_uniform",
    "/ordinal",
    "/periods",
    "/periods/complete_through",
    "/periods/count",
    "/periods/first",
    "/periods/last",
    "/roles",
    "/roles/[]/column",
    "/roles/[]/count",
    "/roles/[]/sum_over",
    "/rows",
    "/stat_vars",
    "/sum_all",
    "/summed_read",
    "/units",
    "/version",
}


def _member_paths(node: object, prefix: str = "") -> Iterator[str]:
    """The path of every JSON member in `node`: names joined by `/`, an array's entries as `[]`."""
    if isinstance(node, Mapping):
        for name, member in node.items():
            path = f"{prefix}/{name}"
            yield path
            yield from _member_paths(member, path)
    elif isinstance(node, list | tuple):
        for entry in node:
            yield from _member_paths(entry, f"{prefix}/[]")


class _SummedRootSource(CarryingRootSource):
    """A source whose roots each read a version that summed two variables of another version."""

    def resolve(self, *args: Any, **kwargs: Any) -> ResolvedRoot:
        return dataclasses.replace(
            super().resolve(*args, **kwargs),
            base_content_version=AID_V2,
            stat_vars_summed=("dcid:Amount_Grants", "dcid:Amount_Loans"),
            summed_count=2,
        )


def _answer(tree: dict[str, Any], stores: Stores, roots: RootSource) -> AnalysisResult:
    return run_analysis(
        AnalysisRequest.model_validate({"tree": tree}), source=roots, stores=stores.analysis()
    )


def _summed() -> AnalysisResult:
    """A sum over each recipient."""
    stores = Stores()
    tree = step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["destination"])
    return _answer(tree, stores, source(stores))


def _absolute_growth_over_a_sum() -> AnalysisResult:
    """The change of a donor's total, one of whose recipients has a figure in one year alone."""
    stores = Stores()
    frame = aid_frame(recipient_years={"country/KEN": ("2021",), "country/NGA": ("2021", "2022")})
    tree = step(
        "growth",
        step(
            "aggregate",
            dataset(AID, AID_V1),
            aggregation="sum",
            group_by=["origin", "time_period"],
        ),
        entity_by=["origin"],
        window_start="2021",
        window_end="2022",
        change="absolute",
    )
    return _answer(
        tree, stores, source(stores, frames={(AID, AID_V1): frame}, newest={AID: AID_V1})
    )


def _rolling_growth() -> AnalysisResult:
    """A growth whose window ends at the latest period."""
    stores = Stores()
    tree = step(
        "growth",
        dataset(AID, AID_V1),
        entity_by=["destination"],
        window_start={"anchor": "latest", "offset": -1},
        window_end={"anchor": "latest", "offset": 0},
    )
    return _answer(tree, stores, source(stores))


def _sum_of_a_summed_root() -> AnalysisResult:
    """A sum over a root whose version summed two variables, complete through its last year."""
    stores = Stores()
    held = source(stores)
    roots = _SummedRootSource(frames=held.frames, newest=held.newest, recipes=held.recipes)
    roots.carried = CarriedFacts(
        complete_through="2022", additive_across_entities=True, dimensionless=False
    )
    tree = step(
        "aggregate",
        dataset(AID, AID_V1),
        aggregation="sum",
        group_by=["destination", "time_period"],
    )
    return _answer(tree, stores, roots)


def _sum_over_reporters() -> AnalysisResult:
    """A sum that adds two reporting organisations, which raises a warning."""
    stores = Stores()
    return _answer(LEDGER_SUM, stores, ledger_source(stores))


def test_the_answer_format_is_bumped_when_the_members_of_an_answer_change() -> None:
    results = [
        _summed(),
        _absolute_growth_over_a_sum(),
        _rolling_growth(),
        _sum_of_a_summed_root(),
        _sum_over_reporters(),
    ]
    facts = [result.record.facts for result in results if result.record is not None]

    members = {path for result in results for path in _member_paths(result.body())}
    record_members = {path for stated in facts for path in _member_paths(stated)}

    assert len(facts) == len(results)
    assert (computing.ANSWER_FORMAT, members, record_members) == (
        _PINNED_FORMAT,
        _PINNED_MEMBERS,
        _PINNED_RECORD_MEMBERS,
    ), (
        "The members of a stored answer body or of its frame's move facts record changed, or the "
        "format was bumped alone. Raise `computing.ANSWER_FORMAT` (and its comment) when they "
        "change, then re-pin all three."
    )
