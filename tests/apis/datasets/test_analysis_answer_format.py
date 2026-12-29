"""The format of a stored answer follows the members of its body."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from dfo_apis.datasets.analysis.runner import computing
from dfo_apis.datasets.analysis.runner.answers import run_analysis
from dfo_apis.datasets.analysis.runner.requests import AnalysisRequest
from tests.apis.datasets._analysis_doubles import AID, AID_V1, Stores, dataset, source, step

# The member paths of a stored answer body, for the format named beside them. Re-pin both together
# when a body gains or loses a member.
_PINNED_FORMAT = "analysis_answer/17"
_PINNED_MEMBERS = {
    "/derived_roots",
    "/execution_identity",
    "/execution_identity/engine_version",
    "/execution_identity/frame_grammar_version",
    "/execution_identity/reduction_policy_version",
    "/frame_content_version",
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
    "/role_keys",
    "/rows",
    "/stat_var_count",
    "/stat_vars_summed",
    "/status",
    "/time",
    "/time/absent",
    "/time/absent_count",
    "/time/contiguous",
    "/time/end",
    "/time/kind",
    "/time/start",
    "/warnings",
}


def _member_paths(node: object, prefix: str = "") -> Iterator[str]:
    """The path of every JSON member in `node`: names joined by `/`, a list's entries as `[]`."""
    if isinstance(node, Mapping):
        for name, member in node.items():
            path = f"{prefix}/{name}"
            yield path
            yield from _member_paths(member, path)
    elif isinstance(node, list):
        for entry in node:
            yield from _member_paths(entry, f"{prefix}/[]")


def test_the_answer_format_is_bumped_when_the_members_of_an_answer_body_change() -> None:
    stores = Stores()
    tree = step("aggregate", dataset(AID, AID_V1), aggregation="sum", group_by=["destination"])
    result = run_analysis(
        AnalysisRequest.model_validate({"tree": tree}),
        source=source(stores),
        stores=stores.analysis(),
    )

    members = set(_member_paths(result.body()))

    assert (computing.ANSWER_FORMAT, members) == (_PINNED_FORMAT, _PINNED_MEMBERS), (
        "The members of a stored answer body changed, or the format was bumped alone. Raise "
        "`computing.ANSWER_FORMAT` (and its comment) when they change, then re-pin both."
    )
