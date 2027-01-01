"""Recompute the rows of a native derived version from its saved inputs and periods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from dfo_analysis_engine.definition.lines import output_lines
from dfo_apis.datasets.analysis.builds.build import derived_rows, evaluate_derived
from dfo_apis.datasets.analysis.builds.frame_facts import FrameFacts
from dfo_apis.datasets.analysis.builds.input_measures import measured
from dfo_apis.datasets.analysis.builds.inputs_again import compares_amounts, read_inputs_again
from dfo_apis.datasets.analysis.builds.resolved_periods import Recorded
from dfo_apis.datasets.analysis.builds.shared_series import unlisted_series
from dfo_apis.datasets.analysis.builds.step_kinds import checks_amounts
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, StoredInputs
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import derived_request, growth_inputs

if TYPE_CHECKING:
    from dfo_apis.datasets.analysis.runner.computing import Computed, Permit
    from dfo_apis.datasets.analysis.runner.requests import AnalysisBounds
    from dfo_apis.datasets.serving.builds.build import BuildServices
    from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
    from dfo_apis.stores.database.v2_versions import Version


@dataclass(frozen=True)
class Reproduced:
    version_id: str
    rows_sha256: str


def reproduce(
    version: Version,
    *,
    inputs: StoredInputs,
    deps: DefinitionDeps,
    services: BuildServices,
    bounds: AnalysisBounds,
    permit: Permit,
    trace_id: str | None,
) -> Reproduced:
    """Compute an exact stored calculation without building, writing or resolving newer inputs."""
    definition = inputs.definition(version.dataset_id)
    if "steps" not in definition or definition["inputs"].keys() != version.inputs.keys():
        raise InputUnreadable("the derived version lacks its definition or recorded inputs")
    versions = inputs.below(version)
    lines = inputs.lines(versions)
    recorded = Recorded.of(version)
    if any(name not in recorded.growth_from for name, *_ in growth_inputs(definition)):
        raise InputUnreadable("the derived version lacks a recorded growth start")
    request = derived_request(
        definition,
        versions=versions,
        lines=lines,
        growth_from=recorded.growth_from,
        period=recorded.period,
        counts_pairs=True,
    )
    if request.anchor_roots:
        raise InputUnreadable("the derived version lacks its recorded latest period")
    source = StoredVersions(
        stored_inputs=inputs,
        reads=services.reads,
        enrichment=deps.enrichment,
        groupby_index=deps.code_index,
        deadline=deps.deadline,
        recorded_years=recorded.years_reported,
        recorded_left_out=recorded.left_out,
        release=version.release,
        checks_codes=checks_amounts(definition["steps"]),
        strict_replay=True,
    ).reading(definition, lines=lines, period=recorded.period)
    ledger = deps.materialise_ledger
    read_inputs_again(source, definition, versions, permit=permit, ledger=ledger, bounds=bounds)
    unlisted = None
    if compares_amounts(definition, versions, inputs=inputs):
        refs = frozenset().union(
            *(inputs.variables_under(each.version_id) for each in versions.values())
        )
        unlisted = (
            unlisted_series(refs, index=deps.code_index, graph=deps.graph, deadline=deps.deadline)
            or {}
        )

    def compare_rows(computed: Computed[FrameFacts]) -> Reproduced:
        _, digest, _, version_id = derived_rows(
            computed.evaluation,
            dataset_id=version.dataset_id,
            source=source,
            versions=versions,
            recorded=recorded,
            growth_from=recorded.growth_from,
            columns=output_lines(definition, lines).names,
        )
        return Reproduced(version_id=version_id, rows_sha256=digest)

    return evaluate_derived(
        request,
        source=source,
        deps=deps,
        measured_inputs={
            name: measured(each, inputs=inputs, index=deps.code_index)
            for name, each in versions.items()
        },
        unlisted=unlisted,
        permit=permit,
        ledger=ledger,
        bounds=bounds,
        trace_id=trace_id,
        then=compare_rows,
    )
