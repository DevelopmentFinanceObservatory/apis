"""The derived inputs of a build computed again, for what their rows add up.

Each step states what its values add up, by which the evaluation tells what the last one counts
twice (`dfo_analysis_engine.run.amounts`). A derived version stores no such statement, so before a
tree that adds values, or reads a dataset of two measures, is priced, each derived input is
computed once more from its own definition and recorded inputs, under a reservation of its own
(`read_inputs_again`). Where that cannot be done, what the input's values add up is not known, and
the evaluation says that it could not be checked.

A tree that adds nothing is not checked, so a filter over an input that itself counts an amount
twice gives a version with no warning, though the input's version has one. Such a tree has only the
inputs computed again that rest on two measures of one dataset, or may, where a definition is gone.

A change over an input that is a sum states the members the sum adds in one of its two years alone
(`one_year_members`), which the stored rows do not tell. The rows that such an input adds are kept
from its computation (`Shared.sums`). Where nothing else asks for it, that is a run apart, which
leaves the figures and the cautions of the calculation as they are.

A sum that lists the members beside one it leaves out gives rows that do not say who is missing, and
a step that adds them up is judged by it (`dfo_analysis_engine.verbs.leave_out.judge_dropped`). So
what each input left out is kept from its computation too (`Shared.left_out`), in the same way.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_apis.datasets.admission.ledger import ByteLedger, CapacityOverCeiling
from dfo_apis.datasets.analysis.builds.absent_codes import (
    ComputedTree,
)
from dfo_apis.datasets.analysis.builds.findings import (
    left_out_totals,
)
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.resolved_periods import Recorded
from dfo_apis.datasets.analysis.builds.run import ComputedAgain, Shared
from dfo_apis.datasets.analysis.builds.step_kinds import (
    checks_amounts,
    keeps_rows,
)
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, StoredInputs
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
    calculation_plan,
    growth_inputs,
    reads_two_roots,
)
from dfo_apis.datasets.analysis.runner.computing import (
    DEFAULT_BOUNDS,
    Permit,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisTooLarge,
)
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.datasets.serving.reads.changed_sums import added_inputs, changed_inputs, is_a_sum
from dfo_apis.stores.database.stored_facts import (
    CALCULATION_RULES,
    build_facts,
)
from dfo_apis.stores.database.v2_versions import (
    Version,
)
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError

logger = logging.getLogger(__name__)


def compares_amounts(
    definition: Mapping[str, Any], versions: Mapping[str, InputVersion], *, inputs: StoredInputs
) -> bool:
    """Whether a step of `definition` over `versions` checks what the values it combines add
    up. A difference from a difference adds."""
    steps = definition["steps"]
    return checks_amounts(steps) or (
        any(step["op"] == "compare" for step in steps)
        and any(inputs.subtracts(version.version_id) for version in versions.values())
    )


def read_inputs_again(
    source: StoredVersions,
    definition: Mapping[str, Any],
    versions: Mapping[str, InputVersion],
    *,
    permit: Permit = nullcontext,
    ledger: ByteLedger | None = None,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
) -> None:
    """Compute each derived version among `versions` again from its definition and the inputs it
    recorded, for what its rows add up. That is every one where a step of `definition` checks it,
    and otherwise only those that rest on two measures of one dataset, or may, where a definition is
    gone. Each run holds `permit` of its own price. A version whose run cannot be made is left out,
    so what its rows add up is not known, and the result says that it could not be checked. The rows
    of the sums that a `growth` of `definition` reads are kept too (`Shared.sums`), and the members
    that the sums behind each input left out (`Shared.left_out`)."""
    summed = _summed(source, changed_inputs(definition["steps"]), versions)
    _read_amounts(
        source, definition, versions, summed=summed, permit=permit, ledger=ledger, bounds=bounds
    )
    _read_sums(source, summed, permit=permit, ledger=ledger, bounds=bounds)
    _read_left_out(source, versions, permit=permit, ledger=ledger, bounds=bounds)


def _read_left_out(
    source: StoredVersions,
    versions: Mapping[str, InputVersion],
    *,
    permit: Permit,
    ledger: ByteLedger | None,
    bounds: AnalysisBounds,
) -> None:
    """Keep the members left out of each of `versions` that a sum left any out of. One that no run
    has computed again is computed as `_read_sums` does. A strict replay proves the rows of a
    version alone and judges none of its steps, so it needs none."""
    if source.strict_replay:
        return
    inputs = source.stored_inputs
    for version_id in sorted({version.version_id for version in versions.values()}):
        version = source.version(version_id)
        if (
            version_id in source.shared.left_out
            or not version.inputs
            or not any(
                build_facts(each.facts).left_out
                or any("leave_out" in step for step in inputs.steps_of(each.dataset_id) or ())
                for each in inputs.under(version_id)
                if each.inputs
            )
        ):
            continue
        apart = replace(source, shared=Shared())
        named = InputVersion(dataset_id=version.dataset_id, version_id=version_id)
        _read_again(apart, {"": named}, summed=(), permit=permit, ledger=ledger, bounds=bounds)
        source.shared.left_out[version_id] = apart.shared.left_out.get(version_id)


def _summed(
    source: StoredVersions, names: Collection[str], versions: Mapping[str, InputVersion]
) -> frozenset[str]:
    """The versions of the inputs `names` that are derived ones and sums, or may be."""
    inputs = source.stored_inputs
    return frozenset(
        version_id
        for name in names
        if inputs.version(version_id := versions[name].version_id).inputs
        and is_a_sum(version_id, version=inputs.version, steps_of=inputs.steps_of) is not False
    )


def _read_sums(
    source: StoredVersions,
    summed: Collection[str],
    *,
    permit: Permit,
    ledger: ByteLedger | None,
    bounds: AnalysisBounds,
) -> None:
    """Keep the rows of the sums that each of the versions `summed` is. One that no run has computed
    again is computed over records of its own, by which no step of the calculation is judged."""
    for version_id in sorted(set(summed) - source.shared.sums.keys()):
        apart = replace(source, shared=Shared())
        version = source.version(version_id)
        named = {"": InputVersion(dataset_id=version.dataset_id, version_id=version_id)}
        _read_again(apart, named, summed={version_id}, permit=permit, ledger=ledger, bounds=bounds)
        source.shared.sums[version_id] = apart.shared.sums.get(version_id)
        source.shared.left_out[version_id] = apart.shared.left_out.get(version_id)


def _read_amounts(
    source: StoredVersions,
    definition: Mapping[str, Any],
    versions: Mapping[str, InputVersion],
    *,
    summed: Collection[str],
    permit: Permit,
    ledger: ByteLedger | None,
    bounds: AnalysisBounds,
) -> None:
    """`read_inputs_again` for what the rows add up. The runs keep the rows of the sums `summed`."""
    if compares_amounts(definition, versions, inputs=source.stored_inputs):
        source.compares = source.compares or reads_two_roots(definition)
        _read_again(source, versions, summed=summed, permit=permit, ledger=ledger, bounds=bounds)
        return
    # No step adds, and what one takes away holds no difference, so nothing is checked. A value
    # can still rest on two measures of a dataset that its input was made from, or may be made
    # from where a definition is gone.
    ids = [version.version_id for version in versions.values()]
    mixing = {composite.provenance for composite in source.stored_inputs.may_mix(ids)}
    spliced = {
        name: each
        for name, each in versions.items()
        if mixing
        and (
            (read := source.stored_inputs.spliced(each.version_id)).base_gone
            or any(one.composite.provenance in mixing for one in read.reads)
        )
    }
    if spliced:
        _read_again(source, spliced, summed=summed, permit=permit, ledger=ledger, bounds=bounds)
    for version in versions.values():
        if version.version_id not in source.shared.computed_again:
            source.shared.computed_again[version.version_id] = None
            source.run.not_read_again.add(version.version_id)


def _read_again(
    source: StoredVersions,
    versions: Mapping[str, InputVersion],
    *,
    summed: Collection[str],
    permit: Permit,
    ledger: ByteLedger | None,
    bounds: AnalysisBounds,
) -> None:
    for version_id in sorted({version.version_id for version in versions.values()}):
        if version_id in source.shared.computed_again or not source.version(version_id).inputs:
            continue
        try:
            again = _computed_again(
                source,
                source.version(version_id),
                states_sums=version_id in summed,
                permit=permit,
                ledger=ledger,
                bounds=bounds,
            )
            source.shared.computed_again[version_id] = again
            if version_id in summed:
                source.shared.sums[version_id] = None if again is None else again.sums or None
            source.shared.left_out[version_id] = {} if again is None else again.left_out
        except (
            AnalysisRefused,
            AnalysisTooLarge,
            CapacityOverCeiling,
            DefinitionNotBuildable,
            InputUnreadable,
            RollupNotSummableError,
        ) as exc:
            if source.strict_replay:
                raise
            if version_id in summed:
                source.shared.sums[version_id] = None
            source.shared.left_out[version_id] = None
            logger.warning(
                "What the rows of %s add up is not known: %s", version_id, type(exc).__name__
            )


def _computed_again(
    built: StoredVersions,
    version: Version,
    *,
    states_sums: bool,
    permit: Permit,
    ledger: ByteLedger | None,
    bounds: AnalysisBounds,
) -> ComputedAgain | None:
    """`version`, an input of what `built` reads, computed over a separate source, with the rows of
    the sums it is where it `states_sums`. `None` where each of its rows is the one amount it counts.

    Raises:
        InputUnreadable: It, or a sum that it adds, cannot be computed again.
    """
    if build_facts(version.facts).rules != CALCULATION_RULES:
        raise InputUnreadable(f"version {version.version_id} was made under other build rules")
    versions = built.stored_inputs.below(version)
    definition, lines = built.stored_inputs.calculation(version)
    steps = definition["steps"]
    recorded = Recorded.of(version)
    source = replace(
        built.reading(definition, lines=lines, period=recorded.period),
        compares=True,
        release=version.release if built.strict_replay else built.release,
        recorded_years=recorded.years_reported,
        recorded_left_out=recorded.left_out,
        states_sums=states_sums,
    )
    summed = _summed(source, added_inputs(steps), versions) if states_sums else frozenset[str]()
    _read_again(source, versions, summed=summed, permit=permit, ledger=ledger, bounds=bounds)
    _read_sums(source, summed, permit=permit, ledger=ledger, bounds=bounds)
    if (
        len(versions) == 1
        and all(map(keeps_rows, steps))
        and not any(each.slots for each in lines.values())
        and not any(
            source.reads_total(built.version(each.version_id)) for each in versions.values()
        )
    ):
        [name] = versions
        below = versions[name].version_id
        read = not built.version(below).inputs or below in built.shared.computed_again
        if read and built.shared.computed_again.get(below) is None:
            return None
    if any(name not in recorded.growth_from for name, *_ in growth_inputs(definition)):
        raise InputUnreadable(f"version {version.version_id} records no growth start")
    plan = calculation_plan(
        definition,
        versions=versions,
        lines=lines,
        growth_from=recorded.growth_from,
        period=recorded.period,
    )
    if source.strict_replay and plan.anchors:
        raise InputUnreadable(f"version {version.version_id} records no latest period")
    return compute_plan(
        plan,
        source=source,
        permit=permit,
        ledger=ledger,
        bounds=bounds,
        memberships=replace(source.memberships, with_result=True),
        beside=built.held_bytes,
        then=lambda computed: ComputedAgain(
            frame=computed.evaluation.frame,
            amounts=computed.evaluation.amounts,
            tree=ComputedTree(computed.evaluation.tree, computed.roots),
            totals=left_out_totals(computed.evaluation.steps),
            cuts=source.run.cuts,
            sums=()
            if any(source.shared.sums[each] is None for each in summed)
            else computed.evaluation.sums,
            left_out=computed.evaluation.left_out,
        ),
    )


__all__ = [
    "compares_amounts",
    "read_inputs_again",
]
