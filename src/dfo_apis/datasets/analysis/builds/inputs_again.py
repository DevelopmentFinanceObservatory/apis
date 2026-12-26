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
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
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
from dfo_apis.datasets.analysis.builds.resolved_periods import Recorded
from dfo_apis.datasets.analysis.builds.run import ComputedAgain
from dfo_apis.datasets.analysis.builds.step_kinds import (
    checks_amounts,
    keeps_rows,
)
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, StoredInputs
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
    derived_request,
    growth_inputs,
    reads_two_roots,
)
from dfo_apis.datasets.analysis.runner.computing import (
    Permit,
    compute_analysis,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisTooLarge,
)
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.stores.database.stored_facts import (
    BUILD_RULES,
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
) -> None:
    """Compute each derived version among `versions` again from its definition and the inputs it
    recorded, for what its rows add up. That is every one where a step of `definition` checks it,
    and otherwise only those that rest on two measures of one dataset, or may, where a definition is
    gone. Each run holds `permit` of its own price. A version whose run cannot be made is left out,
    so what its rows add up is not known, and the result says that it could not be checked."""
    if compares_amounts(definition, versions, inputs=source.stored_inputs):
        source.compares = source.compares or reads_two_roots(definition)
        _read_again(source, versions, permit=permit, ledger=ledger)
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
        _read_again(source, spliced, permit=permit, ledger=ledger)
    for version in versions.values():
        if version.version_id not in source.shared.computed_again:
            source.shared.computed_again[version.version_id] = None
            source.run.not_read_again.add(version.version_id)


def _read_again(
    source: StoredVersions,
    versions: Mapping[str, InputVersion],
    *,
    permit: Permit,
    ledger: ByteLedger | None,
) -> None:
    for version_id in sorted({version.version_id for version in versions.values()}):
        if version_id in source.shared.computed_again or not source.version(version_id).inputs:
            continue
        try:
            source.shared.computed_again[version_id] = _computed_again(
                source, source.version(version_id), permit=permit, ledger=ledger
            )
        except (
            AnalysisRefused,
            AnalysisTooLarge,
            CapacityOverCeiling,
            DefinitionNotBuildable,
            InputUnreadable,
            RollupNotSummableError,
        ) as exc:
            logger.warning(
                "What the rows of %s add up is not known: %s", version_id, type(exc).__name__
            )


def _computed_again(
    built: StoredVersions, version: Version, *, permit: Permit, ledger: ByteLedger | None
) -> ComputedAgain | None:
    """`version`, an input of what `built` reads, computed over a separate source. `None` where
    each of its rows is the one amount it counts."""
    if build_facts(version.facts).rules != BUILD_RULES:
        raise InputUnreadable(f"version {version.version_id} was made under other build rules")
    versions = built.stored_inputs.below(version)
    definition, lines = built.stored_inputs.calculation(version)
    steps = definition["steps"]
    recorded = Recorded.of(version)
    source = replace(
        built.reading(definition, lines=lines, period=recorded.period),
        compares=True,
        recorded_years=recorded.years_reported,
        recorded_left_out=recorded.left_out,
    )
    _read_again(source, versions, permit=permit, ledger=ledger)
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
    return compute_analysis(
        derived_request(
            definition,
            versions=versions,
            lines=lines,
            growth_from=recorded.growth_from,
            period=recorded.period,
        ),
        source=source,
        permit=permit,
        ledger=ledger,
        memberships=replace(source.memberships, with_result=True),
        beside=built.held_bytes,
        then=lambda computed: ComputedAgain(
            frame=computed.evaluation.frame,
            amounts=computed.evaluation.amounts,
            tree=ComputedTree(computed.evaluation.tree, computed.roots),
            totals=left_out_totals(computed.evaluation.steps),
            cuts=source.run.cuts,
        ),
    )


__all__ = [
    "compares_amounts",
    "read_inputs_again",
]
