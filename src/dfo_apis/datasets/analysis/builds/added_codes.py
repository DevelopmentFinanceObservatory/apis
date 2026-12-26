"""Finds the codes that the steps of a run lack where they add codes up (`absent_codes`).

A sum over codes that lacks one of them in a year is refused where their code system is declared
summable, and otherwise has a warning (`findings.CodesLacking`). The run keeps the rows that a sum
read (`run.CodeRows`). They are checked once the tree shows which of them its steps keep.
"""

from __future__ import annotations

from dataclasses import replace

from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds.absent_codes import (
    AbsentCodes,
    ComputedTree,
    LeftOut,
    SummedCodes,
    check_added_codes,
    differing_systems,
    rows_of_totals,
    summed_codes,
)
from dfo_apis.datasets.analysis.builds.findings import (
    left_out_totals,
)
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.summed_frames import (
    rows_under,
)
from dfo_apis.datasets.analysis.runner.computing import (
    Computed,
)


def codes_lacking(
    source: StoredVersions, computed: Computed, *, chooses: bool = False
) -> AbsentCodes:
    """The codes that the steps of `computed`, and the totals they read (`Run.total_rows`), lack
    where they add codes up (`absent_codes`), in the rows they keep alone. `chooses` says that
    a step chooses rows by their values. A row it cut off may rest on a group total, so no group
    total is taken as left out. A calculation among the inputs that could not be computed again
    (`inputs_again`) is not checked, and the check of its amounts says so.

    Raises:
        RollupNotSummableError: A total lacks a code of a system that is declared summable.
    """
    tree = ComputedTree(computed.evaluation.tree, computed.roots)
    added, missed = summed_codes(tree, stored=source.shared.tree_of)
    source.run.codes_checked = frozenset(
        version_id
        for version_id, again in source.shared.computed_again.items()
        if again is not None and version_id not in missed
    )
    left_out = None if chooses else _totals_left_out(source, computed.evaluation)
    absent = AbsentCodes()
    kept = rows_of_totals(tree)
    for version_id, totals in source.run.total_rows.items():
        for read in totals.values():
            assert source.groupby_index is not None
            codes = differing_systems(read.resolved, source.groupby_index)
            ways = [source.of_members(way, read.frame) for way in kept.get(version_id, ())]
            absent |= check_added_codes(
                read.frame,
                [SummedCodes(added=codes, predicates=way) for way in ways],
                code_index=source.groupby_index,
                coverage=read.coverage,
                resolved=read.resolved,
                left_out=left_out,
            )
    for version_id, sums in added.items():
        reads = source.shared.code_rows.get(version_id, {})
        for read in reads.values():
            assert source.groupby_index is not None
            absent |= check_added_codes(
                read.frame if len(reads) == 1 else rows_under(read.frame, read.variables),
                [
                    replace(each, predicates=source.of_members(each.predicates, read.frame))
                    for each in sums
                ],
                code_index=source.groupby_index,
                coverage=read.coverage,
                resolved=read.resolved,
                left_out=left_out,
            )
    return absent


def _totals_left_out(source: StoredVersions, evaluation: Evaluation) -> LeftOut | None:
    """The group totals that the steps of `evaluation`, and those of the calculations it reads,
    left out of their sums, `None` where there are none or the rows it counts are not known."""
    parties = left_out_totals(evaluation.steps)
    for again in source.shared.computed_again.values():
        for role, totals in ({} if again is None else again.totals).items():
            parties[role] = parties.get(role, frozenset()) | totals
    amounts = evaluation.amounts
    if not parties or amounts is None or amounts.parts is None:
        return None
    parts = [*amounts.parts, *(part for each in amounts.divisors for part in each.parts)]
    return LeftOut(parties, parts)


__all__ = [
    "codes_lacking",
]
