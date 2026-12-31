"""The series that a `latest` read leaves out of the one year it serves, each with its last year.

`coverage.held_back` counts them all, and `resolved_periods.left_out` names the first `LISTED`, those
with the newest last year first. Both leave out the group totals that the definition leaves out.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

from dfo_apis.datasets.versions.manifests.coverage import LatestServedFacts, groups_left_out
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.party_kinds import party_kind_of
from dfo_data_tools.indexes.series_coverage.coverage_types import MissingYear, Role
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
)
from dfo_data_tools.materialise.reads.enrichment import is_party_role
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

LISTED = 100
_ROLES: tuple[tuple[Role, str], ...] = (("donor", DONOR_COLUMN), ("recipient", RECIPIENT_COLUMN))


@dataclass(frozen=True)
class SeriesLeftOut:
    """A series of `variable`, by the `refs` that tell it from the others the definition reads."""

    variable: str
    refs: tuple[str, ...]
    last_year: int


def series_left_out(
    result: LatestServedFacts,
    *,
    requests: Sequence[MaterialisationRequest],
    index: CoverageIndex | None,
    code_index: CodeIndex,
    totals_left_out: bool,
) -> tuple[SeriesLeftOut, ...]:
    """The series that the `latest` read `result` left out, those with the newest last year first.
    `totals_left_out` says that the definition leaves the totals of its open parties out."""
    if (read := groups_left_out(result, requests=requests, index=index)) is None:
        return ()
    groups, selection, names = read
    datasets = functools.cache(lambda variable: code_index.statvar_provenances([variable]))

    @functools.cache
    def is_total(role: Role, party: str, variable: str) -> bool:
        name = names[role]
        if name is None or role in selection.bound or not is_party_role(name):
            return False
        axis = role_key_axis(name)
        return (
            axis is not None
            and party_kind_of(
                party, axis=axis, parties=code_index.parties, datasets=datasets(variable)
            )
            == "total"
        )

    several = len(selection.variables) > 1
    found: list[SeriesLeftOut] = []
    columns = [groups.keys[column].to_pylist() for _, column in _ROLES]
    for variable, *members, last_year in zip(
        groups.keys[VARIABLE_COLUMN].to_pylist(), *columns, groups.latest.tolist(), strict=True
    ):
        parties = {
            role: member
            for (role, _), member in zip(_ROLES, members, strict=True)
            if member != ABSENT_ENTITY
        }
        if totals_left_out and any(is_total(*each, variable) for each in parties.items()):
            continue
        refs = [party for role, party in parties.items() if len(selection.bound.get(role, ())) != 1]
        if several or not refs:
            refs.append(variable)
        found.append(SeriesLeftOut(variable, tuple(refs), last_year))
    return tuple(sorted(found, key=lambda series: (-series.last_year, series.refs)))


def counted(left_out: Sequence[SeriesLeftOut]) -> MissingYear | None:
    if not left_out:
        return None
    years = [series.last_year for series in left_out]
    return MissingYear(series=len(years), start_year=min(years), end_year=max(years))
