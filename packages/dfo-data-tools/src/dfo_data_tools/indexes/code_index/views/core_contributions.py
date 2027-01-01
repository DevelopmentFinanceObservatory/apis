"""Where a country's core contributions to multilaterals sit: outside its own rows in a bilateral
read, and inside them in a total that counts core contributions, such as DAC1 ODA.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable

from dfo_data_tools.indexes.code_index.model.multilaterals import (
    COUNTRY_TYPE,
    ORGANIZATION_TYPE,
    is_multilateral,
    under_a_country,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    BILATERAL_SOURCES,
    DAC_MULTILATERAL_RESIDUAL_TYPE,
    PUBLISHED_PROVIDER_SCOPES,
    destination_side,
)
from dfo_data_tools.indexes.code_index.model.types import StatVarRow

_BILATERAL = "bilateral"
_TO_A_COUNTRY = {"destination": "country"}
type _ToCountries = Callable[[str], bool]


def counts_bilateral_flows_alone(
    index: CodeIndex,
    *,
    stat_vars: Iterable[str],
    datasets: Collection[str],
    destinations: Collection[str] | None,
) -> bool:
    """Whether every one of `stat_vars`, at least one, is known to leave core contributions out of
    the provider's figure. `destinations` is `None` for every recipient or an unknown side.

    DAC1 total ODA, imputed shares, IATI and variables with no index row give `False`.
    """
    rows = [index.statvar_by_dcid(ref) for ref in stat_vars]
    composed = {source.dataset for source in BILATERAL_SOURCES if source.composite in datasets}

    def to_countries(dataset: str) -> bool:
        if dataset in composed:
            return True
        return bool(destinations) and all(
            (party := index.parties.get(one)) is not None
            and destination_side(party, datasets={dataset}, index=index) == _BILATERAL
            for one in destinations or ()
        )

    return bool(rows) and all(
        row is not None and _bilateral(index, row, to_countries=to_countries) for row in rows
    )


def _bilateral(index: CodeIndex, row: StatVarRow, *, to_countries: _ToCountries) -> bool:
    if any(
        scope.dataset in row.datasets
        and scope.scope == _BILATERAL
        and row.constraint_properties.get(scope.code_system) == scope.code
        for scope in PUBLISHED_PROVIDER_SCOPES
    ):
        return True
    return bool(row.datasets) and all(
        (declared := index.datasets.get(dataset)) is not None
        and any(
            stated.word == _BILATERAL
            and stated.measured_property == row.measured_property
            and (not stated.where or (stated.where == _TO_A_COUNTRY and to_countries(dataset)))
            for stated in declared.stated_words
        )
        for dataset in row.datasets
    )


def holds_a_multilateral(
    index: CodeIndex, party: str, *, members: Collection[str], datasets: Collection[str]
) -> bool:
    """Whether the rows of provider `party` are a multilateral's figures. `False` for an unlisted
    party or a total with unknown members.
    """
    row = index.parties.get(party)
    if row is None:
        return False
    if is_multilateral(row, parties=index.parties, datasets=datasets):
        return True
    kind = row.kind_over("origin", datasets)
    if kind == "residual":
        return DAC_MULTILATERAL_RESIDUAL_TYPE in row.types
    if kind != "total":
        return False
    return any(
        is_multilateral(index.parties.get(one), parties=index.parties, datasets=datasets)
        for one in members
    ) or (
        ORGANIZATION_TYPE in row.types
        and row.class_of(kind) != "private"
        and not under_a_country(row, index.parties)
    )


def is_country(index: CodeIndex, party: str) -> bool:
    row = index.parties.get(party)
    return row is not None and COUNTRY_TYPE in row.types
