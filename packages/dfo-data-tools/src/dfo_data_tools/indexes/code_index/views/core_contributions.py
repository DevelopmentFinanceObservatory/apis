"""Where a country's core contributions to multilateral organisations sit, read from the code
index's declarations and party types.

In a read of bilateral flows a provider's own rows leave out what it pays into a multilateral's
core budget, and that money is spent in the multilateral's rows. In a total that counts core
contributions, such as DAC1's total ODA, it is in the provider's own rows.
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
"""The word a dataset states of its flows from one provider to one recipient
(`DatasetDeclaration.stated_words`), and the provider scope of a published total of them."""

_TO_A_COUNTRY = {"destination": "country"}
"""The condition (`StatedWord.where`) that states a word of the rows to a country alone."""

type _ToCountries = Callable[[str], bool]
"""Whether a read of the dataset named reaches the bilateral side of its recipients alone."""


def counts_bilateral_flows_alone(
    index: CodeIndex,
    *,
    stat_vars: Iterable[str],
    datasets: Collection[str],
    destinations: Collection[str] | None,
) -> bool:
    """Whether every one of `stat_vars`, at least one, is known to leave a provider's core
    contributions out of the provider's own figure, in a read of `datasets` (bare dcids) over
    `destinations`, `None` for every recipient or an unknown side.

    A variable does where its dataset states "bilateral" of its measured property
    (`DatasetDeclaration.stated_words`): of every row, as the CRS does, or of the rows to a
    country, as DAC2a does, where each destination is on the bilateral side
    (`destination_side`) or the read is a composite of that side (`BILATERAL_SOURCES`). It also
    does where it binds a published total of that scope (`PUBLISHED_PROVIDER_SCOPES`), as DAC1's
    bilateral ODA. DAC1's total ODA counts bilateral flows plus core contributions and states
    neither, an imputed share is no bilateral flow, and IATI states nothing, so each is
    `False`, as is a variable the index has no row for."""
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
    """Whether the rows `party` has as a provider in `datasets` are a multilateral's figures: a
    multilateral (`is_multilateral`), a total with one among its `members` or of an
    organisation, such as the World Bank Group, or the DAC's unspecified multilaterals. `False`
    for a party the index does not list or a total whose members are unknown."""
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
    """Whether the graph types `party` a country, `False` for one the index does not list."""
    row = index.parties.get(party)
    return row is not None and COUNTRY_TYPE in row.types
