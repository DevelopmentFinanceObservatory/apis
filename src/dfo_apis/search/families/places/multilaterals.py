"""Which providers are multilaterals.

A provider total that counts core contributions already has what a multilateral spends from them, so
summing the two counts the money twice.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping

from dfo_data_tools.indexes.code_index.model.multilaterals import is_multilateral, party_facts
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import per_index
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.platform.vocabulary.roles import RoleAxis


def holds_multilaterals(
    dcids: Iterable[str], *, parties: Mapping[str, PartyRow], datasets: Collection[str] = ()
) -> bool:
    return any(
        is_multilateral(parties.get(dcid), parties=parties, datasets=datasets) for dcid in dcids
    )


def side_holds_multilaterals(
    axis: RoleAxis, *, index: CodeIndex, datasets: Collection[str]
) -> bool:
    sides = _multilateral_sides(index)
    return any((axis, dataset) in sides for dataset in datasets)


@per_index
def _multilateral_sides(index: CodeIndex) -> frozenset[tuple[RoleAxis, str]]:
    return frozenset(
        (axis, dataset)
        for row in index.parties.values()
        for dataset, axis in row.published
        if party_facts(row, axis=axis, parties=index.parties, datasets=(dataset,)).multilateral
        is True
    )
