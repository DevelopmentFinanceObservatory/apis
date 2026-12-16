"""Which providers are multilateral organisations, whose outflows spend the core contributions
their funders made to them.

A provider's total that counts its core contributions to the multilaterals (DAC1's total ODA)
already has what a multilateral then spends from them, so a caller summing the two counts
the money twice. Search states which parties are multilaterals (`ResolvedEntity.multilateral`)
and whether a provider population can have one (`EntityGroup.holds_multilaterals`,
`RoleAxisFact.holds_multilaterals`). Each bound party's kind and class come with its marker
(`party_facts`).

The classifier itself (`party_facts`, `is_multilateral`) is in `dfo_data_tools.indexes.code_index.model.multilaterals`,
where the mint reads it too.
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
    """Whether any of the `parties` rows `dcids` names is a multilateral (`is_multilateral`)."""
    return any(
        is_multilateral(parties.get(dcid), parties=parties, datasets=datasets) for dcid in dcids
    )


def side_holds_multilaterals(
    axis: RoleAxis, *, index: CodeIndex, datasets: Collection[str]
) -> bool:
    """Whether one of `datasets` publishes a multilateral on `axis`."""
    sides = _multilateral_sides(index)
    return any((axis, dataset) in sides for dataset in datasets)


@per_index
def _multilateral_sides(index: CodeIndex) -> frozenset[tuple[RoleAxis, str]]:
    """The `(axis, dataset)` sides on which a dataset publishes a multilateral."""
    return frozenset(
        (axis, dataset)
        for row in index.parties.values()
        for dataset, axis in row.published
        if party_facts(row, axis=axis, parties=index.parties, datasets=(dataset,)).multilateral
        is True
    )
