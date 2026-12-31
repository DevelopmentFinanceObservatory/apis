"""The party whose total a ratio of a dataset divides by."""

from __future__ import annotations

from collections.abc import Collection

from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.vocabulary.roles import RoleWording


def ratio_base_owner(
    provenances: Collection[str], *, index: CodeIndex, wording: RoleWording
) -> str | None:
    """The noun of the party whose total a ratio served from `provenances` divides by, as their one
    dataset declares it (`DatasetDeclaration.ratio_base_axis`): "recipient" for DAC2a's share of
    GNI. `None` for a dataset that declares none, and for observations from several datasets, as a
    composite's are when its components read several (`composites.provenance_datasets`)."""
    datasets = {name for each in provenances for name in provenance_datasets(each)}
    dataset = index.datasets.get(datasets.pop()) if len(datasets) == 1 else None
    if dataset is None or dataset.ratio_base_axis is None:
        return None
    return wording.noun(dataset.ratio_base_axis).singular
