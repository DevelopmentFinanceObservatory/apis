"""The party whose total a ratio of a dataset divides by."""

from __future__ import annotations

from collections.abc import Collection

from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.vocabulary.roles import RoleWording


def ratio_base_owner(
    provenances: Collection[str], *, index: CodeIndex, wording: RoleWording
) -> str | None:
    """`None` when the dataset declares no `ratio_base_axis` or the observations are from several."""
    datasets = {name for each in provenances for name in provenance_datasets(each)}
    dataset = index.datasets.get(datasets.pop()) if len(datasets) == 1 else None
    if dataset is None or dataset.ratio_base_axis is None:
        return None
    return wording.noun(dataset.ratio_base_axis).singular
