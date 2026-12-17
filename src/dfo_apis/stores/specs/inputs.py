"""Resolve the dependencies of a stored derive without changing its identity bytes.

Restoring a definition preserves the ids it was minted with. Registry locks, builds and
freshness checks need the datasets and versions those ids point to today.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dfo_apis.stores.database import pinned_map, v2_versions
from dfo_apis.stores.database.store import Transaction


def resolved_datasets(tx: Transaction, datasets: Mapping[str, str]) -> dict[str, str]:
    """The current dataset id of each input, with one lookup for all aliases."""
    if not datasets:
        return {}
    rows = tx.fetch_all(
        "SELECT old_id, new_id FROM datasets.id_map WHERE old_id = ANY(%s)",
        (sorted(set(datasets.values())),),
    )
    moved = {cast(str, row["old_id"]): cast(str, row["new_id"]) for row in rows}
    return {name: moved.get(dataset, dataset) for name, dataset in datasets.items()}


def _fixed(tx: Transaction, dataset: str, version: str) -> dict[str, str]:
    """As in route 5, a native version under this dataset takes precedence over a pin."""
    mapping = pinned_map.pinned_version_under(tx, dataset, version)
    if mapping is not None:
        native = v2_versions.get_version(tx, version)
        if native is None or native.dataset_id != dataset:
            return {"dataset": mapping.dataset_id, "version": mapping.new_version}
    return {"dataset": dataset, "version": version}


def resolved_inputs(
    tx: Transaction, inputs: Mapping[str, str | dict[str, str]]
) -> dict[str, str | dict[str, str]]:
    """Follow dataset moves and resolve fixed versions under their dataset, once per pair."""
    datasets = resolved_datasets(
        tx,
        {
            name: value if isinstance(value, str) else value["dataset"]
            for name, value in inputs.items()
        },
    )
    fixed: dict[tuple[str, str], dict[str, str]] = {}
    resolved: dict[str, str | dict[str, str]] = {}
    for name, value in inputs.items():
        dataset = datasets[name]
        if isinstance(value, str):
            resolved[name] = dataset
        else:
            pair = dataset, value["version"]
            if pair not in fixed:
                fixed[pair] = _fixed(tx, *pair)
            resolved[name] = fixed[pair]
    return resolved
