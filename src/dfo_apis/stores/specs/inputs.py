"""Resolve the dependencies of a stored derive without changing its identity bytes.

Restoring a definition preserves the ids it was minted with. Registry locks, builds and
freshness checks need the datasets and versions those ids point to today.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dfo_apis.stores.database import pinned_map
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


def _fixed(tx: Transaction, original: str, dataset: str, version: str) -> dict[str, str]:
    """A native version stays under the id it was built under, even after a move.
    A pin applies only when neither the original nor the target owns that version."""
    native = tx.fetch_one("SELECT dataset_id FROM datasets.v2_version WHERE id = %s", (version,))
    if native is not None and native["dataset_id"] in (original, dataset):
        return {"dataset": cast(str, native["dataset_id"]), "version": version}
    mapping = pinned_map.pinned_version_under(tx, dataset, version)
    if mapping is not None:
        return {"dataset": mapping.dataset_id, "version": mapping.new_version}
    return {"dataset": dataset, "version": version}


def resolved_inputs(
    tx: Transaction, inputs: Mapping[str, str | dict[str, str]]
) -> dict[str, str | dict[str, str]]:
    """Follow dataset moves and resolve fixed versions once per submitted pair."""
    datasets = resolved_datasets(
        tx,
        {
            name: value if isinstance(value, str) else value["dataset"]
            for name, value in inputs.items()
        },
    )
    fixed: dict[tuple[str, str, str], dict[str, str]] = {}
    resolved: dict[str, str | dict[str, str]] = {}
    for name, value in inputs.items():
        dataset = datasets[name]
        if isinstance(value, str):
            resolved[name] = dataset
        else:
            key = value["dataset"], dataset, value["version"]
            if key not in fixed:
                fixed[key] = _fixed(tx, *key)
            resolved[name] = fixed[key]
    return resolved


def recorded_inputs(tx: Transaction, version_id: str) -> dict[str, tuple[str, str]]:
    """Each recorded input's owner and version, omitting any missing version rows."""
    rows = tx.fetch_all(
        "SELECT i.key AS name, child.dataset_id, child.id FROM datasets.v2_version parent "
        "CROSS JOIN LATERAL jsonb_each_text(parent.inputs) i "
        "JOIN datasets.v2_version child ON child.id = i.value WHERE parent.id = %s",
        (version_id,),
    )
    return {
        cast(str, row["name"]): (cast(str, row["dataset_id"]), cast(str, row["id"])) for row in rows
    }
