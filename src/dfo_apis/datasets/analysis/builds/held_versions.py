"""What the drawings of several versions read of the versions under them, read a level of inputs at
a time, so the reads grow with the depth of the calculations alone.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dfo_apis.stores.database import v2_versions

if TYPE_CHECKING:
    from datetime import datetime

    from dfo_apis.stores.database.store import Transaction
    from dfo_apis.stores.database.v2_versions import Lineage, Version

type Sources = tuple[Mapping[str, Lineage], Mapping[str, Mapping[str, object]]]
"""Lineage and manifest `citation`, by version id. A version without a manifest has no citation."""


def read_sources(tx: Transaction, version_ids: Sequence[str]) -> Sources:
    lineages = v2_versions.get_lineages(tx, version_ids)
    roots = [version_id for version_id, found in lineages.items() if found.has_manifest]
    if not roots:
        return lineages, {}
    rows = tx.fetch_all(
        "SELECT id, manifest -> 'citation' AS citation FROM datasets.v2_version "
        "WHERE id = ANY(%s) ORDER BY id",
        (roots,),
    )
    return lineages, {str(row["id"]): {"citation": row["citation"]} for row in rows}


@dataclass(frozen=True, slots=True)
class HeldVersions:
    data_built_at: Mapping[str, datetime | None]
    lineages: Mapping[str, Lineage]
    citations: Mapping[str, Mapping[str, object]]

    def sources(self, version_ids: Sequence[str]) -> Sources:
        return _picked(self.lineages, version_ids), _picked(self.citations, version_ids)


def hold_versions(tx: Transaction, versions: Collection[Version]) -> HeldVersions:
    """Versions that read no other cost no read."""
    lineages: dict[str, Lineage] = {}
    citations: dict[str, Mapping[str, object]] = {}
    unread = {each for version in versions for each in version.inputs.values()}
    while unread:
        found, cited = read_sources(tx, sorted(unread))
        lineages |= found
        citations |= cited
        below = {each for lineage in found.values() for each in lineage.inputs.values()}
        unread = below - lineages.keys()
    return HeldVersions(v2_versions.data_built_ats(tx, list(versions)), lineages, citations)


def _picked[T](held: Mapping[str, T], keys: Collection[str]) -> dict[str, T]:
    return {key: held[key] for key in keys if key in held}


__all__ = ["HeldVersions", "Sources", "hold_versions", "read_sources"]
