"""What the drawings of several versions read of the versions under them, read once for them all.

A drawing states when the data of its version were built, the sources of its figures, and the names
of the variables that a calculation wrote, which rest on the versions and the definitions under it.
`hold_versions` reads these for every version of a response a level of inputs at a time, so the
reads grow with the depth of the calculations and with nothing else.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from dfo_spec_kit.identity.core import IdentityError

from dfo_apis.datasets.analysis.builds.variable_names import (
    lineage_of,
    read_definitions,
    stored_lineage,
)
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.specs.errors import SpecRegistryError

if TYPE_CHECKING:
    from datetime import datetime

    from dfo_apis.stores.database.store import DatasetStore, Transaction
    from dfo_apis.stores.database.v2_versions import Lineage, Naming, Version

logger = logging.getLogger(__name__)

type Sources = tuple[Mapping[str, Lineage], Mapping[str, Mapping[str, object]]]
"""The lineage of each of several versions, and the `citation` of the manifest of each that has a
manifest, by version id."""


def read_sources(tx: Transaction, version_ids: Sequence[str]) -> Sources:
    """The `Sources` of `version_ids`."""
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
class _Named:
    """The naming of each version under those held, and the definitions of all of them, with the
    dataset ids that were asked for."""

    namings: Mapping[str, Naming]
    definitions: Mapping[str, Mapping[str, Any]]
    asked: frozenset[str]


@dataclass(frozen=True, slots=True)
class HeldVersions:
    """What `hold_versions` read. `named` is `None` where a definition could not be read, and each
    version then reads its own from `datasets`, so that one bad definition costs only the names
    that rest on it."""

    data_built_at: Mapping[str, datetime | None]
    lineages: Mapping[str, Lineage]
    citations: Mapping[str, Mapping[str, object]]
    named: _Named | None
    datasets: DatasetStore
    deadline: float | None

    def sources(self, version_ids: Sequence[str]) -> Sources:
        """The `Sources` of `version_ids`."""
        return _picked(self.lineages, version_ids), _picked(self.citations, version_ids)

    def lineage(
        self, version: Naming, *, also: Collection[str]
    ) -> tuple[dict[str, Naming], dict[str, Mapping[str, Any]]]:
        """`version` and what is under it, as a `variable_names.ReadLineage`."""
        named = self.named
        if named is None or not named.asked.issuperset(also):
            return stored_lineage(self.datasets, deadline=self.deadline)(version, also=also)
        return lineage_of(
            version,
            also=also,
            namings=lambda version_ids: _picked(named.namings, version_ids),
            definitions=lambda dataset_ids: _picked(named.definitions, dataset_ids),
        )


def hold_versions(
    tx: Transaction,
    versions: Collection[Version],
    *,
    datasets: DatasetStore,
    deadline: float | None,
) -> HeldVersions:
    """What the drawings of `versions` read of the versions under them. Versions that read no other
    cost no read."""
    calculated = [version for version in versions if version.inputs]
    lineages: dict[str, Lineage] = {}
    citations: dict[str, Mapping[str, object]] = {}
    unread = {each for version in calculated for each in version.inputs.values()}
    while unread:
        found, cited = read_sources(tx, sorted(unread))
        lineages |= found
        citations |= cited
        below = {each for lineage in found.values() for each in lineage.inputs.values()}
        unread = below - lineages.keys()
    return HeldVersions(
        data_built_at=v2_versions.data_built_ats(tx, list(versions)),
        lineages=lineages,
        citations=citations,
        named=_named(tx, calculated, lineages),
        datasets=datasets,
        deadline=deadline,
    )


def _named(tx: Transaction, calculated: Sequence[Version], under: Collection[str]) -> _Named | None:
    if not calculated:
        return _Named({}, {}, frozenset())
    try:
        namings = v2_versions.get_namings(tx, sorted(under))
        asked = {row.dataset_id for row in (*calculated, *namings.values())}
        return _Named(namings, read_definitions(tx, sorted(asked)), frozenset(asked))
    except (SpecRegistryError, IdentityError, KeyError, ValueError) as exc:
        logger.warning(
            "the definitions under %d versions are read apart: %s",
            len(calculated),
            type(exc).__name__,
        )
        return None


def _picked[T](held: Mapping[str, T], keys: Collection[str]) -> dict[str, T]:
    return {key: held[key] for key in keys if key in held}


__all__ = ["HeldVersions", "Sources", "hold_versions", "read_sources"]
