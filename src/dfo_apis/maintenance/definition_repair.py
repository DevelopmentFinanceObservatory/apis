"""`datasets-maintenance admin repair-definition-rows`: delete the identity version 2 definition
rows that do not define their dataset.

Route 8 reads a definition row through `prepare_definition`, which accepts the public form of a
definition and checks that it hashes to the row's key (`dfo_apis.v2.known`). A row that fails
the check answers `404 dataset_unknown` as if no row were stored, so deleting it loses nothing,
and the next answer naming the dataset writes the row again. The command checks every identity
version 2 row with that same check, expired or not, in batches of `BATCH` rows, one
transaction each, and deletes the rows that fail. It writes one
`datasets_definition_rows_repaired` line with the rows checked and deleted. It exits 1, writing
nothing, while identity version 2 is off, since the check needs its rules.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from dfo_spec_kit import identity

from dfo_apis.stores.database import definition_rows
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.specs.runtime import enabled_rules, mint_version
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_data_tools.platform.publication.jobs import emit

logger = logging.getLogger(__name__)

BATCH = 500
"""The most rows one transaction checks."""


def _defines(dataset_id: str, definition: Mapping[str, Any]) -> bool:
    """Whether `definition` is a public definition that hashes to `dataset_id`, as route 8
    reads it."""
    try:
        prepare_definition(definition, rules=enabled_rules(), supplied_id=dataset_id)
    except identity.IdentityError as exc:
        logger.warning("definition row of %s does not define it: %s", dataset_id, exc.category)
        return False
    return True


def repair_definition_rows(store: DatasetStore) -> tuple[int, int]:
    """Check every identity version 2 definition row and delete those that do not define their
    dataset. Return how many rows it checked and deleted."""
    checked = deleted = 0
    after: str | None = ""
    while after is not None:
        with store.transaction() as tx:
            seen, gone, after = definition_rows.repair_definition_rows(
                tx, _defines, after=after, limit=BATCH
            )
        checked += seen
        deleted += gone
    return checked, deleted


def repair_definition_rows_command() -> int:
    """Run `repair_definition_rows` over the runtime database and write one
    `datasets_definition_rows_repaired` line. Exits 1 while identity version 2 is off."""
    if mint_version() != 2:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="repair-definition-rows",
            error="identity version 2 is off, so no definition row can be checked",
        )
        return 1
    try:
        checked, deleted = repair_definition_rows(LiveDatasetStore(connections=shared_pool()))
    finally:
        close_shared_pool()
    emit("datasets_definition_rows_repaired", checked=checked, deleted=deleted)
    return 0
