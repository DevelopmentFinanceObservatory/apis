"""`datasets-maintenance admin repair-definition-rows`: delete the identity version 2 definition
rows that do not define their dataset.

Route 8 reads a definition row by its RFC 8785 bytes, which must hash to the row's key and
decode as an identity version 2 definition (`identity.row_identity`, read by
`dfo_apis.v2.known` and `dfo_apis.v2.builds.promote_definition`), with no alias table, taxonomy or
graph read. A row that fails the check is read as no row and not served, so deleting it loses
nothing, and the next answer naming the dataset writes the row again. The command only removes
such rows sooner, and nothing needs it to run. It checks every identity
version 2 row with that same check, expired or not, in batches of `BATCH` rows, one
transaction each, and deletes the rows that fail. It writes one
`datasets_definition_rows_repaired` line with the rows checked and deleted. It exits 1, writing
nothing, while identity version 2 is off, since the check reads identity version 2.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from dfo_spec_kit import identity

from dfo_apis.stores.database import definition_rows
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.specs.errors import StoredBytesMismatch
from dfo_apis.stores.specs.identity import row_identity
from dfo_apis.stores.specs.runtime import mint_version
from dfo_data_tools.platform.publication.jobs import emit

logger = logging.getLogger(__name__)

BATCH = 500
"""The most rows one transaction checks."""


def _defines(dataset_id: str, definition: Mapping[str, Any]) -> bool:
    """Whether `definition` is the identity version 2 definition row of `dataset_id`, read by
    its bytes as route 8 reads it (`identity.row_identity`)."""
    try:
        row_identity(dataset_id, definition)
    except StoredBytesMismatch:
        return False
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
