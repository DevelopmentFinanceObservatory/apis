"""`datasets-maintenance admin repair-definition-rows [--dry-run]`: make every identity version 2
definition row canonical, and delete the rows that define no dataset.

Route 8 reads a definition row by its RFC 8785 bytes, which must hash to the row's key and
decode as an identity version 2 definition (`identity.row_identity`, read by
`dfo_apis.v2.known` and `dfo_apis.v2.builds.promote_definition`), with no alias table, taxonomy or
graph read, and reads a row that fails as no row. A row stored in another order or in engine
form whose canonical form under the current rules hashes to its key is the only stored copy of
that dataset, and route 8 serves it again once it holds that form, so the command rewrites it
(`identity.canonical_row`). A row that names another definition, or none, defines nothing, so
the command deletes it. Route 4 and Search's confirm (`definition_rows.confirm_definitions`)
make a row canonical when an answer names its dataset, and nothing else does: a dataset only a
saved link names reads 404 until the command rewrites its row.

It checks every identity version 2 row, expired or not, in batches of `BATCH` rows, one
transaction each. It also counts the datasets with a stored derived definition, in the
registry or in a row, that the published derived schema (`derived.DERIVED`) refuses, such as
a window past the engine's bounds: those still read, with a body the schema rejects, and no
build of them compiles. It writes one `datasets_definition_rows_repaired` line with the rows
checked, rewritten and deleted, the derived definitions out of bounds, and whether it was a dry
run, which writes nothing and counts the same. It exits 1, writing nothing, while identity
version 2 is off, since the check reads identity version 2.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pydantic import ValidationError

from dfo_apis.stores.database import definition_rows
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.specs.derived import DERIVED
from dfo_apis.stores.specs.identity import canonical_row
from dfo_apis.stores.specs.runtime import mint_version
from dfo_data_tools.platform.publication.jobs import emit

logger = logging.getLogger(__name__)

BATCH = 500
"""The most rows, or derived datasets, one transaction checks."""


@dataclass(frozen=True)
class Repaired:
    """What a run found: the identity version 2 rows it checked, rewrote and deleted, or would
    on a dry run, and the datasets whose stored derived definition the published schema
    refuses."""

    checked: int
    rewritten: int
    deleted: int
    derived_out_of_bounds: int


def repair_definition_rows(store: DatasetStore, *, dry_run: bool = False) -> Repaired:
    """Rewrite each identity version 2 definition row to its canonical form and delete the rows
    that define no dataset (`identity.canonical_row`), or with `dry_run` count them only, and
    count the stored derived definitions out of bounds (`_out_of_bounds`)."""
    checked = rewritten = deleted = 0
    after: str | None = ""
    while after is not None:
        with store.transaction() as tx:
            batch = definition_rows.repair_definition_rows(
                tx, canonical_row, after=after, limit=BATCH, write=not dry_run
            )
        checked += batch.checked
        rewritten += batch.rewritten
        deleted += batch.deleted
        after = batch.after
    return Repaired(
        checked=checked,
        rewritten=rewritten,
        deleted=deleted,
        derived_out_of_bounds=_out_of_bounds(store),
    )


def _out_of_bounds(store: DatasetStore) -> int:
    """How many datasets have a stored derived definition `derived.DERIVED` refuses, each
    logged at error with its id."""
    count = 0
    after = ""
    while True:
        with store.transaction() as tx:
            batch = definition_rows.derived_definitions(tx, after=after, limit=BATCH)
        if not batch:
            return count
        for dataset_id, documents in batch:
            try:
                for document in documents:
                    DERIVED.validate_python(document, strict=True)
            except ValidationError:
                logger.error("stored derived definition of %s is out of bounds", dataset_id)
                count += 1
        after = batch[-1][0]


def repair_definition_rows_command(*, dry_run: bool = False) -> int:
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
        repaired = repair_definition_rows(
            LiveDatasetStore(connections=shared_pool()), dry_run=dry_run
        )
    finally:
        close_shared_pool()
    emit(
        "datasets_definition_rows_repaired",
        checked=repaired.checked,
        rewritten=repaired.rewritten,
        deleted=repaired.deleted,
        derived_out_of_bounds=repaired.derived_out_of_bounds,
        dry_run=dry_run,
    )
    return 0
