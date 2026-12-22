"""`python -m dfo_apis.stores.specs.held_digests`: check the store against the image's identity
rules before traffic moves. It refuses an alias table keyed by a stored name, and reports
`datasets.held_id` records made under another import digest than the image's
(`IdentityRules.import_digest`).

A first name never changes (`alias_keys`). An alias row keyed by a name a stored definition or
definition row contains would rename that definition's refs, so the check refuses the image:
it writes one `datasets_alias_key_held` `ERROR` line per such key, with the key, the first
name the row maps it to, the count of documents that contain it and up to
`LISTED_IDS` of their ids, and exits `ALIAS_KEY_HELD_EXIT`, which fails the deploy. The only
remedy is to remove the row, and the two names keep two ids. An empty alias table reads nothing.

A `held_id` record is safe to serve whatever its digest: route 5's import form answers its
reason, and only the id-map load (`admin load-id-map`) writes or replaces one. A record made
under another cutover taxonomy or other aliases may name an id the image would place
differently. So a stale record means the registry rehearsal must run again under the image's
taxonomy and be loaded. The load refuses a rehearsal made under another one
(`rehearsal_taxonomy_differs`). The service logs the same records at startup with identity
version 2 on (`report_stale_holds`).

Every deploy runs it as an execution of the datasets migration job, pointed at the new image,
and tells the outcomes apart by the task's exit status. It reads in two read-only
transactions, the alias keys first and the held digests second, and writes one `datasets_held_digest_stale` `WARNING` line per stale digest, naming it, the
image's digest and the count of records under it. It then writes one `datasets_held_digests_checked`
line with the stale digests, `stale_ids`, the count of stale records, and `alias_keys_held`,
the refused alias keys, or, when the store cannot be read, that line with the `error`. It exits
`ALIAS_KEY_HELD_EXIT` when an alias key is a stored name, else 0 when no record is stale,
`STALE_EXIT` when one is and `UNCHECKED_EXIT` when the store cannot be read.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import cast

from dfo_apis.stores.database import connection
from dfo_apis.stores.database.errors import DatasetStoreConfigError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore, Transaction
from dfo_apis.stores.specs.alias_keys import held_alias_keys
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text, job_entry

STALE_EXIT = 3
"""The exit status when a held record is stale, which the deploy reports and goes on."""

UNCHECKED_EXIT = 4
"""The exit status when the store could not be read."""

ALIAS_KEY_HELD_EXIT = 5
"""The exit status when an alias key of the image is a name a stored document contains, which
fails the deploy."""

LISTED_IDS = 20
"""The most ids a `datasets_alias_key_held` line lists."""


def stale_held_digests(tx: Transaction, digest: str) -> dict[str, int]:
    """Every import digest other than `digest` that a `datasets.held_id` record states, with the
    count of records under it, read in `tx`."""
    rows = tx.fetch_all(
        "SELECT taxonomy_digest, count(*) AS held FROM datasets.held_id "
        "WHERE taxonomy_digest <> %s GROUP BY taxonomy_digest ORDER BY taxonomy_digest",
        (digest,),
    )
    return {cast(str, row["taxonomy_digest"]): cast(int, row["held"]) for row in rows}


def report_held_alias_keys(store: DatasetStore) -> dict[str, list[str]]:
    """`alias_keys.held_alias_keys` for the packaged alias table, in one read-only transaction of
    `store`, with one `datasets_alias_key_held` `ERROR` line per key a stored document
    contains."""
    aliases = runtime_rules().aliases
    if not aliases:
        return {}
    with store.transaction() as tx:
        tx.execute("SET TRANSACTION READ ONLY")
        held = held_alias_keys(tx, list(aliases))
    for key, ids in held.items():
        emit(
            "datasets_alias_key_held",
            severity="ERROR",
            code="alias_key_held",
            alias_key=key,
            first_name=aliases[key],
            held_documents=len(ids),
            ids=ids[:LISTED_IDS],
        )
    return held


def report_stale_holds(store: DatasetStore) -> dict[str, int]:
    """`stale_held_digests` against the packaged rules' digest, in one read-only transaction of
    `store`, with one `datasets_held_digest_stale` `WARNING` line per stale digest."""
    digest = runtime_rules().import_digest
    with store.transaction() as tx:
        tx.execute("SET TRANSACTION READ ONLY")
        stale = stale_held_digests(tx, digest)
    for held, count in stale.items():
        emit(
            "datasets_held_digest_stale",
            severity="WARNING",
            held_digest=held,
            serving_digest=digest,
            held_ids=count,
        )
    return stale


@job_entry
def main(argv: Sequence[str] | None = None) -> int:
    """Run the check as the migrator. Exits `ALIAS_KEY_HELD_EXIT` when an alias key is a stored
    name, else 0 when no `held_id` record is stale, `STALE_EXIT` when one is and
    `UNCHECKED_EXIT` when the store cannot be read."""
    argparse.ArgumentParser(prog="held_digests").parse_args(argv)
    try:
        settings = connection.ConnectionSettings.from_env(
            user_var="DATASET_STORE_MIGRATOR_DB_USER",
            password_var="DATASET_STORE_MIGRATOR_DB_PASSWORD",
            enable_iam_auth=False,
        )
    except DatasetStoreConfigError as exc:
        return _error(failure_text(exc))
    connector = connection.build_connector() if settings.instance_connection_name else None
    pool = ConnectionPool(connect=settings.connect_callable(connector=connector), size=1)
    try:
        store = LiveDatasetStore(connections=pool)
        held_keys = report_held_alias_keys(store)
        stale = report_stale_holds(store)
    except Exception as exc:  # the process boundary: any failure to read is unchecked
        return _error(failure_text(exc))
    finally:
        pool.close_all()
    emit(
        "datasets_held_digests_checked",
        severity="ERROR" if held_keys else "WARNING" if stale else "INFO",
        serving_digest=runtime_rules().import_digest,
        stale_digests=sorted(stale),
        stale_ids=sum(stale.values()),
        alias_keys_held=sorted(held_keys),
    )
    if held_keys:
        return ALIAS_KEY_HELD_EXIT
    return STALE_EXIT if stale else 0


def _error(message: str) -> int:
    emit("datasets_held_digests_checked", severity="ERROR", error=message)
    return UNCHECKED_EXIT


if __name__ == "__main__":
    sys.exit(main())
