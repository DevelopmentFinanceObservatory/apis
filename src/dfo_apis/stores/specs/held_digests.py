"""Deploy check of the store against the image's identity rules, before traffic moves.

It fails the deploy when an alias key is a stored name, whose only remedy is removing the alias row.
It reports `datasets.held_id` records made under another import digest: they are safe to serve, but
the registry rehearsal must run again under this taxonomy and be loaded. The exit status tells the
deploy which outcome it was.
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
"""Reported, and the deploy goes on."""

UNCHECKED_EXIT = 4
ALIAS_KEY_HELD_EXIT = 5
"""Fails the deploy."""

LISTED_IDS = 20


def stale_held_digests(tx: Transaction, digest: str) -> dict[str, int]:
    rows = tx.fetch_all(
        "SELECT taxonomy_digest, count(*) AS held FROM datasets.held_id "
        "WHERE taxonomy_digest <> %s GROUP BY taxonomy_digest ORDER BY taxonomy_digest",
        (digest,),
    )
    return {cast(str, row["taxonomy_digest"]): cast(int, row["held"]) for row in rows}


def report_held_alias_keys(store: DatasetStore) -> dict[str, list[str]]:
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
