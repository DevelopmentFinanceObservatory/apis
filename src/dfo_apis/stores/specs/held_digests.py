"""`python -m dfo_apis.stores.specs.held_digests`: refuse a deploy while `datasets.held_id`
has records made under another import digest than the image's (`IdentityRules.import_digest`).

A `held_id` record is authoritative whatever its digest: route 5's import form answers its reason,
and only the id-map load (`admin load-id-map`) writes or replaces one. A record made under
another cutover taxonomy or other aliases may name an id the image would place differently, so
the deploy refuses until a rehearsal under the image's taxonomy is loaded, or an operator
deploys anyway with `--allow-stale`. The service logs the same records at startup with
identity version 2 on (`report_stale_holds`).

It runs as an execution of the datasets migration job, pointed at the new image, and reads in
one read-only transaction. It writes one `datasets_held_digest_stale` `ERROR` line per stale
digest, naming it, the image's digest and the count of records under it, then one
`datasets_held_digests_checked` line, or, when the store cannot be read, that line with the
`error`. It exits 0 when no record is stale or `--allow-stale` is given, `REFUSED_EXIT` on a
stale record and `UNCHECKED_EXIT` when the store cannot be read.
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
from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_data_tools.platform.publication.jobs import emit

REFUSED_EXIT = 3
"""The exit status when a held record is stale and no override is given."""

UNCHECKED_EXIT = 4
"""The exit status when the store could not be read."""


def stale_held_digests(tx: Transaction, digest: str) -> dict[str, int]:
    """Each import digest other than `digest` that a `datasets.held_id` record states, with the
    count of records under it, read in `tx`."""
    rows = tx.fetch_all(
        "SELECT taxonomy_digest, count(*) AS held FROM datasets.held_id "
        "WHERE taxonomy_digest <> %s GROUP BY taxonomy_digest ORDER BY taxonomy_digest",
        (digest,),
    )
    return {cast(str, row["taxonomy_digest"]): cast(int, row["held"]) for row in rows}


def report_stale_holds(store: DatasetStore) -> dict[str, int]:
    """`stale_held_digests` against the packaged rules' digest, in one read-only transaction of
    `store`, with one `datasets_held_digest_stale` `ERROR` line per stale digest."""
    digest = runtime_rules().import_digest
    with store.transaction() as tx:
        tx.execute("SET TRANSACTION READ ONLY")
        stale = stale_held_digests(tx, digest)
    for held, count in stale.items():
        emit(
            "datasets_held_digest_stale",
            severity="ERROR",
            held_digest=held,
            serving_digest=digest,
            held_ids=count,
        )
    return stale


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check as the migrator. Exits 0 when no `held_id` record is stale or `--allow-stale`
    is given, `REFUSED_EXIT` on a stale one and `UNCHECKED_EXIT` when the store cannot be read.
    """
    parser = argparse.ArgumentParser(prog="held_digests")
    parser.add_argument(
        "--allow-stale",
        action="store_true",
        help="log stale held records and exit 0, to deploy before a rehearsal is loaded again",
    )
    args = parser.parse_args(argv)
    try:
        settings = connection.ConnectionSettings.from_env(
            user_var="DATASET_STORE_MIGRATOR_DB_USER",
            password_var="DATASET_STORE_MIGRATOR_DB_PASSWORD",
            enable_iam_auth=False,
        )
    except DatasetStoreConfigError as exc:
        return _error(f"{type(exc).__name__}: {exc}")
    connector = connection.build_connector() if settings.instance_connection_name else None
    pool = ConnectionPool(connect=settings.connect_callable(connector=connector), size=1)
    try:
        stale = report_stale_holds(LiveDatasetStore(connections=pool))
    except Exception as exc:  # the process boundary: any failure to read is unchecked
        return _error(f"{type(exc).__name__}: {exc}")
    finally:
        pool.close_all()
    refused = bool(stale) and not args.allow_stale
    emit(
        "datasets_held_digests_checked",
        severity="ERROR" if stale else "INFO",
        serving_digest=runtime_rules().import_digest,
        stale_digests=sorted(stale),
        allow_stale=args.allow_stale,
    )
    return REFUSED_EXIT if refused else 0


def _error(message: str) -> int:
    emit("datasets_held_digests_checked", severity="ERROR", error=message)
    return UNCHECKED_EXIT


if __name__ == "__main__":
    sys.exit(main())
