"""Print the refusal the base tree's `migrate verify-rollback` must give, or nothing when it must
accept.

Run with the base tree's environment, from the base tree, against the landing job's database:
`cd base && uv run python ../head/scripts/expected_rollback_refusal.py`. It reads the base's
own `_ROLLBACK_SAFE`, so the expectation follows the approvals of the image that rolls back.
The crossed migrations are those the database records and the base's migrations directory
lacks. In filename order, as `verify_rollback` walks them, the first whose precondition selects
rows is the refusal, and the line printed is the one `migrate` writes to stderr for it. A base
whose approvals carry no preconditions prints nothing.

Imports only `migrate`, `connection` and `dbapi` from `dfo_apis.stores.database`, which every
base has.
"""

from __future__ import annotations

import sys

from dfo_apis.stores.database import connection, migrate
from dfo_apis.stores.database.dbapi import DBAPIConnection


def _expected(conn: DBAPIConnection) -> str | None:
    table = migrate._BOOKKEEPING_TABLE
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT version FROM {table}")
        recorded = {str(row[0]) for row in cursor.fetchall()}
    finally:
        cursor.close()
    on_disk = {path.name for path in migrate.discover_migrations()}
    for name in sorted(recorded - on_disk):
        approval = migrate._ROLLBACK_SAFE.get((table, name))
        precondition = getattr(approval, "precondition", None)
        if precondition is None:
            continue
        cursor = conn.cursor()
        try:
            cursor.execute(precondition)
            rows = len(cursor.fetchall())
        finally:
            cursor.close()
        if rows:
            return (
                f"ERROR: rollback across {table} {name} refused: "
                f"{rows} row(s) match its precondition"
            )
    return None


def main() -> int:
    settings = connection.ConnectionSettings.from_env(
        user_var="DATASET_STORE_MIGRATOR_DB_USER",
        password_var="DATASET_STORE_MIGRATOR_DB_PASSWORD",
        enable_iam_auth=False,
    )
    conn = settings.connect_callable(connector=None)()
    try:
        expected = _expected(conn)
    finally:
        conn.close()
    if expected is not None:
        print(expected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
