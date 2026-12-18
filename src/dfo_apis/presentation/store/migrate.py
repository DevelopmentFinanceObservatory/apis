"""Apply `presentation_store` migrations with its settings and bookkeeping table."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path

from dfo_apis.presentation.store.connection import PresentationStoreSettings
from dfo_apis.presentation.store.errors import PresentationStoreConfigError
from dfo_apis.stores.database import connection as dataset_store_connection
from dfo_apis.stores.database.errors import DatasetStoreError
from dfo_apis.stores.database.migrate import (
    OFFLINE_COMMANDS,
    UNCHECKED_EXIT,
    apply_pending,
    run_compatibility_check,
    run_offline_command,
    verify_rollback,
)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_BOOKKEEPING_SCHEMA = "presentation"
_BOOKKEEPING_TABLE = "presentation.presentation_store_schema_migrations"


def main(argv: Sequence[str] | None = None) -> int:
    """Run a migration command. Configuration or migration errors print to stderr and return 1,
    and `UNCHECKED_EXIT` for `verify-compatible`."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m dfo_apis.presentation.store.migrate")
    parser.add_argument(
        "command", choices=["up", "verify-rollback", "verify-compatible", *OFFLINE_COMMANDS]
    )
    parser.add_argument("--other-manifest", type=Path, help="verify-compatible's other image")
    args = parser.parse_args(argv)
    if (args.command == "verify-compatible") != (args.other_manifest is not None):
        parser.error("--other-manifest goes with verify-compatible, and only with it")
    if args.command in OFFLINE_COMMANDS:
        return run_offline_command(
            args.command, migrations_dir=MIGRATIONS_DIR, bookkeeping_table=_BOOKKEEPING_TABLE
        )
    run = verify_rollback if args.command == "verify-rollback" else apply_pending

    try:
        settings = PresentationStoreSettings.from_env(
            user_var="PRESENTATION_STORE_MIGRATOR_DB_USER",
            password_var="PRESENTATION_STORE_MIGRATOR_DB_PASSWORD",
            enable_iam_auth=False,
        )
        runtime_user = os.environ["PRESENTATION_STORE_RUNTIME_DB_USER"]
    except (PresentationStoreConfigError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return UNCHECKED_EXIT if args.command == "verify-compatible" else 1

    connector = (
        dataset_store_connection.build_connector() if settings.instance_connection_name else None
    )
    if args.command == "verify-compatible":
        return run_compatibility_check(
            other_manifest=args.other_manifest,
            connect=settings.connect_callable(connector=connector),
            migrations_dir=MIGRATIONS_DIR,
            bookkeeping_table=_BOOKKEEPING_TABLE,
        )
    try:
        applied = run(
            connect=settings.connect_callable(connector=connector),
            migrations_dir=MIGRATIONS_DIR,
            substitutions={"RUNTIME_DB_USER": runtime_user},
            bookkeeping_schema=_BOOKKEEPING_SCHEMA,
            bookkeeping_table=_BOOKKEEPING_TABLE,
        )
    except (DatasetStoreError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.command == "verify-rollback":
        print("rollback verified")
    elif applied:
        print(f"applied: {', '.join(applied)}")
    else:
        print("nothing to apply")
    return 0


if __name__ == "__main__":
    sys.exit(main())
