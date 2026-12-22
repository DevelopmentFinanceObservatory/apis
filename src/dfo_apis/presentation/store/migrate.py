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
    add_other_manifest_arguments,
    apply_pending,
    check_other_manifest_arguments,
    connect_building_connector,
    print_unchecked,
    run_compatibility_check,
)
from dfo_data_tools.platform.telemetry.job_output import failure_text, job_entry

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_BOOKKEEPING_SCHEMA = "presentation"
_BOOKKEEPING_TABLE = "presentation.presentation_store_schema_migrations"


def _runtime_user() -> str:
    name = "PRESENTATION_STORE_RUNTIME_DB_USER"
    if (user := os.environ.get(name)) is None:
        raise PresentationStoreConfigError(f"missing required env var {name}")
    return user


@job_entry
def main(argv: Sequence[str] | None = None) -> int:
    """Run a migration command. Configuration or migration errors print to stderr and return 1.
    `verify-compatible` prints its `config_invalid` line and returns `UNCHECKED_EXIT` instead."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m dfo_apis.presentation.store.migrate")
    parser.add_argument("command", choices=["up", "verify-compatible"])
    add_other_manifest_arguments(parser)
    args = parser.parse_args(argv)
    check_other_manifest_arguments(parser, args)
    compatible = args.command == "verify-compatible"

    try:
        settings = PresentationStoreSettings.from_env(
            user_var="PRESENTATION_STORE_MIGRATOR_DB_USER",
            password_var="PRESENTATION_STORE_MIGRATOR_DB_PASSWORD",
            enable_iam_auth=False,
        )
        if not compatible:
            runtime_user = _runtime_user()
    except PresentationStoreConfigError as exc:
        if compatible:
            return print_unchecked(
                "config_invalid", store=_BOOKKEEPING_TABLE, error=failure_text(exc)
            )
        print(f"ERROR: {failure_text(exc)}", file=sys.stderr)
        return 1

    if compatible:
        return run_compatibility_check(
            other_manifest=args.other_manifest,
            other_manifest_env=args.other_manifest_env,
            connect=connect_building_connector(settings),
            migrations_dir=MIGRATIONS_DIR,
            bookkeeping_table=_BOOKKEEPING_TABLE,
            direction=args.direction or "rollback",
        )
    connector = (
        dataset_store_connection.build_connector() if settings.instance_connection_name else None
    )
    try:
        applied = apply_pending(
            connect=settings.connect_callable(connector=connector),
            migrations_dir=MIGRATIONS_DIR,
            substitutions={"RUNTIME_DB_USER": runtime_user},
            bookkeeping_schema=_BOOKKEEPING_SCHEMA,
            bookkeeping_table=_BOOKKEEPING_TABLE,
        )
    except (DatasetStoreError, ValueError) as exc:
        print(f"ERROR: {failure_text(exc)}", file=sys.stderr)
        return 1
    if applied:
        print(f"applied: {', '.join(applied)}")
    else:
        print("nothing to apply")
    return 0


if __name__ == "__main__":
    sys.exit(main())
