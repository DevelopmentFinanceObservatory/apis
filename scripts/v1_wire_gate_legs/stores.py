"""Throwaway Postgres databases for the database legs of the v1 wire gate.

The gate passes `V1_WIRE_GATE_PG_HOST`, `V1_WIRE_GATE_PG_PORT` and
`V1_WIRE_GATE_PG_PASSWORD` (the `postgres` superuser's password) through to the probe.
Each tree creates its own `datasets_<tree>` and `presentation_<tree>` databases, runs its
own migrate modules on them, loads the committed seeds in `v1_wire_gate_data/seeds/`, and
points its runtime settings at them. The roles are shared by both trees.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

RUNTIME_PASSWORD = "v1-wire-gate-runtime"
ROLES = {
    "runtime-placeholder@ci.dev": "LOGIN",
    "worker-placeholder@ci.dev": "LOGIN",
    "presentation-runtime-placeholder@ci.dev": "LOGIN",
    "reference_gate_reader": "NOLOGIN",
}


def server() -> dict[str, str]:
    try:
        return {
            "host": os.environ["V1_WIRE_GATE_PG_HOST"],
            "port": os.environ["V1_WIRE_GATE_PG_PORT"],
            "password": os.environ["V1_WIRE_GATE_PG_PASSWORD"],
        }
    except KeyError as missing:
        raise RuntimeError(f"database leg needs {missing.args[0]}") from None


def connect(database: str = "postgres"):
    import pg8000.native

    pg = server()
    return pg8000.native.Connection(
        "postgres",
        host=pg["host"],
        port=int(pg["port"]),
        password=pg["password"],
        database=database,
    )


def create_database(name: str) -> None:
    """Create `name` afresh, and the shared roles once."""
    connection = connect()
    try:
        for role, login in ROLES.items():
            if not connection.run("SELECT 1 FROM pg_roles WHERE rolname = :r", r=role):
                password = f" PASSWORD '{RUNTIME_PASSWORD}'" if login == "LOGIN" else ""
                connection.run(f'CREATE ROLE "{role}" {login}{password}')
        connection.run(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        connection.run(f'CREATE DATABASE "{name}"')
    finally:
        connection.close()


def migrate(module: str, prefix: str, database: str, extra: dict[str, str]) -> None:
    """Run this tree's migrate module `module` up on `database`."""
    pg = server()
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ["HOME"],
        f"{prefix}_HOST": pg["host"],
        f"{prefix}_PORT": pg["port"],
        f"{prefix}_DATABASE": database,
        f"{prefix}_MIGRATOR_DB_USER": "postgres",
        f"{prefix}_MIGRATOR_DB_PASSWORD": pg["password"],
        **extra,
    }
    completed = subprocess.run(
        [sys.executable, "-B", "-m", module, "up"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"{module} up failed:\n{completed.stderr[-3000:]}")


def seed(database: str, path: Path) -> None:
    if not path.exists():
        return
    connection = connect(database)
    try:
        for statement in path.read_text(encoding="utf-8").split(";\n"):
            if statement.strip() and not statement.strip().startswith("--"):
                connection.run(statement)
    finally:
        connection.close()


def runtime_env(prefix: str, database: str, user: str) -> dict[str, str]:
    pg = server()
    return {
        f"{prefix}_HOST": pg["host"],
        f"{prefix}_PORT": pg["port"],
        f"{prefix}_DATABASE": database,
        f"{prefix}_RUNTIME_DB_USER": user,
        f"{prefix}_RUNTIME_DB_PASSWORD": RUNTIME_PASSWORD,
    }


def datasets_database(tree: str, seeds: Path) -> dict[str, str]:
    """This tree's migrated and seeded Datasets database, as runtime settings."""
    name = f"datasets_{tree}"
    create_database(name)
    migrate(
        "dfo_apis.stores.database.migrate",
        "DATASET_STORE",
        name,
        {
            "DATASET_STORE_RUNTIME_DB_USER": "runtime-placeholder@ci.dev",
            "DATASET_STORE_WORKER_DB_USER": "worker-placeholder@ci.dev",
        },
    )
    seed(name, seeds / "datasets.sql")
    return runtime_env("DATASET_STORE", name, "runtime-placeholder@ci.dev")


def presentation_database(tree: str, seeds: Path) -> dict[str, str]:
    """This tree's migrated and seeded Presentation database, as runtime settings."""
    name = f"presentation_{tree}"
    create_database(name)
    migrate(
        "dfo_apis.presentation.store.migrate",
        "PRESENTATION_STORE",
        name,
        {"PRESENTATION_STORE_RUNTIME_DB_USER": "presentation-runtime-placeholder@ci.dev"},
    )
    seed(name, seeds / "presentation.sql")
    return runtime_env("PRESENTATION_STORE", name, "presentation-runtime-placeholder@ci.dev")


@contextlib.contextmanager
def environment(settings: dict[str, str]) -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
