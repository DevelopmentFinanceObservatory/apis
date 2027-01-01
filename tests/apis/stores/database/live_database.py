"""The Postgres database of each live test: a clone of `DFO_DATASET_STORE_LIVE_DSN`, so no test sees
another's rows and xdist gives the result a serial run does.

The DSN's role needs CREATEDB and a login on `postgres`, and nothing may be connected to the
template during a clone. Roles are cluster-wide, so a test creating one takes `cluster_lock`.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import cast
from urllib.parse import urlsplit
from uuid import uuid4

import pg8000.legacy
import pytest

from dfo_apis.stores.database.bounds import CONNECT_TIMEOUT_SECONDS
from dfo_apis.stores.database.connection import connect

SERVER_DSN = os.environ.get("DFO_DATASET_STORE_LIVE_DSN")

# Advisory locks belong to one database, so this one is taken in the maintenance database.
_CLUSTER_LOCK_KEY = 7_104_220_618
_MAINTENANCE_DATABASE = "postgres"


_active: str | None = None


def _template_database() -> str:
    assert SERVER_DSN
    return urlsplit(SERVER_DSN).path.lstrip("/")


def database_name() -> str:
    assert _active is not None, "a live test needs the `live_database` fixture"
    return _active


def connect_to(
    database: str, *, timeout: float = CONNECT_TIMEOUT_SECONDS
) -> Callable[[], pg8000.legacy.Connection]:
    assert SERVER_DSN
    parts = urlsplit(SERVER_DSN)
    return lambda: cast(
        pg8000.legacy.Connection,
        connect(
            connector=None,
            instance_connection_name=None,
            host=cast(str, parts.hostname),
            port=parts.port or 5432,
            database=database,
            user=cast(str, parts.username),
            password=parts.password,
            timeout=timeout,
        ),
    )


def connect_live() -> pg8000.legacy.Connection:
    return connect_to(database_name())()


def connect_live_as(role: str) -> Callable[[], pg8000.legacy.Connection]:
    def connect() -> pg8000.legacy.Connection:
        connection = connect_live()
        connection.autocommit = True
        connection.run(f'SET ROLE "{role}"')
        connection.autocommit = False
        return connection

    return connect


def live_params() -> dict[str, str]:
    assert SERVER_DSN
    parts = urlsplit(SERVER_DSN)
    return {
        "DATASET_STORE_HOST": cast(str, parts.hostname),
        "DATASET_STORE_PORT": str(parts.port or 5432),
        "DATASET_STORE_DATABASE": database_name(),
        "DATASET_STORE_MIGRATOR_DB_USER": cast(str, parts.username),
        "DATASET_STORE_MIGRATOR_DB_PASSWORD": cast(str, parts.password),
    }


@contextmanager
def cluster_lock() -> Iterator[pg8000.legacy.Connection]:
    """Take around anything that changes a role or clones a database, which fails on a race."""
    admin = connect_to(_MAINTENANCE_DATABASE)()
    admin.autocommit = True
    try:
        admin.run("SELECT pg_advisory_lock(:key)", key=_CLUSTER_LOCK_KEY)
        try:
            yield admin
        finally:
            admin.run("SELECT pg_advisory_unlock(:key)", key=_CLUSTER_LOCK_KEY)
    finally:
        admin.close()


@pytest.fixture
def live_database() -> Iterator[str]:
    global _active
    name = f"{_template_database()}_t{uuid4().hex[:12]}"
    with cluster_lock() as admin:
        admin.run(f'CREATE DATABASE "{name}" TEMPLATE "{_template_database()}"')
    _active = name
    try:
        yield name
    finally:
        _active = None
        with cluster_lock() as admin:
            admin.run(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def wait_for_a_lock(waiter: threading.Thread) -> None:
    connection = connect_live()
    # A transaction reads one snapshot of `pg_stat_activity`, so each read takes its own.
    connection.autocommit = True
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if not waiter.is_alive():
                return
            cursor = connection.cursor()
            cursor.execute(
                "SELECT count(*) FROM pg_stat_activity "
                "WHERE datname = current_database() AND wait_event_type = 'Lock'"
            )
            (waiting,) = cursor.fetchone()
            if waiting:
                return
            time.sleep(0.02)
    finally:
        connection.close()
    pytest.fail("the thread neither ended nor waited on a lock")
