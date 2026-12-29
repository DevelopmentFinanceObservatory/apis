"""Open Postgres connections as the IAM runtime role or password migrator role.

Connections use the Cloud SQL Connector over PSC or plain TCP. Only
Environment variables are read lazily through `ConnectionSettings.from_env()`.
"""

from __future__ import annotations

import contextlib
import os
import struct
import threading
from collections.abc import Callable, Iterable, Sequence
from typing import ClassVar, Protocol, Self, cast

import pg8000
import pg8000.core
import pg8000.exceptions
from pg8000.converters import make_params
from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.stores.database.bounds import CONNECT_TIMEOUT_SECONDS
from dfo_apis.stores.database.dbapi import DBAPIConnection
from dfo_apis.stores.database.errors import (
    DatasetStoreConfigError,
    DatasetStoreConnectionError,
    DeadlinePassed,
    PoolTimeoutError,
)
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

# The fields of a Postgres error that name something: the SQLSTATE, schema, table, column and
# constraint.
_ERROR_NAMES = ("C", "s", "t", "c", "n")


class _Connector(Protocol):
    """Connector interface kept local to avoid importing its optional dependency at module load."""

    def connect(
        self, instance_connection_string: str, driver: str, **kwargs: object
    ) -> DBAPIConnection: ...


def default_is_broken(exc: BaseException) -> bool:
    """Treat transport, OS, and store-connection errors as broken.

    Other errors preserve the connection, `DeadlinePassed` among them: it is raised between
    statements, and is an `OSError` only as every `TimeoutError` is.
    """
    if isinstance(exc, DeadlinePassed):
        return False
    return isinstance(exc, (pg8000.exceptions.InterfaceError, OSError, DatasetStoreConnectionError))


# The SQLSTATEs a later try can clear: a lost connection (08), a transaction rolled back for
# serialisation or a deadlock (40), exhausted resources (53), a cancelled statement (57014), a
# server shutting down or starting (57P), a lock not granted in time (55P03), a server that is
# read-only while it fails over (25006), a transaction ended for idling (25P03) and a disk or
# file fault (58).
_TRANSIENT_SQLSTATES = ("08", "25006", "25P03", "40", "53", "55P03", "57014", "57P", "58")

# What pg8000 says on a connection that is lost. It raises `InterfaceError` for a misuse of the
# driver too, and gives neither an SQLSTATE.
_LOST_CONNECTION = ("network error", "connection is closed")


def store_is_unavailable(exc: BaseException) -> bool:
    """Whether `exc`, raised by a call on the store, says the store could not answer and a later
    try can: no free connection, a lost one, or an SQLSTATE of `_TRANSIENT_SQLSTATES`. A failed
    dial counts by the SQLSTATE the server refused it with, so a wrong password or database does
    not. A read that failed so has checked nothing."""
    if isinstance(exc, DatasetStoreConnectionError):
        sqlstate = extract_sqlstate(exc.__cause__) if exc.__cause__ is not None else None
        return sqlstate is None or sqlstate.startswith(_TRANSIENT_SQLSTATES)
    if isinstance(exc, PoolTimeoutError | OSError):
        return True
    if isinstance(exc, pg8000.exceptions.InterfaceError):
        return isinstance(exc.__cause__, OSError) or exc.args[:1] in {
            (said,) for said in _LOST_CONNECTION
        }
    sqlstate = extract_sqlstate(exc)
    return sqlstate is not None and sqlstate.startswith(_TRANSIENT_SQLSTATES)


def build_connector():
    """Build the process's PSC connector.

    Lazy token refresh avoids a stale token after Cloud Run freeze/thaw. PSC is the only
    reachable path to dfo-dev-platform-postgres. Construction starts a background thread, so
    build it once per process, never at import.
    """
    from google.cloud.sql.connector import Connector, IPTypes

    return Connector(refresh_strategy="lazy", ip_type=IPTypes.PSC)


def _connect_via_connector(
    connector: _Connector,
    instance_connection_name: str,
    *,
    store: str,
    timeout: float,
    kwargs: dict[str, object],
) -> DBAPIConnection:
    """Bound the connector dial, which provides no socket timeout.

    A timed-out dial continues on its daemon thread. Any connection returned
    later is closed.
    """
    cv = threading.Condition()
    ready = False
    abandoned = False
    result: DBAPIConnection | None = None
    error: BaseException | None = None

    def _dial() -> None:
        nonlocal result, error, ready
        try:
            conn = connector.connect(instance_connection_name, "pg8000", timeout=timeout, **kwargs)
        except Exception as exc:
            with cv:
                error = exc
                ready = True
                cv.notify_all()
            return
        with cv:
            hand_over = not abandoned
            if hand_over:
                result = conn
                ready = True
            cv.notify_all()
        if not hand_over:
            with contextlib.suppress(Exception):
                conn.close()

    threading.Thread(target=_dial, daemon=True).start()

    with cv:
        if not cv.wait_for(lambda: ready, timeout=timeout):
            abandoned = True
            raise DatasetStoreConnectionError(
                f"failed to connect to {store}: no answer within {timeout}s"
            )

    if error is not None:
        _drop_credentials(error)
        raise error
    assert result is not None
    return result


def _drop_credentials(exc: BaseException) -> None:
    """Drop the credentials a failed dial's error carries, in place, down its chain.

    The connector calls the Cloud SQL Admin API with the service account's bearer token. A
    refused call raises aiohttp's `ClientResponseError`, whose `repr` prints the request's
    headers. A token exchange that answers a malformed body raises google-auth's `RefreshError`
    with that body as its second argument.
    """
    from aiohttp import ClientResponseError, RequestInfo
    from google.auth.exceptions import GoogleAuthError
    from multidict import CIMultiDict, CIMultiDictProxy

    link: BaseException | None = exc
    seen: set[int] = set()
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        if isinstance(link, ClientResponseError):
            sent = link.request_info
            link.request_info = RequestInfo(
                sent.url, sent.method, CIMultiDictProxy(CIMultiDict()), sent.real_url
            )
            link.headers = None
            link.history = ()
            link.args = (link.request_info, ())
        elif isinstance(link, GoogleAuthError):
            link.args = link.args[:1]
        link = link.__cause__ or link.__context__


def bound_socket_io(conn: DBAPIConnection, *, timeout: float) -> None:
    """Bound each read and write on `conn` by `timeout`. pg8000 ignores its own `timeout` on
    supplied sockets, so set private `_usock` directly.

    This API is test-pinned. Missing `_usock` raises a connection error to
    keep query I/O bounded.
    """
    usock = getattr(conn, "_usock", None)
    if usock is None or not hasattr(usock, "settimeout"):
        raise DatasetStoreConnectionError(
            "connection has no usable _usock -- pg8000's private socket attribute contract broke"
        )
    usock.settimeout(timeout)


def _keep_error_names_only(conn: DBAPIConnection) -> None:
    """Drop what a Postgres error quotes as the driver reads it off the connection.

    The message, the detail and the statement can hold a row's values. An error raised from
    `conn` keeps its class, and its `args[0]` holds the fields of `_ERROR_NAMES` alone, so no
    log line, span, traceback or stored text built from it can state a value. The driver's table
    of message handlers is test-pinned. A connection without it raises a connection error.
    """
    handlers = getattr(conn, "message_types", None)
    if not isinstance(handlers, dict) or pg8000.core.ERROR_RESPONSE not in handlers:
        raise DatasetStoreConnectionError(
            "connection has no error handler to replace -- pg8000's `message_types` contract broke"
        )
    read_error = handlers[pg8000.core.ERROR_RESPONSE]

    def read_names(data: bytes, context: pg8000.core.Context) -> None:
        read_error(data, context)
        assert context.error is not None
        sent = context.error.args[0]
        context.error = pg8000.exceptions.DatabaseError(
            {key: sent[key] for key in _ERROR_NAMES if key in sent}
        )

    handlers[pg8000.core.ERROR_RESPONSE] = read_names


def _message(code: bytes, body: bytes) -> bytes:
    """One message to the server: its code, its length with the length's own four bytes, and
    `body`."""
    return code + struct.pack("!i", len(body) + 4) + body


def _statement_messages(
    statement: str, params: Sequence[str | None], oids: Sequence[int], *, encoding: str
) -> bytes:
    """The messages that run `statement` once: parse, describe, bind, execute and one sync.

    `params` are the texts of the values, `None` for a null, and `oids` their types, -1 where
    the server chooses. Raises before any byte exists to send when a text has no form in
    `encoding`.
    """
    core = pg8000.core
    parse = [core.NULL_BYTE, statement.encode(encoding), core.NULL_BYTE]
    parse.append(struct.pack(f"!H{len(oids)}i", len(oids), *(max(oid, 0) for oid in oids)))
    # An unnamed portal and statement, with every parameter and every result column as text.
    bind = [core.NULL_BYTE, core.NULL_BYTE, struct.pack("!HH", 0, len(params))]
    for param in params:
        if param is None:
            bind.append(struct.pack("!i", -1))
        else:
            value = param.encode(encoding)
            bind += (struct.pack("!i", len(value)), value)
    bind.append(struct.pack("!H", 0))
    return b"".join(
        (
            _message(core.PARSE, b"".join(parse)),
            _message(core.DESCRIBE, core.STATEMENT + core.NULL_BYTE),
            _message(core.BIND, b"".join(bind)),
            core.EXECUTE_MSG,
            core.SYNC_MSG,
        )
    )


def _run_statements_in_one_round_trip(conn: DBAPIConnection) -> None:
    """Replace `execute_unnamed` on `conn`, which runs each statement with parameters, each
    commit and each rollback, with one that waits for the server once.

    The driver's own method waits after the parse, the describe and the execute. Here the statement
    and its parameters are encoded first and sent in one write, so a statement that cannot be
    encoded sends nothing. After an error the server skips to the sync, so the replies of one
    statement always end at one ready message. A `stream`, which a COPY takes, goes to the
    driver's own method.

    The method and the attributes read here are private to the driver and test-pinned. A
    connection without the method raises a connection error.
    """
    drivers_own = getattr(conn, "execute_unnamed", None)
    if drivers_own is None:
        raise DatasetStoreConnectionError(
            "connection has no `execute_unnamed` to replace -- pg8000's contract broke"
        )
    core_conn = cast(pg8000.core.CoreConnection, conn)

    def execute_unnamed(
        statement: str,
        vals: Iterable[object] = (),
        oids: Sequence[int] = (),
        stream: object | None = None,
    ) -> pg8000.core.Context:
        if stream is not None:
            return drivers_own(statement, vals=vals, oids=oids, stream=stream)
        messages = _statement_messages(
            statement,
            make_params(core_conn.py_types, vals),
            oids,
            encoding=core_conn._client_encoding,
        )
        sock = core_conn._sock
        if sock is None or sock.closed:
            raise pg8000.exceptions.InterfaceError("connection is closed")
        try:
            sock.write(messages)
            sock.flush()
        except OSError as exc:
            raise pg8000.exceptions.InterfaceError("network error") from exc
        context = pg8000.core.Context(statement)
        core_conn.handle_messages(context)
        return context

    core_conn.execute_unnamed = execute_unnamed


def connect(
    *,
    connector: object | None,
    instance_connection_name: str | None,
    host: str,
    port: int,
    database: str,
    user: str,
    password: str | None = None,
    enable_iam_auth: bool = False,
    timeout: float = CONNECT_TIMEOUT_SECONDS,
    store: str = "the database",
) -> DBAPIConnection:
    """Open one pg8000 connection via Cloud SQL Connector or plain TCP.

    The connector path uses IAM when enabled. Plain TCP requires a password.
    Transport and authentication failures become `DatasetStoreConnectionError`, which names
    `store` and no host, database or user. An error the
    server sends on the open connection states names and no values (`_keep_error_names_only`),
    and each statement takes one round trip (`_run_statements_in_one_round_trip`).
    """
    try:
        if connector is not None and instance_connection_name:
            kwargs: dict[str, object] = {
                "user": user,
                "db": database,
                "enable_iam_auth": enable_iam_auth,
            }
            if password is not None:
                kwargs["password"] = password
            conn = _connect_via_connector(
                cast(_Connector, connector),
                instance_connection_name,
                store=store,
                timeout=timeout,
                kwargs=kwargs,
            )
            bound_socket_io(conn, timeout=timeout)
            _keep_error_names_only(conn)
            _run_statements_in_one_round_trip(conn)
            return conn
        if password is None:
            raise DatasetStoreConnectionError(
                "plain-TCP connect requires a password (no IAM fallback without the connector)"
            )
        conn = pg8000.connect(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
            timeout=timeout,
        )
        _keep_error_names_only(conn)
        _run_statements_in_one_round_trip(conn)
        return conn
    except DatasetStoreConnectionError:
        raise
    except Exception as exc:
        status = getattr(exc, "status", None) or extract_sqlstate(exc)
        raise DatasetStoreConnectionError(
            f"failed to connect to {store}: {type(exc).__name__}" + (f" {status}" if status else "")
        ) from exc


def _validation_error_message(exc: ValidationError, *, env_prefix: str) -> str:
    """Format validation errors with the prefixed environment-variable name."""
    lines = [
        f"invalid env var {env_prefix}{'.'.join(str(part) for part in error['loc']).upper()}: "
        f"{error['msg']}"
        for error in exc.errors()
    ]
    return "; ".join(lines)


def required_env(name: str) -> str:
    """The environment variable `name`. Raises `DatasetStoreConfigError` naming it when unset."""
    if (value := os.environ.get(name)) is None:
        raise DatasetStoreConfigError(f"missing required env var {name}")
    return value


class BaseConnectionSettings(BaseSettings):
    """Everything `connect()` needs, read once from the environment.
    Shared by `dfo_apis.stores.database.connection.ConnectionSettings` and
    `dfo_apis.presentation.store.connection.PresentationStoreSettings`, which each
    set their own `env_prefix` (`DATASET_STORE_`/`PRESENTATION_STORE_`)
    and their own `database`/`pool_size` default. `user_var`/`password_var`
    (`from_env`'s own parameters) let each entrypoint point at its own
    role's env vars while sharing every other prefixed connection var.
    `config_error` names the exception type `from_env` raises for that
    subclass's prefix: `DatasetStoreConfigError` here,
    `PresentationStoreConfigError` for `PresentationStoreSettings`.
    """

    model_config = SettingsConfigDict(frozen=True)

    config_error: ClassVar[type[Exception]] = DatasetStoreConfigError
    store_name: ClassVar[str] = "the datasets store"
    """What a failed connection calls the store."""

    instance_connection_name: str | None = None
    host: str = "127.0.0.1"
    port: int = Field(default=5432, ge=1)
    database: str
    user: str = ""
    password: str | None = None
    enable_iam_auth: bool = False
    pool_size: int
    connect_timeout: float = Field(default=CONNECT_TIMEOUT_SECONDS, gt=0, allow_inf_nan=False)

    @field_validator("instance_connection_name", mode="before")
    @classmethod
    def _empty_string_is_unset(cls, value: object) -> object:
        return value or None

    @classmethod
    def from_env(
        cls,
        *,
        user_var: str,
        password_var: str | None = None,
        optional_password_var: str | None = None,
        enable_iam_auth: bool = False,
    ) -> Self:
        """Raise `config_error` with the environment variable and constraint for invalid settings.

        Port and pool size must be integers, pool size at least 1, and
        connect timeout finite and positive. Plain TCP reads the optional
        password when set. Unset optional passwords are allowed. A set instance connection name
        ignores the optional password, so a plain-TCP password never reaches the connector's IAM login.
        """
        try:
            user = os.environ[user_var]
        except KeyError:
            raise cls.config_error(f"missing required env var {user_var}") from None
        password = None
        if password_var is not None:
            try:
                password = os.environ[password_var]
            except KeyError:
                raise cls.config_error(f"missing required env var {password_var}") from None
        try:
            settings = cls(user=user, password=password, enable_iam_auth=enable_iam_auth)
        except ValidationError as exc:
            env_prefix = cls.model_config.get("env_prefix", "")
            raise cls.config_error(_validation_error_message(exc, env_prefix=env_prefix)) from exc
        if (
            password_var is None
            and optional_password_var is not None
            and settings.instance_connection_name is None
        ):
            settings = settings.model_copy(
                update={"password": os.environ.get(optional_password_var)}
            )
        return settings

    def connect_callable(self, *, connector: object | None) -> Callable[..., DBAPIConnection]:
        """A callable suitable for `ConnectionPool(connect=...)` or
        `migrate.apply_pending(connect=...)`. It takes no argument, or the `timeout` of a dial
        shorter than `connect_timeout`.
        """

        def _connect(*, timeout: float | None = None) -> DBAPIConnection:
            return connect(
                connector=connector,
                instance_connection_name=self.instance_connection_name,
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                password=self.password,
                enable_iam_auth=self.enable_iam_auth,
                timeout=self.connect_timeout if timeout is None else timeout,
                store=self.store_name,
            )

        return _connect


class ConnectionSettings(BaseConnectionSettings):
    """`BaseConnectionSettings` under the `DATASET_STORE_` prefix.

    `pool_size` defaults to 10. It is smaller than the threads that can
    borrow: one `datasets_api` instance runs a read executor
    (`DatasetsBuildSettings.read_max_concurrency`, default 8), a work
    executor (`work_max_concurrency`, 6), an analysis executor
    (`analysis_max_concurrency`, 2) and an analysis key executor
    (`analysis_key_max_concurrency`, 4), 20 threads, beside the
    presentation surface's reads. The default holds because a borrow lasts
    one read or one write transaction and a borrower that finds the pool
    empty waits: `ConnectionPool.borrow` waits up to 30 seconds for a
    connection, then raises `PoolTimeoutError`, which doors answer as a
    retryable 503. A refresh waiting for a ledger reservation or a shared
    rebuild holds no connection, and at most the holders the byte ledger
    admits (`ByteLedger.most_holders`, 4 at the defaults)
    write at once, each holding up to two. `deps.build_ledger` calls
    `dfo_apis.datasets.runtime.config.check_pool_covers_holders` when it builds the ledger,
    and it refuses a `pool_size` below those holders' connections and two
    more. Postgres allows
    about 15 connections per tenant (`dfo_apis.stores.database.pool`), so a larger
    default would crowd other pools and instances. See `dfo_apis.datasets.serving.reads.serve`'s
    module docstring for the write path's borrow arithmetic.
    """

    model_config = SettingsConfigDict(env_prefix="DATASET_STORE_", frozen=True)

    config_error: ClassVar[type[Exception]] = DatasetStoreConfigError

    database: str = "datasets"
    pool_size: int = Field(default=10, ge=1)
