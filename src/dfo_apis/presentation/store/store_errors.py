"""Store exceptions."""

from __future__ import annotations

from dfo_apis.stores.database.connection import default_is_broken
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, safe_diagnostics


def is_unique_violation(exc: Exception) -> bool:
    return extract_sqlstate(exc) == "23505"


def violated_constraint(exc: Exception) -> str | None:
    """The constraint or index name pg8000 reports in `args[0]["n"]`, or `None`."""
    if exc.args and isinstance(exc.args[0], dict):
        return exc.args[0].get("n")
    return None


class GeneratedIdCollision(Exception):
    """Retrying the create mints another id."""

    def __init__(self, *, subject_kind: str) -> None:
        self.subject_kind = subject_kind
        super().__init__(f"Generated {subject_kind} ID collision. Retry the request.")


class PresentationStoreUnavailable(Exception):
    """A driver failure with safe diagnostics and its SQLSTATE.

    Raise it after leaving `except`, so driver text and exception context stay out of the public
    error. Permanent failures map to a non-retryable 500, transient ones to a retryable 503.
    `connection_broken` makes the pool discard the connection.
    """

    def __init__(
        self, message: str, *, sqlstate: str | None = None, connection_broken: bool = False
    ) -> None:
        self.sqlstate = sqlstate
        self.connection_broken = connection_broken
        super().__init__(message)

    @classmethod
    def from_driver_failure(
        cls, action_detail: str, exc: Exception
    ) -> PresentationStoreUnavailable:
        """Build it inside `except` and raise it after leaving, so it has no `__context__`."""
        return cls(
            f"{action_detail}: {safe_diagnostics(exc)}",
            sqlstate=extract_sqlstate(exc),
            connection_broken=default_is_broken(exc),
        )


def is_broken(exc: BaseException) -> bool:
    """Also treats a `PresentationStoreUnavailable` from a dead connection as broken."""
    if isinstance(exc, PresentationStoreUnavailable):
        return exc.connection_broken
    return default_is_broken(exc)
