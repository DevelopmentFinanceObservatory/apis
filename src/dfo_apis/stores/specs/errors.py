"""Typed registry errors.

Store failures omit raw driver messages.
"""

from __future__ import annotations

from dfo_data_tools.platform.wire.problem import Refusal


class SpecRegistryError(Exception):
    """Base for every spec_registry exception."""


class SpecIdMismatch(SpecRegistryError, Refusal):
    """Supplied and recomputed ids differ. Wire error is `spec_id_mismatch`."""

    code = "spec_id_mismatch"

    def __init__(self, *, supplied: str, computed: str) -> None:
        super().__init__(
            f"supplied spec_id {supplied!r} does not match the server-recomputed id {computed!r}"
        )
        self.supplied = supplied
        self.computed = computed


class IdentityCollision(SpecRegistryError, Refusal):
    """Canonical bytes differ at `subject_id`.

    Both versions are quarantined before this raises. Wire error is `internal_error`,
    fail-closed and non-retryable, and only the log names the id.
    """

    code = "internal_error"
    detail = "The build failed."

    def __init__(self, *, subject_id: str) -> None:
        super().__init__(
            f"identity collision at {subject_id!r}: byte-different content already held at this id"
        )
        self.subject_id = subject_id


class IdentityQuarantined(SpecRegistryError, Refusal):
    """`subject_id` is quarantined, so neither stored identity is authoritative.

    Wire error is `identity_quarantined`, fail-closed and non-retryable.
    """

    code = "identity_quarantined"

    def __init__(self, *, subject_id: str, id_kind: str) -> None:
        super().__init__(
            f"{id_kind} id {subject_id!r} is collision-quarantined; registration is "
            "refused until the quarantine is resolved"
        )
        self.subject_id = subject_id
        self.id_kind = id_kind


class SpecRegistryStoreError(SpecRegistryError):
    """Registry store failure with safe diagnostics only.

    Store-error text includes safe diagnostics without driver messages or exception context.
    Logs include the exception class and SQLSTATE when available. `transient` says that a later
    try can succeed (`connection.store_is_unavailable`).
    """

    def __init__(self, failure: str, *, transient: bool = False) -> None:
        super().__init__(failure)
        self.transient = transient


class StoredBytesMismatch(SpecRegistryError):
    """The stored identity version 2 bytes under `spec_id`, a registry row's or a definition
    row's, do not hash to it, so the row is not the definition the id names, and the bytes are
    never served. For registry bytes it reaches the route unchanged and answers `500
    internal_error` with the contract's retry action: the bytes are corrupted, the error log
    naming the id is the operator's signal, and a client that retries a few times does no harm.
    A definition row is a memo the next answer naming the dataset writes again, so its readers
    (`known._row_definition`, `builds.promote_definition`) read such a row as no row."""

    def __init__(self, *, spec_id: str) -> None:
        super().__init__(f"the stored identity bytes of {spec_id!r} do not hash to its id")
        self.spec_id = spec_id


class SpecRegistryUnavailable(SpecRegistryError, Refusal):
    """Pool borrow timed out before the write began. Wire error is retryable
    `service_unavailable`."""

    code = "service_unavailable"
    retryable = True
    detail = "the registry write pool had no connection free right now; retry"


def registry_is_unavailable(exc: BaseException) -> bool:
    """Whether `exc` says the registry could not answer and a later try can."""
    return isinstance(exc, SpecRegistryUnavailable) or (
        isinstance(exc, SpecRegistryStoreError) and exc.transient
    )
