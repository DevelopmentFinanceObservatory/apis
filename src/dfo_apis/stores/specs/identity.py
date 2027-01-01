"""Validate and canonicalise registry identity documents through `dfo_spec_kit.identity`."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass

from dfo_spec_kit import identity

from dfo_apis.stores.specs.errors import StoredBytesMismatch
from dfo_apis.stores.specs.runtime import registry_bytes, registry_projection
from dfo_apis.stores.specs.v2 import _refuse_bound_open_axes

logger = logging.getLogger(__name__)

# The adapter gets parsed values, so it enforces the kit's byte cap on compact JSON itself.
MAX_IDENTITY_DOCUMENT_BYTES = 65_536


@dataclass(frozen=True)
class RecomputedIdentity:
    spec_id: str
    identity_bytes: bytes
    identity_digest: str

    @property
    def identity(self) -> dict[str, object]:
        """The engine projection from the canonical bytes, so unregistered and registered ids read
        alike.
        """
        document = json.loads(self.identity_bytes)
        return registry_projection(document, str(document["identity_version"]))


def posted_identity(identity_definition: object) -> RecomputedIdentity:
    """Version 1 alone; a version 2 document raises `IdentityError`."""
    _refuse_oversized(identity_definition)
    projection = identity.build_projection(identity_definition)
    _refuse_bound_open_axes(projection)
    return _recomputed(identity.canonicalize(projection))


def recompute_identity(identity_definition: object) -> RecomputedIdentity:
    """Raises `IdentityError` on a schema failure, an oversize document or a role both bound and
    open.
    """
    if isinstance(identity_definition, dict) and identity_definition.get("identity_version") == 2:
        _refuse_oversized(identity_definition)
        return _recomputed(registry_bytes(identity_definition))
    return posted_identity(identity_definition)


def _recomputed(canonical: bytes) -> RecomputedIdentity:
    return RecomputedIdentity(
        spec_id=identity.mint_spec_id(canonical),
        identity_bytes=canonical,
        identity_digest=hashlib.sha256(canonical).hexdigest(),
    )


def _refuse_oversized(identity_definition: object) -> None:
    compact = json.dumps(identity_definition, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    if len(compact) > MAX_IDENTITY_DOCUMENT_BYTES:
        raise identity.IdentityError(
            "input_limit_exceeded",
            f"identity document is {len(compact)} bytes, exceeding the maximum of "
            f"{MAX_IDENTITY_DOCUMENT_BYTES}",
        )


def stored_identity(spec_id: str, encoded: bytes) -> RecomputedIdentity:
    """The stored version 2 definition, proved by its bytes alone.

    It reads no alias table, taxonomy or graph, so it reads back the same as long as stored. Every
    read and write-back of stored bytes goes through it. Raises `StoredBytesMismatch` or
    `IdentityError`.
    """
    try:
        return _proved(spec_id, encoded)
    except StoredBytesMismatch:
        logger.error("stored identity bytes of %s do not hash to it", spec_id)
        raise


def _proved(spec_id: str, encoded: bytes) -> RecomputedIdentity:
    encoded = bytes(encoded)
    if identity.mint_spec_id(encoded) != spec_id:
        raise StoredBytesMismatch(spec_id=spec_id)
    try:
        document = json.loads(encoded)
        reencoded = identity.canonicalize(document)
    except (ValueError, TypeError, UnicodeError) as error:
        raise identity.IdentityError("schema_violation", "Stored bytes are not JSON") from error
    if reencoded != encoded:
        raise identity.IdentityError(
            "schema_violation", "Stored bytes are not the RFC 8785 encoding of their parse"
        )
    version = document.get("identity_version") if isinstance(document, dict) else None
    if type(version) is not int or version != 2:
        raise identity.IdentityError(
            "unsupported_identity_version", "Stored bytes are not identity version 2"
        )
    registry_projection(document, "2")
    return RecomputedIdentity(
        spec_id=spec_id,
        identity_bytes=encoded,
        identity_digest=hashlib.sha256(encoded).hexdigest(),
    )


def row_identity(spec_id: str, definition: Mapping[str, object]) -> RecomputedIdentity:
    """As `stored_identity` for a definition row, with no log line."""
    try:
        encoded = identity.canonicalize(dict(definition))
    except (ValueError, TypeError, UnicodeError, AttributeError) as error:
        raise identity.IdentityError("schema_violation", "Invalid JSON in definition") from error
    return _proved(spec_id, encoded)


def read_row(spec_id: str, definition: object) -> RecomputedIdentity | None:
    """`row_identity`, or None with one error log, since a bad row reads as no row."""
    try:
        if not isinstance(definition, Mapping):
            raise identity.IdentityError("schema_violation", "Definition is not an object")
        return row_identity(spec_id, definition)
    except StoredBytesMismatch:
        logger.error("definition row of %s does not hash to it, read as no row", spec_id)
    except identity.IdentityError as exc:
        logger.error(
            "definition row of %s is no identity version 2 definition (%s), read as no row",
            spec_id,
            exc.category,
        )
    return None


def canonical_row(spec_id: str, definition: object) -> Mapping[str, object] | None:
    """The definition the row should hold, rewritten to its hashed bytes if possible, else None.

    It logs nothing; callers count what they rewrite and delete.
    """
    if not isinstance(definition, Mapping):
        return None
    try:
        row_identity(spec_id, definition)
    except (StoredBytesMismatch, identity.IdentityError):
        pass
    else:
        return definition
    try:
        canonical = registry_bytes(dict(definition))
        if identity.mint_spec_id(canonical) != spec_id:
            return None
        _proved(spec_id, canonical)
    except (identity.IdentityError, ValueError, TypeError, KeyError):
        return None
    return json.loads(canonical)
