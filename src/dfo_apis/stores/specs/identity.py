"""Validate and canonicalise registry identity documents through `dfo_spec_kit.identity`.
The adapter also stores the full SHA-256 digest beside the kit-minted `spec_id`.
"""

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

# The adapter receives parsed values, so it enforces the kit's 65,536-byte cap on compact JSON.
MAX_IDENTITY_DOCUMENT_BYTES = 65_536


@dataclass(frozen=True)
class RecomputedIdentity:
    """Server-recomputed id, canonical identity bytes, and their full SHA-256 digest."""

    spec_id: str
    identity_bytes: bytes
    identity_digest: str

    @property
    def identity(self) -> dict[str, object]:
        """The engine projection decoded from the stored canonical bytes.

        A registry reader returns this projection as
        `StoredDefinition.identity`, so a caller with an unregistered identity reads the
        same document a registration of it would serve.
        """
        document = json.loads(self.identity_bytes)
        return registry_projection(document, str(document["identity_version"]))


def posted_identity(identity_definition: object) -> RecomputedIdentity:
    """`recompute_identity` of a definition posted to an `/api` door, which takes identity
    version 1 alone, whatever `DFO_V2_IDENTITY` says. The kit's version 1 reader refuses an
    identity version 2 document with its `IdentityError`, as it refuses any other document
    that is not version 1.
    """
    _refuse_oversized(identity_definition)
    projection = identity.build_projection(identity_definition)
    _refuse_bound_open_axes(projection)
    return _recomputed(identity.canonicalize(projection))


def recompute_identity(identity_definition: object) -> RecomputedIdentity:
    """Recompute identity from the parsed identity-core document, excluding the wire envelope.

    Raises the kit's `IdentityError` on schema failure, when compact JSON exceeds 65,536
    bytes, or when `entities` binds a role on the axis of one of `open_roles`
    (`_refuse_bound_open_axes`).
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
    """The stored identity version 2 definition `encoded` of `spec_id`, proved by its bytes
    alone: they hash to `spec_id`, they are the RFC 8785 encoding of their own parse, and that
    parse is an identity version 2 document `registry_projection` reads. It reads no alias
    table, taxonomy or graph, so a stored definition reads back the same for as long as it is
    stored. Every read of stored version 2 bytes, and every write-back of them, goes through
    it.

    Raises:
        StoredBytesMismatch: `encoded` does not hash to `spec_id`, logged at error with the id.
        IdentityError: `encoded` is not the RFC 8785 encoding of an identity version 2
            document, or as `registry_projection` raises.
    """
    try:
        return _proved(spec_id, encoded)
    except StoredBytesMismatch:
        logger.error("stored identity bytes of %s do not hash to it", spec_id)
        raise


def _proved(spec_id: str, encoded: bytes) -> RecomputedIdentity:
    """`stored_identity` without its log line."""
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
    """The identity version 2 definition row `definition` of `spec_id`, proved by its RFC 8785
    bytes as `stored_identity` proves registry bytes, with no log line. A row holds the
    canonical public definition, so those are the bytes its id hashes.

    Raises:
        StoredBytesMismatch: the row's bytes do not hash to `spec_id`.
        IdentityError: RFC 8785 cannot encode the row, or as `stored_identity` raises.
    """
    try:
        encoded = identity.canonicalize(dict(definition))
    except (ValueError, TypeError, UnicodeError, AttributeError) as error:
        raise identity.IdentityError("schema_violation", "Invalid JSON in definition") from error
    return _proved(spec_id, encoded)


def read_row(spec_id: str, definition: object) -> RecomputedIdentity | None:
    """The identity version 2 definition row `definition` of `spec_id` read as `row_identity`
    reads it, or `None` for a row it does not read, a hash mismatch or a grammar failure,
    logged once at error naming the definition row and the id. A row is a memo the next
    answer naming the dataset writes again, so such a row is read as no row."""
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
    """The definition row `spec_id` should hold for the identity version 2 row `definition`:
    `definition` itself when `read_row` reads it, else its canonical form under the current
    rules (`runtime.registry_bytes`) when that hashes to `spec_id` and reads back, else `None`.
    A row in another order or in engine form is so rewritten to the bytes its id hashes, and
    only a row that names another definition, or none, is left without one. It logs nothing;
    its callers count what they rewrite and delete."""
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
