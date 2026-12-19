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


def recompute_identity(identity_definition: object) -> RecomputedIdentity:
    """Recompute identity from the parsed identity-core document, excluding the wire envelope.

    Raises the kit's `IdentityError` on schema failure, when compact JSON exceeds 65,536
    bytes, or when `entities` binds a role on the axis of one of `open_roles`
    (`_refuse_bound_open_axes`).
    """
    compact = json.dumps(identity_definition, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    if len(compact) > MAX_IDENTITY_DOCUMENT_BYTES:
        raise identity.IdentityError(
            "input_limit_exceeded",
            f"identity document is {len(compact)} bytes, exceeding the maximum of "
            f"{MAX_IDENTITY_DOCUMENT_BYTES}",
        )

    if isinstance(identity_definition, dict) and identity_definition.get("identity_version") == 2:
        canonical = registry_bytes(identity_definition)
    else:
        projection = identity.build_projection(identity_definition)
        _refuse_bound_open_axes(projection)
        canonical = identity.canonicalize(projection)
    spec_id = identity.mint_spec_id(canonical)
    identity_digest = hashlib.sha256(canonical).hexdigest()
    return RecomputedIdentity(
        spec_id=spec_id, identity_bytes=canonical, identity_digest=identity_digest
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
    encoded = bytes(encoded)
    if identity.mint_spec_id(encoded) != spec_id:
        logger.error("stored identity bytes of %s do not hash to it", spec_id)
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
    bytes (`stored_identity`). A row holds the canonical public definition, so those are the
    bytes its id hashes.

    Raises:
        StoredBytesMismatch: the row's bytes do not hash to `spec_id`.
        IdentityError: RFC 8785 cannot encode the row, or as `stored_identity` raises.
    """
    try:
        encoded = identity.canonicalize(dict(definition))
    except (ValueError, TypeError, UnicodeError) as error:
        raise identity.IdentityError("schema_violation", "Invalid JSON in definition") from error
    return stored_identity(spec_id, encoded)
