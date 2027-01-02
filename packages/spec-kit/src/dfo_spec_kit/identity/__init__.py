"""The spec1 identity scheme: role-slot projection, JCS and SHA-256 `spec_id` minting."""

from dfo_spec_kit.identity.core import (
    IDENTITY_VERSION,
    IdentityError,
    build_projection,
    canonicalize,
    mint_spec_id,
    parse_identity_bytes,
    spec_id_from_bytes,
    spec_id_from_value,
    validate_identity_core,
)

__all__ = [
    "IDENTITY_VERSION",
    "IdentityError",
    "build_projection",
    "canonicalize",
    "mint_spec_id",
    "parse_identity_bytes",
    "spec_id_from_bytes",
    "spec_id_from_value",
    "validate_identity_core",
]
