"""Mint `cmp_` and `cps_` ULIDs without a dependency, and 8-character share ids.

Each ULID encodes a 48-bit millisecond timestamp and 80 random bits as 26 Crockford Base32
characters. The big-endian timestamp keeps lexical order chronological. Randomness removes the
need for monotonic increments. Primary keys guard against collisions.

A share id is 8 characters drawn uniformly from the case-sensitive `[A-Za-z0-9]` alphabet, about
47.6 bits, the shape of the website's `/s/<id>` links, so imported website shares keep their ids
in the same space. The store checks each minted id against every stored one
(`dfo_apis.presentation.store.shares`).
"""

from __future__ import annotations

import os
import re
import secrets
import string
import time

__all__ = [
    "SHARE_ID_PATTERN",
    "mint_component_id",
    "mint_composition_id",
    "mint_share_id",
    "mint_v2_component_id",
    "new_ulid",
]

_CROCKFORD_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_TIMESTAMP_BYTES = 6
_RANDOMNESS_BYTES = 10
_ULID_CHARS = 26  # ceil(128 bits / 5 bits-per-char)

_SHARE_ID_ALPHABET = string.ascii_letters + string.digits
_SHARE_ID_LENGTH = 8
SHARE_ID_PATTERN = re.compile(rf"[A-Za-z0-9]{{{_SHARE_ID_LENGTH}}}")
"""A share id, minted here or kept from an imported website share."""


def _encode_crockford32(data: bytes) -> str:
    """Encode big-endian bytes as zero-padded Crockford Base32."""
    value = int.from_bytes(data, "big")
    bit_length = len(data) * 8
    char_count = -(-bit_length // 5)  # ceil division, no float rounding
    return "".join(
        _CROCKFORD_ALPHABET[(value >> shift) & 0x1F]
        for shift in range((char_count - 1) * 5, -1, -5)
    )


def new_ulid(*, now_ms: int | None = None) -> str:
    """Return a ULID, using `now_ms` for deterministic tests."""
    timestamp_ms = int(time.time() * 1000) if now_ms is None else now_ms
    timestamp_bytes = timestamp_ms.to_bytes(_TIMESTAMP_BYTES, "big")
    randomness = os.urandom(_RANDOMNESS_BYTES)
    return _encode_crockford32(timestamp_bytes + randomness)


def mint_component_id() -> str:
    return f"cmp_{new_ulid()}"


def mint_v2_component_id() -> str:
    """Mint a component id for the v2 surface."""
    return f"comp_{new_ulid()}"


def mint_composition_id() -> str:
    return f"cps_{new_ulid()}"


def mint_share_id() -> str:
    return "".join(secrets.choice(_SHARE_ID_ALPHABET) for _ in range(_SHARE_ID_LENGTH))
