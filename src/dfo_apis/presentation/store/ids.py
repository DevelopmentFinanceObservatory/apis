"""Mint `comp_` ULIDs and share ids.

A share id is 8 characters of `[A-Za-z0-9]`, the shape of the website's `/s/<id>` links, so imported
shares keep their ids. The store checks each minted id against every stored one.
"""

from __future__ import annotations

import os
import re
import secrets
import string
import time

__all__ = [
    "SHARE_ID_PATTERN",
    "mint_share_id",
    "mint_v2_component_id",
    "new_ulid",
]

_CROCKFORD_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_TIMESTAMP_BYTES = 6
_RANDOMNESS_BYTES = 10

_SHARE_ID_ALPHABET = string.ascii_letters + string.digits
_SHARE_ID_LENGTH = 8
SHARE_ID_PATTERN = re.compile(rf"[A-Za-z0-9]{{{_SHARE_ID_LENGTH}}}")


def _encode_crockford32(data: bytes) -> str:
    value = int.from_bytes(data, "big")
    bit_length = len(data) * 8
    char_count = -(-bit_length // 5)  # ceil division, no float rounding
    return "".join(
        _CROCKFORD_ALPHABET[(value >> shift) & 0x1F]
        for shift in range((char_count - 1) * 5, -1, -5)
    )


def new_ulid(*, now_ms: int | None = None) -> str:
    """`now_ms` is for deterministic tests."""
    timestamp_ms = int(time.time() * 1000) if now_ms is None else now_ms
    timestamp_bytes = timestamp_ms.to_bytes(_TIMESTAMP_BYTES, "big")
    randomness = os.urandom(_RANDOMNESS_BYTES)
    return _encode_crockford32(timestamp_bytes + randomness)


def mint_v2_component_id() -> str:
    return f"comp_{new_ulid()}"


def mint_share_id() -> str:
    return "".join(secrets.choice(_SHARE_ID_ALPHABET) for _ in range(_SHARE_ID_LENGTH))
