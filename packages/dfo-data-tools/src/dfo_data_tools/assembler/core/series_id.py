"""Deterministic series IDs from coordinates, stable across frame refreshes. No id exceeds the
spec-kit schemas' 64 characters.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

__all__ = ["Coordinates", "mint_series_id", "mint_series_ids"]

Coordinates = tuple[tuple[str, str | None], ...]

_PREFIX = "s_"
BASE_TAIL_LENGTH = 16
_MAX_TAIL_LENGTH = 62


def coordinates_digest(coordinates: Coordinates) -> str:
    """Distinguishes `None` from the string `"null"`."""
    ordered = sorted(coordinates, key=lambda pair: pair[0])
    preimage = json.dumps(ordered, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(preimage.encode("utf-8")).hexdigest()


def mint_series_id(*, coordinates: Coordinates) -> str:
    return f"{_PREFIX}{coordinates_digest(coordinates)[:BASE_TAIL_LENGTH]}"


def mint_series_ids(*, coordinates_list: Sequence[Coordinates]) -> tuple[str, ...]:
    """IDs for one response, extending colliding tails invariantly to input order."""
    digests = [coordinates_digest(coordinates) for coordinates in coordinates_list]
    groups: dict[str, list[int]] = {}
    for index, digest in enumerate(digests):
        groups.setdefault(digest[:BASE_TAIL_LENGTH], []).append(index)

    resolved = [""] * len(digests)
    for indices in groups.values():
        ranked = sorted(indices, key=lambda i: digests[i])
        for rank, index in enumerate(ranked):
            tail_length = min(BASE_TAIL_LENGTH + rank * 2, _MAX_TAIL_LENGTH)
            resolved[index] = f"{_PREFIX}{digests[index][:tail_length]}"
    return tuple(resolved)
