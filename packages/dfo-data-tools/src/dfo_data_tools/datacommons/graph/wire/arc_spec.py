from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

NAME_ARC: Final[str] = "->[name]"

_UNSAFE_FILTER_CHARS = frozenset(",:{}<>")


# Bracket-list arc specs reserve `[` and `]` as delimiters.
_UNSAFE_PROPERTY_CHARS = _UNSAFE_FILTER_CHARS | frozenset("[]")


def arc_spec(properties: Sequence[str]) -> str:
    """Bracketed even for one property: the dev mixer can answer a one-node `->name` read empty for
    a node that has a name, and answers `->[name]` with it.
    """
    for prop in properties:
        reject_unsafe_property_token(prop)
    return f"->[{','.join(properties)}]"


def reverse_arc_spec(property: str, filters: Mapping[str, str] | None) -> str:
    """Filters are sorted by key for a deterministic request."""
    reject_unsafe_property_token(property)
    if not filters:
        return f"<-{property}"
    for key, value in filters.items():
        reject_unsafe_filter_token(key)
        reject_unsafe_filter_token(value)
    pairs = ",".join(f"{key}:{value}" for key, value in sorted(filters.items()))
    return f"<-{property}{{{pairs}}}"


def reject_unsafe_property_token(token: str) -> None:
    _reject_unsafe_token(token, _UNSAFE_PROPERTY_CHARS)


def reject_unsafe_filter_token(token: str) -> None:
    _reject_unsafe_token(token, _UNSAFE_FILTER_CHARS)


def _reject_unsafe_token(token: str, unsafe_chars: frozenset[str]) -> None:
    if any(char in unsafe_chars or char.isspace() for char in token):
        raise ValueError(
            f"token {token!r} cannot be safely embedded in the graph's inline expression syntax"
        )
