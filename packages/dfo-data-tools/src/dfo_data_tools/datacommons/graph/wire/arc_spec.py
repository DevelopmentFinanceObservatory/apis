from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final

NAME_ARC: Final[str] = "->[name]"
"""The property spec that reads a node's `name` arc alone, as `_arc_spec` writes it."""


_UNSAFE_FILTER_CHARS = frozenset(",:{}<>")


# Bracket-list arc specs reserve `[` and `]` as delimiters.
_UNSAFE_PROPERTY_CHARS = _UNSAFE_FILTER_CHARS | frozenset("[]")


def _arc_spec(properties: Sequence[str]) -> str:
    """`"->[p1,p2,...]"`, bracketed for one property too. The dev mixer answers a one-node
    `->name` read with an empty entry for nodes that have a name (`country/NGA`), and answers
    `->[name]` with the name, alone and grouped."""
    for prop in properties:
        reject_unsafe_property_token(prop)
    return f"->[{','.join(properties)}]"


def _reverse_arc_spec(property: str, filters: Mapping[str, str] | None) -> str:
    """`"<-prop"` bare, or `"<-prop{k:v,...}"` with `filters` applied,
    sorted by key for a deterministic request."""
    reject_unsafe_property_token(property)
    if not filters:
        return f"<-{property}"
    for key, value in filters.items():
        reject_unsafe_filter_token(key)
        reject_unsafe_filter_token(value)
    pairs = ",".join(f"{key}:{value}" for key, value in sorted(filters.items()))
    return f"<-{property}{{{pairs}}}"


def reject_unsafe_property_token(token: str) -> None:
    """Validate a property token for `->prop`, `<-prop` or `->[p1,p2,...]` syntax. Raise
    `ValueError` for reserved delimiters or whitespace.
    """
    _reject_unsafe_token(token, _UNSAFE_PROPERTY_CHARS)


def reject_unsafe_filter_token(token: str) -> None:
    """Validate a filter key or value for `<-prop{k:v,...}` syntax. Raise `ValueError` for
    reserved delimiters or whitespace.
    """
    _reject_unsafe_token(token, _UNSAFE_FILTER_CHARS)


def _reject_unsafe_token(token: str, unsafe_chars: frozenset[str]) -> None:
    if any(char in unsafe_chars or char.isspace() for char in token):
        raise ValueError(
            f"token {token!r} cannot be safely embedded in the graph's inline expression syntax"
        )
