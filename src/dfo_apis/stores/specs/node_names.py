from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from unicodedata import normalize


def canonical_id(ref: str, aliases: Mapping[str, str]) -> str:
    """In NFC, by the node's first name."""
    name = normalize("NFC", ref)
    return aliases.get(name, name)


def bound_ids(binding: Any, aliases: Mapping[str, str]) -> frozenset[str]:
    if isinstance(binding, Mapping):
        binding = binding.get("set", binding.get("exact"))
    refs: Iterable[str] = [binding] if isinstance(binding, str) else binding or ()
    return frozenset(canonical_id(ref, aliases) for ref in refs)


def node_names(
    ref: str, aliases: Mapping[str, str], later: Mapping[str, Sequence[str]] | None = None
) -> tuple[str, ...]:
    """The first name of `ref` and every later one, sorted.

    Stored definitions hold first names, while a renamed node is in the graph under a later one.
    """
    first = aliases.get(ref, ref)
    later = later_names(aliases) if later is None else later
    return (first, *later.get(first, ()))


def later_names(aliases: Mapping[str, str]) -> dict[str, list[str]]:
    inverted: dict[str, list[str]] = {}
    for name, first in sorted(aliases.items()):
        inverted.setdefault(first, []).append(name)
    return inverted
