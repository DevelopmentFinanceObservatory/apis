"""Every name of a graph node under the node aliases (`v2.IdentityRules.aliases`)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from unicodedata import normalize


def canonical_id(ref: str, aliases: Mapping[str, str]) -> str:
    """The node `ref` as a stored definition names it: in NFC, by its first name."""
    name = normalize("NFC", ref)
    return aliases.get(name, name)


def bound_ids(binding: Any, aliases: Mapping[str, str]) -> frozenset[str]:
    """The ids, each in canonical form, that a public definition binds a slot or a role to by
    `binding`: one id, a list, a `set`, an `exact` one, or none."""
    if isinstance(binding, Mapping):
        binding = binding.get("set", binding.get("exact"))
    refs: Iterable[str] = [binding] if isinstance(binding, str) else binding or ()
    return frozenset(canonical_id(ref, aliases) for ref in refs)


def node_names(
    ref: str, aliases: Mapping[str, str], later: Mapping[str, Sequence[str]] | None = None
) -> tuple[str, ...]:
    """The name set of the node `ref` names under the node `aliases`: its first name, then
    every later name `aliases` maps to it, sorted. A stored definition holds first names, and
    after a rename the graph holds a later one. `later` is `aliases` inverted
    (`later_names`), passed by a caller that resolves many refs."""
    first = aliases.get(ref, ref)
    later = later_names(aliases) if later is None else later
    return (first, *later.get(first, ()))


def later_names(aliases: Mapping[str, str]) -> dict[str, list[str]]:
    """Each first name of `aliases`, with the later names that map to it, sorted."""
    inverted: dict[str, list[str]] = {}
    for name, first in sorted(aliases.items()):
        inverted.setdefault(first, []).append(name)
    return inverted
