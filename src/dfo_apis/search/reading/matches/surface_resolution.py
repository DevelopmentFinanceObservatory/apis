"""Resolve each entity through the query words that name it.

A qualified surface ("Asia (DAC)") is resolved alone, so a named aggregate never widens. Otherwise
surface and name resolve in one batch: the surface leads when one adds words to the other, and the
name leads when it rewrites the surface, as "Canadian" alone matches two US towns.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_data_tools.indexes.entity_resolution.resolver import (
    EntityResolver,
)
from dfo_data_tools.indexes.entity_resolution.types import (
    Ambiguous,
    Entity,
    NotFound,
    NotHeld,
    Resolution,
    Resolved,
)


def is_surface(words: str, name: str) -> bool:
    return normalize(words) != normalize(name)


def _is_qualified(surface: str, name: str) -> bool:
    return "(" in surface and "(" not in name


def _adds_words(surface: str, name: str) -> bool:
    folded = surface.casefold()
    return folded != name.casefold() and bool(
        re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", folded)
    )


def _texts(name: str, surface: str | None) -> list[str]:
    if surface is None:
        return [name]
    if _is_qualified(surface, name):
        return [surface]
    return [surface, name]


def _settle(name: str, surface: str | None, by_text: Mapping[str, Resolution]) -> Resolution:
    if surface is None:
        return by_text[name]
    through_surface = by_text[surface]
    if _is_qualified(surface, name):
        return through_surface
    own = by_text[name]
    expands = _adds_words(name, surface)
    surface_leads = expands or _adds_words(surface, name)
    lead, other = (through_surface, own) if surface_leads else (own, through_surface)
    if isinstance(lead, NotFound):
        return other
    if isinstance(lead, NotHeld):
        return lead if isinstance(other, NotFound) else other
    if (
        isinstance(lead, Ambiguous)
        and isinstance(other, Resolved)
        and other.entity.dcid in {candidate.dcid for candidate in lead.candidates}
        and (not expands or _sole_of_its_kind(other.entity, lead.candidates))
    ):
        return other
    return lead


def _sole_of_its_kind(entity: Entity, candidates: Sequence[Entity]) -> bool:
    """So "Trinidad and Tobago" settles "Trinidad" against a town, while "Congo" names two countries
    and stays ambiguous.
    """
    return all(c.kind != entity.kind for c in candidates if c.dcid != entity.dcid)


async def resolve_names(
    names: Sequence[str], *, resolver: EntityResolver, surfaces: Mapping[str, str]
) -> list[Resolution]:
    """Resolve `names` in one resolver call, in order; a name `surfaces` omits resolves as itself."""
    if not any(name in surfaces for name in names):
        return await resolver.resolve(list(names))
    texts = list(dict.fromkeys(text for name in names for text in _texts(name, surfaces.get(name))))
    by_text = dict(zip(texts, await resolver.resolve(texts), strict=True))
    return [_settle(name, surfaces.get(name), by_text) for name in names]
