from __future__ import annotations

import hashlib

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.fallback import FallbackBinder
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.binders.jev.binder import JevBinder
from dfo_apis.search.binding.binders.part_log import DirectBinder
from dfo_apis.search.binding.binders.shadow import ShadowBinder
from dfo_apis.search.reading.words.normalise import normalise_query
from dfo_apis.search.runtime.config import settings


def configured_binder(query: str | None = None) -> Binder:
    """The binder `Settings.binder` (``SEARCH_BINDER``) routes the request asking `query`
    to: Gemini for ``gemini``; for ``jev``, Jev with Gemini as its fallback when
    `routes_to_jev` picks the query, else Gemini; for ``shadow``, Gemini with Jev beside
    it on `Settings.jev_shadow_sample` of calls, or Gemini again on
    `Settings.jev_shadow_control` of those."""
    config = settings()
    match config.binder:
        case "gemini":
            return DirectBinder(GeminiBinder())
        case "jev" if routes_to_jev(query, config.jev_traffic_pct):
            return FallbackBinder(primary=JevBinder(), fallback=GeminiBinder())
        case "jev":
            return DirectBinder(GeminiBinder())
        case "shadow":
            return ShadowBinder(
                served=GeminiBinder(),
                shadow=JevBinder(),
                sample=config.jev_shadow_sample,
                control=config.jev_shadow_control,
            )


def routes_to_jev(query: str | None, percent: int) -> bool:
    """Hashes the normalised query, so a repeated query always takes the same binder.
    `surrogatepass` lets every string a request model accepts hash. No query text routes to Jev
    only at 100.
    """
    if percent >= 100:
        return True
    if query is None or percent <= 0:
        return False
    digest = hashlib.sha256(normalise_query(query).encode("utf-8", "surrogatepass")).digest()
    return int.from_bytes(digest[:8], "big") % 100 < percent
