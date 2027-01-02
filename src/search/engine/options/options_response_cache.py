"""Cache the option sets `compute_options` produces.

Identity and role validation run on every request, and a hit skips only the graph and SDMX work. The
key has every input that can change that work's result. Results with a failed or degraded read are
never stored.

Single flight per key: callers await a shared task through `asyncio.shield`, so a caller's timeout
or cancellation detaches only its wait. The flight has a separate deadline, so no caller's deadline
bounds the shared reads. Both option caches are created in the `search_surface` lifespan, so tests
with different fake graphs cannot share entries.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import cast

import rfc8785

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.models.options import OptionsRequest
from dfo_apis.search.models.terms.identity import IdentityFacetValueNationalCurrency
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_apis.stores.specs.definition_plan import DefinitionPlan
from dfo_data_tools.indexes.binding.read_identity import ReadIdentity
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.options.population_memo import _population_key
from search.engine.options.resolve import ResolvedOptionsTarget
from search.engine.options.surface import (
    _DEFAULT_PEER_TYPE,
    ComputedOptions,
    _directional_bound,
    _entities_with_role,
)


def _observation_about_key_component(req: OptionsRequest, target: ResolvedOptionsTarget) -> dict:
    """The key slice for `for.role == "observationAbout"`: the bound anchors' entity types for
    `peers`, so Kenya and Ghana share an entry, and their dcids for `children`, which depends on
    the anchor. No anchor reads as `_DEFAULT_PEER_TYPE`, as `compute_options` falls back to it.
    """
    anchors = _entities_with_role(list(target.anchors), "observationAbout")
    scope = req.for_.scope or "peers"
    if scope == "peers":
        anchor_types = {a.entity_type for a in anchors if a.entity_type} or {_DEFAULT_PEER_TYPE}
        return {"scope": "peers", "anchor_entity_types": sorted(anchor_types)}
    anchor_dcids = {a.ref for a in anchors}
    return {"scope": "children", "anchor_dcids": sorted(anchor_dcids)}


def _directional_key_component(
    target: ResolvedOptionsTarget, *, axis: RoleAxis
) -> dict[str, list[str]] | None:
    """The key slice for `origin` and `destination`, taken from `_directional_bound` so it cannot
    drift from what the surface filters by. Dcid sets are sorted, as their order changes nothing.
    """
    bound = _directional_bound(target, axis=axis)
    if not bound:
        return None
    return {coverage_role: sorted(dcids) for coverage_role, dcids in bound.items()}


def _national_currency_revision(target: ResolvedOptionsTarget) -> str | None:
    """The conversion catalogue's revision when `target` binds its unit to each place's national
    currency, else None. Its currency map decides which facets each place offers.
    """
    if not isinstance((target.facets or {}).get("unit"), IdentityFacetValueNationalCurrency):
        return None
    catalogue = current_conversion_catalogue()
    return catalogue.revision if catalogue is not None else None


def options_response_cache_key(
    req: OptionsRequest,
    target: ResolvedOptionsTarget,
    *,
    build_commit: str,
    coverage: CoverageSnapshot,
    catalogue: Catalogue,
    read: ReadIdentity,
    plan: DefinitionPlan | None,
    directional_coverage: bool = False,
) -> str:
    """The `OptionsResponseCache` key for `req` and `target`.

    The function is pure: the caller passes the same coverage snapshot, catalogue and plan it
    computes under. The one ambient read is the request scope's conversion catalogue.
    `directional_coverage` and `plan.read_key` enter the key only when set, so a version 1 door's
    key keeps the same bytes without them.
    """
    if req.for_.role == "observationAbout":
        axis_component: object = _observation_about_key_component(req, target)
    else:
        axis_component = _directional_key_component(target, axis=cast(RoleAxis, req.for_.role))

    window = target.requested_window
    if window is None or isinstance(window, str):
        window_doc: object = window
    else:
        window_doc = window.model_dump(mode="json", exclude_none=True)

    facets_doc = (
        {
            axis_name: binding.model_dump(mode="json", exclude_none=True)
            for axis_name, binding in target.facets.items()
        }
        if target.facets
        else None
    )

    document = {
        "build_commit": build_commit,
        "schema_version": req.schema_version,
        "population_key": _population_key(target.identity),
        "read": read.key,
        "role": req.for_.role,
        "include_coverage": bool(req.include_coverage),
        "axis": axis_component,
        "facets": facets_doc,
        "requested_window": window_doc,
        "coverage_stamp": coverage.cache_key,
        "origin_catalogue": catalogue.build_id,
        "un_system_enabled": catalogue.un_system_enabled,
        "conversion_catalogue": _national_currency_revision(target),
    }
    if directional_coverage:
        document["directional_coverage"] = True
    if plan is not None and (plan.family is not None or plan.party_totals_left_out):
        document["definition"] = plan.read_key
    canonical = rfc8785.dumps(document)
    return f"opt_{hashlib.sha256(canonical).hexdigest()}"


def is_cacheable(computed: ComputedOptions) -> bool:
    """Whether `computed` may be stored: no read failed and none was degraded. A stored result keeps
    its warnings.
    """
    return not computed.transient and not computed.degraded


def _recording_degraded(
    compute: Callable[[float], ComputedOptions],
) -> Callable[[float], ComputedOptions]:
    def recorded(deadline: float) -> ComputedOptions:
        with recording_degraded_reads() as lost:
            computed = compute(deadline)
        return computed if lost.storable else replace(computed, degraded=True)

    return recorded


class OptionsResponseCache:
    """Bounded, generation-keyed, single-flight cache of option results. Disabled mode only
    computes.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        max_entries: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        generation: GenerationProvider = UNKNOWN_GENERATION,
    ) -> None:
        self._enabled = (
            config.settings().options_response_cache_enabled if enabled is None else enabled
        )
        max_entries = (
            config.settings().options_response_cache_max_entries
            if max_entries is None
            else max_entries
        )
        if max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries!r}")
        self._cache: SingleFlightCache[str, ComputedOptions] = SingleFlightCache(
            maxsize=max_entries if self._enabled else 0,
            flight_timeout_s=config.settings().request_timeout_s,
            generation=generation,
            clock=clock,
        )

    async def get_or_compute(
        self, key: str, compute: Callable[[float], ComputedOptions], *, deadline: float
    ) -> ComputedOptions:
        """Return the cached result or compute it on a miss.

        Exceptions propagate and are not stored. `deadline` bounds only this caller's wait: timeout
        raises `asyncio.TimeoutError` and leaves the shared task running. `compute` receives the
        absolute deadline its reads must honour, the flight's unless the cache is disabled.
        """
        return await self._cache.aget_or_fetch(
            key, _recording_degraded(compute), deadline=deadline, is_cacheable=is_cacheable
        )

    def stats(self) -> Mapping[str, int]:
        return self._cache.stats()

    def clear(self) -> None:
        """Drop every stored entry and in-flight bookkeeping. A running task is not cancelled, and
        its publish is then a no-op.
        """
        self._cache.clear()
