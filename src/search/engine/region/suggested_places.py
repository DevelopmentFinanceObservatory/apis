"""The places a refusal offers in place of a name the question's data cannot use."""

import asyncio
import dataclasses
import logging
import time
from typing import Final

from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.indexes.code_index.model.multilaterals import COUNTRY_PREFIX
from dfo_data_tools.indexes.entity_resolution.pack.place_members import place_members
from dfo_data_tools.indexes.entity_resolution.resolver import Ambiguous, NotFound
from search.engine.region.phase_intake import is_oversized_group
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState

logger = logging.getLogger(__name__)

_CONTAINER: Final = "containedInPlace"
_READ_SECONDS: Final = 3.0
_MAX_STEPS: Final = 4
"""The levels read above a place to find its country: a city can sit in a county, a district
and a region."""

type _Places = dict[str, tuple[tuple[str, str], ...]]
"""The places offered for each refused name, each as its dcid and name."""


async def with_suggested_places(result: RegionResult, state: ResolveState) -> RegionResult:
    """`result`, a refusal of names, with the places its options offer
    (`RegionResult.suggested_places`): the resolver's near matches of a name it did not find, and
    the country a place is in where the data is not reported for the place. It offers none unless
    each refused name has one, as the question would be refused again, nor where the graph does
    not answer in time."""
    timeout = _READ_SECONDS
    if state.deadline is not None:
        timeout = min(timeout, (state.deadline - time.monotonic()) / 2)
    try:
        async with asyncio.timeout(timeout):
            if result.no_data_reason == "entity_not_resolved":
                places = await _near_places(result, state)
            elif result.no_data_reason == "entity_role_not_admitted":
                places = await _countries(result, state)
            else:
                return result
    except (GraphInfraError, TimeoutError) as exc:
        logger.warning("the places a refusal offers were not read: %r", exc)
        note_degraded_read("places a refusal offers")
        return result
    return dataclasses.replace(result, suggested_places=places if all(places.values()) else {})


async def _near_places(result: RegionResult, state: ResolveState) -> _Places:
    """The near matches the graph has of each name the resolver did not find, none for a name
    refused otherwise. An ambiguous name is left as it is, to be asked again."""
    resolutions = state.rcl.resolutions if state.rcl is not None else {}
    if any(is_oversized_group(found) for found in resolutions.values()):
        return {}
    near = {
        name: found.near_matches if isinstance(found, NotFound) else ()
        for name in result.unresolved_entity_names
        if not isinstance(found := resolutions.get(name), Ambiguous)
    }
    dcids = sorted({place.dcid for places in near.values() for place in places})
    held = await asyncio.to_thread(state.graph.node_types_batch, dcids) if dcids else {}
    return {
        name: tuple(
            (place.dcid, place.name)
            for place in places
            if held.get(place.dcid) and not place.only_alike
        )
        for name, places in near.items()
    }


async def _countries(result: RegionResult, state: ResolveState) -> _Places:
    """The country of each place the data is not reported for, under every name the part gives
    the place."""
    refused = {
        entity.text: entity.dcid if entity.unlisted is None else None
        for entity in result.role_not_admitted_entities
    }
    nodes = set(refused.values())
    refused |= {
        name: named.node.dcid
        for name, named in state.place_sets.items()
        if named.node is not None and named.node.dcid in nodes
    }
    parts = {dcid for dcid in refused.values() if dcid and not dcid.startswith(COUNTRY_PREFIX)}
    countries = await _countries_of(tuple(sorted(parts)), state)
    if not countries:
        return {}
    labels = await asyncio.to_thread(state.graph.node_labels_batch, sorted(set(countries.values())))
    return {
        name: ((country, labels[country]),)
        if dcid and (country := countries.get(dcid)) in labels
        else ()
        for name, dcid in refused.items()
    }


async def _countries_of(places: tuple[str, ...], state: ResolveState) -> dict[str, str]:
    """The country each of `places` is in, by the declared parts and then the graph's
    containment arcs. A place with none, or in several, is left out."""
    declared = place_members().parts
    above = {place: {place} for place in places}
    found: dict[str, str] = {}
    for _step in range(_MAX_STEPS):
        reading = {ref for refs in above.values() for ref in refs if ref not in declared}
        arcs = (
            await asyncio.to_thread(
                state.graph.node_arcs_many,
                sorted(reading),
                properties=(_CONTAINER,),
                deadline=state.deadline,
            )
            if reading
            else {}
        )
        containers = {ref: (arcs.get(ref) or {}).get(_CONTAINER, ()) for ref in reading}
        above = {
            place: {
                container
                for ref in refs
                for container in ((declared[ref],) if ref in declared else containers[ref])
            }
            for place, refs in above.items()
        }
        for place, refs in list(above.items()):
            countries = [ref for ref in refs if ref.startswith(COUNTRY_PREFIX)]
            if countries or not refs:
                del above[place]
            if len(countries) == 1:
                found[place] = countries[0]
        if not above:
            break
    return found
