"""Shared slot- and place-options relaunch closures for definite region results.

Callers bind each region's probe context. Relaunches can target a merged spec. Resubmits
build separate closures because they invoke them from the event loop after a worker-thread run."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.spec.options import EntityOptions, SlotOptions
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.options.coverage import launch_slot_options_task
from dfo_apis.search.resolve.records.events import PlaceOptionsEvent
from dfo_apis.search.resolve.records.facet_probe import FacetProbe
from dfo_apis.search.resolve.records.probe_results import OptionProbeResult
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.vocabulary.roles import RoleAxis


def start_slot_options_relaunch(
    spec_id: str,
    opts: list[SlotOptions],
    facet_probe: FacetProbe | None = None,
    *,
    state: ResolveState,
    shape_draft: ShapeDraft,
    bindings: list[SlotBindingDraft],
    entities: Mapping[str, list[str]],
    open_axes: frozenset[RoleAxis],
    place_dcids: list[str] | None,
    entity_options: list[EntityOptions] | None,
    default_facet_probe: FacetProbe,
    facets_pinned: bool,
    variable_labels: Mapping[str, str],
    date_request: DateRequest | None,
) -> asyncio.Task[OptionProbeResult]:
    """Relaunch with this survivor's probe context and supplied spec id and slot options.

    A supplied facet probe overrides the survivor's probe, letting a merged result judge its
    options over every member. Each caller binds the other context when building the result,
    `facets_pinned` (whether the survivor's identity binds a facet), `variable_labels`
    (the survivor's member names) and `date_request` (the survivor's request) among it."""
    return launch_slot_options_task(
        spec_id,
        shape_draft,
        bindings,
        opts,
        entities=entities,
        open_axes=open_axes,
        date_request=date_request,
        graph=state.graph,
        sdmx=state.sdmx,
        materialise_graph=state.materialise_graph,
        place_dcids=place_dcids,
        entity_options=entity_options,
        facet_probe=facet_probe if facet_probe is not None else default_facet_probe,
        coverage=state.coverage.index,
        deadline=state.deadline,
        facets_pinned=facets_pinned,
        variable_labels=variable_labels,
    )


def start_place_options_relaunch(
    spec: Spec,
    *,
    state: ResolveState,
    place_options_materialise_graph: GraphReader,
) -> asyncio.Task[list[PlaceOptionsEvent]]:
    """Launch place options for `spec`, the region's current Spec, through
    `place_options.place_options_task`. A same-shape merge passes the merged Spec, so the
    task reads the merged identity, as a response cache hit of the answer does.

    The caller binds the context and ensures the place-options pool exists. Import the
    builder locally after package initialisation to avoid the import cycle."""
    from dfo_apis.search.resolve.options.place_options import place_options_task

    assert state.place_options_pool is not None
    return place_options_task(
        spec,
        graph=state.graph,
        sdmx=state.sdmx,
        materialise_graph=place_options_materialise_graph,
        materialise_sdmx=state.materialise_sdmx,
        pool=state.place_options_pool,
        coverage=state.coverage,
        population_memo=state.population_memo,
    )
