"""Answer one stored dataset from its definition, with no question and no model call.

The dataset is read as stored, and its Spec is minted under its id. A composite reads the table
identity its option was set on, and its components' read plans are resolved even with no preview. An
`EngineInputError` is the engine's refusal of the definition, while a timeout or infrastructure
error fails the request. A degraded answer marks the `DoneEvent` `degraded_leg`.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import AsyncGenerator

from dfo_apis.search.families.identity_edit import composite_table_identity
from dfo_apis.search.models.parts.envelope import QueryEcho
from dfo_apis.search.models.spec.scope import PartScope
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.units.departures import warning_key
from dfo_apis.search.runtime.budgets.concurrency import bounded_semaphore
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.scope.state import ScopeState
from dfo_apis.search.scope.stored_scope import read_stored_scope, stored_groups
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.runtime.build import build_commit
from search.engine.conjoin import assemble_region
from search.engine.entry.describe import DescribeInput
from search.engine.entry.params import EntryParams
from search.engine.envelope import _terminal_events, now_ms
from search.engine.events import Event
from search.engine.region.composite_answer import (
    ComponentReads,
    CompositePreview,
    settled_composite,
)
from search.engine.region.definition_read import resolve_definition
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.result import (
    RegionResult,
    any_degraded,
    unserved_scope_refusal,
)
from search.engine.region.scope_decision import bilateral_withheld_warning, scope_facts
from search.engine.region.state import EngineOptions
from search.engine.region.whole_totals import stating_wholes
from search.engine.sources.wire import listed_sources


def full_read_deadline_for(deadline: float) -> float:
    """The deadline of a member walk that runs the full read, counted from request start."""
    return deadline + settings().resubmit_full_read_timeout_s - settings().request_timeout_s


@dataclasses.dataclass(frozen=True, slots=True)
class _ReadDefinition:
    scope: PartScope
    read: BaseIdentity
    region: RegionResult
    served_entry_ms: int


def _described_scope(
    identity: BaseIdentity, *, identity_version: IdentityVersion, coverage: CoverageSnapshot
) -> PartScope:
    built = read_stored_scope(
        identity, identity_version=identity_version, coverage=coverage
    ).compile(())
    assert isinstance(built, PartScope), "a describe posts no entry to refuse"
    return built


def _as_composite(
    region: RegionResult, identity: BaseIdentity, *, reads: ComponentReads
) -> RegionResult:
    assert region.spec.definition.identity == identity, "the definition read minted another Spec"
    return dataclasses.replace(
        region, pending_preview=CompositePreview(spec=region.spec, reads=reads)
    )


def _with_withheld_reading(
    region: RegionResult,
    scope: PartScope,
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
) -> RegionResult:
    """Adds the `bilateral_reading_unavailable` warning a fresh answer of the identity would have."""
    spec = region.spec
    warning = bilateral_withheld_warning(
        spec.spec_id,
        spec.definition.identity,
        selection=ScopeState(entries=tuple(scope.entries)),
        facts=scope_facts(
            spec,
            identity_version=identity_version,
            operations=(),
            excluded=frozenset(),
            coverage=coverage,
        ),
    )
    if warning is None or warning_key(warning) in set(map(warning_key, region.warnings)):
        return region
    return dataclasses.replace(region, warnings=(*region.warnings, warning))


async def handle(
    inp: DescribeInput,
    *,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    start_ms: int,
    params: EntryParams,
    rate_cache: RateTableCache | None = None,
) -> AsyncGenerator[Event]:
    identity = inp.entry.identity
    # One request-scoped semaphore bounds the definition read and a composite's component reads.
    sem = bounded_semaphore()
    full_read_deadline = full_read_deadline_for(params.deadline)

    options = EngineOptions(
        include_option_coverage=params.include_option_coverage,
        include_observations=params.include_observations,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        deadline=params.deadline,
    )

    component_reads = ComponentReads(
        identity_version=params.identity_version,
        graph=graph,
        sdmx=sdmx,
        coverage=params.coverage,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        deadline=params.deadline,
        catalogue=current_catalogue(),
    )

    def _read() -> _ReadDefinition:
        """In one worker thread, since scope and members both read coverage and scan families."""
        # A composite its components cannot serve refuses before its scope compiles.
        table = composite_table_identity(
            identity, pointer="/input/identity", coverage=params.coverage
        )
        started = now_ms()
        scope = _described_scope(
            identity, identity_version=params.identity_version, coverage=params.coverage
        )
        served_entry_ms = now_ms() - started
        read = table.identity
        is_composite = read is not identity
        region = resolve_definition(
            identity_version=params.identity_version,
            inp=DefinitionPayload(
                identity=read,
                entity_groups=stored_groups(read, index=get_index()),
                populations=dict(table.populations),
                composite=identity if is_composite else None,
                minted_as=None if is_composite else identity,
                stored=True,
            ),
            graph=graph,
            sdmx=sdmx,
            coverage=params.coverage,
            # The table identity of a composite reads no preview, since its components do.
            options=(
                dataclasses.replace(options, include_observations=False)
                if is_composite
                else options
            ),
            full_read_deadline=full_read_deadline,
        )
        return _ReadDefinition(
            scope=scope, read=read, region=region, served_entry_ms=served_entry_ms
        )

    async def _resolve() -> RegionResult:
        async with sem:
            described = await asyncio.to_thread(_read)
        region = described.region
        definite = region.status == "definite"
        is_composite = described.read is not identity
        steps = {"served_entry": described.served_entry_ms}
        if definite and not is_composite:
            region = await asyncio.to_thread(
                _with_withheld_reading,
                region,
                described.scope,
                coverage=params.coverage,
                identity_version=params.identity_version,
            )
        if definite and is_composite:
            started = now_ms()
            # Components read to the deadline the definition read ran to.
            reads = (
                component_reads
                if region.reads_deadline is None
                else dataclasses.replace(component_reads, deadline=region.reads_deadline)
            )
            region = _as_composite(region, identity, reads=reads)
            steps["as_composite"] = now_ms() - started
        answered = dataclasses.replace(
            region,
            timing_by_step={**region.timing_by_step, **steps},
            earliest_index=0,
            scope_choices=described.scope if definite else None,
            posted_identity=True,
        )
        answered = stating_wholes(answered, params.coverage.index, {})
        # Refused before a composite's components are read.
        if (refused := unserved_scope_refusal(answered)) is not None:
            return refused
        if definite and is_composite:
            return await settled_composite(
                answered,
                embed=params.include_observations,
                plans_semaphore=sem,
                preview_semaphore=sem,
            )
        return answered

    # The wait uses the full-read bound, since a read with no full walk already ends at
    # `params.deadline`.
    region = await await_bounded(_resolve(), deadline=full_read_deadline)
    response = assemble_region(
        region,
        query="",
        extra_warnings=[],
        start_ms=start_ms,
        engine_build=build_commit(),
        max_candidates=params.max_candidates,
        include_observations=params.include_observations,
        include_skills=params.include_skills,
        skills_index=params.skills_index,
        llm_usage=region.llm_usage,
        echo=QueryEcho(
            entry_path="dataset_resubmit",
            raw_query=None,
            normalized_query=None,
            extract_skipped=True,
        ),
    )
    response = await listed_sources(
        response,
        [region],
        identity_version=params.identity_version,
        coverage=params.coverage,
        deadline=max(params.deadline, region.reads_deadline or params.deadline),
    )
    for event in _terminal_events(response, degraded_leg=any_degraded([region])):
        yield event
