"""Answer one stored dataset from its definition, with no question and no model call.

A described dataset (`entry.describe.DescribeEntry`) is read as stored. No containing total,
bilateral line or latest window is chosen for it as a fresh search would choose. Its members
are elected from its identity (`region.definition_read.resolve_definition`), and its Spec is minted
as its definition, under its id (`DefinitionPayload.minted_as`). Its scope sets every
axis to the option the definition selects and compiles to the definition (`_described_scope`).

A composite definition reads the table identity its option was set on
(`identity_edit.composite_table_identity`) with no observation preview and mints its Spec as
the composite (`DefinitionPayload.composite`). The composite's preview reads each of its
components (`composite_answer`), where the request embeds observations. Before it, and on a
request reading no preview, each component's read plan resolves with no row read, and the part
states the continuation and excluded runs those plans serve
(`composite_answer.settled_composite`). A definite part read as its identity states the
`bilateral_reading_unavailable` warning a fresh answer of it states (`_with_withheld_reading`).

An `EngineInputError` is the engine's refusal of the definition. A timeout or an
infrastructure error fails the request. Any other outcome is a part.

The definition read elects its members as the Datasets mint does. A member walk whose first page
truncates without proof reads the whole filtered set under a deadline
`resubmit_full_read_timeout_s` (90 s) from request start, and the definition read's later phases share
it. The wait for the definition read is bound by that deadline, since its reads end at
`params.deadline` (45 s) unless its walk ran the full read. A composite's component reads and
the sources listing run to `RegionResult.reads_deadline`, so they keep the request deadline
unless the definition read ran the full read.

The part books the time `_described_scope` and `_as_composite` take under the `served_entry` and
`as_composite` steps of its `timing_by_step`, a composite preview's read under
`composite_preview`, and the component-plan resolves under `composite_plans`, beside the steps
`resolve_definition` books.

A part whose answer stands on less than a later request may read (`RegionResult.degraded`)
marks the `DoneEvent` `degraded_leg`, as the parsed door does.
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
from dfo_apis.search.scope.axes.region import stored_region_groups
from dfo_apis.search.scope.state import ScopeState
from dfo_apis.search.scope.stored_scope import read_stored_scope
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
    """The monotonic deadline of a described dataset whose member walk runs the full read, for
    a request whose deadline is `deadline`: `resubmit_full_read_timeout_s` from request
    start where `deadline` is `request_timeout_s` from it."""
    return deadline + settings().resubmit_full_read_timeout_s - settings().request_timeout_s


@dataclasses.dataclass(frozen=True, slots=True)
class _ReadDefinition:
    """A stored definition as read: the scope it has, the table identity it read, the region
    and the ms its scope took to read (`_described_scope`)."""

    scope: PartScope
    read: BaseIdentity
    region: RegionResult
    served_entry_ms: int


def _described_scope(
    identity: BaseIdentity, *, identity_version: IdentityVersion, coverage: CoverageSnapshot
) -> PartScope:
    """The scope of the stored definition `identity` as stored (`StoredScope.compile` with no
    entry)."""
    built = read_stored_scope(
        identity, identity_version=identity_version, coverage=coverage
    ).compile(())
    assert isinstance(built, PartScope), "a describe posts no entry to refuse"
    return built


def _as_composite(
    region: RegionResult, identity: BaseIdentity, *, reads: ComponentReads
) -> RegionResult:
    """`region`, whose Spec `resolve_definition` minted as composite `identity`
    (`DefinitionPayload.composite`), including the composite's preview still to be read
    per component over `reads` (`composite_answer.CompositePreview`), which
    `composite_answer.settled_composite` reads."""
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
    """`region`, a definite answer read as its identity, including the
    `bilateral_reading_unavailable` warning a fresh answer of that identity includes where
    the bilateral default reaches it and cannot apply on a part with no provider axis
    (`scope_decision.bilateral_withheld_warning`), read over the facts its Spec states and
    the entries of its scope."""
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
    """The events of the answer to one stored dataset (module docstring)."""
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
        """The definition read in one worker thread. Its scope and its members both read
        coverage and scan families."""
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
                entity_groups=stored_region_groups(read, index=get_index()),
                populations=dict(table.populations),
                composite=identity if is_composite else None,
                minted_as=None if is_composite else identity,
                stored=True,
            ),
            graph=graph,
            sdmx=sdmx,
            coverage=params.coverage,
            # A composite's preview reads its components (`_as_composite`), so the table
            # identity it is resolved for reads none.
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
            # It reads coverage and scans families, so it runs off the event loop.
            region = await asyncio.to_thread(
                _with_withheld_reading,
                region,
                described.scope,
                coverage=params.coverage,
                identity_version=params.identity_version,
            )
        if definite and is_composite:
            started = now_ms()
            # The components read to the deadline the definition read's reads ran to, the
            # full-read bound where its member walk ran the full read.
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
        # The official providers its dataset reads.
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

    # A definition read that ran no full read ends by its reads' deadline, `params.deadline`.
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
