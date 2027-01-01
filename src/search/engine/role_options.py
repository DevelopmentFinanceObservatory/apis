"""Compute role options with a shared deadline and response cache."""

from __future__ import annotations

import functools
import time

from dfo_apis.search.models.options import OptionsRequest
from dfo_apis.search.runtime.budgets.deadline import await_read
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import EngineInfraError
from dfo_apis.stores.specs.definition_plan import DefinitionPlan
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.read_identity import reader_identity
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot, get_coverage_service
from dfo_data_tools.platform.runtime.build import build_commit
from search.engine.deps import SearchDeps
from search.engine.options.options_response_cache import ComputedOptions, options_response_cache_key
from search.engine.options.resolve import ResolvedOptionsTarget, resolve_options_target
from search.engine.options.surface import compute_options
from search.engine.region.definition_request import options_definition_plan, plan_scoped_reads


async def role_options(
    body: OptionsRequest, deps: SearchDeps, *, directional_coverage: bool = False
) -> ComputedOptions:
    """The options of `body`'s role and their warnings, through the response cache when `deps` has
    one.

    An identity version 2 body is read under its definition plan's scope, and that one plan reaches
    both the cache key and the compute, so definitions with and without party totals never share
    options. The caller refreshes the generation stamp first.

    Raises `EngineInputError`, `EngineInfraError` (materialise graph client not initialised) and
    `TimeoutError` (deadline passed).
    """
    plan = options_definition_plan(body.identity)
    with plan_scoped_reads(plan):
        return await _role_options(body, deps, plan=plan, directional_coverage=directional_coverage)


async def role_target(body: OptionsRequest, deps: SearchDeps) -> ResolvedOptionsTarget:
    """`resolve_options_target` with no option read.

    Raises `EngineInputError` (such as `option_target_invalid`), `EngineInfraError` and
    `TimeoutError`.
    """
    with plan_scoped_reads(options_definition_plan(body.identity)):
        return await _role_target(
            body,
            deps,
            coverage=get_coverage_service().snapshot(),
            deadline=time.monotonic() + settings().request_timeout_s,
        )


async def _role_target(
    body: OptionsRequest, deps: SearchDeps, *, coverage: CoverageSnapshot, deadline: float
) -> ResolvedOptionsTarget:
    materialise_graph = deps.materialise_graph
    if materialise_graph is None:
        raise EngineInfraError("materialise graph client not initialised")
    # A separate worker hop provides a cancellation boundary. An elapsed deadline maps to 504.
    return await await_read(
        functools.partial(
            resolve_options_target,
            body,
            graph=deps.graph,
            materialise_graph=materialise_graph,
            population_memo=deps.population_memo,
            deadline=deadline,
            coverage=coverage,
        ),
        deadline=deadline,
    )


async def _role_options(
    body: OptionsRequest,
    deps: SearchDeps,
    *,
    plan: DefinitionPlan | None,
    directional_coverage: bool,
) -> ComputedOptions:
    # One definition plan serves both the cache key and the compute.
    materialise_graph = deps.materialise_graph
    if materialise_graph is None:
        raise EngineInfraError("materialise graph client not initialised")
    # The cache key and the compute must share one coverage snapshot and origin catalogue.
    coverage_snapshot = get_coverage_service().snapshot()
    catalogue = current_catalogue()
    # Separate worker hops provide a cancellation boundary. An elapsed deadline maps to 504.
    deadline = time.monotonic() + settings().request_timeout_s
    target = await _role_target(body, deps, coverage=coverage_snapshot, deadline=deadline)

    def _compute(compute_deadline: float) -> ComputedOptions:
        return compute_options(
            body,
            target,
            graph=deps.graph,
            deadline=compute_deadline,
            materialise_graph=materialise_graph,
            materialise_sdmx=deps.materialise_sdmx,
            coverage=coverage_snapshot,
            plan=plan,
            directional_coverage=directional_coverage,
        )

    engine_build = build_commit()
    options_response_cache = deps.options_response_cache
    if options_response_cache is not None:
        key = options_response_cache_key(
            body,
            target,
            build_commit=engine_build,
            coverage=coverage_snapshot,
            catalogue=catalogue,
            read=reader_identity(materialise_graph),
            plan=plan,
            directional_coverage=directional_coverage,
        )
        # A shared compute reads by its flight's deadline, so this request's deadline never
        # cuts a result others reuse. get_or_compute bounds this request's wait.
        return await options_response_cache.get_or_compute(key, _compute, deadline=deadline)
    return await await_read(functools.partial(_compute, deadline), deadline=deadline)
