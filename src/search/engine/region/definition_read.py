"""Entry point for identity resubmission."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

from dfo_apis.search.families.identity_edit import (
    check_described_arm,
    open_within,
    validate_edited_identity,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.download import composite_facts
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.composite import CompositeMint, elected_components
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion, validate_identity_version
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, recording_un_blocked_places
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.conversion.member_conversion import request_conversion_reader
from dfo_data_tools.materialise.reads import place_scope
from search.engine.region.definition_phases import _read_by_phases
from search.engine.region.definition_request import (
    DefinitionPayload,
    pinned_provenance_scope,
    plan_scoped_reads,
    posted_definition_plan,
)
from search.engine.region.result import RegionResult, stating_lost_reads
from search.engine.region.state import EngineOptions
from search.engine.region.un_system import with_un_unavailable_warning

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.scope_conventions import RolePopulation

logger = logging.getLogger(__name__)

# The materialise-to-`build_spec` chain is synchronous, so callers can run it in
# `asyncio.to_thread`.


def _nested_identity_pointer(pointer: str | None) -> str | None:
    if pointer is None:
        return None
    for part in ("slots", "facets"):
        if pointer == f"/input/{part}" or pointer.startswith(f"/input/{part}/"):
            return pointer.replace(f"/input/{part}", f"/input/identity/{part}", 1)
    return pointer


def composite_mint(
    identity: BaseIdentity,
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
    read: BaseIdentity | None = None,
    read_populations: Mapping[str, RolePopulation] | None = None,
    facts: ScopeFacts | None = None,
) -> CompositeMint:
    """What a Spec answering composite `identity` is minted from. Build it before any read narrows
    the catalogue to a source scope.
    """
    if facts is None:
        facts = composite_facts(
            coverage, identity_version=identity_version, catalogue=current_conversion_catalogue()
        )
    return CompositeMint(
        identity=identity,
        spec_id=identity_spec_id(identity),
        served=tuple(elected_components(identity, facts=facts)),
        facts=facts,
        catalogue=current_catalogue(),
        read=read,
        read_populations=dict(read_populations or {}),
    )


def _member_query_payload(inp: DefinitionPayload) -> DefinitionPayload:
    """`inp` reading the member query of its definition plan, keeping a version 2 definition to mint
    as. A version 2 one is validated first, so a malformed one refuses before it is read.
    """
    if inp.identity.identity_version != 2:
        return inp
    validate_edited_identity(inp.identity, pointer="/input/identity")
    read = BaseIdentity.model_validate(posted_definition_plan(inp.identity).query.document)
    minted_as = (
        inp.minted_as if inp.minted_as is not None or inp.composite is not None else inp.identity
    )
    return dataclasses.replace(inp, identity=read, minted_as=minted_as)


def resolve_definition(
    *,
    identity_version: IdentityVersion,
    inp: DefinitionPayload,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    coverage: CoverageSnapshot,
    options: EngineOptions | None = None,
    full_read_deadline: float | None = None,
) -> RegionResult:
    """Resolve an identity with no extract, recall, shape or bind steps.

    A pinned source scopes every read before DFO precedence, and a literal unit holds every read of
    the members to it. `result.degraded` is set where a read was swallowed. With `inp.composite` the
    Spec is minted as that composite. Callers post a composite's table identity, never the
    composite.

    Raises:
        EngineInputError: the identity cannot be read, including a pinned `StatVar`, a unit that
            empties every place and a family the taxonomy does not state.
    """
    validate_identity_version(identity_version)
    posted = inp.composite if inp.composite is not None else inp.identity
    inp = _member_query_payload(inp)
    plan = posted_definition_plan(posted) if posted.identity_version == 2 else None
    check_described_arm(inp.identity.shape, pointer="/input/identity/shape")
    _options = options if options is not None else EngineOptions()
    # Built before the identity's provenance pin narrows the catalogue.
    mint = (
        None
        if inp.composite is None
        else composite_mint(
            inp.composite,
            identity_version=identity_version,
            coverage=coverage,
            read=inp.identity,
            read_populations=inp.populations,
        )
    )
    opened, _ = open_within(inp.identity, inp.populations)
    if opened is not inp.identity:
        inp = dataclasses.replace(inp, identity=opened)

    try:
        with (
            place_scope.waiting_once(),
            recording_degraded_reads() as lost,
            recording_un_blocked_places() as un_blocked,
            pinned_provenance_scope(inp.identity.facets, code_index=get_index()),
            plan_scoped_reads(plan),
        ):
            result = _read_by_phases(
                inp,
                graph,
                identity_version=identity_version,
                sdmx=sdmx,
                deadline=_options.deadline,
                full_read_deadline=full_read_deadline,
                # One conversion memo serves every unit decision, coverage check and preview.
                materialise_graph=(
                    request_conversion_reader(_options.materialise_graph)
                    if _options.materialise_graph is not None
                    else None
                ),
                materialise_sdmx=_options.materialise_sdmx,
                include_option_coverage=_options.include_option_coverage,
                include_observations=_options.include_observations,
                rate_cache=_options.rate_cache,
                coverage=coverage,
                composite=mint,
                definition_plan=plan,
                preview_years=_options.preview_years,
            )
    except EngineInputError as exc:
        pointer = _nested_identity_pointer(exc.pointer)
        if pointer is None or pointer == exc.pointer:
            raise
        raise exc.at_pointer(pointer) from exc
    result = with_un_unavailable_warning(result, un_blocked)
    # A swallowed read marks the part degraded, so no cache stores it.
    return stating_lost_reads(result, lost)
