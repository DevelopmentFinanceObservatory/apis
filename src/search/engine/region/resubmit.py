"""Entry point for standard identity resubmission.

Reject pinned `StatVar` identities, then delegate to `_resolve_standard_promote`,
which elects the identity's members and rebuilds the shape from their arcs.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

from dfo_apis.search.families.identity_edit import (
    check_described_arm,
    check_not_composite,
    open_within,
    validate_edited_identity,
)
from dfo_apis.search.models.request import ResubmitIdentityPayload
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
from search.engine.region.resubmit_promote import _resolve_standard_promote
from search.engine.region.resubmit_request import (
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

# The materialise-to-build_spec chain is synchronous, so callers can run it in `asyncio.to_thread`.


def _with_nested_identity_pointer(exc: EngineInputError) -> EngineInputError:
    """Translate legacy adapter pointers to the nested request contract."""
    pointer = exc.pointer
    if pointer is None:
        return exc
    if pointer == "/input/slots" or pointer.startswith("/input/slots/"):
        nested_pointer = pointer.replace("/input/slots", "/input/identity/slots", 1)
    elif pointer == "/input/facets" or pointer.startswith("/input/facets/"):
        nested_pointer = pointer.replace("/input/facets", "/input/identity/facets", 1)
    else:
        return exc
    return EngineInputError(
        str(exc),
        code=exc.code,
        status=exc.status,
        pointer=nested_pointer,
        alternatives=exc.alternatives,
        cause=exc.cause,
    )


def composite_mint(
    identity: BaseIdentity,
    *,
    identity_version: IdentityVersion,
    coverage: CoverageSnapshot,
    read: BaseIdentity | None = None,
    read_populations: Mapping[str, RolePopulation] | None = None,
    facts: ScopeFacts | None = None,
) -> CompositeMint:
    """What a Spec answering composite `identity` is minted from (`CompositeMint`): its
    components with the years each serves (`elected_components`), read with facts of the
    release's code index, `coverage` and the loaded conversion tables alone
    (`download.composite_facts`), the catalogue bound when it is called,
    which its provenance facet and download read, and `read`, the identity the answer's
    rows are read for, with `read_populations`, the roles it binds to a population
    (`CompositeMint.read`). `facts` are those an earlier mint for the same part read under the
    same coverage and tables, and are built here without them. A caller builds it before any read narrows the catalogue to a
    source scope (`resubmit_request.pinned_provenance_scope`)."""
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


def _member_query_payload(inp: ResubmitIdentityPayload) -> ResubmitIdentityPayload:
    """`inp` reading the member query of its posted identity's definition plan
    (`stores.specs.definition_plan.DefinitionPlan.query`), with an identity version 2
    definition kept to mint (`ResubmitIdentityPayload.minted_as`). A version 2 definition is
    validated first, so a malformed one refuses before it is read. A spec1 identity already is
    a member query, validated by the promote."""
    if inp.identity.identity_version != 2:
        return inp
    validate_edited_identity(inp.identity, pointer="/input/identity")
    read = BaseIdentity.model_validate(posted_definition_plan(inp.identity).query)
    # A composite is minted as itself (`composite_mint`).
    minted_as = (
        inp.minted_as if inp.minted_as is not None or inp.composite is not None else inp.identity
    )
    return inp.model_copy(update={"identity": read, "minted_as": minted_as})


def resolve_spec_resubmit(
    *,
    identity_version: IdentityVersion,
    inp: ResubmitIdentityPayload,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    coverage: CoverageSnapshot,
    options: EngineOptions | None = None,
    full_read_deadline: float | None = None,
) -> RegionResult:
    """Resolve an identity without extract, recall, shape, or bind steps.

    Elect the identity's members as the Datasets mint does, re-read their arcs and
    rebuild the shape. Graph labels replace posted labels. A bound `facets.provenance`
    scopes every read to its refs before DFO precedence (`pinned_provenance_scope`), and a
    literal unit, a set of them or the national-currency form has every read of the
    elected members to that unit (`resubmit_request.identity_unit_held_reads`), as the
    Datasets mint reads them. A unit have that empties every place the read resolved raises
    `facet_not_available` (422) (`resubmit_request.emptied_unit_refusal`).
    `full_read_deadline` bounds a member walk's full read of a deep-root family and every
    phase after it (`_resolve_standard_promote`).

    A role `inp.populations` lists is read as the open role the caller posted, within the
    population's members (`identity_edit.open_within`): the identity the promote reads opens
    it, and its role-scope discovery reads only those members
    (`role_scope.discover_role_scope`).

    The promote reads the posted identity's definition plan (`posted_definition_plan`), the
    plan a build of it reads. An identity version 2 definition binds every family property it
    omits unbound and leaves out every `absent` slot. Every read admits only the facets of the
    datasets the plan admits (`plan_scoped_reads`), the composite's plan for a composite. Its
    Spec is minted as the posted definition (`ResubmitIdentityPayload.minted_as`). A family the
    working taxonomy does not state raises `requested_option_unavailable` (422).

    Pinned `StatVar` identities and composite identities (`identity_edit.check_not_composite`)
    raise `request_invalid` (400). Missing graph
    nodes produce `no_data`, except absent observationAbout role refs, which
    raise `invalid_role_ref` (422). An identity binding more places than a Spec permits
    raises `request_invalid` (400) in validation. Origin refs require a role-bearing shape.
    `coverage` and `options` include request-scoped enrichment inputs. `options=None` uses
    the un-enriched baseline. The result is `degraded` when the promote swallowed a read
    (`degraded_reads`). Its members are elected under the identity's window, and its
    preview reads rows in `options.preview_years` alone, where set
    (`fetch._build_observations`).

    Where `inp.composite` names the composite `inp.identity` is the table identity of, the
    Spec is minted as that composite (`composite_mint`), under its spec_id, its warnings
    keyed to it and its defaulted scope counted over its components
    (`CompositeMint.role_scope_warnings`).
    """
    validate_identity_version(identity_version)
    posted = inp.composite if inp.composite is not None else inp.identity
    # The identity is validated before its plan is read (`_member_query_payload`).
    inp = _member_query_payload(inp)
    plan = posted_definition_plan(posted) if posted.identity_version == 2 else None
    check_described_arm(inp.identity.shape, pointer="/input/identity/shape")
    check_not_composite(inp.identity, pointer="/input/identity/facets/provenance")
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
        inp = inp.model_copy(update={"identity": opened})

    # `_phase_materialise` checks origins after rebuilding the shape.
    # Role-bearing shapes bind origins on their origin axis. Standard shapes raise
    # `role_incompatible`.
    try:
        with (
            place_scope.waiting_once(),
            recording_degraded_reads() as lost,
            recording_un_blocked_places() as un_blocked,
            pinned_provenance_scope(inp.identity.facets, code_index=get_index()),
            plan_scoped_reads(plan),
        ):
            result = _resolve_standard_promote(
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
                stream_slot_options=_options.stream_slot_options,
                include_observations=_options.include_observations,
                stream_observations=_options.stream_observations,
                rate_cache=_options.rate_cache,
                population_memo=_options.population_memo,
                place_options_pool=_options.place_options_pool,
                coverage=coverage,
                composite=mint,
                preview_years=_options.preview_years,
            )
    except EngineInputError as exc:
        raise _with_nested_identity_pointer(exc) from exc
    result = with_un_unavailable_warning(result, un_blocked)
    # A read the promote swallowed marks the part degraded, so no cache stores it.
    return stating_lost_reads(result, lost)
