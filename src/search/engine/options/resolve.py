"""Resolve an options request into a server-derived target for `surface.py`, running no resubmit or
materialise pipeline.

The posted identity goes through the same authoritative core as every other door
(`validate_edited_identity`), since `BaseIdentity`'s schema does not refuse every cross-member
fault, such as two slots naming one property. The population is derived with the requested flow axis
open, as an edit binding that axis would post.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

from dfo_apis.search.families.identity_edit import (
    check_described_arm,
    composite_table_identity,
    open_requested_role,
    open_within,
    refuse_over_place_bound,
    validate_edited_identity,
)
from dfo_apis.search.families.values.measure_election import (
    refuse_source_outside_family,
)
from dfo_apis.search.families.values.walked_members import (
    canonicalise_identity,
)
from dfo_apis.search.models.options import (
    OptionsRequest,
)
from dfo_apis.search.models.terms.entity import (
    ResolvedEntity,
)
from dfo_apis.search.models.terms.grammar import (
    RequestedWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetBinding,
    IdentityShapeSchema,
    legacy_read_identity,
)
from dfo_apis.search.models.terms.role_kinds import graph_types
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.indexes.code_index.model.scope_conventions import RolePopulation
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.flow_family import flow_family
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.vocabulary.declared_roles import roles_by_axis
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from dfo_data_tools.platform.wire.named import cut, named_capped
from dfo_data_tools.platform.wire.problem import Alternative
from search.engine.options.population import OptionsPopulation, options_population
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.region.definition_request import _requested_window_from_identity
from search.engine.region.refs import confirm_dcids_present, refuse_wrong_kind


def _typed_anchors(
    identity: BaseIdentity, *, graph: EngineGraphClient
) -> tuple[ResolvedEntity, ...]:
    """Type every bound entity by its first type in one call. A missing or type-less dcid raises
    `invalid_role_ref`.
    """
    role_dcids = {role: dcids for role, dcids in identity.entities.items() if dcids}
    if not role_dcids:
        return ()
    types_by_dcid = confirm_dcids_present(
        role_dcids,
        read=graph.node_types_batch,
        pointer_for=lambda role, _absent: f"/identity/entities/{role}",
    )
    type_by_dcid = {dcid: types[0] for dcid, types in types_by_dcid.items()}
    return tuple(
        ResolvedEntity(ref=dcid, entity_type=type_by_dcid.get(dcid), role=cast(EntityRoleKey, role))
        for role, dcids in role_dcids.items()
        for dcid in dcids
    )


def _declared_axis_roles(population: OptionsPopulation) -> dict[RoleAxis, str]:
    """Map declared flow axes to role names. Two roles on one axis raise
    `role_signature_incompatible`.
    """
    try:
        return roles_by_axis(population.declared_roles)
    except ValueError as exc:
        raise EngineInputError(
            "the resolved StatVars declare two roles on the same flow axis, "
            "so the axis has no single role to enumerate",
            code="role_signature_incompatible",
            status=422,
            pointer="/for/role",
        ) from exc


def _check_entity_role_admission(
    identity: BaseIdentity, role_names_by_axis: dict[RoleAxis, str]
) -> None:
    """Refuse entity bindings the population's role signature cannot use, which the surface builders
    would silently ignore.
    """
    if not role_names_by_axis:
        for axis in ("origin", "destination"):
            dcids = identity.entities.get(axis, [])
            if dcids:
                detail = (
                    f"{axis} reference(s) {named_capped(dcids)} are not a role this "
                    "identity's resolved StatVars declare; its members assert "
                    "no directional role"
                )
                raise EngineInputError(
                    detail,
                    code="role_incompatible",
                    status=422,
                    pointer=f"/identity/entities/{axis}",
                )
        return
    if identity.entities.get("observationAbout"):
        detail = "observationAbout entity references are not valid for a directional shape"
        raise EngineInputError(
            detail,
            code="role_incompatible",
            status=422,
            pointer="/identity/entities/observationAbout",
        )
    for axis in ("origin", "destination"):
        dcids = identity.entities.get(axis, [])
        if dcids and axis not in role_names_by_axis:
            detail = (
                f"{axis} reference(s) {named_capped(dcids)} name a flow axis this "
                "identity's resolved StatVars declare no role for; declared "
                f"axes are {', '.join(sorted(role_names_by_axis))}"
            )
            raise EngineInputError(
                detail,
                code="role_incompatible",
                status=422,
                pointer=f"/identity/entities/{axis}",
            )


def _check_role_target(req: OptionsRequest, role_names_by_axis: dict[RoleAxis, str]) -> None:
    """Refuse `option_target_invalid` for a `for.role` the declared role signature does not accept.
    A subject-only population accepts only `observationAbout`, a role-bearing one only its flow
    axes.
    """
    declared_axes: tuple[str, ...] = tuple(sorted(role_names_by_axis)) or ("observationAbout",)
    if req.for_.role in declared_axes:
        return
    raise EngineInputError(
        f"{cut(req.for_.role)!r} is not a role this definition's resolved StatVars "
        f"declare; the resolved shape declares {', '.join(declared_axes)}",
        code="option_target_invalid",
        status=422,
        pointer="/for/role",
        alternatives=[Alternative(ref=axis, label=axis) for axis in declared_axes],
    )


@dataclass(frozen=True)
class ResolvedOptionsTarget:
    """Resolved inputs for one role's option surface.

    `identity` has the requested flow axis open. `sides` has the population of each flow axis a
    posted composite reads on one side alone, and `within` the members each role bound to a
    population is open within.
    """

    identity: BaseIdentity
    population: OptionsPopulation
    anchors: tuple[ResolvedEntity, ...]
    facets: dict[str, IdentityFacetBinding] | None
    requested_window: RequestedWindow | None
    role_names_by_axis: dict[RoleAxis, str]
    sides: Mapping[RoleAxis, RolePopulation] = field(default_factory=dict)
    within: Mapping[RoleAxis, frozenset[str]] = field(default_factory=dict)


def resolve_options_target(
    req: OptionsRequest,
    *,
    graph: EngineGraphClient,
    materialise_graph: GraphReader,
    population_memo: OptionsPopulationMemo | None = None,
    deadline: float | None = None,
    coverage: CoverageSnapshot | None = None,
) -> ResolvedOptionsTarget:
    """Resolve the posted request into the target the options surface uses.

    `coverage` checks a posted composite's population, the release's where None. `deadline` bounds
    the population's graph walk and a memo follower's wait.

    Raises:
        EngineInputError: a pinned or invalid identity, a source that does not publish the family,
            too many places, a composite that cannot be read, a population
            `options_population` refuses, an unknown or wrong-kind entity, an entity or `for.role`
            the population does not serve.
    """
    identity = req.identity
    # This door has no entry wrapper, so pointers are under `/identity`, not `/input/identity`.
    check_described_arm(identity.shape, pointer="/identity/shape")
    validate_edited_identity(identity, pointer="/identity")
    # In an identity version 2 definition an omitted family property is unbound and an `absent` slot
    # is left out.
    identity = legacy_read_identity(identity)
    # A composite's options are those of the identity its option was set on. A role it binds to a
    # population is the posted open role, read within the population's members.
    try:
        table = composite_table_identity(identity, pointer="/identity", coverage=coverage)
    except EngineInputError as exc:
        if exc.code != "requested_option_unavailable":
            raise
        # This door registers no scope refusal, so an unreadable composite is a facet binding it
        # cannot serve.
        raise EngineInputError(
            str(exc),
            code="facet_not_available",
            status=422,
            pointer=exc.pointer,
            alternatives=exc.alternatives,
            cause=exc.cause,
        ) from exc
    identity, within = open_within(table.identity, table.populations)
    refuse_over_place_bound(identity.entities, pointer="/identity/entities")
    identity = canonicalise_identity(identity)
    identity = open_requested_role(identity, role=req.for_.role)
    refuse_source_outside_family(identity, pointer="/identity/facets/provenance")

    # Anchors first: the cheap typing read refuses an unknown ref before the expensive population
    # read.
    anchors = _typed_anchors(identity, graph=graph)
    population = (
        population_memo.get_or_derive(identity, materialise_graph, deadline=deadline)
        if population_memo is not None
        else options_population(identity, materialise_graph, deadline=deadline)
    )
    role_names_by_axis = _declared_axis_roles(population)
    _check_entity_role_admission(identity, role_names_by_axis)
    if role_names_by_axis:
        refuse_wrong_kind(
            identity.entities,
            read_types=graph_types(graph),
            family=flow_family(
                index=get_index(),
                population_type=(
                    identity.shape.population_type
                    if isinstance(identity.shape, IdentityShapeSchema)
                    else None
                ),
                stat_vars=population.stat_var_dcids,
                members=(),
            ),
            pointer_prefix="/identity",
        )
    _check_role_target(req, role_names_by_axis)

    return ResolvedOptionsTarget(
        identity=identity,
        population=population,
        anchors=anchors,
        facets=identity.facets,
        requested_window=_requested_window_from_identity(identity.requested_window),
        role_names_by_axis=role_names_by_axis,
        sides=table.sides,
        within=within,
    )
