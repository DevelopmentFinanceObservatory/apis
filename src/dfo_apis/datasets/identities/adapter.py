"""Adapters for registering identities and materialising resolved `StatVar` shapes.

`build_identity_document` and `to_materialisation_request` handle one shape.
Described identities call them per member. `resolve_definition_members`
resolves pinned or described identities from the graph or code index.
`check_reproducible` validates roles with a resolved shape.
`rehydrate_definition` combines resolution and validation for stored definitions.
`verify_sidecar_definition` checks a supplied identity against its id.
`pinned_member_ref` extracts pinned refs for batch shape resolution.
A composite identity (`dfo_data_tools.indexes.code_index.model.composites`) resolves as the union of its component
identities' members, each shape tagged with its component (`composite_components`), and no
reader here takes its provenance pin as a table.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from dfo_spec_kit.identity import IDENTITY_VERSION, IdentityError, validate_identity_core

from dfo_apis.datasets.identities.shape import StatVarShape, resolve_shape
from dfo_apis.datasets.models.definition import CanonicalDefinition
from dfo_apis.datasets.models.options import (
    FacetNationalCurrencyBinding,
    FacetRefBinding,
    FacetUnitRequestBinding,
    Scope,
    UnitConstantPricesRequestBinding,
    UnitCurrentPricesRequestBinding,
    WindowAll,
    WindowLatest,
    WindowRange,
)
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.wire.codes.materialise import (
    CompositeUnservable,
    CompositeWindowUnsupported,
    CurrencyRoleUndeclared,
    DefinitionNotReproducible,
    InvalidRoleRef,
    MemberNotResolvable,
    RoleIncompatible,
    RoleSignatureIncompatible,
    SpecNotExportable,
)
from dfo_apis.stores.specs.definition import ROLES
from dfo_apis.stores.specs.errors import SpecIdMismatch
from dfo_apis.stores.specs.identity import posted_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.datacommons.sdmx.query import Among, EntityFilter
from dfo_data_tools.indexes.binding.catalogue import current_build_id, scoped_reads
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    ComponentIdentity,
    CompositeNotServable,
    PopulationUnavailable,
    component_identities,
    composite_ref,
    destination_population,
    reads_one_line,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import ComponentRole, CompositeDeclaration
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    SourceNotInFamily,
    absent_readings,
    antichain_minimal_rows,
    identity_family_query,
    index_decides,
    index_family,
    listed_group,
    pinned_refs,
)
from dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units import unit_for_stat_type
from dfo_data_tools.indexes.statvar_members.cache import (
    MemberEnumerator,
)
from dfo_data_tools.indexes.statvar_members.digest import (
    MemberFamily,
    member_family_of,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
)
from dfo_data_tools.indexes.statvar_members.reverse import (
    MemberQueryUnanchored,
    SlotBinding,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.materialise.facets.candidates import (
    ElectedDataset,
    FacetBinding,
    NationalCurrency,
    UnitRequest,
)
from dfo_data_tools.materialise.frames.stated_unit import stated_unit_of
from dfo_data_tools.materialise.rates.recipes import (
    RecipeNotDeclaredError,
    RoleAxisConflictError,
    SpecRole,
    graph_role_for_spec_role,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.errors import (
    DestinationUnclassifiedError,
    FacetNotAvailableError,
    OverCeilingError,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow, election_window
from dfo_data_tools.platform.vocabulary.declared_roles import axis_ambiguous_for
from dfo_data_tools.platform.vocabulary.roles import axis_for_role, declared_role_for
from dfo_data_tools.platform.wire.named import cut
from dfo_data_tools.platform.wire.problem import Alternative, ProblemIssue

# Identity documents store bare dcids. Shapes include the `dcid:` prefix.
_STAT_VAR_PREFIX = "dcid:"

logger = logging.getLogger(__name__)

# Maximum candidate ids named in a `MemberNotResolvable` refusal.
_MAX_NAMED_INCONSISTENT_CANDIDATES = 10

# The subject role is valid only when it is the `StatVar`'s sole declared role.
_OBSERVATION_ABOUT_ROLE = "observationAbout"

# The identity facet axis that names a dataset, and its wire pointer.
_PROVENANCE_AXIS = "provenance"
_PROVENANCE_POINTER = f"/facets/{_PROVENANCE_AXIS}"
# The identity facet axis a `statType` can fix (`dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units`).
_UNIT_AXIS = "unit"

# Probe role keys with `typeOf` to distinguish graph properties from other nodes.
_ROLE_EXISTENCE_PROBE = "typeOf"

# The member count exceeds `member_cap`. Narrowing the five-tuple requires
# another slot binding. Scope and window leave that count unchanged.
_MEMBER_CARDINALITY_OVER_CAP_REMEDY = (
    "Add another slot binding to the identity's own `slots` list to "
    "narrow the member set. A member_cardinality ceiling is fixed by the "
    "identity's own five-tuple and slots, so a narrower scope.entities or "
    "scope.window does not clear it; a narrower identity hashes to a "
    "different spec_id, so this registers a new definition rather than "
    "editing this one. A caller holding only spec_id gets that identity "
    "document from GET /api/datasets/{spec_id}, in the response's "
    "definition.identity field."
)

# A walk refuses `candidate_window` when the whole filtered reverse set has more subjects than
# the walk reads. The member total is unmeasured. `statvar_set.statvars` requires the `dcid:`
# prefix and names one `StatVar`, which it mints as a pinned spec.
_CANDIDATE_WINDOW_REMEDY = (
    "Add another slot binding to the identity's own `slots` list to narrow the set the walk "
    "reads; a narrower identity hashes to a different spec_id. Alternatively "
    'POST /api/datasets with kind "statvar_set" and statvars set to one StatVar dcid, '
    "written dcid:<ref>; that mints a different, pinned spec for that StatVar, one request "
    "per StatVar."
)


@dataclass(frozen=True)
class MemberReadBounds:
    """How far a described arm's member walk reads.

    A first reverse page that truncates without a confirmed root makes the walk read the
    whole filtered set, up to `subject_ceiling` subjects. Every graph read of the walk ends
    by `deadline`, a `time.monotonic()` instant."""

    subject_ceiling: int
    deadline: float


def member_read_bounds(
    settings: DatasetsBuildSettings, *, request_deadline: float | None
) -> MemberReadBounds:
    """The bounds of a walk starting now: `settings.member_subject_ceiling`, and
    `settings.member_read_seconds` from now or `request_deadline`, whichever is earlier."""
    deadline = time.monotonic() + settings.member_read_seconds
    if request_deadline is not None:
        deadline = min(deadline, request_deadline)
    return MemberReadBounds(subject_ceiling=settings.member_subject_ceiling, deadline=deadline)


def build_identity_document(
    shape: StatVarShape,
    *,
    scope: Scope | None,
    graph: GraphReader | None = None,
) -> dict[str, object]:
    """Build one pinned version 1 identity with an empty `slots` list and the request's scope.

    Shape constraints and declared roles guide materialisation outside the hash.
    `graph` classifies undeclared scope roles. When absent, those roles map to `InvalidRoleRef`.
    """
    entities = _identity_entities(shape, scope, graph=graph)
    document: dict[str, object] = {
        "identity_version": IDENTITY_VERSION,
        "shape": {"kind": "stat_var", "id": shape.stat_var.removeprefix(_STAT_VAR_PREFIX)},
        "slots": [],
        "entities": entities,
        "requested_window": _identity_window(scope),
    }
    facets = _identity_facets(scope)
    if facets:
        document["facets"] = facets
    return document


def _identity_entities(
    shape: StatVarShape, scope: Scope | None, *, graph: GraphReader | None
) -> dict[str, list[str]]:
    entities: dict[str, list[str]] = {}
    if scope is not None and scope.entities is not None:
        pinned_values = dict(shape.slots)
        # Track resolved roles separately because `entities` keeps caller spellings.
        resolved_keys: dict[str, str] = {}
        for role, refs in scope.entities.items():
            declared_role = declared_role_for(role, shape.declared_roles)
            if declared_role is None:
                if role == _OBSERVATION_ABOUT_ROLE:
                    raise RoleIncompatible(
                        stat_var=shape.stat_var, role=role, declared_roles=shape.declared_roles
                    )
                raise _undeclared_role_refusal(
                    shape.stat_var, role, declared_roles=shape.declared_roles, graph=graph
                )
            pinned_value = pinned_values.get(declared_role)
            if pinned_value is not None:
                raise RoleIncompatible(
                    stat_var=shape.stat_var,
                    role=role,
                    pinned_value=pinned_value,
                    declared_roles=shape.declared_roles,
                )
            collides_with = resolved_keys.get(declared_role)
            if collides_with is not None:
                raise _colliding_roles_refusal(
                    shape.stat_var,
                    role,
                    collides_with=collides_with,
                    declared_role=declared_role,
                    declared_roles=shape.declared_roles,
                )
            # Preserve caller spelling in the hashed identity. Translate at materialisation.
            resolved_keys[declared_role] = role
            entities[role] = list(refs)
    return entities


def _colliding_roles_refusal(
    stat_var: str,
    role: str,
    *,
    collides_with: str,
    declared_role: str,
    declared_roles: tuple[str, ...],
) -> RoleIncompatible:
    """Refuse keys that map to the same declared role and would collapse into one wire filter.

    `role` is the later key, `collides_with` the earlier one, and
    `declared_role` their shared role. The wire pointer uses `role`.
    """
    exc = RoleIncompatible(
        stat_var=stat_var,
        role=role,
        declared_roles=declared_roles,
        message=(
            f"stat_var {stat_var!r} scope.entities keys {collides_with!r} and {role!r} "
            f"name the same declared role {declared_role!r}"
        ),
    )
    return exc


def _ambiguous_axis_message(stat_var: str, role: str, declared_roles: tuple[str, ...]) -> str:
    """Name both declared roles when a scope key aliases their shared flow axis."""
    axis_roles = [declared for declared in declared_roles if axis_for_role(declared) == role]
    return (
        f"stat_var {stat_var!r} declares two roles, {axis_roles[0]!r} and {axis_roles[1]!r}, "
        f"on the {role!r} axis (its own observationProperties arc); the {role!r} binding is "
        "ambiguous and no single role can serve it"
    )


def _undeclared_role_refusal(
    stat_var: str, role: str, *, declared_roles: tuple[str, ...], graph: GraphReader | None
) -> InvalidRoleRef | RoleIncompatible:
    """Classify a scope key absent from the shape's declared roles.

    `observationAbout` is handled before this call.

    Return `RoleIncompatible` for a graph property and `InvalidRoleRef` for
    another node type or a missing graph. The returned error includes
    `declared_roles`. Ambiguous aliases preserve the graph-based error type
    and name both roles on the axis.
    """
    if graph is not None:
        arcs = graph.node_arc_values(role, properties=(_ROLE_EXISTENCE_PROBE,))
        if "Property" in arcs.get(_ROLE_EXISTENCE_PROBE, ()):
            return RoleIncompatible(
                stat_var=stat_var,
                role=role,
                declared_roles=declared_roles,
                message=(
                    _ambiguous_axis_message(stat_var, role, declared_roles)
                    if axis_ambiguous_for(role, declared_roles)
                    else None
                ),
            )
    if axis_ambiguous_for(role, declared_roles):
        return InvalidRoleRef(
            stat_var=stat_var,
            role=role,
            declared_roles=declared_roles,
            message=_ambiguous_axis_message(stat_var, role, declared_roles),
        )
    return InvalidRoleRef(stat_var=stat_var, role=role, declared_roles=declared_roles)


def _identity_window(scope: Scope | None) -> dict[str, object]:
    if scope is None or scope.window is None:
        return {"kind": "all"}
    return window_to_identity(scope.window)


def window_to_identity(window: WindowAll | WindowLatest | WindowRange) -> dict[str, object]:
    """Convert a wire `scope.window` to the identity-core `requested_window` form. `include`
    is written sorted and de-duplicated, and omitted when empty, as the identity core's
    normal form has it."""
    result: dict[str, object] = {"kind": window.kind}
    if window.kind == "range":
        if window.start_year is not None:
            result["start_year"] = window.start_year
        if window.end_year is not None:
            result["end_year"] = window.end_year
    if window.include:
        result["include"] = sorted(set(window.include))
    return result


def _identity_facets(scope: Scope | None) -> dict[str, object]:
    if scope is None or scope.facets is None:
        return {}
    return facets_to_identity(scope.facets)


def facets_to_identity(
    facets: Mapping[str, FacetRefBinding | FacetUnitRequestBinding | FacetNationalCurrencyBinding],
) -> dict[str, object]:
    """Convert facet bindings to identity form: unit requests use `request`, a
    national-currency binding `national_currency`, and others `ref`."""
    return {axis: _facet_to_identity(binding) for axis, binding in facets.items()}


def _facet_to_identity(
    binding: FacetRefBinding | FacetUnitRequestBinding | FacetNationalCurrencyBinding,
) -> dict[str, object]:
    if isinstance(binding, UnitConstantPricesRequestBinding | UnitCurrentPricesRequestBinding):
        return _unit_request_to_identity(binding)
    if isinstance(binding, FacetNationalCurrencyBinding):
        return {"state": "value", "national_currency": {"role": binding.national_currency.role}}
    return {"state": "value", "ref": binding.ref}


def _unit_request_to_identity(binding: FacetUnitRequestBinding) -> dict[str, object]:
    """Build the identity request.

    Preserve ISO or role currency and omit an unset base year.
    """
    currency: str | dict[str, object] = (
        binding.currency if isinstance(binding.currency, str) else {"role": binding.currency.role}
    )
    request: dict[str, object] = {"currency": currency, "prices": binding.prices}
    base_year = getattr(binding, "base_year", None)
    if base_year is not None:
        request["base_year"] = base_year
    return {"state": "value", "request": request}


def to_materialisation_request(
    identity: Mapping[str, object], *, shape: StatVarShape, code_index: CodeIndex
) -> MaterialisationRequest:
    """Convert an identity document and resolved shape to a materialisation request.

    `StatVar`, declared roles, and the elected dataset come from `shape`. Entity, facet,
    and window bindings come from the identity. Entity keys retain their hashed spelling
    in storage and map to declared graph roles for SDMX filters. Reproducibility
    checks reject unsupported roles before this call. `index_sourced` is
    derived from the same `CodeIndex`. Pinned shapes use the graph path.

    A facet uses one form, `ref` or a unit-axis `request`, and the provenance facet may
    also bind a set (`refs`). Each provenance ref binds its dataset's id
    (`CodeIndex.dataset_of`), the value a member's facet continues the axis, and the read's
    scope admits only the members the pin names. A set of one distinct dataset binds it as
    `ref` does. A set of several leaves provenance unbound for selection: the read is
    scoped to its refs (`pinned_provenance_scope`), and selection elects among them.
    Malformed bindings raise `IdentityError`. An undeclared role currency raises
    `CurrencyRoleUndeclared`. The caller adds the wire pointer.
    Validation covers facet-binding shape only.

    A shape resolved for a component of a composite (`StatVarShape.component`) reads that
    component's identity in place of `identity`, and the request identifies the component. A role
    the component binds to a population (`ComponentIdentity.populations`) is sent as
    `dfo_data_tools.datacommons.sdmx.query.Among` its members, so readers of rows read the members and readers of the names
    a caller asked for read the role as open.
    """
    component = shape.component
    populations = component.populations if component is not None else {}
    if component is not None:
        identity = component.identity
    entities = cast("Mapping[str, list[str]]", identity.get("entities", {}))
    role_bindings: dict[str, EntityFilter] = {}
    for role, refs in entities.items():
        declared_role = declared_role_for(role, shape.declared_roles)
        assert declared_role is not None, (
            f"identity {identity!r} binds entity role {role!r} that shape "
            f"declared_roles {shape.declared_roles!r} no longer declares; "
            "check_reproducible runs before materialisation and refuses this"
        )
        population = populations.get(role)
        role_bindings[declared_role] = (
            Among(members=tuple(refs), side=population.side)
            if population is not None
            else list(refs)
        )
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets", {}))
    facet_bindings: dict[str, FacetBinding] = {}
    for axis, binding in facets.items():
        has_ref = "ref" in binding
        has_request = "request" in binding
        has_national_currency = "national_currency" in binding
        if has_ref + has_request + has_national_currency > 1:
            raise IdentityError(
                "invalid_binding_shape",
                f"{axis} facet binding carries more than one of 'ref', 'request' and "
                "'national_currency'",
            )
        if axis == _PROVENANCE_AXIS and ("refs" in binding or isinstance(binding.get("ref"), str)):
            # A facet reads a member's dataset on the provenance axis, and the pin's scope
            # (`pinned_provenance_scope`) admits only the members it names, so a member ref
            # binds its dataset's id here.
            posted = binding["refs"] if "refs" in binding else (binding["ref"],)
            refs = tuple(dict.fromkeys(map(code_index.dataset_of, cast("Sequence[str]", posted))))
            if len(refs) == 1:
                facet_bindings[axis] = FacetBinding(state="bound", ref=refs[0])
            continue
        if has_national_currency:
            role = cast("Mapping[str, object]", binding["national_currency"])["role"]
            _require_currency_role(cast(str, role), shape=shape)
            facet_bindings[axis] = FacetBinding(
                state="national_currency",
                national_currency=NationalCurrency(role=cast("SpecRole", role)),
            )
        elif has_request:
            facet_bindings[axis] = FacetBinding(
                state="request",
                request=_unit_request_from_identity(
                    cast("Mapping[str, object]", binding["request"]), shape=shape
                ),
            )
        elif has_ref:
            # A null ref binds the facets that declare no value on the axis. The identity
            # core admits it on measurementMethod and unit only. A null unit on a `StatVar`
            # whose `statType` fixes a unit binds that unit, the one its facets state
            # (`dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units`), so an identity stored before facets
            # stated it mints as one binding the unit does.
            ref = cast("str | None", binding["ref"])
            if ref is None and axis == _UNIT_AXIS:
                ref = unit_for_stat_type(shape.stat_type)
            facet_bindings[axis] = FacetBinding(state="bound", ref=ref)
        else:
            raise IdentityError(
                "schema_violation",
                f"{axis} facet binding requires 'ref', 'request' or 'national_currency'",
            )
    window = identity_requested_window(identity)
    # The trace states these arcs for a pinned `StatVar` alone. A described identity names them
    # itself, with an unresolved denominator a shape cannot state.
    pinned = cast("Mapping[str, object]", identity.get("shape", {})).get("kind") == "stat_var"
    return MaterialisationRequest(
        stat_var=shape.stat_var,
        role_bindings=role_bindings,
        declared_roles=shape.declared_roles,
        facet_bindings=facet_bindings,
        window=window,
        index_sourced=_identity_is_index_sourced(identity, code_index=code_index),
        dataset=shape.dataset,
        family=admitted_family(identity, shape),
        stub_candidates=shape.stub_candidates,
        multi_valued_candidates=shape.multi_valued_candidates,
        component=component.role if component is not None else None,
        stat_type=shape.stat_type if pinned else None,
        measurement_denominator=shape.measurement_denominator if pinned else None,
        stated_unit=stated_unit_of(shape.stat_type),
    )


def identity_requested_window(
    identity: Mapping[str, object], *, clock_year: int | None = None
) -> RequestedWindow:
    """The window a request reads for `identity`'s `requested_window` (`requested_window`),
    an open end closed at `clock_year`, the current year when None."""
    return requested_window(
        cast("Mapping[str, object]", identity.get("requested_window", {"kind": "all"})),
        clock_year=clock_year,
    )


def provenance_pin(
    identity: Mapping[str, object], *, code_index: CodeIndex
) -> frozenset[str] | None:
    """The provenances `identity`'s `facets.provenance` binds, as a `ref` or a set of
    `refs` (`dfo_data_tools.indexes.code_index.views.members.pinned_refs`), or `None` when it binds none, whose facets the
    catalogue admits, as Search scopes a ref (`dfo_apis.search.scope.sources.read_provenances`).
    A declared dataset's id binds every member provenance (`CodeIndex.provenances_of`), and a
    member provenance or a plain table's provenance binds itself alone."""
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets", {}))
    return (
        frozenset(
            provenance
            for ref in pinned_refs(facets)
            for provenance in code_index.provenances_of(ref)
        )
        or None
    )


def pinned_provenance_scope(
    identity: Mapping[str, object], *, code_index: CodeIndex
) -> AbstractContextManager[object]:
    """Bind the request's catalogue narrowed to `identity`'s pinned provenances
    (`provenance_pin`, `dfo_data_tools.indexes.binding.catalogue.scoped_reads`) for every read of a mint of it, so
    a pinned source is admitted before DFO precedence and a base pin serves at a place
    where a DFO table also has data. A declared dataset's id binds its member provenances,
    so the pin admits each member, and a member's id admits that member alone. Binds
    nothing for an identity that pins no provenance.

    A composite identity's pin names no table, so a caller derives its components first
    (`composite_components`) and scopes each component's reads by its component identity.
    Handed a composite, `provenance_pin` raises `dfo_data_tools.indexes.code_index.model.composites.CompositeProvenanceRead`."""
    return scoped_reads(provenance_pin(identity, code_index=code_index))


def composite_components(
    identity: Mapping[str, object], *, code_index: CodeIndex
) -> tuple[ComponentIdentity, ...] | None:
    """The component identities of a composite `identity`
    (`dfo_data_tools.indexes.code_index.model.composites.component_identities`), or `None` for a plain identity. Every
    reader of an identity's provenance pin in this package asks this first.

    Raises `FacetNotAvailableError` for a composite that reads one side's destinations bound
    to a destination off that side (`_off_side_refusal`), `CompositeUnservable` where the
    components cannot be derived otherwise, and `DestinationUnclassifiedError` where the
    side's population is unavailable."""
    try:
        return component_identities(code_index, identity)
    except PopulationUnavailable as exc:
        raise DestinationUnclassifiedError(
            destinations=exc.unclassified.destinations, dataset=exc.unclassified.dataset
        ) from exc
    except CompositeNotServable as exc:
        refusal = _off_side_refusal(exc, code_index=code_index)
        if refusal is not None:
            raise refusal from exc
        raise CompositeUnservable(str(exc), identity_pointer=exc.pointer) from exc


def _off_side_refusal(
    exc: CompositeNotServable, *, code_index: CodeIndex
) -> FacetNotAvailableError | None:
    """The 422 `facet_not_available` for a composite whose component reads one side's
    destinations (`dfo_data_tools.indexes.code_index.model.types.ComponentRecipe.destinations`) and whose identity binds
    destinations off that side (`CompositeNotServable.key`, `refs`), the client's fault: the
    composite has no rows there. `None` for every other derivation refusal.

    Each such destination is one issue with the fix. The total spanning both sides names the
    population's total (`RolePopulation.total`) on the destination role. Any other, a
    multilateral agency or the DAC's total of them, names the component's table on the
    provenance axis, which contains the provider's core contributions to it. The refusal points at
    the destination role when every such destination is the spanning total, whose fix is
    there, and at the provenance facet otherwise."""
    key = exc.key
    if key is None:
        return None
    composite = code_index.composite(exc.ref)
    recipe = (
        next((recipe for recipe in composite.components if recipe.destinations is not None), None)
        if composite is not None
        else None
    )
    if recipe is None:
        return None
    population = destination_population(code_index, recipe.dataset, composite=exc.ref)
    off_side = list(exc.refs)
    source = population.source
    issues: list[ProblemIssue] = []
    for ref in off_side:
        if ref == source.spanning:
            total = code_index.parties.get(population.total)
            issues.append(
                ProblemIssue(
                    axis=key,
                    member=ref,
                    code="facet_not_available",
                    detail=(
                        f"{ref} counts both sides of a donor's aid; the {population.side} "
                        f"line holds its {population.side} side at {population.total}"
                    ),
                    alternatives=[
                        Alternative(
                            ref=population.total,
                            label=(total.label if total else None) or population.total,
                        )
                    ],
                    truncated=False,
                )
            )
            continue
        table = code_index.datasets.get(source.dataset)
        issues.append(
            ProblemIssue(
                axis=_PROVENANCE_AXIS,
                member=ref,
                code="facet_not_available",
                detail=(
                    f"{ref} is not a {population.side} destination; {source.dataset} itself "
                    "counts a donor's core contributions to it"
                ),
                alternatives=[
                    Alternative(
                        ref=source.dataset,
                        label=(table.label if table else None) or source.dataset,
                    )
                ],
                truncated=False,
            )
        )
    spanning_only = all(ref == source.spanning for ref in off_side)
    return FacetNotAvailableError(
        f"provenance binds the {population.side} line of {recipe.dataset}, which holds no "
        f"rows at {off_side!r}",
        facet_pointer=f"/entities/{key}" if spanning_only else f"/facets/{_PROVENANCE_AXIS}",
        issues=tuple(issues),
    )


def identity_composite(
    identity: Mapping[str, object], *, code_index: CodeIndex
) -> CompositeDeclaration | None:
    """The composite `identity` binds as its provenance (`CodeIndex.composite`), or `None` for a
    plain identity."""
    ref = composite_ref(identity)
    return code_index.composite(ref) if ref is not None else None


def definition_read_scope(
    identity: Mapping[str, object], *, code_index: CodeIndex
) -> AbstractContextManager[object]:
    """The scope a read over every request of `identity` runs under: its pinned provenances
    (`pinned_provenance_scope`). A composite's reads over every request run unscoped, since no
    table publishes the composite, and a mint reads each component under its component
    identity's pins (`serve.build_version`). The one read over every request, the head fingerprint
    (`dfo_data_tools.materialise.run.dependencies.refreshed_dependencies`), consults the scope only to elect a
    `latest` request's year, and its callers read no composite under a `latest` window: version 1
    definitions have none (`CompositeWindowUnsupported`)."""
    if composite_components(identity, code_index=code_index) is not None:
        return nullcontext()
    return pinned_provenance_scope(identity, code_index=code_index)


def admitted_family(identity: Mapping[str, object], shape: StatVarShape) -> MemberFamily | None:
    """Return the population `identity` admits, as the trace states it. A pinned identity
    admits its one `StatVar`. A described identity admits the family member resolution stated on `shape`."""
    if cast("Mapping[str, object]", identity.get("shape", {})).get("kind") == "stat_var":
        return member_family_of(frozenset((shape.stat_var.removeprefix(_STAT_VAR_PREFIX),)))
    return shape.family


class BasisDeps(Protocol):
    """The serving dependencies `family_basis` reads (`serve.ServeDeps`,
    `current.DefinitionDeps`)."""

    @property
    def code_index(self) -> CodeIndex: ...

    @property
    def materialiser_build(self) -> str: ...


def family_basis(deps: BasisDeps) -> str:
    """The inputs a definition's member family is resolved from, as one comparable text: the
    code index's content hash (`IndexStamp.content_hash`), which decides an index-sourced family
    (`dfo_data_tools.indexes.code_index.views.members.identity_family_query`); the bound graph release's id, which a member
    walk keys its cached group on (`dfo_data_tools.indexes.statvar_members.cache`). The bound origin catalogue's build
    id, which decides whether the walk reads the release's graph
    (`ReleaseOrigin.holds_family`); and `deps.materialiser_build`, the image that resolves it. `-`
    stands for a release or catalogue that is not bound. All four are fixed for a request's
    lifetime. A family resolved under one basis describes a head while the serving basis
    equals it."""
    release = bound_release_or_none()
    return " ".join(
        (
            deps.code_index.stamp.content_hash,
            release.release_id if release is not None else "-",
            current_build_id(default=lambda: "-"),
            deps.materialiser_build,
        )
    )


def _identity_is_index_sourced(identity: Mapping[str, object], *, code_index: CodeIndex) -> bool:
    """Return whether `resolve_definition_members` resolves a described arm from `dfo_data_tools.indexes.code_index`.

    The test is `index_decides` on the identity's query, the one `index_family` applies.
    Pinned arms resolve against the graph. `identity` is a plain identity or one component's
    (`to_materialisation_request` reads a composite's component identity in its place).
    """
    shape_member = cast("Mapping[str, object]", identity.get("shape", {}))
    if shape_member.get("kind") == "stat_var":
        return False
    return index_decides(code_index, identity_family_query(code_index, identity))


def _unit_request_from_identity(
    request: Mapping[str, object], *, shape: StatVarShape
) -> UnitRequest:
    """Map a unit-facet request to `UnitRequest`.

    Role currencies must match a declared role. Undeclared or ambiguous
    roles raise `CurrencyRoleUndeclared`. Ambiguity names both roles. The
    caller adds the wire pointer and member id.
    """
    currency_value = request["currency"]
    if isinstance(currency_value, Mapping):
        currency = cast(str, cast("Mapping[str, object]", currency_value)["role"])
        _require_currency_role(currency, shape=shape)
    else:
        currency = cast(str, currency_value)
    return UnitRequest(
        currency=currency,
        prices=cast('Literal["current", "constant"]', request["prices"]),
        base_year=cast("int | None", request.get("base_year")),
    )


def _require_currency_role(role: str, *, shape: StatVarShape) -> None:
    """Raise `CurrencyRoleUndeclared` unless `role`, the role a unit binding takes each
    entity's currency from, names exactly one role `shape` declares. An ambiguous role
    names both."""
    try:
        graph_role_for_spec_role(
            spec_role=cast("SpecRole", role), declared_roles=shape.declared_roles
        )
    except RoleAxisConflictError as exc:
        # Name both roles because the alias maps to their shared axis.
        axis_roles = [
            declared for declared in shape.declared_roles if axis_for_role(declared) == role
        ]
        raise CurrencyRoleUndeclared(
            stat_var=shape.stat_var,
            role=role,
            declared_roles=shape.declared_roles,
            message=(
                f"stat_var {shape.stat_var!r} declares two roles, {axis_roles[0]!r} and "
                f"{axis_roles[1]!r}, on the {role!r} axis named by a unit binding's "
                "currency role; no single role can serve it"
            ),
        ) from exc
    except RecipeNotDeclaredError as exc:
        raise CurrencyRoleUndeclared(
            stat_var=shape.stat_var, role=role, declared_roles=shape.declared_roles
        ) from exc


def requested_window(
    window: Mapping[str, object], *, clock_year: int | None = None
) -> RequestedWindow:
    """The window a request reads for an identity's `requested_window`: a range with no end
    year ends at `clock_year`, the current year when None (`dfo_data_tools.materialise.vocabulary.window.election_window`),
    the years a Search answer for the same identity elects and reads under. The identity keeps
    its open end."""
    kind = cast('Literal["all", "latest", "range"]', window.get("kind", "all"))
    return election_window(
        RequestedWindow(
            kind=kind,
            start_year=cast("int | None", window.get("start_year")),
            end_year=cast("int | None", window.get("end_year")),
            include=frozenset(cast("Sequence[str]", window.get("include", ()))),
        ),
        clock_year=clock_year,
    )


def pinned_member_ref(identity: Mapping[str, object]) -> str | None:
    """Return a pinned identity's `dcid:` ref, or `None` for a described arm.

    Graph access is unnecessary, so callers can batch pinned refs.
    """
    shape_member = cast("Mapping[str, object]", identity.get("shape", {}))
    if shape_member.get("kind") != "stat_var":
        return None
    return f"{_STAT_VAR_PREFIX}{shape_member['id']}"


def shape_measurement_qualifier(identity: Mapping[str, object]) -> str | None:
    """The `measurementQualifier` dcid a described identity's shape states, which every member
    shares, or `None` when the shape states none or the identity is pinned."""
    shape_member = cast("Mapping[str, object]", identity.get("shape", {}))
    qualifier = shape_member.get("measurement_qualifier")
    return qualifier if isinstance(qualifier, str) else None


@dataclass(frozen=True)
class ResolvedMembers:
    """The members an identity resolves to and the family they were reduced from."""

    shapes: tuple[StatVarShape, ...]
    """The antichain-minimal members, one shape each. The mint serves these."""
    family: frozenset[str]
    """Bare dcids of every member before antichain reduction. It holds each `shapes` dcid
    and every member a broader member dominates."""


def _resolve_index_members(
    query: FamilyQuery, *, spec_id: str, code_index: CodeIndex
) -> ResolvedMembers | None:
    """Resolve a described identity's `query` from the in-memory code index, or return
    `None` when the index does not decide its membership (`dfo_data_tools.indexes.code_index.views.members.index_family`).

    The family is one role class of one dataset's rows, elected by
    `dfo_data_tools.indexes.code_index.views.members.elect_dataset`: the dataset the query names, else the one elected
    among the five-tuple's publishers, and its rows of the role class the shared election
    reads for the query's role keys (`dfo_data_tools.indexes.statvar_members.role_elections.elect_role_class`). Return its
    antichain-minimal rows as shapes. Each shape includes the elected dataset, every dataset
    the index records its row under, and the dcids of every family row. Raise
    `SpecNotExportable` when none match, `FacetNotAvailableError` when the query identifies a
    dataset that does not publish its five-tuple, `RoleSignatureIncompatible` when that
    election ties (`DatasetFamily.tied`), naming the roles of the antichain-minimal rows
    among those that place the role keys, or `MemberNotResolvable` for `observationAbout`.
    The in-memory path has no page truncation or member-count ceiling.
    """
    five_tuple, slots = query.five_tuple, query.slots
    try:
        elected = index_family(code_index, query)
    except SourceNotInFamily as exc:
        raise FacetNotAvailableError(
            f"spec {cut(spec_id)!r} binds provenance {cut(exc.source)!r}, which does not publish "
            f"this five-tuple; it is published by {list(exc.candidates)!r}",
            facet_pointer=_PROVENANCE_POINTER,
        ) from exc
    if elected is None:
        return None
    family = elected.rows
    rows = antichain_minimal_rows(code_index, family)
    for row in rows:
        if row.observation_properties and _OBSERVATION_ABOUT_ROLE in row.observation_properties:
            raise MemberNotResolvable(members=(spec_id,))
    if not rows:
        raise SpecNotExportable(
            spec_id=spec_id,
            detail=_no_member_detail(spec_id, five_tuple, slots),
        )
    roles_by_dcid = {
        row.dcid: row.observation_properties or (_OBSERVATION_ABOUT_ROLE,) for row in rows
    }
    if elected.tied:
        raise RoleSignatureIncompatible(spec_id=spec_id, roles_by_stat_var=roles_by_dcid)
    family_dcids = frozenset(row.dcid for row in family)
    # The index has every row of the family, so the whole of it is stated.
    stated = member_family_of(family_dcids)
    shapes = tuple(
        StatVarShape(
            stat_var=f"{_STAT_VAR_PREFIX}{row.dcid}",
            declared_roles=roles_by_dcid[row.dcid],
            slots=tuple(sorted(row.constraint_properties.items())),
            measured_property=five_tuple.measured_property,
            population_type=five_tuple.population_type,
            stat_type=five_tuple.stat_type,
            measurement_denominator=five_tuple.measurement_denominator,
            # A family with a row has an elected provenance.
            dataset=ElectedDataset.of(
                cast(str, elected.provenance),
                recorded=row.datasets,
                provenances_of=code_index.provenances_of,
            ),
            family=stated,
        )
        for row in rows
    )
    return ResolvedMembers(shapes=shapes, family=family_dcids)


def require_legacy_data_path(identity: Mapping[str, object], *, spec_id: str) -> None:
    """Refuse a v2 build before any legacy member resolution or registry write."""
    if identity.get("identity_version") == 2:
        # The legacy member resolver cannot honour family, absence and party totals.
        raise SpecNotExportable(spec_id=spec_id, detail="Version 2 requires the v2 data path")


def resolve_definition_members(
    identity: Mapping[str, object],
    *,
    spec_id: str,
    graph: GraphReader,
    enumerator: MemberEnumerator,
    code_index: CodeIndex,
    bounds: MemberReadBounds,
    role_keys: Collection[str] | None = None,
    open_role_keys: Collection[str] | None = None,
    elects_latest: bool = False,
) -> ResolvedMembers:
    """Resolve the members denoted by an identity's shape against the graph or code index.

    `ResolvedMembers.shapes` has the antichain-minimal members and
    `ResolvedMembers.family` every member before that reduction: the pinned dcid,
    every matching index row of the elected dataset, or every confirmed walked candidate.

    `dfo_data_tools.indexes.code_index` is the caller's resolved index, shared by enumeration and
    frame rendering so both use the same declarations.

    `bounds` lets the graph walk settle a first page that truncates without a confirmed
    root by reading the whole filtered set up to `bounds.subject_ceiling`, every read ending
    by `bounds.deadline`. Every caller walks under the bounds of a mint
    (`member_read_bounds`), on every door, so one identity resolves the same members
    wherever it is read. Membership is a function of the identity, the graph and the code
    index.

    `role_keys` replaces the role keys of the identity's `entities` in the
    role-class election, for a caller whose scope binds other entities, and
    `open_role_keys` replaces its `open_roles`. A `None` override uses the corresponding
    roles from the identity.

    A pinned arm resolves to one `StatVarShape`. A described arm widens
    hierarchical `value` and `set` slots to the self-inclusive subtree via
    `CodeIndex.expansion`. Leaves, flat systems, codes of a system whose parent row is
    the total of its children, and unknown codes pass through unchanged. The graph walk builds all shapes in one read.

    A family with a row the index lists outside its code systems, as IDS families do,
    resolves in memory to the members the graph walk would elect, with no graph read
    (`dfo_data_tools.indexes.code_index.views.members.listed_group`).

    If the identity's slot keys have every constraint property of at least one
    index row of the five-tuple (`index_decides`), resolve the elected
    dataset's minimal rows in memory. `facets.provenance` names the dataset when it
    binds one distinct ref the index has rows of
    (`dfo_data_tools.indexes.code_index.views.members.named_dataset`). A pin on a provenance only listed rows record,
    as on IDS, scopes the reads alone (`pinned_provenance_scope`) and resolves the
    unpinned members. An identity whose keys cover a row and whose values match none
    refuses `SpecNotExportable` on this path. This bounded index path shares
    empty-result and role-signature refusals with the graph walk. The graph walk
    enforces the enumerator's member cap and refuses incomplete candidate pages.

    Raises `IdentityError` before inspecting the shape if the identity is invalid.
    The pinned arm maps `resolve_shape` refusals to `MemberNotResolvable` for `spec_id`.
    The described arm raises `SpecNotExportable` for an unanchored query or empty result.
    Enumeration over its member cap raises `OverCeilingError` with
    the exact count. A walk that ends truncated and unproven, past the first page's window
    or past `bounds.subject_ceiling`, raises `candidate_window` with the count read and the
    window it read. Membership beyond the window is unmeasured. A walk past
    `bounds.deadline` raises `MemberReadDeadline`, a transient timeout. A
    proven-complete antichain is accepted. Same-keyset duplicates beyond the first page may
    be absent from the answer.

    Invalid candidate arcs raise `MemberNotResolvable` for `spec_id`.
    Inconsistent forward and reverse arcs raise it with up to 10 candidate
    ids and `truncated=True` when more exist, unless the group has a
    confirmed root (`MemberGroup.root_confirmed`) that dominates every one of
    them (`MemberGroup.undismissed_candidates` is empty). A candidate that may
    duplicate the root still refuses, since its roles are unverified. The refusal is
    retryable when a later walk can settle a candidate it names
    (`MemberGroup.undismissed_rereadable`). A possible duplicate whose trusted read (complete,
    single-dcid, or a batch read with no probe budget) has no definition arc or does not find any
    node, and which no read showed a definition arc, is settled out under the root
    (`MemberGroup.stub_candidates`), and each shape names it (`StatVarShape.stub_candidates`)
    for the trace. A candidate the root dominates whose constraint arc includes two or more
    values is set aside likewise (`MemberGroup.multi_valued_candidates`), and each shape names
    it (`StatVarShape.multi_valued_candidates`) only when it states the family, from a walk
    that read every candidate.
    Both paths elect one role class (`dfo_data_tools.indexes.statvar_members.role_elections.elect_role_class`): the
    members whose declared roles cover the role keys `entities` is bound under,
    least-constrained first, then those declaring the fewest roles, so a member
    lacking a role its sibling includes answers as the aggregate over that role.
    `RoleSignatureIncompatible` reports a tie that election cannot break, between
    members whose role sets do not contain one another or whose fewest-role members
    include constraint keys the others lack, and takes precedence under a confirmed
    root, where an unverified candidate cannot remove a member.

    An unresolved denominator (`{"unresolved": true}`) matches a target with
    no dcid or one typed exactly `ProvisionalNode`, as Search reads it.

    An identity that binds a slot to an invariant of the dataset it names and one that
    leaves it unbound resolve the same members, since their canonical forms agree
    (`dfo_data_tools.indexes.code_index.views.members.canonical_identity`).

    A composite identity resolves each component identity as above
    (`composite_components`), with `role_keys` and `open_role_keys` applied to each, and
    returns every component's shapes in declaration order, each naming its component
    (`StatVarShape.component`), with the union of their families. It raises
    `CompositeWindowUnsupported` for a `latest` window, unless `elects_latest`, which a version 2
    definition sets, and the composite reads one line
    (`dfo_data_tools.indexes.code_index.model.composites.reads_one_line`), and
    `CompositeUnservable` where a
    component resolves off the code index, from another table than its recipe names, or to a
    member of another component.
    """
    require_legacy_data_path(identity, spec_id=spec_id)
    validate_identity_core(identity)
    components = composite_components(identity, code_index=code_index)
    if components is not None:
        return _resolve_composite_members(
            identity,
            components,
            spec_id=spec_id,
            graph=graph,
            enumerator=enumerator,
            code_index=code_index,
            bounds=bounds,
            role_keys=role_keys,
            open_role_keys=open_role_keys,
            elects_latest=elects_latest,
        )
    shape_member = cast("Mapping[str, object]", identity.get("shape", {}))
    if shape_member.get("kind") == "stat_var":
        ref = f"{_STAT_VAR_PREFIX}{shape_member['id']}"
        try:
            shape = resolve_shape(ref, graph=graph)
        except MemberNotResolvable as exc:
            raise MemberNotResolvable(members=(spec_id,)) from exc
        return ResolvedMembers(
            shapes=(shape,), family=frozenset((shape.stat_var.removeprefix(_STAT_VAR_PREFIX),))
        )

    query = identity_family_query(code_index, identity)
    if role_keys is not None:
        query = dataclasses.replace(query, role_keys=frozenset(role_keys))
    if open_role_keys is not None:
        query = dataclasses.replace(query, open_role_keys=frozenset(open_role_keys))
    five_tuple, slots = query.five_tuple, query.slots
    resolved = _resolve_index_members(query, spec_id=spec_id, code_index=code_index)
    if resolved is not None:
        logger.debug(
            "datasets.member_resolution path=index spec_id=%s member_count=%d "
            "index_content_hash=%s",
            spec_id,
            len(resolved.shapes),
            code_index.stamp.content_hash,
        )
        return resolved
    try:
        group = listed_group(code_index, query, member_cap=enumerator.member_cap)
        path = "listed"
        if group is None:
            path = "walk"
            group = enumerator.enumerate(
                graph=graph,
                stamp_key=graph.generation_stamp().key,
                five_tuple=five_tuple,
                slots=slots,
                readings=absent_readings(code_index),
                role_keys=query.role_keys,
                open_role_keys=query.open_role_keys,
                subject_ceiling=bounds.subject_ceiling,
                deadline=bounds.deadline,
                spec_id=spec_id,
            )
    except MemberQueryUnanchored as exc:
        raise SpecNotExportable(
            spec_id=spec_id,
            detail=f"spec {spec_id!r} names no measured_property to anchor a member query",
        ) from exc
    except MemberEnumerationTooLarge as exc:
        raise OverCeilingError(
            f"spec {spec_id!r} enumerates {exc.count} member(s) consistent with its own "
            f"five-tuple and slots, exceeding member_cap={exc.member_cap}. "
            f"{_MEMBER_CARDINALITY_OVER_CAP_REMEDY}",
            ceiling_kind="member_cardinality",
            count=exc.count,
            cap=exc.member_cap,
        ) from exc
    except MemberRoleDisagreement as exc:
        raise RoleSignatureIncompatible(
            spec_id=spec_id, roles_by_stat_var=exc.roles_by_stat_var
        ) from exc
    except (
        DegenerateObservationProperties,
        MultiValuedConstraint,
        NotAStatisticalVariable,
    ) as exc:
        raise MemberNotResolvable(members=(spec_id,)) from exc
    if group.truncated and not group.proven_complete:
        raise OverCeilingError(
            f"spec {spec_id!r} enumerates against {five_tuple!r} past the "
            f"{group.candidate_cap}-candidate reverse-arc window this deployment reads: "
            f"this read returned {group.candidates_considered} candidates of the "
            f"{group.candidate_cap} that window allows, and the member count past it is "
            "unknown, not zero. " + _CANDIDATE_WINDOW_REMEDY,
            ceiling_kind="candidate_window",
            count=group.candidates_considered,
            cap=group.candidate_cap,
        )
    if group.undismissed_candidates:
        candidates = group.undismissed_candidates
        named = candidates[:_MAX_NAMED_INCONSISTENT_CANDIDATES]
        raise MemberNotResolvable(
            members=tuple(f"{_STAT_VAR_PREFIX}{candidate}" for candidate in named),
            truncated=len(candidates) > _MAX_NAMED_INCONSISTENT_CANDIDATES,
            retryable=group.undismissed_rereadable,
        )
    if not group.members:
        raise SpecNotExportable(
            spec_id=spec_id,
            detail=_no_member_detail(spec_id, five_tuple, slots),
        )

    walked = frozenset(group.family)
    stated = member_family_of(group.stated_family) if group.stated_family is not None else None
    stubs = tuple(f"{_STAT_VAR_PREFIX}{candidate}" for candidate in group.stub_candidates)
    # Named only beside a stated family, since a truncated page's list is a sample of unknown
    # cover.
    multi_valued = (
        tuple(f"{_STAT_VAR_PREFIX}{candidate}" for candidate in group.multi_valued_candidates)
        if stated is not None
        else ()
    )
    shapes = tuple(
        StatVarShape(
            stat_var=f"{_STAT_VAR_PREFIX}{member.stat_var}",
            declared_roles=member.declared_roles,
            slots=tuple(sorted(member.constraints.items())),
            measured_property=five_tuple.measured_property,
            population_type=five_tuple.population_type,
            stat_type=five_tuple.stat_type,
            measurement_denominator=five_tuple.measurement_denominator,
            family=stated,
            stub_candidates=stubs,
            multi_valued_candidates=multi_valued,
        )
        for member in group.members
    )
    logger.debug(
        "datasets.member_resolution path=%s spec_id=%s member_count=%d index_content_hash=None",
        path,
        spec_id,
        len(shapes),
    )
    return ResolvedMembers(shapes=shapes, family=walked)


def _resolve_composite_members(
    identity: Mapping[str, object],
    components: Sequence[ComponentIdentity],
    *,
    spec_id: str,
    graph: GraphReader,
    enumerator: MemberEnumerator,
    code_index: CodeIndex,
    bounds: MemberReadBounds,
    role_keys: Collection[str] | None,
    open_role_keys: Collection[str] | None,
    elects_latest: bool,
) -> ResolvedMembers:
    """`resolve_definition_members` for a composite `identity` and its `components`."""
    ref = cast(str, composite_ref(identity))
    window = cast("Mapping[str, object]", identity.get("requested_window", {}))
    if window.get("kind") == "latest" and not (
        elects_latest and reads_one_line(DECLARED_COMPOSITES[ref])
    ):
        raise CompositeWindowUnsupported(composite=ref)
    shapes: list[StatVarShape] = []
    family: set[str] = set()
    owners: dict[str, ComponentRole] = {}
    for component in components:
        resolved = resolve_definition_members(
            component.identity,
            spec_id=spec_id,
            graph=graph,
            enumerator=enumerator,
            code_index=code_index,
            bounds=bounds,
            role_keys=role_keys,
            open_role_keys=open_role_keys,
        )
        for shape in resolved.shapes:
            elected = shape.dataset.provenance if shape.dataset is not None else None
            if elected != component.recipe.dataset:
                raise CompositeUnservable(
                    f"composite {ref!r}'s {component.role} component resolves "
                    f"{shape.stat_var!r} from {elected!r}, not from "
                    f"{component.recipe.dataset!r}"
                )
            holder = owners.setdefault(shape.stat_var, component.role)
            if holder != component.role:
                raise CompositeUnservable(
                    f"composite {ref!r}'s {holder} and {component.role} components both "
                    f"resolve {shape.stat_var!r}"
                )
            shapes.append(dataclasses.replace(shape, component=component))
        family |= resolved.family
    return ResolvedMembers(shapes=tuple(shapes), family=frozenset(family))


def _no_member_detail(spec_id: str, five_tuple: FiveTuple, slots: Mapping[str, SlotBinding]) -> str:
    """Why the described definition `spec_id` has no series to read: no variable measures what
    it asks for with the codes its bound slots name."""
    measured = " of ".join(
        name for name in (five_tuple.measured_property, five_tuple.population_type) if name
    )
    bound = [
        f"{name} {binding[1] if isinstance(binding[1], str) else ', '.join(binding[1])}"
        for name, binding in slots.items()
        if len(binding) > 1
    ]
    within = f" with {' and '.join(bound)}" if bound else ""
    return f"{spec_id} has no series: no variable measures {measured or 'it'}{within}."


def check_reproducible(
    identity: Mapping[str, object], *, spec_id: str, shape: StatVarShape
) -> None:
    """Check identity role keys and open roles against the resolved shape without graph
    access.

    Keys may use raw graph roles or flow-axis aliases. `declared_role_for`
    maps both. Described members share one declared-role set. A pinned
    identity's hash follows its dcid, so roles are its reproducibility check.
    An open role must be declared too, since the identity asks for every member
    on it. Raises `DefinitionNotReproducible` with `spec_id` and unsupported roles.
    """
    roles = [
        *cast("Mapping[str, object]", identity.get("entities", {})),
        *cast("Sequence[str]", identity.get("open_roles", ())),
    ]
    undeclared = sorted(
        role for role in roles if declared_role_for(role, shape.declared_roles) is None
    )
    if undeclared:
        # An identity version 2 caller names the public roles.
        public = ROLES if str(identity.get("identity_version")) == "2" else {}
        named = ", ".join(sorted(public.get(role, role) for role in undeclared))
        raise DefinitionNotReproducible(
            spec_ids=(spec_id,),
            undeclared_roles=tuple(undeclared),
            detail=(
                f"spec {spec_id!r} binds or opens role(s) {named} that "
                f"{shape.stat_var!r} does not declare"
            ),
        )


def rehydrate_definition(
    stored: StoredDefinition,
    *,
    graph: GraphReader,
    enumerator: MemberEnumerator,
    code_index: CodeIndex,
    bounds: MemberReadBounds,
) -> tuple[tuple[StatVarShape, ...], tuple[MaterialisationRequest, ...]]:
    """Re-resolve a stored identity, check its roles, and build one request per shape.

    Pinned identities return one shape and request. Described identities
    return one pair per current member. `index_sourced` is shared across the
    requests and lets multi-member facet grouping accept shared provenance
    and unit. Reuse the caller's `dfo_data_tools.indexes.code_index`. `bounds` bounds the member walk as in
    `resolve_definition_members`. A version 2 definition of a composite of one line elects its
    `latest` year at each build, and a version 1 one refuses.
    """
    shapes = resolve_definition_members(
        stored.identity,
        spec_id=stored.spec_id,
        graph=graph,
        enumerator=enumerator,
        code_index=code_index,
        bounds=bounds,
        elects_latest=stored.identity_version == "2",
    ).shapes
    check_reproducible(stored.identity, spec_id=stored.spec_id, shape=shapes[0])
    requests = tuple(
        to_materialisation_request(stored.identity, shape=shape, code_index=code_index)
        for shape in shapes
    )
    return shapes, requests


def verify_sidecar_definition(
    definition: CanonicalDefinition, *, spec_id: str
) -> dict[str, object]:
    """Confirm the identity hashes to `spec_id` and return its canonical document.

    The canonical document is the one a registration stores. Raise `SpecIdMismatch` on
    disagreement. Malformed identities raise `IdentityError`.
    """
    recomputed = posted_identity(definition.identity)
    if recomputed.spec_id != spec_id:
        raise SpecIdMismatch(supplied=spec_id, computed=recomputed.spec_id)
    return recomputed.identity
