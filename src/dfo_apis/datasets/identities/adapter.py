"""Adapts identities and resolved `StatVar` shapes into materialisation requests.

A composite identity resolves as the union of its component identities' members, and its provenance
pin names no table.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Literal, cast

from dfo_spec_kit.identity import IdentityError, validate_identity_core

from dfo_apis.datasets.identities.shape import StatVarShape, resolve_shape
from dfo_apis.datasets.models.options import (
    FacetNationalCurrencyBinding,
    FacetRefBinding,
    FacetUnitRequestBinding,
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
    MemberNotResolvable,
    RoleSignatureIncompatible,
    SpecNotExportable,
)
from dfo_apis.stores.specs.definition import ROLES
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.datacommons.sdmx.query import Among, EntityFilter
from dfo_data_tools.indexes.binding.catalogue import scoped_reads
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    ComponentIdentity,
    CompositeNotServable,
    PopulationUnavailable,
    component_identities,
    destination_population,
    reads_one_line,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import ComponentRole, CompositeDeclaration
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    MemberQuery,
    SourceNotInFamily,
    absent_readings,
    antichain_minimal_rows,
    index_decides,
    index_family,
    listed_group,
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
)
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
from dfo_data_tools.platform.vocabulary.roles import axis_for_role, declared_role_for
from dfo_data_tools.platform.wire.named import cut
from dfo_data_tools.platform.wire.problem import Alternative, ProblemIssue

# Identity documents store bare dcids. Shapes include the prefix.
_STAT_VAR_PREFIX = "dcid:"

logger = logging.getLogger(__name__)

_MAX_NAMED_INCONSISTENT_CANDIDATES = 10

# The subject role is valid only when it is the `StatVar`'s sole declared role.
_OBSERVATION_ABOUT_ROLE = "observationAbout"

_PROVENANCE_AXIS = "provenance"
_PROVENANCE_POINTER = f"/facets/{_PROVENANCE_AXIS}"
_UNIT_AXIS = "unit"


# Narrowing the five-tuple needs another slot binding; scope and window leave the count unchanged.
_MEMBER_CARDINALITY_OVER_CAP_REMEDY = (
    "Add another slot binding to the definition's `shape.slots` to "
    "narrow the member set. A member_cardinality ceiling is fixed by the "
    "identity's own five-tuple and slots, so a narrower scope.entities or "
    "scope.window does not clear it; a narrower identity hashes to a "
    "different spec_id, so this registers a new definition rather than "
    "editing this one. A caller holding only spec_id gets that identity "
    "document from GET /v2/datasets/{spec_id}, in the response's "
    "definition field."
)

# The member total is unmeasured here.
_CANDIDATE_WINDOW_REMEDY = (
    "Add another slot binding to the definition's `shape.slots` to narrow the set the walk "
    "reads; a narrower identity hashes to a different spec_id. Alternatively "
    "POST /v2/datasets a definition whose shape is one variable; that stores a different "
    "dataset for that StatVar, one request per StatVar."
)


@dataclass(frozen=True)
class MemberReadBounds:
    """`deadline` is a `time.monotonic()` instant that ends every graph read of the walk."""

    subject_ceiling: int
    deadline: float


def member_read_bounds(
    settings: DatasetsBuildSettings, *, request_deadline: float | None
) -> MemberReadBounds:
    deadline = time.monotonic() + settings.member_read_seconds
    if request_deadline is not None:
        deadline = min(deadline, request_deadline)
    return MemberReadBounds(subject_ceiling=settings.member_subject_ceiling, deadline=deadline)


def window_to_identity(window: WindowAll | WindowLatest | WindowRange) -> dict[str, object]:
    """`include` is sorted, deduplicated and omitted when empty, as the identity core's normal form
    has it.
    """
    result: dict[str, object] = {"kind": window.kind}
    if window.kind == "range":
        if window.start_year is not None:
            result["start_year"] = window.start_year
        if window.end_year is not None:
            result["end_year"] = window.end_year
    if window.include:
        result["include"] = sorted(set(window.include))
    return result


def facets_to_identity(
    facets: Mapping[str, FacetRefBinding | FacetUnitRequestBinding | FacetNationalCurrencyBinding],
) -> dict[str, object]:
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
    currency: str | dict[str, object] = (
        binding.currency if isinstance(binding.currency, str) else {"role": binding.currency.role}
    )
    request: dict[str, object] = {"currency": currency, "prices": binding.prices}
    base_year = getattr(binding, "base_year", None)
    if base_year is not None:
        request["base_year"] = base_year
    return {"state": "value", "request": request}


def to_materialisation_request(
    query: MemberQuery, *, shape: StatVarShape, code_index: CodeIndex
) -> MaterialisationRequest:
    """A facet binds a `ref`, or a unit `request`, or for provenance a set of `refs`. Refs naming
    several datasets leave provenance unbound, and selection elects among them within the read's
    scope. A component's shape is read under the component's identity.

    Raises:
        IdentityError: A binding is malformed.
        CurrencyRoleUndeclared: The role currency is undeclared. The caller adds the wire pointer.
    """
    component = shape.component
    populations = component.populations if component is not None else {}
    if component is not None:
        query = MemberQuery(component.identity)
    role_bindings: dict[str, EntityFilter] = {}
    for role, refs in query.places.items():
        declared_role = declared_role_for(role, shape.declared_roles)
        assert declared_role is not None, (
            f"identity {query.document!r} binds entity role {role!r} that shape "
            f"declared_roles {shape.declared_roles!r} no longer declares; "
            "check_reproducible runs before materialisation and refuses this"
        )
        population = populations.get(role)
        role_bindings[declared_role] = (
            Among(members=tuple(refs), side=population.side)
            if population is not None
            else list(refs)
        )
    facet_bindings: dict[str, FacetBinding] = {}
    for axis, binding in query.facets.items():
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
            # A facet reads a member's dataset on the provenance axis, so a member ref binds its
            # dataset's id. The pin's scope admits only the members it names.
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
            # A null ref binds facets with no value on the axis. A null unit on a `StatVar` whose
            # `statType` fixes a unit binds that unit, so identities stored before facets stated it
            # still mint.
            ref = cast("str | None", binding["ref"])
            if ref is None and axis == _UNIT_AXIS:
                ref = unit_for_stat_type(shape.stat_type)
            facet_bindings[axis] = FacetBinding(state="bound", ref=ref)
        else:
            raise IdentityError(
                "schema_violation",
                f"{axis} facet binding requires 'ref', 'request' or 'national_currency'",
            )
    window = identity_requested_window(query)
    # A denominator the graph does not name either stays unstated, since the trace would say there
    # is none.
    read_from_graph = query.variable is not None or (
        query.five_tuple.denominator_unresolved and shape.measurement_denominator is not None
    )
    return MaterialisationRequest(
        stat_var=shape.stat_var,
        role_bindings=role_bindings,
        declared_roles=shape.declared_roles,
        facet_bindings=facet_bindings,
        window=window,
        index_sourced=_index_sourced(query, code_index=code_index),
        dataset=shape.dataset,
        family=admitted_family(query, shape),
        stub_candidates=shape.stub_candidates,
        multi_valued_candidates=shape.multi_valued_candidates,
        component=component.role if component is not None else None,
        stat_type=shape.stat_type if read_from_graph else None,
        measurement_denominator=shape.measurement_denominator if read_from_graph else None,
        stated_unit=stated_unit_of(shape.stat_type),
    )


def identity_requested_window(
    query: MemberQuery, *, clock_year: int | None = None
) -> RequestedWindow:
    return requested_window(
        query.window,
        clock_year=clock_year,
    )


def provenance_pin(query: MemberQuery, *, code_index: CodeIndex) -> frozenset[str] | None:
    """The provenances `facets.provenance` binds, or `None`. A declared dataset's id binds every
    member.
    """
    return (
        frozenset(
            provenance for ref in query.provenances for provenance in code_index.provenances_of(ref)
        )
        or None
    )


def pinned_provenance_scope(
    query: MemberQuery, *, code_index: CodeIndex
) -> AbstractContextManager[object]:
    """Narrow the catalogue to the pinned provenances for every read of a mint, so a pinned source
    is admitted before DFO precedence. Raises `CompositeProvenanceRead` for a composite: scope
    each component instead.
    """
    return scoped_reads(provenance_pin(query, code_index=code_index))


def composite_components(
    query: MemberQuery, *, code_index: CodeIndex
) -> tuple[ComponentIdentity, ...] | None:
    """The component identities of a composite, or `None`. Readers of a provenance pin ask this
    first.

    Raises:
        FacetNotAvailableError: A destination is off the side a component reads.
        CompositeUnservable, DestinationUnclassifiedError: The components cannot be derived.
    """
    try:
        return component_identities(code_index, query.document)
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
    """The `facet_not_available` for destinations bound off a component's side, the client's fault,
    or `None`. The pointer is the destination role only when the fix is there for every one.
    """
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


def identity_composite(query: MemberQuery, *, code_index: CodeIndex) -> CompositeDeclaration | None:
    ref = query.composite
    return code_index.composite(ref) if ref is not None else None


def admitted_family(query: MemberQuery, shape: StatVarShape) -> MemberFamily | None:
    if query.variable is not None:
        return member_family_of(frozenset((shape.stat_var.removeprefix(_STAT_VAR_PREFIX),)))
    return shape.family


def _index_sourced(query: MemberQuery, *, code_index: CodeIndex) -> bool:
    return query.variable is None and index_decides(code_index, query.family_query(code_index))


def _unit_request_from_identity(
    request: Mapping[str, object], *, shape: StatVarShape
) -> UnitRequest:
    """Raises:
    CurrencyRoleUndeclared: A role currency is undeclared or ambiguous.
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
    try:
        graph_role_for_spec_role(
            spec_role=cast("SpecRole", role), declared_roles=shape.declared_roles
        )
    except RoleAxisConflictError as exc:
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
    """An open range ends at `clock_year`, as Search elects and reads for the same identity."""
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


@dataclass(frozen=True)
class ResolvedMembers:
    shapes: tuple[StatVarShape, ...]
    """The antichain-minimal members, which the mint serves."""
    family: frozenset[str]
    """Every member before antichain reduction."""


def _resolve_index_members(
    query: FamilyQuery, *, spec_id: str, code_index: CodeIndex
) -> ResolvedMembers | None:
    """Resolve a described query from the code index, or `None` when the index does not decide it.

    Raises:
        SpecNotExportable, FacetNotAvailableError, RoleSignatureIncompatible, MemberNotResolvable.
    """
    five_tuple = query.five_tuple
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
            detail=(
                f"The code index has no variable with the measure and the constraints that {spec_id} "
                "states."
            ),
        )
    roles_by_dcid = {
        row.dcid: row.observation_properties or (_OBSERVATION_ABOUT_ROLE,) for row in rows
    }
    if elected.tied:
        raise RoleSignatureIncompatible(spec_id=spec_id, roles_by_stat_var=roles_by_dcid)
    family_dcids = frozenset(row.dcid for row in family)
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


def require_legacy_data_path(query: MemberQuery, *, spec_id: str) -> None:
    if query.document.get("identity_version") == 2:
        # The legacy member resolver cannot honour family, absence and party totals.
        raise SpecNotExportable(spec_id=spec_id, detail="Version 2 requires the v2 data path")


def resolve_definition_members(
    query: MemberQuery,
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
    """Resolve the members an identity's shape denotes, against the code index where it decides and
    the graph otherwise. Every caller walks under a mint's bounds, so one identity resolves
    alike.

    `role_keys` and `open_role_keys` replace the identity's in the role-class election, where a tie
    raises `RoleSignatureIncompatible`.

    Raises:
        IdentityError, MemberNotResolvable, SpecNotExportable, OverCeilingError, MemberReadDeadline,
        CompositeUnservable, CompositeWindowUnsupported.
    """
    require_legacy_data_path(query, spec_id=spec_id)
    validate_identity_core(query.document)
    components = composite_components(query, code_index=code_index)
    if components is not None:
        return _resolve_composite_members(
            query,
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
    if query.variable is not None:
        ref = f"{_STAT_VAR_PREFIX}{query.variable}"
        try:
            shape = resolve_shape(ref, graph=graph)
        except MemberNotResolvable as exc:
            raise MemberNotResolvable(members=(spec_id,)) from exc
        return ResolvedMembers(
            shapes=(shape,), family=frozenset((shape.stat_var.removeprefix(_STAT_VAR_PREFIX),))
        )

    asked = query.family_query(code_index)
    if role_keys is not None:
        asked = dataclasses.replace(asked, role_keys=frozenset(role_keys))
    if open_role_keys is not None:
        asked = dataclasses.replace(asked, open_role_keys=frozenset(open_role_keys))
    five_tuple, slots = asked.five_tuple, asked.slots
    resolved = _resolve_index_members(asked, spec_id=spec_id, code_index=code_index)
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
        group = listed_group(code_index, asked, member_cap=enumerator.member_cap)
        path = "listed"
        if group is None:
            path = "walk"
            group = enumerator.enumerate(
                graph=graph,
                stamp_key=graph.generation_stamp().key,
                five_tuple=five_tuple,
                slots=slots,
                readings=absent_readings(code_index),
                role_keys=asked.role_keys,
                open_role_keys=asked.open_role_keys,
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
            f"spec {spec_id!r} enumerates past the "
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
            detail=(
                f"The graph has no variable with the measure and the constraints that {spec_id} "
                "states."
            ),
        )

    walked = frozenset(group.family)
    stated = member_family_of(group.stated_family) if group.stated_family is not None else None
    stubs = tuple(f"{_STAT_VAR_PREFIX}{candidate}" for candidate in group.stub_candidates)
    # Named only beside a stated family, since a truncated page's list is a sample of unknown cover.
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
            measurement_denominator=(
                five_tuple.measurement_denominator or member.unresolved_denominator
            ),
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
    query: MemberQuery,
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
    ref = cast(str, query.composite)
    if query.window.get("kind") == "latest" and not (
        elects_latest and reads_one_line(DECLARED_COMPOSITES[ref])
    ):
        raise CompositeWindowUnsupported(composite=ref)
    shapes: list[StatVarShape] = []
    family: set[str] = set()
    owners: dict[str, ComponentRole] = {}
    for component in components:
        resolved = resolve_definition_members(
            MemberQuery(component.identity),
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


def check_reproducible(query: MemberQuery, *, spec_id: str, shape: StatVarShape) -> None:
    """Check the identity's role keys and open roles against the shape, without the graph. A pinned
    identity's hash follows its dcid, so roles are its reproducibility check.

    Raises:
        DefinitionNotReproducible: A role is unsupported.
    """
    roles = [*query.places, *query.open_roles]
    undeclared = sorted(
        role for role in roles if declared_role_for(role, shape.declared_roles) is None
    )
    if undeclared:
        public = ROLES if str(query.document.get("identity_version")) == "2" else {}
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
    """Re-resolve a stored identity, check its roles, and build one request per member shape. A
    version 2 definition of a one-line composite elects its `latest` year at each build, and
    version 1 refuses.
    """
    query = MemberQuery(stored.identity)
    shapes = resolve_definition_members(
        query,
        spec_id=stored.spec_id,
        graph=graph,
        enumerator=enumerator,
        code_index=code_index,
        bounds=bounds,
        elects_latest=stored.identity_version == "2",
    ).shapes
    check_reproducible(query, spec_id=stored.spec_id, shape=shapes[0])
    requests = tuple(
        to_materialisation_request(query, shape=shape, code_index=code_index) for shape in shapes
    )
    return shapes, requests
