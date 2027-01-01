from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Final

from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.binding.whole_reading import (
    plain_whole_set,
    total_label,
    whole_groups_over_identity,
)
from dfo_apis.search.families.axis import classify_axis
from dfo_apis.search.families.identity_edit import validate_edited_identity
from dfo_apis.search.families.places.named_group import NamedGroup
from dfo_apis.search.families.places.place import expand_places
from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.values.measure_election import identity_dataset
from dfo_apis.search.models.spec.scope import (
    Entry,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.grammar import (
    Binding,
    BindingSet,
    BindingUnbound,
    BindingValue,
    GraphRef,
    RequestedWindow,
    Slot,
    SlotKey,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBinding,
    IdentityBindingAbsent,
    IdentityBindingSet,
    IdentityBindingUnbound,
    IdentityBindingValue,
    IdentityFacetBinding,
    IdentityFacetValueAbsent,
    IdentityFacetValueRequest,
    IdentitySlot,
    IdentityWindow,
    IdentityWindowAll,
    IdentityWindowLatest,
    IdentityWindowRange,
    binding_admits_value,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
    FacetBasis,
    ValueKind,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient, SubjectsCoverage
from dfo_apis.search.retrieval.units.unit_refs import expressible as _unit_request_expressible
from dfo_apis.search.retrieval.units.unit_refs import satisfies as _unit_request_satisfies
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import (
    fail_open_reads,
    note_lost_read,
)
from dfo_apis.search.runtime.errors import EngineInputError, GraphInfraError
from dfo_apis.search.scope.axes.provider import without_uncounted_inclusive
from dfo_apis.search.scope.axes.region import without_residuals
from dfo_apis.search.scope.sources import read_provenances
from dfo_apis.search.scope.tables import PartFacts, ScopeFacts
from dfo_apis.stores.specs.definition_plan import DefinitionPlan, definition_plan
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.binding.catalogue import (
    UnitEmptied,
    scoped_reads,
    unit_emptied_record,
    unit_held_reads,
)
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import RolePopulation
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import ANY_DATASET
from dfo_data_tools.indexes.code_index.views.members import pinned_refs
from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    Membership,
    MembershipPolicy,
    UnknownMembership,
)
from dfo_data_tools.indexes.entity_resolution.pack.regions import replacing_group_id
from dfo_data_tools.indexes.entity_resolution.shared import (
    shared_membership_policy,
    shared_memberships,
)
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.facets import facet_axis_value
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.vocabulary.roles import role_key_axis
from search.engine.region.facets import (
    _facet_source_dcid,
    identity_unit_hold,
    unit_binding_unheld,
)
from search.engine.region.grounding import (
    requested_window_from_date_request,
)
from search.engine.region.refs import provenance_labels
from search.engine.region.result import FacetAxisFilter
from search.engine.region.whole_totals import containing_reading, with_containing_total

logger = logging.getLogger(__name__)

UNCONFIRMED: Final = "unconfirmed"
"""How a log line names a posted group neither the graph nor the registry has, whose id is the
caller's text.
"""


@dataclass(frozen=True, slots=True, kw_only=True)
class DefinitionPayload:
    """One identity to re-materialise."""

    identity: BaseIdentity
    entity_groups: Mapping[EntityRoleKey, EntityGroup] | None = None
    """Kept only where the graph confirms the group for the identity's entities on that role."""

    populations: Mapping[str, RolePopulation] = field(default_factory=dict)
    """The population of each `entities` key that binds one in place of posted names."""

    composite: BaseIdentity | None = None
    """The composite whose table identity `identity` is, which the Spec is minted as."""

    minted_as: BaseIdentity | None = None
    """The identity the Spec is minted as when it is not `identity`. An answer whose member query
    differs from it is refused.
    """

    stored: bool = False
    """A stored dataset's identity, whose id covers every year of its window."""


def _binding_from_dcids(dcids: list[str], value_kind: ValueKind) -> Binding:
    values = [
        SlotValue(ref=GraphRef(ref=dcid, label=dcid), value_kind=value_kind) for dcid in dcids
    ]
    return BindingValue(value=values[0]) if len(values) == 1 else BindingSet(values=values)


def _binding_from_identity(binding: IdentityBinding, value_kind: ValueKind) -> Binding:
    if isinstance(binding, IdentityBindingValue):
        return _binding_from_dcids([binding.ref], value_kind)
    if isinstance(binding, IdentityBindingSet):
        return _binding_from_dcids(binding.refs, value_kind)
    if isinstance(binding, IdentityBindingUnbound):
        return BindingUnbound()
    raise ValueError(f"unknown IdentityBinding type: {type(binding)!r}")  # pragma: no cover


def _identity_slots_to_wire(
    identity_slots: list[IdentitySlot], confirmed_arcs: Mapping[str, dict]
) -> list[Slot]:
    observed: dict[str, list[str]] = {}
    for arcs in confirmed_arcs.values():
        for prop, value in read_constraints(arcs).items():
            observed.setdefault(prop, []).append(value)
    return [
        Slot(
            key=SlotKey(
                axis=classify_axis(slot.property, observed.get(slot.property, [])),
                property=GraphRef(ref=slot.property, label=slot.property),
                label=slot.property,
            ),
            binding=_binding_from_identity(slot.binding, "enum_value"),
        )
        for slot in identity_slots
        # The legacy engine expresses exclusion by omitting the property.
        if not isinstance(slot.binding, IdentityBindingAbsent)
    ]


def _requested_window_from_identity(window: IdentityWindow) -> RequestedWindow | None:
    """The identity window in engine request form.

    Raises:
        EngineInputError: `request_invalid` for a `latest` or every-year window with an opt-in, which
            Search would answer under another spec_id than the one posted.
    """
    if not isinstance(window, IdentityWindowRange) and window.include:
        raise EngineInputError(
            f"requested_window of kind {window.kind!r} carries include {window.include}; "
            "Search reads held-back years on a range window alone, so name the years",
            code="request_invalid",
        )
    if isinstance(window, IdentityWindowAll):
        return None
    if isinstance(window, IdentityWindowLatest):
        return "latest"
    if isinstance(window, IdentityWindowRange):
        return TimeWindow(
            start_year=window.start_year, end_year=window.end_year, include=window.include
        )
    raise ValueError(f"unknown IdentityWindow kind: {type(window)!r}")  # pragma: no cover


def _source_dcids_from_facets_provenance(
    facets: dict[str, IdentityFacetBinding] | None,
) -> list[str]:
    binding = (facets or {}).get("provenance")
    if binding is None:
        return []
    return list(pinned_refs({"provenance": binding.model_dump(mode="json")}))


def pinned_provenance_scope(
    facets: dict[str, IdentityFacetBinding] | None, *, code_index: CodeIndex
) -> AbstractContextManager[object]:
    """Narrow the catalogue to the provenances the posted `facets.provenance` names, so a pinned
    source is admitted before DFO precedence. Binds nothing when unbound or a declared composite.
    """
    binding = (facets or {}).get("provenance")
    if isinstance(binding, IdentityBindingValue) and binding.ref in DECLARED_COMPOSITES:
        return scoped_reads(None)
    pinned = _source_dcids_from_facets_provenance(facets)
    return scoped_reads(read_provenances(pinned, code_index=code_index) or None)


def posted_definition_plan(
    identity: BaseIdentity, *, pointer: str = "/input/identity"
) -> DefinitionPlan:
    """The definition plan of a validated posted `identity`, whose path in the body is `pointer`.

    Raises:
        EngineInputError: `requested_option_unavailable` for a family the taxonomy does not state.
    """
    try:
        return definition_plan(identity.model_dump(mode="json", exclude_none=True))
    except IdentityError as exc:
        raise EngineInputError(
            f"the definition cannot be read as a member query: {exc}",
            code="requested_option_unavailable",
            status=422,
            pointer=f"{pointer}/family",
        ) from exc


def options_definition_plan(identity: BaseIdentity | None) -> DefinitionPlan | None:
    """The definition plan of an options request's identity version 2, None otherwise. It is
    validated first, so a malformed one refuses as the door refuses it.

    Raises:
        EngineInputError: an invalid identity or a family the taxonomy does not state.
    """
    if identity is None or identity.identity_version != 2:
        return None
    validate_edited_identity(identity, pointer="/identity")
    return posted_definition_plan(identity, pointer="/identity")


def plan_scoped_reads(plan: DefinitionPlan | None) -> AbstractContextManager[object]:
    """Narrow the catalogue to the provenances `plan` admits, so reads see only what a build reads."""
    return scoped_reads(None if plan is None else plan.provenances)


def identity_unit_held_reads(
    facets: dict[str, IdentityFacetBinding] | None, *, members: Iterable[str]
) -> AbstractContextManager[UnitEmptied | None]:
    """Hold the reads of `members` to the identity's literal or national-currency unit, as a
    Datasets mint serves them. Other `StatVar`s keep every unit. Yields the emptied (`StatVar`,
    place) pairs, None with no filter.
    """
    return unit_held_reads(identity_unit_hold((facets or {}).get("unit"), stat_vars=members))


def unit_hold_emptied() -> bool:
    record = unit_emptied_record()
    return record is not None and bool(record.pairs())


def emptied_unit_refusal(
    places: Iterable[str], members: Iterable[str], emptied: UnitEmptied | None
) -> EngineInputError | None:
    """The `facet_not_available` refusal where the unit filter emptied every place read, else None."""
    wanted = list(dict.fromkeys(places))
    if emptied is None or not wanted or not set(wanted) <= emptied.entities(members):
        return None
    return EngineInputError(
        "facet axis 'unit' binds a unit no place holds a facet in: " + ", ".join(sorted(wanted)),
        code="facet_not_available",
        status=422,
        pointer="/input/facets/unit",
    )


def _facet_filter_from_bindings(
    graph: EngineGraphClient | None,
    source_dcids: list[str],
    facets: dict[str, IdentityFacetBinding] | None,
    *,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
    plan: DefinitionPlan | None = None,
) -> Mapping[str, FacetAxisFilter] | None:
    """The request's facet filter from the posted bindings and the definition plan, None when no
    axis is constrained.

    A `provenance` key is ignored in favour of `source_dcids`. Elected units replace the unit axis.
    A plan that limits facets also drops a facet with no provenance.
    """
    result: dict[str, FacetAxisFilter] = {}
    allowed_sources = frozenset(source_dcids)
    plan_scopes = plan is not None and plan.scopes_facets
    if allowed_sources or plan_scopes:
        result["provenance"] = FacetAxisFilter(
            predicate=lambda f: (
                (
                    not allowed_sources
                    or _facet_source_dcid(f) in allowed_sources
                    or f.provenance_id in allowed_sources
                )
                and (plan is None or plan.admits_facet(f.provenance_id))
            ),
        )
    for axis in ("measurementMethod", "unit"):
        admits = _facet_binding_admits(
            graph, (facets or {}).get(axis), elected_units=elected_units, deadline=deadline
        )
        if admits is not None:
            result[axis] = FacetAxisFilter(
                predicate=lambda f, admits=admits, axis=axis: admits(facet_axis_value(f, axis))
            )
    return result or None


def _facet_binding_admits(
    graph: EngineGraphClient | None,
    binding: IdentityFacetBinding | None,
    *,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
) -> Callable[[str | None], bool] | None:
    """The matching rule for one facet binding, None where this filter does not apply it: unbound, a
    unit elected per `StatVar` or held at the read, or a request with no `graph`.
    """
    if isinstance(binding, IdentityBindingValue | IdentityBindingSet | IdentityFacetValueAbsent):
        return lambda value, binding=binding: binding_admits_value(binding, value)
    if isinstance(binding, IdentityFacetValueRequest):
        if elected_units is not None or graph is None:
            return None
        request = binding.request
        return lambda value, request=request: (
            value is not None and _unit_request_satisfies(graph, request, value, deadline=deadline)
        )
    return None


def posted_facet_filter(
    facets: dict[str, IdentityFacetBinding] | None,
) -> Mapping[str, FacetAxisFilter] | None:
    """A resubmit's facet filter read with no graph, so a unit request filters nothing."""
    return _facet_filter_from_bindings(
        None, _source_dcids_from_facets_provenance(facets), facets, deadline=None
    )


def _unit_request_basis_from_facets(
    facets: dict[str, IdentityFacetBinding] | None,
) -> dict[str, FacetBasis] | None:
    binding = (facets or {}).get("unit")
    if not isinstance(binding, IdentityFacetValueRequest):
        return None
    request = binding.request
    basis: dict[str, FacetBasis] = {"currency": "bound", "prices": "bound"}
    if request.base_year is not None:
        basis["base_year"] = "bound"
    return basis


def _reject_inexpressible_unit(facets: dict[str, IdentityFacetBinding] | None) -> None:
    """Refuse an inexpressible request-form unit, and a national-currency form off
    `observationAbout`, before any graph or conversion catalogue read.
    """
    unit_binding = (facets or {}).get("unit")
    if (unheld := unit_binding_unheld(unit_binding)) is not None:
        raise EngineInputError(
            unheld.detail or str(unheld),
            code="facet_binding_unsupported",
            status=422,
            pointer="/input/identity/facets/unit",
        )
    if isinstance(unit_binding, IdentityFacetValueRequest) and not _unit_request_expressible(
        unit_binding.request
    ):
        detail = (
            "the requested currency is neither an ISO 4217 code nor a role shape, "
            "so no conversion can express it."
        )
        raise EngineInputError(
            detail,
            code="facet_binding_unsupported",
            status=501,
            pointer="/input/identity/facets/unit",
        )


def _rebind_source_slot(
    slots: list[Slot],
    source_dcids: list[str],
    graph: EngineGraphClient,
    *,
    deadline: float | None,
) -> list[Slot]:
    """Apply a posted source constraint after grounding, leaving facet selection unchanged."""
    if not source_dcids:
        return slots
    labels = provenance_labels(source_dcids, graph, deadline=deadline)
    values = [
        SlotValue(ref=GraphRef(ref=d, label=labels.get(d, d)), value_kind="source")
        for d in source_dcids
    ]
    binding = BindingValue(value=values[0]) if len(values) == 1 else BindingSet(values=values)
    return [
        slot.model_copy(update={"binding": binding}) if slot.key.axis == "source" else slot
        for slot in slots
    ]


def served_posted_identity(
    identity: BaseIdentity,
    entries: Sequence[Entry] | None,
    *,
    identity_version: IdentityVersion,
    excluded: frozenset[str],
    coverage: CoverageSnapshot,
) -> tuple[BaseIdentity, Sequence[Entry] | None]:
    """`identity` and its scope entries as a fresh search would serve them. It reads coverage and
    scans families, so run it off the event loop.
    """
    bound = with_containing_total(identity, coverage=coverage.index)
    facts = ScopeFacts(
        identity_version=identity_version,
        index=get_index(),
        coverage=coverage,
        part=PartFacts(excluded=excluded),
    )
    return without_uncounted_inclusive(bound, entries, facts=facts)


def posted_date_request(window: IdentityWindow) -> DateRequest | None:
    """The date request a posted window reads, None for every year. The posted `include` stands, so
    the answer keeps the posted spec_id.
    """
    requested_window = _requested_window_from_identity(window)
    if requested_window == "latest":
        return DateRequest(window=None, latest=True)
    if requested_window is not None:
        return DateRequest(
            window=requested_window,
            latest=False,
            reads_held=requested_window.opt_in,
            posted_opt_in=bool(requested_window.include),
        )
    return None


def _requested_window_for_id(date_request: DateRequest | None) -> RequestedWindow | None:
    """The identity's window for both materialisation and `spec_id`."""
    return requested_window_from_date_request(date_request)


def _graph_members(
    dcids: list[str],
    *,
    graph: EngineGraphClient,
    membership: MembershipPolicy,
    deadline: float | None,
) -> dict[str, frozenset[str] | None]:
    """The members of each node the membership policy does not apply, None where there is no
    complete answer. A region the policy omits has none.
    """
    expansions = expand_places(
        [dcid for dcid in dcids if membership.holds_region(dcid)], membership=membership
    )
    members: dict[str, frozenset[str] | None] = {
        dcid: None if expansion is None else frozenset(expansion.children)
        for dcid, expansion in expansions.items()
    }
    if rest := [dcid for dcid in dcids if dcid not in members]:
        pages = graph.node_subjects_many(
            rest,
            property="containedInPlace",
            max_results=settings().max_child_places,
            deadline=deadline,
        )
        for dcid in rest:
            page = pages.get(dcid)
            complete = page is not None and page.coverage is SubjectsCoverage.complete
            members[dcid] = frozenset(page.dcids) if page is not None and complete else None
    return members


def _policy_members(
    dcids: list[str], membership: MembershipPolicy
) -> dict[str, frozenset[str] | None]:
    """The membership policy's current places for each group or region, so a group with no member
    arcs is still confirmed.
    """
    return {dcid: frozenset(membership.places(dcid)) for dcid in dcids if dcid in membership}


def _refuse_retired_group_id(group: EntityGroup, role: str) -> None:
    """Refuse a retired resolvekit group id, which would miss the total and members keyed by the
    current id.
    """
    for name, posted in (("ref", group.ref), ("group_id", group.group_id)):
        if posted is None or (current := replacing_group_id(posted)) is None:
            continue
        raise EngineInputError(
            f"group id {posted!r} is retired; post {current!r}",
            code="request_invalid",
            status=422,
            pointer=f"/input/entity_groups/{role}/{name}",
        )


def _registry_group(group: EntityGroup, role: str) -> Membership | None:
    if group.group_id is None:
        return None
    try:
        return shared_memberships().groups.get(group.group_id)
    except UnknownMembership:
        raise EngineInputError(
            f"group id {group.group_id!r} names no group the resolver knows",
            code="request_invalid",
            status=422,
            pointer=f"/input/entity_groups/{role}/group_id",
        ) from None


def _registry_named_group(
    group: EntityGroup, registry_group: Membership, role: str, role_entities: frozenset[str]
) -> NamedGroup | None:
    """`group` read as its registry group's members, with the declared total kept aside. None when
    they are not the role's entities.
    """
    if frozenset(registry_group.places()) != role_entities:
        logger.info(
            "resubmit dropped group %s on role %s: its registry members differ from the "
            "role's entities",
            group.group_id,
            role,
        )
        return None
    total = get_index().totals_by_group.get(registry_group.ref)
    return NamedGroup(
        label=registry_group.label,
        dcid=None,
        member_dcids=role_entities,
        total=None if total is None else total.dcid,
        group_id=group.group_id,
    )


def _note_confirmation_loss(name: str, dcids: list[str], exc: BaseException) -> None:
    # The ids are the caller's until confirmed, and the error can quote them.
    logger.warning("resubmit lost %s for %d posted ids: %s", name, len(dcids), type(exc).__name__)
    note_lost_read(name, exc, beside=True)


def _confirmation_read(name: str, dcids: list[str]) -> AbstractContextManager[float]:
    """Read under the fail-open budget, logging no posted id."""
    return fail_open_reads(
        name,
        budget_s=settings().fail_open_read_budget_s,
        about={"posted ids": len(dcids)},
        log_error_text=False,
        beside=True,
    )


def definition_named_groups(
    inp: DefinitionPayload, *, graph: EngineGraphClient, deadline: float | None
) -> tuple[NamedGroup, ...]:
    """The posted groups that the graph or the code index confirms.

    A group is read as its total where the role binds the one declared total, else as its members,
    and kept only when those are the role's entities. A lost read drops the groups it covers, and
    the entities still bind. Only ids the graph or registry has are logged, as the rest are the
    caller's text. A role read as its side's whole population includes it, so a first answer's whole
    total survives a resubmit.
    """
    kept: list[tuple[str, str, EntityGroup, frozenset[str], str | None]] = []
    whole = _whole_named_groups(inp.identity, posted=inp.entity_groups or {})
    named: list[NamedGroup] = list(whole.values())
    entities = inp.identity.entities
    for role, group in (inp.entity_groups or {}).items():
        # Check every id before any group drops, so a request refuses alike whatever its years.
        _refuse_retired_group_id(group, role)
        registry_group = _registry_group(group, role)
        if role in whole:
            continue
        if group.whole_of and group.total is not None:
            logger.info(
                "resubmit dropped 1 group on role %s: the identity does not read it whole",
                role,
            )
            continue
        if role not in entities:
            logger.info(
                "resubmit dropped 1 group on role %s: the identity binds no entity there",
                role,
            )
            continue
        role_entities = frozenset(entities[role])
        # A summed region binds residual buckets beside its members, and the group stands for the
        # members.
        role_members = (
            frozenset(without_residuals(role_entities, get_index(), axis=role_key_axis(role)))
            or role_entities
        )
        total = _bound_total(group, role, role_entities)
        if group.total is not None and total is None:
            logger.info(
                "resubmit dropped 1 group on role %s: the code index does not tie its total "
                "to the group on the role's flow axis, or the role binds more than it",
                role,
            )
            continue
        if group.ref is None:
            if total is not None:
                named.append(
                    NamedGroup(
                        label=total_label(total),
                        dcid=None,
                        member_dcids=role_entities,
                        total=total,
                        group_id=group.group_id,
                    )
                )
            elif registry_group is not None:
                if restored := _registry_named_group(group, registry_group, role, role_members):
                    named.append(restored)
            elif (plain := plain_whole_set(role_entities)) is not None:
                named.append(plain)
            else:
                logger.info(
                    "resubmit dropped 1 group on role %s: it names no graph node",
                    role,
                )
            continue
        members = role_entities if total is not None else role_members
        kept.append((group.ref, role, group, members, total))
    if not kept:
        return tuple(named)
    dcids = sorted({dcid for dcid, *_ in kept})
    read_as_members = sorted({dcid for dcid, *_, total in kept if total is None})
    membership = shared_membership_policy()
    group_members = _policy_members(read_as_members, membership)
    member_dcids = [dcid for dcid in read_as_members if dcid not in group_members]

    def read_labels() -> dict[str, str] | None:
        if not read_as_members:
            return {}
        with _confirmation_read("named group labels", read_as_members):
            return graph.node_labels_batch(read_as_members)
        return None

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="group-labels") as pool:
        labels_read = submit_with_context(pool, read_labels)
        types: dict[str, str] | None = None
        with _confirmation_read("named group types", dcids):
            types = {dcid: found[0] for dcid, found in graph.node_types_batch(dcids).items()}
        if types is not None and member_dcids:
            # The members read keeps the request deadline: a large node's took up to 9 s, which the
            # fail-open budget would drop.
            try:
                group_members |= _graph_members(
                    member_dcids, graph=graph, membership=membership, deadline=deadline
                )
            except GraphInfraError as exc:
                _note_confirmation_loss("named group members", member_dcids, exc)
                return tuple(named)
        labels = labels_read.result()
    if types is None:
        return tuple(named)
    for dcid, role, group, members, total in kept:
        if total is not None:
            label = total_label(total)
        elif labels is not None:
            label = labels.get(dcid, group.label)
        else:
            continue
        held = members if total is not None else group_members[dcid]
        if held == members:
            named.append(
                NamedGroup(
                    label=label,
                    dcid=dcid,
                    member_dcids=members,
                    entity_type=types.get(dcid),
                    total=total,
                )
            )
            continue
        logger.info(
            "resubmit dropped group %s on role %s: %s (role entities %d)",
            dcid if dcid in types or dcid in (labels or {}) else UNCONFIRMED,
            role,
            "the members read is incomplete"
            if held is None
            else f"members differ (held members {len(held)})",
            len(members),
        )
    return tuple(named)


def _whole_named_groups(
    identity: BaseIdentity, *, posted: Mapping[EntityRoleKey, EntityGroup]
) -> dict[str, NamedGroup]:
    """The whole population of each flow role, read over the identity's window as a first answer
    reads it. Empty where the code index does not elect the dataset.
    """
    dataset = identity_dataset(identity)
    if dataset is None:
        return {}
    groups = whole_groups_over_identity(
        identity,
        (
            role
            for role in identity.entities
            if (group := posted.get(role)) is None
            or group.whole_of
            or _posts_plain_whole_set(group, identity.entities[role])
        ),
    )
    for role, dcids in identity.entities.items():
        if role in groups or role in posted or len(dcids) != 1:
            continue
        reading = containing_reading(dcids[0], datasets=(dataset,))
        if reading is not None and reading.axis == role_key_axis(role):
            groups[role] = reading.named_group()
    return groups


def _posts_plain_whole_set(group: EntityGroup, dcids: Sequence[str]) -> bool:
    return (
        group.ref is None
        and group.total is None
        and group.group_id is None
        and plain_whole_set(dcids) is not None
    )


def _bound_total(group: EntityGroup, role: str, role_entities: frozenset[str]) -> str | None:
    """The one party `role` binds when the code index declares it the total of the posted group,
    else None. A subject role binds none.
    """
    if len(role_entities) != 1:
        return None
    (party,) = role_entities
    row = get_index().parties.get(party)
    posted = group.ref or group.group_id
    if row is None or row.totals is None or posted not in (None, row.totals):
        return None
    axis = role_key_axis(role)
    if axis is None or not row.publishes(axis, ANY_DATASET):
        return None
    return party if group.total in (None, party) else None
