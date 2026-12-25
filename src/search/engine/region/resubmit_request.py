"""Translate a posted identity into engine request structures and guards."""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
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
from dfo_apis.search.models.doors.request import (
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.parts.asked import (
    AskedSet,
)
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
    IdentityShape,
    IdentityShapeDenominatorRef,
    IdentityShapeDenominatorUnresolved,
    IdentityShapePin,
    IdentitySlot,
    IdentityWindow,
    IdentityWindowAll,
    IdentityWindowLatest,
    IdentityWindowRange,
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
    note_degraded_read,
    note_lost_read,
)
from dfo_apis.search.runtime.errors import EngineInputError, GraphInfraError, graph_read_cut
from dfo_apis.search.scope.axes.provider import without_uncounted_inclusive
from dfo_apis.search.scope.axes.region import without_residuals
from dfo_apis.search.scope.sources import read_provenances
from dfo_apis.search.scope.tables import PartFacts, ScopeFacts
from dfo_apis.stores.specs.definition_plan import DefinitionPlan, definition_plan
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError
from dfo_data_tools.indexes.binding.catalogue import (
    UnitEmptied,
    scoped_reads,
    unit_emptied_record,
    unit_held_reads,
)
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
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
    binding_admits_value,
    identity_unit_hold,
    unit_binding_unheld,
)
from search.engine.region.grounding import (
    reject_reversed_window,
    requested_window_from_date_request,
)
from search.engine.region.refs import provenance_labels
from search.engine.region.result import FacetAxisFilter
from search.engine.region.whole_totals import containing_reading, with_containing_total

logger = logging.getLogger(__name__)

UNCONFIRMED: Final = "unconfirmed"
"""What a log line names a posted group or set by when neither the graph nor the registry
holds its id, which is then the caller's text."""


def _describe_shape(shape: IdentityShape) -> str:
    """Render a described shape for diagnostic text only."""
    if isinstance(shape, IdentityShapePin):
        return shape.id
    parts = [p for p in (shape.population_type, shape.measured_property, shape.stat_type) if p]
    if shape.measurement_qualifier:
        parts.append(shape.measurement_qualifier)
    denom = shape.measurement_denominator
    if isinstance(denom, IdentityShapeDenominatorRef):
        parts.append(f"per {denom.ref}")
    elif isinstance(denom, IdentityShapeDenominatorUnresolved):
        parts.append("per unresolved")
    return " ".join(parts) if parts else "shape"


def _binding_from_dcids(dcids: list[str], value_kind: ValueKind) -> Binding:
    """Build a labelled wire binding from canonical identity dcids."""
    values = [
        SlotValue(ref=GraphRef(ref=dcid, label=dcid), value_kind=value_kind) for dcid in dcids
    ]
    return BindingValue(value=values[0]) if len(values) == 1 else BindingSet(values=values)


def _binding_from_identity(binding: IdentityBinding, value_kind: ValueKind) -> Binding:
    """Adapt an identity binding to its equivalent wire binding."""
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
    """Rebuild slot axes from the elected members' confirmed arcs without another graph
    read."""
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
    """Translate the always-present identity window to engine request form, a range keeping
    its opt-in (`TimeWindow.include`).

    Raises:
        EngineInputError: `request_invalid` for a `latest` or every-year window including an
            opt-in. Search reads excluded years on a range alone, and would otherwise
            answer under another spec_id than the one posted.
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
    """Return the posted `facets.provenance` refs (`dfo_data_tools.indexes.code_index.views.members.pinned_refs`), the
    one source of a resubmit's provenance pin. `[]` when provenance is unbound."""
    binding = (facets or {}).get("provenance")
    if binding is None:
        return []
    return list(pinned_refs({"provenance": binding.model_dump(mode="json")}))


def pinned_provenance_scope(
    facets: dict[str, IdentityFacetBinding] | None, *, code_index: CodeIndex
) -> AbstractContextManager[object]:
    """Bind the request's catalogue narrowed to the provenances the posted
    `facets.provenance` refs name under `dfo_data_tools.indexes.code_index` (`source_scope.read_provenances`, every
    member provenance of a dataset's id and a member's id alone;
    `dfo_data_tools.indexes.binding.catalogue.scoped_reads`), so a pinned source is admitted before DFO precedence and a base pin serves at a place where a DFO table also contains data. Binds nothing when
    provenance is unbound, or binds a declared composite, whose reads are those of the
    identity its option was set on (`dfo_data_tools.indexes.code_index.model.composites.table_identity`), which pins no
    provenance."""
    binding = (facets or {}).get("provenance")
    if isinstance(binding, IdentityBindingValue) and binding.ref in DECLARED_COMPOSITES:
        return scoped_reads(None)
    pinned = _source_dcids_from_facets_provenance(facets)
    return scoped_reads(read_provenances(pinned, code_index=code_index) or None)


def posted_definition_plan(
    identity: BaseIdentity, *, pointer: str = "/input/identity"
) -> DefinitionPlan:
    """The definition plan of the posted `identity`
    (`stores.specs.definition_plan.definition_plan`), which the caller has validated
    (`validate_edited_identity`). `pointer` is the identity's path in the door's body.

    Raises:
        EngineInputError: `requested_option_unavailable` (422) at `{pointer}/family` for a
            definition whose family the working taxonomy does not state, the refusal a build
            of it gives (`dfo_apis.datasets.doors.worker.v2_jobs.not_buildable_problem`).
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
    """The definition plan of the options door's posted identity version 2 `identity`, read
    once the identity core accepts it (`validate_edited_identity`, at `/identity`), so a
    malformed identity refuses as the door refuses it before its family is read. `None` for a
    spec1 identity or none.

    Raises:
        EngineInputError: what `validate_edited_identity` raises, and
            `requested_option_unavailable` (422) at `/identity/family`
            (`posted_definition_plan`).
    """
    if identity is None or identity.identity_version != 2:
        return None
    validate_edited_identity(identity, pointer="/identity")
    return posted_definition_plan(identity, pointer="/identity")


def payload_definition_plan(inp: ResubmitIdentityPayload) -> DefinitionPlan | None:
    """The definition plan a resubmit of `inp` reads under: that of the composite it is minted as,
    else of the version 2 definition it is minted as (`ResubmitIdentityPayload.minted_as`),
    else of its posted version 2 identity. `None` for a spec1 read.

    Raises:
        EngineInputError: as `posted_definition_plan`.
    """
    for posted in (inp.composite, inp.minted_as, inp.identity):
        if posted is not None and posted.identity_version == 2:
            return posted_definition_plan(posted)
    return None


def plan_scoped_reads(plan: DefinitionPlan | None) -> AbstractContextManager[object]:
    """Bind the request's catalogue narrowed to the provenances `plan` admits
    (`DefinitionPlan.provenances`, the set `DefinitionPlan.admits_facet` reads), so a describe of
    a version 2 definition and the options it lists read only the facets a build of it reads
    (`dfo_apis.datasets.serving.builds.engine_query.scope_to_family`). Binds nothing for a plan
    that limits no facet."""
    return scoped_reads(None if plan is None else plan.provenances)


def identity_unit_held_reads(
    facets: dict[str, IdentityFacetBinding] | None, *, members: Iterable[str]
) -> AbstractContextManager[UnitEmptied | None]:
    """Bind a resubmit's reads of its elected `members` to the identity's literal unit, set
    of units or national-currency form, applied at facet admission
    (`facets.identity_unit_hold`, `dfo_data_tools.indexes.binding.catalogue.unit_held_reads`), as a Datasets mint
    of the identity serves them: availability, window gaps, year spans and the election of
    `members` see only the bound unit's facets, and any other `StatVar` read under it, a
    related measure's among them, keeps every unit. Yields the record of the (`StatVar`,
    place) pairs emptied by the unit filter, `None` when no filter applies. The provenance refs bind for the
    whole resubmit (`pinned_provenance_scope`)."""
    return unit_held_reads(identity_unit_hold((facets or {}).get("unit"), stat_vars=members))


def unit_hold_emptied() -> bool:
    """Whether the resubmit's unit filter (`identity_unit_held_reads`) has so far emptied a
    (`StatVar`, place) pair, that is a place with data with none of it in the bound unit."""
    record = unit_emptied_record()
    return record is not None and bool(record.pairs())


def emptied_unit_refusal(
    places: Iterable[str], members: Iterable[str], emptied: UnitEmptied | None
) -> EngineInputError | None:
    """The `facet_not_available` refusal of a resubmit whose unit filter
    (`identity_unit_held_reads`) emptied every place in `places`, the ones its read resolved,
    for its elected `members`, so each contains data and none of it is in the bound unit, which
    for the national-currency form is each place's currency. None while any place kept
    a facet of a member, or for a read over no place or without a filter."""
    wanted = list(dict.fromkeys(places))
    if emptied is None or not wanted or not set(wanted) <= emptied.entities(members):
        return None
    return EngineInputError(
        "facet axis 'unit' binds a unit no place holds a facet in: " + ", ".join(sorted(wanted)),
        code="facet_not_available",
        status=422,
        pointer="/input/facets/unit",
    )


def _accounting_slots_with_translated_provenance(
    slots: list[Slot],
    facets: dict[str, IdentityFacetBinding] | None,
) -> list[Slot]:
    """Add a placeholder source slot for provenance-facet edit accounting.

    The request validator forbids a simultaneous source slot. This synthetic
    slot is used only to record that the client re-sent provenance.
    """
    dcids = _source_dcids_from_facets_provenance(facets)
    if not dcids:
        return slots
    values = [SlotValue(ref=GraphRef(ref=d, label=d), value_kind="source") for d in dcids]
    binding = BindingValue(value=values[0]) if len(values) == 1 else BindingSet(values=values)
    return [
        *slots,
        Slot(key=SlotKey(axis="source", property=None, label="data source"), binding=binding),
    ]


def _facet_filter_from_bindings(
    graph: EngineGraphClient | None,
    source_dcids: list[str],
    facets: dict[str, IdentityFacetBinding] | None,
    *,
    elected_units: Mapping[str, frozenset[str]] | None = None,
    deadline: float | None,
    plan: DefinitionPlan | None = None,
) -> Mapping[str, FacetAxisFilter] | None:
    """Build the request's facet filter from the posted source, method, and unit bindings,
    and the definition plan of the posted definition.

    Provenance admits a facet whose provenance axis value (`_facet_source_dcid`, the
    declared dataset's id) or provenance on a member is one of `source_dcids`, so a pin of
    one member admits that member's facets alone, and a `provenance` key in
    `identity.facets` is ignored. The resubmit already reads under
    `pinned_provenance_scope`, so the provenance filter keeps what admission kept. Each
    other axis tests its value through `_facet_binding_admits`, the one matching rule every
    filtered election applies, so a null ref admits the facets that declare no value on the
    axis. Elected units are supplied when per-`StatVar` narrowing replaces the unit axis, which
    then does not add any unit filter here. A unit request reads the graph's currency units within
    the absolute monotonic `deadline`, and with no `graph` does not add any unit filter
    (`posted_facet_filter`). A `plan` that limits facets (`DefinitionPlan.scopes_facets`) admits on
    the provenance axis only the facets it admits (`DefinitionPlan.admits_facet`), the facets a
    build of the definition reads (`dfo_apis.datasets.serving.builds.engine_query.scope_to_family`),
    a facet with no provenance among those it drops. Return `None` when no axis is
    constrained.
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
    """The matching rule for one facet binding over an axis value, `None` for a facet that
    has no value on the axis.

    Ref, set and null-ref bindings apply `binding_admits_value`. A literal unit ref or set
    has already narrowed the reads of the elected members (`identity_unit_held_reads`), so
    its predicate admits every facet they return. Request-form units use `satisfies`, and a
    facet without a unit fails them. With `elected_units`, unit admission is handled per
    `StatVar` elsewhere, so return `None`, and with no `graph` to read currency units from.
    Unbound bindings also return `None`, as does a national-currency unit, which the reads
    filter to each place's currency (`identity_unit_held_reads`).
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
    """The facet filter a resubmit of an identity binding `facets` reads its coverage under
    (`_facet_filter_from_bindings`), its provenance refs those `facets.provenance` pins, read
    with no graph: a ref, set or null ref on the provenance, method or unit axis admits the
    facets it matches, and a unit request, which needs the graph's currency units, filters
    nothing. None when no axis is constrained."""
    return _facet_filter_from_bindings(
        None, _source_dcids_from_facets_provenance(facets), facets, deadline=None
    )


def _unit_request_basis_from_facets(
    facets: dict[str, IdentityFacetBinding] | None,
) -> dict[str, FacetBasis] | None:
    """Return `bound` for request-form unit members and `None` for other bindings.

    The client supplies the full currency/prices/base_year request, so each
    member is marked `bound`.
    Include `base_year` only when the request supplies it.
    """
    binding = (facets or {}).get("unit")
    if not isinstance(binding, IdentityFacetValueRequest):
        return None
    request = binding.request
    basis: dict[str, FacetBasis] = {"currency": "bound", "prices": "bound"}
    if request.base_year is not None:
        basis["base_year"] = "bound"
    return basis


def _reject_inexpressible_unit(facets: dict[str, IdentityFacetBinding] | None) -> None:
    """Reject an inexpressible request-form unit, and a national-currency form on a role
    other than `observationAbout`, before other graph reads.

    The first refusal is `facet_binding_unsupported` (501), the same as the later facet
    check. The second is `facet_binding_unsupported` (422), as a Datasets mint refuses it
    (`facets.unit_binding_unheld`), before the conversion catalogue the filter reads is
    consulted. The check reads nothing from the graph. Ref and set bindings do not need any check.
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
    """Apply a posted source constraint after grounding, leaving facet selection unchanged.

    Empty `source_dcids` leaves the source slot unbound. Each source is named by
    `refs.provenance_labels`, its read bounded by `deadline`, else by its DCID.
    """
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
    excluded: frozenset[str],
    coverage: CoverageSnapshot,
) -> tuple[BaseIdentity, Sequence[Entry] | None]:
    """A posted `identity` and its scope `entries` as a fresh search of the identity would
    serve them, read alike for identity and candidate entries: each flow side the identity
    leaves open binds its dataset's containing total where a fresh search would
    (`whole_totals.with_containing_total`), and an inclusive composite whose providers a
    fresh search would not offer the inclusive scope, as where the entry echoes an exclusion
    of one of its tables (`excluded`, `PartFacts.excluded`), serves its bilateral line, with
    that scope a included entry (`scope.provider.without_uncounted_inclusive`). Reads coverage
    and scans families, so callers run it off the event loop."""
    bound = with_containing_total(identity, coverage=coverage.index)
    facts = ScopeFacts(index=get_index(), coverage=coverage, part=PartFacts(excluded=excluded))
    return without_uncounted_inclusive(bound, entries, facts=facts)


def _date_request_for_resubmit(inp: ResubmitIdentityPayload) -> DateRequest | None:
    """Build the materialisation window from the identity's requested window
    (`posted_date_request`)."""
    return posted_date_request(inp.identity.requested_window)


def posted_date_request(window: IdentityWindow) -> DateRequest | None:
    """The date request a posted identity's `window` reads, None for every year.

    An explicit `latest` sentinel resolves against the current latest year on
    each resubmit. A concrete range is applied directly, reading the excluded years its
    `include` names (`DateRequest.reads_held`). The posted `include` stands as posted
    (`DateRequest.posted_opt_in`), so Search answers under the spec_id posted, including
    once a partial year it names has completed. A window narrowed from it settles again.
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


def _reject_reversed_resubmit_window(
    inp: ResubmitIdentityPayload,
    date_request: DateRequest | None,
) -> None:
    """Reject reversed windows with `request_invalid` before materialisation or graph reads."""
    reject_reversed_window(_requested_window_from_identity(inp.identity.requested_window))
    if date_request is not None:
        reject_reversed_window(date_request.window)


def _requested_window_for_id(date_request: DateRequest | None) -> RequestedWindow | None:
    """Return the identity's window for both materialisation and `spec_id` construction: the
    window `date_request` reads, the posted one (`_date_request_for_resubmit`) or the period
    a unit request narrows it to (`convertibility.unit_request_period`)."""
    return requested_window_from_date_request(date_request)


def _graph_members(
    dcids: list[str],
    *,
    graph: EngineGraphClient,
    membership: MembershipPolicy,
    deadline: float | None,
) -> dict[str, frozenset[str] | None]:
    """The members of each node in `dcids` the membership policy does not apply, `None` where
    there is no complete answer.

    A region the policy omits (`MembershipPolicy.holds_region`, such as Antarctica) has no
    members (`place.expand_places`), and graph containment is not read for it. Any other node
    has its `<-containedInPlace` subjects, read in one batch, whatever its graph type."""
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
    """The members the membership policy includes today under the default projection for each
    dcid in `dcids` that names one of its groups or regions, `None` where the authority
    records no such projection. The policy answers without a graph read, so a group whose
    node has no member arcs, such as `GroupOfSeven`, is still confirmed, and a region
    has the countries the Graph API's resolve and members doors give."""
    members = {dcid: membership.members(dcid).members for dcid in dcids if dcid in membership}
    return {
        dcid: frozenset(held) if isinstance(held, tuple) else None for dcid, held in members.items()
    }


def _refuse_retired_group_id(group: EntityGroup, role: str) -> None:
    """Refuse a posted group under a resolvekit id the group's graph node replaced, which
    would otherwise miss the total and members keyed by the current id.

    Raises:
        EngineInputError: `group.ref` or `group.group_id` is a retired group id.
    """
    for field, posted in (("ref", group.ref), ("group_id", group.group_id)):
        if posted is None or (current := replacing_group_id(posted)) is None:
            continue
        raise EngineInputError(
            f"group id {posted!r} is retired; post {current!r}",
            code="request_invalid",
            status=422,
            pointer=f"/input/entity_groups/{role}/{field}",
        )


def _registry_group(group: EntityGroup, role: str) -> Membership | None:
    """The membership registry's group `group.group_id` names, `None` when it posts none.

    Raises:
        EngineInputError: the registry has no group with that id.
    """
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
    """`group` read as the members of its registry group, under the registry's label as a
    first answer names a group with no node (`phase_intake._phase_resolve_places`), with the
    total the code index declares for that group (`CodeIndex.totals_by_group`) kept aside,
    as a first answer keeps it (`ResolvedSpec.group_totals`). `None` when the registry's
    members under the default projection are not the role's entities."""
    members = registry_group.members()
    if not isinstance(members, tuple) or frozenset(members) != role_entities:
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


def _note_confirmation_loss(
    name: str, dcids: list[str], exc: BaseException, *, cut_members: set[str] | None = None
) -> None:
    # The ids are the caller's until the lost read confirms them, and the error can quote them.
    logger.warning("resubmit lost %s for %d posted ids: %s", name, len(dcids), type(exc).__name__)
    # The part memo checks for cuts before posted sets mark their regions degraded.
    note_lost_read(name, exc)
    if graph_read_cut(exc):
        note_degraded_read(name)
        if cut_members is not None:
            cut_members.update(dcids)


@contextmanager
def _confirmation_read(
    name: str, dcids: list[str], *, cut_members: set[str] | None = None
) -> Generator[None]:
    """Keep the optional metadata budget, but report a transport cut that drops membership."""
    with fail_open_reads(
        name,
        budget_s=settings().fail_open_read_budget_s,
        about={"posted ids": len(dcids)},
        log_error_text=False,
    ):
        try:
            yield
        except GraphDeadlineExceededError as exc:
            if not graph_read_cut(exc):
                raise
            _note_confirmation_loss(name, dcids, exc, cut_members=cut_members)


def resubmit_named_groups(
    inp: ResubmitIdentityPayload, *, graph: EngineGraphClient, deadline: float | None
) -> tuple[NamedGroup, ...]:
    """The groups posted beside the identity that the graph or the code index confirms.

    A group whose role binds the one party the code index declares the total of the posted
    dcid's group (`_bound_total`) is read as that total, whether or not it posts `total`, so
    a client that posts back only a group's label and dcid gets the group it was served. A
    posted `total` that is not the one so bound drops the group. Any other group is read as
    its members, and is kept only when it posts a dcid and that dcid's members are the
    identity's entities on the role: the membership policy's members for a group or region
    it includes (`_policy_members`), the graph's members of the node otherwise
    (`_graph_members`). A group posted under a retired group id refuses
    (`_refuse_retired_group_id`), on any role and in any years, before any other check.

    A group read as its total takes the total's label (`whole_reading.total_label`), as a
    first answer names it, with or without a dcid. A kept group with a dcid read as its
    members takes the graph's label for the node, as a first answer does
    (`place_roles.request_named_groups`), and the posted label stands only where the graph
    gives the node none, since nothing else names it. A kept group with a dcid takes the
    graph's type for the node, and the posted type is ignored. A group posting no dcid is
    kept when its total ties it to the role, or when it posts a `group_id` the membership
    registry includes and the registry's members are the role's entities, which restores the
    registry's label and the total the code index declares for it (`_registry_named_group`).
    A posted `group_id` absent from the registry refuses (`_registry_group`). A group
    posting no dcid on a role binding exactly a whole total set's members is kept as that
    set (`whole_reading.plain_whole_set`), as a first answer states it. Any other group
    posting no dcid drops, since nothing ties its label to the role's entities, and so does
    a group on a role the identity binds no entity on.

    The posted dcids' types, and the labels of those read as their members, are read side by
    side, one batch each, under the fail-open budget (`degraded_reads.fail_open_reads`), and
    the members after the types, under the request's deadline. Each dropped group is logged
    at info with its role and the reason, and with its id only where the graph or the registry
    holds it, since a posted label or id is the caller's text. A lost type read, or a
    `GraphInfraError` on the members read, drops the groups it covers. A lost label read drops the groups read as their members and
    keeps those read as their total. Each lost read is logged at warning and noted
    (`degraded_reads.note_lost_read`), and the role's entities still bind.

    A role whose entities the identity's dataset reads as the whole population of its side
    (`_whole_named_groups`) includes that population where the request posts a whole group,
    the plain set a first answer states for a whole total set, or none on it, so a first
    answer's whole total survives a resubmit that posts no group and a plain set read whole
    in the resubmit's years reads whole. A whole group posted on a role the identity does
    not read whole drops where it stands for one whole total, which the role then binds as
    a party, as a first answer states it (`whole_reading.unread_whole_group`); any other is
    checked as above, its `whole_of` set aside. A role bound to its side's containing total
    includes the total's group only where the request posts none on it, as on a side the
    posted identity left open, so a resubmit of `"ODA from DAC donor countries"` keeps the
    group its first answer named.
    """
    kept: list[tuple[str, str, EntityGroup, frozenset[str], str | None]] = []
    whole = _whole_named_groups(inp.identity, posted=inp.entity_groups or {})
    named: list[NamedGroup] = list(whole.values())
    entities = inp.identity.entities
    for role, group in (inp.entity_groups or {}).items():
        # Every posted id is checked before any group drops or a whole reading replaces it,
        # so a request refuses alike whatever its years.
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
        # A summed region binds its residual buckets beside its members. The group stands
        # for the members (`scope.region.is_residual`).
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
    # A group read as its total takes the total's label, so only the others read a label.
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
            # The members read keeps the request's deadline: a large node's members took 1 to
            # 9 s to read against dfo-dev when healthy, so the fail-open budget would drop
            # groups the graph confirms.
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
            # The lost label read is logged and noted where it failed (`fail_open_reads`).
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


def confirmed_named_sets(
    recorded: Sequence[AskedSet],
    *,
    graph: EngineGraphClient,
    deadline: float | None,
    cut_members: set[str] | None = None,
) -> list[AskedSet | None]:
    """Each set of a posted question record (`AskedQuestion.named_sets`) as the graph or the
    membership registry confirms it, in `recorded` order, `None` for one neither confirms.

    A set posting a dcid (`EntityGroup.ref`) is kept when that node's members, the
    membership policy's for a group or region it includes (`_policy_members`) and the graph's
    otherwise (`_graph_members`), are the posted members, or when they are the agencies the
    code index lists under the party (`CodeIndex.reads_party_closure`), and it takes the
    graph's label and type for the node. A set posting only a `group_id` is kept when the
    registry's members under the default projection are the posted members, and takes the
    registry's label, as a first answer names a group with no node (`phase_intake._phase_resolve_places`). A
    kept set whose node the graph does not give any label keeps its posted label, as
    `resubmit_named_groups` keeps a group's, since the first answer named it by the
    question's words and nothing else contains them. A kept set has no other posted field
    of its group, and a set posting neither a dcid nor a `group_id` drops. The reads run as
    `resubmit_named_groups` runs them: labels and types under the fail-open budget, members
    under the request's deadline, and a lost read drops the sets it covers. Each dropped set
    is logged at info. `cut_members` collects the node ids a transport cut dropped
    before the entry's read record starts."""
    confirmed: list[AskedSet | None] = [None] * len(recorded)
    by_ref: dict[str, list[int]] = {}
    for index, item in enumerate(recorded):
        group = item.group
        if group.ref is not None:
            by_ref.setdefault(group.ref, []).append(index)
        elif group.group_id is not None:
            confirmed[index] = _registry_set(item)
        else:
            logger.info("resubmit dropped 1 set: it names no graph node or group")
    if not by_ref:
        return confirmed
    dcids = sorted(by_ref)
    membership = shared_membership_policy()
    members = _policy_members(dcids, membership)
    labels: dict[str, str] | None = None
    types: dict[str, str] | None = None
    with _confirmation_read("named set labels", dcids, cut_members=cut_members):
        labels = graph.node_labels_batch(dcids)
    with _confirmation_read("named set types", dcids, cut_members=cut_members):
        types = {dcid: found[0] for dcid, found in graph.node_types_batch(dcids).items()}
    if labels is None or types is None:
        return confirmed
    if rest := [dcid for dcid in dcids if dcid not in members]:
        try:
            members |= _graph_members(rest, graph=graph, membership=membership, deadline=deadline)
        except GraphInfraError as exc:
            _note_confirmation_loss("named set members", rest, exc, cut_members=cut_members)
    for dcid, indices in by_ref.items():
        for index in indices:
            item = recorded[index]
            if members.get(dcid) != frozenset(item.members) and not (
                get_index().reads_party_closure(dcid, item.members)
            ):
                logger.info(
                    "resubmit dropped set %s of %d members: the graph does not confirm it",
                    dcid if dcid in types or dcid in labels else UNCONFIRMED,
                    len(item.members),
                )
                continue
            # A node the graph does not give any label keeps the posted one, as `resubmit_named_groups`
            # keeps it: the first answer used the question's words for it, and nowhere else.
            label = labels.get(dcid, item.group.label)
            confirmed[index] = item.model_copy(
                update={"group": EntityGroup(ref=dcid, label=label, entity_type=types.get(dcid))}
            )
    return confirmed


def _registry_set(item: AskedSet) -> AskedSet | None:
    """`item`, a set posting a `group_id` and no dcid, with the registry's label where the
    registry's members under the default projection are its members, else `None`."""
    group_id = item.group.group_id
    assert group_id is not None, "only a set posting a group_id is read from the registry"
    try:
        registry_group = shared_memberships().groups.get(group_id)
    except UnknownMembership:
        registry_group = None
    held = None if registry_group is None else registry_group.members()
    if (
        registry_group is None
        or not isinstance(held, tuple)
        or frozenset(held) != set(item.members)
    ):
        logger.info(
            "resubmit dropped set %s of %d members: the registry does not confirm it",
            UNCONFIRMED if registry_group is None else group_id,
            len(item.members),
        )
        return None
    return item.model_copy(
        update={"group": EntityGroup(label=registry_group.label, group_id=group_id)}
    )


def _whole_named_groups(
    identity: BaseIdentity, *, posted: Mapping[EntityRoleKey, EntityGroup]
) -> dict[str, NamedGroup]:
    """The whole population of each flow role, by role key, read over the identity's window
    as a first answer reads it (`whole_reading.whole_groups_over_identity`), in one read: on
    a role `posted` includes a whole group on (`EntityGroup.whole_of`), the plain set a first
    answer states for a whole total set (`_posts_plain_whole_set`), or no group on. A role
    posted with any other group gains none. A role that reads none and includes no
    posted group takes the containing total of its side (`whole_totals.containing_reading`:
    DAC1's `DACCountriesTotal`) with its registry group. Empty for an identity whose
    dataset the code index does not elect."""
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
    """Whether `group` is the plain set a first answer states for a role binding exactly a
    whole total set's members (`whole_reading.plain_whole_set`): it posts no dcid, total or
    `group_id`."""
    return (
        group.ref is None
        and group.total is None
        and group.group_id is None
        and plain_whole_set(dcids) is not None
    )


def _bound_total(group: EntityGroup, role: str, role_entities: frozenset[str]) -> str | None:
    """The one party `role` binds when the code index declares it the total
    (`PartyRow.totals`) of the group the posted `group.ref` or `group.group_id` names, or of
    any group when it posts neither, published on `role`'s flow axis (`PartyRow.publishes`), and
    `group` posts that party as its `total` or no total. `None` otherwise, so a subject role,
    which names no flow axis, binds no total."""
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
