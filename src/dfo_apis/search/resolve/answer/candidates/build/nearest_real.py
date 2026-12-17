from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from dfo_apis.search.binding.bind import sole_option_properties
from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.families.shape import ShapeDraft, entities_by_role, is_role_bearing
from dfo_apis.search.families.values.bound_values import RoleClassWalks, elected_role_class_shape
from dfo_apis.search.families.values.measure_election import (
    entity_role_keys,
    served_open_axes,
    shape_query,
    slot_expansions,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
    apply_declaration_version,
    apply_slot_expansions,
)
from dfo_apis.search.models.doors.request import Operation
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import OPTION_COVERAGE_PROBE_FAILED
from dfo_apis.search.models.spec.spec import NearestRealSpec, Relaxation
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_apis.search.resolve.facets.arcs import (
    inapplicable_slots_from_member_facts,
    unresolved_slots_from_member_facts,
)
from dfo_apis.search.resolve.facets.filters import answer_facets
from dfo_apis.search.resolve.grounding.ground import (
    _build_entity,
    _ground_answer,
    _place_confidence,
    build_identity_entities,
    logger,
    membership_unverified_warning,
    requested_window_from_date_request,
    role_scope_defaulted_warnings,
)
from dfo_apis.search.resolve.records.spec.spec_build import (
    NamedGroup,
    answer_identity,
    build_spec,
)
from dfo_apis.search.resolve.records.spec.spec_parts import (
    bind_when_slot,
    build_shape_model,
    build_stat_vars,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.materialise.standard import (
    FacetBatch,
    standard_option_coverage,
    standard_resolve,
)
from dfo_apis.search.retrieval.plans.elected_dataset import elected_datasets
from dfo_apis.search.retrieval.units.unit_refs import unit_currency, unit_prices
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_apis.search.runtime.errors import RoleEntityUnplaced
from dfo_apis.search.scope.state import ScopeState
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.runtime.executor import submit_with_context

if TYPE_CHECKING:
    from dfo_apis.search.families.places.place import ConsultedPresence
    from dfo_apis.search.resolve.answer.reading import ElectionFacts, ReadBinding
    from dfo_apis.search.resolve.places.place_context import PlaceContext, UnsettledPlace
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_apis.search.scope.sources import SourceScope
    from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _RelaxationProbeContext:
    """Request-scoped inputs _suggest_nearest_real's per-binding relaxation
    probe (_relaxed_binding_suggestion) reads on every loop iteration. It is
    immutable after construction and includes every _suggest_nearest_real parameter its probe
    needs except the per-iteration `relaxed` bindings and `relaxation` record,
    which the loop passes alongside this context.
    """

    graph: EngineGraphClient
    sdmx: EngineSdmxClient
    shape_draft: ShapeDraft
    # The original answer's place context and the request's presence read.
    place: PlaceContext
    # The original answer's places before its place sets settled. A relaxation settles
    # them on its read. `None` when the answer's context is all there is to read in.
    unsettled: UnsettledPlace | None
    presence: ConsultedPresence | None
    date_request: DateRequest | None
    deadline: float | None
    coverage: CoverageSnapshot
    query_entity_text_by_dcid: Mapping[str, str] | None
    include_option_coverage: bool
    materialise_graph: GraphReader | None
    role_class_walks: RoleClassWalks | None
    text_recognized_properties: frozenset[str]
    grouped_properties: frozenset[str]
    measure_elected_properties: frozenset[str]
    defaulted_properties: frozenset[str]
    # The groups the request named, kept because a relaxation keeps their entities.
    named_groups: tuple[NamedGroup, ...]
    # The scope facts every relaxation's provider election shares (`reading.ElectionFacts`),
    # over `coverage`, `operations` and `excluded`.
    election_facts: ElectionFacts
    # The part's source scope when it posted source mentions, so a suggestion's identity
    # binds the provenances that serve it as the scope admits them (`spec_build.build_spec`).
    pin_scope: SourceScope | None = None
    # What each relaxation elects its provider reading from (`reading.elect_reading`), and
    # the catalogue its composite is minted under (`reading.decide_read_scope`).
    scope_selection: ScopeState = dataclasses.field(default_factory=ScopeState)
    operations: Sequence[Operation] = ()
    # The member provenances the part's source mentions exclude (`SourceScope.excluded`).
    excluded: frozenset[str] = frozenset()
    request_catalogue: Catalogue | None = None


@dataclasses.dataclass(slots=True, frozen=True)
class SuggestionRead:
    """What a nearest-real suggestion is read over: its read plan, its place context,
    the original answer's context settled on the suggestion's result
    (`PlaceContext.settled`), as a resubmit of the suggestion settles it, and its members'
    facts (`Materialised.member_facts`), which label its preview rows."""

    plan: ReadPlan | None
    place: PlaceContext
    member_facts: Mapping[str, MemberFacts] | None
    # Whether the suggestion is minted as a composite (`reading.decide_read_scope`), whose
    # rows are its components', not the table this read contains.
    composite: bool = False
    # The suggestion's warnings, keyed to its spec_id (`reading.ReadScope.warnings`).
    warnings: tuple[Warning, ...] = ()


def _relaxation_place(
    ctx: _RelaxationProbeContext, shape: ShapeDraft
) -> PlaceContext | UnsettledPlace:
    """The places a relaxed query answered through `shape` is read in. These are the original
    answer's places before its sets settled, set to `shape`, so the relaxation settles them
    on its read. Where a walk turns the shape from role-bearing to subject-only, or the
    reverse, the assignment describes another kind of shape, and the places are the original
    answer's context."""
    unsettled = ctx.unsettled
    if unsettled is None or is_role_bearing(shape) != is_role_bearing(unsettled.shape):
        return ctx.place
    return dataclasses.replace(unsettled, shape=shape)


def _relaxation_places(place: PlaceContext) -> list[str]:
    """The places a relaxed suggestion is probed at in `place`: the context's probe places,
    else its one bound place."""
    if place.probe_dcids:
        return list(place.probe_dcids)
    bound = place.roles.obs_destination_dcid
    return [bound] if bound else []


@dataclasses.dataclass(frozen=True, slots=True)
class _WalkedRelaxation:
    """The shape a relaxed query answers with, and whether its member walk ran and
    settled nothing."""

    shape: ShapeDraft
    unverified: bool
    walked: WalkedMembers | None = None


def _walked_relaxations(
    ctx: _RelaxationProbeContext, relaxations: Sequence[list[SlotBindingDraft]]
) -> list[_WalkedRelaxation | None]:
    """The shape each relaxed query answers with, in order: `ctx.shape_draft` narrowed to the
    family the mint's walk settles for that query (`elected_role_class_shape`), as the
    relaxed query's first answer narrows the query. The answer's shape has the family its
    bindings traversed, which a relaxed binding widens. Every relaxation is walked, side by
    side, so the no-data path waits for one walk however many relaxations there are, and
    the caller then probes them in order. A walk that settles
    nothing leaves the shape's members to answer and marks the relaxation `unverified`, as
    the relaxed query's first answer warns `membership_unverified`. `None` marks a
    relaxation whose identity the mint refuses, or whose walk raised, which yields no
    suggestion. Without `ctx.role_class_walks` every relaxation answers with
    `ctx.shape_draft` and is not marked: the code index decides the relaxed query's members
    exactly when it decides the answer's, since relaxing a binding keeps its slot, so the
    answer's reading of its members, and its warning, stand for the relaxation's."""
    walks = ctx.role_class_walks
    if walks is None or not relaxations:
        return [_WalkedRelaxation(ctx.shape_draft, unverified=False)] * len(relaxations)
    shape = ctx.shape_draft
    role_keys = entity_role_keys(
        ctx.place.roles.resolved_entities, open_axes=ctx.place.roles.open_axes
    )

    def walked(relaxed: list[SlotBindingDraft]) -> _WalkedRelaxation | None:
        try:
            with fail_open_reads(
                "nearest-real relaxation walk", budget_s=settings().nearest_real_budget_s
            ):
                resolution = elected_role_class_shape(
                    shape,
                    shape_query(shape, relaxed, role_keys.bound, open_role_keys=role_keys.open),
                    walks=walks,
                    arcs_graph=ctx.graph,
                    deadline=ctx.deadline,
                )
                return _WalkedRelaxation(
                    resolution.value,
                    unverified=not resolution.authority.settled,
                    walked=resolution.walked,
                )
        except Exception:
            logger.debug("nearest-real relaxation walk failed", exc_info=True)
        return None

    with ThreadPoolExecutor(
        max_workers=len(relaxations), thread_name_prefix="nearest-real-walk"
    ) as pool:
        futures = [submit_with_context(pool, walked, relaxed) for relaxed in relaxations]
        return [future.result() for future in futures]


def _relaxations_presence(
    ctx: _RelaxationProbeContext,
    relaxations: Sequence[tuple[ShapeDraft, Sequence[SlotBindingDraft]] | None],
) -> ConsultedPresence | None:
    """The presence the relaxations of a default-scoped answer are probed over: `ctx.presence`
    topped up, in one presence read (`place.read_default_presence`), with what each relaxation's
    resolve, its shape under its relaxed bindings, reads at its scope and `ctx.presence` lacks
    (`TakerStatVars.covered`). A walk can widen a relaxation's family past the members the request's
    read covered, and a relaxed binding can widen a family's served members. The read consults
    the members each relaxation's resolve serves (`TakerStatVars.served`), whose scopes its
    suggestion's reading takes, and probes the rest. Off a default scope, or with every member
    covered and none it consults unsettled (`ConsultedPresence.lacks`), `ctx.presence` itself. A
    read lost to `degraded_reads.LOST_READ_ERRORS` leaves `ctx.presence`, and a relaxation whose
    members it lacks yields no suggestion. Any other error propagates."""
    from dfo_apis.search.families.places.place import read_default_presence
    from dfo_apis.search.resolve.grounding.state import taker_stat_vars

    presence = ctx.presence
    if presence is None or ctx.place.default_scope is None:
        return presence
    role_keys = entity_role_keys(
        ctx.place.roles.resolved_entities, open_axes=ctx.place.roles.open_axes
    )
    elected = [
        taker_stat_vars(relaxation[0], relaxation[1], role_keys)
        for relaxation in relaxations
        if relaxation is not None
    ]
    deciding = frozenset(sv for each in elected for sv in each.served)
    missing = list(
        dict.fromkeys(
            sv
            for each in elected
            for sv in each.covered
            if presence.lacks(sv, consulted=sv in deciding)
        )
    )
    served = list(
        dict.fromkeys(
            sv for each in elected for sv in each.served if presence.lacks(sv, consulted=True)
        )
    )
    if not missing and not served:
        return presence
    with fail_open_reads("nearest-real presence", budget_s=settings().nearest_real_budget_s):
        return read_default_presence(
            graph=ctx.graph,
            sdmx=ctx.sdmx,
            stat_vars=missing,
            consulted=served,
            known=presence,
            deadline=ctx.deadline,
        )
    return presence


def _relaxed_binding_suggestion(
    ctx: _RelaxationProbeContext,
    shape: ShapeDraft,
    relaxed: list[SlotBindingDraft],
    relaxation: Relaxation,
    walked: WalkedMembers | None = None,
) -> tuple[NearestRealSpec | None, SuggestionRead | None, list[Warning] | None, Warning | None]:
    """Try one relaxed binding over `shape`, the shape its query answers with
    (`_walked_relaxations`), and return `(suggestion, what it is read over,
    ground_warnings, probe_warning)`. `walked` is what the mint states of the members that
    query's walk settled.

    No data, no statistical variables, places over the bound on the places a Spec binds
    (`PlaceSetTooLargeError`), or any exception does not return any suggestion. Ground warnings are None
    until grounding runs. Probe warnings report option-coverage failures, from a probe over
    the suggestion's places. This optional no-data probe fails open and leaves the
    resolved response intact.
    """
    from dfo_apis.search.resolve.answer.reading import (
        ElectedReads,
        decide_read_scope,
        named_entity_data,
        roles_read,
    )
    from dfo_apis.search.resolve.places.place_context import settle_sets, settled_shape, with_where
    from dfo_apis.search.retrieval.materialise.results import Materialised
    from dfo_apis.search.retrieval.materialise.role_resolve import graph_confirm_resolve

    ground_warnings: list[Warning] | None = None
    probe_warning: Warning | None = None

    def read(
        read_at: PlaceContext, facet_batch: FacetBatch | None, read_binding: ReadBinding
    ) -> object:
        """The relaxed query's resolve at `read_at`, the context the provider reading the
        relaxed bindings elect reads in (`reading.ElectedReads`), as the answer's read does:
        a composite reads within its population, binding its totals on the axes the part
        leaves out (`reading.ReadBinding`), where a standard shape resolves as the standard route
        answers it, over the context's entities with those totals and its places or its
        default-scope presence read, and a role-bearing shape confirms against coverage."""
        if is_role_bearing(shape):
            return graph_confirm_resolve(
                shape=shape,
                bindings=relaxed,
                subject_dcids=read_binding.places("destination", _relaxation_places(read_at)),
                origin_dcids=read_binding.places("origin", read_at.roles.origin_dcids),
                graph=ctx.graph,
                sdmx=ctx.sdmx,
                date_request=ctx.date_request,
                deadline=ctx.deadline,
                open_axes=read_at.roles.open_axes,
                coverage_snapshot=ctx.coverage,
                within=read_binding.within,
            )
        return standard_resolve(
            shape=shape,
            bindings=relaxed,
            entities=read_binding.entities(shape, read_at),
            graph=ctx.graph,
            date_request=ctx.date_request,
            place_dcids=read_at.probe_places,
            default_presence=read_at.presence_for(ctx.presence),
            facet_batch=facet_batch,
        )

    reads = ElectedReads(
        shape,
        relaxed,
        date_request=ctx.date_request,
        selection=ctx.scope_selection,
        facts=ctx.election_facts,
        read=read,
    )

    try:
        with fail_open_reads("nearest-real suggestion", budget_s=settings().nearest_real_budget_s):
            bound, mat = settle_sets(_relaxation_place(ctx, shape), reads)
            reading = reads.settled(bound)
            if not isinstance(mat, Materialised):
                return None, None, None, None
            # A flagged-unavailable carrier represents the original binding.
            if not mat.has_data:
                return None, None, None, None
            roles = bound.roles
            if bound.where != ctx.place.where:
                relaxed = with_where(relaxed, bound)
            place = bound.settled(mat)
            shape = settled_shape(shape, mat)

            ground = _ground_answer(
                shape,
                relaxed,
                mat.sv_dcids,
                # The suggestion lists the totals its read bound, as the answer does.
                roles_read(roles.roles, reading),
                ctx.graph,
                mat.read_plan,
                ctx.query_entity_text_by_dcid,
                member_facts=mat.member_facts,
                open_axes=place.roles.open_axes,
            )

            (
                ft_refs,
                role_refs,
                slots,
                slot_key_models,
                sv_refs,
                entity_data,
                source_refs,
                slot_opts,
                _draft_inapplicable_slots,  # unused: draft-kind-derived, see below
                ground_warnings,
                labels,
            ) = ground
            if not sv_refs:
                return None, None, ground_warnings, None

            # Use the probe's resolved facts. Index-backed shape arcs may cover another population.
            inapplicable_slots = inapplicable_slots_from_member_facts(
                slots=slots,
                sv_dcids=mat.sv_dcids,
                member_facts=mat.member_facts or {},
            )
            unresolved_slots = unresolved_slots_from_member_facts(
                slots=slots,
                sv_dcids=mat.sv_dcids,
                member_facts=mat.member_facts or {},
            )

            # Count the admitted population, not only the elected statistical variables. `build_spec`
            # restates it as the family's where it states the mint's family digest.
            shape_model = build_shape_model(
                shape,
                slot_key_models,
                ft_refs,
                member_count=(
                    mat.population.admitted if mat.population is not None else len(sv_refs)
                ),
                members=mat.served_members,
            )
            stat_vars_list = build_stat_vars(
                sv_refs,
                shape.shape_id,
                slots,
                plan=mat.read_plan,
                destination_confirmed=mat.destination_confirmed,
                member_facts=mat.member_facts or {},
            )
            entities_list = [_build_entity(rd, er, etr, role_refs) for rd, er, etr in entity_data]
            # Hash the entities listed, but the totals the read bound, which the relaxed
            # query did not name.
            identity_entities = build_identity_entities(
                named_entity_data(entity_data, reading), role_refs
            )
            slots = bind_when_slot(slots, window=mat.coverage.window)
            slots = apply_slot_expansions(slots, slot_expansions(relaxed))

            available_at_place, confidence = _place_confidence(
                destination_dcid=roles.obs_destination_dcid,
                available_at_place=mat.available_at_place,
                representative_score=shape.representative_score,
                retrieved=shape.retrieved,
            )
            if ctx.include_option_coverage and slot_opts:
                # Keep the leaf dependency direction. Enrichment failure leaves options uncovered.
                #
                # Use the shape's declared roles, matching the primary resolve boundary.
                # An unplaced entity skips optional enrichment rather than the suggestion. The
                # probe reads every place the suggestion is read over, so no one named place
                # decides it.
                _probe_entities: dict[str, list[str]] | None
                _probe_places = _relaxation_places(place)
                try:
                    if is_role_bearing(shape):
                        _probe_entities = entities_by_role(
                            shape=shape,
                            by_axis={"destination": _probe_places, "origin": roles.origin_dcids},
                        )
                    else:
                        _probe_entities = entities_by_role(shape=shape, subject=_probe_places)
                except RoleEntityUnplaced:
                    logger.warning(
                        "option coverage probe skipped for a nearest_real suggestion, "
                        "shape_id=%r: the resolved entity has no role to bind under",
                        shape.shape_id,
                    )
                    _probe_entities = None
                if _probe_entities is not None:
                    try:
                        probe_role_keys = entity_role_keys(
                            _probe_entities, open_axes=place.roles.open_axes
                        )
                        slot_opts = standard_option_coverage(
                            shape=shape,
                            slot_options=slot_opts,
                            entities=_probe_entities,
                            graph=ctx.graph,
                            materialise_graph=ctx.materialise_graph,
                            date_request=ctx.date_request,
                            place_dcids=_probe_places,
                            datasets=elected_datasets(mat.member_facts),
                            query=shape_query(
                                shape,
                                relaxed,
                                probe_role_keys.bound,
                                open_role_keys=probe_role_keys.open,
                            ),
                        )
                    except Exception:
                        logger.warning(
                            "option_coverage probe failed for a nearest_real suggestion, "
                            "shape_id=%r; returning uncovered slot_options",
                            shape.shape_id,
                            exc_info=True,
                        )
                        probe_warning = Warning(
                            code=OPTION_COVERAGE_PROBE_FAILED,
                            severity="warn",
                            message=(
                                "option coverage probe failed for a nearest_real suggestion "
                                f"on shape {shape.shape_id!r}; slot options returned "
                                "without coverage."
                            ),
                        )

            facets = answer_facets(
                mat.read_plan,
                labels,
                bound_axes={},
                request_basis=None,
                unit_request=None,
                currency_of=functools.partial(unit_currency, ctx.graph, deadline=ctx.deadline),
                prices_of=functools.partial(unit_prices, ctx.graph, deadline=ctx.deadline),
                qualifier=shape.meas_qual_dcid,
                member_facts=mat.member_facts,
            )
            open_axis_facts = served_open_axes(
                relaxed,
                mat.sv_dcids,
                mat.member_facts or {},
                value_labels=shape.value_labels or {},
            )
            requested_window = requested_window_from_date_request(ctx.date_request)
            answer = answer_identity(
                shape_model,
                slots,
                stat_vars_list,
                entities_list,
                identity_entities=identity_entities,
                open_roles=mat.open_axes,
                requested_window=requested_window,
                facet_bindings=None,
                facets=facets,
                resolved_sources=source_refs,
                plan=mat.read_plan,
                pin_scope=ctx.pin_scope,
                named_groups=ctx.named_groups,
            )
            scoped = decide_read_scope(
                answer,
                reading,
                selection=ctx.scope_selection,
                operations=ctx.operations,
                excluded=ctx.excluded,
                coverage=ctx.coverage,
                catalogue=ctx.request_catalogue,
            )
            if scoped.decision is None:
                # Rows read within a composite's population belong to no table, so a
                # relaxation whose scope compiles no composite has no label to state them under.
                return None, None, ground_warnings, None
            mint = None if scoped.minted is None else scoped.minted.mint
            spec = build_spec(
                composite=mint,
                answer=answer,
                shape=shape_model,
                slots=slots,
                stat_vars=stat_vars_list,
                entities=entities_list,
                coverage=mat.coverage,
                plan=mat.read_plan,
                # The relaxed query's answer states this headline and these axes.
                headline=mat.headline,
                open_axis_facts=open_axis_facts,
                coverage_index=ctx.coverage.index,
                pin_scope=ctx.pin_scope,
                resolved_sources=source_refs,
                facets=facets,
                slot_options=slot_opts,
                available_at_place=available_at_place,
                confidence=confidence,
                requested_window=requested_window,
                open_roles=mat.open_axes,
                inapplicable_slots=inapplicable_slots,
                unresolved_slots=unresolved_slots,
                text_recognized_properties=ctx.text_recognized_properties,
                grouped_properties=ctx.grouped_properties,
                measure_elected_properties=ctx.measure_elected_properties,
                defaulted_properties=ctx.defaulted_properties,
                named_groups=ctx.named_groups,
                # These counts describe the confirmed half of the same population record.
                stat_vars_member_count=(
                    mat.population.confirmed if mat.population is not None else None
                ),
                stat_vars_member_count_exact=(
                    mat.population.member_count_exact if mat.population is not None else True
                ),
                walked=walked,
            )
            spec = apply_declaration_version(spec, relaxed)
            # A suggestion minted as a composite counts its read's defaulted scope over
            # the composite's parties (`ReadScope.warnings`), and no other suggestion does.
            labels = {entity.ref: entity.label or entity.ref for entity in spec.resolved.entities}
            defaulted = (
                []
                if scoped.minted is None
                else role_scope_defaulted_warnings(
                    mat,
                    boundary_roles=roles.roles,
                    label_of=lambda dcids: [labels.get(dcid, dcid) for dcid in dcids],
                    unnamed_wholes=place.roles.unnamed_wholes,
                )
            )
            own_warnings = scoped.warnings(spec, defaulted)
            return (
                NearestRealSpec(
                    spec_id=spec.spec_id,
                    definition=spec.definition,
                    resolved=spec.resolved,
                    relaxation=relaxation,
                ),
                SuggestionRead(
                    plan=mat.read_plan,
                    place=place,
                    member_facts=mat.member_facts,
                    composite=mint is not None,
                    warnings=own_warnings,
                ),
                ground_warnings,
                probe_warning,
            )
    except Exception:
        # A relaxation that cannot bind its places (`PlaceSetRefusedError`), or whose probe
        # fails otherwise, is not suggested.
        logger.debug("nearest-real suggestion failed", exc_info=True)
    return None, None, ground_warnings, probe_warning


def _suggest_nearest_real(
    *,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    shape_draft: ShapeDraft,
    bindings: list[SlotBindingDraft],
    place: PlaceContext,
    presence: ConsultedPresence | None,
    date_request: DateRequest | None,
    deadline: float | None = None,
    include_option_coverage: bool = False,
    materialise_graph: GraphReader | None = None,
    role_class_walks: RoleClassWalks | None = None,
    query_entity_text_by_dcid: Mapping[str, str] | None = None,
    text_recognized_properties: frozenset[str] = frozenset(),
    grouped_properties: frozenset[str] = frozenset(),
    measure_elected_properties: frozenset[str] = frozenset(),
    defaulted_properties: frozenset[str] = frozenset(),
    named_groups: tuple[NamedGroup, ...] = (),
    n_max: int = 2,
    coverage: CoverageSnapshot,
    unsettled: UnsettledPlace | None = None,
    pin_scope: SourceScope | None = None,
    level: tuple[ShapeDraft, Relaxation] | None = None,
    scope_selection: ScopeState,
    operations: Sequence[Operation],
    excluded: frozenset[str],
    request_catalogue: Catalogue | None,
) -> tuple[
    list[NearestRealSpec], list[Warning], dict[str, SuggestionRead], ConsultedPresence | None
]:
    """Relax one value/set binding at a time and return up to `n_max` confirmed suggestions,
    the warnings, what each suggestion is read over by spec id, and the presence the
    relaxations were probed over (`_relaxations_presence`). Each probe reads its scopes
    through that `ConsultedPresence`, so a countries fallback this request alone took that
    shapes a suggestion keeps the answer out of the response cache.

    Runs synchronously on the no-observations path. Every relaxation first walks its
    members with `role_class_walks`, all in one round, as the relaxed query's first answer
    does (`_walked_relaxations`), and is then probed in query order, in `place`, the
    original answer's place context, until `n_max` suggestions are found. With `unsettled`,
    the original answer's places before its place sets settled, each relaxation settles
    them from its read (`_relaxation_place`). It binds a set's node when the relaxed
    shape has data at that node. A role-bearing shape confirms it against coverage at the
    context's probe places (else its observation destination) and origins; a standard shape resolves it through
    `standard.standard_resolve` over the context's entities and probe places, or `presence`
    on a default scope. The request's presence read covers every recalled member, so the
    relaxed queries read no scope beside the walks. One read after them adds the members
    the walks add (`_relaxations_presence`). A suggestion is what the standard route
    answers: a placeless shape's relaxation is probed over the default scope of the members
    it admits and settled on the statistical variables it serves, as a resubmit of the suggestion is.
    Each suggestion is read over its settled context (`SuggestionRead.place`). A
    suggestion whose walk settled nothing adds `membership_unverified`, as that first answer
    warns it. Each probe uses `deadline`. The walks, the presence read and the suggestions
    run under the nearest-real budget (`nearest_real_budget_s`,
    `degraded_reads.fail_open_reads`), one budget from the start of the caller's scope
    (`phase_place_materialise._nearest_real_for`), and each notes the read it loses
    (`degraded_reads.LOST_READ_ERRORS`) unless that budget ran out first. A walk or a
    suggestion's probe that raises any other error yields no suggestion for its relaxation.
    The presence read swallows only a lost read, which leaves `presence`. Any other error
    propagates and fails the part.
    Option-coverage failures add warnings. Callers fetch observations separately, from each
    suggestion's plan and places.
    A value bound as its slot's sole option (`bind.sole_option_properties`) is not relaxed:
    the request did not name it, and every member of the family asserts it, so the
    relaxed query reads the same members as the answer that had no data.
    `text_recognized_properties`, `grouped_properties`, `measure_elected_properties`, and
    `defaulted_properties` preserve the original query's slot provenance after relaxation, and `named_groups` the
    groups the request named, which a suggestion states for the roles that still bind
    exactly their members. With `pin_scope`, the part's source scope, each
    suggestion's identity binds the provenances that serve it, as the part's answer would.

    Each relaxation elects its provider reading for its relaxed bindings from
    `scope_selection` and `operations` (`reading.elect_reading`) and reads within the
    population the reading binds, as the part's answer does. A suggestion whose scope
    compiles to a composite is minted as it, under `request_catalogue`
    (`reading.decide_read_scope`, `spec_build.build_spec`), with no table preview
    (`SuggestionRead.composite`). Each suggestion includes its reading's warnings keyed
    to its spec_id (`SuggestionRead.warnings`). These are a composite's
    `role_scope_defaulted` count over its parties and the `bilateral_reading_unavailable` of
    a reading the bilateral default could not reach.

    With `level`, a shape and the relaxation that reaches it, the one relaxation probed is
    that shape under the same bindings: the level reading of a shape that divides by a
    denominator (`phase_place_materialise._level_relaxation`).
    """
    from dfo_apis.search.resolve.answer.reading import ElectionFacts

    ctx = _RelaxationProbeContext(
        graph=graph,
        sdmx=sdmx,
        shape_draft=shape_draft if level is None else level[0],
        place=place,
        unsettled=unsettled,
        presence=presence,
        date_request=date_request,
        deadline=deadline,
        coverage=coverage,
        query_entity_text_by_dcid=query_entity_text_by_dcid,
        include_option_coverage=include_option_coverage,
        materialise_graph=materialise_graph,
        role_class_walks=role_class_walks,
        text_recognized_properties=text_recognized_properties,
        grouped_properties=grouped_properties,
        measure_elected_properties=measure_elected_properties,
        defaulted_properties=defaulted_properties,
        named_groups=named_groups,
        election_facts=ElectionFacts(coverage=coverage, operations=operations, excluded=excluded),
        pin_scope=pin_scope,
        scope_selection=scope_selection,
        operations=operations,
        excluded=excluded,
        request_catalogue=request_catalogue,
    )
    suggestions: list[NearestRealSpec] = []
    reads: dict[str, SuggestionRead] = {}
    probe_warnings: list[Warning] = []
    # The shared role map produces the same label warning on every iteration. Include it once.
    _entity_warnings: list[Warning] | None = None

    # Relax `StatVar` constraints only. The suggestion keeps its requested entity.
    relaxations: list[tuple[list[SlotBindingDraft], Relaxation]] = (
        [] if level is None else [(list(bindings), level[1])]
    )
    unnamed = sole_option_properties(bindings)
    for i, binding in enumerate(bindings if level is None else ()):
        if binding.kind not in ("value", "set") or binding.axis in ("where", "when", "source"):
            continue
        if binding.property_dcid in unnamed:
            continue
        relaxed = list(bindings)
        relaxed[i] = SlotBindingDraft(
            axis=binding.axis,
            property_dcid=binding.property_dcid,
            kind="unbound",
            value_dcids=[],
        )
        relaxation = Relaxation(
            axis=binding.axis,
            property_dcid=binding.property_dcid,
            dropped_value_dcids=list(binding.value_dcids),
        )
        relaxations.append((relaxed, relaxation))
    # One round of walks, so the no-data path waits for one walk: there is one relaxation,
    # and so at most one walk, per value or set binding outside where, when and source, at
    # most one per slot key of the shape. The request's presence read covers every recalled
    # member, so no scope is read beside the walks; a walk that settles a family can add
    # members, whose presence one read after the walks adds.
    walked = _walked_relaxations(ctx, [relaxed for relaxed, _relaxation in relaxations])
    ctx = dataclasses.replace(
        ctx,
        presence=_relaxations_presence(
            ctx,
            [
                (walk.shape, relaxed) if walk else None
                for (relaxed, _relaxation), walk in zip(relaxations, walked, strict=True)
            ],
        ),
    )

    unverified = False
    for (relaxed, relaxation), walk in zip(relaxations, walked, strict=True):
        if len(suggestions) >= n_max:
            break
        if walk is None:
            continue
        suggestion, read, ground_warnings, probe_warning = _relaxed_binding_suggestion(
            ctx, walk.shape, relaxed, relaxation, walk.walked
        )
        if _entity_warnings is None and ground_warnings is not None:
            _entity_warnings = ground_warnings
        if probe_warning is not None:
            probe_warnings.append(probe_warning)
        if suggestion is not None and read is not None:
            suggestions.append(suggestion)
            unverified = unverified or walk.unverified
            reads[suggestion.spec_id] = read
            probe_warnings.extend(read.warnings)

    if _entity_warnings:
        probe_warnings.extend(_entity_warnings)
    if unverified:
        probe_warnings.append(membership_unverified_warning())

    return suggestions, probe_warnings, reads, ctx.presence
