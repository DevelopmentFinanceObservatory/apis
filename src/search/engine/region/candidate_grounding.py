"""Ground each admitted candidate into a Spec, in candidate order, with collapse metadata keyed by
`spec_id`.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import NamedTuple, cast

from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import (
    entity_role_keys,
    served_open_axes,
    shape_query,
    slot_expansions,
)
from dfo_apis.search.families.values.measure_families import (
    MeasureFamilyCacheKey,
    MeasurePartition,
    OpenAxisFact,
    observed_measure_family,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    apply_declaration_version,
    apply_slot_expansions,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import MEMBERSHIP_UNVERIFIED
from dfo_apis.search.models.spec.coverage import (
    Coverage,
    Headline,
)
from dfo_apis.search.models.spec.options import (
    SlotOptions,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedFacet,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
)
from dfo_apis.search.models.terms.grammar import (
    ProvenanceRef,
    Shape,
    Slot,
)
from dfo_apis.search.models.terms.identity import (
    IdentityFacetBinding,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.statvar import (
    StatVar,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
)
from dfo_apis.search.render.parts.role_scope_warning import (
    NO_ROLE_NAMES,
    AxisRoleNames,
)
from dfo_apis.search.retrieval.materialise.results import Materialised, MemberPopulation
from dfo_apis.search.retrieval.plans.elected_dataset import elected_datasets
from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
from dfo_apis.search.retrieval.plans.read_plan import plan_probes
from dfo_apis.search.retrieval.units.conversion import bound_prices, with_unit_conversion
from dfo_apis.search.retrieval.units.unit_refs import unit_currency, unit_prices
from dfo_apis.search.runtime.errors import EngineInfraError, raise_if
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.vocabulary.errors import (
    DatasetDisagreementError,
    FacetBindingUnsupportedError,
    FacetNotAvailableError,
    MaterialisationError,
)
from dfo_data_tools.platform.runtime.executor import submit_with_context
from search.engine.envelope import now_ms
from search.engine.region.arcs import (
    inapplicable_slots_from_member_facts,
    unresolved_slots_from_member_facts,
)
from search.engine.region.bound_unit_gate import bound_unit_gate_reason, unit_served
from search.engine.region.candidate_unit_election import (
    CandidateUnitElections,
    _candidate_unit_elections,
    _CandidateUnitElectionMemo,
)
from search.engine.region.candidates import _Candidate
from search.engine.region.convertibility import (
    UnitCoverage,
    convertible_answer,
    elected_unit_refs,
    survivor_declared_roles,
    unit_gate,
)
from search.engine.region.facets import (
    FacetAdmission,
    FilteredAnswer,
    answer_facets,
    asked_as_declared,
    cluster_currency_binding,
    filter_answer,
    held_cluster_filter,
    narrow_by_elected_unit,
    narrow_facets_by_sv_to_filter,
)
from search.engine.region.grounding import (
    _build_entity,
    _ground_answer,
    _place_confidence,
    axis_role_names,
    build_identity_entities,
    carrier_flag_warnings,
    check_breakdown_settled,
    requested_window_from_date_request,
    restate_role_scope_warnings,
)
from search.engine.region.headline_word import (
    providers_with_the_headline,
    stated_headline_phrases,
    unread_headline,
)
from search.engine.region.materialise_step import Departed
from search.engine.region.observations.bulk_scope import BulkScope, bulk_scope_for
from search.engine.region.observations.entities import (
    _flat_obs_entities,
    answer_observation_entities,
    coverage_probe_role_entities,
)
from search.engine.region.observations.party_totals import LeftOutTotals, minted_party_totals
from search.engine.region.option_coverage import (
    RoleServedFilter,
    counted_slot_options,
    measure_served_counter,
    role_axis_facts_for_materialised,
    role_served_filter,
)
from search.engine.region.phase_shared import (
    asks_for_declared_unit,
    candidate_unit,
    candidate_unit_bound,
    code_unit_unservable,
    own_base_year,
    renamed_by_unit,
    withdraw_typed_unit,
)
from search.engine.region.place_roles import request_named_groups
from search.engine.region.reading import (
    composite_as_read,
    decide_read_scope,
    named_entity_data,
    roles_read,
)
from search.engine.region.requirements import answer_terms, coverage_records, record_headline
from search.engine.region.result import FacetAxisFilter, answered_roles
from search.engine.region.scope import (
    build_scope,
    fetch_scope_members,
    scope_axis,
    scope_unsettled,
    stated_scope_members,
)
from search.engine.region.scope_decision import ScopeDecision
from search.engine.region.state import MintedComposite, ResolveState
from search.engine.region.trailing import settle_trailing
from search.engine.spec_build import (
    AnswerIdentity,
    RoleAxisFactInput,
    answer_identity,
    bind_when_slot,
    build_shape_model,
    build_spec,
    build_stat_vars,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _CandidatePrep:
    """Unit elections, filtered answers and scope members for the candidates that survive their unit
    elections, in input order.
    """

    candidates: list[_Candidate]
    obs_entities: list[tuple[dict[str, list[str]], Warning | None]]

    elected_raw: list[Mapping[str, tuple[Mapping[str, FacetSelection], ...]]]
    unit_refusals: list[Mapping[str, MaterialisationError]]
    elected_units: list[Mapping[str, frozenset[str]]]
    facets_in_elected_units: list[dict[str, list[Facet]]] | None
    filtered: list[FilteredAnswer]
    unit_coverage: list[UnitCoverage]
    unit_gate_reasons: list[str | None]
    scope_members: list[list[str] | None]
    scope_labels: dict[str, str]
    scope_types: dict[str, str]
    twin_unit_filters: list[Mapping[str, FacetAxisFilter] | None]
    # The elected candidate whose filtering refused or whose national-currency pin cannot be served,
    # so the part refuses as the definite answer does.
    failed: _Candidate | None = None
    failed_refusal: FacetNotAvailableError | FacetBindingUnsupportedError | None = None


def _twin_unit_filters(
    state: ResolveState, candidates: Sequence[_Candidate]
) -> list[Mapping[str, FacetAxisFilter] | None]:
    """Each candidate's unit filter as a member of a twin cluster with a currency, so a twin serves
    the cluster's currency. None where a unit is bound or pinned, which then decides the facets.
    """
    if (
        state.unit_request is not None
        or state.unit_facet_filter is not None
        or state.code_unit is not None
    ):
        return [None] * len(candidates)
    return [
        held_cluster_filter(cand.mat, state.cluster_currency if _is_elected(state, i) else None)
        for i, cand in enumerate(candidates)
    ]


def _prepare_candidate_context(state: ResolveState, candidates: list[_Candidate]) -> _CandidatePrep:
    """Compute candidate unit elections and scope members once.

    The filter runs before any election, and under a bound unit each conversion then runs over the
    filtered plan. An alternate whose unit election raises `DatasetDisagreementError` is dropped
    with a warning, and the elected shape's propagates.

    Raises:
        EngineInfraError: a request-form unit without graph and SDMX clients.
    """
    _cand_obs_entities = [_candidate_observation_entities(cand) for cand in candidates]
    renamed_as = [renamed_by_unit(state, cand.shape, cand.mat.sv_dcids) for cand in candidates]
    if renamed_as and (first := renamed_as[0]) is not None and all(renamed_as):
        one = {renamed.are for renamed in renamed_as if renamed is not None} == {first.are}
        withdraw_typed_unit(state, first.refusal, shown=first.are if one else None)
    if state.unit_request is not None:
        if state.materialise_graph is None or state.materialise_sdmx is None:
            raise EngineInfraError(
                "materialise graph/sdmx client not initialised; cannot decide "
                "this bound unit request's own convertibility for the "
                "also_plausible candidates fan-out"
            )
        _unit_election_memo: _CandidateUnitElectionMemo = {}
        _coverage_index = state.coverage.index
        candidates = [
            replace(cand, as_declared=asks_for_declared_unit(state, cand.shape))
            for cand in candidates
        ]

        def _elections_of(cand: _Candidate, bindings: Mapping[str, Sequence[str]]):
            if cand.as_declared:
                return CandidateUnitElections(elected={}, refusals={})
            if renamed := renamed_by_unit(state, cand.shape, cand.mat.sv_dcids):
                return CandidateUnitElections(
                    elected={}, refusals=dict.fromkeys(cand.mat.sv_dcids, renamed.refusal)
                )
            unit_request = candidate_unit(state, cand)
            assert unit_request is not None
            assert state.materialise_graph is not None and state.materialise_sdmx is not None
            return _candidate_unit_elections(
                cand.mat.sv_dcids,
                unit_request=unit_request,
                role_bindings=bindings,
                declared_roles=survivor_declared_roles(cand.mat),
                probes=plan_probes(cand.mat.read_plan),
                years=cand.mat.preview_years,
                graph=state.materialise_graph,
                sdmx=state.materialise_sdmx,
                coverage=_coverage_index,
                memo=_unit_election_memo,
                deadline=state.deadline,
                datasets=elected_datasets(cand.mat.member_facts),
            )

        _kept: list[_Candidate] = []
        _kept_obs_entities: list[tuple[dict[str, list[str]], Warning | None]] = []
        _cand_elections = []
        for cand_index, (cand, observed) in enumerate(
            zip(candidates, _cand_obs_entities, strict=True)
        ):
            try:
                _election = _elections_of(cand, observed[0])
                # A candidate that elects nothing was refused, so every row reads the tables.
                own = (
                    None
                    if cand.as_declared
                    else own_base_year(state, cand.mat, _election.elected or None)
                )
                if own is not None:
                    cand = replace(cand, unit=own)
                    _election = _elections_of(cand, observed[0])
            except DatasetDisagreementError:
                if _is_elected(state, cand_index):
                    raise
                # The mint refuses this alternate's identity, so drop it and keep the elected
                # answer.
                logger.warning(
                    "alternate %r dropped: a member's dataset disagrees with the code index",
                    cand.shape.shape_id,
                    exc_info=True,
                )
                continue
            _kept.append(cand)
            _kept_obs_entities.append(observed)
            _cand_elections.append(_election)
        candidates = _kept
        _cand_obs_entities = _kept_obs_entities
        _cand_elected_raw: list[Mapping[str, tuple[Mapping[str, FacetSelection], ...]]] = [
            e.elected for e in _cand_elections
        ]
        _cand_unit_refusals: list[Mapping[str, MaterialisationError]] = [
            e.refusals for e in _cand_elections
        ]
        _cand_elected_units: list[Mapping[str, frozenset[str]]] = [
            elected_unit_refs(e) for e in _cand_elected_raw
        ]
        _cand_facets_in_elected_units: list[dict[str, list[Facet]]] | None = [
            dict(cand.mat.facets_by_sv or {})
            if cand.as_declared
            else narrow_by_elected_unit(cand.mat.facets_by_sv or {}, elected)
            for cand, elected in zip(candidates, _cand_elected_units, strict=True)
        ]
    else:
        _cand_elected_raw: list[Mapping[str, tuple[Mapping[str, FacetSelection], ...]]] = [
            {} for _ in candidates
        ]
        _cand_unit_refusals: list[Mapping[str, MaterialisationError]] = [{} for _ in candidates]
        _cand_elected_units: list[Mapping[str, frozenset[str]]] = [{} for _ in candidates]
        _cand_facets_in_elected_units = None

    _cand_twin_unit_filters = _twin_unit_filters(state, candidates)
    # A `series` code's pin restricts every read to its unit. A candidate it cannot serve is
    # dropped, and the elected one refuses the part.
    _cand_filtered: list[FilteredAnswer] = []
    _unserved: set[int] = set()
    _failed: _Candidate | None = None
    _failed_refusal: FacetNotAvailableError | FacetBindingUnsupportedError | None = None
    for cand_index, (cand, elected, twin_filter) in enumerate(
        zip(candidates, _cand_elected_units, _cand_twin_unit_filters, strict=True)
    ):
        if cand.as_declared:
            _admission = FacetAdmission()
        elif state.unit_request is not None:
            _admission = FacetAdmission(elected_units=elected)
        else:
            _admission = FacetAdmission(axes=twin_filter or state.unit_facet_filter)
        try:
            raise_if(code_unit_unservable(state, cand.mat.read_plan))
            _cand_filtered.append(
                filter_answer(
                    cand.mat,
                    _admission,
                    date_request=cand.date_request,
                    coverage_index=state.coverage.index,
                )
            )
        except (FacetNotAvailableError, FacetBindingUnsupportedError) as exc:
            if _is_elected(state, cand_index):
                _failed, _failed_refusal = cand, exc.with_traceback(None)
            else:
                logger.info(
                    "alternate %r over %r dropped: its unit filtering refused: %s",
                    cand.shape.shape_id,
                    sorted(cand.mat.facets_by_sv or {}),
                    exc,
                )
            _unserved.add(cand_index)
    if _unserved:
        _kept_at = [i for i in range(len(candidates)) if i not in _unserved]
        candidates = [candidates[i] for i in _kept_at]
        _cand_obs_entities = [_cand_obs_entities[i] for i in _kept_at]
        _cand_elected_raw = [_cand_elected_raw[i] for i in _kept_at]
        _cand_unit_refusals = [_cand_unit_refusals[i] for i in _kept_at]
        _cand_elected_units = [_cand_elected_units[i] for i in _kept_at]
        _cand_twin_unit_filters = [_cand_twin_unit_filters[i] for i in _kept_at]
        if _cand_facets_in_elected_units is not None:
            _cand_facets_in_elected_units = [_cand_facets_in_elected_units[i] for i in _kept_at]

    candidates, _cand_filtered = _settled_trailing(state, candidates, _cand_filtered)

    _cand_unit_coverage = [UnitCoverage() for _ in candidates]
    _cand_unit_gate_reasons: list[str | None] = [None for _ in candidates]
    if state.bound_unit_outcome is not None:
        converted = _candidate_conversions(
            state,
            candidates,
            _cand_filtered,
            _cand_elected_raw,
            [entities for entities, _warning in _cand_obs_entities],
        )
        _cand_filtered = [c.answer for c in converted]
        # A conversion that omits rows settles the opt-in again, and each Spec states what its
        # converted answer settled.
        candidates = [
            replace(cand, date_request=c.answer.date_request)
            for cand, c in zip(candidates, converted, strict=True)
        ]
        _cand_unit_coverage = [c.coverage for c in converted]
        _cand_unit_gate_reasons = [c.gate_reason for c in converted]

    _cand_scope_members = [
        stated_scope_members(cand.mat, filtered.plan)
        for cand, filtered in zip(candidates, _cand_filtered, strict=True)
    ]
    _cand_scope_universe = sorted({d for members in _cand_scope_members for d in (members or ())})
    _cand_scope_labels, _cand_scope_types = fetch_scope_members(
        _cand_scope_universe, graph=state.graph
    )

    return _CandidatePrep(
        candidates=candidates,
        obs_entities=_cand_obs_entities,
        elected_raw=_cand_elected_raw,
        unit_refusals=_cand_unit_refusals,
        elected_units=_cand_elected_units,
        facets_in_elected_units=_cand_facets_in_elected_units,
        filtered=_cand_filtered,
        unit_coverage=_cand_unit_coverage,
        unit_gate_reasons=_cand_unit_gate_reasons,
        scope_members=_cand_scope_members,
        scope_labels=_cand_scope_labels,
        scope_types=_cand_scope_types,
        twin_unit_filters=_cand_twin_unit_filters,
        failed=_failed,
        failed_refusal=_failed_refusal,
    )


def _settled_trailing(
    state: ResolveState, candidates: list[_Candidate], filtered: list[FilteredAnswer]
) -> tuple[list[_Candidate], list[FilteredAnswer]]:
    """Each candidate read over the newest years its filtered plan serves under a trailing request,
    so each Spec states its range. An unsettled candidate keeps its answer and the part's date
    request.
    """
    kept: list[_Candidate] = []
    answers: list[FilteredAnswer] = []
    for cand, answer in zip(candidates, filtered, strict=True):
        cand = replace(cand, date_request=answer.date_request)
        settled = settle_trailing(
            cand.mat, answer, date_request=cand.date_request, coverage_index=state.coverage.index
        )
        if settled is None:
            kept.append(cand)
            answers.append(answer)
            continue
        if cand.mat is state.mat_result:
            state.mat_result = settled.mat
        kept.append(
            replace(
                cand,
                mat=settled.mat,
                date_request=settled.date_request,
                stale_departure=settled.departure,
            )
        )
        answers.append(settled.filtered)
    return kept, answers


def _candidate_observation_entities(
    cand: _Candidate,
) -> tuple[dict[str, list[str]], Warning | None]:
    return answer_observation_entities(cand.shape, cand.mat, cand.place)


@dataclass(frozen=True)
class _CandidateConversion:
    """One candidate's answer after its elected conversion, with the bound-unit gate's verdict, None
    when it passes or did not run.
    """

    answer: FilteredAnswer
    coverage: UnitCoverage
    gate_reason: str | None


def _candidate_conversions(
    state: ResolveState,
    candidates: Sequence[_Candidate],
    filtered: Sequence[FilteredAnswer],
    elected: Sequence[Mapping[str, tuple[Mapping[str, FacetSelection], ...]]],
    obs_entities: Sequence[Mapping[str, list[str]]],
) -> list[_CandidateConversion]:
    """Each candidate's conversion, in input order.

    It runs only where the bound-unit filter reads it, so a candidate the filter drops or passes
    unchecked costs no read. Candidates write nothing others read, so several run side by side.
    """

    def convert(index: int) -> _CandidateConversion:
        cand = candidates[index]
        if cand.as_declared or cand.mat.available_at_place is False:
            return _CandidateConversion(filtered[index], UnitCoverage(), None)
        gate = unit_gate(
            cand.mat,
            filtered[index].plan,
            elected[index],
            obs_entities[index],
            graph=state.materialise_graph,
            deadline=state.deadline,
        )
        if gate.reason is not None:
            return _CandidateConversion(filtered[index], UnitCoverage(), gate.reason)
        answer, coverage = convertible_answer(
            cand.mat,
            filtered[index],
            elected[index],
            graph=state.materialise_graph,
            sdmx=state.materialise_sdmx,
            rate_cache=state.rate_cache,
            dated_facets=state.graph,
            deadline=state.deadline,
            date_request=cand.date_request,
            coverage_index=state.coverage.index,
            composite=composite_as_read(
                cand.reading,
                identity_version=state.identity_version,
                unit_request=state.unit_request,
                date_request=cand.date_request,
                coverage=state.coverage,
            ),
        )
        if answer is filtered[index]:
            return _CandidateConversion(answer, coverage, gate.reason)
        served = unit_served(elected[index], cand.mat.sv_dcids)
        return _CandidateConversion(
            answer, coverage, bound_unit_gate_reason(answer.plan, obs_entities[index], served)
        )

    if len(candidates) < 2:
        return [convert(i) for i in range(len(candidates))]
    with ThreadPoolExecutor(
        max_workers=len(candidates), thread_name_prefix="candidate-conversion"
    ) as pool:
        futures = [submit_with_context(pool, convert, i) for i in range(len(candidates))]
        return [future.result() for future in futures]


@dataclass(frozen=True)
class _CandidateGroundwork:
    confirmed_facets: list[Facet]
    coverage: Coverage
    headline: Headline | None
    plan: ReadPlan | None
    shape_model: Shape
    stat_vars: list[StatVar]
    entities: list[Entity]
    identity_entities: list[Entity]
    slots: list[Slot]
    inapplicable_slots: list[str]
    unresolved_slots: list[str]
    source_refs: list[ProvenanceRef]
    facets: dict[str, ResolvedFacet]
    # Menus before counting, which `_finish_candidate` does under the candidate's party-totals cut.
    slot_options_raw: list[SlotOptions]
    member_count: int
    stat_vars_member_count: int | None
    stat_vars_member_count_exact: bool
    entity_warnings: list[Warning]
    probe_entities: dict[str, list[str]]
    # None for a subject-place family.
    served_filter: RoleServedFilter | None
    facets_pinned: bool


def _ground_one_candidate(
    state: ResolveState, cand_index: int, cand: _Candidate, prep: _CandidatePrep
) -> _CandidateGroundwork:
    cand_shape, cand_bindings, cand_mat = cand.shape, cand.bindings, cand.mat
    # Materialised facets are unfiltered. Request-form units narrow per `StatVar`, since a pooled
    # predicate could admit another's facet.
    _twin_unit_filter = prep.twin_unit_filters[cand_index]
    if prep.facets_in_elected_units is not None:
        _cand_facets_by_sv = (
            prep.facets_in_elected_units[cand_index] if cand_mat.facets_by_sv is not None else None
        )
    else:
        _cand_facets_by_sv = narrow_facets_by_sv_to_filter(
            cand_mat.facets_by_sv, _twin_unit_filter or state.unit_facet_filter
        )
    _cand_filtered = prep.filtered[cand_index]
    _cand_coverage = _cand_filtered.coverage
    (
        ft_refs,
        role_refs,
        cand_slots,
        _cand_slot_key_models,
        cand_sv_refs,
        cand_entity_data,
        cand_source_refs,
        cand_slot_options,
        _cand_draft_inapplicable_slots,  # unused: draft-kind-derived, see below
        _cand_ground_warnings,
        cand_labels,
    ) = _ground_answer(
        cand_shape,
        cand_bindings,
        cand_mat.sv_dcids,
        roles_read(cand.place.roles.roles, cand.reading),
        state.graph,
        _cand_filtered.plan,
        state.entity_label_text_by_dcid,
        unit_request=candidate_unit(state, cand),
        member_facts=cand_mat.member_facts,
        open_axes=cand.place.roles.open_axes,
    )
    cand_facets = answer_facets(
        _cand_filtered.plan,
        cand_labels,
        bound_axes=(
            {}
            if cand.as_declared
            else state.bound_facet_axes
            if _twin_unit_filter is None
            else {"unit": "bound"}
        ),
        request_basis=None if cand.as_declared else state.unit_request_basis,
        unit_request=candidate_unit(state, cand),
        currency_of=functools.partial(unit_currency, state.graph, deadline=state.deadline),
        prices_of=functools.partial(unit_prices, state.graph, deadline=state.deadline),
        qualifier=cand_shape.meas_qual_dcid,
        member_facts=cand_mat.member_facts,
    )
    if _twin_unit_filter is not None and (unit := cand_facets.get("unit")) is not None:
        cand_facets["unit"] = unit.model_copy(update={"chosen_by_engine": True})
    if cand.as_declared:
        cand_facets = asked_as_declared(cand_facets)

    # Recomputed from resolved member facts, since index shapes can cover a different population
    # from `shape.sv_arc_facts`.
    cand_inapplicable_slots = (
        inapplicable_slots_from_member_facts(
            slots=cand_slots, sv_dcids=cand_mat.sv_dcids, member_facts=cand_mat.member_facts or {}
        )
        if cand_mat.sv_dcids
        else []
    )
    cand_unresolved_slots = (
        unresolved_slots_from_member_facts(
            slots=cand_slots, sv_dcids=cand_mat.sv_dcids, member_facts=cand_mat.member_facts or {}
        )
        if cand_mat.sv_dcids
        else []
    )

    # Order Specs broadest first by the admitted population, not the grounded representatives.
    cand_member_count = (
        cand_mat.population.admitted
        if cand_mat.population is not None
        else (len(cand_mat.member_facts) if cand_mat.member_facts else 1)
    )
    # `exact` is false where a capped recall sample makes `confirmed` a floor.
    cand_stat_vars_member_count = (
        cand_mat.population.confirmed if cand_mat.population is not None else None
    )
    cand_stat_vars_member_count_exact = (
        cand_mat.population.member_count_exact if cand_mat.population is not None else True
    )
    cand_shape_model = build_shape_model(
        cand_shape,
        _cand_slot_key_models,
        ft_refs,
        member_count=cand_member_count,
        members=cand_mat.served_members,
    )
    cand_stat_vars = build_stat_vars(
        cand_sv_refs,
        cand_shape.shape_id,
        cand_slots,
        plan=_cand_filtered.plan,
        destination_confirmed=cand_mat.destination_confirmed,
        member_facts=cand_mat.member_facts or {},
    )
    cand_entities = [_build_entity(rd, er, etr, role_refs) for rd, er, etr in cand_entity_data]
    # Hash the entities the response presents, except totals the request did not name.
    cand_identity_entities = build_identity_entities(
        named_entity_data(cand_entity_data, cand.reading), role_refs
    )
    cand_slots = bind_when_slot(cand_slots, window=_cand_coverage.window)
    cand_slots = apply_slot_expansions(cand_slots, slot_expansions(cand_bindings))
    facets_pinned = candidate_unit_bound(state, cand) is not None or _twin_unit_filter is not None
    cand_probe_entities = coverage_probe_role_entities(
        cand_shape,
        cand_mat,
        destination_dcids=cand.place.probe_places,
        destination_dcid=cand.place.roles.obs_destination_dcid,
        origin_dcids=cand.place.roles.origin_dcids,
    )
    cand_served_filter = role_served_filter(
        cand_shape,
        cand_probe_entities,
        open_axes=cand.place.roles.open_axes,
        years=cand_mat.preview_years,
        coverage=state.coverage.index,
        facets_pinned=facets_pinned,
        plan=_cand_filtered.plan,
    )

    return _CandidateGroundwork(
        confirmed_facets=[f for facets in (_cand_facets_by_sv or {}).values() for f in facets],
        coverage=_cand_coverage,
        headline=_cand_filtered.headline,
        plan=_cand_filtered.plan,
        shape_model=cand_shape_model,
        stat_vars=cand_stat_vars,
        entities=cand_entities,
        identity_entities=cand_identity_entities,
        slots=cand_slots,
        inapplicable_slots=cand_inapplicable_slots,
        unresolved_slots=cand_unresolved_slots,
        source_refs=cand_source_refs,
        facets=cand_facets,
        slot_options_raw=cand_slot_options,
        member_count=cand_member_count,
        stat_vars_member_count=cand_stat_vars_member_count,
        stat_vars_member_count_exact=cand_stat_vars_member_count_exact,
        entity_warnings=_cand_ground_warnings,
        probe_entities=cand_probe_entities,
        served_filter=cand_served_filter,
        facets_pinned=facets_pinned,
    )


def _ground_each_candidate(
    state: ResolveState, candidates: Sequence[_Candidate], prep: _CandidatePrep
) -> list[_CandidateGroundwork]:
    if len(candidates) < 2:
        return [_ground_one_candidate(state, i, cand, prep) for i, cand in enumerate(candidates)]
    with ThreadPoolExecutor(
        max_workers=len(candidates), thread_name_prefix="candidate-grounding"
    ) as pool:
        futures = [
            submit_with_context(pool, _ground_one_candidate, state, i, cand, prep)
            for i, cand in enumerate(candidates)
        ]
        return [future.result() for future in futures]


@dataclass(frozen=True)
class _GroundedCandidate:
    """One kept candidate's Spec and every fact the collapse and option probes read.

    The collapse rewrites Specs under the same `spec_id`, so it reads only these facts. A composite
    has no probe inputs, as the table's slot options would be stated under its `spec_id`.
    """

    spec: Spec
    candidate: _Candidate
    is_elected: bool
    plan: ReadPlan | None
    served_members: tuple[MemberFacts, ...]
    # Used to compare provenance sets. No answer cites them.
    confirmed_facets: tuple[Facet, ...]
    obs_entities: Mapping[str, list[str]]
    probe_entities: Mapping[str, list[str]]
    probe_slot_options: tuple[SlotOptions, ...] | None
    role_axis_facts: tuple[RoleAxisFactInput, ...]
    measure_partition: MeasurePartition | None
    measure_siblings: tuple[MeasurePartition, ...]
    open_axis_facts: tuple[OpenAxisFact, ...]
    bulk_scope: BulkScope | None
    scope_members: tuple[str, ...] | None
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]]
    unit_refusals: Mapping[str, MaterialisationError]
    unit_coverage: UnitCoverage
    unit_gate_reason: str | None
    decision: ScopeDecision
    minted: MintedComposite | None
    party_totals: LeftOutTotals | None = None

    @property
    def spec_id(self) -> str:
        return self.spec.spec_id

    @property
    def sv_dcids(self) -> list[str]:
        return self.candidate.mat.sv_dcids

    @property
    def population(self) -> MemberPopulation | None:
        return self.candidate.mat.population

    @property
    def answered_roles(self) -> tuple[str, ...]:
        return answered_roles(self.candidate.shape)

    @property
    def served_plans(self) -> tuple[ReadPlan, ...]:
        return (self.plan,) if self.plan is not None else ()

    @property
    def serves_bound_unit(self) -> bool:
        return self.unit_gate_reason is None and self.unit_coverage.refusal is None

    @property
    def probe_inputs(
        self,
    ) -> tuple[ShapeDraft, list[SlotBindingDraft], list[SlotOptions], list[str]] | None:
        if self.probe_slot_options is None:
            return None
        return (
            self.candidate.shape,
            self.candidate.bindings,
            list(self.probe_slot_options),
            _flat_obs_entities(self.probe_entities),
        )


class _CarrierFlags(NamedTuple):
    """What a candidate's reads left unsettled, warned once per response. The elected candidate's
    warned at binding, so its flags are all False.
    """

    role_declaration_unverified: bool
    open_origin_defaulted: bool
    membership_unverified: bool
    role_names: AxisRoleNames = NO_ROLE_NAMES


def _is_elected(state: ResolveState, cand_index: int) -> bool:
    """Only the first candidate, and only while the elected shape has data."""
    return cand_index == 0 and state.elected_has_data


def _carrier_flags(cand: _Candidate, *, elected: bool) -> _CarrierFlags:
    if elected:
        return _CarrierFlags(False, False, False)
    return _CarrierFlags(
        role_declaration_unverified=cand.mat.role_declaration_unverified,
        open_origin_defaulted=cand.mat.open_origin_dcids is not None
        and "origin" not in cand.place.roles.unnamed_wholes,
        membership_unverified=cand.mat.membership_unverified,
        role_names=axis_role_names(cand.mat),
    )


class _CandidateAnswer(NamedTuple):
    """What a candidate's Spec is minted from. `decision` is None where no scope minting the
    composite it was read within could be decided.
    """

    identity: AnswerIdentity
    facet_bindings: dict[str, IdentityFacetBinding] | None
    decision: ScopeDecision | None
    minted: MintedComposite | None

    @property
    def spec_id(self) -> str:
        return self.identity.spec_id if self.minted is None else self.minted.mint.spec_id


def _candidate_identity(
    state: ResolveState,
    cand_index: int,
    cand: _Candidate,
    groundwork: _CandidateGroundwork,
    prep: _CandidatePrep,
) -> tuple[AnswerIdentity, dict[str, IdentityFacetBinding] | None]:
    """The identity and facet bindings, read before the rest of the Spec is assembled, so a
    duplicate is skipped early.
    """
    facet_bindings: dict[str, IdentityFacetBinding] | None = (
        {
            "unit": IdentityFacetValueRequest(
                request=cast(IdentityUnitRequest, candidate_unit(state, cand))
            )
        }
        if candidate_unit_bound(state, cand) is not None
        else (
            {"unit": state.code_unit}
            if state.code_unit is not None
            else (
                {"unit": cluster_currency_binding(groundwork.confirmed_facets)}
                if prep.twin_unit_filters[cand_index] is not None
                else None
            )
        )
    )
    identity = answer_identity(
        groundwork.shape_model,
        groundwork.slots,
        groundwork.stat_vars,
        groundwork.entities,
        identity_version=state.identity_version,
        identity_entities=groundwork.identity_entities,
        open_roles=cand.mat.open_axes,
        requested_window=requested_window_from_date_request(cand.date_request),
        facet_bindings=facet_bindings,
        facets=groundwork.facets,
        resolved_sources=groundwork.source_refs,
        plan=groundwork.plan,
        pin_scope=state.pin_scope,
        named_groups=request_named_groups(state, cand.place.roles),
    )
    return identity, facet_bindings


def _candidate_answer(
    state: ResolveState,
    cand: _Candidate,
    identity: AnswerIdentity,
    facet_bindings: dict[str, IdentityFacetBinding] | None,
) -> _CandidateAnswer:
    """The scope decided for `cand` under the provider reading its read elected, and the composite
    its Spec is minted as.
    """
    scoped = decide_read_scope(
        identity,
        cand.reading,
        identity_version=state.identity_version,
        selection=state.scope_selection,
        operations=state.operations,
        excluded=state.excluded_sources,
        coverage=state.coverage,
        catalogue=state.request_catalogue,
    )
    return _CandidateAnswer(
        identity=identity,
        facet_bindings=facet_bindings,
        decision=scoped.decision,
        minted=scoped.minted,
    )


def _finish_candidate(
    state: ResolveState,
    cand_index: int,
    cand: _Candidate,
    groundwork: _CandidateGroundwork,
    prep: _CandidatePrep,
    measure_family_cache: dict[MeasureFamilyCacheKey, tuple[MeasurePartition, ...]],
    *,
    text_recognized_properties: frozenset[str],
    grouped_properties: frozenset[str],
    measure_elected_properties: frozenset[str],
    defaulted_properties: frozenset[str],
    rivalled: bool,
    answer: _CandidateAnswer,
) -> _GroundedCandidate:
    """Assemble one candidate's Spec, minted as `answer`, and its collapse metadata. `rivalled`
    means a structural or nominated rival is offered beside the elected reading.
    """
    decision, minted = answer.decision, answer.minted
    assert decision is not None, "a candidate with no decided scope is not finished"
    if unread := record_headline(
        state,
        unread_headline(state, cand.shape, answer.identity.identity, decision),
        elected=_is_elected(state, cand_index),
    ):
        cand = replace(cand, uncovered=(*coverage_records(state, cand.uncovered), *unread))
        if _is_elected(state, cand_index):
            state.headline_providers = providers_with_the_headline(
                answer.identity.identity, decision
            )
    if _is_elected(state, cand_index):
        state.headline_phrases = stated_headline_phrases(
            state, cand.shape, answer.identity.identity, decision
        )
    cand_shape, cand_bindings, cand_mat = cand.shape, cand.bindings, cand.mat
    cand_is_elected = _is_elected(state, cand_index)
    cand_has_rival = cand.basis in ("structural", "nominated") or (
        rivalled and (cand_is_elected or cand.basis in ("direction", "breakdown"))
    )
    cand_available_at_place, cand_confidence = _place_confidence(
        destination_dcid=state.destination_dcid,
        available_at_place=cand_mat.available_at_place,
        representative_score=cand_shape.representative_score,
        candidate=True,
        rival=cand_has_rival,
        sole_reading=cand_is_elected and state.status_plan.sole,
        retrieved=cand_shape.retrieved,
    )
    # Slot options stay uncovered here. Coverage is probed after dedupe and no-data filtering.
    cand_scope_member_dcids = prep.scope_members[cand_index]
    cand_scope = (
        build_scope(
            scope_axis(cand_mat),
            cand_scope_member_dcids,
            prep.scope_labels,
            prep.scope_types,
            unsettled=scope_unsettled(cand_mat),
        )
        if cand_scope_member_dcids is not None
        else None
    )
    # A missing `StatVar` entry violates the materialisation contract.
    cand_served_member_facts = cand_mat.member_facts or {}
    cand_served_members = [cand_served_member_facts[dcid] for dcid in cand_mat.sv_dcids]
    cand_role_keys = entity_role_keys(
        cand.place.roles.resolved_entities, open_axes=cand.place.roles.open_axes
    )
    cand_measure_partition, cand_measure_siblings = observed_measure_family(
        cand_shape,
        get_index(),
        get_measure_index().axes,
        shape_query(
            cand_shape,
            cand_bindings,
            cand_role_keys.bound,
            open_role_keys=cand_role_keys.open,
        ),
        cand_served_members,
        cache=measure_family_cache,
    )
    cand_open_axis_facts = served_open_axes(
        cand_bindings,
        cand_mat.sv_dcids,
        cand_served_member_facts,
        value_labels=cand_shape.value_labels or {},
    )
    cand_role_axis_facts = role_axis_facts_for_materialised(
        cand_mat, shape=cand_shape, plan=groundwork.plan
    )
    # Menus are counted under the party-totals cut of the definition the candidate is minted as.
    party_totals = minted_party_totals(answer.identity.identity)
    served_filter = (
        None
        if groundwork.served_filter is None
        else replace(groundwork.served_filter, party_totals=party_totals)
    )
    slot_options = counted_slot_options(
        groundwork.slot_options_raw,
        slots=groundwork.slots,
        shape=cand_shape,
        bindings=cand_bindings,
        plan=groundwork.plan,
        member_facts=cand_served_member_facts,
        served_filter=served_filter,
        facets_pinned=groundwork.facets_pinned,
    ).options
    cand_spec = build_spec(
        identity_version=state.identity_version,
        composite=None if minted is None else minted.mint,
        shape=groundwork.shape_model,
        slots=groundwork.slots,
        stat_vars=groundwork.stat_vars,
        entities=groundwork.entities,
        coverage=groundwork.coverage,
        plan=groundwork.plan,
        pin_scope=state.pin_scope,
        headline=groundwork.headline,
        coverage_index=state.coverage.index,
        coverage_stamp=cand_mat.coverage_stamp,
        scope=cand_scope,
        default_reading=state.default_reading,
        stated_form=state.stated_form,
        resolved_sources=groundwork.source_refs,
        facets=groundwork.facets,
        stat_vars_member_count=groundwork.stat_vars_member_count,
        stat_vars_member_count_exact=groundwork.stat_vars_member_count_exact,
        walked=cand.walked,
        slot_options=slot_options,
        available_at_place=cand_available_at_place,
        confidence=cand_confidence,
        requested_window=requested_window_from_date_request(cand.date_request),
        identity_entities=groundwork.identity_entities,
        open_roles=cand_mat.open_axes,
        inapplicable_slots=groundwork.inapplicable_slots,
        unresolved_slots=groundwork.unresolved_slots,
        measure_partition=cand_measure_partition,
        measure_siblings=cand_measure_siblings,
        open_axis_facts=cand_open_axis_facts,
        role_axis_facts=cand_role_axis_facts,
        facet_bindings=answer.facet_bindings,
        answer=answer.identity,
        text_recognized_properties=(
            text_recognized_properties if cand_bindings is state.bindings else cand.text_recognized
        ),
        grouped_properties=(
            grouped_properties if cand_bindings is state.bindings else cand.grouped
        ),
        query_qualifiers=answer_terms(
            state,
            cand_shape,
            cand_bindings,
            served=bound_prices(answer.facet_bindings),
            uncovered=cand.uncovered,
        ),
        measure_elected_properties=(
            measure_elected_properties if cand_bindings is state.bindings else cand.measure_elected
        ),
        defaulted_properties=(
            defaulted_properties if cand_bindings is state.bindings else cand.defaulted
        ),
        named_groups=request_named_groups(state, cand.place.roles),
        measure_served_rows=measure_served_counter(served_filter),
    )
    check_breakdown_settled(cand_shape, cand.walked, cand_spec)
    cand_spec = apply_declaration_version(cand_spec, cand_bindings)
    cand_spec = with_unit_conversion(
        cand_spec,
        members=cand_served_members,
        plans=(groundwork.plan,) if groundwork.plan is not None else (),
    )
    assert cand_spec.spec_id == answer.spec_id, (cand_spec.spec_id, answer.spec_id)
    coverage = prep.unit_coverage[cand_index]
    unit_refusals = dict(prep.unit_refusals[cand_index])
    if coverage.refusal is not None:
        refused_sv, refusal = coverage.refusal
        unit_refusals[refused_sv] = refusal
    return _GroundedCandidate(
        spec=cand_spec,
        candidate=cand,
        is_elected=cand_is_elected,
        plan=groundwork.plan,
        served_members=tuple(cand_served_members),
        confirmed_facets=tuple(groundwork.confirmed_facets),
        obs_entities=prep.obs_entities[cand_index][0],
        probe_entities=groundwork.probe_entities,
        probe_slot_options=tuple(slot_options) if state.include_option_coverage else None,
        role_axis_facts=tuple(cand_role_axis_facts),
        measure_partition=cand_measure_partition,
        measure_siblings=cand_measure_siblings,
        open_axis_facts=cand_open_axis_facts,
        bulk_scope=bulk_scope_for(cand.place, cand_mat, sdmx=state.sdmx),
        scope_members=_listed_members(cand_spec, cand_scope_member_dcids, minted=minted),
        elected=prep.elected_raw[cand_index],
        unit_refusals=unit_refusals,
        unit_coverage=coverage,
        unit_gate_reason=prep.unit_gate_reasons[cand_index],
        decision=decision,
        minted=minted,
        party_totals=party_totals,
    )


def _listed_members(
    spec: Spec, members: Sequence[str] | None, *, minted: MintedComposite | None
) -> tuple[str, ...] | None:
    if members is None:
        return None
    scope = spec.resolved.scope
    if minted is None or scope is None:
        return tuple(members)
    return tuple(member.ref for member in scope.members)


@dataclass(frozen=True)
class _GroundedCandidates:
    """The kept candidates by `spec_id`, in candidate order.

    `failed` is the elected candidate grounding stops at with no record kept: its filtering refused
    (`failed_refusal`), or its composite scope or dataset family could not be decided, which fail
    closed. `left_out` is whether an alternate with no family was left out.
    """

    entries: Mapping[str, _GroundedCandidate]
    answer_t0: int
    failed: _Candidate | None
    failed_refusal: FacetNotAvailableError | FacetBindingUnsupportedError | None = None
    left_out: bool = False

    def __getitem__(self, spec_id: str) -> _GroundedCandidate:
        return self.entries[spec_id]

    @property
    def specs(self) -> list[Spec]:
        return [entry.spec for entry in self.entries.values()]

    @property
    def elected_spec_id(self) -> str | None:
        return next((spec_id for spec_id, e in self.entries.items() if e.is_elected), None)

    def stale_trailing_departures(self, specs: Iterable[Spec]) -> list[Departed]:
        return [
            departed
            for spec in specs
            if (departed := self[spec.spec_id].candidate.stale_departure) is not None
        ]


def scopes_on_axis(
    candidates: Sequence[Materialised],
    scope_members: Sequence[Sequence[str] | None],
    *,
    axis: EntityRoleKey,
) -> set[frozenset[str]]:
    """The distinct scopes the candidates list on `axis`. A scope on another axis does not count."""
    return {
        frozenset(members)
        for candidate, members in zip(candidates, scope_members, strict=True)
        if members is not None and scope_axis(candidate) == axis
    }


def restate_scope_warning(state: ResolveState, entries: Sequence[_GroundedCandidate]) -> None:
    """Restate the discovered-scope warning for the candidates in `entries`. It states a count only
    when every scope on its axis lists the same members.
    """
    if state.opposite_labels is None or not isinstance(state.mat_result, Materialised):
        return
    axis = scope_axis(state.mat_result)
    on_axis = [
        entry.scope_members
        for entry in entries
        if entry.scope_members is not None and scope_axis(entry.candidate.mat) == axis
    ]
    if not on_axis:
        return
    distinct = scopes_on_axis(
        [entry.candidate.mat for entry in entries],
        [entry.scope_members for entry in entries],
        axis=axis,
    )
    own = next((entry for entry in entries if entry.candidate.mat is state.mat_result), None)
    members = own.scope_members if own is not None and own.scope_members is not None else on_axis[0]
    if own is not None and own.minted is not None and len(distinct) <= 1 and members:
        state.warnings[:] = own.minted.mint.role_scope_warnings(state.warnings, own.spec)
        return
    restate_role_scope_warnings(
        state.warnings,
        state.mat_result,
        members=members,
        boundary_roles=state.place.roles.roles,
        label_of=state.opposite_labels,
        unnamed_wholes=state.place.roles.unnamed_wholes,
        state_count=len(distinct) <= 1,
    )


def ground_candidates(state: ResolveState, candidates: list[_Candidate]) -> _GroundedCandidates:
    """Ground candidates in input order, dedupe Specs by id, and fold alternate warnings.

    A candidate with no composite scope or no dataset family cannot be answered under. An elected
    one stops grounding, since leaving it out would let another reading answer in its place, and an
    alternate is left out. With no data on the elected shape and nothing kept, the last one left out
    stops grounding too, since its data exists and `no_observations` would deny it.
    """
    prep = _prepare_candidate_context(state, candidates)
    candidates = prep.candidates
    answer_t0 = now_ms()
    if prep.failed is not None:
        return _GroundedCandidates(
            entries={},
            answer_t0=answer_t0,
            failed=prep.failed,
            failed_refusal=prep.failed_refusal,
        )
    measure_family_cache: dict[MeasureFamilyCacheKey, tuple[MeasurePartition, ...]] = {}
    text_recognized_properties = state.text_recognized_properties
    grouped_properties = state.grouped_properties
    measure_elected_properties = state.measure_elected_properties
    defaulted_properties = state.defaulted_properties
    rivalled = any(
        alternative.basis in ("structural", "nominated") for alternative in state.status_plan.rivals
    )

    groundworks = _ground_each_candidate(state, candidates, prep)
    entries: dict[str, _GroundedCandidate] = {}
    decided: dict[str, bool] = {}
    grounded: list[bool] = []
    unplaced: _Candidate | None = None
    for cand_index, (cand, groundwork) in enumerate(zip(candidates, groundworks, strict=True)):
        try:
            identity, facet_bindings = _candidate_identity(
                state, cand_index, cand, groundwork, prep
            )
        except FamilyUnplaced as exc:
            logger.warning("candidate %r placed in no dataset family: %s", cand.shape.shape_id, exc)
            if _is_elected(state, cand_index):
                return _GroundedCandidates(entries={}, answer_t0=answer_t0, failed=cand)
            unplaced = cand
            grounded.append(False)
            continue
        # A duplicate follows the candidate it repeats, so it is never the elected one.
        if identity.spec_id in decided:
            grounded.append(decided[identity.spec_id])
            continue
        answer = _candidate_answer(state, cand, identity, facet_bindings)
        if answer.decision is None and _is_elected(state, cand_index):
            return _GroundedCandidates(entries={}, answer_t0=answer_t0, failed=cand)
        decided[identity.spec_id] = answer.decision is not None
        grounded.append(answer.decision is not None)
        if answer.decision is None or answer.spec_id in entries:
            continue
        entry = _finish_candidate(
            state,
            cand_index,
            cand,
            groundwork,
            prep,
            measure_family_cache,
            text_recognized_properties=text_recognized_properties,
            grouped_properties=grouped_properties,
            measure_elected_properties=measure_elected_properties,
            defaulted_properties=defaulted_properties,
            rivalled=rivalled,
            answer=answer,
        )
        entries[entry.spec_id] = entry
        if cand.mat.family_total_absent is not None:
            state.family_total_absent[entry.spec_id] = cand.mat.family_total_absent
    if unplaced is not None and not entries:
        return _GroundedCandidates(entries={}, answer_t0=answer_t0, failed=unplaced)

    restate_scope_warning(state, list(entries.values()))
    _warn_for_candidates(state, prep, groundworks, grounded)
    return _GroundedCandidates(
        entries=entries, answer_t0=answer_t0, failed=None, left_out=unplaced is not None
    )


def _warn_for_candidates(
    state: ResolveState,
    prep: _CandidatePrep,
    groundworks: Sequence[_CandidateGroundwork],
    grounded: Sequence[bool],
) -> None:
    """Add each candidate read's warnings once, over every candidate that survives election and
    grounds, duplicates included, since their reads speak for the answer too.
    """
    state.warnings.extend(
        warning
        for (_entities, warning), kept in zip(prep.obs_entities, grounded, strict=True)
        if kept and warning is not None
    )
    first = next((gw for gw, kept in zip(groundworks, grounded, strict=True) if kept), None)
    if first is not None:
        state.warnings.extend(first.entity_warnings)
    flags = [
        _carrier_flags(cand, elected=_is_elected(state, cand_index))
        for cand_index, (cand, kept) in enumerate(zip(prep.candidates, grounded, strict=True))
        if kept
    ]
    state.warnings.extend(
        carrier_flag_warnings(
            role_declaration_unverified=any(f.role_declaration_unverified for f in flags),
            open_origin_defaulted=any(f.open_origin_defaulted for f in flags),
            role_names=next(
                (f.role_names for f in flags if f.open_origin_defaulted), NO_ROLE_NAMES
            ),
            membership_unverified=any(f.membership_unverified for f in flags)
            and all(warning.code != MEMBERSHIP_UNVERIFIED for warning in state.warnings),
        )
    )
