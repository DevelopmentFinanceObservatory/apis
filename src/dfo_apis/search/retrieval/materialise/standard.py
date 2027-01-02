from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

from dfo_apis.search.families.places.place import ConsultedPresence, is_worldwide_scope
from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.series.member_facts import (
    IndexMemberFacts,
)
from dfo_apis.search.families.series.reading_coverage import observed_years
from dfo_apis.search.families.values.measure_election import (
    entity_role_keys,
)
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.spec.options import SlotOption, SlotOptions
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.retrieval.clients.materialise_bridge import observation_facets_via_materialise
from dfo_apis.search.retrieval.download import pair_extent
from dfo_apis.search.retrieval.materialise.results import Materialised, MemberPopulation
from dfo_apis.search.retrieval.materialise.standard_members import (
    AdmittedStandardMembers,
    ConfirmedMember,
    admit_standard_members,
    answering_members,
    default_scope_short_circuit,
    facet_reads,
    member_places,
    no_entity_disambiguation,
    serving,
    standard_probe_key,
)
from dfo_apis.search.retrieval.plans.coverage import CoverageForm, answer_coverage, scope_members
from dfo_apis.search.retrieval.plans.elected_dataset import (
    NO_DATASETS,
    ElectedDatasets,
    check_elected_datasets,
    elected_datasets,
    published,
)
from dfo_apis.search.retrieval.plans.facet_policy import (
    NO_DECLARED_POLICIES,
    DeclaredPolicies,
    read_declared_policies,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    PairPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanYears,
    has_points,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    asked_years,
    confirming_years,
    in_elected_datasets,
    plan_standard,
    plan_years,
    reads_dates,
    serves_nothing,
    window_gap,
)
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    SourceNotInFamily,
    option_families,
)
from dfo_data_tools.materialise.reads.place_scope import DefaultPlaceScope

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_apis.search.reading.words.dates import DateRequest
    from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
    from dfo_apis.search.retrieval.materialise.results import (
        FamilyTotalAbsent,
        MaterialisedCandidates,
        NoDataDraft,
    )
    from dfo_data_tools.datacommons.graph.wire.facets import Facet
    from dfo_data_tools.materialise.reads.graph import GraphReader


def facets_at_own_places(
    graph: EngineGraphClient,
    places_of: Mapping[str, Sequence[str]],
    *,
    needs_dates: bool,
    settled: Callable[[Mapping[str, dict[str, list[Facet]]]], bool] | None = None,
) -> dict[str, dict[str, list[Facet]]]:
    """Read each `StatVar`'s facets at its places, keeping only those.

    The cheaper of per-place-set and union reads runs, with the same result. `settled` lets the
    caller stop early, leaving unread variables out of the result.
    """
    by_places: dict[tuple[str, ...], list[str]] = {}
    for sv, places in places_of.items():
        if places:
            by_places.setdefault(tuple(places), []).append(sv)
    per_scope = [
        (chunk, places) for places, svs in by_places.items() for chunk in facet_reads(svs, places)
    ]
    union = list(dict.fromkeys(place for places in by_places for place in places))
    read_svs = [sv for sv, places in places_of.items() if places]
    union_reads = [(chunk, tuple(union)) for chunk in facet_reads(read_svs, union)] if union else []
    reads = union_reads if len(union_reads) < len(per_scope) else per_scope
    if settled is not None:
        reads = [
            (group, places)
            for chunk, places in reads
            for group in graph.observation_read_groups(chunk, list(places), needs_dates)
        ]
        if len(reads) > 1:
            alone = ([read_svs[0]], tuple(places_of[read_svs[0]]))
            if reads[0] != alone:
                reads = [alone, *reads]

    facets: dict[str, dict[str, list[Facet]]] = {
        sv: {} for sv, places in places_of.items() if not places
    }
    for chunk, places in reads:
        batch = graph.observation_facets_batch(chunk, list(places), needs_dates=needs_dates)
        for sv in chunk:
            own = set(places_of[sv])
            facets[sv] = {e: f for e, f in batch.get(sv, {}).items() if e in own}
        if settled is not None and settled(facets):
            break
    return {sv: facets[sv] for sv in places_of if sv in facets}


@dataclass
class FacetBatch:
    """The facet reads the resolves of one Spec share, so a later resolve whose places were covered
    makes no request.
    """

    places: tuple[str, ...]
    # Keyed by date need.
    _read: set[tuple[bool, str, str]] = field(default_factory=set)
    _held: dict[tuple[bool, str], dict[str, list[Facet]]] = field(default_factory=dict)

    def facets(
        self, graph: EngineGraphClient, places_of: Mapping[str, Sequence[str]], *, needs_dates: bool
    ) -> dict[str, dict[str, list[Facet]]]:
        unread = {
            sv: tuple(dict.fromkeys((*places, *self.places)))
            for sv, places in places_of.items()
            if any((needs_dates, sv, place) not in self._read for place in places)
        }
        if unread:
            read = facets_at_own_places(graph, unread, needs_dates=needs_dates)
            for sv, places in unread.items():
                self._read.update((needs_dates, sv, place) for place in places)
                self._held.setdefault((needs_dates, sv), {}).update(read[sv])
        facets: dict[str, dict[str, list[Facet]]] = {}
        for sv, places in places_of.items():
            held, own = self._held.get((needs_dates, sv), {}), set(places)
            facets[sv] = {place: found for place, found in held.items() if place in own}
        return facets


class _Probe(NamedTuple):
    # Only the facets each member's elected dataset publishes.
    facets_by_sv: dict[str, dict[str, list[Facet]]]
    # Members with a point in the years read, in probe order.
    confirmed: list[ConfirmedMember]
    outside_years: list[ConfirmedMember]
    # Members with a point in the years the request judges by, all of them unless it trails.
    judged: frozenset[str]
    # Whether `confirmed` counts every member with a point.
    read_all: bool


def _positive_entities(
    by_entity: Mapping[str, list[Facet]], places: Sequence[str], years: PlanYears
) -> set[str]:
    return {entity for entity in places if has_points(by_entity.get(entity, []), years)}


def _probe_and_scan(
    *,
    places_of: Mapping[str, Sequence[str]],
    probe_members: Sequence[str],
    needs_dates: bool,
    graph: EngineGraphClient,
    years: PlanYears,
    judged_years: PlanYears,
    datasets: ElectedDatasets,
    minted: Collection[str],
    elects: Sequence[str] | None = None,
    facet_batch: FacetBatch | None = None,
) -> _Probe:
    """Probe the members at their places, then scan for points in `years`.

    `elects`, the election order of a one-member answer, stops the read once the winner is settled,
    since a large family takes many slow reads. Give it only when no `minted` member has an elected
    dataset: each minted member is checked as the mint checks it, and unread ones are not.
    """

    def settled(read: Mapping[str, dict[str, list[Facet]]]) -> bool:
        assert elects is not None
        for sv in elects:
            if sv not in read:
                return False
            if _positive_entities(
                {entity: published(datasets, sv, facets) for entity, facets in read[sv].items()},
                places_of[sv],
                judged_years,
            ):
                return True
        return True

    own = (
        facets_at_own_places(
            graph,
            places_of,
            needs_dates=needs_dates,
            settled=settled if elects is not None else None,
        )
        if facet_batch is None
        else facet_batch.facets(graph, places_of, needs_dates=needs_dates)
    )
    check_elected_datasets(
        datasets,
        {
            sv: [facet for facets in by_entity.values() for facet in facets]
            for sv, by_entity in own.items()
            if sv in minted
        },
    )
    facets_by_sv_batch = {
        sv: {entity: published(datasets, sv, facets) for entity, facets in by_entity.items()}
        for sv, by_entity in own.items()
    }
    confirmed: list[ConfirmedMember] = []
    outside_years: list[ConfirmedMember] = []
    for sv in probe_members:
        facets_by_entity = facets_by_sv_batch.get(sv, {})
        facets = [f for entity in places_of[sv] for f in facets_by_entity.get(entity, [])]
        positive_entities = _positive_entities(facets_by_entity, places_of[sv], years)
        if positive_entities:
            plural = len(places_of[sv]) > 1
            confirmed.append((sv, facets, positive_entities if plural else None))
        elif any(f.obs_count > 0 for f in facets):
            outside_years.append((sv, facets, None))
    judged = frozenset(
        sv
        for sv, _facets, _entities in confirmed
        if _positive_entities(facets_by_sv_batch.get(sv, {}), places_of[sv], judged_years)
    )
    return _Probe(
        facets_by_sv=facets_by_sv_batch,
        confirmed=confirmed,
        outside_years=outside_years,
        judged=judged,
        read_all=all(sv in own for sv in probe_members),
    )


def _coverage_label(
    answer_places: Sequence[str],
    *,
    place_dcids: list[str] | None,
    default_scope: DefaultPlaceScope | None,
) -> tuple[str, bool]:
    """The coverage label and plural flag. Every place with data spans all levels and types, so it
    is `places`, not `countries`.
    """
    is_plural = len(answer_places) > 1
    worldwide = is_worldwide_scope(
        list(answer_places) if default_scope is not None else place_dcids
    )
    if worldwide:
        return "worldwide", is_plural
    if not is_plural:
        return "sources", is_plural
    every_place = default_scope is not None and default_scope.every_place
    return ("places" if every_place else "countries"), is_plural


def _no_data_at_place(
    *,
    representative_sv: str,
    date_request: DateRequest | None,
    default_scope_probe: bool,
    member_facts: dict[str, MemberFacts],
    population: MemberPopulation,
    family_total_absent: FamilyTotalAbsent | None,
) -> Materialised:
    """The result for a population with no member confirmed at this place, which becomes `no_data`."""

    return Materialised(
        sv_dcids=[representative_sv],
        has_data=False,
        coverage=CoverageBare(has_data=False, window=date_request.window if date_request else None),
        available_at_place=False,
        family_total_absent=family_total_absent,
        scope_member_dcids=[] if default_scope_probe else None,
        member_facts=member_facts,
        population=population,
    )


def _standard_plan(
    svs: Sequence[str],
    *,
    identity_version: IdentityVersion,
    facets_by_sv_batch: Mapping[str, Mapping[str, list[Facet]]],
    places_of: Mapping[str, Sequence[str]],
    member_facts: Mapping[str, MemberFacts],
    declared: DeclaredPolicies,
    years: PlanYears,
    scope: bool,
) -> PairPlan:
    """The read plan of an answer serving `svs`. A scope-defaulted place set previews one facet
    across places.
    """
    plan = plan_standard(
        {
            (sv, entity): facets
            for sv in svs
            for entity in places_of[sv]
            if (facets := facets_by_sv_batch.get(sv, {}).get(entity, []))
        },
        share_latest_year=identity_version == 2,
        members=svs,
        years=years,
        scope=scope,
        places=tuple(dict.fromkeys(entity for sv in svs for entity in places_of[sv])),
        # The request deadline bound to the context bounds the breadth read.
        deadline=None,
        declared=declared,
    )
    narrowed = in_elected_datasets(plan, member_facts)
    assert isinstance(narrowed, PairPlan)
    return narrowed


def no_data_in_years(
    member: ConfirmedMember,
    *,
    dateless_plan: PairPlan,
    date_request: DateRequest | None,
    default_scope_probe: bool,
    member_facts: dict[str, MemberFacts],
    population: MemberPopulation,
    family_total_absent: FamilyTotalAbsent | None,
) -> Materialised:
    """The result for data at the place only outside the years read. Only a range can have that, so
    a latest or every-date read is `_no_data_at_place`.
    """

    sv, facets, _entities = member
    years = asked_years(date_request)
    if years is None:
        return _no_data_at_place(
            representative_sv=sv,
            date_request=date_request,
            default_scope_probe=default_scope_probe,
            member_facts=member_facts,
            population=population,
            family_total_absent=family_total_absent,
        )
    return Materialised(
        sv_dcids=[sv],
        has_data=False,
        coverage=CoverageBare(has_data=False, window=date_request.window if date_request else None),
        facets_by_sv={sv: list(facets)},
        available_at_place=True,
        window_gap=window_gap(dateless_plan, years),
        family_total_absent=family_total_absent,
        scope_member_dcids=[] if default_scope_probe else None,
        member_facts=member_facts,
        population=population,
    )


def newest_year_ahead(
    served: Sequence[str],
    winner: str,
    data_by_sv: Mapping[str, ConfirmedMember],
    *,
    before: int,
) -> int | None:
    """The newest year before `before` that any member ahead of `winner` has, else None.

    Later years are left out, since a floor from one could pass the winner's newest. A member
    without a complete year list counts the latest year it could have before `before`.
    """
    years: list[int] = []
    for sv in served[: served.index(winner)]:
        if sv not in data_by_sv or (held := observed_years(data_by_sv[sv][1])) is None:
            continue
        if held.years is not None:
            years.extend(year for year in held.years if year < before)
        elif held.last is not None and held.last < before:
            years.append(held.last)
        elif held.first is None or held.first < before:
            years.append(before - 1)
    return max(years, default=None)


def _materialise_collected(
    collected: list[ConfirmedMember],
    *,
    identity_version: IdentityVersion,
    passed_over_newest_year: int | None,
    confirmed_facets: Mapping[str, list[Facet]],
    facets_by_sv_batch: dict[str, dict[str, list[Facet]]],
    places_of: Mapping[str, Sequence[str]],
    is_plural: bool,
    coverage_facet_label: str,
    date_request: DateRequest | None,
    default_scope_probe: bool,
    member_facts: dict[str, MemberFacts],
    declared: DeclaredPolicies,
    population: MemberPopulation,
    family_total_absent: FamilyTotalAbsent | None,
) -> Materialised:
    """Build a result from the collected members. A plan serving no point in its years returns
    `no_data_in_years`.
    """

    collected_svs = [sv for sv, _, _ in collected]
    plan = _standard_plan(
        collected_svs,
        identity_version=identity_version,
        facets_by_sv_batch=facets_by_sv_batch,
        places_of=places_of,
        member_facts=member_facts,
        declared=declared,
        years=confirming_years(date_request),
        scope=default_scope_probe and is_plural,
    )
    if serves_nothing(plan):
        return no_data_in_years(
            collected[0],
            dateless_plan=plan.every_date(),
            date_request=date_request,
            default_scope_probe=default_scope_probe,
            member_facts=member_facts,
            population=population,
            family_total_absent=family_total_absent,
        )
    form = CoverageForm(facet_label=coverage_facet_label, counts_places=is_plural, variables=True)
    return Materialised(
        sv_dcids=collected_svs,
        has_data=True,
        coverage=answer_coverage(plan, form),
        coverage_form=form,
        facets_by_sv={sv: facets for sv, facets, _ in collected},
        read_plan=plan,
        passed_over_newest_year=passed_over_newest_year,
        confirmed_facets=confirmed_facets,
        facets_by_entity=(
            {
                e: [f for sv in collected_svs for f in facets_by_sv_batch.get(sv, {}).get(e, [])]
                for e in dict.fromkeys(e for sv in collected_svs for e in places_of[sv])
            }
            if is_plural
            else None
        ),
        scope_member_dcids=scope_members(plan, form) if default_scope_probe else None,
        member_facts=member_facts,
        population=population,
        family_total_absent=family_total_absent,
    )


def standard_resolve(
    *,
    identity_version: IdentityVersion,
    shape: ShapeDraft,
    bindings: list[SlotBindingDraft],
    entities: Mapping[str, list[str]],
    graph: EngineGraphClient,
    date_request: DateRequest | None = None,
    place_dcids: list[str] | None = None,
    default_presence: ConsultedPresence | None = None,
    facet_batch: FacetBatch | None = None,
) -> Materialised | NoDataDraft | MaterialisedCandidates:
    """Resolve a confirmed shape against its subject entities.

    The answer reads the members the datasets mint keeps, so it matches what can be downloaded.
    `default_presence` derives a default place scope for a shape with no subject entity, and a
    countries fallback it takes keeps the answer out of the response cache. A presence read lacking
    a needed member, or a subject entity beside it, raises `AssertionError`. With no place,
    `available_at_place` is None.
    """

    place_dcid = next(iter(entities.get("observationAbout", ())), None)

    admitted = admit_standard_members(
        shape, bindings, entity_role_keys(entities, open_axes=()).bound
    )
    if not isinstance(admitted, AdmittedStandardMembers):
        return admitted
    member_facts = admitted.member_facts
    exact = admitted.exact
    representative_sv = admitted.representative_sv
    # The request deadline bound to the context bounds the read.
    declared = read_declared_policies(graph, member_facts, deadline=None)

    probe_members, multi_collect, family, answering = answering_members(admitted, bindings)
    served, serves_every = serving(family, member_facts)
    if default_presence is not None:
        if place_dcid is not None:
            raise AssertionError(
                f"a default place scope was asked for beside the subject entity {place_dcid!r}"
            )
        place_dcids = list(default_presence.consulted_union(answering).places)

    # Every member served, or tried in election order.
    asked = answering if multi_collect else served
    read_places: set[str] | None = None

    def scoped(result: Materialised) -> Materialised:
        """Settle `result` on the scope of the variables it serves, unsettled when any asked
        member's is, since that member can have a place left unread. A scope naming an unread
        place raises.
        """
        if default_presence is None:
            return result
        scope = default_presence.consulted_union(result.sv_dcids)
        if read_places is not None and (unread := set(scope.places) - read_places):
            raise AssertionError(
                f"the default scope of {result.sv_dcids!r} settles on {sorted(unread)!r}, "
                "which the facet reads did not cover"
            )
        if not default_presence.consulted_union(asked).settled:
            scope = replace(scope, every_place=False, settled=False)
        return replace(result, default_scope=scope)

    scope_check = default_scope_short_circuit(
        place_dcid=place_dcid,
        place_dcids=place_dcids,
        member_facts=member_facts,
        family=admitted.family,
        representative_sv=representative_sv,
        date_request=date_request,
        exact=exact,
    )
    if scope_check.terminal is not None:
        # Such a result serves no `StatVar` and settles on no default scope.
        if not admitted.family.members:
            return scope_check.terminal
        return scoped(scope_check.terminal)

    probe_key = standard_probe_key(list(member_facts), place_dcid, date_request, place_dcids)
    if probe_key is None:
        return no_entity_disambiguation(
            member_facts=member_facts,
            family=admitted.family,
            served=served if serves_every else [representative_sv],
            representative_sv=representative_sv,
            date_request=date_request,
            exact=exact,
        )

    members, probe_entities, needs_dates = probe_key
    kept = set(family.order)
    places_of = member_places(
        [*family.order, *(sv for sv in members if sv not in kept)],
        probe_entities,
        own_scope_members=family.order,
        presence=default_presence if scope_check.active else None,
    )

    years = confirming_years(date_request)
    judged_years = plan_years(date_request.judged if date_request is not None else None)
    if default_presence is not None and scope_check.active:
        read_places = {place for places in places_of.values() for place in places}
    datasets = elected_datasets(member_facts)
    probe = _probe_and_scan(
        places_of=places_of,
        probe_members=probe_members,
        needs_dates=needs_dates,
        graph=graph,
        years=years,
        judged_years=judged_years,
        datasets=datasets,
        minted=family.order,
        # The mint checks every kept member's elected dataset, so such a family is read whole.
        elects=None
        if multi_collect or serves_every or not datasets.keys().isdisjoint(family.order)
        else family.order,
        facet_batch=facet_batch,
    )
    facets_by_sv_batch, confirmed, outside_years = (
        probe.facets_by_sv,
        probe.confirmed,
        probe.outside_years,
    )

    # Members confirmed in the judged years.
    population = MemberPopulation(
        admitted=len(member_facts),
        admitted_dcids=tuple(member_facts),
        confirmed=len(probe.judged),
        exact=exact,
        confirmed_exact=probe.read_all,
    )
    # A window answer, with no member in the judged years, names one with data in other years. Only
    # members the mint keeps are listed.
    judged = probe.judged
    passed_over_newest_year: int | None = None
    if multi_collect:
        collected = [member for member in confirmed if member[0] in kept]
        held = [m for m in (*confirmed, *outside_years) if m[0] in kept and m[0] not in judged]
    else:
        by_sv = {member[0]: member for member in confirmed}
        data_by_sv = {member[0]: member for member in (*outside_years, *confirmed)}
        collected = [by_sv[sv] for sv in served if sv in by_sv]
        held = [data_by_sv[sv] for sv in served if sv in data_by_sv and sv not in judged]
        if not serves_every:
            collected, held = [m for m in collected if m[0] in judged][:1], held[:1]
            # Only a trailing span settles its years, and it alone reads the floor.
            if (
                collected
                and date_request is not None
                and date_request.trailing is not None
                and isinstance(judged_years, TimeWindow)
                and judged_years.start_year is not None
            ):
                passed_over_newest_year = newest_year_ahead(
                    served, collected[0][0], data_by_sv, before=judged_years.start_year
                )
    if not any(member[0] in judged for member in collected):
        collected = []
    named_members = collected or held[:1]
    family_total_absent: FamilyTotalAbsent | None = None
    if family.order and len(named_members) <= 1:
        named = named_members[0][0] if named_members else family.order[0]
        family_total_absent = family.total_absent(
            named, places_of[family.order[0]], years=judged_years
        )
    coverage_facet_label, is_plural = _coverage_label(
        tuple(dict.fromkeys(e for sv, _, _ in named_members for e in places_of[sv])),
        place_dcids=place_dcids,
        default_scope=(
            default_presence.consulted_union([sv for sv, _, _ in named_members])
            if default_presence is not None and scope_check.active
            else None
        ),
    )

    if not collected and held:
        return scoped(
            no_data_in_years(
                held[0],
                dateless_plan=_standard_plan(
                    [sv for sv, _, _ in held],
                    identity_version=identity_version,
                    facets_by_sv_batch=facets_by_sv_batch,
                    places_of=places_of,
                    member_facts=member_facts,
                    declared=declared,
                    years=None,
                    scope=scope_check.active and is_plural,
                ),
                date_request=date_request,
                default_scope_probe=scope_check.active,
                member_facts=member_facts,
                population=population,
                family_total_absent=family_total_absent,
            )
        )
    if not collected:
        return scoped(
            _no_data_at_place(
                representative_sv=family.order[0] if family.order else representative_sv,
                date_request=date_request,
                default_scope_probe=scope_check.active,
                member_facts=member_facts,
                population=population,
                family_total_absent=family_total_absent,
            )
        )

    if not multi_collect and not serves_every:
        asked = served[: served.index(collected[0][0]) + 1]
    return scoped(
        _materialise_collected(
            collected,
            identity_version=identity_version,
            passed_over_newest_year=passed_over_newest_year,
            confirmed_facets={sv: facets for sv, facets, _ in confirmed},
            facets_by_sv_batch=facets_by_sv_batch,
            places_of=places_of,
            is_plural=is_plural,
            coverage_facet_label=coverage_facet_label,
            date_request=date_request,
            default_scope_probe=scope_check.active,
            member_facts=member_facts,
            declared=declared,
            population=population,
            family_total_absent=family_total_absent,
        )
    )


def _option_datasets(
    query: FamilyQuery | None, prop: str, sv_by_option: Mapping[str, Sequence[str] | None]
) -> dict[str, ElectedDatasets]:
    """Each option's elected datasets. An option the code index does not decide is absent."""
    values = [value for value, svs in sv_by_option.items() if svs]
    if query is None or prop not in query.slots or not values:
        return {}
    try:
        families = option_families(get_index(), query, prop, values)
    except SourceNotInFamily:
        return {}
    if families is None:
        return {}
    by_option: dict[str, ElectedDatasets] = {}
    for value, family in families.items():
        svs = set(sv_by_option[value] or ())
        by_option[value] = elected_datasets(
            {
                row.dcid: IndexMemberFacts(row=row, dataset=family.provenance)
                for row in family.rows
                if row.dcid in svs
            }
        )
    return by_option


def standard_option_coverage(
    *,
    identity_version: IdentityVersion,
    shape: ShapeDraft,
    slot_options: list[SlotOptions],
    entities: Mapping[str, list[str]],
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
    date_request: DateRequest | None = None,
    place_dcids: list[str] | None = None,
    datasets: ElectedDatasets = NO_DATASETS,
    pick_members: Mapping[str, Mapping[str, Sequence[str] | None]] | None = None,
    facets_pinned: bool = False,
    query: FamilyQuery | None = None,
) -> list[SlotOptions]:
    """Probe option values across the shape's sibling members, each `StatVar` once.

    `SEARCH_MAX_OPTIONS` limits option values, not probe size. A member counts only its elected
    dataset's facets, so an option reports the table that would serve it. With `pick_members`,
    `served_rows` is an upper bound under `facets_pinned`, and a None entry stays uncounted.
    """

    place_dcid = next(iter(entities.get("observationAbout", ())), None)

    sv_arc_facts = shape.sv_arc_facts or {}
    if not sv_arc_facts or not slot_options:
        return slot_options
    if materialise_graph is None:
        return slot_options

    # Runs before binding, so it uses recalled arcs.
    probe_key = standard_probe_key(list(sv_arc_facts), place_dcid, date_request, place_dcids)
    if probe_key is None:
        return slot_options
    _members, probe_entities, _answer_reads_dates = probe_key
    is_plural = len(probe_entities) > 1

    resolved: dict[int, SlotOptions] = {}
    pending: list[tuple[int, SlotOptions, str, dict[str, list[str] | None]]] = []
    union_svs: set[str] = set()
    for i, so in enumerate(slot_options):
        prop_dcid = so.key.property.ref if so.key.property else None
        if prop_dcid is None:
            resolved[i] = so
            continue

        picks = pick_members.get(prop_dcid) if pick_members is not None else None
        sv_by_option: dict[str, list[str] | None] = {}
        for opt in so.options:
            dcid = opt.value.ref.ref if opt.value.ref else None
            if dcid is None:
                continue
            if pick_members is not None:
                found = picks.get(dcid) if picks is not None else None
                sv_by_option[dcid] = list(found) if found is not None else None
                continue
            sv_by_option[dcid] = [
                sv
                for sv, arcs in sv_arc_facts.items()
                if read_constraints(arcs).get(prop_dcid) == dcid
            ]

        all_svs = {sv for svs in sv_by_option.values() if svs for sv in svs}
        if not all_svs and pick_members is None:
            resolved[i] = so
            continue

        pending.append((i, so, prop_dcid, sv_by_option))
        union_svs.update(all_svs)

    facets_batch: dict[str, dict[str, list[Facet]]] = {}
    declared = NO_DECLARED_POLICIES
    if union_svs:
        facets_batch = observation_facets_via_materialise(
            stat_vars=sorted(union_svs),
            entities=list(probe_entities),
            materialise_graph=materialise_graph,
            needs_dates=reads_dates(
                date_request, probe_entities, share_latest_year=identity_version == 2
            ),
        )
        # The request deadline bound to the context bounds the read.
        declared = read_declared_policies(graph, sorted(union_svs), deadline=None)

    for i, so, prop_dcid, sv_by_option in pending:
        by_option = _option_datasets(query, prop_dcid, sv_by_option)
        new_options: list[SlotOption] = []
        for opt in so.options:
            dcid = opt.value.ref.ref if opt.value.ref else None
            svs = sv_by_option.get(dcid) if dcid else None
            option_datasets = by_option.get(dcid, datasets) if dcid else datasets
            if svs is not None and dcid in by_option:
                svs = [sv for sv in svs if sv in option_datasets]
            if not svs:
                # A pick reading no member serves nothing, and one with unknown members stays
                # uncounted.
                counted = (
                    {"served_rows": 0, "served_rows_exact": True}
                    if svs is not None and pick_members is not None
                    else {}
                )
                new_options.append(opt.model_copy(update={"coverage": None, **counted}))
                continue
            series = {
                (sv, entity): entity_facets
                for sv in svs
                for entity in probe_entities
                if (
                    entity_facets := published(
                        option_datasets, sv, facets_batch.get(sv, {}).get(entity, [])
                    )
                )
            }
            plan = plan_standard(
                series,
                share_latest_year=identity_version == 2,
                members=svs,
                years=confirming_years(date_request),
                places=tuple(probe_entities),
                # The request deadline bound to the context bounds the breadth read.
                deadline=None,
                declared=declared,
            )
            coverage = answer_coverage(
                plan,
                CoverageForm(
                    facet_label="countries" if is_plural else "sources",
                    counts_places=is_plural,
                    variables=True,
                ),
            )
            counted: dict[str, int | bool] = {}
            if pick_members is not None:
                extent = pair_extent(plan, plan.years)
                counted = {
                    "served_rows": extent.rows,
                    "served_rows_exact": extent.exact and not facets_pinned,
                }
            new_options.append(opt.model_copy(update={"coverage": coverage, **counted}))
        resolved[i] = SlotOptions(
            key=so.key,
            options=new_options,
            truncated=so.truncated,
            source=so.source,
        )

    return [resolved[i] for i in range(len(slot_options))]
