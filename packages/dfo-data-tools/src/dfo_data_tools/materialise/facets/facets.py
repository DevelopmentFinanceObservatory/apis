"""Probes and selects materialisation facets.

Role-bearing variables probe the `CoverageIndex`, because `/v2/observation` filters subject entities
and an unbound role covers every entity. A member's probe does not depend on its companions. Axis
failures are raised separately and aggregated by the pipeline.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby
from typing import TYPE_CHECKING

from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.datacommons.sdmx.query import EntityFilter
from dfo_data_tools.indexes.binding.catalogue import (
    current_catalogue,
    recording_un_blocked_places,
)
from dfo_data_tools.indexes.code_index.model.shared import dataset_of
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO
from dfo_data_tools.indexes.source_facts.member_folds import (
    dataset_policies,
    is_projection,
    status_of,
)
from dfo_data_tools.materialise.facets.candidates import (
    AXIS_FIELDS,
    FACET_AXES,
    MAX_COLLECTION_PROBE_PAIRS,
    NO_SUBJECT_PROBE,
    STAT_VAR_REF_PREFIX,
    SUBJECT_ROLE_ONLY,
    VARIABLE_BREADTH,
    BreadthUnread,
    CollectionFacetProbe,
    CoverageAdmission,
    FacetBinding,
    MemberProbe,
    PendingBreadth,
    PlaceAdmission,
    ReadBreadth,
    SeriesCounts,
    UnitRequest,
    VariableBreadth,
    binds_no_place,
    flatten_bound_entities,
    merge_facets,
    merge_facets_by_series,
    nominal_currency,
    probe_at_own_places,
    probe_provenance_refresh,
    read_variable_breadths,
    reads_dates,
    request_scope_key,
    role_bearing_probe,
    role_bearing_probes,
    union_count,
)
from dfo_data_tools.materialise.rates.recipes import NonCurrencyUnitError
from dfo_data_tools.materialise.reads.default_presence import (
    read_default_presence,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.place_scope import (
    AvailabilityReader,
    DefaultPlaceScope,
    DefaultPresence,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    CollectionProbeCeilingExceededError,
    MaterialisationUsageError,
    VariableBreadthUnreadError,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from dfo_data_tools.platform.vocabulary.window import in_window, leading_year

if TYPE_CHECKING:
    # Keep `CoverageIndex` annotation-only. Importing its module adds NumPy to the pure install.
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.run.request import MaterialisationRequest

logger = logging.getLogger(__name__)


def currency_native_matches(candidates: Sequence[Facet], axis: str, currency: str) -> list[Facet]:
    """The `Currency<T>` candidates when any exist, else those in nominal money of `currency`."""
    exact_ref = f"Currency{currency}"
    exact = [c for c in candidates if facet_axis_value(c, axis) == exact_ref]
    if exact:
        return exact
    return [c for c in candidates if nominal_currency(facet_axis_value(c, axis)) == currency]


def series_breadth(
    by_series: Mapping[str, Sequence[Facet]], *, window: RequestedWindow | None
) -> SeriesCounts:
    held_by_series = [
        frozenset(
            f.facet_id
            for f in facets
            if f.facet_id is not None and f.obs_count > 0 and overlaps_window(f, window=window)
        )
        for facets in by_series.values()
    ]
    counts: dict[str, int] = {}
    for held in held_by_series:
        for facet_id in held:
            counts[facet_id] = counts.get(facet_id, 0) + 1
    return SeriesCounts(
        counts=counts,
        union_of=lambda ids: sum(1 for held in held_by_series if not held.isdisjoint(ids)),
    )


def probe_facets(
    *,
    stat_var: str,
    bound_entities: Sequence[str],
    graph: GraphReader,
    availability: AvailabilityReader,
    settle: bool,
    declared_roles: tuple[str, ...] = SUBJECT_ROLE_ONLY,
    role_bindings: Mapping[str, EntityFilter] | None = None,
    coverage: CoverageIndex | None = None,
    window: RequestedWindow | None = None,
    deadline: float | None = None,
    presence: DefaultPresence | None = None,
) -> MemberProbe:
    """Probe candidates for the request's bound entities, shared by all three axes.

    A mint passes `settle=True`, so its default place scope does not depend on how busy the settle
    pool is; Search passes `False` to answer fast. Callers probing several members read one
    `presence` first, so the request waits one window. Missing role inputs raise
    `MaterialisationUsageError`. Only plain DCID bindings contribute: `ContainedIn` gives no
    candidates. Graph and availability errors propagate.
    """
    if declared_roles == SUBJECT_ROLE_ONLY:
        if not bound_entities:
            if role_bindings:
                return NO_SUBJECT_PROBE
            if presence is None or stat_var not in presence.scopes:
                presence = read_default_presence(
                    graph=graph,
                    availability=availability,
                    stat_vars=[stat_var],
                    # A mint's probe rests on this scope. Search's does not, so a slow read takes
                    # the countries.
                    consulted=[stat_var] if settle else (),
                    deadline=deadline,
                    settle=settle,
                )
            scope = presence.scope(stat_var)
            by_entity = (
                graph.variable_facets_batch(
                    stat_var=stat_var,
                    entities=scope.places,
                    needs_dates=reads_dates(window),
                    deadline=deadline,
                )
                if scope.places
                else {}
            )
            return _scoped_probe(by_entity, scope)
        by_entity = graph.variable_facets_batch(
            stat_var=stat_var,
            entities=bound_entities,
            needs_dates=reads_dates(window),
            deadline=deadline,
        )
        breadths = read_variable_breadths([stat_var], places=bound_entities, deadline=deadline)
        return replace(
            subject_probe(by_entity, bound_entities),
            variable_breadth=breadths.get(stat_var.removeprefix(STAT_VAR_REF_PREFIX)),
        )
    if role_bindings is None:
        raise MaterialisationUsageError(
            f"the facet probe for stat_var {stat_var!r} declares roles {declared_roles!r}, "
            "a role-bearing shape whose facet candidates require role_bindings; none was given"
        )
    if coverage is None:
        raise MaterialisationUsageError(
            f"the facet probe for stat_var {stat_var!r} declares roles {declared_roles!r}, "
            "a role-bearing shape whose facet candidates require coverage; none was given"
        )
    return role_bearing_probe(stat_var=stat_var, role_bindings=role_bindings, coverage=coverage)


def _scoped_probe(
    by_entity: Mapping[str, Sequence[Facet]], scope: DefaultPlaceScope
) -> MemberProbe:
    return replace(
        subject_probe(by_entity, scope.places),
        places=scope.places,
        every_place=scope.every_place,
        settled=scope.settled,
    )


def probe_from_candidates(
    candidates: Sequence[Facet],
    *,
    declared_roles: tuple[str, ...],
    bound_entities: Sequence[str],
) -> MemberProbe:
    """A member probe from candidates already read for one request.

    A subject-only request must bind exactly one place, as the candidates cannot say where each
    facet was admitted; otherwise it raises `MaterialisationUsageError`.
    """
    if declared_roles != SUBJECT_ROLE_ONLY:
        return MemberProbe(candidates=tuple(candidates), admission=CoverageAdmission())
    if len(bound_entities) != 1:
        raise MaterialisationUsageError(
            f"precomputed candidates for a subject-only request bind {len(bound_entities)} "
            "places; they can say where each facet was admitted only for one"
        )
    return subject_probe({bound_entities[0]: candidates}, bound_entities)


def subject_probe(
    by_entity: Mapping[str, Sequence[Facet]], bound_entities: Sequence[str]
) -> MemberProbe:
    """A facet without an id never dispatches, so it admits no row."""
    places_by_facet: dict[str, set[str]] = {}
    by_place = {entity: tuple(by_entity.get(entity, ())) for entity in bound_entities}
    for entity, facets in by_place.items():
        for facet in facets:
            if facet.facet_id is not None:
                places_by_facet.setdefault(facet.facet_id, set()).add(entity)
    return MemberProbe(
        candidates=tuple(merge_facets_by_series(by_place, bound_entities)),
        admission=PlaceAdmission(
            places_by_facet={
                facet_id: frozenset(places) for facet_id, places in places_by_facet.items()
            }
        ),
        breadth=lambda window: series_breadth(by_place, window=window),
        by_place=by_place,
    )


def probe_collection_facets(
    requests: Sequence[MaterialisationRequest],
    *,
    graph: GraphReader,
    availability: AvailabilityReader,
    settle: bool,
    coverage: CoverageIndex | None = None,
    deadline: float | None = None,
) -> CollectionFacetProbe:
    """Probe a request group, then fetch distinct provenance dates in one read without a deadline.

    A UN read that fails beside a read of our variables joins `un_unserved` and leaves the UN
    members without candidates.
    """
    with recording_un_blocked_places() as un_record:
        members = probe_collection_candidates(
            requests,
            graph=graph,
            availability=availability,
            settle=settle,
            coverage=coverage,
            deadline=deadline,
        )
    provenance_ids = sorted(
        {
            dataset_of(facet.provenance_id)
            for member in members
            for facet in member.candidates
            if facet.provenance_id is not None
        }
    )
    provenance_refresh = probe_provenance_refresh(provenance_ids, graph=graph)
    return CollectionFacetProbe(
        members=members,
        provenance_refresh=provenance_refresh,
        un_unserved=un_record.snapshot(),
    )


def probe_collection_candidates(
    requests: Sequence[MaterialisationRequest],
    *,
    graph: GraphReader,
    availability: AvailabilityReader,
    settle: bool,
    coverage: CoverageIndex | None = None,
    deadline: float | None = None,
) -> tuple[MemberProbe, ...]:
    """One member probe per request, in input order.

    Members with the same roles and entity scope share a probe, and each member gets the scope,
    candidates, rows and `content_version` it gets alone. Role-bearing groups require `coverage` or
    raise `MaterialisationUsageError`. Totals above `MAX_COLLECTION_PROBE_PAIRS` raise
    `CollectionProbeCeilingExceededError`, and no scope shrinks to fit. Graph errors fail the probe
    at the first failing group.
    """
    if not requests:
        return ()

    member_specs: list[tuple[str, tuple[str, ...]]] = []
    groups: dict[tuple[object, ...], list[int]] = {}
    for index, request in enumerate(requests):
        bare_stat_var = request.stat_var.removeprefix(STAT_VAR_REF_PREFIX)
        member_specs.append((bare_stat_var, flatten_bound_entities(request.role_bindings)))
        groups.setdefault(request_scope_key(request), []).append(index)

    if coverage is None and any(
        requests[indices[0]].declared_roles != SUBJECT_ROLE_ONLY for indices in groups.values()
    ):
        raise MaterialisationUsageError(
            "the group facet probe got a role-bearing entity-scope group whose facet "
            "candidates require a coverage index; none was given"
        )

    scopes: dict[str, DefaultPlaceScope] = {}
    group_plans: list[tuple[list[int], list[str], list[str]]] = []
    total_pairs = 0
    for indices in groups.values():
        first = requests[indices[0]]
        group_stat_vars = list(dict.fromkeys(member_specs[index][0] for index in indices))
        group_entities = list(
            dict.fromkeys(dcid for index in indices for dcid in member_specs[index][1])
        )
        # Coverage filtering does not scale with entity count, so the cap bounds graph batches only.
        if binds_no_place(first.role_bindings, first.declared_roles):
            presence = read_default_presence(
                graph=graph,
                availability=availability,
                stat_vars=group_stat_vars,
                # A mint's probe rests on each member's scope. Otherwise the per-request cap
                # applies, so a large family does not reserve a settle thread and GET slot per
                # member.
                consulted=group_stat_vars if settle else (),
                deadline=deadline,
                settle=settle,
            )
            scopes = {stat_var: presence.scope(stat_var) for stat_var in group_stat_vars}
            total_pairs += sum(len(scope.places) for scope in scopes.values())
        elif first.declared_roles == SUBJECT_ROLE_ONLY:
            total_pairs += len(group_stat_vars) * len(group_entities)
        group_plans.append((indices, group_stat_vars, group_entities))

    if total_pairs > MAX_COLLECTION_PROBE_PAIRS:
        raise CollectionProbeCeilingExceededError(
            f"the request's entity-scope groups would probe {total_pairs} "
            f"stat_var/entity pairs, over the cap of {MAX_COLLECTION_PROBE_PAIRS}; a member "
            "that binds no place counts every place where it holds data, so name the places "
            "to cover or request fewer members"
        )

    members_by_index: list[MemberProbe] = [
        NO_SUBJECT_PROBE
        if request.declared_roles == SUBJECT_ROLE_ONLY
        else MemberProbe(candidates=(), admission=CoverageAdmission())
        for request in requests
    ]
    for indices, group_stat_vars, group_entities in group_plans:
        first = requests[indices[0]]
        needs_dates = any(reads_dates(requests[index].window) for index in indices)
        if binds_no_place(first.role_bindings, first.declared_roles):
            at_own_places = probe_at_own_places(
                scopes, graph=graph, needs_dates=needs_dates, deadline=deadline
            )
            for index in indices:
                bare_stat_var = member_specs[index][0]
                members_by_index[index] = _scoped_probe(
                    at_own_places.get(bare_stat_var, {}), scopes[bare_stat_var]
                )
            continue
        if first.declared_roles == SUBJECT_ROLE_ONLY:
            if not group_entities:
                continue
            by_stat_var = graph.observation_facets_batch_many(
                stat_vars=group_stat_vars,
                entities=group_entities,
                needs_dates=needs_dates,
                deadline=deadline,
            )
            breadths = read_variable_breadths(
                group_stat_vars, places=group_entities, deadline=deadline
            )
            for index in indices:
                bare_stat_var, bound_entities = member_specs[index]
                members_by_index[index] = replace(
                    subject_probe(by_stat_var.get(bare_stat_var, {}), bound_entities),
                    variable_breadth=breadths.get(bare_stat_var),
                )
            continue
        # The earlier group check guarantees `coverage` is present.
        assert coverage is not None
        resolved = role_bearing_probes(
            stat_vars=group_stat_vars, role_bindings=first.role_bindings, coverage=coverage
        )
        for index in indices:
            members_by_index[index] = resolved[member_specs[index][0]]

    return tuple(members_by_index)


def _withheld_projection(candidate: Facet, *, window: RequestedWindow | None) -> bool:
    return (
        window is not None
        and "projected" not in window.include
        and is_projection(candidate.provenance_id, candidate.measurement_method)
    )


def overlaps_window(candidate: Facet, *, window: RequestedWindow | None) -> bool:
    """Whether a read of `window` can serve a point of the candidate.

    A projection the window does not opt in to has none. Incomplete dates are judged by the span.
    """
    if _withheld_projection(candidate, window=window):
        return False
    if window is None or window.kind != "range":
        return True
    if candidate.dates and candidate.dates_complete:
        return any(in_window(date, window) for date in candidate.dates)
    return spans_window(candidate, window=window)


def spans_window(candidate: Facet, *, window: RequestedWindow | None) -> bool:
    """Only a `range` window can exclude a candidate, and an unknown date bound never does."""
    if window is None or window.kind != "range":
        return True
    earliest = leading_year(candidate.earliest_date)
    latest = leading_year(candidate.latest_date)
    if window.start_year is not None and latest is not None and latest < window.start_year:
        return False
    return not (window.end_year is not None and earliest is not None and earliest > window.end_year)


def years_in_window(candidate: Facet, *, window: RequestedWindow | None) -> int:
    """The window years the candidate's span covers, gaps included.

    It reads the span alone, which every kind of candidate has, so Search and a mint rank alike.
    Zero for a span that misses the window and for `all`, `latest` and `None`.
    """
    if window is None or window.kind != "range" or not spans_window(candidate, window=window):
        return 0
    starts = [
        y for y in (leading_year(candidate.earliest_date), window.start_year) if y is not None
    ]
    ends = [y for y in (leading_year(candidate.latest_date), window.end_year) if y is not None]
    if not starts and not ends:
        return 1
    start = max(starts) if starts else min(ends)
    end = min(ends) if ends else max(starts)
    return max(end - start + 1, 1)


def narrow_to_window(candidates: Sequence[Facet], *, window: RequestedWindow | None) -> list[Facet]:
    """Keeps all candidates when none has a point in `window`."""
    overlapping = [c for c in candidates if overlaps_window(c, window=window)]
    return overlapping or list(candidates)


def fallback_pool(
    candidates: Sequence[Facet],
    declared: Mapping[str, str | None],
    *,
    window: RequestedWindow | None,
) -> list[Facet]:
    """Candidates with every declared default, then narrowed to `window`.

    The default is applied first, so the window never moves an axis off a declared default. When no
    candidate has them all, the pool stays whole and the caller's joint-coherence check refuses.
    """
    consistent = [
        c for c in candidates if all(facet_axis_value(c, a) == ref for a, ref in declared.items())
    ]
    return narrow_to_window(consistent or list(candidates), window=window)


def declared_default_policies(
    bindings: Mapping[str, FacetBinding], *, graph: GraphReader, stat_var: str
) -> dict[str, FacetDefaultPolicy | None]:
    """Bound axes are absent. A member provenance default is read as its dataset."""
    return dataset_policies(
        {
            axis: graph.default_facet_policy(stat_var=stat_var, axis=axis)
            for axis in FACET_AXES
            if bindings.get(axis, FacetBinding(state="unbound")).state != "bound"
        }
    )


def rank_candidates(
    candidates: Sequence[Facet],
    *,
    window: RequestedWindow | None,
    precedence: frozenset[str] = frozenset(),
    breadth: Mapping[str, int] | None = None,
    variable_breadth: VariableBreadth = None,
    national_currency: bool = False,
) -> tuple[Facet, ...]:
    """Rank candidates into a deterministic total order.

    `breadth` counts the observation groups each facet covers in `window` and leads the years.
    `variable_breadth`, set for a one-place probe, breaks a tie before the unit's name, and a
    `PendingBreadth` is read only when it would decide the top's axes. Under `national_currency` a
    candidate counts every facet of its provenance, method and cadence, one currency per place.
    `window` is required so that every ranking site states whether a year range applies.
    """
    groups = ranking_groups(
        candidates, window=window, breadth=breadth, national_currency=national_currency
    )
    return ranked_facets(
        rank_groups(
            groups,
            window=window,
            precedence=precedence,
            breadth=breadth,
            variable_breadth=variable_breadth,
            national_currency=national_currency,
        )
    )


def rank_groups(
    groups: Sequence[_RankingGroup],
    *,
    window: RequestedWindow | None,
    precedence: frozenset[str],
    breadth: Mapping[str, int] | None,
    variable_breadth: VariableBreadth,
    national_currency: bool,
) -> list[_RankingGroup]:
    """Reads `variable_breadth` only when it decides a tie."""
    breadth = joined_counts(groups, breadth)
    rank = partial(_ranked, groups, window=window, precedence=precedence, breadth=breadth)
    if not isinstance(variable_breadth, PendingBreadth | BreadthUnread):
        return rank(joined_counts(groups, variable_breadth))
    ranked = rank(None)
    decided = _axes_breadth_decides(
        ranked,
        window=window,
        precedence=precedence,
        breadth=breadth,
        national_currency=national_currency,
    )
    if decided:
        read = read_breadth(variable_breadth)
        if isinstance(read, Mapping):
            return rank(joined_counts(groups, read))
        act_on_unread(read, decided)
    return ranked


@dataclass(frozen=True)
class _RankingGroup:
    """A facet (`lead`), the estimated facets continuing its selection (`continuing`), their merge
    (`joined`), and the facet ids counted together (`counted`).
    """

    lead: Facet
    continuing: tuple[Facet, ...]
    joined: Facet
    counted: frozenset[str]


type _SelectionKey = tuple[str | None, str | None, str | None, Cadence | None]


def _selection_key(
    facet: Facet, *, cadence_of: Mapping[str, Cadence], national_currency: bool
) -> _SelectionKey:
    """Under a national-currency binding the unit is each place's currency, so it leaves the key."""
    return (
        facet_axis_value(facet, "provenance"),
        facet.measurement_method,
        None if national_currency else facet.unit,
        cadence_of.get(facet.facet_id or ""),
    )


def ranking_groups(
    candidates: Sequence[Facet],
    *,
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None = None,
    national_currency: bool = False,
) -> list[_RankingGroup]:
    """The candidates the ranking compares, formed alike in any order.

    A facet of a selection ranks together with the estimated facets that a dispatch would continue
    it with, and those never rank alone. One that continues several selections joins each.
    """
    (cadence_of,) = cadences_by_member([candidates])
    key = partial(_selection_key, cadence_of=cadence_of, national_currency=national_currency)
    selections: dict[_SelectionKey, list[Facet]] = {}
    for candidate in candidates:
        if candidate.facet_id is not None:
            selections.setdefault(key(candidate), []).append(candidate)
    continuing: dict[_SelectionKey, tuple[Facet, ...]] = {}
    joined_to: set[int] = set()
    if window is not None and window.kind == "range" and window.end_year is not None:
        for selection_key, members in selections.items():
            if not any(overlaps_window(c, window=window) for c in members):
                continue
            serves = partial(at_cadence, cadence=selection_key[-1], cadence_of=cadence_of)
            rest = continuation(members, candidates, window=window, serves=serves, breadth=breadth)
            continuing[selection_key] = rest
            joined_to.update(id(c) for c in rest)
    groups: list[_RankingGroup] = []
    for candidate in candidates:
        if id(candidate) in joined_to:
            continue
        selection_key = key(candidate)
        rest = (
            continuing.get(selection_key, ())
            if candidate.facet_id is not None and overlaps_window(candidate, window=window)
            else ()
        )
        own = selections.get(selection_key, []) if national_currency else [candidate]
        groups.append(
            _RankingGroup(
                lead=candidate,
                continuing=rest,
                joined=merge_facets([candidate, *rest]) if rest else candidate,
                counted=frozenset(f.facet_id for f in (*own, *rest) if f.facet_id is not None),
            )
        )
    return groups


def joined_counts(
    groups: Sequence[_RankingGroup], counts: Mapping[str, int] | None
) -> Mapping[str, int] | None:
    """Each candidate's lead counts the union over its counted facets, since it serves each of them."""
    if counts is None or not any(len(group.counted) > 1 for group in groups):
        return counts
    joined = dict(counts)
    for group in groups:
        if len(group.counted) > 1 and group.lead.facet_id is not None:
            joined[group.lead.facet_id] = union_count(counts, group.counted)
    return joined


def ranked_facets(ranked: Sequence[_RankingGroup]) -> tuple[Facet, ...]:
    """Each facet once, as the leads of one selection share its continuation."""
    seen: set[int] = set()
    facets: list[Facet] = []
    for group in ranked:
        for facet in (group.lead, *group.continuing):
            if id(facet) not in seen:
                seen.add(id(facet))
                facets.append(facet)
    return tuple(facets)


def _ranked(
    groups: Sequence[_RankingGroup],
    variable_breadth: Mapping[str, int] | None,
    *,
    window: RequestedWindow | None,
    precedence: frozenset[str],
    breadth: Mapping[str, int] | None,
) -> list[_RankingGroup]:
    ranked = list(groups)
    ranked.sort(key=lambda g: _none_last(g.joined.facet_id))
    ranked.sort(key=lambda g: _none_last(g.joined.unit))
    ranked.sort(key=lambda g: _none_last(g.joined.measurement_method))
    ranked.sort(key=lambda g: _none_last(g.joined.provenance_id))
    ranked.sort(key=lambda g: _estimated_last(g.joined))
    if variable_breadth is not None:
        ranked.sort(key=lambda g: variable_breadth.get(g.joined.facet_id or "", 0), reverse=True)
    # Most recent first with `None` last: `""` sorts lowest, so the reversed sort puts it last.
    ranked.sort(key=lambda g: g.joined.latest_date or "", reverse=True)
    ranked.sort(key=lambda g: g.joined.obs_count, reverse=True)
    ranked.sort(key=lambda g: years_in_window(g.joined, window=window), reverse=True)
    if breadth is not None:
        ranked.sort(key=lambda g: breadth.get(g.joined.facet_id or "", 0), reverse=True)
    ranked.sort(key=lambda g: g.joined.provenance_id not in precedence)
    ranked.sort(key=lambda g: not overlaps_window(g.joined, window=window))
    return ranked


def _estimated_last(facet: Facet) -> bool:
    return status_of(facet.measurement_method, facet.provenance_id) in ("estimated", "provisional")


def read_breadth(variable_breadth: PendingBreadth | BreadthUnread) -> ReadBreadth:
    if isinstance(variable_breadth, PendingBreadth):
        return variable_breadth.resolve()
    return variable_breadth


def leading_keys(
    facet: Facet,
    *,
    window: RequestedWindow | None,
    precedence: frozenset[str],
    breadth: Mapping[str, int] | None,
) -> tuple[object, ...]:
    """Facets with equal keys tie and sit together in the ranking."""
    return (
        overlaps_window(facet, window=window),
        facet.provenance_id in precedence,
        breadth.get(facet.facet_id or "", 0) if breadth is not None else 0,
        years_in_window(facet, window=window),
        facet.obs_count,
        facet.latest_date or "",
    )


def _axes_breadth_decides(
    ranked: Sequence[_RankingGroup],
    *,
    window: RequestedWindow | None,
    precedence: frozenset[str],
    breadth: Mapping[str, int] | None,
    national_currency: bool,
) -> list[str]:
    """Tied leading candidates that differ on an axis taken from the top facet, else empty.

    Under a national-currency binding the unit does not count. Cadence is decided separately.
    """
    if not ranked:
        return []

    def key(c: Facet) -> tuple[object, ...]:
        return leading_keys(c, window=window, precedence=precedence, breadth=breadth)

    joined = [group.joined for group in ranked]
    lead = key(joined[0])
    tied = [c for c in joined if key(c) == lead]
    axes = {
        (
            facet_axis_value(c, "provenance"),
            c.measurement_method,
            None if national_currency else c.unit,
        )
        for c in tied
    }
    return [c.facet_id or "" for c in tied] if len(axes) > 1 else []


def act_on_unread(variable_breadth: BreadthUnread, decided_by_breadth: Sequence[str]) -> None:
    """Acts only when the unread breadth would have decided the tie."""
    if not decided_by_breadth:
        return
    if variable_breadth is not BreadthUnread.FALLBACK:
        raise VariableBreadthUnreadError(
            decided_by_breadth, transient=variable_breadth is BreadthUnread.UNREAD
        )
    binding = VARIABLE_BREADTH.get()
    if binding is not None and binding.on_fallback is not None:
        binding.on_fallback()


@dataclass(frozen=True)
class RankedPool:
    pool: tuple[Facet, ...]
    precedence: frozenset[str]
    ranked: tuple[Facet, ...]
    groups: tuple[_RankingGroup, ...]


def continuation(
    served: Sequence[Facet],
    candidates: Sequence[Facet],
    *,
    window: RequestedWindow | None,
    serves: Callable[[str], bool],
    breadth: Mapping[str, int] | None = None,
) -> tuple[Facet, ...]:
    """Estimated facets that continue the `served` observation groups past their last years.

    Only a range window with an end year is continued. Served values win in overlapping periods, and
    an estimated or projected group is treated by its method. The ranking joins candidates to the
    same facets, so it counts only what a dispatch serves.
    """
    if not served:
        return ()
    head = served[0]
    ends = [y for f in served if (y := leading_year(f.earliest_series_end)) is not None]
    if not ends:
        return ()
    continuing = continuing_candidates(
        candidates,
        provenance=facet_axis_value(head, "provenance"),
        method=head.measurement_method,
        units={f.unit for f in served},
        after=min(ends),
        window=window,
        serves=serves,
    )
    if not continuing:
        return ()
    method = rank_candidates(continuing, window=window, breadth=breadth)[0].measurement_method
    return tuple(c for c in continuing if c.measurement_method == method)


def continues_series(
    candidate: Facet,
    *,
    provenance: str | None,
    units: set[str | None],
    after: int | None,
    serves: Callable[[str], bool],
) -> bool:
    """Reads facet metadata alone, so it costs no observation read. `after=None` sets no lower
    bound.
    """
    return (
        facet_axis_value(candidate, "provenance") == provenance
        and candidate.unit in units
        and status_of(candidate.measurement_method, candidate.provenance_id) == "estimated"
        and (after is None or (leading_year(candidate.latest_date) or 0) > after)
        and candidate.facet_id is not None
        and serves(candidate.facet_id)
    )


def continuing_candidates(
    candidates: Sequence[Facet],
    *,
    provenance: str | None,
    method: str | None,
    units: set[str | None],
    after: int | None,
    window: RequestedWindow | None,
    serves: Callable[[str], bool],
) -> list[Facet]:
    """A projection continues only a window that opts in to it."""
    if window is None or window.kind != "range" or window.end_year is None:
        return []
    if status_of(method, provenance) == "estimated":
        return []
    if after is not None and after >= window.end_year:
        return []
    return [
        c
        for c in candidates
        if continues_series(c, provenance=provenance, units=units, after=after, serves=serves)
        and overlaps_window(c, window=window)
    ]


def dfo_precedence(
    stat_vars: Iterable[str],
    candidates: Sequence[Facet],
    *,
    groups: Sequence[_RankingGroup],
    breadth: Mapping[str, int] | None = None,
) -> frozenset[str]:
    """DFO's provenances, when the request's variables are in the catalogue's DFO and base overlap.

    Returns them only if DFO's broadest candidate covers at least as many observation groups as any
    other, so that a narrower DFO facet does not displace a base source that serves more places.
    """
    catalogue = current_catalogue()
    if not any(
        DFO in (held := catalogue.data_commons(stat_var.removeprefix(STAT_VAR_REF_PREFIX)))
        and BASE in held
        for stat_var in stat_vars
    ):
        return frozenset()
    dfo = frozenset(
        provenance_id
        for candidate in candidates
        if (provenance_id := candidate.provenance_id) is not None
        and (row := catalogue.provenance(provenance_id)) is not None
        and row.data_commons == DFO
    )
    if breadth is None or not dfo:
        return dfo
    joined = joined_counts(groups, breadth) or {}
    widest = {True: 0, False: 0}
    for group in groups:
        is_dfo = group.lead.provenance_id in dfo
        widest[is_dfo] = max(widest[is_dfo], joined.get(group.lead.facet_id or "", 0))
    return dfo if widest[True] >= widest[False] else frozenset()


def decided_by_precedence(top: Facet, viable: Sequence[Facet], precedence: frozenset[str]) -> bool:
    return top.provenance_id in precedence and any(
        c.provenance_id not in precedence for c in viable
    )


def _none_last(value: str | None) -> tuple[bool, str]:
    return (value is None, value or "")


def binds_national_currency(bindings: Mapping[str, FacetBinding]) -> bool:
    unit = bindings.get("unit")
    return unit is not None and unit.state == "national_currency"


def is_iso_currency(currency: str) -> bool:
    """Mirrors the identity pattern without importing `search`."""
    return len(currency) == 3 and currency.isalpha() and currency.isupper()


def unit_request_ref(request: UnitRequest) -> dict[str, object]:
    """`base_year` is included only when present, as current-price requests forbid it."""
    currency: object = (
        request.currency if is_iso_currency(request.currency) else {"role": request.currency}
    )
    ref: dict[str, object] = {"currency": currency, "prices": request.prices}
    if request.base_year is not None:
        ref["base_year"] = request.base_year
    return ref


def require_currency_native_unit(ref: str | None) -> None:
    """`CurrencyUnit` is validated downstream, so no graph read here."""
    if nominal_currency(ref) is not None:
        return
    raise NonCurrencyUnitError(
        f"unit request resolved to native unit {ref!r}, which is not a currency",
        unit=ref if ref is not None else "",
        facet_pointer="/facets/unit",
    )


@dataclass(frozen=True)
class Cadence:
    """A facet id stating no period and lacking annual evidence forms a cadence by itself, so two
    such facets never share one.
    """

    period: str | None = None
    facet_id: str | None = None


def at_cadence(
    facet_id: str, *, cadence: Cadence | None, cadence_of: Mapping[str, Cadence]
) -> bool:
    """A `None` cadence matches no facet."""
    return cadence is not None and cadence_of.get(facet_id) == cadence


def cadences_by_member(members: Sequence[Iterable[Facet]]) -> tuple[dict[str, Cadence], ...]:
    """Each member's facet ids mapped to their cadence.

    A stated `observationPeriod` applies to every member with that id. An unstated one is judged per
    member, `P1Y` only with annual evidence in every copy, because one id can date one variable by
    year and another by month.
    """
    held = [list(facets) for facets in members]
    stated: dict[str, str] = {}
    for facet in (facet for facets in held for facet in facets):
        if facet.facet_id is not None and facet.observation_period is not None:
            period = stated.get(facet.facet_id)
            if period is None or facet.observation_period < period:
                stated[facet.facet_id] = facet.observation_period
    cadences: list[dict[str, Cadence]] = []
    for facets in held:
        copies: dict[str, list[Facet]] = {}
        for facet in facets:
            if facet.facet_id is not None:
                copies.setdefault(facet.facet_id, []).append(facet)
        cadences.append(
            {
                facet_id: Cadence(period=stated[facet_id])
                if facet_id in stated
                else Cadence(period="P1Y")
                if all(c.reads_annual for c in copies_of_id)
                else Cadence(facet_id=facet_id)
                for facet_id, copies_of_id in copies.items()
            }
        )
    return tuple(cadences)


def cadence_breadth_decides(
    ranked: Sequence[Facet],
    *,
    members_at: Mapping[Cadence, Sequence[int]],
    cadences_by_facet_id: Mapping[str, set[Cadence]],
    leading_keys: Callable[[Facet], tuple[object, ...]],
) -> list[str]:
    """The facet ids whose breadth order would decide the cadence, else empty.

    Breadth only reorders facets tying on every earlier key, so it decides when the first tied run
    with a contending cadence would elect two different ones.
    """
    most = max(len(members) for members in members_at.values())
    contenders = [cadence for cadence, members in members_at.items() if len(members) == most]
    for _, run in groupby(ranked, key=leading_keys):
        holders = [
            (facet, held)
            for facet in run
            if (
                held := [
                    cadence
                    for cadence in contenders
                    if cadence in cadences_by_facet_id.get(facet.facet_id or "", ())
                ]
            )
        ]
        if holders:
            elected = {min(held, key=lambda one: members_at[one][0]) for _, held in holders}
            return [facet.facet_id or "" for facet, _ in holders] if len(elected) > 1 else []
    return []


def facet_axis_value(facet: Facet, axis: str) -> str | None:
    """A member provenance of a declared dataset reads as the dataset once `read_as_datasets` has
    run.
    """
    if axis == "provenance" and facet.dataset_id is not None:
        return facet.dataset_id
    return getattr(facet, AXIS_FIELDS[axis])
