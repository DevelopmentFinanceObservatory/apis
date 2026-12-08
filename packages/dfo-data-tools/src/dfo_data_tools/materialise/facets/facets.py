"""Probes and selects materialisation facets.

Subject-only statistical variables use one graph batch across bound entities. A subject-only request that
binds no entity is probed at its default place scope, every place where it has data or its
countries with data (`dfo_data_tools.materialise.reads.place_scope`), and the probe returns those places for the
fetch to name. Members probed together are each probed and fetched at their places, so a
member's scope does not depend on its companions. Role-bearing statistical variables, one-role ones
included, use a caller-supplied `CoverageIndex` because `/v2/observation` filters subject
entities, and an unbound role covers every entity in the index. Uncovered statistical variables have no
candidates. Each axis resolves from the shared candidate set. Bound refs must match an
available candidate. A graph-declared default serves where a candidate includes it, and
otherwise the axis falls back to the deployment ranking. Deployment fallback ranks a whole
candidate after narrowing by bound axes, currency-native preference and the requested year range. Cross-axis
compatibility is checked after per-axis selection. Axis failures are raised separately and
aggregated by the pipeline.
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
    _AXIS_FIELDS,
    _MAX_COLLECTION_PROBE_PAIRS,
    _NO_SUBJECT_PROBE,
    _STAT_VAR_REF_PREFIX,
    _SUBJECT_ROLE_ONLY,
    _VARIABLE_BREADTH,
    FACET_AXES,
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
    _flatten_bound_entities,
    _probe_at_own_places,
    _probe_provenance_refresh,
    _reads_dates,
    _role_bearing_probe,
    binds_no_place,
    merge_facets,
    merge_facets_by_series,
    nominal_currency,
    read_variable_breadths,
    request_scope_key,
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

if TYPE_CHECKING:
    # Keep `CoverageIndex` annotation-only. Importing its module adds NumPy to the pure install.
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.run.request import MaterialisationRequest

logger = logging.getLogger(__name__)


def currency_native_matches(candidates: Sequence[Facet], axis: str, currency: str) -> list[Facet]:
    """Candidates whose unit is denominated in `currency`: the `Currency<T>` ones when any
    exist, else those whose unit the registry reads as nominal money in it
    (`nominal_currency`)."""
    exact_ref = f"Currency{currency}"
    exact = [c for c in candidates if facet_axis_value(c, axis) == exact_ref]
    if exact:
        return exact
    return [c for c in candidates if nominal_currency(facet_axis_value(c, axis)) == currency]


def series_breadth(
    by_series: Mapping[str, Sequence[Facet]], *, window: RequestedWindow | None
) -> SeriesCounts:
    """How many of `by_series`' observation group each facet id has a point at inside `window`
    (`overlaps_window`), and how many any of several does. A facet absent from the result
    has none."""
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
    declared_roles: tuple[str, ...] = _SUBJECT_ROLE_ONLY,
    role_bindings: Mapping[str, EntityFilter] | None = None,
    coverage: CoverageIndex | None = None,
    window: RequestedWindow | None = None,
    deadline: float | None = None,
    presence: DefaultPresence | None = None,
) -> MemberProbe:
    """Probes candidates for the request's bound entities. The pipeline calls this once per
    generation and shares candidates across all three axes.

    Subject-only statistical variables use one `graph.variable_facets_batch` call across all entities,
    which reads each facet's dates under a range `window` (`_reads_dates`), so the election
    judges a facet by the points it has in the window (`overlaps_window`) as Search's dated
    read does.
    Results merge by `facet_id`, summing counts and widening date
    ranges, and the probe records the places each facet id was admitted at. A subject-only
    request with no `role_bindings` and no `bound_entities` is probed at its default place
    scope (`place_scope.read_default_presence`, read through `availability`), and the probe
    returns those places as `places`. A mint passes `settle=True`, so its scope does not depend
    on how busy the settle pool is. Search passes `settle=False` and answers fast. A caller
    probing several members reads their scopes in one `presence` first, so the request waits
    one window for all of them. Use a scope already in `presence` without another read.
    Role-bearing statistical variables require
    `role_bindings` and `coverage` because `/v2/observation` filters subject entities, and an
    unbound role covers every entity in the index. Missing inputs raise
    `MaterialisationUsageError`. An uncovered `StatVar` does not return any candidates without an SDMX call.

    Only plain DCID bindings contribute. A subject-only `ContainedIn` binding has no known
    expansion and does not return any candidates under an empty place admission. A probe of one bound
    place includes its variable's whole breadth (`read_variable_breadths`). Graph and
    availability reads receive `deadline`, and their errors propagate."""
    if declared_roles == _SUBJECT_ROLE_ONLY:
        if not bound_entities:
            if role_bindings:
                return _NO_SUBJECT_PROBE
            if presence is None or stat_var not in presence.scopes:
                presence = read_default_presence(
                    graph=graph,
                    availability=availability,
                    stat_vars=[stat_var],
                    # A mint's probe rests on this scope. Search's decision probes it, so a
                    # read past the per-request cap takes the countries.
                    consulted=[stat_var] if settle else (),
                    deadline=deadline,
                    settle=settle,
                )
            scope = presence.scope(stat_var)
            by_entity = (
                graph.variable_facets_batch(
                    stat_var=stat_var,
                    entities=scope.places,
                    needs_dates=_reads_dates(window),
                    deadline=deadline,
                )
                if scope.places
                else {}
            )
            return _scoped_probe(by_entity, scope)
        by_entity = graph.variable_facets_batch(
            stat_var=stat_var,
            entities=bound_entities,
            needs_dates=_reads_dates(window),
            deadline=deadline,
        )
        breadths = read_variable_breadths([stat_var], places=bound_entities, deadline=deadline)
        return replace(
            subject_probe(by_entity, bound_entities),
            variable_breadth=breadths.get(stat_var.removeprefix(_STAT_VAR_REF_PREFIX)),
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
    return _role_bearing_probe(stat_var=stat_var, role_bindings=role_bindings, coverage=coverage)


def _scoped_probe(
    by_entity: Mapping[str, Sequence[Facet]], scope: DefaultPlaceScope
) -> MemberProbe:
    """`subject_probe` at a default place scope's places, with the scope."""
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
    """A member probe for candidates a caller already read for one request, admitting rows by
    the rule `probe_facets` applies: a subject-only `StatVar`'s candidates, read at its one
    bound place, admit their facet ids there (`subject_probe`); a role-bearing `StatVar`'s come
    from coverage and serve unmasked (`CoverageAdmission`). A subject-only request binding
    other than one place raises `MaterialisationUsageError`, since its candidates cannot say
    where each facet was admitted."""
    if declared_roles != _SUBJECT_ROLE_ONLY:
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
    """Merges a subject-only probe's per-entity facets, keeps the bound places each facet id
    was admitted at, and counts the places each facet has a point at under a window
    (`series_breadth`). A facet without an id never dispatches, so it admits no row. A mint
    builds its probe here, and a Search read plan each member's from the facets it read at
    the places an answer names."""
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
    """Probes a request group and returns its candidates and provenance refresh dates. After the
    probe it fetches distinct provenance dates in one `node_arcs_many` call. That method has no
    `deadline` parameter. Empty `requests` returns empty candidates and refresh dates without
    network calls. For grouping and refusals, see `probe_collection_candidates`.

    The probe runs under its `recording_un_blocked_places` record and returns what that
    record had as `un_unserved`. A UN read that fails beside a read of our variables
    therefore joins `un_unserved` and leaves the UN members without candidates."""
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
    provenance_refresh = _probe_provenance_refresh(provenance_ids, graph=graph)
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
    """Returns one member probe per request, in input order. Members with the same declared
    roles and entity scope (`request_scope_key`) share one probe. Subject-only groups make one
    graph batch across distinct statistical variables and entities. Role-bearing groups look up coverage,
    where an unbound role covers every entity in the index. Missing `RoleNames` yields no
    candidates. Results are merged per member and include only that member's bound entities.
    The members of a group binding one place include their variables' whole breadth, read once
    for the group (`read_variable_breadths`).

    Subject-only members that bind no entity take their scopes from one presence read for all
    of them (`place_scope.read_default_presence`, read through `availability`, settling with
    `settle`, as `probe_facets` does). Each member's scope covers every place where it
    has data or its countries with data (`DefaultPresence.scope` of that `StatVar` alone).
    Members are probed at their places, with one graph batch per distinct place list
    (`_probe_at_own_places`), and each member's probe includes its places
    (`MemberProbe.places`), so a member of a group gets the scope,
    candidates, rows and `content_version` it gets alone.

    Empty requests do not return any members. A subject-only group whose bindings name no plain
    dcid does not get any candidates under an empty place admission and does not make any call. `ContainedIn`
    bindings are skipped because expansion requires a graph read. A subject-only group's
    graph batches read dates when any of its members asks for a range window
    (`_reads_dates`), as `probe_facets` does.

    Before probing, role-bearing groups require `coverage` or raise `MaterialisationUsageError`.
    The cap counts `len(group_stat_vars) * len(group_entities)` across subject-only groups that
    bind entities, so coverage members count nothing, plus each distinct `StatVar`'s places
    for members that bind none, after the presence read resolves them. Totals above
    `_MAX_COLLECTION_PROBE_PAIRS` raise `CollectionProbeCeilingExceededError`, whose detail
    names the remedy, and no member's scope shrinks to fit.

    Graph and availability reads receive `deadline`. `GraphDeadlineExceededError` or transport
    errors fail the probe at the first failing group in first-seen order. Coverage lookups have
    no deadline. This function reads no revision or refresh data. `probe_collection_facets`
    adds both."""
    if not requests:
        return ()

    member_specs: list[tuple[str, tuple[str, ...]]] = []
    # Members sharing a key share their declared roles and bindings, so the first one's stand
    # for the group.
    groups: dict[tuple[object, ...], list[int]] = {}
    for index, request in enumerate(requests):
        bare_stat_var = request.stat_var.removeprefix(_STAT_VAR_REF_PREFIX)
        member_specs.append((bare_stat_var, _flatten_bound_entities(request.role_bindings)))
        groups.setdefault(request_scope_key(request), []).append(index)

    if coverage is None and any(
        requests[indices[0]].declared_roles != _SUBJECT_ROLE_ONLY for indices in groups.values()
    ):
        raise MaterialisationUsageError(
            "the group facet probe got a role-bearing entity-scope group whose facet "
            "candidates require a coverage index; none was given"
        )

    # Every subject-only member that binds no entity shares one key, so one group has them.
    scopes: dict[str, DefaultPlaceScope] = {}
    group_plans: list[tuple[list[int], list[str], list[str]]] = []
    total_pairs = 0
    for indices in groups.values():
        first = requests[indices[0]]
        group_stat_vars = list(dict.fromkeys(member_specs[index][0] for index in indices))
        group_entities = list(
            dict.fromkeys(dcid for index in indices for dcid in member_specs[index][1])
        )
        # Coverage filtering does not scale with entity count. The cap bounds graph batches.
        if binds_no_place(first.role_bindings, first.declared_roles):
            presence = read_default_presence(
                graph=graph,
                availability=availability,
                stat_vars=group_stat_vars,
                # A mint's probe rests on each member's scope. A probe that does not settle
                # reads them under the per-request cap, so the hundreds of members in an available family
                # do not each have a settle thread and GET slot reserved for consulted reads.
                consulted=group_stat_vars if settle else (),
                deadline=deadline,
                settle=settle,
            )
            scopes = {stat_var: presence.scope(stat_var) for stat_var in group_stat_vars}
            total_pairs += sum(len(scope.places) for scope in scopes.values())
        elif first.declared_roles == _SUBJECT_ROLE_ONLY:
            total_pairs += len(group_stat_vars) * len(group_entities)
        group_plans.append((indices, group_stat_vars, group_entities))

    if total_pairs > _MAX_COLLECTION_PROBE_PAIRS:
        raise CollectionProbeCeilingExceededError(
            f"the request's entity-scope groups would probe {total_pairs} "
            f"stat_var/entity pairs, over the cap of {_MAX_COLLECTION_PROBE_PAIRS}; a member "
            "that binds no place counts every place where it holds data, so name the places "
            "to cover or request fewer members"
        )

    members_by_index: list[MemberProbe] = [
        _NO_SUBJECT_PROBE
        if request.declared_roles == _SUBJECT_ROLE_ONLY
        else MemberProbe(candidates=(), admission=CoverageAdmission())
        for request in requests
    ]
    for indices, group_stat_vars, group_entities in group_plans:
        first = requests[indices[0]]
        needs_dates = any(_reads_dates(requests[index].window) for index in indices)
        if binds_no_place(first.role_bindings, first.declared_roles):
            at_own_places = _probe_at_own_places(
                scopes, graph=graph, needs_dates=needs_dates, deadline=deadline
            )
            for index in indices:
                bare_stat_var = member_specs[index][0]
                members_by_index[index] = _scoped_probe(
                    at_own_places.get(bare_stat_var, {}), scopes[bare_stat_var]
                )
            continue
        if first.declared_roles == _SUBJECT_ROLE_ONLY:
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
        # Missing `RoleNames` yields no candidates.
        # The earlier group check guarantees `coverage` is present.
        assert coverage is not None
        resolved: dict[str, MemberProbe] = {}
        for bare_stat_var in group_stat_vars:
            resolved[bare_stat_var] = _role_bearing_probe(
                stat_var=bare_stat_var, role_bindings=first.role_bindings, coverage=coverage
            )
        for index in indices:
            members_by_index[index] = resolved[member_specs[index][0]]

    return tuple(members_by_index)


def _leading_year(date: str | None) -> int | None:
    """Returns the four-digit year that opens a graph date, or `None` when absent or unparseable."""
    if date is None:
        return None
    try:
        return int(date[:4])
    except ValueError:
        return None


def _date_in_range(date: str, window: RequestedWindow) -> bool:
    """Whether `date`'s year falls inside `window`'s year bounds. A date with no leading
    year counts as inside, so an unparseable date never excludes its facet."""
    year = _leading_year(date)
    if year is None:
        return True
    return (window.start_year is None or year >= window.start_year) and (
        window.end_year is None or year <= window.end_year
    )


def overlaps_window(candidate: Facet, *, window: RequestedWindow | None) -> bool:
    """Whether the candidate has a point in the window's range: one of its `dates` when it
    includes them all (`dates_complete`), else its span (`spans_window`), so a facet with a
    gap across the window does not overlap it when its dates are known. An undated candidate
    counts as with a point when its span reaches the window. Every election narrows its
    pool by this (`narrow_to_window`), and a read plan decides which observation group it serves by it."""
    if window is None or window.kind != "range":
        return True
    if candidate.dates and candidate.dates_complete:
        return any(_date_in_range(date, window) for date in candidate.dates)
    return spans_window(candidate, window=window)


def spans_window(candidate: Facet, *, window: RequestedWindow | None) -> bool:
    """Whether the candidate's `[earliest_date, latest_date]` span reaches the window's range.

    Only a `range` window with a year bound can exclude a candidate. `all`, `latest` and
    `None` admit every candidate. An unknown date bound never excludes, so a candidate with no
    `earliest_date` reaches the window when its `latest_date` reaches the window start."""
    if window is None or window.kind != "range":
        return True
    earliest = _leading_year(candidate.earliest_date)
    latest = _leading_year(candidate.latest_date)
    if window.start_year is not None and latest is not None and latest < window.start_year:
        return False
    return not (window.end_year is not None and earliest is not None and earliest > window.end_year)


def years_in_window(candidate: Facet, *, window: RequestedWindow | None) -> int:
    """The window years the candidate's span covers, the measure every election ranks by
    under a range: the years from the later of the span's and the window's starts to the
    earlier of their ends.

    It reads `earliest_date` and `latest_date` alone, which a graph facet read with or
    without dates, a coverage candidate and a bulk candidate all include, so a search answer
    and a mint or datasets read of its Spec rank the same candidates alike. A facet with a
    gap inside its span counts the gap's years. Zero for a span that misses the window
    (`spans_window`) and for `all`, `latest` and `None`, which rank by count alone. A bound
    unknown on both the span and the window takes the other end's year."""
    if window is None or window.kind != "range" or not spans_window(candidate, window=window):
        return 0
    starts = [
        y for y in (_leading_year(candidate.earliest_date), window.start_year) if y is not None
    ]
    ends = [y for y in (_leading_year(candidate.latest_date), window.end_year) if y is not None]
    if not starts and not ends:
        return 1
    start = max(starts) if starts else min(ends)
    end = min(ends) if ends else max(starts)
    return max(end - start + 1, 1)


def narrow_to_window(candidates: Sequence[Facet], *, window: RequestedWindow | None) -> list[Facet]:
    """Keeps the candidates known to have a point in `window` (`overlaps_window`), or all of
    them when none does.

    Deployment fallback applies this before ranking and before `dfo_precedence`, so the window
    changes which facet wins and the selection reasons describe the narrowed pool. A window no
    candidate reaches leaves the pool whole, and the lifetime ranking picks the facet as it
    would without a window."""
    overlapping = [c for c in candidates if overlaps_window(c, window=window)]
    return overlapping or list(candidates)


def fallback_pool(
    candidates: Sequence[Facet],
    declared: Mapping[str, str | None],
    *,
    window: RequestedWindow | None,
) -> list[Facet]:
    """The pool a deployment-fallback axis ranks: `candidates` including every declared default
    in `declared` (axis to resolved ref), then narrowed to `window` (`narrow_to_window`).

    A declared default wins before window narrowing, so a fallback axis takes its value from a
    facet that includes the declared refs, never from one the window reaches but the declared
    default excludes. When no candidate includes them all, the whole pool stays and the
    caller's joint-coherence check refuses. A declared facet with no point in the window keeps
    its place, as `narrow_to_window` keeps a pool no candidate reaches. Member and group
    selection both rank this pool."""
    consistent = [
        c for c in candidates if all(facet_axis_value(c, a) == ref for a, ref in declared.items())
    ]
    return narrow_to_window(consistent or list(candidates), window=window)


def declared_default_policies(
    bindings: Mapping[str, FacetBinding], *, graph: GraphReader, stat_var: str
) -> dict[str, FacetDefaultPolicy | None]:
    """Each axis `bindings` leaves to selection (unbound, or a unit request), mapped to its
    graph-declared default policy or `None`, a provenance default naming a member provenance
    read as its dataset (`member_folds.dataset_policies`). Bound axes are absent. One read per
    axis, shared by every axis's `select_facet` call."""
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
    """Orders candidates with a point in `window` first (`overlaps_window`), then those whose
    provenance is in `precedence` (`dfo_precedence`), then by descending `breadth`, descending
    window years covered (`years_in_window`), descending `obs_count`, descending
    `latest_date`, descending `variable_breadth`, then a method classed estimated or
    provisional after any other, from any source (`member_folds.status_of`), then
    `provenance_id`, `measurement_method`, `unit`, and `facet_id`. A `None` tiebreak value
    sorts last. Stable sorts make the total order deterministic.

    `breadth` maps a `facet_id` to the number of observation group the facet has a point at in
    `window`: the places, or the role tuples, a request binds (`MemberProbe.breadth`,
    `series_breadth`). One facet serves a variable across all of them, so the facet covering
    the most leads, ahead of the years and the count. A mint, a datasets read, a unit
    decision, a group selection and Search's read plans, scope and bulk elections all pass
    it. A facet it omits counts zero. `None`, for a single observation group, skips the step.

    `variable_breadth` maps a `facet_id` to the places, or role tuples, it has a point at
    across the whole variable at its default place scope (`MemberProbe.variable_breadth`),
    which a probe includes only when the request binds one place. There every facet's
    `breadth` is one, so a facet that ties on years, count and latest date goes to the one
    serving the variable most widely, as a request naming many places would elect, before
    the unit's name decides: France alone gets WEO's US-dollar GDP (197 places) over its euro
    observation group (25). A facet it omits counts zero. `None` skips the step. A `PendingBreadth` is
    read only when the leading candidates tie on every earlier key and differ in provenance,
    method or unit, so the breadth decides the axes (`_axes_breadth_decides`); otherwise it
    reads nothing, since the breadth would not change the top. A `BreadthUnread`, or a read
    that fails, skips the step and acts on that tie (`_act_on_unread`). `dispatch_cadence`
    does the same for the cadence.

    `national_currency` is true under a unit binding to each place's national currency, where
    a candidate counts the observation group of every facet sharing its provenance, method and cadence
    (`_ranking_groups`): one provenance's facets each have the places of one currency, and
    together they serve all of them.

    `window` is required so every ranking site states whether a requested year range applies.
    Under a range the election is the top span-ranked facet among those known to have a
    point in the window: the facet whose span covers more of the window's years leads, so
    one spanning 2020 to 2022 ranks above one spanning 1970 to 2021 for a 2020 to 2022
    request, and lifetime count breaks a tie. `None`, `all` and `latest` windows rank by
    count. The top candidate is the top of `narrow_to_window`'s pool.

    Every probe that elects under a range reads its candidates' dates (Search's answer and
    option-coverage reads, a mint's `probe_facets` and `probe_collection_candidates`,
    coverage's years), so a facet
    with a gap across the whole window leaves the pool on every side. A candidate whose dates
    are incomplete (`Facet.dates_complete`) is judged by its span."""
    groups = _ranking_groups(
        candidates, window=window, breadth=breadth, national_currency=national_currency
    )
    return _ranked_facets(
        _rank_groups(
            groups,
            window=window,
            precedence=precedence,
            breadth=breadth,
            variable_breadth=variable_breadth,
            national_currency=national_currency,
        )
    )


def _rank_groups(
    groups: Sequence[_RankingGroup],
    *,
    window: RequestedWindow | None,
    precedence: frozenset[str],
    breadth: Mapping[str, int] | None,
    variable_breadth: VariableBreadth,
    national_currency: bool,
) -> list[_RankingGroup]:
    """`groups` (`_ranking_groups`) in `rank_candidates`' order, reading `variable_breadth`
    only when it decides a tie."""
    breadth = _joined_counts(groups, breadth)
    rank = partial(_ranked, groups, window=window, precedence=precedence, breadth=breadth)
    if not isinstance(variable_breadth, PendingBreadth | BreadthUnread):
        return rank(_joined_counts(groups, variable_breadth))
    ranked = rank(None)
    decided = _axes_breadth_decides(
        ranked,
        window=window,
        precedence=precedence,
        breadth=breadth,
        national_currency=national_currency,
    )
    if decided:
        read = _read_breadth(variable_breadth)
        if isinstance(read, Mapping):
            return rank(_joined_counts(groups, read))
        _act_on_unread(read, decided)
    return ranked


@dataclass(frozen=True)
class _RankingGroup:
    """One candidate as the ranking sees it: a facet (`lead`), the estimated facets that
    continue its selection's observation group (`continuing`, `_ranking_groups`), `joined`, the lead
    merged with them (`merge_facets`), whose span, count and dates the ranking reads, and
    `counted`, the facet ids whose observation group it counts together (`_joined_counts`)."""

    lead: Facet
    continuing: tuple[Facet, ...]
    joined: Facet
    counted: frozenset[str]


type _SelectionKey = tuple[str | None, str | None, str | None, Cadence | None]
"""A selection's provenance, method, unit and cadence (`_selection_key`)."""


def _selection_key(
    facet: Facet, *, cadence_of: Mapping[str, Cadence], national_currency: bool
) -> _SelectionKey:
    """The selection `facet` belongs to: the provenance, method and unit an election taking
    it as its top would select, and the cadence its dispatch would serve. The provenance is
    the axis value (`facet_axis_value`), a declared dataset's id for a facet of one of its
    member provenances, so those members' facets form one selection. Under a
    national-currency unit binding the unit is each place's currency, so it leaves the key."""
    return (
        facet_axis_value(facet, "provenance"),
        facet.measurement_method,
        None if national_currency else facet.unit,
        cadence_of.get(facet.facet_id or ""),
    )


def _ranking_groups(
    candidates: Sequence[Facet],
    *,
    window: RequestedWindow | None,
    breadth: Mapping[str, int] | None = None,
    national_currency: bool = False,
) -> list[_RankingGroup]:
    """`candidates` as the candidates the ranking compares under `window`, in candidate
    order, each formed alike in any order.

    A selection is the facets of `candidates` that an election taking any of them as its top
    would dispatch together: those sharing provenance, method, unit and cadence
    (`_selection_key`). Its continuation is the one a dispatch serves (`continuation` over
    the whole selection, with `breadth` choosing the method), so it continues each observation group
    the selection applies beyond that observation group's end, as `continued_election`
    continues a served set. Each of the selection's facets that has a point in `window` then ranks
    as one candidate with those estimated facets, by the years, count and latest date of
    both, and such an estimated facet never ranks independently. One that continues several
    selections joins each of them, since each selection's dispatch would serve it, so the
    candidates compare whatever their order. Every other facet, and every facet under a
    window without an end year, is a separate candidate, so a ranking where nothing
    continues is unchanged.

    A candidate counts the observation group of its lead and continuation together. Under a
    national-currency unit binding (`national_currency`) it counts those of its whole
    selection too: each place has only facets in its currency
    (`national_currency.narrow_to_national_currency`), so a provenance and method serve
    the places of all their facets, whatever the unit."""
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


def _joined_counts(
    groups: Sequence[_RankingGroup], counts: Mapping[str, int] | None
) -> Mapping[str, int] | None:
    """`counts` (a `breadth` or a read whole-variable breadth) with each candidate's lead
    counting the places or observation group covered by any of its counted facets (`union_count`), since
    the candidate serves each of them. Only a candidate counting several facets counts a
    union."""
    if counts is None or not any(len(group.counted) > 1 for group in groups):
        return counts
    joined = dict(counts)
    for group in groups:
        if len(group.counted) > 1 and group.lead.facet_id is not None:
            joined[group.lead.facet_id] = union_count(counts, group.counted)
    return joined


def _ranked_facets(ranked: Sequence[_RankingGroup]) -> tuple[Facet, ...]:
    """The facets of `ranked`, each candidate's lead followed by its continuing facets, each
    facet once: the leads of one selection share its continuation, which follows the first."""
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
    """`groups` (`_ranking_groups`) in `rank_candidates`' total order, each ranking on its
    joined facet, under `breadth` and a read `variable_breadth` already joined
    (`_joined_counts`)."""
    ranked = list(groups)
    ranked.sort(key=lambda g: _none_last(g.joined.facet_id))
    ranked.sort(key=lambda g: _none_last(g.joined.unit))
    ranked.sort(key=lambda g: _none_last(g.joined.measurement_method))
    ranked.sort(key=lambda g: _none_last(g.joined.provenance_id))
    ranked.sort(key=lambda g: _estimated_last(g.joined))
    if variable_breadth is not None:
        ranked.sort(key=lambda g: variable_breadth.get(g.joined.facet_id or "", 0), reverse=True)
    # `latest_date` sorts descending (most recent first) with `None` last:
    # treating `None` as `""`, the empty string, sorts lowest in ascending
    # order and therefore last once the whole pass is reversed.
    ranked.sort(key=lambda g: g.joined.latest_date or "", reverse=True)
    ranked.sort(key=lambda g: g.joined.obs_count, reverse=True)
    ranked.sort(key=lambda g: years_in_window(g.joined, window=window), reverse=True)
    if breadth is not None:
        ranked.sort(key=lambda g: breadth.get(g.joined.facet_id or "", 0), reverse=True)
    ranked.sort(key=lambda g: g.joined.provenance_id not in precedence)
    ranked.sort(key=lambda g: not overlaps_window(g.joined, window=window))
    return ranked


def _estimated_last(facet: Facet) -> bool:
    """True when `facet`'s method is classed estimated or provisional (`status_of`), so it
    ranks after a facet with any other method, no method included."""
    return status_of(facet.measurement_method, facet.provenance_id) in ("estimated", "provisional")


def _read_breadth(variable_breadth: PendingBreadth | BreadthUnread) -> ReadBreadth:
    """`variable_breadth` read, for a tie it decides."""
    if isinstance(variable_breadth, PendingBreadth):
        return variable_breadth.resolve()
    return variable_breadth


def _leading_keys(
    facet: Facet,
    *,
    window: RequestedWindow | None,
    precedence: frozenset[str],
    breadth: Mapping[str, int] | None,
) -> tuple[object, ...]:
    """The keys `rank_candidates` sorts on before whole-variable breadth. Two facets tie when
    their keys are equal, and tied facets sit together in the ranking."""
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
    """The facet ids of the leading candidates of `ranked` (`_ranked`, the groups the
    ranking formed, under `breadth` joined as it ranked them), when they tie on every key
    before whole-variable breadth (`_leading_keys`) and differ in provenance, method or unit,
    the axes an election takes from its top facet, so the breadth would have decided them.
    Under a national-currency unit binding the unit is each place's currency, so only provenance
    and method count. Empty otherwise. Which cadence a dispatch serves among facets including
    those axes is `dispatch_cadence`'s decision (`_cadence_breadth_decides`)."""
    if not ranked:
        return []

    def key(c: Facet) -> tuple[object, ...]:
        return _leading_keys(c, window=window, precedence=precedence, breadth=breadth)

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


def _act_on_unread(variable_breadth: BreadthUnread, decided_by_breadth: Sequence[str]) -> None:
    """When the unread breadth would have decided between `decided_by_breadth`'s facets,
    `BreadthUnread.UNREAD` raises a transient `VariableBreadthUnreadError`,
    `BreadthUnread.DEFECT` one that is not, and `BreadthUnread.FALLBACK` calls the bound
    `on_fallback` (`bound_variable_breadth`). Nothing happens otherwise."""
    if not decided_by_breadth:
        return
    if variable_breadth is not BreadthUnread.FALLBACK:
        raise VariableBreadthUnreadError(
            decided_by_breadth, transient=variable_breadth is BreadthUnread.UNREAD
        )
    binding = _VARIABLE_BREADTH.get()
    if binding is not None and binding.on_fallback is not None:
        binding.on_fallback()


@dataclass(frozen=True)
class RankedPool:
    """The fallback pool (`pool`, `fallback_pool`), the `dfo_precedence` set read on that pool,
    the pool in deployment-policy order (`ranked`), top first, and the candidates the
    ranking compared (`groups`, `_ranking_groups`), which `ranked_values` reports."""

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
    """The facets of `candidates` that continue the `served` observation group past their last years,
    or none.

    Each observation group continues past its end, so a range window whose end year runs past the
    end of any observation groups covered by the `served` facets, at any place or role tuple
    (`Facet.earliest_series_end`), is continued by the facets that share the served
    provenance and a served unit, sit at the served cadence (`serves`, by facet id), have
    estimated values (`member_folds.status_of`), reach a later year than that observation group and
    have a point in the window. When several estimated methods qualify, the one whose facet
    ranks first (`rank_candidates`) serves. A served observation group that is itself estimated
    continues with nothing, as do served observation group that all reach the window's end and any
    window without an end year. The ranking joins a candidate to the same facets
    (`_ranking_groups`), so it counts only what a dispatch serves.

    The continuation dispatches beside the served observation group, and each row keeps its
    `measurementMethod`. A served value takes precedence in an overlapping period, and estimated rows
    serve only the periods after an observation group's last served one
    (`columnar.continuation_mask`), so an observation group reaching the window's end takes none."""
    if not served:
        return ()
    head = served[0]
    ends = [y for f in served if (y := _leading_year(f.earliest_series_end)) is not None]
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
    """Whether `candidate` can continue an observation group under `provenance` in one of `units` that ends
    in the year `after`, whatever window reads it: it shares the provenance (`facet_axis_value`,
    a declared dataset's id for a facet of one of its member provenances) and a unit, sits at
    the served cadence (`serves`, by facet id), has estimated values
    (`member_folds.status_of`) and reaches a later year than `after`. It reads facet metadata
    alone (`Facet.latest_date`), so it does not cost any observation read. `after` None does not set any lower
    bound, for an observation group whose end is unknown."""
    return (
        facet_axis_value(candidate, "provenance") == provenance
        and candidate.unit in units
        and status_of(candidate.measurement_method, candidate.provenance_id) == "estimated"
        and (after is None or (_leading_year(candidate.latest_date) or 0) > after)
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
    """The `candidates` that can continue an observation group of `method` under `provenance` in one of
    `units` that ends in the year `after` (`continuation`), in candidate order: those that
    continue it whatever the window (`continues_series`) and have a point in the window. An
    empty list under a window that is not a range with an end year, for an estimated `method`,
    or when `after` reaches the window's end. A projection pair (`member_folds.is_projection`)
    continues only a window whose `include` names `"projected"`, since the mint excludes
    every row otherwise (`columnar.held_back_mask`). The units share one value except under a
    national-currency binding, where admission keeps only the currency of each place."""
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
        and (
            "projected" in window.include
            or not is_projection(c.provenance_id, c.measurement_method)
        )
    ]


def dfo_precedence(
    stat_vars: Iterable[str],
    candidates: Sequence[Facet],
    *,
    groups: Sequence[_RankingGroup],
    breadth: Mapping[str, int] | None = None,
) -> frozenset[str]:
    """DFO's provenances among `candidates` when the bound origin catalogue lists any of
    `stat_vars` under both DFO and base Data Commons (its overlap set) and DFO's broadest
    candidate has at least as many of the request's observation group as the broadest candidate of
    any other provenance, and empty otherwise. Each candidate is measured as
    `rank_candidates` reads it: a candidate of `groups` (`_ranking_groups` over
    `candidates`) by the observation group covered by any of its counted facets (`_joined_counts`), so
    DFO's reported observation group and the estimates continuing it count together.

    Admission withholds no base facet at DFO's places, so whichever origin the election
    picks serves every place it covers, and one facet group serves the request. DFO's facet
    leads when it covers as many places as the best other facet. A narrower DFO facet gives
    way, so a population request for every country serves the base source's countries.
    `None` breadth, for a single observation group, gives every facet the same breadth and DFO leads. Outside the overlap set every candidate comes from one origin and
    the ranking is unchanged."""
    catalogue = current_catalogue()
    if not any(
        DFO in (held := catalogue.data_commons(stat_var.removeprefix(_STAT_VAR_REF_PREFIX)))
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
    joined = _joined_counts(groups, breadth) or {}
    widest = {True: 0, False: 0}
    for group in groups:
        is_dfo = group.lead.provenance_id in dfo
        widest[is_dfo] = max(widest[is_dfo], joined.get(group.lead.facet_id or "", 0))
    return dfo if widest[True] >= widest[False] else frozenset()


def _decided_by_precedence(top: Facet, viable: Sequence[Facet], precedence: frozenset[str]) -> bool:
    """Whether `dfo_precedence` put `top` ahead of a viable candidate from another origin."""
    return top.provenance_id in precedence and any(
        c.provenance_id not in precedence for c in viable
    )


def _none_last(value: str | None) -> tuple[bool, str]:
    return (value is None, value or "")


def binds_national_currency(bindings: Mapping[str, FacetBinding]) -> bool:
    """Whether `bindings` bind the unit axis to each place's national currency, under which
    the ranking counts each provenance and method across all its units (`rank_candidates`)."""
    unit = bindings.get("unit")
    return unit is not None and unit.state == "national_currency"


def _is_iso_currency(currency: str) -> bool:
    """Recognises three-letter uppercase ISO 4217 codes. Spec role keys use a different
    shape. Mirrors the identity pattern without importing `search`."""
    return len(currency) == 3 and currency.isalpha() and currency.isupper()


def _unit_request_ref(request: UnitRequest) -> dict[str, object]:
    """Builds the grammar's `{currency, prices, base_year}` unit ref. ISO currencies pass
    through. Role keys become `{"role": ...}`. Includes `base_year` only when present, as
    current-price requests forbid it."""
    currency: object = (
        request.currency if _is_iso_currency(request.currency) else {"role": request.currency}
    )
    ref: dict[str, object] = {"currency": currency, "prices": request.prices}
    if request.base_year is not None:
        ref["base_year"] = request.base_year
    return ref


def _require_currency_native_unit(ref: str | None) -> None:
    """Raises `NonCurrencyUnitError` for a ref `nominal_currency` does not map to a currency.
    Live `CurrencyUnit` validation happens downstream without another graph read here."""
    if nominal_currency(ref) is not None:
        return
    raise NonCurrencyUnitError(
        f"unit request resolved to native unit {ref!r}, which is not a currency",
        unit=ref if ref is not None else "",
        facet_pointer="/facets/unit",
    )


@dataclass(frozen=True)
class Cadence:
    """The one observation period a dispatch serves (`cadences_by_member`): a stated or
    inferred `observationPeriod` in `period`, or, for a facet id stating none without
    bare-year evidence, that id in `facet_id`, so two such facets never share a cadence."""

    period: str | None = None
    facet_id: str | None = None


def at_cadence(
    facet_id: str, *, cadence: Cadence | None, cadence_of: Mapping[str, Cadence]
) -> bool:
    """Whether the facet `facet_id` is at `cadence` (`cadence_of`, one member's map from
    `cadences_by_member`). A `None` cadence, a decision with no joint match, has no facet."""
    return cadence is not None and cadence_of.get(facet_id) == cadence


def cadences_by_member(members: Sequence[Iterable[Facet]]) -> tuple[dict[str, Cadence], ...]:
    """Each member's facet ids mapped to their cadence, one map per member of `members`, each
    member's candidates as its dispatch reads them.

    A stated `observationPeriod` applies to every member with the same facet ID (the
    earliest in sort order should copies state different ones). An id stating none is `P1Y`
    for a member when every copy that member has includes annual evidence
    (`Facet.reads_annual`), and otherwise the id's cadence. Members are judged apart,
    since one unstated id can date one variable by year and another by month: the first
    member's copy is `P1Y` and the second's is not, so no cadence has both. Each place's
    facet judges its dates as it is read, and a merge across places keeps the evidence
    only when every merged facet has it, so one place dating the id by month makes it the
    id's cadence for that member, however the merged bounds read. Members whose copies
    have no annual evidence share the id's cadence, and the mint refuses their rows should
    they have two grains (`errors.MixedGrainError`)."""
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


def _cadence_breadth_decides(
    ranked: Sequence[Facet],
    *,
    members_at: Mapping[Cadence, Sequence[int]],
    cadences_by_facet_id: Mapping[str, set[Cadence]],
    leading_keys: Callable[[Facet], tuple[object, ...]],
) -> list[str]:
    """The facet ids whose order under whole-variable breadth would decide `dispatch_cadence`'s
    cadence, empty when no order of them could change it.

    The cadence available to the most members wins first, whatever the order. Among those, the one
    from the first-ranked eligible facet wins, then the one whose first member is
    earliest. Breadth can only reorder facets that tie on every earlier key (`leading_keys`),
    and can put any of them first. So the cadence is decided by breadth exactly when, in the
    first run of tied facets with a contending cadence, two of them would elect different
    cadences."""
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
    """`facet`'s value on one of `FACET_AXES`, or `None` when the facet declares none. A
    bound ref selects the candidates whose value equals it. On the `provenance` axis a facet
    of a declared dataset's member provenance includes the dataset's id once read
    (`read_as_datasets`), so its members' facets share one value."""
    if axis == "provenance" and facet.dataset_id is not None:
        return facet.dataset_id
    return getattr(facet, _AXIS_FIELDS[axis])
