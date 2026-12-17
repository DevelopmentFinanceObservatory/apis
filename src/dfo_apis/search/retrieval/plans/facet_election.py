"""Elect the facet a bulk observation preview serves, before and during the read.

A bulk preview serves one facet across many observation groups: a scope-defaulted query across every
place in its scope, or a role-bearing query across more role pairs than the per-pair path
takes. Both combine observation-group candidates by `facet_id` and rank them with
`dfo_data_tools.materialise.facets.selection.rank_pool`, the ordering a single member uses, led by how many observation groups each facet covers. A role-bearing read ranks only the facets included by the most of its
statistical variables, the group a mint of its Spec elects (`dfo_data_tools.materialise.facets.group_facets.rank_group`).
Coverage calls the same elections to date a `latest` answer, so the year it names is the
year the preview reads.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate, RoleFacetIndex, RoleTuple
from dfo_apis.search.retrieval.plans.elected_dataset import provenance_axis
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.materialise.facets.candidates import (
    SeriesCounts,
    merge_facets,
    read_as_datasets,
)
from dfo_data_tools.materialise.facets.facets import (
    at_cadence,
    cadences_by_member,
    continuation,
    facet_axis_value,
    overlaps_window,
)
from dfo_data_tools.materialise.facets.group_facets import declared_in_pool, elect_group, rank_group
from dfo_data_tools.materialise.facets.selection import (
    rank_pool,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.sdmx import RolePairs
    from dfo_apis.search.retrieval.plans.facet_policy import DeclaredPolicies
    from dfo_data_tools.datacommons.graph.wire.facets import FacetDefaultPolicy
    from dfo_data_tools.indexes.series_coverage.coverage_types import FacetSpan
    from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata


@dataclass
class ScopeFacetCandidate:
    """A facet's coverage across a defaulted place scope, merged across statistical variables.

    `by_entity` has the facet at each place, merged across statistical variables
    (`dfo_data_tools.materialise.facets.candidates.merge_facets`), and `facet` the facet merged across every place.
    """

    facet_id: str
    by_entity: dict[str, Facet] = field(default_factory=dict)

    @property
    def facet(self) -> Facet:
        """The facet across every place: counts summed, dated points concatenated, date
        bounds widened, and metadata from the first place."""
        return merge_facets(list(self.by_entity.values()))

    def breadth(self, window: RequestedWindow | None) -> int:
        """The places this facet has a point at inside `window` (`overlaps_window`)."""
        return len(self.places_held(window))

    def places_held(self, window: RequestedWindow | None) -> frozenset[str]:
        """The places at which this facet has a point inside `window`."""
        return frozenset(
            entity
            for entity, f in self.by_entity.items()
            if f.obs_count > 0 and overlaps_window(f, window=window)
        )


def merge_scope_candidates(
    facets_by_entity: Mapping[str, Sequence[Facet]], entity_dcids: Sequence[str]
) -> dict[str, ScopeFacetCandidate]:
    """Merge per-place probe facets by `facet_id` across the requested scope.

    Skip missing ids because an empty SDMX facet filter means unfiltered data. Visit places
    in `entity_dcids` order for deterministic ties. The first candidate supplies metadata.
    """
    by_place: dict[str, dict[str, list[Facet]]] = {}
    for entity in entity_dcids:
        for f in facets_by_entity.get(entity, ()):
            if f.facet_id is None:
                continue
            by_place.setdefault(f.facet_id, {}).setdefault(entity, []).append(f)
    return {
        facet_id: ScopeFacetCandidate(
            facet_id=facet_id,
            by_entity={entity: merge_facets(facets) for entity, facets in places.items()},
        )
        for facet_id, places in by_place.items()
    }


def rank_scope_candidates(
    candidates: Mapping[str, ScopeFacetCandidate],
    *,
    stat_vars: Sequence[str],
    window: RequestedWindow | None = None,
    policies: Mapping[str, FacetDefaultPolicy] | None = None,
) -> list[ScopeFacetCandidate]:
    """Keep the candidates including each declared default of `policies` some candidate
    includes (`dfo_data_tools.materialise.facets.group_facets.declared_in_pool`), narrow to candidates with a point in
    `window` (`overlaps_window`, over the places' dates when every place's facet includes
    them), then rank by `rank_pool`, led by the
    number of places each facet has a point at inside `window`
    (`ScopeFacetCandidate.breadth`), then by the window years its span covers across every
    place.

    A scope read serves one latest point per place, so coverage wins over depth: a probe over
    252 countries ranked 251/252 places (10,586 observations) above 216/252 (14,010). A
    window no candidate reaches leaves the pool whole.
    """
    pool = [c.facet for c in candidates.values()]
    ranked = rank_pool(
        pool,
        stat_vars=stat_vars,
        window=window,
        declared=declared_in_pool(policies or {}, pool),
        breadth=SeriesCounts(
            counts={c.facet_id: c.breadth(window) for c in candidates.values()},
            union_of=lambda ids: len(
                frozenset().union(*(candidates[i].places_held(window) for i in ids))
            ),
        ),
    ).ranked
    return [candidates[f.facet_id] for f in ranked if f.facet_id is not None]


def scope_served(
    lead: ScopeFacetCandidate,
    candidates: Mapping[str, ScopeFacetCandidate],
    *,
    window: RequestedWindow | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The facet ids a mint of the answer's Spec serves when it elects `lead`, each facet
    merged across every place: its selection, the facets of `candidates` sharing `lead`'s
    provenance axis value (`elected_dataset.provenance_axis`, the declared dataset's id),
    method and unit at its cadence (`dfo_data_tools.materialise.facets.facets.cadences_by_member`),
    `lead` first, as `dfo_data_tools.materialise.facets.selection.joint_matches` admits them; then the facets
    continuing the selection's observation groups in `window`, each past its place's last year
    (`dfo_data_tools.materialise.facets.facets.continuation`). Several qualifying methods rank by the places each
    facet has a point at. The continuation is empty where nothing continues the
    selection."""
    by_id = {facet_id: c.facet for facet_id, c in candidates.items()}
    facets = list(by_id.values())
    (cadence_of,) = cadences_by_member([facets])
    cadence = cadence_of.get(lead.facet_id)

    def serves(facet_id: str) -> bool:
        return at_cadence(facet_id, cadence=cadence, cadence_of=cadence_of)

    head = by_id[lead.facet_id]

    def axes(facet: Facet) -> tuple[str | None, ...]:
        return (provenance_axis(facet), facet.measurement_method, facet.unit)

    selection = [
        head,
        *(
            f
            for facet_id, f in by_id.items()
            if facet_id != lead.facet_id and serves(facet_id) and axes(f) == axes(head)
        ),
    ]
    continuing = continuation(
        selection,
        facets,
        window=window,
        serves=serves,
        breadth={c.facet_id: c.breadth(window) for c in candidates.values()},
    )
    return (
        tuple(f.facet_id for f in selection if f.facet_id is not None),
        tuple(f.facet_id for f in continuing if f.facet_id is not None),
    )


@dataclass
class RoleBulkCandidate:
    """A facet's coverage summary merged across statistical variables.

    `by_sv` keeps each `StatVar`'s role pairs separate. `pair_count` sums them, and
    `latest_date` is the latest of each pair's latest point.
    Metadata is shared by facet id in the coverage index. `lifetime` has each `StatVar`'s
    observation count, span and first observation group's end over every year under the same bound
    roles (`CoverageIndex.facet_spans`), the values a mint ranks and continues the facet by;
    it is empty for candidates built outside coverage.
    """

    facet_id: str
    by_sv: dict[str, list[RoleFacetCandidate]] = field(default_factory=dict)
    pair_count: int = 0
    latest_date: str | None = None
    provenance_id: str | None = None
    measurement_method: str | None = None
    unit: str | None = None
    observation_period: str | None = None
    lifetime: dict[str, FacetSpan] = field(default_factory=dict)


@dataclass(frozen=True)
class _NoPairs:
    """`clients.sdmx.RolePairs` with no role tuple: a facet a `StatVar` has at the bound
    roles in some year but at no pair in a read's years (`with_declared_lifetime`)."""

    def head(
        self,
        limit: int,
        *,
        first_year: int | None,
        last_year: int | None,
        with_data: bool = False,
    ) -> list[tuple[RoleTuple, int]]:
        return []

    def n_obs(self, *, first_year: int | None, last_year: int | None) -> int:
        return 0

    def facet_years(self, *, first_year: int | None, last_year: int | None) -> None:
        return None

    def n_with_data(self, *, first_year: int | None, last_year: int | None) -> int:
        return 0

    def max_n_obs(self, *, first_year: int | None, last_year: int | None) -> int:
        return 0

    def year_span(self, *, first_year: int | None, last_year: int | None) -> tuple[int, int] | None:
        return None

    def year_counts(
        self, *, first_year: int | None, last_year: int | None
    ) -> list[tuple[RoleTuple, tuple[tuple[int, int], ...]]]:
        return []

    def members_with_data(
        self, *, first_year: int | None, last_year: int | None, role: str | None = None
    ) -> frozenset[str]:
        return frozenset()

    def excluding(self, *, role: str, dcids: frozenset[str]) -> RolePairs:
        return self


_NO_PAIRS = _NoPairs()


def with_declared_lifetime(
    index: RoleFacetIndex,
    lifetime: Mapping[tuple[str, str], FacetSpan],
    *,
    declared: DeclaredPolicies,
    facet_metadata: Mapping[str, FacetMetadata],
) -> RoleFacetIndex:
    """`index`, a role index over a read's years, with each statistical variable also containing every
    facet of `lifetime`, its facets at the bound roles over every year, that includes a default
    the `StatVar` declares (`declared`) and has no pair in those years: a candidate with
    `facet_metadata`'s metadata, no pair and no member.

    A mint elects over every year's facets (`dfo_data_tools.materialise.facets.candidates.coverage_probe`), so a facet
    including the declared default wins there even when the window includes few of its points. A
    bulk election given these candidates decides whether a member includes its declared
    default over the same facets, and the window still limits the rows: such a facet serves
    none. A `StatVar` declaring nothing keeps its index as built, so its ranking reads the
    read's years alone."""
    extended = {sv: list(candidates) for sv, candidates in index.items()}
    for sv, facet_id in lifetime:
        policies = declared.get(sv)
        held = extended.get(sv)
        meta = facet_metadata.get(facet_id)
        if not policies or held is None or meta is None:
            continue
        if any(c.facet_id == facet_id for c in held):
            continue
        facet = Facet(
            obs_count=0,
            earliest_date=None,
            latest_date=None,
            facet_id=facet_id,
            provenance_id=meta.provenance_id,
            measurement_method=meta.measurement_method,
            unit=meta.unit,
        )
        (facet,) = read_as_datasets((facet,))
        if any(facet_axis_value(facet, axis) == p.resolved_ref for axis, p in policies.items()):
            held.append(
                RoleFacetCandidate(
                    facet_id=facet_id,
                    members_by_role={},
                    pair_count=0,
                    latest_date=None,
                    pairs=_NO_PAIRS,
                    provenance_id=meta.provenance_id,
                    measurement_method=meta.measurement_method,
                    unit=meta.unit,
                    scaling_factor=meta.scaling_factor,
                    observation_period=meta.observation_period,
                )
            )
    return extended


def merge_role_candidates(
    index: RoleFacetIndex,
    sv_dcids: Sequence[str],
    *,
    lifetime: Mapping[tuple[str, str], FacetSpan] | None = None,
) -> dict[str, RoleBulkCandidate]:
    """Merge candidates by facet id across the requested statistical variables, each keeping its
    statistical variables' spans from `lifetime`, keyed by `(stat_var, facet_id)`.

    Coverage rows require a facet id. The assertion checks the index schema invariant.
    """
    merged: dict[str, RoleBulkCandidate] = {}
    for sv in dict.fromkeys(sv_dcids):
        for c in index.get(sv, ()):
            assert c.facet_id is not None, "role index candidate carries no facet_id"
            candidate = merged.get(c.facet_id)
            if candidate is None:
                candidate = RoleBulkCandidate(
                    facet_id=c.facet_id,
                    provenance_id=c.provenance_id,
                    measurement_method=c.measurement_method,
                    unit=c.unit,
                    observation_period=c.observation_period,
                )
                merged[c.facet_id] = candidate
            candidate.by_sv.setdefault(sv, []).append(c)
            if lifetime is not None and (span := lifetime.get((sv, c.facet_id))) is not None:
                candidate.lifetime[sv] = span
            candidate.pair_count += c.pair_count
            if c.latest_date is not None and (
                candidate.latest_date is None or c.latest_date > candidate.latest_date
            ):
                candidate.latest_date = c.latest_date
    return merged


def role_n_obs(
    candidate: RoleBulkCandidate, *, first_year: int | None, last_year: int | None
) -> int:
    """Summed coverage observation count across every pair of `candidate`, inside
    `[first_year, last_year]`."""
    return sum(
        c.pairs.n_obs(first_year=first_year, last_year=last_year)
        for candidates in candidate.by_sv.values()
        for c in candidates
    )


def window_of(
    time_period: Sequence[str] | None, *, include: frozenset[str] = frozenset()
) -> RequestedWindow | None:
    """The year range `time_period` names, opting in to the excluded years `include`
    names, or None when the read is unwindowed."""
    if time_period is None:
        return None
    return RequestedWindow(
        kind="range",
        start_year=int(time_period[0]),
        end_year=int(time_period[-1]),
        include=include,
    )


def rank_role_candidates(
    candidates: Mapping[str, RoleBulkCandidate],
    *,
    stat_vars: Sequence[str],
    window: RequestedWindow | None,
    index_sourced: bool = False,
    policies: Mapping[str, FacetDefaultPolicy] | None = None,
) -> list[RoleBulkCandidate]:
    """The ranking of the one group a mint of `stat_vars` elects from `candidates`
    (`dfo_data_tools.materialise.facets.group_facets.rank_group`), top first: the facets whose agreement key, the
    facet id or under `index_sourced` the provenance and unit, included by the most statistical variables, each
    read over every `StatVar`'s copy (`_member_facets`), kept to those including each
    declared default of `policies` they include, narrowed to those reaching `window` and ranked
    by `rank_pool`, led by the role pairs each facet covers summed across
    the statistical variables, then the window years its span covers, then its observation count. A
    facet serving more statistical variables therefore outranks a broader one serving fewer. Every read
    plan builds `candidates` from a role index over the window's years, so each has a pair
    with data in them and the pair count is those years' count.

    The span, the observation count and the first observation group's end are the facet's over every
    year (`lifetime`, summed and widened across the statistical variables the candidate keeps), as a mint
    of the answer's Spec reads them from coverage (`dfo_data_tools.materialise.facets.candidates.coverage_probe`), so
    a bulk answer and its mint rank and continue each key on the same value: an observation group that
    ends before the window opens still marks the end of the facet's first observation group. A candidate built
    outside coverage has no lifetime: it ranks on its count inside the window and its
    latest date, with its covered years running from the window's start.

    A joined candidate (`dfo_data_tools.materialise.facets.candidates.union_count`) counts the role tuples any of its
    facets contains, read from their pairs only when the ranking forms it (`_pair_union`).
    """
    ranked = rank_group(
        _member_facets(candidates, stat_vars, window=window),
        stat_vars=stat_vars,
        window=window,
        index_sourced=index_sourced,
        policies=policies,
        breadth=_pair_breadth(candidates, window=window),
    )
    if ranked is None:
        return []
    return [candidates[f.facet_id] for f in ranked.ranked if f.facet_id is not None]


def _pair_breadth(
    candidates: Mapping[str, RoleBulkCandidate], *, window: RequestedWindow | None
) -> SeriesCounts:
    """Each facet's role pairs summed across its statistical variables (`RoleBulkCandidate.pair_count`),
    with a joined candidate's read from its facets' pairs only when a ranking forms it
    (`_pair_union`)."""
    return SeriesCounts(
        counts={c.facet_id: c.pair_count for c in candidates.values()},
        union_of=lambda ids: _pair_union([candidates[i] for i in ids], window=window),
    )


def _pair_union(candidates: Sequence[RoleBulkCandidate], *, window: RequestedWindow | None) -> int:
    """The role tuples at least one of `candidates` includes with data inside `window`, counted
    per `StatVar` and summed as `pair_count` is. Each facet's pairs are read once."""
    first, last = (window.start_year, window.end_year) if window is not None else (None, None)
    by_sv: dict[str, set[RoleTuple]] = {}
    for candidate in candidates:
        for sv, role_candidates in candidate.by_sv.items():
            held = by_sv.setdefault(sv, set())
            for c in role_candidates:
                held.update(
                    role_tuple
                    for role_tuple, _n_obs in c.pairs.head(
                        c.pair_count, first_year=first, last_year=last, with_data=True
                    )
                )
    return sum(len(held) for held in by_sv.values())


def ranked_facet(candidate: RoleBulkCandidate, *, window: RequestedWindow | None) -> Facet:
    """`candidate` as the facet `rank_pool` ranks (`rank_role_candidates`), read as a mint
    reads it (`dfo_data_tools.materialise.facets.candidates.read_as_datasets`)."""
    spans = [candidate.lifetime[sv] for sv in candidate.by_sv if sv in candidate.lifetime]
    if spans:
        obs_count = sum(span.n_obs for span in spans)
        earliest_date = str(min(span.first_year for span in spans))
        latest_date: str | None = str(max(span.last_year for span in spans))
        first_series_end: str | None = str(min(span.first_series_end for span in spans))
    else:
        first, last = (window.start_year, window.end_year) if window is not None else (None, None)
        obs_count = role_n_obs(candidate, first_year=first, last_year=last)
        earliest_date, latest_date, first_series_end = None, candidate.latest_date, None
    facet = Facet(
        facet_id=candidate.facet_id,
        provenance_id=candidate.provenance_id,
        measurement_method=candidate.measurement_method,
        unit=candidate.unit,
        obs_count=obs_count,
        earliest_date=earliest_date,
        latest_date=latest_date,
        first_series_end=first_series_end,
        observation_period=candidate.observation_period,
        # Coverage's years, whatever the facet's cadence, so no evidence that it is annual.
        dates_coarsened=True,
    )
    (read,) = read_as_datasets((facet,))
    return read


def role_continuation(
    best: RoleBulkCandidate,
    candidates: Mapping[str, RoleBulkCandidate],
    *,
    window: RequestedWindow | None,
) -> tuple[str, ...]:
    """The facet ids of `candidates` continuing `best`'s observation groups in `window`, each past its
    role tuple's last year (`dfo_data_tools.materialise.facets.facets.continuation`), each read as
    `rank_role_candidates` ranks it, as a mint of the answer's Spec continues the facet it elects. Several qualifying
    methods rank by the role pairs each facet covers. A facet continues only at `best`'s
    cadence (`dfo_data_tools.materialise.facets.facets.cadences_by_member`), read from the coverage's stated
    `observationPeriod`. Empty where nothing continues `best`."""
    facets = [ranked_facet(c, window=window) for c in candidates.values()]
    (cadence_of,) = cadences_by_member([facets])
    cadence = cadence_of.get(best.facet_id)
    continuing = continuation(
        [ranked_facet(best, window=window)],
        facets,
        window=window,
        serves=lambda facet_id: at_cadence(facet_id, cadence=cadence, cadence_of=cadence_of),
        breadth={c.facet_id: c.pair_count for c in candidates.values()},
    )
    return tuple(f.facet_id for f in continuing if f.facet_id is not None)


def select_role_candidate(
    candidates: Mapping[str, RoleBulkCandidate],
    *,
    stat_vars: Sequence[str],
    time_period: Sequence[str] | None,
    index_sourced: bool = False,
    policies: Mapping[str, FacetDefaultPolicy] | None = None,
    include: frozenset[str] = frozenset(),
) -> RoleBulkCandidate | None:
    """The facet a bulk role read serves from `candidates`: the top of
    `rank_role_candidates` over `time_period`'s window opting in to `include`, the lead of
    the members' one group.
    `plan_kinds.BulkPlan` elects through here, at build and again after a filter narrows it.
    None when `candidates` is empty."""
    ranked = rank_role_candidates(
        candidates,
        stat_vars=stat_vars,
        window=window_of(time_period, include=include),
        index_sourced=index_sourced,
        policies=policies,
    )
    return ranked[0] if ranked else None


def role_group_selection(
    candidates: Mapping[str, RoleBulkCandidate],
    *,
    stat_vars: Sequence[str],
    time_period: Sequence[str] | None,
    lead: str | None,
    index_sourced: bool = False,
    policies: Mapping[str, FacetDefaultPolicy] | None = None,
    include: frozenset[str] = frozenset(),
) -> tuple[dict[str, tuple[str, ...]], tuple[str, ...]]:
    """The one group a mint of `stat_vars` elects from `candidates`
    (`dfo_data_tools.materialise.facets.group_facets.elect_group`), over `time_period`'s window opting in to
    `include` and ranked as
    `rank_role_candidates` ranks them: each `StatVar`'s facet ids its selection serves
    (`GroupElection.selected`), the facet `lead` first where the `StatVar` contains it, and the
    populated statistical variables it leaves out (`GroupElection.unserved`), in `stat_vars` order. Under
    `index_sourced` the group is a provenance and unit, so a `StatVar` containing them under
    another method's facet id serves that facet, as its mint dispatches it, unless
    `policies` declares a method the group includes, which then serves alone. A `StatVar` the
    group serves no facet of is absent from the first."""
    window = window_of(time_period, include=include)
    group = elect_group(
        _member_facets(candidates, stat_vars, window=window),
        stat_vars=stat_vars,
        window=window,
        index_sourced=index_sourced,
        requires_provenance=False,
        policies=policies,
        breadth=_pair_breadth(candidates, window=window),
    )
    if group is None:
        return {}, ()
    selected: dict[str, tuple[str, ...]] = {}
    for member, sv in enumerate(stat_vars):
        if ids := group.selected(member):
            selected[sv] = tuple(sorted(ids, key=lambda facet_id: (facet_id != lead, facet_id)))
    return selected, tuple(stat_vars[member] for member in group.unserved)


def _member_facets(
    candidates: Mapping[str, RoleBulkCandidate],
    stat_vars: Sequence[str],
    *,
    window: RequestedWindow | None,
) -> list[list[Facet]]:
    """Each of `stat_vars`' facets as `rank_role_candidates` ranks a candidate, read over
    that `StatVar`'s pairs and lifetime alone (`_for_member`), one list per `StatVar` in
    `stat_vars` order."""
    return [
        [
            ranked_facet(_for_member(candidate, sv), window=window)
            for candidate in candidates.values()
            if sv in candidate.by_sv
        ]
        for sv in stat_vars
    ]


def _for_member(candidate: RoleBulkCandidate, sv: str) -> RoleBulkCandidate:
    """`candidate` containing `sv`'s pairs and lifetime alone, as if merged for `sv` alone (`merge_role_candidates`). A candidate of `sv` alone is returned as it is."""
    if candidate.by_sv.keys() == {sv}:
        return candidate
    held = candidate.by_sv[sv]
    return replace(
        candidate,
        by_sv={sv: held},
        pair_count=sum(c.pair_count for c in held),
        latest_date=max((c.latest_date for c in held if c.latest_date), default=None),
        lifetime={sv: candidate.lifetime[sv]} if sv in candidate.lifetime else {},
    )
