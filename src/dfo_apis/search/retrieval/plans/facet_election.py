"""Elect the facet a bulk observation preview serves across many observation groups.

Coverage runs the same elections to date a `latest` answer, so the year it names is the year the
preview reads.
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
    """A facet's coverage across a defaulted place scope, merged across statistical variables."""

    facet_id: str
    by_entity: dict[str, Facet] = field(default_factory=dict)

    @property
    def facet(self) -> Facet:
        """The facet across every place, with metadata from the first place."""
        return merge_facets(list(self.by_entity.values()))

    def breadth(self, window: RequestedWindow | None) -> int:
        return len(self.places_held(window))

    def places_held(self, window: RequestedWindow | None) -> frozenset[str]:
        return frozenset(
            entity
            for entity, f in self.by_entity.items()
            if f.obs_count > 0 and overlaps_window(f, window=window)
        )


def merge_scope_candidates(
    facets_by_entity: Mapping[str, Sequence[Facet]], entity_dcids: Sequence[str]
) -> dict[str, ScopeFacetCandidate]:
    """Merge per-place facets by `facet_id`.

    Facets with no id are skipped, because an empty SDMX facet filter means unfiltered data. Places
    are visited in `entity_dcids` order so ties are deterministic.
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
    """Rank scope candidates by the places each covers, then by the window years it spans. Where
    some candidate has a declared default, only those with it are ranked.

    Coverage wins over depth because a scope read serves one latest point per place. A window no
    candidate reaches leaves the pool whole.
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
    """The facet ids a mint of the answer's Spec serves when it elects `lead`: the selection, `lead`
    first, and the facets continuing its observation groups.
    """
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
    """A facet's coverage merged across statistical variables.

    `lifetime` spans every year under the same bound roles and is what a mint ranks by; it is empty
    for candidates built outside coverage.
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
    """No role pairs: the facet has data in some year but none in the read's years."""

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
    """`index` plus, for each variable, the facets over every year that include its declared default
    but have no pair in the read's years.

    A mint elects over every year's facets, so such a default wins there even with few points in the
    window. The added facet serves no rows.
    """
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
    return sum(
        c.pairs.n_obs(first_year=first_year, last_year=last_year)
        for candidates in candidate.by_sv.values()
        for c in candidates
    )


def window_of(
    time_period: Sequence[str] | None, *, include: frozenset[str] = frozenset()
) -> RequestedWindow | None:
    """The year range `time_period` names, or None when the read is unwindowed."""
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
    """Rank the facets of the one group a mint of `stat_vars` elects, top first.

    The facets served by the most variables come first, ahead of any broader one serving fewer.
    Span, observation count and first group's end are taken over every year (`lifetime`), as a mint
    reads them, so a bulk answer and its mint rank on the same values. A candidate with no lifetime
    ranks on the window alone.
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
    return SeriesCounts(
        counts={c.facet_id: c.pair_count for c in candidates.values()},
        union_of=lambda ids: _pair_union([candidates[i] for i in ids], window=window),
    )


def _pair_union(candidates: Sequence[RoleBulkCandidate], *, window: RequestedWindow | None) -> int:
    """The role tuples at least one of `candidates` has data for inside `window`."""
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
        # Coverage gives years whatever the facet's cadence, so they are no evidence that it is
        # annual.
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
    """The facet ids continuing `best`'s observation groups, at its cadence only, as a mint
    continues the facet it elects.
    """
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
    """The top-ranked candidate, or None when `candidates` is empty."""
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
    """The facet ids each variable serves from the one group a mint elects, `lead` first, and the
    populated variables the group leaves out.

    Under `index_sourced` the group is a provenance and unit, so a variable serves them under
    another method's facet id, unless a declared method applies.
    """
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
    return [
        [
            ranked_facet(_for_member(candidate, sv), window=window)
            for candidate in candidates.values()
            if sv in candidate.by_sv
        ]
        for sv in stat_vars
    ]


def _for_member(candidate: RoleBulkCandidate, sv: str) -> RoleBulkCandidate:
    """`candidate` with `sv`'s pairs and lifetime alone."""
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
