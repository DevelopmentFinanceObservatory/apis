from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import partial, reduce
from itertools import chain
from threading import Lock
from typing import TYPE_CHECKING, Literal, Protocol, final

from dfo_spec_kit.units import Money, UnpricedMoney, parse_unit

from dfo_analysis_engine.run.anchor import SharedYear, shared_year
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.facets import earliest_date as _earliest
from dfo_data_tools.datacommons.graph.wire.facets import latest_date as _latest
from dfo_data_tools.datacommons.graph.wire.records import ProvenanceRefresh
from dfo_data_tools.datacommons.sdmx.query import Among, ContainedIn, EntityFilter
from dfo_data_tools.indexes.binding.catalogue import (
    BOUND,
    UnUnserved,
    current_source_scope,
    current_unit_hold_key,
    record_un_read_failure,
)
from dfo_data_tools.indexes.code_index.model.shared import dataset_of
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import known_wrong
from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, FacetCoverage, Role
from dfo_data_tools.indexes.series_coverage.facets import FacetCandidate as _CoverageFacetCandidate
from dfo_data_tools.indexes.series_coverage.facets import (
    facet_candidates as _coverage_facet_candidates,
)
from dfo_data_tools.indexes.series_coverage.facets import (
    rank_candidates as _coverage_rank_candidates,
)
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.indexes.source_facts.member_folds import (
    member_set_digest,
    members_of,
    members_revision,
    newest_refresh,
    refresh_nodes,
)
from dfo_data_tools.indexes.source_facts.served_periods import facet_cut
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.place_scope import DefaultPlaceScope, scope_of_places
from dfo_data_tools.materialise.vocabulary.errors import (
    DatasetDisagreementError,
    FacetNotAvailableError,
    MaterialisationUsageError,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow

if TYPE_CHECKING:
    from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.materialise.run.request import MaterialisationRequest


STAT_VAR_REF_PREFIX = "dcid:"


# Default for a `StatVar` with no `observationProperties` arc.
_SUBJECT_ROLE = "observationAbout"


SUBJECT_ROLE_ONLY: tuple[str, ...] = (_SUBJECT_ROLE,)


FACET_AXES: tuple[str, ...] = ("provenance", "measurementMethod", "unit")


_PROVENANCE_REFRESH_PROPERTIES: tuple[str, ...] = ("lastDataRefreshDate",)


# Fallback when the graph declares no axis default.
DEPLOYMENT_FACET_POLICY = "dfo/facet-policy/most-observations"


DEPLOYMENT_FACET_POLICY_VERSION = "1"


AXIS_FIELDS: dict[str, str] = {
    "provenance": "provenance_id",
    "measurementMethod": "measurement_method",
    "unit": "unit",
}


# Defined here because `group_facets`, which also applies this cap, imports this module.
MAX_ALTERNATIVES_PER_ISSUE = 10


# Caps summed distinct `StatVar` and entity pairs across subject-only scope groups. A supported
# shared scope of 100 members x 1,024 entities fits below it.
MAX_COLLECTION_PROBE_PAIRS = 200_000


def unit_currency_code(ref: str | None) -> str | None:
    if ref is None:
        return None
    value = parse_unit(ref)
    return value.currency if isinstance(value, Money | UnpricedMoney) else None


def nominal_currency(ref: str | None) -> str | None:
    """The currency a conversion starts from. A unit in constant prices or any non-money unit has
    none, so a unit request over it raises `NonCurrencyUnitError`.
    """
    if ref is None:
        return None
    value = parse_unit(ref)
    if isinstance(value, UnpricedMoney) or (isinstance(value, Money) and value.prices == "current"):
        return value.currency
    return None


@dataclass(frozen=True)
class UnitRequest:
    """`currency` is an ISO 4217 code or spec role key. `prices` is `current` or `constant`, the
    latter with `base_year`. The identity core validates the pairing.
    """

    currency: str
    prices: Literal["current", "constant"]
    base_year: int | None = None


@dataclass(frozen=True)
class NationalCurrency:
    """The unit ask for each entity's currency: at each entity `role` binds, the facets
    whose unit is the one currency the graph's `nationalCurrencyOf` names for it, served as
    published. Mirrors the identity core's `national_currency` member."""

    role: Literal["observationAbout", "origin", "destination"]


@dataclass(frozen=True)
class FacetBinding:
    """One `scope.facets` axis. A `bound` `ref` of `None` means the facets that declare no value on
    the axis, and selection trusts a string `ref`, so callers must validate it.
    """

    state: Literal["bound", "unbound", "request", "national_currency"]
    ref: str | None = None
    request: UnitRequest | None = None
    national_currency: NationalCurrency | None = None

    def __post_init__(self) -> None:
        if self.state in ("request", "national_currency") and self.ref is not None:
            raise MaterialisationUsageError(
                f"a {self.state}-state facet binding cannot carry a ref"
            )
        if (self.state == "request") != (self.request is not None):
            raise MaterialisationUsageError(
                "a facet binding carries a request exactly when its state is 'request', "
                f"got state {self.state!r}"
            )
        if (self.state == "national_currency") != (self.national_currency is not None):
            raise MaterialisationUsageError(
                "a facet binding carries national_currency exactly when its state is "
                f"'national_currency', got state {self.state!r}"
            )


@dataclass(frozen=True)
class ElectedDataset:
    """The dataset elected for an index-resolved family, as one member includes it.

    `provenance` is the dataset's id, `provenances` its member provenances, and
    `recorded_provenances` those of every dataset the code index records the member under.
    """

    provenance: str
    provenances: tuple[str, ...]
    recorded_provenances: tuple[str, ...]

    @classmethod
    def of(
        cls,
        dataset: str,
        *,
        recorded: Iterable[str],
        provenances_of: Callable[[str], Sequence[str]],
    ) -> ElectedDataset:
        return cls(
            provenance=dataset,
            provenances=tuple(provenances_of(dataset)),
            recorded_provenances=tuple(
                dict.fromkeys(
                    p for recorded_dataset in recorded for p in provenances_of(recorded_dataset)
                )
            ),
        )

    def publishes(self, provenance_id: str | None) -> bool:
        """A mint and a Search read plan both filter by this before ranking, so they elect within
        one dataset.
        """
        return provenance_id in self.provenances

    def published[C: DatasetCandidate](self, stat_var: str, candidates: Iterable[C]) -> list[C]:
        """The `candidates` of member `stat_var` this dataset publishes, in order.

        Raises `DatasetDisagreementError` when none is this dataset's and a candidate includes a
        provenance outside the datasets the code index records for the member. It does not raise
        when the catalogue's source scope admits none of this dataset's members: the member is then
        unpopulated. A mint and Search both filter through this method, so both refuse the same
        members.
        """
        candidates = list(candidates)
        kept = [c for c in candidates if self.publishes(c.provenance_id)]
        if not any(c.facet_id is not None for c in kept):
            unrecorded = sorted(
                {
                    c.provenance_id
                    for c in candidates
                    if c.facet_id is not None
                    and c.provenance_id is not None
                    and c.provenance_id not in self.recorded_provenances
                }
            )
            scope = current_source_scope()
            if unrecorded and (scope is None or not scope.isdisjoint(self.provenances)):
                raise DatasetDisagreementError(
                    f"{stat_var!r} is a member of dataset {self.provenance!r}, and the "
                    f"code index records it under {list(self.recorded_provenances)!r}; its "
                    f"observations at the bound entities are published by {unrecorded!r} alone",
                    dataset=self.provenance,
                    stat_var=stat_var,
                )
        return kept


def read_as_datasets(candidates: Iterable[Facet]) -> list[Facet]:
    """Stamp each facet of a declared dataset's member provenance with the dataset's id.

    Every reader of the provenance axis then reads the dataset, whatever an election selects.

    Raises:
        dfo_data_tools.indexes.binding.release.ReleaseNotBound: no graph release is bound.
    """
    read: list[Facet] = []
    for candidate in candidates:
        provenance = candidate.provenance_id
        dataset = provenance if provenance is None else dataset_of(provenance)
        if dataset != provenance and candidate.dataset_id != dataset:
            candidate = replace(candidate, dataset_id=dataset)
        read.append(candidate)
    return read


class DatasetCandidate(Protocol):
    @property
    def facet_id(self) -> str | None: ...

    @property
    def provenance_id(self) -> str | None: ...


def dataset_candidates(request: MaterialisationRequest, candidates: Sequence[Facet]) -> list[Facet]:
    """The candidates the request's elected dataset publishes, or all without one.

    Selection reads only these, so a member with no candidate under the dataset is unpopulated.
    Raises `DatasetDisagreementError` as `ElectedDataset.published` does.
    """
    read = read_as_datasets(candidates)
    dataset = request.dataset
    if dataset is None:
        return read
    return dataset.published(request.stat_var, read)


@dataclass(frozen=True)
class RankedValue:
    """`places`, `years` and `observations` are those of the best-ranked facet with the value.
    `places` and `years` are `None` when the election did not rank by them.
    """

    ref: str | None
    places: int | None
    years: int | None
    observations: int

    def as_trace_entry(self) -> dict[str, object]:
        return {
            "ref": self.ref,
            "places": self.places,
            "years": self.years,
            "observations": self.observations,
        }


def bound_roles_for_coverage(
    role_bindings: Mapping[str, EntityFilter], *, coverage: CoverageIndex, stat_var: str
) -> BoundRoles | None:
    """`None` when `stat_var` has no `RoleNames` entry. `ContainedIn` is unbound because expanding
    it needs a graph read. This copy keeps `materialise` independent of `datasets_api`.
    """
    names = coverage.role_names.get(stat_var)
    if names is None:
        return None
    bound: dict[Role, frozenset[str]] = {}
    for role, declared_role in (("donor", names.donor), ("recipient", names.recipient)):
        refs = role_bindings.get(declared_role)
        if refs is None or isinstance(refs, ContainedIn):
            continue
        bound[role] = frozenset(refs.members if isinstance(refs, Among) else refs)
    return bound


def _by_bound_roles(
    stat_vars: Iterable[str], role_bindings: Mapping[str, EntityFilter], *, coverage: CoverageIndex
) -> list[tuple[BoundRoles, list[str]]]:
    """A variable without `RoleNames` is left out."""
    groups: dict[frozenset[tuple[Role, frozenset[str]]], tuple[BoundRoles, list[str]]] = {}
    for stat_var in dict.fromkeys(stat_vars):
        bound = bound_roles_for_coverage(role_bindings, coverage=coverage, stat_var=stat_var)
        if bound is not None:
            groups.setdefault(frozenset(bound.items()), (bound, []))[1].append(stat_var)
    return list(groups.values())


def facet_from_coverage_candidate(candidate: _CoverageFacetCandidate) -> Facet:
    """`dates` are the years with data, so `overlaps_window` tests the points within a window.
    `observation_period` is from facet metadata, as year-grain dates cannot tell quarterly from
    annual. Four-digit years sort lexically through 9999.
    """
    return Facet(
        dates=tuple(str(year) for year in candidate.years),
        facet_id=candidate.facet_id,
        provenance_id=candidate.provenance_id,
        measurement_method=candidate.measurement_method,
        unit=candidate.unit,
        obs_count=candidate.n_obs,
        earliest_date=str(candidate.first_year),
        latest_date=str(candidate.last_year),
        first_series_end=(
            None
            if candidate.first_series_end in (None, candidate.last_year)
            else str(candidate.first_series_end)
        ),
        scaling_factor=candidate.scaling_factor,
        observation_period=candidate.observation_period,
        dates_coarsened=True,
    )


def role_bearing_facets(
    *,
    stat_var: str,
    role_bindings: Mapping[str, EntityFilter],
    coverage: CoverageIndex,
    first_year: int | None = None,
    last_year: int | None = None,
) -> list[Facet] | None:
    """Ranked facets for the rows the current request can serve, or `None` without `RoleNames`.

    A role that `role_bindings` omits stays open. Use `role_bearing_facet_candidates` to validate a
    replacement facet pin.
    """
    bound = bound_roles_for_coverage(role_bindings, coverage=coverage, stat_var=stat_var)
    if bound is None:
        return None
    return bound_coverage_facets(
        stat_var=stat_var,
        bound=bound,
        coverage=coverage,
        first_year=first_year,
        last_year=last_year,
    )


def role_bearing_facet_candidates(
    *,
    stat_var: str,
    role_bindings: Mapping[str, EntityFilter],
    coverage: CoverageIndex,
    first_year: int | None = None,
    last_year: int | None = None,
) -> list[Facet] | None:
    """Facet choices that can validate a role-bearing request.

    Unlike `role_bearing_facets`, they ignore any current provenance pin and observation group
    precedence, since a choice can replace that pin.
    """
    bound = bound_roles_for_coverage(role_bindings, coverage=coverage, stat_var=stat_var)
    if bound is None:
        return None
    return bound_coverage_facets(
        stat_var=stat_var,
        bound=bound,
        coverage=coverage,
        first_year=first_year,
        last_year=last_year,
        facet_candidates=True,
    )


def role_bearing_facet_candidates_of(
    *,
    stat_vars: Sequence[str],
    role_bindings: Mapping[str, EntityFilter],
    coverage: CoverageIndex,
    first_year: int | None = None,
    last_year: int | None = None,
    include: frozenset[str] | None = None,
) -> dict[str, list[Facet]]:
    """`role_bearing_facet_candidates` of each variable, in one pass per set of bound roles.

    A variable without `RoleNames` is left out. With `include`, each facet has only the years a read
    opting in to it serves.
    """
    found: dict[str, list[Facet]] = {}
    for bound, members in _by_bound_roles(stat_vars, role_bindings, coverage=coverage):
        facets_by_variable = {
            variable_coverage.variable: variable_coverage.facets
            for variable_coverage in coverage.filter_facet_candidates(
                variables=members,
                bound=bound,
                first_year=first_year,
                last_year=last_year,
                include=include,
            )
        }
        for stat_var in members:
            found[stat_var] = _ranked_coverage_facets(
                facets_by_variable.get(stat_var, ()), metadata=coverage.facet_metadata
            )
    return {stat_var: found[stat_var] for stat_var in dict.fromkeys(stat_vars) if stat_var in found}


def role_bearing_facet_candidates_by_donor(
    *, stat_vars: Sequence[str], donors: Sequence[str], coverage: CoverageIndex
) -> dict[str, dict[str, list[Facet]]]:
    """Facet choices with each donor bound alone to the provider role, in one grouped pass.

    A variable and provider with no rows, and any variable without a provider role, map to `[]`.
    """
    found = coverage.pair_facet_candidates(
        variables=stat_vars,
        bound={"donor": frozenset(donors)},
        pair_roles=("donor",),
        facet_candidates=True,
    )
    by_donor: dict[str, dict[str, list[Facet]]] = {
        stat_var: {donor: [] for donor in donors} for stat_var in stat_vars
    }
    for (stat_var, (donor,)), facet_coverage in found.items():
        candidates = _coverage_facet_candidates(facet_coverage, metadata=coverage.facet_metadata)
        ranked = _coverage_rank_candidates(candidates)
        by_donor[stat_var][donor] = [facet_from_coverage_candidate(c) for c in ranked]
    return by_donor


def bound_coverage_facets(
    *,
    stat_var: str,
    bound: BoundRoles,
    coverage: CoverageIndex,
    first_year: int | None = None,
    last_year: int | None = None,
    facet_candidates: bool = False,
) -> list[Facet]:
    """With `facet_candidates`, the candidates that validate a facet pin, not the rows a read
    serves.
    """
    coverage_filter = (
        coverage.filter_facet_candidates if facet_candidates else coverage.filter_candidates
    )
    variable_coverage = coverage_filter(
        variables=[stat_var], bound=bound, first_year=first_year, last_year=last_year
    )
    facet_coverage = variable_coverage[0].facets if variable_coverage else ()
    return _ranked_coverage_facets(facet_coverage, metadata=coverage.facet_metadata)


def bound_coverage_facets_of(
    *, stat_vars: Sequence[str], bound: BoundRoles, coverage: CoverageIndex
) -> dict[str, list[Facet]]:
    facets_by_variable = {
        variable_coverage.variable: variable_coverage.facets
        for variable_coverage in coverage.filter_candidates(variables=stat_vars, bound=bound)
    }
    return {
        stat_var: _ranked_coverage_facets(
            facets_by_variable.get(stat_var, ()), metadata=coverage.facet_metadata
        )
        for stat_var in stat_vars
    }


def _ranked_coverage_facets(
    facet_coverage: Sequence[FacetCoverage], *, metadata: Mapping[str, FacetMetadata]
) -> list[Facet]:
    candidates = _coverage_facet_candidates(facet_coverage, metadata=metadata)
    return [facet_from_coverage_candidate(c) for c in _coverage_rank_candidates(candidates)]


def coverage_probe(*, stat_var: str, bound: BoundRoles, coverage: CoverageIndex) -> MemberProbe:
    """A mint and a Search read plan both probe here, so both rank the same candidates by the same
    counts.
    """
    return _coverage_probes(stat_vars=[stat_var], bound=bound, coverage=coverage)[stat_var]


def _coverage_probes(
    *, stat_vars: Sequence[str], bound: BoundRoles, coverage: CoverageIndex
) -> dict[str, MemberProbe]:
    """Under a source scope each count is read when asked for, as the scope then decides its rows."""
    counted: dict[tuple[int | None, int | None], dict[str, dict[str, int]]] = {}

    def series_counts(stat_var: str, first: int | None, last: int | None) -> dict[str, int]:
        if current_source_scope() is not None:
            return coverage.series_counts(
                variables=[stat_var], bound=bound, first_year=first, last_year=last
            )[stat_var]
        found = counted.get((first, last))
        if found is None:
            found = counted[first, last] = coverage.series_counts(
                variables=stat_vars, bound=bound, first_year=first, last_year=last
            )
        return found[stat_var]

    def breadth(stat_var: str, window: RequestedWindow | None) -> SeriesCounts:
        first, last = (
            (window.start_year, window.end_year)
            if window is not None and window.kind == "range"
            else (None, None)
        )
        return SeriesCounts(
            counts=series_counts(stat_var, first, last),
            union_of=lambda ids: coverage.union_series_count(
                variable=stat_var, facet_ids=ids, bound=bound, first_year=first, last_year=last
            ),
        )

    def admission(stat_var: str) -> CoverageAdmission:
        admitted_pairs = coverage.admitted_pairs(variable=stat_var, bound=bound)
        if admitted_pairs is None:
            return CoverageAdmission()
        return CoverageAdmission(
            pairs_by_facet=admitted_pairs, role_names=coverage.role_names[stat_var]
        )

    facets = bound_coverage_facets_of(stat_vars=stat_vars, bound=bound, coverage=coverage)
    return {
        stat_var: MemberProbe(
            candidates=tuple(facets[stat_var]),
            admission=admission(stat_var),
            breadth=partial(breadth, stat_var),
        )
        for stat_var in stat_vars
    }


def role_bearing_probe(
    *, stat_var: str, role_bindings: Mapping[str, EntityFilter], coverage: CoverageIndex
) -> MemberProbe:
    """A `StatVar` without `RoleNames` has no candidates."""
    return role_bearing_probes(
        stat_vars=[stat_var], role_bindings=role_bindings, coverage=coverage
    )[stat_var]


def role_bearing_probes(
    *, stat_vars: Sequence[str], role_bindings: Mapping[str, EntityFilter], coverage: CoverageIndex
) -> dict[str, MemberProbe]:
    probes = {
        stat_var: MemberProbe(candidates=(), admission=CoverageAdmission())
        for stat_var in stat_vars
    }
    for bound, members in _by_bound_roles(stat_vars, role_bindings, coverage=coverage):
        probes |= _coverage_probes(stat_vars=members, bound=bound, coverage=coverage)
    return probes


class BreadthUnread(Enum):
    """A single-place probe's whole-variable breadth the reader could not read
    (`PendingBreadth.resolve`). Either way the tie skips it, and only a tie it would have
    decided acts on it (`rank_candidates`). Where several variables' breadths are summed, the
    first unread status present in declaration order wins."""

    DEFECT = "defect"
    """The profile raised for a reason other than a failed read. A mint refuses, and a retry would
    fail alike.
    """
    UNREAD = "unread"
    """The read failed in a way a later one can answer. A mint refuses, and a retry reads again."""
    FALLBACK = "fallback"
    """For Search, which stores nothing: the tie falls to the unit's name."""


type ReadBreadth = Mapping[str, int] | BreadthUnread

type VariableBreadth = Mapping[str, int] | BreadthUnread | PendingBreadth | None
"""`None` when no breadth applies."""


type SeriesBreadth = Callable[[RequestedWindow | None], Mapping[str, int]]
"""The places, or role tuples, at which each facet has a point under a window."""


@final
@dataclass(frozen=True, eq=False, slots=True)
class SeriesCounts(Mapping[str, int]):
    """`union` counts the groups covered by any of several facet ids, which a joined candidate ranks
    on.
    """

    counts: Mapping[str, int]
    union_of: Callable[[frozenset[str]], int]
    _unions: dict[frozenset[str], int] = field(default_factory=dict, repr=False)

    def __getitem__(self, facet_id: str) -> int:
        return self.counts[facet_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self.counts)

    def __len__(self) -> int:
        return len(self.counts)

    def union(self, facet_ids: frozenset[str]) -> int:
        found = self._unions.get(facet_ids)
        if found is None:
            found = self._unions[facet_ids] = self.union_of(facet_ids)
        return found


def union_count(counts: Mapping[str, int], facet_ids: Iterable[str]) -> int:
    """Count observation groups across `facet_ids`.

    Raises:
        TypeError: `counts` is a plain mapping, which cannot count the overlap of several facets
            with observation groups.
    """
    held = frozenset(f for f in facet_ids if counts.get(f, 0) > 0)
    if len(held) <= 1:
        return sum(counts[f] for f in held)
    if not isinstance(counts, SeriesCounts):
        raise TypeError(
            f"counting the series {sorted(held)} hold together needs SeriesCounts, "
            f"not {type(counts).__name__}"
        )
    return counts.union(held)


def summed_counts(members: Sequence[Mapping[str, int]]) -> SeriesCounts:
    """A union sums each member's union separately."""
    total: dict[str, int] = {}
    for member in members:
        for facet_id, count in member.items():
            total[facet_id] = total.get(facet_id, 0) + count
    return SeriesCounts(
        counts=total, union_of=lambda ids: sum(union_count(member, ids) for member in members)
    )


@dataclass(frozen=True)
class PlaceAdmission:
    """The places at which origin admission passed each facet id, for one subject-only `StatVar`.

    A fetched row serves only when its `facetId` was admitted at its `observationAbout`.
    """

    places_by_facet: Mapping[str, frozenset[str]]


@dataclass(frozen=True)
class CoverageAdmission:
    """Admission for a role-bearing `StatVar`.

    `pairs_by_facet=None` serves every row. A source-scoped probe lists the admitted provider and
    recipient pairs, so an SDMX response cannot serve another pair with the same facet.
    """

    pairs_by_facet: Mapping[str, frozenset[tuple[str, str]]] | None = None
    role_names: RoleNames | None = None


RowAdmission = PlaceAdmission | CoverageAdmission


@dataclass(frozen=True)
class MemberProbe:
    """One member's facet candidates across the bound places or role tuples, with their admission.

    `places` are those the fetch names when the request binds none, and `every_place` is false when
    they fall back to the countries with data. `settled` is false when that fallback was this
    request's alone. `variable_breadth` breaks a tie before the unit, and is set only for a probe of
    one bound place. `by_place` is filled only for a subject-only probe.
    """

    candidates: tuple[Facet, ...]
    admission: RowAdmission
    places: tuple[str, ...] = ()
    every_place: bool = True
    breadth: SeriesBreadth | None = field(default=None, compare=False)
    variable_breadth: VariableBreadth = field(default=None, compare=False)
    by_place: Mapping[str, tuple[Facet, ...]] = field(default_factory=dict, compare=False)
    settled: bool = field(default=True, compare=False)

    def breadth_in(self, window: RequestedWindow | None) -> Mapping[str, int] | None:
        return self.breadth(window) if self.breadth is not None else None

    @property
    def scope(self) -> DefaultPlaceScope:
        return DefaultPlaceScope(
            places=self.places, every_place=self.every_place, settled=self.settled
        )


NO_SUBJECT_PROBE = MemberProbe(candidates=(), admission=PlaceAdmission(places_by_facet={}))


class VariableBreadthReader(Protocol):
    """A variable whose breadth cannot be read in time is left out, and one whose profile raised for
    another reason maps to `BreadthUnread.DEFECT`.
    """

    def __call__(
        self, stat_vars: Sequence[str], *, deadline: float | None
    ) -> Mapping[str, Mapping[str, int] | BreadthUnread]: ...


type _AdmissionKey = tuple[frozenset[str] | None, str | None]


def _admission_key() -> _AdmissionKey:
    """A request can read a variable under several source scopes, which count different facets."""
    return current_source_scope(), current_unit_hold_key()


class _BreadthReads:
    """One binding's whole-variable breadths, each read at most once per admission.

    Failures are kept too, so a request starts at most one profile flight per variable and
    admission.
    """

    def __init__(self, reader: VariableBreadthReader, *, refuse_unread: bool) -> None:
        self._reader = reader
        self._refuse_unread = refuse_unread
        self._lock = Lock()
        self._read: dict[tuple[_AdmissionKey, str], ReadBreadth] = {}
        self._pending: dict[tuple[_AdmissionKey, str], PendingBreadth] = {}

    def pending(self, stat_var: str, *, deadline: float | None) -> PendingBreadth:
        key = (_admission_key(), stat_var)
        with self._lock:
            found = self._pending.get(key)
            if found is None:
                found = self._pending[key] = PendingBreadth(
                    stat_vars=(stat_var,),
                    reads=self,
                    deadline=deadline,
                    under=key[0],
                    catalogue=BOUND.get(),
                )
            return found

    def read(self, breadth: PendingBreadth) -> list[ReadBreadth]:
        """Reads under the catalogue each breadth was probed under."""
        under, stat_vars = breadth.under, breadth.stat_vars
        with self._lock:
            missing = [sv for sv in dict.fromkeys(stat_vars) if (under, sv) not in self._read]
        if missing:
            token = BOUND.set(breadth.catalogue)
            try:
                found = self._reader(missing, deadline=breadth.deadline)
            finally:
                BOUND.reset(token)
            with self._lock:
                for stat_var in missing:
                    self._read.setdefault((under, stat_var), self._outcome(found.get(stat_var)))
        with self._lock:
            return [self._read[under, sv] for sv in stat_vars]

    def known(self, breadth: PendingBreadth) -> list[ReadBreadth]:
        """Reads nothing."""
        with self._lock:
            return [
                self._read.get((breadth.under, sv), BreadthUnread.UNREAD)
                for sv in breadth.stat_vars
            ]

    def end(self) -> None:
        """Breaks the reference cycle, so the breadths and catalogue are freed with the request."""
        with self._lock:
            self._pending.clear()

    def unread(self) -> BreadthUnread:
        return BreadthUnread.UNREAD if self._refuse_unread else BreadthUnread.FALLBACK

    def _outcome(self, found: Mapping[str, int] | BreadthUnread | None) -> ReadBreadth:
        if isinstance(found, Mapping):
            return found
        if self._refuse_unread and found is BreadthUnread.DEFECT:
            return found
        return self.unread()


@final
@dataclass(frozen=True, eq=False, slots=True)
class PendingBreadth:
    """The whole breadth of `stat_vars`, read only when an election ties on every earlier key.

    It compares by identity. `under` and `catalogue` are those bound at the probe, so an election
    after a unit filter or source scope has ended ranks the facets the probe admitted.
    """

    stat_vars: tuple[str, ...]
    reads: _BreadthReads
    deadline: float | None
    under: _AdmissionKey
    catalogue: Catalogue | None

    def resolve(self) -> ReadBreadth:
        """`DEFECT` takes precedence over `UNREAD` when any variable's read failed."""
        return _summed_breadth(self.reads.read(self))

    def known(self) -> Mapping[str, int] | Literal[BreadthUnread.UNREAD]:
        """Reads nothing."""
        found = _summed_breadth(self.reads.known(self))
        return found if isinstance(found, Mapping) else BreadthUnread.UNREAD


def _summed_breadth(found: Sequence[ReadBreadth]) -> ReadBreadth:
    for unread in BreadthUnread:
        if unread in found:
            return unread
    if len(found) == 1:
        return found[0]
    read = [breadth for breadth in found if isinstance(breadth, Mapping)]
    assert len(read) == len(found)
    return summed_counts(read)


def joined_breadth(breadths: Sequence[VariableBreadth]) -> VariableBreadth:
    """Sum several variables' breadths for a group's tie.

    Any `BreadthUnread` wins (`DEFECT`, `UNREAD`, then `FALLBACK`). Breadths pending under one
    admission join into one read; pending ones under different admissions count different facets, so
    they are treated as a failed read. A member without a breadth gives `None`.
    """
    for unread in BreadthUnread:
        if any(breadth is unread for breadth in breadths):
            return unread
    if not breadths:
        return None
    pending = [b for b in breadths if isinstance(b, PendingBreadth)]
    if len(pending) == len(breadths) and len({id(b.reads) for b in pending}) == 1:
        if len({b.under for b in pending}) > 1:
            return pending[0].reads.unread()
        return replace(
            pending[0], stat_vars=tuple(chain.from_iterable(b.stat_vars for b in pending))
        )
    read = [b for b in breadths if isinstance(b, Mapping)]
    return _summed_breadth(read) if len(read) == len(breadths) else None


@dataclass(frozen=True, slots=True)
class _BreadthBinding:
    reads: _BreadthReads
    on_fallback: Callable[[], None] | None


VARIABLE_BREADTH: ContextVar[_BreadthBinding | None] = ContextVar(
    "materialise_variable_breadth", default=None
)


@contextmanager
def bound_variable_breadth(
    reader: VariableBreadthReader | None,
    *,
    refuse_unread: bool,
    on_fallback: Callable[[], None] | None = None,
) -> Generator[None]:
    """Bind `reader` for the block, so a probe of one place can read its variable's whole breadth.

    `refuse_unread` is for a caller that stores its election: a needed breadth that could not be
    read raises `VariableBreadthUnreadError`, transient only for `UNREAD`. Without it the election
    falls to the unit's name and calls `on_fallback` in the context it ranks in. With no reader
    bound, a single-place tie falls to the unit's name.
    """
    reads = None if reader is None else _BreadthReads(reader, refuse_unread=refuse_unread)
    token = VARIABLE_BREADTH.set(
        None if reads is None else _BreadthBinding(reads=reads, on_fallback=on_fallback)
    )
    try:
        yield
    finally:
        VARIABLE_BREADTH.reset(token)
        if reads is not None:
            reads.end()


def read_variable_breadths(
    stat_vars: Sequence[str], *, places: Sequence[str], deadline: float | None
) -> Mapping[str, PendingBreadth]:
    """Pending breadths for a request that binds exactly one place, with a reader bound; else empty.

    Nothing is read here.
    """
    binding = VARIABLE_BREADTH.get()
    if binding is None or len(places) != 1:
        return {}
    return {
        bare: binding.reads.pending(bare, deadline=deadline)
        for bare in dict.fromkeys(sv.removeprefix(STAT_VAR_REF_PREFIX) for sv in stat_vars)
    }


def admitted_candidates(
    candidates: Sequence[Facet], candidate_filter: Callable[[Facet], bool] | None
) -> list[Facet]:
    """A filter that admits none of a non-empty probe raises `FacetNotAvailableError`."""
    if candidate_filter is None or not candidates:
        return list(candidates)
    admitted = [c for c in candidates if candidate_filter(c)]
    if not admitted:
        raise FacetNotAvailableError(
            "no probed facet satisfies the request's facet filter", facet_pointer="/facets"
        )
    return admitted


def reads_dates(window: RequestedWindow | None) -> bool:
    """Dates are read only for a range window and a `latest` window whose places share a year, the
    ones judged by dates.
    """
    if window is None:
        return False
    return window.kind == "range" or (window.shared and window.recorded is None)


def shared_latest_year(
    series: Mapping[tuple[str, str], Iterable[Facet]], *, include: frozenset[str] = frozenset()
) -> SharedYear | None:
    """The latest year the named places share, by the facets dispatched for each `(variable,
    place)`.

    A year whose rows are cut, or whose figure a build refuses as known wrong, counts for no place.
    `None` where a facet's dates are not all read or one is no calendar year, or no year qualifies.
    """
    lines: dict[tuple[str, str], set[int]] = {}
    refused = False
    for key, facets in series.items():
        years = lines.setdefault(key, set())
        variable, place = (each.removeprefix(STAT_VAR_REF_PREFIX) for each in key)
        wrong = known_wrong("refuse").get(variable, {}).get(place, ())
        for facet in facets:
            if not facet.obs_count:
                continue
            if not facet.dates or not facet.dates_complete:
                return None
            cut = facet_cut(
                source=facet.dataset_id or facet.provenance_id,
                method=facet.measurement_method,
                include=include,
            )
            for date in facet.dates:
                if len(date) != 4 or not date.isdigit():
                    return None
                if int(date) in wrong:
                    refused = True
                elif cut(date) == date:
                    years.add(int(date))
    found = shared_year(lines)
    left = set[int]().union(*lines.values())
    return SharedYear(max(left)) if found is None and refused and left else found


def merge_facets_by_series(
    by_series: Mapping[str, Sequence[Facet]], series: Sequence[str]
) -> list[Facet]:
    """`observation_period` comes from the first observation group in `series` order."""
    grouped: dict[str | None, list[Facet]] = {}
    for key in series:
        for facet in by_series.get(key, []):
            grouped.setdefault(facet.facet_id, []).append(facet)
    return [merge_facets(facets) for facets in grouped.values()]


def entity_filter_key(role_bindings: Mapping[str, EntityFilter]) -> tuple[object, ...]:
    """Order-preserving scope key. SDMX applies each `c[role]` filter to every variable in a
    request, so members with different scopes cannot share one.
    """

    def _filter_key(filt: EntityFilter) -> tuple[object, ...]:
        if isinstance(filt, ContainedIn):
            return ("contained_in", filt.parent, filt.child_type)
        if isinstance(filt, Among):
            return ("dcids", filt.members)
        return ("dcids", tuple(filt))

    return tuple(sorted((role, _filter_key(filt)) for role, filt in role_bindings.items()))


def request_scope_key(
    request: MaterialisationRequest,
) -> tuple[tuple[str, ...], tuple[object, ...]]:
    """Requests sharing a key are probed together, and `generation.request_batch_key` embeds it, so
    each fetch group lies inside one probe group. Roles are in the key because an empty binding
    has the same entity scope under every role shape.
    """
    return request.declared_roles, entity_filter_key(request.role_bindings)


def binds_no_place(
    role_bindings: Mapping[str, EntityFilter], declared_roles: tuple[str, ...]
) -> bool:
    return declared_roles == SUBJECT_ROLE_ONLY and not role_bindings


def fetch_role_bindings(
    role_bindings: Mapping[str, EntityFilter],
    declared_roles: tuple[str, ...],
    *,
    places: Sequence[str],
) -> Mapping[str, EntityFilter]:
    """`places` are those the probe recorded, so the fetch uses the same ones."""
    if binds_no_place(role_bindings, declared_roles):
        return {_SUBJECT_ROLE: places}
    return role_bindings


def default_scope_of(members: Sequence[MemberProbe]) -> DefaultPlaceScope:
    """Settled only when every member's scope is, and covering every place only when each member
    does.
    """
    scope = scope_of_places(
        (place for member in members for place in member.places),
        every_place=all(member.every_place for member in members),
    )
    return replace(scope, settled=all(member.settled for member in members))


def merge_facets(facets: Sequence[Facet]) -> Facet:
    """The first of `facets` with the others' points added. `facets` is non-empty.

    A coverage facet's coarse years give no annual evidence, so the other facets' evidence decides.
    The merged dates are complete only while each facet's dates account for its observations.
    """
    first = facets[0]
    if len(facets) == 1:
        return first
    dates = tuple(chain.from_iterable(f.dates for f in facets))
    latest = reduce(_latest, (f.latest_date for f in facets))
    series_end = reduce(_earliest, (f.earliest_series_end for f in facets))
    return replace(
        first,
        obs_count=sum(f.obs_count for f in facets),
        earliest_date=reduce(_earliest, (f.earliest_date for f in facets)),
        latest_date=latest,
        first_series_end=None if series_end == latest else series_end,
        dates=dates,
        values=tuple(chain.from_iterable(f.values for f in facets)),
        dates_complete=all(
            _dates_account_for_points(f) if dates else f.dates_complete for f in facets
        ),
        annual_evidence=_merged_annual_evidence(facets),
    )


def _merged_annual_evidence(facets: Sequence[Facet]) -> bool | None:
    judged = [f for f in facets if not (f.dates_coarsened and f.annual_evidence is None)]
    if not judged:
        return None
    return all(f.reads_annual for f in judged)


def _dates_account_for_points(facet: Facet) -> bool:
    return facet.dates_complete and (bool(facet.dates) or facet.obs_count == 0)


@dataclass(frozen=True)
class CollectionFacetProbe:
    """Member probes for a request group, in request order.

    `un_unserved` is what the probe's UN reads could not serve.
    """

    members: tuple[MemberProbe, ...]
    provenance_refresh: Mapping[str, ProvenanceRefresh] = field(default_factory=dict)
    un_unserved: UnUnserved = field(default_factory=UnUnserved)

    @property
    def candidates(self) -> tuple[tuple[Facet, ...], ...]:
        return tuple(member.candidates for member in self.members)

    @property
    def default_scope(self) -> tuple[str, ...]:
        return default_scope_of(self.members).places


def probe_at_own_places(
    scopes: Mapping[str, DefaultPlaceScope],
    *,
    graph: GraphReader,
    needs_dates: bool,
    deadline: float | None,
) -> dict[str, Mapping[str, Sequence[Facet]]]:
    """Each `StatVar`'s facets at its places, one graph batch per distinct place list.

    A UN-only batch that raises `GraphReadError` is recorded and read as empty when `scopes` also
    names our variables, as inside a mixed batch. Otherwise it raises.
    """
    stat_vars_by_places: dict[tuple[str, ...], list[str]] = {}
    for stat_var, scope in scopes.items():
        if scope.places:
            stat_vars_by_places.setdefault(scope.places, []).append(stat_var)
    names_ours = not all(map(is_un_dcid, scopes))
    by_stat_var: dict[str, Mapping[str, Sequence[Facet]]] = {}
    for places, stat_vars in stat_vars_by_places.items():
        try:
            by_stat_var.update(
                graph.observation_facets_batch_many(
                    stat_vars=stat_vars,
                    entities=places,
                    needs_dates=needs_dates,
                    deadline=deadline,
                )
            )
        except GraphReadError as exc:
            if not all(map(is_un_dcid, stat_vars)) or not record_un_read_failure(
                exc, variables=stat_vars, places=places, alongside_ours=names_ours
            ):
                raise
    return by_stat_var


def probe_provenance_refresh(
    provenance_ids: Sequence[str], *, graph: GraphReader
) -> dict[str, ProvenanceRefresh]:
    """Each provenance's `lastDataRefreshDate`, from one graph batch.

    A missing node or arc gives `ProvenanceRefresh(None)`. A declared dataset takes the newest date
    of its node and its members, and a `members_revision`, unknown while a member's date is, that
    changes when a member moves, is added or is removed. The member set digest is always known.
    """
    if not provenance_ids:
        return {}
    nodes = {ref: refresh_nodes(ref) for ref in provenance_ids}
    read = list(dict.fromkeys(node for ref in provenance_ids for node in nodes[ref]))
    arcs_by_id = graph.node_arcs_many(read, properties=_PROVENANCE_REFRESH_PROPERTIES)

    def own_date(dcid: str) -> str | None:
        arcs = arcs_by_id.get(dcid)
        last_values = arcs.get("lastDataRefreshDate", ()) if arcs is not None else ()
        return last_values[0] if last_values else None

    def refresh(ref: str) -> ProvenanceRefresh:
        dates = {node: own_date(node) for node in nodes[ref]}
        if nodes[ref] == (ref,):
            return ProvenanceRefresh(last_data_refresh_date=dates[ref])
        members = members_of(ref)
        return ProvenanceRefresh(
            last_data_refresh_date=newest_refresh(dates.values()),
            members_revision=members_revision({member: dates[member] for member in members}),
            member_set=member_set_digest(members),
            declared_dataset=True,
        )

    return {ref: refresh(ref) for ref in provenance_ids}


def flatten_bound_entities(role_bindings: Mapping[str, EntityFilter]) -> tuple[str, ...]:
    """Skips `ContainedIn`, whose expansion needs a graph read, and `Among`, whose members no caller
    named. Kept local because `generation` imports this module.
    """
    seen: set[str] = set()
    entities: list[str] = []
    for filt in role_bindings.values():
        if isinstance(filt, ContainedIn | Among):
            continue
        for dcid in filt:
            if dcid not in seen:
                seen.add(dcid)
                entities.append(dcid)
    return tuple(entities)
