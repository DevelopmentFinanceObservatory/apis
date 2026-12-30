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


# Strip `dcid:` here so coverage keys use bare `StatVar` ids.
STAT_VAR_REF_PREFIX = "dcid:"


# Default for a `StatVar` with no `observationProperties` arc. Other roles use coverage probes.
_SUBJECT_ROLE = "observationAbout"


SUBJECT_ROLE_ONLY: tuple[str, ...] = (_SUBJECT_ROLE,)


FACET_AXES: tuple[str, ...] = ("provenance", "measurementMethod", "unit")


# the batched `node_arcs_many` read on every
# distinct provenance id its facet probe returned (`probe_provenance_refresh`).
_PROVENANCE_REFRESH_PROPERTIES: tuple[str, ...] = ("lastDataRefreshDate",)


# Fallback when the graph declares no axis default. Its id and version travel with each selection.
DEPLOYMENT_FACET_POLICY = "dfo/facet-policy/most-observations"


DEPLOYMENT_FACET_POLICY_VERSION = "1"


# Maps each axis to the `Facet` field that includes its value.
AXIS_FIELDS: dict[str, str] = {
    "provenance": "provenance_id",
    "measurementMethod": "measurement_method",
    "unit": "unit",
}


# Shared with `group_facets.as_issue`, which imports this name and applies
# the same cap again as a backstop after aggregation. Defined here rather
# than in group_facets.py because group_facets.py already imports from this
# module, and the reverse import would cycle.
MAX_ALTERNATIVES_PER_ISSUE = 10


# Caps summed distinct `StatVar`/entity pairs across subject-only scope groups. A supported
# shared scope is 100 members x 1,024 entities = 102,400 pairs, below the 200,000 cap. A member
# that binds no place counts its places, at most `place_scope.MAX_EVERY_PLACE` (5,000), so
# 40 members at a full scope fit and a group past the cap refuses.
MAX_COLLECTION_PROBE_PAIRS = 200_000


def unit_currency_code(ref: str | None) -> str | None:
    """The ISO 4217 code of a unit the unit registry reads as money
    (`dfo_spec_kit.units.parse_unit`: `CurrencyKES`, `USDollar`, a bare `INR`, `SDG_CU_USD`,
    `ChainedUSDollarBaseYr2017`), at any prices, or None for any other unit."""
    if ref is None:
        return None
    value = parse_unit(ref)
    return value.currency if isinstance(value, Money | UnpricedMoney) else None


def nominal_currency(ref: str | None) -> str | None:
    """The ISO 4217 code of the currency a native unit reports nominal amounts in, the currency a
    conversion starts from: a unit the registry reads as money at current or unstated prices
    (`CurrencyKES`, `USDollar`, a bare `INR`, `SDG_CU_USD`). A unit in constant prices
    (`undata/UNIT_MEASURE-CR_USD_K`, `ChainedUSDollarBaseYr2017`) has none, and nor does any
    other unit, so a unit request over it raises `NonCurrencyUnitError`."""
    if ref is None:
        return None
    value = parse_unit(ref)
    if isinstance(value, UnpricedMoney) or (isinstance(value, Money) and value.prices == "current"):
        return value.currency
    return None


@dataclass(frozen=True)
class UnitRequest:
    """Unit conversion request. `currency` is an ISO 4217 code or spec role key. `prices`
    is `current` or `constant`, with `base_year` for constant prices. Mirrors the identity
    request without importing `search` or `dfo_frame_grammar`. The identity core validates
    the field pairing."""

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
    """Binding for one `scope.facets` axis. `bound` includes a string `ref`, which callers
    must validate, or `None` for the facets that declare no value on the axis. Selection
    trusts it and matches candidates by `facet_axis_value` equality. A `request` binding
    includes `UnitRequest` and leaves `ref` unset, and a `national_currency` binding includes
    `NationalCurrency` alone. Both apply only to `unit`. `__post_init__` enforces consistent
    fields."""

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

    `provenance` is the elected dataset's id, shared by every member of the family, and
    `provenances` its member provenances (`dfo_data_tools.indexes.code_index.model.query.CodeIndex.provenances_of`), which
    are the dataset itself for a plain table or the provenances that are part of a graph
    `Dataset`.
    `recorded_provenances` has the member provenances of every dataset the code index
    records the member under. `of` builds one from the index's member map. A facet of a
    member provenance includes the dataset's id on the provenance axis wherever it is read
    (`read_as_datasets`), so the election, the selection and the rows all have the id."""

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
        """The election of `dataset` for a member the code index records under the datasets
        `recorded`, each dataset's member provenances read through `provenances_of`
        (`dfo_data_tools.indexes.code_index.model.query.CodeIndex.provenances_of`)."""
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
        """Whether `provenance_id` belongs to the elected dataset's set of provenances. The mint (`dataset_candidates`) and a Search read plan
        (`dfo_apis.search.retrieval.plans.read_plan.in_elected_datasets`) both keep a member's
        candidates by this test before any ranking, so they elect within one dataset."""
        return provenance_id in self.provenances

    def published[C: DatasetCandidate](self, stat_var: str, candidates: Iterable[C]) -> list[C]:
        """The `candidates` of member `stat_var` this dataset publishes, in order: every one
        the member has at the bound entities, from any of the dataset's provenances.

        A member the code index also records under another dataset can have observations
        under that one alone, and is then unpopulated. Raises `DatasetDisagreementError`
        when no dispatchable candidate is this dataset's and one includes a provenance that is
        a member of no dataset the code index records for the member, unless the bound
        catalogue's source scope admits none of this dataset's members: the member is then
        unpopulated under the scope, and the read answers as its scope's no data. A scope
        admitting some members still raises, since the provenance it admits publishes a member
        the code index records under none of its datasets. The mint
        (`dataset_candidates`) keeps candidates through this method, and Search runs it over
        the members a mint of its answer serves
        (`dfo_apis.search.retrieval.plans.elected_dataset.check_elected_datasets`), so both refuse
        the same members."""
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
    """`candidates` in order, each facet whose provenance is a member of a declared dataset
    in the bound release's code index (`dfo_data_tools.indexes.code_index.model.shared.dataset_of`) with the dataset's
    id as its `dataset_id`, so every reader of the provenance axis (`facet_axis_value`) reads
    the dataset. The stamp is a function of the provenance alone, whatever dataset an election
    selects and however many members that dataset has. A facet of a plain table, whose provenance
    is its dataset, is returned as it is.

    Raises:
        dfo_data_tools.indexes.binding.release.ReleaseNotBound: no graph release is bound."""
    read: list[Facet] = []
    for candidate in candidates:
        provenance = candidate.provenance_id
        dataset = provenance if provenance is None else dataset_of(provenance)
        if dataset != provenance and candidate.dataset_id != dataset:
            candidate = replace(candidate, dataset_id=dataset)
        read.append(candidate)
    return read


class DatasetCandidate(Protocol):
    """A facet candidate as `ElectedDataset.published` reads it."""

    @property
    def facet_id(self) -> str | None: ...

    @property
    def provenance_id(self) -> str | None: ...


def dataset_candidates(request: MaterialisationRequest, candidates: Sequence[Facet]) -> list[Facet]:
    """Returns the candidates the request's elected dataset publishes
    (`ElectedDataset.published`), or every candidate for a request with no elected dataset,
    each read as its dataset's (`read_as_datasets`).

    Selection reads only these and takes the provenance it selects from one of them, a
    member provenance's dataset id, and rows are filtered to the selection, so a member of an
    index-resolved family is served from the elected dataset alone and a member with no
    candidate under it is unpopulated.

    Raises `DatasetDisagreementError` when no dispatchable candidate is the elected
    dataset's and one includes a provenance the code index does not record for the member."""
    read = read_as_datasets(candidates)
    dataset = request.dataset
    if dataset is None:
        return read
    return dataset.published(request.stat_var, read)


@dataclass(frozen=True)
class RankedValue:
    """One value an axis election ranked, with the numbers the ranking read for the
    best-ranked facet including it: `places`, its observation groups count under the window (`breadth`),
    and `years`, the window years its span covers (`years_in_window`), each `None` when the
    election did not rank by it, and `observations`, its observation count."""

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
    """Maps declared graph-role bindings to coverage's `donor`/`recipient` labels.
    Returns `None` when `stat_var` has no `RoleNames` entry. `ContainedIn` is unbound because
    its expansion requires a graph read. `Among` binds its members. This copy keeps
    `dfo_data_tools.materialise` independent of `datasets_api`."""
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
    """The distinct `stat_vars` by their bound roles (`bound_roles_for_coverage`), which differ
    where their `RoleNames` do. A variable without `RoleNames` is left out."""
    groups: dict[frozenset[tuple[Role, frozenset[str]]], tuple[BoundRoles, list[str]]] = {}
    for stat_var in dict.fromkeys(stat_vars):
        bound = bound_roles_for_coverage(role_bindings, coverage=coverage, stat_var=stat_var)
        if bound is not None:
            groups.setdefault(frozenset(bound.items()), (bound, []))[1].append(stat_var)
    return list(groups.values())


def facet_from_coverage_candidate(candidate: _CoverageFacetCandidate) -> Facet:
    """Maps a coverage candidate's `n_obs`, `first_year` and `last_year` to facet count and
    year-grain dates, its first observation group's end to `first_series_end`, and its years with data
    (from the row year masks) to `dates`, so `overlaps_window` tests the points within a window. Its `observation_period` comes from the coverage view's facet metadata, so
    `cadences_by_member` can tell a quarterly facet from an annual one whatever the year-grain
    dates say. Four-digit years sort lexically through
    9999. The coverage view's horizon starts in 1960."""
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
    """A role-bearing `StatVar`'s facet candidates: coverage rows filtered by the bound roles
    and the `[first_year, last_year]` window, joined to facet metadata and ranked. A role
    `role_bindings` omits stays open. `obs_count` counts in-window observations, and a facet
    with none in the window is absent. Returns `None` when `stat_var` lacks `RoleNames`, and
    `[]` when it is covered but no rows match. It describes the rows the current request can
    serve. Use ``role_bearing_facet_candidates`` to validate a replacement facet pin."""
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

    Choices are globally catalogue-admitted at the bound role tuples, but do
    not inherit a current provenance pin or per-observation group precedence.  A choice
    can replace that pin, whereas ``role_bearing_facets`` describes rows the
    current request can serve.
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
    """`role_bearing_facet_candidates` of each of `stat_vars`, read in one pass over the
    coverage index per distinct set of bound roles rather than once per variable.

    Each value equals `role_bearing_facet_candidates` for its variable, `[]` where that
    reads no row, in the order of `stat_vars`. A variable it answers `None` for, one without
    `RoleNames`, is left out. With `include`, each facet has only the years a read opting
    in to `include` serves, and one left with none is left out
    (`CoverageIndex.filter_facet_candidates`)."""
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
    """Each of `stat_vars`' facet choices at each of `donors` bound alone to the provider role,
    the recipient open, read in one grouped pass over the variables' rows.

    Each value equals `role_bearing_facet_candidates` with only that provider bound, ranked the
    same way. A variable and provider with no rows map to `[]`. A variable lacking `RoleNames`,
    or declaring no provider role, has no row at any provider, so every value it has is `[]`."""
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
    """`stat_var`'s facets under `bound`, ranked: the coverage rows a read binding
    `bound` serves, or with `facet_candidates` the candidates that validate a facet pin
    there, within `[first_year, last_year]` when given."""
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
    """`bound_coverage_facets` of each of `stat_vars`, read in one pass over the coverage
    index. Coverage rows filter row by row and group by variable, so each value equals
    `bound_coverage_facets` for its variable, `[]` where that reads no row."""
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
    """One variable's facet coverage as ranked facets."""
    candidates = _coverage_facet_candidates(facet_coverage, metadata=metadata)
    return [facet_from_coverage_candidate(c) for c in _coverage_rank_candidates(candidates)]


def coverage_probe(*, stat_var: str, bound: BoundRoles, coverage: CoverageIndex) -> MemberProbe:
    """A role-bearing member's probe from coverage under `bound`, in coverage's role labels:
    its candidates across every bound role tuple and every year, ranked
    (`bound_coverage_facets`), and each facet's observation groups count for a window's years
    (`CoverageIndex.series_counts`), one observation group per provider and recipient pair with data
    there. A mint probes here (`probe_facets`), and a Search read plan elects each member's
    group from the same probe, so both rank the same candidates by the same counts."""
    return _coverage_probes(stat_vars=[stat_var], bound=bound, coverage=coverage)[stat_var]


def _coverage_probes(
    *, stat_vars: Sequence[str], bound: BoundRoles, coverage: CoverageIndex
) -> dict[str, MemberProbe]:
    """`coverage_probe` of each of `stat_vars`, which share `bound`. One pass over the index
    reads every member's candidates, and the first count of a window reads every member's
    counts there. Under a source scope each count is read when asked for, since the scope and
    the catalogue bound then decide its rows (`CoverageIndex`'s source admission)."""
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
    """`coverage_probe` for a request's role bindings. A `StatVar` lacking `RoleNames` has no
    candidates."""
    return role_bearing_probes(
        stat_vars=[stat_var], role_bindings=role_bindings, coverage=coverage
    )[stat_var]


def role_bearing_probes(
    *, stat_vars: Sequence[str], role_bindings: Mapping[str, EntityFilter], coverage: CoverageIndex
) -> dict[str, MemberProbe]:
    """`role_bearing_probe` of each of `stat_vars`, those with the same bound roles read
    together (`_coverage_probes`)."""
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
    """For a caller storing its election, a Datasets mint, when the variable's own profile
    raised for a reason other than a read failing: the election refuses, and a retry would
    fail alike. A reader returns it for such a variable (`VariableBreadthReader`)."""
    UNREAD = "unread"
    """For a caller storing its election, when the read failed in a way a later read can
    answer (a timeout, a cap or graph read error, a refused flight): the election refuses,
    and a retry reads again."""
    FALLBACK = "fallback"
    """For a caller storing nothing, Search, whatever the cause: the tie falls to the unit's
    name, and the binding hears of it (`bound_variable_breadth`'s `on_fallback`)."""


type ReadBreadth = Mapping[str, int] | BreadthUnread
"""A whole-variable breadth once read: each facet id's places, or why it is missing."""


type VariableBreadth = Mapping[str, int] | BreadthUnread | PendingBreadth | None
"""Each facet id's places across a whole variable (`MemberProbe.variable_breadth`): a
`PendingBreadth` until a tie needs it, a `BreadthUnread` when the read failed, and None when
no breadth applies."""


type SeriesBreadth = Callable[[RequestedWindow | None], Mapping[str, int]]
"""Each facet id's series count under a window: the places, or the role tuples, at which
the facet holds a point in it. `rank_candidates` leads with it."""


@final
@dataclass(frozen=True, eq=False, slots=True)
class SeriesCounts(Mapping[str, int]):
    """Each facet id's observation groups count (`counts`), read as a mapping, and the count of the observation group
    covered by at least one of the facet IDs (`union`), which a joined candidate ranks on
    (`_ranking_groups`). `union_of` runs only when the ranking forms a join, once per set of
    facet ids."""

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
        """Count observation groups covered by at least one facet in `facet_ids`."""
        found = self._unions.get(facet_ids)
        if found is None:
            found = self._unions[facet_ids] = self.union_of(facet_ids)
        return found


def union_count(counts: Mapping[str, int], facet_ids: Iterable[str]) -> int:
    """Count observation groups across `facet_ids`. Return zero when none has a count,
    one facet's count when only that facet has data, or the `SeriesCounts` union otherwise.
    An omitted facet counts as zero.

    Raises:
        TypeError: `counts` is a plain mapping and several facets have observation groups.
            A mapping cannot count the overlap.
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
    """Add the members' observation-group counts. A union sums each member's union separately."""
    total: dict[str, int] = {}
    for member in members:
        for facet_id, count in member.items():
            total[facet_id] = total.get(facet_id, 0) + count
    return SeriesCounts(
        counts=total, union_of=lambda ids: sum(union_count(member, ids) for member in members)
    )


@dataclass(frozen=True)
class PlaceAdmission:
    """The probed places at which origin admission passed each candidate facet id, for one
    subject-only `StatVar`. These are the places the request binds, or the default place scope's
    when it binds none. The graph probe reads admitted facets per place
    (`CatalogueSnapshot.admit_series`), and a fetched row serves only when its `facetId` was
    admitted at its `observationAbout` (`columnar.admission_mask`)."""

    places_by_facet: Mapping[str, frozenset[str]]


@dataclass(frozen=True)
class CoverageAdmission:
    """Admission for a role-bearing `StatVar`, whose candidates come from the coverage index.
    The unscoped sentinel has ``pairs_by_facet=None`` and serves every row. A source-scoped
    probe includes its admitted provider/recipient pairs per facet and the variable's graph role
    names, so an SDMX response cannot serve another pair with the same facet."""

    pairs_by_facet: Mapping[str, frozenset[tuple[str, str]]] | None = None
    role_names: RoleNames | None = None


RowAdmission = PlaceAdmission | CoverageAdmission


@dataclass(frozen=True)
class MemberProbe:
    """One member's facet candidates, merged across every place or role tuple the request
    binds, the admission its fetched rows must pass, and each facet's observation groups count under a
    window (`breadth`), which leads the election (`rank_candidates`). `breadth` is None for
    candidates read at one observation group, where every facet counts alike. `places` has the places
    its fetch names when the request binds no place, its default place scope
    (`fetch_role_bindings`), and is empty for every other request. `every_place` is false when
    those places are the countries with data because the full list of places was too large or
    unavailable (`place_scope.DefaultPlaceScope.every_place`). `variable_breadth` maps each
    facet id to the places, or role tuples, it has a point at across the whole variable at
    its default place scope, and breaks a tie before the unit (`rank_candidates`). A probe of
    one bound place includes it as a `PendingBreadth` (`read_variable_breadths`), read only
    when a tie needs it, and every other probe includes None. `by_place` has a subject-only
    probe's facets at each probed place (`subject_probe`), and is empty for every other
    probe. `settled` is false when `places` are a countries fallback this request alone took
    (`place_scope.DefaultPlaceScope.settled`)."""

    candidates: tuple[Facet, ...]
    admission: RowAdmission
    places: tuple[str, ...] = ()
    every_place: bool = True
    breadth: SeriesBreadth | None = field(default=None, compare=False)
    variable_breadth: VariableBreadth = field(default=None, compare=False)
    by_place: Mapping[str, tuple[Facet, ...]] = field(default_factory=dict, compare=False)
    settled: bool = field(default=True, compare=False)

    def breadth_in(self, window: RequestedWindow | None) -> Mapping[str, int] | None:
        """Each facet id's observation groups count under `window`, or None when the probe counts none."""
        return self.breadth(window) if self.breadth is not None else None

    @property
    def scope(self) -> DefaultPlaceScope:
        """`places`, `every_place` and `settled` as the default place scope that resolved
        them."""
        return DefaultPlaceScope(
            places=self.places, every_place=self.every_place, settled=self.settled
        )


# A subject-only member the probe read nothing for. It has no candidate and admits no row.
NO_SUBJECT_PROBE = MemberProbe(candidates=(), admission=PlaceAdmission(places_by_facet={}))


class VariableBreadthReader(Protocol):
    """Reads each facet id's places, or role tuples, across each of `stat_vars` (bare dcids)
    at its default place scope. A variable whose breadth cannot be read in time is left out,
    and one whose profile raised for a reason other than a read failing maps to
    `BreadthUnread.DEFECT`. `facet_profile.ProfileBreadth` reads it from the process's facet
    profiles."""

    def __call__(
        self, stat_vars: Sequence[str], *, deadline: float | None
    ) -> Mapping[str, Mapping[str, int] | BreadthUnread]: ...


type _AdmissionKey = tuple[frozenset[str] | None, str | None]


def _admission_key() -> _AdmissionKey:
    """The bound catalogue's source scope and unit filter key, which decide the facets a
    breadth counts. One request can read a variable under several, one for each part that names
    its own sources."""
    return current_source_scope(), current_unit_hold_key()


class _BreadthReads:
    """One binding's whole-variable breadths. Each variable is read through `reader` at most
    once under each source scope and unit filter (`_admission_key`). Its `PendingBreadth` is
    shared by every probe of it under them, and its outcome kept, a failure included, so a
    request starts at most one profile flight per variable and admission. Two threads missing
    the same variable at once both call `reader`, whose single-flight cache joins them to one
    flight."""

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
        """The breadths of `breadth`'s variables in order, reading the ones not read yet in one
        call under the catalogue it was probed under."""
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
        """The breadths of `breadth`'s variables in order, `UNREAD` for one no election has
        read. Reads nothing."""
        with self._lock:
            return [
                self._read.get((breadth.under, sv), BreadthUnread.UNREAD)
                for sv in breadth.stat_vars
            ]

    def end(self) -> None:
        """Forgets the pending breadths, each of which holds this object and the catalogue it was
        probed under, so that both are freed with the request. One still held by a probe reads
        as before."""
        with self._lock:
            self._pending.clear()

    def unread(self) -> BreadthUnread:
        """What a breadth that could not be read counts as under this binding."""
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
    """The whole breadth of `stat_vars`, summed across them, read through the bound reader
    the first time an election needs it (`resolve`). A tie needs it when the leading
    candidates tie on every earlier key (`rank_candidates`, `dispatch_cadence`); a probe whose
    election has no such tie reads nothing. It compares by identity, and every probe of a
    variable within one binding and admission (`_BreadthReads`) includes the same one.

    `under` and `catalogue` are the admission and the catalogue bound at the probe, so an
    election after a unit filter or a source scope has ended ranks by the facets the probe
    admitted."""

    stat_vars: tuple[str, ...]
    reads: _BreadthReads
    deadline: float | None
    under: _AdmissionKey
    catalogue: Catalogue | None

    def resolve(self) -> ReadBreadth:
        """The breadth summed across `stat_vars`, read once per binding for each
        variable and admission (`_BreadthReads`). A `BreadthUnread` when any variable's read
        failed, `DEFECT` ahead of `UNREAD`."""
        return _summed_breadth(self.reads.read(self))

    def known(self) -> Mapping[str, int] | Literal[BreadthUnread.UNREAD]:
        """The breadth summed across `stat_vars` where an earlier election read each, else
        `UNREAD`, a failed read included. Reads nothing."""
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
    """Several variables' whole breadths summed, as a group's tie reads them
    (`group_facets.group_variable_breadth`): a `BreadthUnread` when any is one, `DEFECT`
    ahead of `UNREAD` ahead of `FALLBACK`. One `PendingBreadth` over every variable when each
    is pending under one binding and admission, so the group reads them together and only on a
    tie; what the binding makes of a failed read when their admissions differ, since those count
    different facets; the sum when each is read; and None otherwise, so a member without one
    leaves the tie to the unit's name."""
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
    """Binds `reader` for the body of the `with` block, so a probe of one bound place includes
    its variable's whole breadth, read through it when a tie needs it
    (`read_variable_breadths`). A door binds its process-level reader around each request, as
    it binds the origin catalogue, and the binding reads each variable at most once under each
    admission (`_BreadthReads`). With none bound, a single-place tie falls to the unit's name.

    `refuse_unread` is for a caller that stores its election, a Datasets mint: an election
    that needs a breadth the reader could not answer raises `VariableBreadthUnreadError`
    (`rank_candidates`), transient for `BreadthUnread.UNREAD` and not for
    `BreadthUnread.DEFECT`. Without it, Search's case, the breadth is `BreadthUnread.FALLBACK`:
    an election that needs it falls to the unit's name and calls `on_fallback` in the context
    it ranks in. An election the breadth would not have decided reads nothing and does
    neither."""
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
    """Each of `stat_vars`' whole breadth (`MemberProbe.variable_breadth`), keyed by bare dcid,
    as a `PendingBreadth` that reads by `deadline` only when a tie needs it, when a request
    binds exactly one place, `places`, and a reader is bound (`bound_variable_breadth`). Empty
    otherwise, so a request naming several places has none. Nothing is read here."""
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
    """The probed candidates a caller's facet filter admits, which every election then
    ranks. A filter that admits none of a non-empty probe raises `FacetNotAvailableError`,
    the refusal a bound ref with no observations gets. No filter admits every candidate."""
    if candidate_filter is None or not candidates:
        return list(candidates)
    admitted = [c for c in candidates if candidate_filter(c)]
    if not admitted:
        raise FacetNotAvailableError(
            "no probed facet satisfies the request's facet filter", facet_pointer="/facets"
        )
    return admitted


def reads_dates(window: RequestedWindow | None) -> bool:
    """Whether a subject-only facet probe under `window` reads each facet's dates: only under
    a range, the one window `overlaps_window` and `series_breadth` judge by dates, and under a
    `latest` window whose places share a year (`RequestedWindow.shared`). A facet
    whose dated read comes back short of its count (`Facet.dates_complete`) is judged by its
    span, as an undated one is."""
    if window is None:
        return False
    return window.kind == "range" or (window.shared and window.recorded is None)


def shared_latest_year(
    series: Mapping[tuple[str, str], Iterable[Facet]], *, include: frozenset[str] = frozenset()
) -> SharedYear | None:
    """The latest year that the named places of a read share, by the facets it dispatches for each
    `(variable, place)` (`dfo_analysis_engine.run.anchor.shared_year`). A year whose rows the read
    cuts counts for no place (`facet_cut`), nor does one whose figure a build refuses
    (`series_prices.known_wrong`). Where such years leave one place, or places with no year by the
    rule, it is the newest year left. `None` where a facet's dates are not all read or one is
    no calendar year, and where no year meets the rule."""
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
    """Merges each observation group's facets by `facet_id` in first-seen order over `series`
    (`merge_facets`), so `observation_period` comes from the first observation group. A mint merges its
    bound places here, and a Search read plan the places an answer names, so both rank one
    candidate per facet across them (`rank_candidates`)."""
    grouped: dict[str | None, list[Facet]] = {}
    for key in series:
        for facet in by_series.get(key, []):
            grouped.setdefault(facet.facet_id, []).append(facet)
    return [merge_facets(facets) for facets in grouped.values()]


def entity_filter_key(role_bindings: Mapping[str, EntityFilter]) -> tuple[object, ...]:
    """Builds a scope key preserving role and filter order.

    SDMX applies each `c[role]` filter to every variable in a request, so
    members with different scopes cannot share one. An `Among` keys as its members, the
    dcids it sends.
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
    """Keys a request by its declared roles and entity scope.

    Requests sharing a key are probed together (`probe_collection_candidates`), and
    `generation.request_batch_key` embeds this key, so each fetch group lies inside one probe
    group. The roles are part of the key because an empty binding has the same entity scope
    under every role shape."""
    return request.declared_roles, entity_filter_key(request.role_bindings)


def binds_no_place(
    role_bindings: Mapping[str, EntityFilter], declared_roles: tuple[str, ...]
) -> bool:
    """Whether a request is subject-only and binds no entity, so the default place scope
    supplies its places."""
    return declared_roles == SUBJECT_ROLE_ONLY and not role_bindings


def fetch_role_bindings(
    role_bindings: Mapping[str, EntityFilter],
    declared_roles: tuple[str, ...],
    *,
    places: Sequence[str],
) -> Mapping[str, EntityFilter]:
    """The entity filters a fetch sends: `places` on the subject role for a request
    `binds_no_place` matches, and `role_bindings` unchanged otherwise. `places` is the member
    places recorded by the probe (`MemberProbe.places`), so the fetch uses those places."""
    if binds_no_place(role_bindings, declared_roles):
        return {_SUBJECT_ROLE: places}
    return role_bindings


def default_scope_of(members: Sequence[MemberProbe]) -> DefaultPlaceScope:
    """Combine the default places of `members` in `place_scope.scope_places` order.

    The combined set covers every place with data only when each member does.
    It is settled only when every member's scope is settled. Its place list is
    empty when every member binds a place."""
    scope = scope_of_places(
        (place for member in members for place in member.places),
        every_place=all(member.every_place for member in members),
    )
    return replace(scope, settled=all(member.settled for member in members))


def merge_facets(facets: Sequence[Facet]) -> Facet:
    """The first of `facets` with the others' points added: counts summed, date bounds
    widened, dated points concatenated in order, the earliest observation group end kept
    (`Facet.first_series_end`), and annual evidence had only when every facet that
    includes evidence has it (`Facet.reads_annual`). A coverage facet (`Facet.dates_coarsened`)
    with no evidence of its states none either way, since coverage's years are
    none, so the evidence reads the other facets alone: a coverage facet merged with a
    complete bare-year graph facet reads annual. A merge of coverage facets alone states
    no evidence (`annual_evidence` None). The merged dates are complete while
    each facet's dates account for its observations, so a facet read without dates leaves
    them incomplete. Metadata stays the first facet's.

    Each facet's points are copied once, so merging a facet across many observation groups costs the
    points they cover, and a lone facet is returned as it is. `facets` is non-empty."""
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
    """The annual evidence of `facets` merged (`merge_facets`): False when a facet including
    evidence reads otherwise, True when every one reads annual, None when each is a coverage
    facet stating none."""
    judged = [f for f in facets if not (f.dates_coarsened and f.annual_evidence is None)]
    if not judged:
        return None
    return all(f.reads_annual for f in judged)


def _dates_account_for_points(facet: Facet) -> bool:
    """Whether `facet`'s dates have every one of its observations."""
    return facet.dates_complete and (bool(facet.dates) or facet.obs_count == 0)


@dataclass(frozen=True)
class CollectionFacetProbe:
    """Member probes for a request group, in request order.
    Subject-only groups use one graph batch. Role-bearing groups use coverage. Each
    `members[i]` matches `probe_facets` for request `i`. Reuse as `precomputed_probe`
    requires the same request order. A generation that reuses this probe fetches each request
    that binds no entity at its member's `places`.

    `un_unserved` is what the probe's UN reads could not serve. A materialisation that reuses
    the probe adds it to the caller's `recording_un_blocked_places` record, so a probe made
    before that record opened still reports the places the UN refused.

    `provenance_refresh` maps distinct candidate provenance ids to their `lastDataRefreshDate`
    from one batched `node_arcs_many` call. It is empty when no candidate has an id. A run that
    reuses the probe takes its source tokens from it (`dfo_data_tools.materialise.run.dependencies`).
    """

    members: tuple[MemberProbe, ...]
    provenance_refresh: Mapping[str, ProvenanceRefresh] = field(default_factory=dict)
    un_unserved: UnUnserved = field(default_factory=UnUnserved)

    @property
    def candidates(self) -> tuple[tuple[Facet, ...], ...]:
        """Each member's candidates, in request order."""
        return tuple(member.candidates for member in self.members)

    @property
    def default_scope(self) -> tuple[str, ...]:
        """The places of `default_scope_of` over the members."""
        return default_scope_of(self.members).places


def probe_at_own_places(
    scopes: Mapping[str, DefaultPlaceScope],
    *,
    graph: GraphReader,
    needs_dates: bool,
    deadline: float | None,
) -> dict[str, Mapping[str, Sequence[Facet]]]:
    """Each `StatVar`'s facets at its places, one graph batch per distinct place list.

    A batch of UN variables alone that fails with `GraphReadError` is a UN read alongside ours
    when `scopes` also names our variables, so `dfo_data_tools.indexes.binding.catalogue.record_un_read_failure`
    records it and it reads as empty, as a UN read inside a batch with ours does in
    `dfo_data_tools.indexes.origin_catalogue.serving.graph.OriginGraphClient`. Otherwise it raises."""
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
    """Fetches each provenance's `lastDataRefreshDate` in one graph batch. A missing node or
    arc yields `ProvenanceRefresh(None)`, a source token with no date. Empty `provenance_ids`
    returns `{}` without a network call.

    The id of a declared dataset among `provenance_ids` takes the newest of its Dataset node's
    date and every member provenance's (`member_folds.refresh_nodes`,
    `member_folds.newest_refresh`), which the same batch reads, and a `members_revision`
    digesting each member with its date (`member_folds.members_revision`), so a member's
    move under a newer member's date, and a member added or removed, change the revision. The
    revision is unknown while a member's date is. The member set
    (`member_folds.member_set_digest`) digests the members alone and is always known, so a
    member added or removed changes it whatever date the member includes. A plain table
    includes its date alone."""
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
    """Returns unique plain dcids in first-seen order. Skips `ContainedIn` because expansion
    requires a graph read, and `Among`, whose members no caller named. Kept local because
    `generation` imports this module."""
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
