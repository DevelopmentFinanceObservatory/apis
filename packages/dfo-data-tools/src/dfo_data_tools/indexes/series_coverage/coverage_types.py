"""Output types and role bindings for `CoverageIndex` lookups.

Keeping these types independent of numpy and pyarrow lets type-only consumers
avoid importing `dfo_data_tools.indexes.series_coverage.index` and its bit arithmetic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

from dfo_data_tools.platform.vocabulary.roles import RoleAxis

Role = Literal["donor", "recipient"]
COVERAGE_ROLE_AXES: Final[Mapping[Role, RoleAxis]] = {"donor": "origin", "recipient": "destination"}
"""The flow axis each coverage role's party column holds (`dfo_data_tools.indexes.series_coverage.schema`)."""
AXIS_COVERAGE_ROLES: Final[Mapping[RoleAxis, Role]] = {
    axis: role for role, axis in COVERAGE_ROLE_AXES.items()
}
"""The coverage role whose party column holds each flow axis (`COVERAGE_ROLE_AXES`)."""
# Missing role keys leave that axis open. An empty frozenset matches no rows.
BoundRoles = Mapping[Role, frozenset[str]]


@dataclass(frozen=True)
class SeriesSelection:
    """The observation group of one part of a read a family election counts
    (`dfo_data_tools.indexes.series_coverage.index.CoverageIndex.elected_family_year`): those of `variables` under
    `bound`, selected by `served` and `excluded` as `CoverageIndex.series_years` selects
    them. Parts of a read that bind their roles alike share one selection, and parts that
    bind them apart, as statistical variables whose role names differ do, take one each."""

    variables: Sequence[str]
    bound: BoundRoles = field(default_factory=dict)
    served: Iterable[tuple[str, str, str | None, str | None]] | None = None
    excluded: Iterable[tuple[str, Role, str]] = ()


@dataclass(frozen=True, slots=True)
class FacetCoverage:
    """Coverage for one `facet_id`, summed across surviving provider/recipient rows.

    `year_counts` counts active rows per year, so two pairs in one year count
    twice. Its values sum to `n_obs`, and keys fall within the year bounds.
    Directly constructed test values may leave it empty.

    `first_series_end` is the earliest of the rows' last years with data: the year the
    provider/recipient observation group that ends first ends. Directly constructed test values may leave
    it `None`, which reads as `last_year`.
    """

    facet_id: str
    n_obs: int
    first_year: int
    last_year: int
    year_counts: Mapping[int, int] = field(default_factory=dict)
    first_series_end: int | None = None


@dataclass(frozen=True, slots=True)
class FacetSpan:
    """One `facet_id`'s `n_obs` and first and last years with data, summed across
    surviving provider/recipient rows: `FacetCoverage`'s `n_obs`, `first_year`, `last_year` and
    `first_series_end` without its year counts."""

    n_obs: int
    first_year: int
    last_year: int
    first_series_end: int


@dataclass(frozen=True, slots=True)
class VariableCoverage:
    """One variable's surviving coverage, with facets sorted by `facet_id`.

    Variables with no surviving rows are omitted.
    """

    variable: str
    facets: tuple[FacetCoverage, ...]
    n_obs: int
    first_year: int
    last_year: int


@dataclass(frozen=True, slots=True)
class YearCount:
    """Counts for one calendar year: the observation group with an observation in it
    and the distinct provider and recipient dcids those observation groups include. `observations`
    equals `series`, because each row has at most one observation per year, and a
    year with no data counts zero everywhere. `role_members` names the parties
    `role_counts` counts, for a reader that tells their kinds apart."""

    year: int
    observations: int
    series: int
    role_counts: Mapping[Role, int]
    role_members: Mapping[Role, frozenset[str]] = field(default_factory=dict, repr=False)


@dataclass(frozen=True, slots=True)
class MissingYear:
    """The observation group a `latest` read counts that have no value in the year it serves: how many,
    and the oldest and newest of their latest years before that year
    (`dfo_data_tools.indexes.series_coverage.reads.latest.missing_year`). an observation group is a `(variable, recipient, donor)`
    key, so one with the year under any facet has it. an observation group with a gap at the year
    counts at its newest year before it, and one whose only values are after the year is
    left out."""

    series: int
    start_year: int
    end_year: int


@dataclass(frozen=True, slots=True)
class Headline:
    """Counts for the year a `latest` read serves, or for a requested year window.

    `year` is the latest counted year with data inside a window, and under
    `latest` the newest year a variable elected. In the latest-year form
    `observations` equals `series`, because each row has at most one
    observation per year. Across a window `observations` can exceed
    `series`. `role_counts` counts distinct provider and recipient dcids. Use
    `CoverageIndex.role_names` for graph names.

    `recent_years` has the same counts for three calendar years, newest first,
    a year with no data kept with zero counts. For a requested window they end at
    `year`, and the first entry repeats `observations`, `series` and
    `role_counts`. For a `latest` read they end at the latest year any counted row
    has up to the index's build year, or at the latest year any row has when none
    has a year that early, and count every row. `year` is one of the three: the
    newest year a variable of the read heads, the year it elected
    (`CoverageIndex.elected_family_year`) or, electing none, its latest year up to the
    build year. When no variable has a year that early, each heads its latest
    year. The list stops at the index's epoch year, so it has one or two
    entries within two years of it.
    The earlier years are counted whether or not a requested window reaches them.

    `missing` states, for a `latest` read, the counted observation group with no value in `year`
    (`MissingYear`), None when every one has it and for a requested window.
    """

    year: int
    observations: int
    series: int
    role_counts: Mapping[Role, int]
    recent_years: tuple[YearCount, ...]
    missing: MissingYear | None = None


@dataclass(frozen=True, slots=True)
class ServedExtent:
    """What a read serves across its whole window (`CoverageIndex.served_extent`):
    `rows` counts one point per observation group and year, `series` the `(variable,
    recipient, donor)` observation group, and `first_year` and `last_year`
    bound the years of those points."""

    rows: int
    series: int
    first_year: int
    last_year: int


@dataclass(frozen=True, slots=True)
class Estimate:
    """Estimated fetch cost before network I/O. `rows` counts observations, which equal
    the years with data (`dfo_data_tools.indexes.series_coverage.schema`), and `requests` counts SDMX GETs for
    covered data. `CoverageIndex.estimate` leaves `uncovered_requests` at zero. Admission
    code counts requests whose statistical variables have no coverage row.
    """

    rows: int
    requests: int
    uncovered_requests: int = 0


__all__ = [
    "BoundRoles",
    "Estimate",
    "FacetCoverage",
    "FacetSpan",
    "Headline",
    "Role",
    "SeriesSelection",
    "ServedExtent",
    "VariableCoverage",
    "YearCount",
]
