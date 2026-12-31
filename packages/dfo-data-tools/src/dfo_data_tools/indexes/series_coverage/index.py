"""In-memory lookups over the coverage rows of a graph release's coverage part
(`dfo_data_tools.release.serving.views.coverage_index`).

Rows are sorted by `(variable, facet_id)`, so each variable's rows form one
contiguous block. Lookups find each requested variable's block by binary
search, filter bound roles with Arrow over those rows alone, then apply year
windows through uint64 masks. `PairRows` uses the same binary search to read
only the requested group. `dfo_data_tools.release.serving.coverage_loader.checked_index` guarantees
`n_obs` equals each row's mask popcount, so it counts years with data. For an annual
observation group that is its observation count (`dfo_data_tools.indexes.series_coverage.schema`). `role_names` maps package
role labels to graph properties.
A variable that declares one role includes `ABSENT_ENTITY` in the column of
the role it lacks, which no lookup returns as a dcid.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.datacommons.sdmx.query import DEFAULT_PLANNING_LANES, plan_request_chunks
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, current_source_scope
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.coverage_types import (
    COVERAGE_ROLE_AXES,
    BoundRoles,
    Estimate,
    FacetCoverage,
    FacetSpan,
    Headline,
    MissingYear,
    Role,
    SeriesSelection,
    ServedExtent,
    VariableCoverage,
    YearCount,
)
from dfo_data_tools.indexes.series_coverage.kernels.bits import (
    popcount64,
)
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import (
    ROLE_COLUMNS,
    SERIES_COLUMNS,
    SeriesKey,
    code_runs,
    decode_codes,
    dictionary_codes,
    int_values,
    key_is_in,
    key_values,
    keys_in,
)
from dfo_data_tools.indexes.series_coverage.kernels.row_masks import (
    admitted_row_mask,
    excluded_row_mask,
    served_row_mask,
)
from dfo_data_tools.indexes.series_coverage.kernels.year_masks import (
    apply_window,
    at_variable_latest,
    latest_year_only,
    mask_matrix,
    series_holding,
    window_words,
    year_bounds,
    year_counts_by_group,
    year_only_words,
    years_of,
)
from dfo_data_tools.indexes.series_coverage.reads.admission import ScopeAdmission
from dfo_data_tools.indexes.series_coverage.reads.filers import FilerReads, SeriesFilers
from dfo_data_tools.indexes.series_coverage.reads.held_cut import HeldBackCut
from dfo_data_tools.indexes.series_coverage.reads.latest import (
    HEADLINE_YEARS,
    FamilyLatest,
    LatestRead,
    MissingGroups,
    elected_count,
    elected_over,
    missing_groups,
    seen_at,
    series_keys,
    series_missing,
    to_build_year,
    year_count,
    year_parties,
)
from dfo_data_tools.indexes.series_coverage.reads.pair_rows import PairRows
from dfo_data_tools.indexes.series_coverage.reads.rows import CoverageRows
from dfo_data_tools.indexes.series_coverage.reads.series_years import (
    FacetYears,
    KeptYears,
    SeriesRead,
    SeriesYears,
    facet_years,
    keeping,
    kept_facets,
    kept_masks,
    series_codes,
)
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    FACET_COLUMN,
    FIRST_YEAR_COLUMN,
    LAST_YEAR_COLUMN,
    N_OBS_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
    FacetMetadata,
    RoleNames,
    YearHorizon,
)
from dfo_data_tools.indexes.series_coverage.summary import CoverageSummary
from dfo_data_tools.indexes.source_facts.held_back import (
    HELD_KINDS,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, axis_for_role

_NO_BINDING: BoundRoles = MappingProxyType({})
_NO_FACET_METADATA: Mapping[str, FacetMetadata] = MappingProxyType({})
# CurrencyUnit dcids are `Currency` plus an upper-case ISO 4217 code (`CurrencyUSD`).
_CURRENCY_UNIT = re.compile(r"Currency([A-Z]{3})")


@dataclass(frozen=True, slots=True)
class ProvenanceShape:
    """The observation periods and flow axes of one provenance's coverage observation group.

    `observation_periods` has each facet's ISO 8601 period, with `None`
    for a facet that has none. `role_axes` has one set per variable: the
    flow axes of its declared roles (one axis for a one-role variable), with
    `None` for a role that `dfo_data_tools.platform.vocabulary.declared_roles.axis_for_role` places on no
    axis.
    """

    observation_periods: frozenset[str | None]
    role_axes: frozenset[frozenset[RoleAxis | None]]


# Output dataclasses live in `coverage_types.py`, so type-only consumers
# avoid importing this module's numpy-dependent bit arithmetic.


@dataclass(frozen=True, slots=True)
class _ProvenanceViews:
    currencies: Mapping[str, frozenset[str]]
    shapes: Mapping[str, ProvenanceShape]


def _provenance_views(
    table: pa.Table,
    role_names: Mapping[str, RoleNames],
    facet_metadata: Mapping[str, FacetMetadata],
) -> _ProvenanceViews:
    """Each provenance's currency codes and shape, from one pass over the
    table's distinct `(variable, facet_id)` pairs.

    A pair counts when its facet has a provenance and its variable has role
    names. Both views read that one population, so every provenance with a
    currency entry also has a shape.
    """
    pairs = (
        table.select([VARIABLE_COLUMN, FACET_COLUMN])
        .group_by([VARIABLE_COLUMN, FACET_COLUMN], use_threads=False)
        .aggregate([])
    )
    codes: dict[str, set[str]] = {}
    periods: dict[str, set[str | None]] = {}
    axes: dict[str, set[frozenset[RoleAxis | None]]] = {}
    for variable, facet_id in zip(
        key_values(pairs[VARIABLE_COLUMN]), key_values(pairs[FACET_COLUMN]), strict=True
    ):
        metadata = facet_metadata.get(facet_id)
        names = role_names.get(variable)
        if metadata is None or metadata.provenance_id is None or names is None:
            continue
        provenance = metadata.provenance_id
        periods.setdefault(provenance, set()).add(metadata.observation_period)
        axes.setdefault(provenance, set()).add(
            frozenset(axis_for_role(role) for role in names.declared)
        )
        if (
            metadata.unit is not None
            and (match := _CURRENCY_UNIT.fullmatch(metadata.unit)) is not None
        ):
            codes.setdefault(provenance, set()).add(match.group(1))
    return _ProvenanceViews(
        currencies=MappingProxyType(
            {provenance: frozenset(found) for provenance, found in codes.items()}
        ),
        shapes=MappingProxyType(
            {
                provenance: ProvenanceShape(
                    observation_periods=frozenset(found), role_axes=frozenset(axes[provenance])
                )
                for provenance, found in periods.items()
            }
        ),
    )


class CoverageIndex:
    def __init__(
        self,
        table: pa.Table,
        role_names: Mapping[str, RoleNames],
        facet_metadata: Mapping[str, FacetMetadata] = _NO_FACET_METADATA,
        *,
        horizon: YearHorizon,
        build_year: int | None = None,
        withheld: Mapping[tuple[str, str], frozenset[str]] | None = None,
    ) -> None:
        """Dictionary-encodes key columns, sorts rows by `(variable, facet_id)` and ORs each
        pair's year masks into one (`_pair_year_masks`), which `years_held` reads.

        `build_year` is the calendar year the coverage was read in, the last year a
        `latest` read elects (`elected_family_year`). None does not set any last year.
        `withheld` is the providers the build left out by `(variable, provenance)`
        (`dfo_data_tools.release.parts.coverage.withheld_rows`), which `withheld_donors` reads.

        Raises `ValueError` if mask columns differ from `horizon` or a
        `(variable, facet_id, donor, recipient)` key repeats.
        """
        self._rows = CoverageRows.from_table(table, horizon)
        self._horizon = horizon
        self._build_year = build_year
        self._withheld: Mapping[tuple[str, str], frozenset[str]] = MappingProxyType(
            dict(withheld or {})
        )
        self._role_names = dict(role_names)
        self._facet_metadata = dict(facet_metadata)
        views = _provenance_views(self._rows.table, self._role_names, self._facet_metadata)
        self._provenance_currencies = views.currencies
        self._provenance_shapes = views.shapes
        self._facet_summary = CoverageSummary(
            self._rows.table,
            variable_codes=self._rows.variable_codes,
            facet_metadata=self._facet_metadata,
        )
        self._admission = ScopeAdmission(self._facet_metadata)
        self._filers = FilerReads(self._rows, self._facet_metadata)
        self._cut = HeldBackCut(
            facet_ids=self._rows.facet_ids, facet_metadata=self._facet_metadata, horizon=horizon
        )

    def withheld_donors(self, variable: str, provenances: Iterable[str]) -> frozenset[str]:
        """The providers whose rows of `variable` under any of `provenances`, a table's member
        provenances (`CodeIndex.provenances_of`), the build left out, since the variable
        counts official finance alone there (`dfo_data_tools.indexes.code_index.views.donor_classes`). Empty where it left
        none out."""
        return frozenset(
            donor
            for provenance in provenances
            for donor in self._withheld.get((variable, provenance), ())
        )

    @property
    def build_year(self) -> int | None:
        """The calendar year the coverage was read in, from the release manifest's read
        timestamp, or None for an index built without one. A `latest` read elects no later year
        (`elected_family_year`), since a later year would include projections."""
        return self._build_year

    @property
    def horizon(self) -> YearHorizon:
        """The years this index's year masks represent, the release's
        mask horizon. A caller clamping a requested window to what coverage can
        confirm reads `horizon.epoch_year`/`horizon.max_year`."""
        return self._horizon

    @property
    def role_names(self) -> Mapping[str, RoleNames]:
        """Maps variables to their loaded provider and recipient role names.

        Every covered variable has an entry. The job may also record role
        names for variables without coverage rows.
        """
        return self._role_names

    @property
    def facet_metadata(self) -> Mapping[str, FacetMetadata]:
        """Loaded facet metadata, used to rank this index's coverage results.

        `checked_index` requires an entry for every facet of the rows. Direct
        construction defaults to an empty map.
        """
        return self._facet_metadata

    @property
    def provenance_currencies(self) -> Mapping[str, frozenset[str]]:
        """Maps each provenance id to the ISO 4217 codes of its covered facets' currency units.

        Built when the index loads, in the same pass and from the same
        distinct `(variable, facet_id)` pairs as `provenance_shapes`, so a
        facet counts only when coverage rows use it and its variable has role
        names. A unit counts when its dcid is `Currency` plus an upper-case
        three-letter code (`CurrencyUSD` gives `USD`). Other units and facets
        without a provenance or unit are skipped. A provenance with no covered
        currency facets has no entry, and every provenance with an entry also
        has one in `provenance_shapes`.
        """
        return self._provenance_currencies

    @property
    def provenance_shapes(self) -> Mapping[str, ProvenanceShape]:
        """Maps each provenance id to the periods and flow axes of its coverage observation group.

        Built when the index loads from the distinct `(variable, facet_id)`
        pairs of the coverage rows. A facet's provenance and period come from
        `facet_metadata`, and a variable's axes come from `role_names`. Pairs
        whose facet has no provenance, or whose variable has no role names,
        are skipped. A provenance with no coverage rows has no entry, which
        means unknown, because `dfo_data_tools.release.parts.coverage.coverage_rows` keeps only
        role-bearing variables.
        """
        return self._provenance_shapes

    @property
    def facet_summary(self) -> CoverageSummary:
        """Each variable's facets across the build, with their metadata, years, observation
        counts and parties by role, built when the index loads so a reload swaps it with
        the rows (`dfo_data_tools.indexes.series_coverage.summary`)."""
        return self._facet_summary

    @property
    def num_rows(self) -> int:
        return self._rows.table.num_rows

    def variable_provenances(self) -> dict[str, tuple[str, ...]]:
        """Maps each covered variable to the sorted provenances of its coverage facets.

        Read from the distinct `(variable, facet_id)` pairs of the coverage rows through
        `facet_metadata`. A facet with no metadata entry or no provenance adds none, so a
        variable whose facets all lack one maps to `()`.
        """
        pairs = (
            self._rows.table.select([VARIABLE_COLUMN, FACET_COLUMN])
            .group_by([VARIABLE_COLUMN, FACET_COLUMN], use_threads=False)
            .aggregate([])
        )
        found: dict[str, set[str]] = {}
        for variable, facet_id in zip(
            key_values(pairs[VARIABLE_COLUMN]), key_values(pairs[FACET_COLUMN]), strict=True
        ):
            provenances = found.setdefault(variable, set())
            metadata = self._facet_metadata.get(facet_id)
            if metadata is not None and metadata.provenance_id is not None:
                provenances.add(metadata.provenance_id)
        return {variable: tuple(sorted(provenances)) for variable, provenances in found.items()}

    def dataset_parties(self, provenances: Collection[str]) -> dict[str, frozenset[RoleAxis]]:
        """Every provider and recipient on a row with an observation whose facet includes one of
        `provenances`, with the flow axes it is published on: `origin` as a provider,
        `destination` as a recipient.

        A one-role variable's absent role is no party. A provenance with no facet in the build
        adds none.
        """
        facets = {
            facet_id
            for facet_id, metadata in self._facet_metadata.items()
            if metadata.provenance_id in provenances
        }
        axes: dict[str, set[RoleAxis]] = {}
        for role, axis in COVERAGE_ROLE_AXES.items():
            by_facet = self.grouped(by=(role, "facet_id"))
            for party, facet_id in zip(
                key_values(by_facet[role]), key_values(by_facet[FACET_COLUMN]), strict=True
            ):
                if facet_id in facets and party != ABSENT_ENTITY:
                    axes.setdefault(party, set()).add(axis)
        return {party: frozenset(found) for party, found in axes.items()}

    def _member_rows(self, *, variables: Sequence[str], bound: BoundRoles) -> pa.Table:
        """The rows of `variables` surviving `bound` (`CoverageRows.positions`), in table order,
        less those the request's source scope does not admit (`ScopeAdmission.admit_scoped`). The
        cost follows the variables' rows rather than the table."""
        return self._admission.admit_scoped(
            self._rows.table.take(self._rows.positions(variables, bound))
        )

    def _candidate_member_rows(self, *, variables: Sequence[str], bound: BoundRoles) -> pa.Table:
        """Rows that can validate a facet choice, independently of request scope.

        A pinned facet may replace the request's current provenance scope, so validating
        that pin must see every globally admitted provenance at the bound role tuples.
        This deliberately skips per-observation group source admission, which remains a
        served-read concern in :meth:`_member_rows`.
        """
        rows = self._rows.table.take(self._rows.positions(variables, bound))
        admitted = self._admission.admitted_facets(
            current_catalogue().is_admitted, unattributed=True
        )
        return rows.filter(key_is_in(rows[FACET_COLUMN], admitted))

    def admitted_pairs(
        self, *, variable: str, bound: BoundRoles = _NO_BINDING
    ) -> Mapping[str, frozenset[tuple[str, str]]] | None:
        """The source-admitted provider/recipient pairs per facet for one variable.

        ``None`` is the unscoped sentinel.  An empty mapping means a scoped
        request admitted no coverage rows, which must differ from serving an
        unscoped response.
        """
        if current_source_scope() is None:
            return None
        rows = self._member_rows(variables=[variable], bound=bound)
        admitted: dict[str, set[tuple[str, str]]] = {}
        for facet_id, donor, recipient in zip(
            key_values(rows[FACET_COLUMN]),
            key_values(rows[DONOR_COLUMN]),
            key_values(rows[RECIPIENT_COLUMN]),
            strict=True,
        ):
            admitted.setdefault(facet_id, set()).add((donor, recipient))
        return {facet_id: frozenset(pairs) for facet_id, pairs in admitted.items()}

    def _filtered(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        first_year: int | None,
        last_year: int | None,
    ) -> pa.Table:
        filtered = self._member_rows(variables=variables, bound=bound)
        return apply_window(
            filtered, horizon=self._horizon, first_year=first_year, last_year=last_year
        )

    def filter_candidates(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> list[VariableCoverage]:
        """Returns variables with surviving rows and their facet coverage.

        `year_counts` sums each facet's row masks after window clipping.
        Variables and facets with no rows in the window are omitted.
        """
        filtered = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        return self._variable_coverages(filtered)

    def filter_facet_candidates(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
        include: frozenset[str] | None = None,
    ) -> list[VariableCoverage]:
        """Return globally admitted facet candidates under role and year bounds.

        Unlike :meth:`filter_candidates`, this is for validating a prospective
        facet pin or listing replacements for one.  It ignores a request's active
        source scope and per-observation group DFO precedence, while still excluding unknown,
        globally unavailable, and disabled-UN provenances.

        With `include`, each facet has only the years a read opting in to `include`
        serves (`HeldBackCut.cut`): with no opt-in, no year of a source's partial period and no
        projected facet, so its `n_obs` counts the points such a read serves. A facet
        left with no year is omitted. Without it, every year counts.

        Raises:
            CatalogueNotBound: `include` is given without `"partial"`, a judged facet
                has a year, and no origin catalogue is bound (`held_back.cut_catalogue`).
        """
        filtered = apply_window(
            self._candidate_member_rows(variables=variables, bound=bound),
            horizon=self._horizon,
            first_year=first_year,
            last_year=last_year,
        )
        if include is not None and filtered.num_rows:
            filtered = self._cut.cut_rows(filtered, include)
        return self._variable_coverages(filtered)

    def _variable_coverages(self, filtered: pa.Table) -> list[VariableCoverage]:
        """Each variable of `filtered` with its facets' coverage (`_facet_coverages`), the
        facets sorted by id. Empty when `filtered` has no row."""
        if filtered.num_rows == 0:
            return []
        by_variable: dict[str, list[FacetCoverage]] = {}
        for (variable,), facet in self._facet_coverages(filtered, role_columns=()):
            by_variable.setdefault(variable, []).append(facet)
        result: list[VariableCoverage] = []
        for variable, facets in by_variable.items():
            facets_sorted = tuple(sorted(facets, key=lambda f: f.facet_id))
            result.append(
                VariableCoverage(
                    variable=variable,
                    facets=facets_sorted,
                    n_obs=sum(f.n_obs for f in facets_sorted),
                    first_year=min(f.first_year for f in facets_sorted),
                    last_year=max(f.last_year for f in facets_sorted),
                )
            )
        return result

    def _pairs_with_data(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        pair_roles: Sequence[Role],
        first_year: int | None,
        last_year: int | None,
        facet_candidates: bool = False,
    ) -> tuple[pa.Table, np.ndarray, np.ndarray]:
        """The rows of `variables` surviving `bound` over every year, each row's pair key (its
        variable and its dcid on each role in `pair_roles`, as one integer), and the distinct
        keys of the pairs with a row with data inside `[first_year, last_year]`, every row
        when both bounds are open, since each row has data. `pair_count` and
        `pair_facet_candidates` both select pairs here. `facet_candidates` reads the rows
        `filter_facet_candidates` reads (`_candidate_member_rows`) in place of the served
        rows (`_member_rows`)."""
        member_rows = self._candidate_member_rows if facet_candidates else self._member_rows
        rows = member_rows(variables=variables, bound=bound).combine_chunks()
        if rows.num_rows == 0:
            empty = np.empty(0, dtype=np.int64)
            return rows, empty, empty
        keys = np.zeros(rows.num_rows, dtype=np.int64)
        for column in (VARIABLE_COLUMN, *(ROLE_COLUMNS[role] for role in pair_roles)):
            width = len(cast("pa.DictionaryArray", rows[column].chunk(0)).dictionary)
            keys = keys * width + dictionary_codes(rows[column]).astype(np.int64)
        held = keys
        if first_year is not None or last_year is not None:
            window = window_words(self._horizon, first_year=first_year, last_year=last_year)
            held = keys[((mask_matrix(rows, self._horizon) & window) != 0).any(axis=1)]
        # Arrow's hash-based distinct runs about twice as fast as `np.unique`'s sort here.
        return rows, keys, pc.unique(pa.array(held)).to_numpy()

    def pair_facet_candidates(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        pair_roles: Sequence[Role],
        first_year: int | None = None,
        last_year: int | None = None,
        facet_candidates: bool = False,
    ) -> dict[tuple[str, tuple[str, ...]], tuple[FacetCoverage, ...]]:
        """Each pair's facet coverage over every year with observations, keyed by `(variable, dcids)`
        with one dcid per role in `pair_roles`, in that order, and facets sorted by
        `facet_id`, for pairs with data inside `[first_year, last_year]` (every pair
        with data when both bounds are open). A pair's facets are not clipped to the range.

        A pair is what a per-pair preview binds: its variable and one dcid on each role in
        `pair_roles`, with `bound` limiting those dcids. Rows on a role outside `pair_roles`
        pool into the pair, as `filter_candidates` pools them for a request binding that
        pair alone, so each value equals `filter_candidates(variables=[variable],
        bound=<the pair's dcids>)`'s facets from one grouped read. With `facet_candidates`,
        each value equals `filter_facet_candidates`' facets for the pair instead: every
        globally admitted facet, with no source scope or per-observation group precedence.
        """
        rows, keys, kept = self._pairs_with_data(
            variables=variables,
            bound=bound,
            pair_roles=pair_roles,
            first_year=first_year,
            last_year=last_year,
            facet_candidates=facet_candidates,
        )
        if kept.size == 0:
            return {}
        if not (in_kept := np.isin(keys, kept)).all():
            rows = rows.filter(pa.array(in_kept))
        by_pair: dict[tuple[str, tuple[str, ...]], list[FacetCoverage]] = {}
        role_columns = tuple(ROLE_COLUMNS[role] for role in pair_roles)
        for (variable, *dcids), facet in self._facet_coverages(rows, role_columns=role_columns):
            by_pair.setdefault((variable, tuple(dcids)), []).append(facet)
        return {
            key: tuple(sorted(facets, key=lambda f: f.facet_id)) for key, facets in by_pair.items()
        }

    def pair_count(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        pair_roles: Sequence[Role],
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """How many pairs `pair_facet_candidates` returns for the same arguments: pairs
        with data inside `[first_year, last_year]`, counted without building any pair's
        facet coverage."""
        _rows, _keys, kept = self._pairs_with_data(
            variables=variables,
            bound=bound,
            pair_roles=pair_roles,
            first_year=first_year,
            last_year=last_year,
        )
        return int(kept.size)

    def series_counts(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> dict[str, dict[str, int]]:
        """How many observation groups each facet of each of `variables` has under `bound` with data inside `[first_year, last_year]`, read in one pass: one observation group per provider-recipient pair, and `{}` for a variable with none. Materialisation ranks a role-bearing member's facets by this count before their years and observations (`dfo_data_tools.materialise.facets.facets.rank_candidates`)."""
        rows = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        counts: dict[str, dict[str, int]] = {variable: {} for variable in variables}
        for variable, facet_id in zip(
            key_values(rows[VARIABLE_COLUMN]), key_values(rows[FACET_COLUMN]), strict=True
        ):
            by_facet = counts[variable]
            by_facet[facet_id] = by_facet.get(facet_id, 0) + 1
        return counts

    def union_series_count(
        self,
        *,
        variable: str,
        facet_ids: Iterable[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """How many observation groups for `variable` under `bound` have data in any facet in `facet_ids` inside `[first_year, last_year]`. Materialisation uses this count to rank a joined candidate (`dfo_data_tools.materialise.facets.candidates.union_count`). `series_counts` gives the count for a single facet."""
        wanted = frozenset(facet_ids)
        rows = self._filtered(
            variables=[variable], bound=bound, first_year=first_year, last_year=last_year
        )
        return len(
            {
                (donor, recipient)
                for facet_id, donor, recipient in zip(
                    key_values(rows[FACET_COLUMN]),
                    key_values(rows[DONOR_COLUMN]),
                    key_values(rows[RECIPIENT_COLUMN]),
                    strict=True,
                )
                if facet_id in wanted
            }
        )

    def facet_spans(
        self, *, variables: Sequence[str], bound: BoundRoles = _NO_BINDING
    ) -> dict[tuple[str, str], FacetSpan]:
        """Each `(variable, facet_id)`'s `n_obs`, first and last years with data
        and first observation group's end under `bound`, over every year: the `n_obs`, `first_year`,
        `last_year` and `first_series_end` `filter_candidates` states for the same rows with
        no window, read from the row columns in one grouped pass that builds no year counts.
        A bulk election ranks and continues a facet across up to 1.6M rows by these, the
        values a mint reads (`dfo_data_tools.materialise.facets.candidates.coverage_probe`)."""
        rows = self._member_rows(variables=variables, bound=bound)
        if rows.num_rows == 0:
            return {}
        grouped = rows.group_by([VARIABLE_COLUMN, FACET_COLUMN]).aggregate(
            (
                (N_OBS_COLUMN, "sum"),
                (FIRST_YEAR_COLUMN, "min"),
                (LAST_YEAR_COLUMN, "max"),
                (LAST_YEAR_COLUMN, "min"),
            )
        )
        return {
            (variable, facet_id): FacetSpan(
                n_obs=n_obs, first_year=first, last_year=last, first_series_end=series_end
            )
            for variable, facet_id, n_obs, first, last, series_end in zip(
                key_values(grouped[VARIABLE_COLUMN]),
                key_values(grouped[FACET_COLUMN]),
                int_values(grouped[f"{N_OBS_COLUMN}_sum"]),
                int_values(grouped[f"{FIRST_YEAR_COLUMN}_min"]),
                int_values(grouped[f"{LAST_YEAR_COLUMN}_max"]),
                int_values(grouped[f"{LAST_YEAR_COLUMN}_min"]),
                strict=True,
            )
        }

    def _facet_coverages(
        self, rows: pa.Table, *, role_columns: Sequence[str]
    ) -> list[tuple[tuple[str, ...], FacetCoverage]]:
        """`rows` grouped by variable, then `role_columns`, then facet, each group's masks
        summed into one `FacetCoverage`, keyed by its variable and role dcids, with the
        earliest of its rows' last years as the end of its first observation group to end."""
        keys = [VARIABLE_COLUMN, *role_columns, FACET_COLUMN]
        masks = self._horizon.mask_columns
        # The rows of a group share few mask patterns, so their years are counted once for
        # each pattern and weighted by its rows.
        patterns = rows.group_by([*keys, *masks]).aggregate(
            (([], "count_all"), (LAST_YEAR_COLUMN, "min"))
        )
        # One thread keeps each group's lists in one order.
        grouped = patterns.group_by(keys, use_threads=False).aggregate(
            (
                *((name, "list") for name in masks),
                ("count_all", "list"),
                (f"{LAST_YEAR_COLUMN}_min", "min"),
            )
        )
        # Arrow stubs mark `to_pylist()` values nullable. Writers populate
        # every non-nullable `YearHorizon.schema` field, as these casts record.
        key_columns = [key_values(grouped[column]) for column in (VARIABLE_COLUMN, *role_columns)]
        facets_col = key_values(grouped[FACET_COLUMN])
        *words, pattern_rows = (
            cast("pa.ListArray", grouped[f"{name}_list"].combine_chunks())
            for name in (*masks, "count_all")
        )
        lengths = pattern_rows.value_lengths().to_numpy()
        counts = year_counts_by_group(
            [listed.flatten().to_numpy() for listed in words],
            rows=pattern_rows.flatten().to_numpy(),
            starts=np.cumsum(lengths) - lengths,
            horizon=self._horizon,
        )
        series_ends = int_values(grouped[f"{LAST_YEAR_COLUMN}_min_min"])
        result: list[tuple[tuple[str, ...], FacetCoverage]] = []
        for row, (facet_id, year_counts) in enumerate(zip(facets_col, counts, strict=True)):
            result.append(
                (
                    tuple(column[row] for column in key_columns),
                    FacetCoverage(
                        facet_id=facet_id,
                        n_obs=sum(year_counts.values()),
                        first_year=min(year_counts),
                        last_year=max(year_counts),
                        year_counts=year_counts,
                        first_series_end=series_ends[row],
                    ),
                )
            )
        return result

    def grouped(
        self, *, by: Sequence[SeriesKey], variables: Sequence[str] | None = None
    ) -> pa.Table:
        """One row per distinct combination of the `by` key columns among
        the rows with an observation, of `variables` or of every variable
        when `None`, in one pass over those rows.

        The `by` columns keep the index's dictionary encoding. `first_year`
        and `last_year` are the first and last year any row of the
        combination has data, read from the year masks.
        """
        rows = (
            self._rows.table
            if variables is None
            else self._member_rows(variables=variables, bound=_NO_BINDING)
        )
        # A group's highest year bit is that of its largest mask, and its
        # lowest that of its smallest lowest-bit, so both come from Arrow
        # aggregates without a row-sized year column.
        columns: dict[str, pa.ChunkedArray] = {name: rows[name] for name in by}
        zero, one = pa.scalar(0, pa.uint64()), pa.scalar(1, pa.uint64())
        for name in self._horizon.mask_columns:
            mask = rows[name]
            lowest_bit = pc.bit_wise_and(mask, pc.add(pc.bit_wise_not(mask), one))
            columns[f"{name}_low"] = pc.if_else(pc.equal(mask, zero), None, lowest_bit)
            columns[f"{name}_high"] = mask
        spans = (
            pa.table(columns)
            .group_by(list(by), use_threads=False)
            .aggregate(
                tuple(
                    aggregate
                    for name in self._horizon.mask_columns
                    for aggregate in ((f"{name}_low", "min"), (f"{name}_high", "max"))
                )
            )
        )
        lows, highs = (
            np.column_stack(
                [
                    spans[f"{name}_{suffix}"].fill_null(zero).to_numpy().astype(np.uint64)
                    for name in self._horizon.mask_columns
                ]
            )
            for suffix in ("low_min", "high_max")
        )
        observed = (highs != 0).any(axis=1)
        first_years, _ = year_bounds(lows[observed], self._horizon)
        _, last_years = year_bounds(highs[observed], self._horizon)
        return pa.table(
            {
                **{name: spans[name].filter(pa.array(observed)) for name in by},
                FIRST_YEAR_COLUMN: pa.array(first_years, type=pa.uint16()),
                LAST_YEAR_COLUMN: pa.array(last_years, type=pa.uint16()),
            }
        )

    def pair_rows(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> PairRows:
        """Every row of `variables` surviving `bound` and the `[first_year,
        last_year]` window, stored in columnar form as `PairRows`: one row per
        (variable, facet_id, provider, recipient) observation group, with `n_obs`/
        `first_year`/`last_year`/`year_mask` window-clipped by
        `apply_window`. `bound` filters rows the same way it does for
        `filter_candidates`, so a surviving row keeps its real dcid on the
        axis `bound` leaves open, and a role bound to an empty set matches
        nothing (`BoundRoles`).
        """
        return PairRows(
            self._filtered(
                variables=variables, bound=bound, first_year=first_year, last_year=last_year
            ),
            horizon=self._horizon,
            variable_codes=self._rows.variable_codes,
            facet_codes=self._rows.facet_codes,
        )

    def open_axis(
        self,
        *,
        variables: Sequence[str],
        axis: Role,
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> frozenset[str]:
        """Every distinct dcid on `axis` across the rows surviving `bound`
        and the window for `variables`. For example, every recipient with data,
        `axis="recipient"`, under `bound={"donor": frozenset({"country/FRA"})}`.
        Replaces one of `discover_role_scope`'s three `availability_values`
        reads (`role_scope.py`).
        """
        filtered = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        if filtered.num_rows == 0:
            return frozenset()
        found = cast("list[str]", pc.unique(filtered[ROLE_COLUMNS[axis]]).to_pylist())
        return frozenset(found) - {ABSENT_ENTITY}

    def axis_years(
        self,
        *,
        variables: Sequence[str],
        axis: Role,
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
        facets: Collection[str] | None = None,
        include: frozenset[str] | None = None,
    ) -> dict[str, tuple[int, int]]:
        """The dcids `open_axis` gives, with the first and last year any of its rows
        has data within the window, counting only the rows of the facet ids `facets` when
        given. With `include`, the years are those a read serves after the withheld-period cut
        (`HeldBackCut.cut`), as `series_years` reads them."""
        if include is not None:
            found = self.axis_facet_years(
                variables=variables,
                bound=bound,
                first_year=first_year,
                last_year=last_year,
                facets=facets,
                include=include,
            )
            if found is None:
                return {}
            column = ROLE_COLUMNS[axis]
            codes = dictionary_codes(found.rows[column])
            order = np.argsort(codes, kind="stable")
            ordered = codes[order]
            starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
            masks = np.bitwise_or.reduceat(found.masks[order], starts)
            first, last = year_bounds(masks, self._horizon)
            dictionary = cast("pa.DictionaryArray", found.rows[column].chunk(0)).dictionary
            return {
                dcid: (int(lo), int(hi))
                for dcid, lo, hi in zip(
                    decode_codes(dictionary, ordered[starts]), first, last, strict=True
                )
                if dcid != ABSENT_ENTITY
            }
        filtered = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        if facets is not None:
            filtered = filtered.filter(key_is_in(filtered[FACET_COLUMN], frozenset(facets)))
        if filtered.num_rows == 0:
            return {}
        column = ROLE_COLUMNS[axis]
        grouped = filtered.group_by([column], use_threads=False).aggregate(
            ((FIRST_YEAR_COLUMN, "min"), (LAST_YEAR_COLUMN, "max"))
        )
        return {
            dcid: (first, last)
            for dcid, first, last in zip(
                key_values(grouped[column]),
                int_values(grouped[f"{FIRST_YEAR_COLUMN}_min"]),
                int_values(grouped[f"{LAST_YEAR_COLUMN}_max"]),
                strict=True,
            )
            if dcid != ABSENT_ENTITY
        }

    def axis_facet_years(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
        facets: Collection[str] | None = None,
        include: frozenset[str] | None = None,
    ) -> FacetYears | None:
        """The coverage rows `axis_years` reads, with its years within the window
        (`FacetYears`), after the withheld-period cut with `include` (`HeldBackCut.cut`). None
        when no row has a year there."""
        filtered = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        if facets is not None:
            filtered = filtered.filter(key_is_in(filtered[FACET_COLUMN], frozenset(facets)))
        if filtered.num_rows == 0:
            return None
        filtered = filtered.combine_chunks()
        masks = mask_matrix(filtered, self._horizon)
        if include is not None:
            filtered, masks = self._cut.cut(filtered, masks, include)
            held = masks.any(axis=1)
            if not held.any():
                return None
            filtered, masks = filtered.filter(pa.array(held)), masks[held]
        return FacetYears(
            rows=filtered.select([VARIABLE_COLUMN, FACET_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN]),
            masks=masks,
        )

    def headline(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        served: Iterable[tuple[str, str, str | None, str | None]] | None = None,
        excluded: Iterable[tuple[str, Role, str]] = (),
        first_year: int | None = None,
        last_year: int | None = None,
        elected: Mapping[str, int] | None = None,
        include: frozenset[str] = frozenset(),
        latest_read: LatestRead | None = None,
        kept_years: KeptYears | None = None,
    ) -> Headline | None:
        """Count indexed observations, groups and distinct dcids by role.

        `first_year` and `last_year` select the latest year from the rows that
        survive `bound`. Count that year and up to two preceding calendar years
        in `recent_years`, newest first. Include years before the window and years
        with zero observations, stopping at the horizon's `epoch_year`. Return None
        if no row survives the selection and window.

        For `latest` reads, `elected` supplies each variable's elected year
        (`elected_family_year`). A variable omitted from `elected` uses its latest
        year up to `build_year`. The headline counts only variables whose chosen
        year is the newest. If every row comes after `build_year`, use the latest
        available year. `recent_years` counts all eligible rows and ends at the
        latest year up to `build_year`, or the latest available year if all rows
        come later.

        `served` filters to preview rows by `(variable, facet_id, recipient, donor)`,
        where None on a role matches any dcid. Pair previews select facets per pair.
        Bulk previews select one facet everywhere. Count years only from selected facets.
        `served=None` keeps all rows. `excluded` then drops each matching
        `(variable, role, dcid)` regardless of facet.

        An observation group has key `(variable, recipient, donor)`. Each group
        contributes one observation per year after facets sharing provenance, method
        and unit are collapsed (`dfo_data_tools.materialise.frames.facet_collapse`). The wire format keeps
        `observations` and `series` separate as `"N observations across M series"`.
        `role_counts` omits roles absent from all active rows. `HeldBackCut.cut` filters
        partial periods and projected facets unless enabled in `include`. `kept_years` limits
        each group's years as in `series_years`.

        A read that served its elected year passes `latest_read` (`LatestRead`).
        Groups read but absent from the result count as missing in that year. For
        unread groups, or all groups when `latest_read` is None, use the index's
        dates. `missing` reports the groups omitted from the cross-section
        (`missing_year`). `recent_years` always uses the index counts.
        """
        kept = self._kept_rows(
            variables=variables, bound=bound, served=served, excluded=excluded, include=include
        )
        if kept is None:
            return None
        rows, masks = kept
        if kept_years is not None:
            masks = masks & kept_masks(rows, kept_years, horizon=self._horizon)
        window = window_words(self._horizon, first_year=first_year, last_year=last_year)
        combined = np.bitwise_or.reduce(masks, axis=0) & window
        if not combined.any():
            return None
        if (
            elected is not None
            and (
                built := to_build_year(combined, horizon=self._horizon, build_year=self._build_year)
            ).any()
        ):
            combined = built
        latest_year = int(year_bounds(combined[None, :], self._horizon)[1][0])
        earliest = max(latest_year - HEADLINE_YEARS + 1, self._horizon.epoch_year)
        recent_years = tuple(
            year_count(rows, masks, year, horizon=self._horizon)
            for year in range(latest_year, earliest - 1, -1)
        )
        if elected is None:
            counted, missing = recent_years[0], None
        else:
            seen = (
                seen_at(rows, masks, max(elected.values()), latest_read, horizon=self._horizon)
                if elected and latest_read is not None
                else masks
            )
            counted = elected_count(
                rows,
                seen,
                elected,
                horizon=self._horizon,
                build_year=self._build_year,
                variable_codes=self._rows.variable_codes,
            )
            missing = series_missing(
                rows, masks, latest_read=latest_read, year=counted.year, horizon=self._horizon
            )
        return Headline(
            year=counted.year,
            observations=counted.observations,
            series=counted.series,
            role_counts=counted.role_counts,
            recent_years=recent_years,
            missing=missing,
        )

    def year_counts(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        years: Collection[int],
        include: frozenset[str],
    ) -> dict[int, YearCount]:
        """The counts of each of `years` in which a row of `variables` has data, read once.
        `bound` and `include` select rows as in `headline`."""
        kept = self._kept_rows(
            variables=variables, bound=bound, served=None, excluded=(), include=include
        )
        if kept is None:
            return {}
        counts = (
            year_count(*kept, year, horizon=self._horizon) for year in self._represented(years)
        )
        return {count.year: count for count in counts if count.series}

    def year_parties(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        years: Collection[int],
        served: Iterable[tuple[str, str, str | None, str | None]],
        excluded: Iterable[tuple[str, Role, str]],
        include: frozenset[str],
        kept_years: KeptYears | None,
    ) -> dict[int, dict[Role, frozenset[str]]]:
        """The dcids each role has with data in each of `years`, read once, without the count of
        observation groups `headline` makes. The other arguments select rows as they do there. A
        year with no row has no entry."""
        kept = self._kept_rows(
            variables=variables, bound=bound, served=served, excluded=excluded, include=include
        )
        if kept is None:
            return {}
        rows, masks = kept
        if kept_years is not None:
            masks = masks & kept_masks(rows, kept_years, horizon=self._horizon)
        return {
            year: parties
            for year in self._represented(years)
            if (parties := year_parties(rows, masks, year, horizon=self._horizon))
        }

    def _represented(self, years: Collection[int]) -> list[int]:
        """The years of `years` the horizon has."""
        horizon = self._horizon
        return [year for year in years if horizon.epoch_year <= year <= horizon.max_year]

    def missing_at(
        self,
        *,
        selection: SeriesSelection,
        latest_read: LatestRead | None,
        year: int,
        include: frozenset[str] = frozenset(),
    ) -> MissingYear | None:
        """Find groups in `selection` omitted from the `latest` cross-section for `year`.

        Use `latest_read` to decide observed presence. If it is None, use the index.
        Date the missing groups from the index after filtering excluded periods
        (`series_years`, `missing_year`).
        """
        found = self.missing_groups_at(
            selection=selection, latest_read=latest_read, year=year, include=include
        )
        return None if found is None else found.counted()

    def missing_groups_at(
        self,
        *,
        selection: SeriesSelection,
        latest_read: LatestRead | None,
        year: int,
        include: frozenset[str] = frozenset(),
    ) -> MissingGroups | None:
        """The groups that `missing_at` counts."""
        found = self.series_years(
            variables=selection.variables,
            bound=selection.bound,
            served=selection.served,
            excluded=selection.excluded,
            include=include,
        )
        if found is None:
            return None
        return missing_groups(
            found.key_rows, found.masks, latest_read=latest_read, year=year, horizon=self._horizon
        )

    def unread_at(
        self,
        *,
        selection: SeriesSelection,
        latest_read: LatestRead,
        year: int,
        include: frozenset[str] = frozenset(),
    ) -> pa.Table:
        """The observation groups of `selection` that `latest_read` did not read and the index dates in
        `year`, less the years excluded by `include` (`series_years`), as a
        table of the observation group key columns (`series_keys`). A read that read every observation group
        (`LatestRead.read` None) leaves none: a `latest` cross-section serving `year` excludes
        these observation groups from the index-dated set (`missing_year`)."""
        none = series_keys(())
        if latest_read.read is None:
            return none
        found = self.series_years(
            variables=selection.variables,
            bound=selection.bound,
            served=selection.served,
            excluded=selection.excluded,
            include=include,
        )
        if found is None:
            return none
        indexed = year_only_words(found.masks, year, self._horizon).any(axis=1)
        unread = indexed & ~keys_in(found.key_rows, latest_read.read)
        return found.key_rows.filter(pa.array(unread))

    def elected_family_year(
        self,
        *,
        selections: Iterable[SeriesSelection],
        admits: Callable[[str, str], bool] | None = None,
        include: frozenset[str] = frozenset(),
    ) -> int | None:
        """Elect one year for all variables in a `latest` read.

        Pool the groups selected across variables, then apply `elected_year` up to
        `build_year`, excluding partial and projected periods unless requested in
        `include`. Each group key is `(variable, recipient, donor)`, so distinct
        variables contribute distinct groups. Return None if no group has a year up
        to `build_year`. A group without a row in the elected year serves nothing.

        Datasets group mints and staleness checks (`dfo_data_tools.materialise.run.served_rows.family_latest_year`),
        Search answers (`retrieval.coverage.plan_election`) and sources rows (`family_latest`)
        use this election.
        """
        found = self.family_latest(selections=selections, admits=admits, include=include)
        return None if found is None else found.year

    def family_latest(
        self,
        *,
        selections: Iterable[SeriesSelection],
        admits: Callable[[str, str], bool] | None = None,
        include: frozenset[str] = frozenset(),
    ) -> FamilyLatest | None:
        """The year a `latest` read of `selections` serves (`elected_family_year`) and how many
        selected observation groups have a row in that year. The count matches the read's headline
        (`headline` with every variable electing that year). Returns `None` when no selected
        observation groups have a year through `build_year`.

        Search's answer elects through `elected_family_year` (`retrieval.coverage
        .plan_election`), and a sources row states the year and count its request answers
        through this function (`search.engine.sources.mint`)."""
        pooled: list[np.ndarray] = []
        for selection in selections:
            read = self._series_read(
                variables=selection.variables,
                bound=selection.bound,
                served=selection.served,
                excluded=selection.excluded,
                admits=admits,
                first_year=None,
                last_year=None,
                include=include,
            )
            if read is not None:
                pooled.append(read.masks)
        if not pooled:
            return None
        masks = np.concatenate(pooled)
        year = elected_over(masks, horizon=self._horizon, build_year=self._build_year)
        if year is None:
            return None
        return FamilyLatest(year=year, series=series_holding(masks, year, self._horizon))

    def elected_years(
        self,
        *,
        selections: Iterable[SeriesSelection],
        reads: Sequence[Collection[str]],
        admits: Callable[[str, str], bool] | None = None,
    ) -> list[int | None]:
        """The year a `latest` read of each of `reads`, a set of variables, elects over its own
        observation groups among those of `selections`: for each, what `elected_family_year`
        gives for its variables alone. The coverage rows are read once for all of them."""
        codes: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for selection in selections:
            read = self._series_read(
                variables=selection.variables,
                bound=selection.bound,
                served=selection.served,
                excluded=selection.excluded,
                admits=admits,
                first_year=None,
                last_year=None,
                include=frozenset(),
            )
            if read is not None:
                codes.append(dictionary_codes(read.rows[VARIABLE_COLUMN])[read.firsts])
                masks.append(read.masks)
        if not masks:
            return [None] * len(reads)
        by_code = np.concatenate(codes)
        order = np.argsort(by_code, kind="stable")
        by_code, held = by_code[order], np.concatenate(masks)[order]
        years: list[int | None] = []
        for variables in reads:
            wanted = [self._rows.variable_codes.get(variable, -1) for variable in variables]
            starts = np.searchsorted(by_code, wanted, side="left")
            ends = np.searchsorted(by_code, wanted, side="right")
            found = [held[start:end] for start, end in zip(starts, ends, strict=True)]
            pooled = np.concatenate(found) if found else held[:0]
            years.append(
                elected_over(pooled, horizon=self._horizon, build_year=self._build_year)
                if len(pooled)
                else None
            )
        return years

    def series_by_year(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        served: Iterable[tuple[str, str, str | None, str | None]] | None = None,
        excluded: Iterable[tuple[str, Role, str]] = (),
        first_year: int,
        last_year: int,
        include: frozenset[str] = frozenset(),
    ) -> dict[int, int]:
        """How many observation groups of `variables` under `bound` have data in each year of
        `[first_year, last_year]`; years with no data have a zero count: the `series` field of `headline` counts observation groups in
        `recent_years` and `elected_family_year` elects over, selected by `served`, `excluded`
        and `include` as they select them."""
        read = self._series_read(
            variables=variables,
            bound=bound,
            served=served,
            excluded=excluded,
            admits=None,
            first_year=None,
            last_year=None,
            include=include,
        )
        counts = dict.fromkeys(range(first_year, last_year + 1), 0)
        if read is None:
            return counts
        held = years_of(np.bitwise_or.reduce(read.masks, axis=0).tolist(), self._horizon)
        for year in held.intersection(counts):
            counts[year] = series_holding(read.masks, year, self._horizon)
        return counts

    def years_held(
        self,
        *,
        variables: Iterable[str],
        bound: BoundRoles = _NO_BINDING,
        include: frozenset[str] = frozenset(),
    ) -> frozenset[int]:
        """Return years with observations for `variables` under `bound` across the full horizon.

        Use the common source scope (`ScopeAdmission.admit_scoped`) and apply the opt-ins in
        `include` (`HeldBackCut.cut`). `served` and `excluded` filters do not apply. Without role
        bindings, use cached masks (`_pair_year_masks`) so cost follows facets rather than
        rows. Otherwise return the years `series_years` serves."""
        if bound:
            found = self.series_years(variables=list(variables), bound=bound, include=include)
            if found is None:
                return frozenset()
            return years_of(np.bitwise_or.reduce(found.masks, axis=0).tolist(), self._horizon)
        codes = {self._rows.variable_codes[v] for v in variables if v in self._rows.variable_codes}
        if not codes:
            return frozenset()
        pairs = self._rows.pair_years
        selected = code_runs(pairs.variable_codes, codes)
        if current_source_scope() is not None:
            admitted = self._admission.admitted_facets(
                current_catalogue().admits_in_scope, unattributed=False
            )
            kept = pc.is_in(self._rows.facet_ids, value_set=admitted).to_numpy(zero_copy_only=False)
            selected = selected[kept[pairs.facet_codes[selected]]]
        masks = pairs.masks[selected]
        if not include >= HELD_KINDS and masks.shape[0]:
            masks = self._cut.facet_cut(pairs.facet_codes[selected], masks, include)
        held = np.bitwise_or.reduce(masks, axis=0)
        return years_of(held.tolist(), self._horizon)

    def reported_through(
        self, *, variables: Collection[str], provenances: Collection[str]
    ) -> int | None:
        """The newest year `provenances`, each a provenance or a declared dataset's id, report
        any of `variables` for, at any party.

        A year reported in part counts. A projection does not, and neither does a year after
        `build_year`. None where one of `variables` has no row under `provenances`, since the
        years of its figures are then unknown here. Reads the cached masks (`pair_years`), so
        the cost follows facets."""
        codes = {self._rows.variable_codes.get(variable, -1) for variable in variables}
        if not codes or -1 in codes:
            return None
        pairs = self._rows.pair_years
        selected = code_runs(pairs.variable_codes, codes)
        index = get_index()
        facets = [
            code
            for code in np.unique(pairs.facet_codes[selected]).tolist()
            if (metadata := self._facet_metadata.get(self._rows.facet_ids[code].as_py()))
            is not None
            and (provenance := metadata.provenance_id) is not None
            and (provenance in provenances or index.dataset_of(provenance) in provenances)
        ]
        selected = selected[np.isin(pairs.facet_codes[selected], facets)]
        if np.unique(pairs.variable_codes[selected]).size < len(codes):
            return None
        masks = self._cut.facet_cut(
            pairs.facet_codes[selected], pairs.masks[selected], frozenset({"partial"})
        )
        years = years_of(np.bitwise_or.reduce(masks, axis=0).tolist(), self._horizon)
        last = self._build_year
        return max((year for year in years if last is None or year <= last), default=None)

    def provenance_years(self, provenance: str) -> frozenset[int]:
        """The years any observation group of member provenance `provenance` has an observation in,
        over the whole horizon (`FilerReads._provenance_years`). Empty for a provenance no facet of the
        index names. A dataset declaring `members_report_overlapping_accounts` reads an
        absent observation as zero only in these years of the row's member
        (`dfo_data_tools.indexes.code_index.views.members.absent_reads_zero_in`)."""
        return self._filers.provenance_years(provenance)

    def series_provenances(
        self, *, variables: Collection[str], bound: BoundRoles = _NO_BINDING
    ) -> pa.Table:
        """The provenances filing each observation group of `variables` under `bound`, one row per
        distinct `(variable, donor, recipient, provenance)`.

        The columns are plain strings: `variable`, `donor` and `recipient` (`ABSENT_ENTITY`
        for a role the variable lacks), and `provenance`, the `FacetMetadata.provenance_id`
        of the row's facet: a declared dataset's member provenance, null for a facet with no
        metadata or no provenance. Every facet of the index is read, whatever the request's
        source scope, since the member filing an observation group is a fact of the release
        (`dfo_data_tools.indexes.code_index.exchange.export.check_member_series`). The rows read are the variables' rows at
        `bound`'s role values (`CoverageRows.positions`), and a variable the index does not cover
        adds none."""
        return self._filers.series_provenances(variables=variables, bound=bound)

    def series_filers(
        self,
        *,
        variables: Mapping[str, int],
        provenances: Collection[str],
        bound: BoundRoles = _NO_BINDING,
        open_roles: Collection[Role] = (),
        observed: pa.Table | None = None,
    ) -> SeriesFilers:
        """Counts the filers of each group of `variables` at each `(donor, recipient)` key
        under `bound`, and names the filers of each `observed` observation group, both over the rows'
        dictionary codes (`_filer_counts`).

        `variables` maps each variable to its group, a caller's id. A filer is one of
        `provenances` or, for a facet naming no provenance (no `FacetMetadata`, or a null
        `provenance_id`), the unattributed filer, a null `provenance`. A row whose facet lists
        a provenance outside `provenances` counts for none. Each role of `open_roles` is
        open: every value of it reads as one key value, null in the output, so a variable
        filed at several of its values counts once.

        `SeriesFilers.counts` has one row per group, key and filer: `group` (int64), `donor`
        and `recipient` (strings, `ABSENT_ENTITY` for a role the variable lacks, null for an
        open role), `provenance`, `series`, the distinct variables of the group the filer
        files there, and `key_series`, the distinct variables of the group any filer files
        there. It grows with the keys and their filers, whatever the number of variables in
        a group.

        `observed` lists the observation group to name, one per row: `variable`, `donor` and `recipient`
        (strings. The value of an open role is ignored). `SeriesFilers.observed` has one
        row per row of `observed` and distinct filer of that observation group under `bound`:
        `observed`, the row's position, and `provenance`. It grows with `observed` and the
        filers, and no coverage row is taken into a table for either result."""
        return self._filers.series_filers(
            variables=variables,
            provenances=provenances,
            bound=bound,
            open_roles=open_roles,
            observed=observed,
        )

    def filers(
        self, *, variables: Collection[str], bound: BoundRoles = _NO_BINDING
    ) -> frozenset[str | None]:
        """The distinct provenances filing the observation group of `variables` under `bound`: the
        `FacetMetadata.provenance_id` of each facet of the rows `CoverageRows.positions` selects,
        null for a facet naming no provenance (no metadata, or a null `provenance_id`).

        Every facet is read, whatever the request's source scope, as `series_provenances`
        reads them. The rows are read as facet codes (`FilerReads._facet_filers`), and none is taken
        into a table. Empty when no row of `variables` lies under `bound`."""
        return self._filers.filers(variables=variables, bound=bound)

    def covers(self, variable: str) -> bool:
        """Whether the index has any row of `variable`."""
        return variable in self._rows.variable_codes

    def series_years(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        served: Iterable[tuple[str, str, str | None, str | None]] | None = None,
        excluded: Iterable[tuple[str, Role, str]] = (),
        admits: Callable[[str, str], bool] | None = None,
        first_year: int | None = None,
        last_year: int | None = None,
        latest: Mapping[str, int] | None = None,
        kept_years: KeptYears | None = None,
        include: frozenset[str] = frozenset(),
        with_facets: bool = False,
        facets_limit: int | None = None,
    ) -> SeriesYears | None:
        """Find the observation groups and years that `served_extent` counts.

        Select `variables` under `bound` in `[first_year, last_year]`.
        `served` and `excluded` filter as in `headline`. `admits` takes the
        variable and facet id. `kept_years` can limit each group's years by
        recipient and provider (`ABSENT_ENTITY` for an unbound role), as a
        conversion does.

        An observation group has key `(variable, recipient, donor)`. It
        contributes one point per year in which a selected facet has data.
        Materialisation collapses facets sharing provenance, method and unit
        to one row per date (`dfo_data_tools.materialise.frames.facet_collapse`), so the group mask
        combines the facet masks with OR.

        For a `latest` read, `latest` maps variables to their elected years
        (`elected_family_year`). Serve only groups with data in that variable's
        elected year, or its latest year across all groups when it elects none.
        `HeldBackCut.cut` drops source partial periods and projected facets unless
        enabled in `include`. `with_facets` also lists every kept coverage row with the
        years it has among those its group serves (`SeriesYears.facets`), unless the read
        keeps more than `facets_limit` coverage rows, which leaves `facets` None. Return None
        when no group has a remaining year.
        """
        read = self._series_read(
            variables=variables,
            bound=bound,
            served=served,
            excluded=excluded,
            admits=admits,
            first_year=first_year,
            last_year=last_year,
            include=include,
        )
        if read is None:
            return None
        filtered, masks, firsts = read.rows, read.masks, read.firsts
        if latest is not None:
            variable_codes = dictionary_codes(filtered[VARIABLE_COLUMN])[firsts]
            held = masks
            masks = latest_year_only(held)
            kept = at_variable_latest(masks, variable_codes)
            for variable, year in latest.items():
                elects = variable_codes == self._rows.variable_codes.get(variable, -1)
                masks[elects] = year_only_words(held[elects], year, self._horizon)
                kept[elects] = masks[elects].any(axis=1)
            masks, firsts = masks[kept], firsts[kept]
        found = SeriesYears(
            masks=masks,
            key_rows=filtered.select(list(SERIES_COLUMNS)).take(firsts),
            variables=kept_facets(filtered, facet_metadata=self._facet_metadata),
        )
        if kept_years is not None:
            kept = keeping(found, kept_years, horizon=self._horizon)
            if kept is None:
                return None
            found = kept
        if not with_facets or (facets_limit is not None and read.rows.num_rows > facets_limit):
            return found
        return replace(found, facets=facet_years(read, found))

    def has_series(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        first_year: int | None = None,
        last_year: int | None = None,
        include: frozenset[str] = frozenset(),
    ) -> bool:
        """Whether `series_years` of the same arguments finds an observation group. A row
        with a year left is one, so this reads the rows and groups none of them."""
        kept = self._kept_rows(
            variables=variables,
            bound=bound,
            served=None,
            excluded=(),
            admits=None,
            first_year=first_year,
            last_year=last_year,
            include=include,
        )
        return kept is not None

    def _series_read(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        served: Iterable[tuple[str, str, str | None, str | None]] | None,
        excluded: Iterable[tuple[str, Role, str]],
        admits: Callable[[str, str], bool] | None,
        first_year: int | None,
        last_year: int | None,
        include: frozenset[str],
    ) -> SeriesRead | None:
        """The rows a read of `variables` under `bound` keeps and each observation group's years, as
        `series_years` selects them before any `latest` or `kept_years` reduction. None
        when nothing survives."""
        kept = self._kept_rows(
            variables=variables,
            bound=bound,
            served=served,
            excluded=excluded,
            admits=admits,
            first_year=first_year,
            last_year=last_year,
            include=include,
        )
        if kept is None:
            return None
        filtered, row_masks = kept
        keys = series_codes(filtered)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        return SeriesRead(
            rows=filtered,
            masks=np.bitwise_or.reduceat(row_masks.take(order, axis=0), starts),
            firsts=order[starts],
            row_masks=row_masks,
            row_keys=keys,
        )

    def _kept_rows(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        served: Iterable[tuple[str, str, str | None, str | None]] | None,
        excluded: Iterable[tuple[str, Role, str]],
        admits: Callable[[str, str], bool] | None = None,
        first_year: int | None = None,
        last_year: int | None = None,
        include: frozenset[str],
    ) -> tuple[pa.Table, np.ndarray] | None:
        """The rows a count or `_series_read` reads, in one chunk, with their
        `(rows, mask_words)` year masks after `_cut`. None when no row has a year left."""
        filtered = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        if admits is not None and filtered.num_rows:
            filtered = filtered.filter(pa.array(admitted_row_mask(filtered, admits)))
        if served is not None and filtered.num_rows:
            filtered = filtered.filter(
                pa.array(
                    served_row_mask(
                        filtered,
                        served,
                        variable_codes=self._rows.variable_codes,
                        facet_codes=self._rows.facet_codes,
                    )
                )
            )
        if (
            filtered.num_rows
            and (
                dropped := excluded_row_mask(
                    filtered, excluded, variable_codes=self._rows.variable_codes
                )
            ).any()
        ):
            filtered = filtered.filter(pa.array(~dropped))
        if filtered.num_rows == 0:
            return None
        filtered, row_masks = self._cut.cut(
            filtered.combine_chunks(), mask_matrix(filtered, self._horizon), include
        )
        return (filtered, row_masks) if filtered.num_rows else None

    def served_extent(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        served: Iterable[tuple[str, str, str | None, str | None]] | None = None,
        excluded: Iterable[tuple[str, Role, str]] = (),
        first_year: int | None = None,
        last_year: int | None = None,
        latest: Mapping[str, int] | None = None,
        kept_years: KeptYears | None = None,
        include: frozenset[str] = frozenset(),
    ) -> ServedExtent | None:
        """The rows, observation group and years a read of `variables` under `bound` serves inside
        `[first_year, last_year]`, over every year of the window where `headline` counts
        its latest: `rows` sums each observation group's distinct years (`series_years`). `served`
        and `excluded` select rows as they do for `headline`. `None` when nothing
        survives. With `latest`, each variable serves one year alone, the one it elected
        (`series_years`), and the years span the earliest and latest of those. `kept_years`
        and `include` narrow each observation group's years as they do for `series_years`.
        """
        found = self.series_years(
            variables=variables,
            bound=bound,
            served=served,
            excluded=excluded,
            first_year=first_year,
            last_year=last_year,
            latest=latest,
            kept_years=kept_years,
            include=include,
        )
        if found is None:
            return None
        first, last = year_bounds(np.bitwise_or.reduce(found.masks, axis=0)[None, :], self._horizon)
        return ServedExtent(
            rows=found.rows,
            series=found.series,
            first_year=int(first[0]),
            last_year=int(last[0]),
        )

    def variables_with_rows(self, *, variables: Sequence[str], bound: BoundRoles) -> frozenset[str]:
        """The `variables` with a coverage row under `bound` in any year. A mint's facet
        probe (`dfo_data_tools.materialise.facets.candidates.coverage_probe`) does not find any candidate for any other, so its
        fetch never names them (`dfo_data_tools.materialise.run.generation.plan_collection_chunks`)."""
        rows = self._member_rows(variables=variables, bound=bound)
        return frozenset(cast("list[str]", pc.unique(rows[VARIABLE_COLUMN]).to_pylist()))

    def estimate(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        first_year: int | None = None,
        last_year: int | None = None,
        lanes: int = DEFAULT_PLANNING_LANES,
        time_period: Literal["LATEST"] | Sequence[str] | None = None,
    ) -> Estimate:
        """Estimates covered observation rows and SDMX requests before I/O.

        `variables` is one already-chunked group where each `StatVar` appears
        once. Callers estimating a combined dispatch split it as the fetch does,
        call this once per chunk with `lanes=1`, and sum the results.

        `rows` sums `n_obs`, the years with data, over the rows surviving `bound` and the
        `[first_year, last_year]` window.

        `requests` ignores the window, as the fetch does: the facet probe
        (`dfo_data_tools.materialise.facets.candidates.role_bearing_facets`) reads
        coverage across all years, and `dfo_data_tools.materialise.run.generation.generate_chunk`
        names every `StatVar` of a chunk in which any member has a dispatch
        facet. So `variables` are grouped by their `RoleNames` in the order
        given, and each group with a coverage row under `bound` in any year
        counts `plan_request_chunks` over all of its variables. A group with
        no such row sends nothing and counts zero. A window outside coverage
        therefore gives zero rows and a non-zero request count. `lanes`
        defaults to 1. Already-chunked fetches also pass 1.

        `time_period` passes through unchanged and counts against the
        request byte budget. `None` models a fetch without a server-side
        time filter.

        Bound roles pass their dcid sets through. SDMX requires at least one
        entity filter, so a fully open request uses
        `exhaustive_single_axis_filter` over the group's variables, as the
        fetch does. A bound role matches no row of a variable that lacks it. A
        variable with a coverage row under `bound` and no `RoleNames` raises
        `KeyError`. Other variables without `RoleNames` add nothing to either
        count.
        """
        members = self._member_rows(variables=variables, bound=bound)
        if members.num_rows == 0:
            return Estimate(rows=0, requests=0)
        windowed = apply_window(
            members, horizon=self._horizon, first_year=first_year, last_year=last_year
        )
        rows = int(pc.sum(windowed[N_OBS_COLUMN]).as_py() or 0)
        dispatching = set(cast("list[str]", pc.unique(members[VARIABLE_COLUMN]).to_pylist()))
        groups: dict[RoleNames, list[str]] = {}
        for variable in variables:
            names = self._role_names.get(variable)
            if names is None:
                if variable in dispatching:
                    raise KeyError(
                        f"variable {variable!r} has no RoleNames entry in this coverage index"
                    )
                continue
            groups.setdefault(names, []).append(variable)
        donor_bound = "donor" in bound
        recipient_bound = "recipient" in bound
        both_unbound = not donor_bound and not recipient_bound
        requests = 0
        for names, group_variables in groups.items():
            if dispatching.isdisjoint(group_variables):
                continue
            entities: dict[str, tuple[str, ...]] = {}
            # A bound role matches no row of a variable that lacks it, so a
            # surviving group has no entity to place on a role it lacks.
            if donor_bound and names.donor is not None:
                entities[names.donor] = tuple(sorted(bound["donor"]))
            if recipient_bound and names.recipient is not None:
                entities[names.recipient] = tuple(sorted(bound["recipient"]))
            if both_unbound:
                entities = self.exhaustive_single_axis_filter(
                    variables=group_variables,
                    donor_role=names.donor,
                    recipient_role=names.recipient,
                )
            chunks = plan_request_chunks(
                group_variables, entities=entities, lanes=lanes, time_period=time_period
            )
            requests += len(chunks)
        return Estimate(rows=rows, requests=requests)

    def cell_count(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """How many distinct cells, a provider and recipient pair and a year, any observation group of
        `variables` under `bound` has data in inside `[first_year, last_year]`. A read of
        `variables` serves rows in no other cell, so this bounds the cells a frame composed
        from them contains (`dfo_apis.datasets.admission.admission.sync_estimate`)."""
        rows = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        if rows.num_rows == 0:
            return 0
        rows = rows.combine_chunks()
        width = len(cast("pa.DictionaryArray", rows[RECIPIENT_COLUMN].chunk(0)).dictionary)
        keys = dictionary_codes(rows[DONOR_COLUMN]).astype(np.int64) * width + dictionary_codes(
            rows[RECIPIENT_COLUMN]
        ).astype(np.int64)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        masks = np.bitwise_or.reduceat(mask_matrix(rows, self._horizon)[order], starts)
        return int(popcount64(masks).sum())

    def exhaustive_single_axis_filter(
        self,
        *,
        variables: Sequence[str],
        donor_role: str | None,
        recipient_role: str | None,
    ) -> dict[str, tuple[str, ...]]:
        """Returns the exhaustive entities filter for an already-unbound
        fetch group. `variables` must share the supplied `RoleNames` pair.
        The filter lists every dcid `variables` cover on the smaller role
        axis, or on the one axis a one-role pair names, across all years,
        which satisfies SDMX's entity requirement while leaving the other axis
        open. `estimate` and the fetch both read it, so the
        request count priced is the one sent.

        The year window plays no part: a fetch chunk can include members with
        different windows, and one list over all years serves each of them.
        Returns `{}` only when `variables` have no coverage row at all.
        """
        rows = self._member_rows(variables=variables, bound=_NO_BINDING)
        if rows.num_rows == 0:
            return {}
        axes = [
            (role, tuple(sorted(cast("list[str]", pc.unique(rows[column]).to_pylist()))))
            for role, column in ((donor_role, DONOR_COLUMN), (recipient_role, RECIPIENT_COLUMN))
            if role is not None
        ]
        role, dcids = min(axes, key=lambda axis: len(axis[1]))
        return {role: dcids}


__all__ = [
    "CoverageIndex",
    "ProvenanceShape",
]

# Not re-exported: `FacetMetadata` (imported for the `facet_metadata`
# property's type) is in and is exported from `dfo_data_tools.indexes.series_coverage.schema`.
