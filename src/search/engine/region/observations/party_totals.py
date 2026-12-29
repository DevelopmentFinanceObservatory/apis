"""Leave the group totals of a preview's open party roles out of its observation groups, as a
build of a definition that leaves party totals out cuts its frame
(`dfo_apis.datasets.frames.party_totals.cut_party_totals`).

A read whose definition leaves party totals out (`PreviewRead.party_totals`) cuts the groups
it read before it ranks, samples or counts them. The preview's groups, its scalar, its
truncation counts and its order all describe the cut frame. The open party roles are the
party roles of the read's role tuples on a flow axis the definition leaves open
(`LeftOutTotals`), read from the definition plan a build of it reads (`plan_party_totals`). It is
the plan of a resubmitted version 2 definition and, for a fresh route 4 answer, of the definition it is
minted as (`minted_party_totals`). The cut and the dataset the answer names then agree.

A read that has every group of its population (`whole`) forms the frame a build reads, one
row per point with a value, the group's `StatVar`, roles, unit, measurement method and
provenance its observation group. It keeps the points `cut_party_totals` keeps. A read that
has part of its population, such as a `fixed` bulk read or a group whose points a row limit
cut, decides the cut from coverage (`sampled_cut`). The coverage rows of its population go
through the build's row forming and rule (`coverage_cut`, `series_kept_masks`). The
read keeps the years every one of its groups keeps there, counting the rows the cut leaves. Where
coverage does not decide it (a facet without metadata or not annual, several units in one
variable, more than `SAMPLED_CUT_ROWS` rows, a `latest` read), that is logged. The read then
drops every point whose party the code index declares a total in the dataset of the group's
provenance (`holds_declared_total`), whole totals included. That drops at least what a build
drops, so every point left is one the build keeps, and its population counts are upper
bounds.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import (
    Frame,
    FrameError,
)

from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.retrieval.plans.coverage import (
    counted_rows,
    coverage_exclusions,
    latest_election,
)
from dfo_apis.search.retrieval.plans.plan_series import opt_in
from dfo_apis.search.retrieval.units.conversion import CountedConversion
from dfo_apis.search.runtime import answer_profile
from dfo_apis.stores.specs.definition_plan import DefinitionPlan, definition_plan
from dfo_data_tools.datacommons.sdmx.results import VARIABLE_COLUMN as SDMX_VARIABLE_COLUMN
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import (
    decode_codes,
    dictionary_codes,
)
from dfo_data_tools.indexes.series_coverage.kernels.row_masks import admitted_row_mask
from dfo_data_tools.indexes.series_coverage.kernels.year_masks import year_bounds
from dfo_data_tools.indexes.series_coverage.reads.series_years import (
    FacetYears,
    SeriesYears,
    series_codes,
)
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    FACET_COLUMN,
    MASK_WORD_BITS,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
)
from dfo_data_tools.materialise.frames.columnar import dataset_cells
from dfo_data_tools.materialise.frames.stated_unit import fill_stated_units
from dfo_data_tools.materialise.reads.enrichment import is_party_role
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN
from dfo_data_tools.platform.vocabulary.roles import AXIS_LABELS, RoleAxis, role_key_axis

if TYPE_CHECKING:
    from collections.abc import Iterator

    from dfo_apis.search.models.terms.identity import BaseIdentity
    from dfo_apis.search.render.observations import SeriesRead
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_apis.search.retrieval.plans.plan_series import PlanYears
    from dfo_apis.search.retrieval.units.conversion import CountConversion
    from dfo_data_tools.indexes.code_index.model.types import PartyRow
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Role
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, YearHorizon

type RoleTuple = tuple[tuple[str, str], ...]
type SeriesKey = tuple[str, RoleTuple]

UNIT_COLUMN = "unit"
METHOD_COLUMN = "measurementMethod"
_COLUMNS = (UNIT_COLUMN, METHOD_COLUMN, "provenance")

logger = logging.getLogger(__name__)


def minted_party_totals(identity: BaseIdentity) -> LeftOutTotals | None:
    """The cut of a fresh answer minted as `identity`, where the running request's fresh
    answers leave party totals out (`AnswerProfile.party_totals_left_out`): the cut a build of the
    definition makes, read from its definition plan (`plan_party_totals`). `None` outside
    such a request and for a spec1 identity, whose definition keeps the totals."""
    if not answer_profile.current().party_totals_left_out or identity.identity_version != 2:
        return None
    return plan_party_totals(definition_plan(identity.model_dump(mode="json", exclude_none=True)))


def suggestion_party_totals(open_axes: Collection[RoleAxis]) -> LeftOutTotals | None:
    """The cut of a nearest-real suggestion's preview, which mints no identity before its
    preview is read: its request's open axes `open_axes`, where the running request's fresh
    answers leave party totals out (`AnswerProfile.party_totals_left_out`), else `None`."""
    if not answer_profile.current().party_totals_left_out:
        return None
    return LeftOutTotals(open_axes=frozenset(open_axes))


def definition_party_totals(identity: BaseIdentity) -> LeftOutTotals | None:
    """The cut a build of the definition `identity` names makes, read from its definition
    plan (`plan_party_totals`), whatever request reads it. `None` for a spec1 identity, whose
    definition keeps the totals."""
    if identity.identity_version != 2:
        return None
    return plan_party_totals(definition_plan(identity.model_dump(mode="json", exclude_none=True)))


def plan_party_totals(plan: DefinitionPlan) -> LeftOutTotals | None:
    """The cut a build under `plan` makes: on the axes its member query binds no entity on
    (`LeftOutTotals.of_identity`) where it leaves party totals out, else `None`."""
    return LeftOutTotals.of_identity(plan.query) if plan.party_totals_left_out else None


@dataclass(frozen=True, slots=True)
class TotalsCut:
    """The open party `roles` a read leaves totals out of, with kinds from the code index's
    `parties`, and the declared dataset every provenance belongs to (`dataset_of`,
    `CodeIndex.dataset_of`), the dataset a build keys a row's kinds on."""

    roles: tuple[str, ...]
    parties: Mapping[str, PartyRow]
    dataset_of: Callable[[str], str]


def open_party_roles(
    open_axes: Collection[str], role_tuples: Collection[RoleTuple]
) -> tuple[str, ...]:
    """The party roles of `role_tuples` placed on one of `open_axes`, in name order."""
    return tuple(
        sorted(
            {
                role
                for role_tuple in role_tuples
                for role, _dcid in role_tuple
                if is_party_role(role) and role_key_axis(role) in open_axes
            }
        )
    )


@dataclass(frozen=True, slots=True)
class LeftOutTotals:
    """The cut of a preview whose definition leaves party totals out: the flow axes the
    definition leaves open (`open_axes`), whose party roles lose their totals."""

    open_axes: frozenset[RoleAxis]

    @classmethod
    def of_identity(cls, identity: Mapping[str, Any]) -> LeftOutTotals:
        """The cut a build of the definition whose member query is `identity` makes: the
        axes its `entities` bind no entity on (`party_totals.open_party_roles`)."""
        entities = identity.get("entities")
        bound = (
            {
                role_key_axis(str(role))
                for role, refs in entities.items()
                if isinstance(refs, list | tuple) and refs
            }
            if isinstance(entities, Mapping)
            else set()
        )
        return cls(open_axes=frozenset(AXIS_LABELS - bound))

    def cut(self, role_tuples: Collection[RoleTuple]) -> TotalsCut | None:
        """The cut of a read's groups over `role_tuples`, with kinds from the bound code
        index, `None` when they have no open party role."""
        roles = open_party_roles(self.open_axes, role_tuples)
        if not roles:
            return None
        index = get_index()
        return TotalsCut(roles=roles, parties=index.parties, dataset_of=index.dataset_of)


def without_party_totals[K: SeriesKey](
    reads: Mapping[K, SeriesRead], cut: TotalsCut, *, whole: bool
) -> dict[K, SeriesRead]:
    """`reads` less the points a build leaves out: the cut of their frame when `whole`, else
    every point whose party is a declared total (`_without_declared_totals`). A group keeps
    its points with no value while it keeps a valued one, and loses from `total_rows` the
    points it lost. A group with no point left leaves the result. Reads that do not form a frame
    (`FrameError`) lose every declared total."""
    if whole:
        try:
            kept = _cut_cells(reads, cut)
        except FrameError:
            kept = None
        if kept is not None:
            return _keeping(reads, lambda key, date: (key, date) in kept)
    return _keeping(reads, lambda key, _date: not _holds_total(key, reads[key], cut))


def _cut_cells[K: SeriesKey](reads: Mapping[K, SeriesRead], cut: TotalsCut) -> set[tuple[K, str]]:
    role_keys = sorted({role for _sv, role_tuple in reads for role, _dcid in role_tuple})
    rows: list[dict[str, object]] = []
    origin: dict[tuple[object, ...], tuple[K, str]] = {}
    for key, read in reads.items():
        sv, role_tuple = key
        entities = dict(role_tuple)
        for date, value in read.points:
            if value is None:
                continue
            row: dict[str, object] = {
                "stat_var": sv,
                **{role: entities.get(role) for role in role_keys},
                **{column: read.facets.get(column) for column in _COLUMNS},
                # A build reads a member provenance's rows as its dataset's (`dataset_cells`).
                PROVENANCE_COLUMN: None
                if (provenance := read.facets.get(PROVENANCE_COLUMN)) is None
                else cut.dataset_of(provenance),
                "time_period": date,
            }
            origin[tuple(row.values())] = (key, date)
            rows.append(row | {"value": value})
    if not rows:
        return set()
    frame = Frame.build(role_keys=role_keys, rows=rows)
    columns = ("stat_var", *role_keys, *_COLUMNS, "time_period")
    at = [frame.columns.index(name) for name in columns]

    def chunks() -> Iterator[Frame]:
        return iter((frame,))

    # Imported on first use, since the search surface mounts without the datasets surface's modules.
    from dfo_apis.datasets.frames.party_totals import cut_party_totals

    left = cut_party_totals(chunks, roles=cut.roles, parties=cut.parties)
    return {
        origin[cells]
        for chunk in left.chunks(chunks)()
        for row in chunk.rows
        if (cells := tuple(row[index] for index in at)) in origin
    }


_ANNUAL = "P1Y"
_STAT_VAR = "stat_var"


def coverage_cut(
    found: FacetYears,
    *,
    role_columns: Mapping[Role, str],
    cut: TotalsCut,
    facet_metadata: Mapping[str, FacetMetadata],
    horizon: YearHorizon,
    stated_units: Mapping[str, str] = MappingProxyType({}),
) -> tuple[np.ndarray, frozenset[str]]:
    """The years every coverage row of `found` keeps through the cut a build makes
    (`series_kept_masks`), as `(rows, words)` year masks on `horizon`, aligned with
    `found.rows`, and the variables coverage does not decide, whose rows keep their years.
    Those are logged with the datasets they cover. Coverage does not decide a variable where
    a facet of its rows has no metadata or a period other than a year, since a year bit then
    stands for several cells, or where its facets have more than one unit once `stated_units`
    fills the empty ones, since a frame's unit cells may group them otherwise.

    One pass cuts every variable, since no observation group spans two of them.

    The rows pass through what a build applies to every row it reads. One SDMX-shaped row per
    (variable, facet) present, with the facet's unit, measurement method and provenance, goes
    through `fill_stated_units` and `columnar.dataset_cells`, which reads a member provenance
    as its declared dataset. It is then expanded to the coverage rows with its role columns under
    their graph role names (`role_columns`), a role the row has no party on null."""
    kept = found.masks.copy()
    if not found.rows.num_rows:
        return kept, frozenset()
    text = {
        name: pc.cast(found.rows.column(name), pa.string()).combine_chunks()
        for name in (VARIABLE_COLUMN, FACET_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)
    }
    codes = []
    for name in (VARIABLE_COLUMN, FACET_COLUMN):
        encoded = cast("pa.DictionaryArray", pc.dictionary_encode(text[name]))
        codes.append(encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64))
    # One row per distinct (variable, facet), and every coverage row's position among them.
    _pairs, first, pair_at = np.unique(
        codes[0] * (int(codes[1].max()) + 1) + codes[1], return_index=True, return_inverse=True
    )
    pair_at = pair_at.reshape(-1)
    variables = cast("list[str]", text[VARIABLE_COLUMN].take(first).to_pylist())
    facets = cast("list[str]", text[FACET_COLUMN].take(first).to_pylist())
    metadata = [facet_metadata.get(facet) for facet in facets]
    batch = fill_stated_units(
        pa.record_batch(
            {
                SDMX_VARIABLE_COLUMN: pa.array(variables, pa.string()),
                UNIT_COLUMN: pa.array([m and m.unit for m in metadata], pa.string()),
                METHOD_COLUMN: pa.array(
                    [m and m.measurement_method for m in metadata], pa.string()
                ),
                PROVENANCE_COLUMN: pa.array([m and m.provenance_id for m in metadata], pa.string()),
            }
        ),
        stated_units,
    )
    refused = _undecided_variables(
        variables, facets, metadata, units=batch.column(UNIT_COLUMN).to_pylist()
    )
    decided = np.array([variable not in refused for variable in variables], dtype=bool)
    rows = np.flatnonzero(decided[pair_at])
    if not len(rows):
        return kept, refused
    taken = pa.Table.from_batches([dataset_cells(batch)]).take(pa.array(pair_at[rows], pa.int64()))
    series = {
        _STAT_VAR: taken.column(SDMX_VARIABLE_COLUMN),
        UNIT_COLUMN: taken.column(UNIT_COLUMN),
        METHOD_COLUMN: taken.column(METHOD_COLUMN),
        PROVENANCE_COLUMN: taken.column(PROVENANCE_COLUMN),
    }
    for role, name in role_columns.items():
        column = text[RECIPIENT_COLUMN if role == "recipient" else DONOR_COLUMN].take(rows)
        series[name] = pc.if_else(
            pc.equal(column, pa.scalar(ABSENT_ENTITY)), pa.scalar(None, pa.string()), column
        )
    periods = [
        str(horizon.epoch_year + bit) for bit in range(MASK_WORD_BITS * found.masks.shape[1])
    ]
    # Imported on first use, since the search surface mounts without the datasets surface's modules.
    from dfo_apis.datasets.frames.party_totals import series_kept_masks

    kept[rows] = series_kept_masks(
        pa.table(series),
        found.masks[rows],
        periods=periods,
        roles=tuple(role for role in cut.roles if role in role_columns.values()),
        parties=cut.parties,
    )
    return kept, refused


def _undecided_variables(
    variables: Sequence[str],
    facets: Sequence[str],
    metadata: Sequence[FacetMetadata | None],
    *,
    units: Sequence[str | None],
) -> frozenset[str]:
    """The variables whose cut coverage does not decide (`coverage_cut`), logged by reason.
    The arguments align: one entry per (variable, facet) pair, with the facet's metadata and
    its unit once stated units fill the empty ones."""
    missing: dict[str, set[str]] = {}
    periodic: dict[str, set[str]] = {}
    held_units: dict[str, set[str | None]] = {}
    datasets: dict[str, set[str]] = {}
    for variable, facet, found, unit in zip(variables, facets, metadata, units, strict=True):
        if found is None:
            missing.setdefault(variable, set()).add(facet)
            continue
        datasets.setdefault(variable, set()).add(str(found.provenance_id))
        held_units.setdefault(variable, set()).add(unit)
        if found.observation_period != _ANNUAL:
            periodic.setdefault(variable, set()).add(str(found.provenance_id))
    mixed = {variable for variable, held in held_units.items() if len(held) > 1}
    if missing:
        logger.info(
            "party totals of coverage rows not cut: facets %s have no metadata",
            sorted(set().union(*missing.values())),
        )
    if periodic:
        logger.info(
            "party totals of coverage rows of %s not cut: a facet is not annual",
            sorted(set().union(*periodic.values())),
        )
    if mixed:
        logger.info(
            "party totals of coverage rows of %s not cut: variables %s hold several units",
            sorted(set().union(*(datasets[variable] for variable in mixed))),
            sorted(mixed),
        )
    return frozenset({*missing, *periodic, *mixed})


def key_masks(found: SeriesYears, kept: np.ndarray) -> np.ndarray:
    """Every observation group of `found`, in its order, with the years its coverage rows
    (`found.facets`) keep under `kept`, their masks once cut (`coverage_cut`): the OR of
    those rows' masks."""
    out = np.zeros_like(found.masks)
    facets = found.facets
    if facets is None or not facets.rows.num_rows or not found.series:
        return out
    final = series_codes(found.key_rows.combine_chunks())
    order = np.argsort(final, kind="stable")
    at = np.searchsorted(final[order], series_codes(facets.rows))
    np.bitwise_or.at(out, order[np.minimum(at, len(order) - 1)], kept)
    return out


def mask_bits(row: Sequence[int]) -> int:
    """The year mask `row`, words of `MASK_WORD_BITS` bits, as one integer."""
    bits = 0
    for word, value in enumerate(row):
        bits |= int(value) << (MASK_WORD_BITS * word)
    return bits


SAMPLED_CUT_ROWS = 250_000
"""The most coverage rows a sampled read decides its party-totals cut over (`sampled_cut`)."""


@dataclass(frozen=True)
class CoverageRead:
    """How a sampled preview reads one variable of its population (`sampled_cut`): the
    `facets` it serves the variable from, those of them that continue the served facets past
    their last year (`continuing`), and its years."""

    facets: frozenset[str]
    first_year: int | None
    last_year: int | None
    continuing: frozenset[str] = frozenset()


@dataclass(frozen=True)
class KeptYears:
    """The cut a build makes of a sampled read's population, read from coverage
    (`sampled_cut`). It has every coverage row's years before (`held`) and after (`kept`) the cut,
    keyed by its variable, facet, recipient and `donor` (`keys`, sorted, `_row_keys`). It also has the
    facets every variable's rows were read from (`facets`), the variables coverage does not
    decide (`refused`) and the graph role every coverage role names (`role_names`). It also has the cut
    itself (`cut`), which decides a group coverage does not cover or decide
    (`holds_declared_total`)."""

    keys: np.ndarray
    held: np.ndarray
    kept: np.ndarray
    codes: tuple[Mapping[str, int], ...]
    facets: Mapping[str, frozenset[str]]
    provenances: Mapping[str, str | None]
    refused: frozenset[str]
    role_names: Mapping[Role, str]
    horizon: YearHorizon
    cut: TotalsCut

    def _rows(self, stat_var: str, role_tuple: RoleTuple) -> np.ndarray | None:
        """The positions of the coverage rows of the group `(stat_var, role_tuple)` over the
        facets read for `stat_var`, None where coverage has none or does not decide its
        variable."""
        if stat_var in self.refused:
            return None
        entities = dict(role_tuple)

        def entity(role: Role) -> str:
            name = self.role_names.get(role)
            return ABSENT_ENTITY if name is None else entities.get(name, ABSENT_ENTITY)

        variables, facets, recipients, donors = self.codes
        variable = variables.get(stat_var)
        recipient = recipients.get(entity("recipient"))
        donor = donors.get(entity("donor"))
        if variable is None or recipient is None or donor is None:
            return None
        facet_codes = np.array(
            [
                code
                for facet in sorted(self.facets.get(stat_var, ()))
                if (code := facets.get(facet)) is not None
            ],
            dtype=np.int64,
        )
        count = len(facet_codes)
        wanted = _row_keys(
            [
                np.full(count, variable, dtype=np.int64),
                facet_codes,
                np.full(count, recipient, dtype=np.int64),
                np.full(count, donor, dtype=np.int64),
            ],
            self.codes,
        )
        starts = np.searchsorted(self.keys, wanted, side="left")
        ends = np.searchsorted(self.keys, wanted, side="right")
        hits = np.concatenate(
            [np.arange(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]
            or [np.empty(0, dtype=np.int64)]
        )
        return hits if len(hits) else None

    def lost(self, stat_var: str, role_tuple: RoleTuple) -> int:
        """How many of the group's years the cut leaves out, counting every year once across
        the group's facets."""
        rows = self._rows(stat_var, role_tuple)
        if rows is None:
            return 0
        held = np.bitwise_or.reduce(self.held[rows], axis=0)
        kept = np.bitwise_or.reduce(self.kept[rows], axis=0)
        return _popcount(held & ~kept)

    def emptied(self, stat_var: str, role_tuple: RoleTuple) -> bool:
        """Whether the cut leaves the group no year, or coverage does not decide it and its
        party on an open role is a declared total of its facets' datasets."""
        rows = self._rows(stat_var, role_tuple)
        if rows is None:
            return self._holds_total(stat_var, role_tuple)
        return not self.kept[rows].any()

    def points[P: tuple[str, float | None]](
        self, stat_var: str, role_tuple: RoleTuple, points: Sequence[P]
    ) -> list[P] | None:
        """`points` less those in years the group's cut leaves out, None where no valued
        point is left. A point with no value stays while the group keeps a valued one. A group
        coverage does not cover or decide keeps its points unless its party on an open role is
        a declared total of its facets' datasets."""
        rows = self._rows(stat_var, role_tuple)
        if rows is None:
            return None if self._holds_total(stat_var, role_tuple) else list(points)
        bits = mask_bits(np.bitwise_or.reduce(self.kept[rows], axis=0).tolist())
        epoch = self.horizon.epoch_year

        def kept(date: str) -> bool:
            bit = int(date[:4]) - epoch
            return bit >= 0 and bool(bits >> bit & 1)

        if not any(value is not None and kept(date) for date, value in points):
            return None
        return [p for p in points if p[1] is None or kept(p[0])]

    def _groups(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every (variable, recipient, `donor`) group's years before the cut and kept years, the OR of its rows'
        masks across facets, and its count."""
        _variables, facets, recipients, donors = (max(len(codes), 1) for codes in self.codes)
        donor = self.keys % donors
        recipient = self.keys // donors % recipients
        variable = self.keys // donors // recipients // facets
        groups, at = np.unique(
            (variable * recipients + recipient) * donors + donor, return_inverse=True
        )
        at = at.reshape(-1)
        held = np.zeros((len(groups), self.held.shape[1]), dtype=np.uint64)
        kept = np.zeros_like(held)
        np.bitwise_or.at(held, at, self.held)
        np.bitwise_or.at(kept, at, self.kept)
        return held, kept, groups

    def emptied_groups(self) -> int:
        """How many (variable, recipient, `donor`) groups had a year that the cut empties."""
        held, kept, _groups = self._groups()
        return int((held.any(axis=1) & ~kept.any(axis=1)).sum())

    def lost_rows(self) -> int:
        """How many of the population's years the cut leaves out, counting every year of a group
        counted once across its facets, as `BulkPlan.observation_count` counts them."""
        held, kept, _groups = self._groups()
        return _popcount(held & ~kept)

    def _holds_total(self, stat_var: str, role_tuple: RoleTuple) -> bool:
        return holds_declared_total(
            role_tuple,
            self.cut,
            provenances={self.provenances.get(f) for f in self.facets.get(stat_var, ())},
        )


def _row_keys(columns: Sequence[np.ndarray], codes: Sequence[Mapping[str, int]]) -> np.ndarray:
    """One int64 key per coverage row from the codes of its variable, facet, recipient and
    `donor` (`columns`) under the widths of `codes`."""
    variable, facet, recipient, donor = columns
    facets, recipients, donors = (max(len(found), 1) for found in codes[1:])
    return ((variable * facets + facet) * recipients + recipient) * donors + donor


def _popcount(masks: np.ndarray) -> int:
    return int(np.unpackbits(np.ascontiguousarray(masks).view(np.uint8)).sum())


def cut_groups(
    found: SeriesYears,
    *,
    role_names: Mapping[Role, str],
    cut: TotalsCut,
    facet_metadata: Mapping[str, FacetMetadata],
    horizon: YearHorizon,
    converted: bool = False,
) -> tuple[np.ndarray, frozenset[str]] | None:
    """Every observation group of `found` with the years a build's cut keeps
    (`coverage_cut` over its coverage rows, `key_masks`), and the variables the cut does not
    decide. Those are the variables whose rows sit in more than one facet group and those coverage refuses.
    None where no variable is decided: under a unit conversion (`converted`), which a build
    applies before its cut, where `found` has no coverage rows (`SeriesYears.facets`, left
    out past `SAMPLED_CUT_ROWS`), or where every variable sits in several facet groups. Every
    fallback is logged with its datasets."""

    def datasets(variables: Iterable[str]) -> list[str]:
        return sorted(
            {
                str(found_facet.provenance_id)
                for sv in variables
                for f in found.variables[sv].facet_ids
                if (found_facet := facet_metadata.get(f)) is not None
            }
        )

    if converted:
        logger.info(
            "party totals of a count over %s not cut: a unit conversion runs before the cut",
            datasets(found.variables),
        )
        return None
    if found.facets is None:
        logger.info(
            "party totals of a count over %s not cut: more than %d coverage rows",
            datasets(found.variables),
            SAMPLED_CUT_ROWS,
        )
        return None
    grouped = sorted(sv for sv, kept in found.variables.items() if kept.groups != 1)
    if grouped:
        logger.info(
            "party totals of a count over %s not cut for %s: their rows sit in more than "
            "one facet group",
            datasets(grouped),
            grouped,
        )
    decided = [sv for sv in found.variables if sv not in grouped]
    if not decided:
        return None
    facets = found.facets
    keep = np.asarray(
        pc.is_in(
            pc.cast(facets.rows.column(VARIABLE_COLUMN), pa.string()),
            value_set=pa.array(decided, pa.string()),
        ).to_numpy(zero_copy_only=False),
        dtype=bool,
    )
    masks = facets.masks.copy()
    kept, refused = coverage_cut(
        FacetYears(
            rows=facets.rows.filter(pa.array(keep)), masks=facets.masks[keep], horizon=horizon
        ),
        role_columns=role_names,
        cut=cut,
        facet_metadata=facet_metadata,
        horizon=horizon,
    )
    masks[keep] = kept
    return key_masks(found, masks), frozenset({*grouped, *refused})


@dataclass(frozen=True)
class Retained:
    """The observation groups a read of a role-bearing population keeps once a build's
    party-totals cut runs, read from coverage (`retain`). It has the read (`found`, its groups in
    `SeriesYears.keys` order, None where nothing survives). It also has every group's kept years
    (`masks`, a group of an `undecided` variable keeping its uncut years). It also says whether every
    group's count is exact (`group_exact`). A count is of the group's years. A build
    writes one row per year of every facet collapse group (provenance, method and unit), so
    a group is exact only where its variable's rows sit in one facet collapse group
    (`KeptFacets.groups`). That is so for a cut group, and for an undecided group where no party of it
    on an open party role is a declared total of its facets' datasets
    (`holds_declared_total`). Its uncut count is then what a build keeps."""

    found: SeriesYears | None
    masks: np.ndarray
    group_exact: np.ndarray
    undecided: frozenset[str]
    horizon: YearHorizon

    def rows(self) -> int:
        """The points the groups keep: every group's distinct kept years, summed."""
        return _popcount(self.masks)

    def series(self) -> int:
        """How many groups keep a year."""
        return int(self.masks.any(axis=1).sum()) if len(self.masks) else 0

    def window(self) -> tuple[int, int] | None:
        """The first and last year a group keeps, None where none keeps a year."""
        if not self.series():
            return None
        first, last = year_bounds(np.bitwise_or.reduce(self.masks, axis=0)[None, :], self.horizon)
        return int(first[0]), int(last[0])

    @property
    def exact(self) -> bool:
        """Whether `rows` counts what a build keeps, an exact count and not an upper bound of it."""
        return bool(self.group_exact.all())


def retain(
    found: SeriesYears | None,
    *,
    role_names: Mapping[Role, str],
    totals: LeftOutTotals | None,
    facet_metadata: Mapping[str, FacetMetadata],
    horizon: YearHorizon,
    converted: bool = False,
) -> Retained:
    """The groups of `found` a build of a definition leaving party totals out (`totals`) keeps,
    with years cut as `cut_groups` decides, and every group whole where `totals` is None or its
    roles have no open party role. `found` is read with its coverage rows
    (`retained_with_facets`)."""
    cut = (
        None if totals is None else totals.cut([tuple((name, "") for name in role_names.values())])
    )
    if found is None:
        empty = np.zeros((0, 1), dtype=np.uint64)
        return Retained(
            found=None,
            masks=empty,
            group_exact=np.ones(0, dtype=bool),
            undecided=frozenset(),
            horizon=horizon,
        )
    masks = found.masks
    key_rows = found.key_rows.combine_chunks()
    # Each distinct variable, and every group's position among them.
    codes, variable_at = np.unique(dictionary_codes(key_rows[VARIABLE_COLUMN]), return_inverse=True)
    variables = decode_codes(_dictionary(key_rows[VARIABLE_COLUMN]), codes)
    exact = np.array([found.variables[sv].groups == 1 for sv in variables], dtype=bool)[variable_at]
    undecided: frozenset[str] = frozenset()
    if cut is not None:
        cut_years = cut_groups(
            found,
            role_names=role_names,
            cut=cut,
            facet_metadata=facet_metadata,
            horizon=horizon,
            converted=converted,
        )
        decided, undecided = (
            cut_years if cut_years is not None else (None, frozenset(found.variables))
        )
        uncut = np.array([sv in undecided for sv in variables], dtype=bool)[variable_at]
        if decided is not None:
            masks = np.where(uncut[:, None], found.masks, decided)
        provenances = [
            frozenset(
                found_facet.provenance_id if (found_facet := facet_metadata.get(f)) else None
                for f in found.variables[sv].facet_ids
            )
            for sv in variables
        ]
        asked = np.flatnonzero(uncut & exact)
        exact[asked] = ~_groups_with_totals(
            key_rows, asked, provenances, variable_at, role_names=role_names, cut=cut
        )
    return Retained(
        found=found, masks=masks, group_exact=exact, undecided=undecided, horizon=horizon
    )


def _groups_with_totals(
    key_rows: pa.Table,
    asked: np.ndarray,
    provenances: Sequence[frozenset[str | None]],
    variable_at: np.ndarray,
    *,
    role_names: Mapping[Role, str],
    cut: TotalsCut,
) -> np.ndarray:
    """Whether each group of `key_rows` at the positions `asked` has a declared total
    (`holds_declared_total`). `provenances` has the provenances of each variable's facets, and
    `variable_at` every group's variable among them. The rule is asked once per role, distinct
    party and distinct set of provenances, since a group has a total where one of its parties is
    one."""
    distinct = list(dict.fromkeys(provenances))
    position = {held: at for at, held in enumerate(distinct)}
    held_at = np.array([position[held] for held in provenances], dtype=np.int64)[variable_at[asked]]
    holds = np.zeros(len(asked), dtype=bool)
    for role, name in role_names.items():
        column = key_rows[RECIPIENT_COLUMN if role == "recipient" else DONOR_COLUMN]
        parties = _dictionary(column)
        pairs, pair_at = np.unique(
            held_at * len(parties) + dictionary_codes(column)[asked], return_inverse=True
        )
        totals = [
            holds_declared_total(((name, dcid),), cut, provenances=distinct[at])
            for dcid, at in zip(
                decode_codes(parties, pairs % len(parties)),
                (pairs // len(parties)).tolist(),
                strict=True,
            )
        ]
        holds |= np.array(totals, dtype=bool)[pair_at]
    return holds


def _dictionary(column: pa.ChunkedArray) -> pa.Array:
    """The values of a one-chunk dictionary column, which its codes (`dictionary_codes`) index."""
    return cast("pa.DictionaryArray", column.chunk(0)).dictionary


def retained_with_facets(totals: LeftOutTotals | None, *, converted: bool) -> bool:
    """Whether a read `retain` cuts under `totals` lists its coverage rows: where a cut
    applies and no unit conversion runs before it."""
    return totals is not None and not converted


def retained_rows(
    plan: ReadPlan,
    index: CoverageIndex,
    *,
    totals: LeftOutTotals | None,
    years: PlanYears,
    conversion: CountConversion,
) -> Retained | None:
    """The groups, rows and years `plan`, a role-bearing plan, serves under `years` once a
    build of a definition leaving party totals out (`totals`) cuts them (`retain`). They are the
    coverage rows a download counts (`CoverageIndex.served_extent`'s read, with its served
    rows, exclusions, `latest` election, conversion years and opt-in), cut as a build cuts its
    frame. A variable the cut does not decide keeps its uncut years, an upper bound where a
    group of it has a declared total. None where the plan has no roles or the index lacks a
    member the plan reads."""
    # Imported on first use, since the download module states its counts through this one.
    from dfo_apis.search.retrieval.download import coverage_kept_years

    if plan.roles is None or not all(index.covers(sv) for sv in plan.members):
        return None
    read = years if isinstance(years, TimeWindow) else None
    latest = latest_election(plan, years)
    counted = conversion if isinstance(conversion, CountedConversion) else None
    role_names = plan.roles.role_names
    converted = conversion is not None
    found = index.series_years(
        variables=plan.members,
        bound=plan.roles.bound,
        served=counted_rows(plan, latest),
        excluded=coverage_exclusions(plan),
        first_year=read.start_year if read is not None else None,
        last_year=read.end_year if read is not None else None,
        latest=latest,
        kept_years=coverage_kept_years(counted, role_names) if counted is not None else None,
        include=opt_in(years),
        with_facets=retained_with_facets(totals, converted=converted),
        facets_limit=SAMPLED_CUT_ROWS,
    )
    return retain(
        found,
        role_names=role_names,
        totals=totals,
        facet_metadata=index.facet_metadata,
        horizon=index.horizon,
        converted=converted,
    )


def sampled_cut(
    coverage: CoverageIndex,
    reads: Mapping[str, CoverageRead],
    *,
    bound: BoundRoles,
    role_names: Mapping[Role, str],
    left_out: LeftOutTotals,
    include: frozenset[str],
    estimated_rows: int | None = None,
) -> KeptYears | None:
    """The cut a build makes of the population `reads` stand for, for a read that serves a
    sample of it, by variable. The coverage rows come from `CoverageIndex.series_years`, the read
    a count reads, with the withheld-period cut of `include`, once per distinct range of years.
    A continuing facet keeps only the years after its group's last served year (`_continued`),
    as a build's continuation does. The rows are then cut in one pass (`coverage_cut`).
    None, logged with the datasets it covers, where the roles do not decide it or the population
    has more than `SAMPLED_CUT_ROWS` rows (`estimated_rows` before the read where given). The read
    then drops every declared total of its sample (`without_party_totals`)."""
    cut = left_out.cut([tuple((name, "") for name in role_names.values())])
    if cut is None or not reads:
        return None
    metadata = coverage.facet_metadata
    facets_of = {variable: read.facets for variable, read in reads.items()}
    provenances = {
        facet: found.provenance_id if (found := metadata.get(facet)) is not None else None
        for facets in facets_of.values()
        for facet in facets
    }
    datasets = sorted({str(p) for p in provenances.values()})

    def too_many(rows: int) -> bool:
        if rows <= SAMPLED_CUT_ROWS:
            return False
        logger.info(
            "party totals of a sampled preview of %s drop whole: %d coverage rows exceed %d",
            datasets,
            rows,
            SAMPLED_CUT_ROWS,
        )
        return True

    if estimated_rows is not None and too_many(estimated_rows):
        return None
    tables: list[pa.Table] = []
    masks: list[np.ndarray] = []
    windows: dict[tuple[int | None, int | None], list[str]] = {}
    for variable, read in reads.items():
        windows.setdefault((read.first_year, read.last_year), []).append(variable)
    for (first_year, last_year), variables in windows.items():
        found = coverage.series_years(
            variables=variables,
            bound=bound,
            admits=lambda sv, facet: facet in reads[sv].facets,
            first_year=first_year,
            last_year=last_year,
            include=include,
            with_facets=True,
        )
        if found is None or found.facets is None or not found.facets.rows.num_rows:
            continue
        rows = found.facets.rows
        table = pa.table(
            {
                name: pc.cast(rows.column(name), pa.string())
                for name in (VARIABLE_COLUMN, FACET_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)
            }
        ).combine_chunks()
        is_continuing = admitted_row_mask(rows, lambda sv, facet: facet in reads[sv].continuing)
        tables.append(table)
        masks.append(_continued(table, found.facets.masks, is_continuing))
    if not tables or too_many(sum(table.num_rows for table in tables)):
        return None
    table = pa.concat_tables(tables).combine_chunks()
    held = np.concatenate(masks)
    horizon = coverage.horizon
    kept, refused = coverage_cut(
        FacetYears(rows=table, masks=held, horizon=horizon),
        role_columns=role_names,
        cut=cut,
        facet_metadata=metadata,
        horizon=horizon,
    )
    codes: list[dict[str, int]] = []
    columns: list[np.ndarray] = []
    for name in (VARIABLE_COLUMN, FACET_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN):
        encoded = cast("pa.DictionaryArray", pc.dictionary_encode(table.column(name).chunk(0)))
        codes.append({str(value): at for at, value in enumerate(encoded.dictionary.to_pylist())})
        columns.append(encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64))
    keys = _row_keys(columns, codes)
    order = np.argsort(keys, kind="stable")
    return KeptYears(
        keys=keys[order],
        held=held[order],
        kept=kept[order],
        codes=tuple(codes),
        facets=facets_of,
        provenances=provenances,
        refused=refused,
        role_names=role_names,
        horizon=horizon,
        cut=cut,
    )


def _continued(table: pa.Table, masks: np.ndarray, is_continuing: np.ndarray) -> np.ndarray:
    """`masks` with every row `is_continuing` marks, a continuing facet's, narrowed to the years
    after the last year its (variable, recipient, `donor`) group has under the other facets. A build
    keeps a continuing method's rows only past the served method's last period
    (`dfo_data_tools.materialise.frames.columnar.continuation_mask`) in the same way. A group with no row
    under the other facets keeps its continuing rows whole."""
    if not is_continuing.any():
        return masks
    group = np.zeros(table.num_rows, dtype=np.int64)
    for name in (VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN):
        encoded = cast("pa.DictionaryArray", pc.dictionary_encode(table.column(name).chunk(0)))
        group = group * len(encoded.dictionary) + encoded.indices.to_numpy(
            zero_copy_only=False
        ).astype(np.int64)
    _groups, at = np.unique(group, return_inverse=True)
    at = at.reshape(-1)
    last_bit = np.full(len(_groups), -1, dtype=np.int64)
    served = ~is_continuing
    np.maximum.at(last_bit, at[served], _last_bits(masks[served]))
    through = last_bit[at[is_continuing]]
    out = masks.copy()
    for word in range(masks.shape[1]):
        cleared = np.clip(through - MASK_WORD_BITS * word + 1, 0, MASK_WORD_BITS)
        above = np.where(
            cleared >= MASK_WORD_BITS,
            np.uint64(0),
            ~(
                (np.uint64(1) << np.minimum(cleared, MASK_WORD_BITS - 1).astype(np.uint64))
                - np.uint64(1)
            ),
        ).astype(np.uint64)
        out[is_continuing, word] &= above
    return out


def _last_bits(masks: np.ndarray) -> np.ndarray:
    """Every row's highest set bit across its mask words, -1 for an empty mask."""
    last = np.full(len(masks), -1, dtype=np.int64)
    for word in range(masks.shape[1]):
        values = masks[:, word]
        on = values != 0
        if not on.any():
            continue
        high = np.floor(np.log2(values[on].astype(np.float64))).astype(np.int64)
        high = np.minimum(high, MASK_WORD_BITS - 1)
        # A float can round up past the highest bit, so step back where the bit is not set.
        over = (values[on] >> high.astype(np.uint64)) == 0
        high[over] -= 1
        last[on] = MASK_WORD_BITS * word + high
    return last


def holds_declared_total(
    role_tuple: RoleTuple, cut: TotalsCut, *, provenances: Collection[str | None]
) -> bool:
    """Whether a party of `role_tuple` on one of `cut`'s roles is a total the code index
    declares in the dataset of one of `provenances`, the provenances the group's points may
    come from. They are read as their declared datasets (`TotalsCut.dataset_of`), as a build reads a
    row's (`is_declared_total`)."""
    # Imported on first use, since the search surface mounts without the datasets surface's modules.
    from dfo_apis.datasets.frames.party_totals import is_declared_total

    datasets = {None if p is None else cut.dataset_of(p) for p in provenances}
    return any(
        role in cut.roles
        and (axis := role_key_axis(role)) is not None
        and any(
            is_declared_total(dcid, dataset, axis=axis, parties=cut.parties) for dataset in datasets
        )
        for role, dcid in role_tuple
    )


def _holds_total(key: SeriesKey, read: SeriesRead, cut: TotalsCut) -> bool:
    return holds_declared_total(key[1], cut, provenances=(read.facets.get("provenance"),))


def _keeping[K: SeriesKey](
    reads: Mapping[K, SeriesRead], keep: Callable[[K, str], bool]
) -> dict[K, SeriesRead]:
    out: dict[K, SeriesRead] = {}
    for key, read in reads.items():
        valued = [point for point in read.points if point[1] is not None]
        survivors = [point for point in valued if keep(key, point[0])]
        if len(survivors) == len(valued):
            out[key] = read
        elif survivors:
            points = [point for point in read.points if point[1] is None or point in survivors]
            lost = len(valued) - len(survivors)
            out[key] = replace(read, points=points, total_rows=max(read.total_rows - lost, 0))
    return out
