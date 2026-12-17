"""Leave the group totals of a preview's open party roles out of its observation groups, as a
build of a definition that leaves party totals out cuts its frame
(`dfo_apis.datasets.frames.party_totals.cut_party_totals`).

A read whose definition leaves party totals out (`PreviewRead.party_totals`) cuts the groups
it read before it ranks, samples or counts them, so the preview's groups, its scalar, its
truncation counts and its order all describe the cut frame. The open party roles are the
party roles of the read's role tuples on a flow axis the definition leaves open
(`LeftOutTotals`), read from the definition plan a build of it reads (`plan_party_totals`):
a resubmitted version 2 definition's, and a fresh route 4 answer's, the definition it is
minted as (`minted_party_totals`), so the cut and the dataset the answer names agree.

A read that has every group of its population (`whole`) forms the frame a build reads, one
row per point with a value, each group's `StatVar`, roles, unit, measurement method and
provenance its observation group, and keeps the points `cut_party_totals` keeps. A read that
has part of its population, such as a `fixed` bulk read or a group whose points a row limit
cut, decides the cut from coverage (`sampled_cut`): the coverage rows of its population go
through the build's own row forming and rule (`coverage_cut`, `series_kept_masks`), and the
read keeps the years each of its groups keeps there, counting the rows the cut leaves. Where
coverage does not decide it (a facet without metadata or not annual, several units in one
variable, more than `SAMPLED_CUT_ROWS` rows, a `latest` read), which is logged, the read
drops every point whose party the code index declares a total in the dataset of the group's
provenance (`holds_declared_total`), whole totals included. That drops at least what a build
drops, so every point left is one the build keeps, and its population counts are upper
bounds.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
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

from dfo_apis.datasets.frames.party_totals import (
    cut_party_totals,
    is_declared_total,
    series_kept_masks,
)
from dfo_apis.stores.specs.definition_plan import DefinitionPlan, definition_plan
from dfo_data_tools.datacommons.sdmx.results import VARIABLE_COLUMN as SDMX_VARIABLE_COLUMN
from dfo_data_tools.indexes.code_index.model.shared import get_index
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
    from collections.abc import Generator, Iterator

    from dfo_apis.search.models.terms.identity import BaseIdentity
    from dfo_apis.search.render.observations import SeriesRead
    from dfo_data_tools.indexes.code_index.model.types import PartyRow
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role
    from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, YearHorizon

type RoleTuple = tuple[tuple[str, str], ...]
type SeriesKey = tuple[str, RoleTuple]

UNIT_COLUMN = "unit"
METHOD_COLUMN = "measurementMethod"
_COLUMNS = (UNIT_COLUMN, METHOD_COLUMN, "provenance")

logger = logging.getLogger(__name__)

_LEFT_OUT: ContextVar[bool] = ContextVar("party_totals_left_out", default=False)


@contextmanager
def leaving_party_totals_out() -> Generator[None]:
    """Mark the fresh answers the block runs as answers whose definitions leave party totals out,
    as route 4 mints every definition with an open party role (`stores.specs.v2.
    PARTY_TOTALS_DEFAULT`). A resubmit of a version 2 definition reads the plan of that definition."""
    token = _LEFT_OUT.set(True)
    try:
        yield
    finally:
        _LEFT_OUT.reset(token)


def leaves_party_totals_out() -> bool:
    """Whether the running request's fresh answers leave party totals out
    (`leaving_party_totals_out`)."""
    return _LEFT_OUT.get()


def minted_party_totals(identity: BaseIdentity) -> LeftOutTotals | None:
    """The cut of a fresh answer minted as `identity`, where the running request's fresh
    answers leave party totals out (`leaves_party_totals_out`): the cut a build of the
    definition makes, read from its definition plan (`plan_party_totals`). `None` outside
    such a request and for a spec1 identity, whose definition keeps the totals."""
    if not leaves_party_totals_out() or identity.identity_version != 2:
        return None
    return plan_party_totals(definition_plan(identity.model_dump(mode="json", exclude_none=True)))


def suggestion_party_totals(open_axes: Collection[RoleAxis]) -> LeftOutTotals | None:
    """The cut of a nearest-real suggestion's preview, which mints no identity before its
    preview is read: its request's open axes `open_axes`, where the running request's fresh
    answers leave party totals out (`leaves_party_totals_out`), else `None`."""
    return LeftOutTotals(open_axes=frozenset(open_axes)) if leaves_party_totals_out() else None


def plan_party_totals(plan: DefinitionPlan) -> LeftOutTotals | None:
    """The cut a build under `plan` makes: on the axes its member query binds no entity on
    (`LeftOutTotals.of_identity`) where it leaves party totals out, else `None`."""
    return LeftOutTotals.of_identity(plan.query) if plan.party_totals_left_out else None


@dataclass(frozen=True, slots=True)
class TotalsCut:
    """The open party `roles` a read leaves totals out of, with kinds from the code index's
    `parties`, and the declared dataset each provenance belongs to (`dataset_of`,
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
) -> np.ndarray | None:
    """The years each coverage row of `found` keeps through the cut a build makes
    (`series_kept_masks`), as `(rows, words)` year masks on `horizon`, aligned with
    `found.rows`. `None`, logged with the datasets it covers, where a facet of the rows has no
    metadata or a period other than a year, since a year bit then stands for several cells, or
    where one variable's facets hold more than one unit once `stated_units` fills the empty
    ones, since a frame's unit cells may group them otherwise.

    The rows pass through what a build applies to each row it reads: one SDMX-shaped row per
    (variable, facet) present, with the facet's unit, measurement method and provenance, goes
    through `fill_stated_units` and `columnar.dataset_cells`, which reads a member provenance
    as its declared dataset, and is expanded to the coverage rows with its role columns under
    their graph role names (`role_columns`), a role the row has no party on null."""
    if not found.rows.num_rows:
        return found.masks.copy()
    text = {
        name: pc.cast(found.rows.column(name), pa.string()).combine_chunks()
        for name in (VARIABLE_COLUMN, FACET_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)
    }
    codes = []
    for name in (VARIABLE_COLUMN, FACET_COLUMN):
        encoded = cast("pa.DictionaryArray", pc.dictionary_encode(text[name]))
        codes.append(encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64))
    # One row per distinct (variable, facet), and each coverage row's position among them.
    _pairs, first, row_at = np.unique(
        codes[0] * (int(codes[1].max()) + 1) + codes[1], return_index=True, return_inverse=True
    )
    row_at = row_at.reshape(-1)
    variables = cast("list[str]", text[VARIABLE_COLUMN].take(first).to_pylist())
    facets = cast("list[str]", text[FACET_COLUMN].take(first).to_pylist())
    metadata = [facet_metadata.get(facet) for facet in facets]
    if missing := sorted({f for f, m in zip(facets, metadata, strict=True) if m is None}):
        logger.info("party totals of coverage rows not cut: facets %s have no metadata", missing)
        return None
    known = cast("list[FacetMetadata]", metadata)
    if periodic := sorted({str(m.provenance_id) for m in known if m.observation_period != _ANNUAL}):
        logger.info("party totals of coverage rows of %s not cut: a facet is not annual", periodic)
        return None
    batch = fill_stated_units(
        pa.record_batch(
            {
                SDMX_VARIABLE_COLUMN: pa.array(variables, pa.string()),
                UNIT_COLUMN: pa.array([m.unit for m in known], pa.string()),
                METHOD_COLUMN: pa.array([m.measurement_method for m in known], pa.string()),
                PROVENANCE_COLUMN: pa.array([m.provenance_id for m in known], pa.string()),
            }
        ),
        stated_units,
    )
    units: dict[str, set[str | None]] = {}
    for variable, unit in zip(variables, batch.column(UNIT_COLUMN).to_pylist(), strict=True):
        units.setdefault(variable, set()).add(unit)
    if mixed := sorted(variable for variable, held in units.items() if len(held) > 1):
        logger.info(
            "party totals of coverage rows of %s not cut: variables %s hold several units",
            sorted({str(m.provenance_id) for m in known}),
            mixed,
        )
        return None
    batch = dataset_cells(batch)
    taken = pa.Table.from_batches([batch]).take(pa.array(row_at, pa.int64()))
    series = {
        _STAT_VAR: taken.column(SDMX_VARIABLE_COLUMN),
        UNIT_COLUMN: taken.column(UNIT_COLUMN),
        METHOD_COLUMN: taken.column(METHOD_COLUMN),
        PROVENANCE_COLUMN: taken.column(PROVENANCE_COLUMN),
    }
    for role, name in role_columns.items():
        column = text[RECIPIENT_COLUMN if role == "recipient" else DONOR_COLUMN]
        series[name] = pc.if_else(
            pc.equal(column, pa.scalar(ABSENT_ENTITY)), pa.scalar(None, pa.string()), column
        )
    periods = [
        str(horizon.epoch_year + bit) for bit in range(MASK_WORD_BITS * found.masks.shape[1])
    ]
    return series_kept_masks(
        pa.table(series),
        found.masks,
        periods=periods,
        roles=tuple(role for role in cut.roles if role in role_columns.values()),
        parties=cut.parties,
    )


def key_masks(found: SeriesYears, kept: np.ndarray) -> np.ndarray:
    """Each observation group of `found`, in its order, with the years its coverage rows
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
class CoverageGroup:
    """One (variable, facet) group of coverage rows a sampled read's cut reads (`sampled_cut`):
    its row count, its facet's metadata, and the read of its rows' years in the read's window."""

    variable: str
    facet_id: str
    rows: int
    metadata: FacetMetadata
    read: Callable[[], FacetYears | None]


@dataclass(frozen=True)
class KeptYears:
    """The cut a build makes of a sampled read's population, read from coverage
    (`sampled_cut`): each coverage row's years before (`held`) and after (`kept`) the cut,
    keyed by its variable, facet, recipient and donor (`keys`, sorted, `_row_key`), and the
    facets each variable's rows were read from (`facets`), the graph role each coverage role
    names (`role_names`), and the cut itself (`cut`), which decides a group coverage does not
    hold (`holds_declared_total`)."""

    keys: np.ndarray
    held: np.ndarray
    kept: np.ndarray
    codes: tuple[Mapping[str, int], ...]
    facets: Mapping[str, frozenset[str]]
    provenances: Mapping[str, str | None]
    role_names: Mapping[Role, str]
    horizon: YearHorizon
    cut: TotalsCut

    def _rows(self, stat_var: str, role_tuple: RoleTuple) -> np.ndarray | None:
        """The positions of the coverage rows of the group `(stat_var, role_tuple)` over the
        facets read for `stat_var`, None where coverage holds none."""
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
        """How many of the group's coverage rows' years the cut leaves out."""
        rows = self._rows(stat_var, role_tuple)
        if rows is None:
            return 0
        return _popcount(self.held[rows] & ~self.kept[rows])

    def emptied(self, stat_var: str, role_tuple: RoleTuple) -> bool:
        """Whether the cut leaves the group no year, or coverage holds none of it and its party
        on an open role is a declared total of its facets' datasets."""
        rows = self._rows(stat_var, role_tuple)
        if rows is None:
            return self._holds_total(stat_var, role_tuple)
        return not self.kept[rows].any()

    def points[P: tuple[str, float | None]](
        self, stat_var: str, role_tuple: RoleTuple, points: Sequence[P]
    ) -> list[P] | None:
        """`points` less those in years the group's cut leaves out, None where it keeps no
        valued point. A point with no value stays while the group keeps a valued one. A group
        coverage does not hold keeps its points unless its party on an open role is a
        declared total of its facets' datasets."""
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

    def emptied_groups(self) -> int:
        """How many (variable, recipient, donor) groups held a year that the cut empties."""
        _variables, facets, recipients, donors = (len(codes) for codes in self.codes)
        donor = self.keys % donors
        recipient = self.keys // donors % recipients
        variable = self.keys // donors // recipients // facets
        groups, at = np.unique(
            (variable * recipients + recipient) * donors + donor, return_inverse=True
        )
        held = np.zeros(len(groups), dtype=bool)
        kept = np.zeros(len(groups), dtype=bool)
        np.logical_or.at(held, at.reshape(-1), self.held.any(axis=1))
        np.logical_or.at(kept, at.reshape(-1), self.kept.any(axis=1))
        return int((held & ~kept).sum())

    def lost_rows(self) -> int:
        """How many coverage row years the cut leaves out across the population."""
        return _popcount(self.held & ~self.kept)

    def _holds_total(self, stat_var: str, role_tuple: RoleTuple) -> bool:
        return holds_declared_total(
            role_tuple,
            self.cut,
            provenances={self.provenances.get(f) for f in self.facets.get(stat_var, ())},
        )


def _row_keys(columns: Sequence[np.ndarray], codes: Sequence[Mapping[str, int]]) -> np.ndarray:
    """One int64 key per coverage row from the codes of its variable, facet, recipient and
    donor (`columns`) under the widths of `codes`."""
    variable, facet, recipient, donor = columns
    facets, recipients, donors = (max(len(found), 1) for found in codes[1:])
    return ((variable * facets + facet) * recipients + recipient) * donors + donor


def _popcount(masks: np.ndarray) -> int:
    return int(np.unpackbits(masks.view(np.uint8)).sum())


def sampled_cut(
    groups: Sequence[CoverageGroup],
    *,
    role_names: Mapping[Role, str],
    left_out: LeftOutTotals,
    stated_units: Mapping[str, str] = MappingProxyType({}),
) -> KeptYears | None:
    """The cut a build makes of the population `groups` stand for (`coverage_cut`), for a read
    that serves a sample of it. None, logged with the datasets it covers, where the roles,
    facets or horizon do not decide it, or `groups` hold more than `SAMPLED_CUT_ROWS` rows; the
    read then drops every declared total of its sample (`without_party_totals`)."""
    cut = left_out.cut([tuple((name, "") for name in role_names.values())])
    if cut is None or not groups:
        return None
    datasets = sorted({str(group.metadata.provenance_id) for group in groups})
    rows = sum(group.rows for group in groups)
    if rows > SAMPLED_CUT_ROWS:
        logger.info(
            "party totals of a sampled preview of %s drop whole: %d coverage rows exceed %d",
            datasets,
            rows,
            SAMPLED_CUT_ROWS,
        )
        return None
    found = [years for group in groups if (years := group.read()) is not None]
    if not found:
        return None
    horizon = found[0].horizon
    if horizon is None or any(years.horizon != horizon for years in found):
        logger.info(
            "party totals of a sampled preview of %s drop whole: its coverage rows state no "
            "one horizon",
            datasets,
        )
        return None
    table = pa.concat_tables(
        [
            pa.table(
                {
                    name: pc.cast(years.rows.column(name), pa.string())
                    for name in (VARIABLE_COLUMN, FACET_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)
                }
            )
            for years in found
        ]
    ).combine_chunks()
    held = np.concatenate([years.masks for years in found])
    kept = coverage_cut(
        FacetYears(rows=table, masks=held, horizon=horizon),
        role_columns=role_names,
        cut=cut,
        facet_metadata={group.facet_id: group.metadata for group in groups},
        horizon=horizon,
        stated_units=stated_units,
    )
    if kept is None:
        return None
    codes: list[dict[str, int]] = []
    columns: list[np.ndarray] = []
    for name in (VARIABLE_COLUMN, FACET_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN):
        encoded = cast("pa.DictionaryArray", pc.dictionary_encode(table.column(name).chunk(0)))
        codes.append({str(value): at for at, value in enumerate(encoded.dictionary.to_pylist())})
        columns.append(encoded.indices.to_numpy(zero_copy_only=False).astype(np.int64))
    keys = _row_keys(columns, codes)
    order = np.argsort(keys, kind="stable")
    facets: dict[str, set[str]] = {}
    for group in groups:
        facets.setdefault(group.variable, set()).add(group.facet_id)
    return KeptYears(
        keys=keys[order],
        held=held[order],
        kept=kept[order],
        codes=tuple(codes),
        facets={variable: frozenset(found) for variable, found in facets.items()},
        provenances={group.facet_id: group.metadata.provenance_id for group in groups},
        role_names=role_names,
        horizon=horizon,
        cut=cut,
    )


def holds_declared_total(
    role_tuple: RoleTuple, cut: TotalsCut, *, provenances: Collection[str | None]
) -> bool:
    """Whether a party of `role_tuple` on one of `cut`'s roles is a total the code index
    declares in the dataset of one of `provenances`, the provenances the group's points may
    come from, each read as its declared dataset (`TotalsCut.dataset_of`), as a build reads a
    row's (`is_declared_total`)."""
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
