"""Leave the group totals of a preview's open party roles out of its observation groups, as a
build of a definition that leaves party totals out cuts its frame
(`dfo_apis.datasets.frames.party_totals.cut_party_totals`).

A read whose definition leaves party totals out (`PreviewRead.party_totals`) cuts the groups
it read before it ranks, samples or counts them, so the preview's groups, its scalar, its
truncation counts and its order all describe the cut frame. The open party roles are the
party roles of the read's role tuples on a flow axis the definition leaves open
(`LeftOutTotals`): for a version 2 definition the axes its entities bind no entity on, the
roles a build of it cuts (`LeftOutTotals.of_identity`), and for a fresh answer the axes its
places leave open (`state.PlaceRoles.open_axes`), which its minted definition leaves
unbound.

A read that has every group of its population (`whole`) forms the frame a build reads, one
row per point with a value, each group's `StatVar`, roles, unit, measurement method and
provenance its observation group, and keeps the points `cut_party_totals` keeps. A read that
has part of its population, such as a `fixed` bulk read or a group whose points a row limit
cut, cannot tell whether a total is the only party of its observation group in some cell the
read left out, so it drops every point whose party the code index declares a total in the
group's dataset (`party_kind_of`), whole totals included. That drops at least what a build
drops, so every point left is one the build keeps.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from dfo_frame_grammar import Frame, FrameError

from dfo_apis.datasets.frames.party_totals import cut_party_totals
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.party_kinds import party_kind_of
from dfo_data_tools.materialise.reads.enrichment import is_party_role
from dfo_data_tools.platform.vocabulary.roles import AXIS_LABELS, RoleAxis, role_key_axis

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from dfo_apis.search.render.observations import SeriesRead
    from dfo_data_tools.indexes.code_index.model.types import PartyRow

type RoleTuple = tuple[tuple[str, str], ...]
type SeriesKey = tuple[str, RoleTuple]

_TOTAL_KIND = "total"
_COLUMNS = ("unit", "measurementMethod", "provenance")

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


def fresh_party_totals(open_axes: Collection[RoleAxis]) -> LeftOutTotals | None:
    """The cut of a fresh answer leaving `open_axes` open, where the running request's fresh
    answers leave party totals out (`leaves_party_totals_out`), else `None`."""
    return LeftOutTotals(open_axes=frozenset(open_axes)) if leaves_party_totals_out() else None


@dataclass(frozen=True, slots=True)
class TotalsCut:
    """The open party `roles` a read leaves totals out of, with kinds from the code index's
    `parties`."""

    roles: tuple[str, ...]
    parties: Mapping[str, PartyRow]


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
        return TotalsCut(roles=roles, parties=get_index().parties) if roles else None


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


def holds_declared_total(
    role_tuple: RoleTuple, cut: TotalsCut, *, provenances: Collection[str | None]
) -> bool:
    """Whether a party of `role_tuple` on one of `cut`'s roles is a total the code index
    declares in one of `provenances`, the datasets the group's points may come from."""
    return any(
        role in cut.roles
        and (axis := role_key_axis(role)) is not None
        and any(
            party_kind_of(
                dcid,
                axis=axis,
                parties=cut.parties,
                datasets=() if provenance is None else (provenance,),
            )
            == _TOTAL_KIND
            for provenance in provenances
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
