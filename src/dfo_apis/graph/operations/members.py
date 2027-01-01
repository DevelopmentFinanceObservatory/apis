"""List what belongs to a node, for `GET /v2/graph/node/members`, and where a listing starts,
for `GET /v2/graph/node?kind=`.

`read_members_page` lists a node's members under one `relation`, each with one owner, read in
process. `/v2` names the relations `includes` (`members`, or `countries` for a region), `child`,
`code`, `variable` and `dataset`:

- `codes`: a code system's codes, from the code index (`CodeIndex.codes_by_system`), ordered by
  code. The node is the system's graph id (`CodeSystemDeclaration.enum_dcid`).
- `children`: a code's direct children, from the code index (`CodeIndex.children`), ordered by
  code. A leaf answers an empty list.
- `datasets`: a source's upstream Datasets, from the origin catalogue through the source index
  (`build_source_catalogue`), ordered by dcid. A provenance with no Dataset is its entry, as
  the source index lists it.
- `variables`: the variables listed under a Dataset or a Provenance, ordered by dcid. The
  catalogue maps a Dataset to its Provenances, each Provenance is read as the dataset it is a
  member of in the code index (`CodeIndex.dataset_of`), and the code index's map from dataset to
  variables (`CodeIndex.variables_by_provenance`) gives the items, or, for a base provenance,
  the origin catalogue's variable table (`Catalogue.provenance_variables`). A dataset neither
  table lists variables under does not add any items, and the answer says `complete: false` with the gap
  `variables_not_indexed`. A member provenance of a declared dataset has no separate list,
  since the code index records variables by dataset, so the read refuses it at `/relation`,
  naming the dataset whose list has its variables.
- `members`: a group's members under a projection and an `as_of` date, from the membership
  policy, ordered by dcid.
- `countries`: a region's countries under its policy and a projection, ordered by dcid.

A membership answer includes the authority's gap (`membership_incomplete`) where it has the
projection only in part, and `projection_not_recorded` with no items where it records none. Both
answer `complete: false`. Items include the owner's label: the code index's for codes, the
catalogue's for Datasets, and the membership authority's canonical name for members. A
`variables` page takes its labels from one batched graph name read on the DCP-read executor,
under `GRAPH_NODE_TIMEOUT_SECONDS`; a read that fails, runs past it, or that the executor
refuses leaves them `null` with the gap `labels_not_read`. A label is `null` where its owner has no name.

The cursor (`dfo_apis.graph.wire.cursor`) is bound to the node, relation, projection, `as_of` date and order,
and to the build the caller names (`listing_build`), and continues after the last item's sort key, with the dcid breaking ties. `complete` is true
when the page reaches the end of a whole list, and `total` is the list's length, `null` where
the list is partial. `built_from` names the build of each table the list read.

Refusals are exceptions, which `dfo_apis.v2.graph` turns into problem responses.
`ListRequestInvalid` names a pointer: `/cursor` for a cursor that does not decode or belongs to
another walk, `/relation` for a relation a stored node lacks, and `/as_of` for a date asked of
an undated membership. An absent dcid raises `NodeNotHeld` in place of the `/relation` refusal. One node read
(`holds_node`) tells the two apart, and only a refusal makes it. The membership policy suffices
to recognise a group or region with or without a graph node. A membership policy the surface has
not published raises `MembershipUnavailable`. A failed node read raises its `GraphReadError`.

`code_roots` lists each code system with its code count, and `membership_roots` each group or
region with its member count under the default projection.

`read_members_page` returns beside the page whether a gap in it is transient, and the route then
answers `no-store`.
"""

from __future__ import annotations

import asyncio
import bisect
import functools
import logging
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal, cast

from pydantic import ConfigDict, Field

from dfo_apis.graph.config import GRAPH_NODE_TIMEOUT_SECONDS
from dfo_apis.graph.nodes.node_models import BuiltFromTable
from dfo_apis.graph.operations.node import (
    DcidTooLong,
    NodeNotHeld,
    holds_node,
)
from dfo_apis.graph.operations.sources import build_source_catalogue
from dfo_apis.graph.reader import GraphNodeReader
from dfo_apis.graph.reads.deps import (
    DcpExecutorSaturated,
    DcpExecutorShutDown,
    GraphDeps,
    GraphRuntime,
    run_dcp_read,
)
from dfo_apis.graph.wire import cursor
from dfo_apis.graph.wire.kinds import code_system_of
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.five_tuples import code_order
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    DEFAULT_PROJECTION,
    PLACE_PROJECTIONS,
    Membership,
    MembershipKind,
    MembershipPolicy,
    NotRecorded,
    Projection,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.registry import load_registry
from dfo_data_tools.indexes.series_coverage.served_variables import split_dataset
from dfo_data_tools.platform.wire.response_model import ResponseModel

logger = logging.getLogger(__name__)


MembersRelation = Literal["codes", "children", "datasets", "variables", "members", "countries"]
"""The relations `read_members_page` lists."""

_MEMBERSHIP_KINDS: dict[MembersRelation, MembershipKind] = {
    "members": "group",
    "countries": "region",
}
_VARIABLES_NOT_INDEXED = "variables_not_indexed"
_PROJECTION_NOT_RECORDED = "projection_not_recorded"
_LABELS_NOT_READ = "labels_not_read"
type SortKey = tuple[str, str]


class MemberItem(ResponseModel):
    """One item of a list: its dcid and the owner's label for it, `null` where the owner holds
    no name."""

    model_config = ConfigDict(title="GraphMemberItem")

    ref: str
    label: str | None


class CodeItem(MemberItem):
    """A code in a `codes` or `children` list, with its code and its parent's dcid."""

    model_config = ConfigDict(title="GraphCodeItem")

    code: str | None = Field(
        description="the publisher's code; null in a system whose values carry none"
    )
    parent: str | None = Field(description="the parent code's dcid; null for a top-level code")


class MembersPage(ResponseModel):
    """One page of a node's list under one relation."""

    model_config = ConfigDict(title="GraphMembersPage")

    ref: str = Field(description="the node whose list this is")
    relation: MembersRelation
    projection: Projection | None = Field(
        description="the membership projection listed; null for a relation that takes none"
    )
    as_of: date | None = Field(description="the date membership was read at; null for today")
    items: list[CodeItem | MemberItem]
    next_cursor: str | None = Field(
        description="the cursor for the next page; null when this page ends the list"
    )
    complete: bool = Field(
        description="whether the walk reached the end of a list the owner holds in full"
    )
    total: int | None = Field(description="the list's length; null where the list is partial")
    gaps: list[str] = Field(description="the code of each way the list is partial")
    built_from: dict[BuiltFromTable, str] = Field(
        description="the build of each table the list read"
    )


class RootEntry(ResponseModel):
    """A place to start listing from, with the length of its list."""

    model_config = ConfigDict(title="GraphRootEntry")

    ref: str
    label: str | None
    count: int = Field(
        description=(
            "codes for a code system, members under the default projection for a group or region"
        )
    )


class Roots(ResponseModel):
    """Where to start listing. Each list is ordered by dcid."""

    model_config = ConfigDict(title="GraphRoots")

    code_systems: list[RootEntry]
    groups: list[RootEntry]
    regions: list[RootEntry]
    sources: list[RootEntry]
    built_from: dict[BuiltFromTable, str] = Field(
        description="the build of each table the document read"
    )


class ListRequestInvalid(Exception):
    """A list request refused with `request_invalid` at `pointer`."""

    def __init__(self, pointer: str, detail: str) -> None:
        super().__init__(detail)
        self.pointer = pointer


class RelationLacked(ListRequestInvalid):
    """The node has no list of the requested relation. It is refused at `/relation`
    when the node exists, and `NodeNotHeld` replaces it otherwise. `listed_under` names the
    node with the requested list, if one exists."""

    def __init__(
        self, dcid: str, relation: MembersRelation, *, listed_under: str | None = None
    ) -> None:
        detail = f"{dcid!r} has no {relation} list"
        if listed_under is not None:
            detail += f"; its {relation} are listed under {listed_under!r}"
        super().__init__("/relation", detail)


class MembershipUnavailable(Exception):
    """The surface has not published a membership policy. The routes answer 503."""

    def __init__(self) -> None:
        super().__init__("the membership policy is not loaded")


@dataclass(frozen=True, slots=True)
class _Listing[R]:
    """A whole list in its order, and what a page of it says about the list."""

    rows: Sequence[R]
    sort_key: Callable[[R], SortKey]
    item: Callable[[R], MemberItem]
    order: Literal["code", "dcid"]
    built_from: dict[BuiltFromTable, str]
    gaps: tuple[str, ...] = ()
    whole: bool = True
    # The page's items without a label take the graph's, from one name read.
    graph_labels: bool = False


@dataclass(frozen=True, slots=True)
class _CatalogueLists:
    """The origin catalogue's lists for one build: each source's label and Datasets, and each
    Dataset's provenances."""

    sources: dict[str, str]
    datasets_by_source: dict[str, tuple[MemberItem, ...]]
    provenances_by_dataset: dict[str, tuple[str, ...]]


@functools.lru_cache(maxsize=1)
def catalogue_lists(build_id: str) -> _CatalogueLists:
    """The lists of the bound catalogue, built once per catalogue build from the source index
    (`build_source_catalogue`). `build_id` keys the cache and must identify the bound catalogue."""
    index = build_source_catalogue(registry=load_registry(), catalogue=current_catalogue())
    sources: dict[str, str] = {}
    datasets: dict[str, dict[str, MemberItem]] = {}
    provenances: dict[str, tuple[str, ...]] = {}
    for entry in index.sources:
        sources.setdefault(entry.source.ref, entry.source.label)
        held = datasets.setdefault(entry.source.ref, {})
        for dataset in entry.datasets:
            held[dataset.ref] = MemberItem(ref=dataset.ref, label=dataset.label)
            provenances[dataset.ref] = tuple(p.ref for p in dataset.provenances)
    return _CatalogueLists(
        sources=sources,
        datasets_by_source={
            ref: tuple(held[key] for key in sorted(held)) for ref, held in datasets.items()
        },
        provenances_by_dataset=provenances,
    )


type _Unions = dict[str, tuple[Sequence[str], bool]]

# The catalogue and code index `variable_unions` last served, each by weak reference, with
# their unions, swapped whole so a reader never pairs one catalogue with another's unions. A
# reload frees the pair it replaces.
_held_unions: tuple[weakref.ref[Catalogue], weakref.ref[CodeIndex], _Unions] | None = None


def variable_unions(catalogue: Catalogue, index: CodeIndex) -> _Unions:
    """Each Dataset's or Provenance's variables (`variables`) and whether every dataset
    it reads lists its variables, filled as dcids are asked for, so each page of one
    listing reads the union built once. The unions belong to the catalogue and code index
    objects themselves, so another catalogue or index starts empty whatever build id or
    stamp it includes. A process serves one loaded pair until it reloads either, and the
    unions have neither alive."""
    global _held_unions
    held = _held_unions
    if held is not None and held[0]() is catalogue and held[1]() is index:
        return held[2]
    unions: _Unions = {}
    _held_unions = (weakref.ref(catalogue), weakref.ref(index), unions)
    return unions


def _by_dcid(dcid: str) -> SortKey:
    return (dcid, dcid)


def _by_code(row: CodeRow) -> SortKey:
    return code_order(row)


def _code_item(row: CodeRow) -> CodeItem:
    return CodeItem(ref=row.dcid, label=row.label, code=row.code, parent=row.parent)


def _unlabelled(dcid: str) -> MemberItem:
    return MemberItem(ref=dcid, label=None)


def _labelled_by(labels: Mapping[str, str]) -> Callable[[str], MemberItem]:
    def item(dcid: str) -> MemberItem:
        return MemberItem(ref=dcid, label=labels.get(dcid))

    return item


def _same[I: MemberItem](item: I) -> I:
    return item


def _codes(dcid: str, index: CodeIndex) -> _Listing[CodeRow]:
    declaration = code_system_of(index, dcid)
    if declaration is None:
        raise RelationLacked(dcid, "codes")
    return _Listing(
        rows=index.codes_by_system.get(declaration.code_system, ()),
        sort_key=_by_code,
        item=_code_item,
        order="code",
        built_from={"code_index": index.stamp.content_hash},
    )


def _children(dcid: str, index: CodeIndex) -> _Listing[CodeRow]:
    if index.code_by_dcid(dcid) is None:
        raise RelationLacked(dcid, "children")
    return _Listing(
        rows=index.children(dcid),
        sort_key=_by_code,
        item=_code_item,
        order="code",
        built_from={"code_index": index.stamp.content_hash},
    )


def _datasets(dcid: str) -> _Listing[MemberItem]:
    catalogue = current_catalogue()
    datasets = catalogue_lists(catalogue.build_id).datasets_by_source.get(dcid)
    if datasets is None:
        raise RelationLacked(dcid, "datasets")
    return _Listing(
        rows=datasets,
        sort_key=lambda item: _by_dcid(item.ref),
        item=_same,
        order="dcid",
        built_from={"origin_catalogue": catalogue.build_id},
    )


def variables(dcid: str, index: CodeIndex) -> _Listing[str]:
    """A Dataset's variables are the union of the variables of the datasets its provenances
    belong to, each provenance read as the dataset it is a member of
    (`CodeIndex.dataset_of`), which keys the code index's variables. A dataset the code
    index does not have takes the variables the origin catalogue's variable table lists
    under it (`Catalogue.provenance_variables`), which covers base provenances. A dcid the
    catalogue lists as no Dataset is read as a Provenance, if either table has it. A
    member provenance of a declared dataset raises `RelationLacked` naming the dataset,
    since the index records which variables the dataset has and not which of its members
    has each. For the same reason a catalogue Dataset with some members of a declared
    dataset and not all (`CodeIndex.provenances_of`) raises `RelationLacked` naming the
    declared dataset."""
    if (dataset := index.dataset_of(dcid)) != dcid:
        raise RelationLacked(dcid, "variables", listed_under=dataset)
    catalogue = current_catalogue()
    provenances = catalogue_lists(catalogue.build_id).provenances_by_dataset.get(dcid)
    if provenances is None:
        if dcid not in index.variables_by_provenance and catalogue.provenance(dcid) is None:
            raise RelationLacked(dcid, "variables")
        provenances = (dcid,)
    if (declared := split_dataset(index, dcid, provenances)) is not None:
        raise RelationLacked(dcid, "variables", listed_under=declared)
    datasets = tuple(dict.fromkeys(index.dataset_of(p) for p in provenances))
    unions = variable_unions(catalogue, index)
    if (union := unions.get(dcid)) is None:
        held: list[Sequence[str]] = []
        for d in datasets:
            if d in index.variables_by_provenance:
                held.append(index.variables_by_provenance[d])
            elif listed := catalogue.provenance_variables(d):
                held.append(listed)
        union = unions[dcid] = (
            held[0] if len(held) == 1 else tuple(sorted({v for dcids in held for v in dcids})),
            len(held) == len(datasets),
        )
    rows, whole = union
    return _Listing(
        rows=rows,
        sort_key=_by_dcid,
        item=_unlabelled,
        order="dcid",
        built_from={
            "code_index": index.stamp.content_hash,
            "origin_catalogue": catalogue.build_id,
        },
        gaps=() if whole else (_VARIABLES_NOT_INDEXED,),
        whole=whole,
        graph_labels=True,
    )


def membership_policy(policy: MembershipPolicy | None) -> MembershipPolicy:
    if policy is None:
        raise MembershipUnavailable()
    return policy


def _membership(
    dcid: str,
    relation: MembersRelation,
    policy: MembershipPolicy,
    *,
    projection: Projection | None,
    as_of: date | None,
) -> _Listing[str]:
    """The members under `projection`, or with none the places a figure over the group or region
    counts (`PLACE_PROJECTIONS`)."""
    membership = policy.get(dcid) if dcid in policy else None
    if membership is None or membership.kind != _MEMBERSHIP_KINDS[relation]:
        raise RelationLacked(dcid, relation)
    if as_of is not None and not membership.dated:
        raise ListRequestInvalid("/as_of", f"{dcid!r} has an undated membership")
    cuts = PLACE_PROJECTIONS if projection is None else (projection,)
    rows: tuple[str, ...] = ()
    gaps: tuple[str, ...] = (_PROJECTION_NOT_RECORDED,)
    if membership.projections.issuperset(cuts):
        rows = (
            membership.places(as_of)
            if projection is None
            else cast(tuple[str, ...], membership.members(projection, as_of))
        )
        gaps = tuple(dict.fromkeys(gap.code for cut in cuts if (gap := membership.gap(cut))))
    return _Listing(
        rows=rows,
        sort_key=_by_dcid,
        item=_labelled_by(membership.member_labels),
        order="dcid",
        built_from={"membership": membership.authority.version},
        graph_labels=True,
        gaps=gaps,
        whole=not gaps,
    )


def _listing(
    runtime: GraphRuntime,
    dcid: str,
    relation: MembersRelation,
    *,
    projection: Projection | None,
    as_of: date | None,
) -> _Listing:
    match relation:
        case "codes":
            return _codes(dcid, get_index())
        case "children":
            return _children(dcid, get_index())
        case "datasets":
            return _datasets(dcid)
        case "variables":
            return variables(dcid, get_index())
        case "members" | "countries":
            policy = membership_policy(runtime.membership)
            return _membership(dcid, relation, policy, projection=projection, as_of=as_of)


def _page[R](
    listing: _Listing[R], binding: cursor.Binding, after: str | None, limit: int
) -> tuple[list[MemberItem], str | None]:
    """The page of `listing` that follows the cursor `after`, and the cursor past it."""
    start = 0
    if after is not None:
        try:
            position = cursor.decode(after, binding)
        except cursor.CursorInvalid as exc:
            raise ListRequestInvalid("/cursor", str(exc)) from None
        start = bisect.bisect_right(
            listing.rows, (position.key, position.dcid), key=listing.sort_key
        )
    rows = listing.rows[start : start + limit]
    more = start + limit < len(listing.rows)
    next_cursor = None
    if more:
        key, dcid = listing.sort_key(rows[-1])
        next_cursor = cursor.encode(binding, cursor.Position(key=key, dcid=dcid))
    return [listing.item(row) for row in rows], next_cursor


def _names_sync(graph: GraphNodeReader, dcids: list[str], *, deadline: float) -> dict[str, str]:
    """Each dcid's `display_name`, read from its `name` arc alone, as the node door labels it;
    a dcid with none is left out. An `alternateName` never becomes a label."""
    arcs = graph.node_arcs_many(dcids, properties=("name",), deadline=deadline)
    return {
        dcid: label
        for dcid, held in arcs.items()
        if held is not None and (label := display_name(held.get("name", ()), dcid)) is not None
    }


async def _graph_labels(deps: GraphDeps, items: list[MemberItem]) -> tuple[list[MemberItem], bool]:
    """`items`, those with no label labelled from one batched name read on the DCP executor,
    under the node deadline, and whether the read failed. A failed or refused read leaves those
    labels null."""
    unnamed = [item.ref for item in items if item.label is None]
    if not unnamed:
        return items, False
    # Under the caller's `GRAPH_NODE_TIMEOUT_SECONDS`, so a slow read costs labels alone.
    timeout = GRAPH_NODE_TIMEOUT_SECONDS / 2
    deadline = time.monotonic() + timeout
    try:
        labels = await asyncio.wait_for(
            run_dcp_read(
                deps.dcp_executor,
                _names_sync,
                deps.graph,
                unnamed,
                deadline=deadline,
            ),
            timeout=timeout,
        )
    except (GraphReadError, TimeoutError, DcpExecutorSaturated, DcpExecutorShutDown):
        logger.warning("Graph members door's label read failed", exc_info=True)
        return items, True
    return [
        item.model_copy(update={"label": labels[item.ref]}) if item.ref in labels else item
        for item in items
    ], False


async def read_members_page(
    runtime: GraphRuntime,
    dcid: str,
    relation: MembersRelation,
    *,
    projection: Projection | None,
    as_of: date | None,
    page_token: str | None,
    page_size: int,
    listing_build: str | None = None,
) -> tuple[MembersPage, bool]:
    """Read one ordered page and report when any of its gaps are transient."""
    try:
        listing = _listing(
            runtime,
            dcid,
            relation,
            projection=projection,
            as_of=as_of,
        )
    except RelationLacked:
        if not await holds_node(runtime, dcid):
            raise NodeNotHeld(dcid) from None
        raise
    binding = cursor.Binding(
        node=dcid,
        relation=relation,
        projection=projection.value if projection is not None else None,
        as_of=as_of,
        order=listing.order,
        listing=listing_build,
    )
    items, next_cursor = _page(listing, binding, page_token, page_size)
    unread = False
    if listing.graph_labels:
        items, unread = await _graph_labels(runtime.deps, items)
    page = MembersPage(
        ref=dcid,
        relation=relation,
        projection=projection,
        as_of=as_of,
        items=items,
        next_cursor=next_cursor,
        complete=next_cursor is None and listing.whole,
        total=len(listing.rows) if listing.whole else None,
        gaps=[*listing.gaps, *((_LABELS_NOT_READ,) if unread else ())],
        built_from=listing.built_from,
    )
    return page, unread


def membership_roots(policy: MembershipPolicy, kind: MembershipKind) -> list[RootEntry]:
    def count(membership: Membership) -> int:
        members = membership.member_count(DEFAULT_PROJECTION)
        return 0 if isinstance(members, NotRecorded) else members

    return sorted(
        (RootEntry(ref=m.ref, label=m.label, count=count(m)) for m in policy if m.kind == kind),
        key=lambda entry: entry.ref,
    )


def code_roots(index: CodeIndex) -> list[RootEntry]:
    """The indexed code systems and their member counts."""
    return sorted(
        (
            RootEntry(
                ref=declaration.enum_dcid,
                label=declaration.plain_name,
                count=len(index.codes_by_system.get(declaration.code_system, ())),
            )
            for declaration in index.declarations.values()
            if declaration.enum_dcid is not None
        ),
        key=lambda entry: entry.ref,
    )


def members_failure(
    exc: BaseException,
) -> ListRequestInvalid | MembershipUnavailable | DcidTooLong | NodeNotHeld | GraphReadError | None:
    if isinstance(
        exc,
        ListRequestInvalid | MembershipUnavailable | DcidTooLong | NodeNotHeld | GraphReadError,
    ):
        return exc
    return None
