"""Batched graph lookups for materialisation's country-code, label and place-type enrichment
fields, the party fields the code index gives, and `read_party_kinds`, Search's reader of a
party's kind. Every reader takes the kind from the code index alone (`party_kind_of`), on the
axis of the role it reads and for the datasets it serves, since a party can take a different
kind in each (`PartyRow.dataset_kinds`). A frame row's party cells (`party_cell`) are its
party's kind and class on its column's axis in that row's dataset, and whether it is a whole
total for that row's dataset and year (`is_whole_total`). `NamesByServer` reads names for a
maintenance run that goes on past a graph server that is down."""

from __future__ import annotations

import contextvars
import functools
import re
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum

import cachetools

from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphNotAdvancingError,
    GraphOmittedDcidsError,
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.transport import FrontDoorRefused
from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.indexes.code_index.model.types import (
    ANY_AXIS,
    AnyAxis,
    PartyKind,
    PartyRow,
    WholeMarker,
)
from dfo_data_tools.indexes.code_index.views.party_kinds import party_kind_of
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import arcs_mirrored, is_un_dcid
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis

ENRICHMENT_PROPERTIES: Mapping[str, str] = {
    "iso3": "countryAlpha3Code",
    "iso2": "countryAlpha2Code",
    "label": "name",
    "type": "typeOf",
}
"""Enrichment field name to the graph out-arc property that supplies it. Every field comes from
one batched `node_arcs_many` read, so asking for `type` beside `label` costs no extra read."""

PARTY_KIND_FIELD = "party_kind"
"""The party's kind (`party`, `total` or `residual`) the code index declares on the axis of the
column that holds it, for the row's dataset (`party_cell`), read with no graph read. A pivot
reads it over the datasets the frame serves the party from (`pivot_party_cell`). Where the row
or the pivot reads datasets in which the party takes different kinds on that axis the kind is
unavailable, as for a party the index does not list."""

PARTY_CLASS_FIELD = "party_class"
"""The party's class (`official`, `private` or `residual`, `PartyRow.class_of`) in the row's
dataset, for a total the one class its whole markers cover or, with no marker, the class its
kind override declares (`KindOverride.party_class`), empty otherwise. Unavailable where
the kind is (`PARTY_KIND_FIELD`)."""

PARTY_WHOLE_FIELD = "party_whole"
"""`true` on a row whose party is a whole total for the row's dataset and year
(`is_whole_total`), `false` on a row where it is not, and empty where the row names no one
dataset and year that decides it (`whole_cell`)."""

PARTY_FIELDS: tuple[str, ...] = (PARTY_KIND_FIELD, PARTY_CLASS_FIELD, PARTY_WHOLE_FIELD)
"""The fields the code index's party rows fill with no graph read (`party_cell`). Each
qualifies a party role only, and a frame carries one only when a token asks for it."""

ENRICHMENT_FIELDS: tuple[str, ...] = (*ENRICHMENT_PROPERTIES, PARTY_KIND_FIELD)
"""Every field an output profile counts coverage of: the graph fields `EnrichmentLookup.lookup`
returns, and `party_kind`, which the code index fills per column (`party_cell`)."""

_NAME_PROPERTY = "name"
_TYPE_PROPERTY = "typeOf"
_CONTAINER_PROPERTY = "containedInPlace"

PROPERTIES = tuple(ENRICHMENT_PROPERTIES.values())
_FIELDS_BY_PROPERTY = {property_: field for field, property_ in ENRICHMENT_PROPERTIES.items()}

CACHE_CEILING = 50_000
"""Maximum cached refs. Bounds cache growth across the process lifetime."""

INDIVIDUAL_PROBE_BUDGET = 200
"""Caps individual suspect probes in `node_arcs_many` at 200. Large frames can contain many
absent refs. The cap avoids one POST per ref while ordinary refs resolve in the batch and
its group retry."""


class EnrichmentLookup:
    """Resolves refs to their available graph fields: `iso3`, `iso2`, `label` and `type`. The
    fields are cached per ref in an LRU capped at `CACHE_CEILING`, and lookups promote refs to
    most-recently used. An entry also keys on the bound release's content key
    (`served_content_key`), as the release answers a DFO variable's `name` and `typeOf`, and on
    the graph's generation stamp (`GraphReader.generation_stamp`), as the mixer answers a
    place's codes, name and types, and a release serving the same views can follow a DC
    serving revision that changed them. An entry expires with its stamp's lifetime
    (`dfo_data_tools.platform.generation.stamp.ttu_from_stamp_key`), the shorter unknown lifetime for one stored while
    the provider's token was unknown, as every generation-keyed cache keeps it.

    The lock guards cache access only. Graph calls run unlocked, so concurrent misses may
    duplicate requests. Results use each call's hits and fetches, even if another call
    evicts them. A lookup returns every requested ref, even when the request exceeds the cap."""

    def __init__(self, graph: GraphReader, *, timer: Callable[[], float] = time.monotonic) -> None:
        self._graph = graph
        self._lock = threading.Lock()
        # Keyed `(stamp key, content key, ref)`: `ttu_from_stamp_key` reads the stamp first.
        self._cache: cachetools.TLRUCache[tuple[str, str, str], Mapping[str, str]] = (
            cachetools.TLRUCache(maxsize=CACHE_CEILING, ttu=ttu_from_stamp_key, timer=timer)
        )

    def lookup(
        self, refs: Iterable[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        """Returns unique refs in input order, mapping available graph fields to values. Absent
        refs map to `{}`. The party fields depend on the axis of the column that has a ref, so
        readers take them from `party_cell` per column. Cached refs avoid graph calls. New refs
        are fetched in one unlocked batch, bounded by the absolute monotonic `deadline` when
        given."""
        requested = list(dict.fromkeys(refs))
        if not requested:
            return {}
        scope = self._scope()
        hits, missing = self._hits_and_missing(requested, scope)
        if missing:
            fetched = self._graph.node_arcs_many(
                missing,
                properties=PROPERTIES,
                individual_probe_budget=INDIVIDUAL_PROBE_BUDGET,
                deadline=deadline,
            )
            resolved = {
                ref: {} if (node := fetched.get(ref)) is None else _node_fields(ref, node)
                for ref in missing
            }
            self._store(resolved, scope)
            hits.update(resolved)
        return {ref: hits[ref] for ref in requested}

    def unread(self, refs: Iterable[str]) -> list[str]:
        """The distinct `refs` that the cache lacks, which `lookup` would ask the graph for."""
        return self._hits_and_missing(list(dict.fromkeys(refs)), self._scope())[1]

    def names(self, refs: Iterable[str], *, deadline: float | None = None) -> Mapping[str, str]:
        """The `label` of each of `refs` the graph names, from a read of `name` alone, apart
        from the cache `lookup` fills. A graph read of several properties can leave out a name
        it holds, so a reader that stores a label asks here before it takes a node as unnamed."""
        requested = list(dict.fromkeys(refs))
        if not requested:
            return {}
        fetched = self._graph.node_arcs_many(
            requested,
            properties=(_NAME_PROPERTY,),
            individual_probe_budget=INDIVIDUAL_PROBE_BUDGET,
            deadline=deadline,
        )
        return {
            ref: label
            for ref in requested
            if (node := fetched.get(ref)) is not None
            and (label := label_or_self_name(node.get(_NAME_PROPERTY, ()), ref))
        }

    def types(self, refs: Iterable[str], *, deadline: float | None = None) -> Mapping[str, str]:
        """The `type` of each of `refs` the graph has types for, from a read of `typeOf` alone,
        apart from the cache `lookup` fills, for a reader that a type `lookup` left out would
        mislead (`names`)."""
        requested = list(dict.fromkeys(refs))
        if not requested:
            return {}
        fetched = self._graph.node_arcs_many(
            requested,
            properties=(_TYPE_PROPERTY,),
            individual_probe_budget=INDIVIDUAL_PROBE_BUDGET,
            deadline=deadline,
        )
        return {
            ref: found
            for ref in requested
            if (found := _node_fields(ref, fetched.get(ref) or {}).get("type"))
        }

    def containers(
        self, refs: Iterable[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        """The places each of `refs` is directly inside by the graph's `containedInPlace` arcs,
        none for a ref the graph lacks. Read in one batch and not cached."""
        requested = list(dict.fromkeys(refs))
        nodes = self._graph.node_arcs_many(
            requested,
            properties=(_CONTAINER_PROPERTY,),
            individual_probe_budget=INDIVIDUAL_PROBE_BUDGET,
            deadline=deadline,
        )
        return {ref: (nodes.get(ref) or {}).get(_CONTAINER_PROPERTY, ()) for ref in requested}

    def _scope(self) -> tuple[str, str]:
        """The graph's generation stamp key and the bound release's content key, read once per
        lookup so its hits and its stores key alike."""
        return self._graph.generation_stamp().key, served_content_key()

    def _hits_and_missing(
        self, requested: list[str], scope: tuple[str, str]
    ) -> tuple[dict[str, Mapping[str, str]], list[str]]:
        with self._lock:
            hits: dict[str, Mapping[str, str]] = {}
            missing: list[str] = []
            for ref in requested:
                fields = self._cache.get((*scope, ref))
                if fields is None:
                    missing.append(ref)
                else:
                    hits[ref] = fields
            return hits, missing

    def _store(self, resolved: Mapping[str, Mapping[str, str]], scope: tuple[str, str]) -> None:
        with self._lock:
            for ref, fields in resolved.items():
                self._cache[*scope, ref] = fields


class NameServer(StrEnum):
    """A graph server that names nodes."""

    OURS = "our graph"
    UN = "the UN graph"


FAILED_READS_BEFORE_GIVING_UP = 3
"""The reads of one server that fail in a row before `NamesByServer` gives up on it."""

_REQUEST_REFUSED_STATUSES = frozenset({400, 413, 422})
"""Statuses with which a server that is up refuses the refs of one read."""


class NamesUnread(Exception):
    """A graph server did not give the names of a read, or the run has given up on it."""


class NamesByServer:
    """An `EnrichmentLookup` for the length of one run, which goes on past a server that is down.
    A failed read raises `NamesUnread`, so no caller takes a bare id for a name.

    The refs of our graph and those of the UN's are read apart and at the same time, under one
    deadline: the caller's, or `read_seconds` from the start of the read. After
    `FAILED_READS_BEFORE_GIVING_UP` failed reads of one server in a row, each later read that
    needs it raises at once, and a read that needs the other goes on. A server that answers a
    read sets its count back to zero. A failure that belongs to the refs of the read
    (`refs_at_fault`) leaves the count as it is, so a few nodes the server cannot give do not
    stop the run.

    A ref needs no server when the lookup's cache has it, when the catalogue's tables answer it,
    and when it is the UN's and the catalogue has the UN off (`_server_of`)."""

    def __init__(self, enrichment: EnrichmentLookup, *, read_seconds: float | None = None) -> None:
        self._enrichment = enrichment
        self._read_seconds = read_seconds
        self._failed_in_a_row = dict.fromkeys(NameServer, 0)

    def lookup(
        self, refs: Iterable[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        """`EnrichmentLookup.lookup`.

        Raises:
            NamesUnread: a server the read needs failed, or the run has given up on it.
        """
        requested = list(dict.fromkeys(refs))
        unread = self._enrichment.unread(requested)
        return self._read(self._enrichment.lookup, requested, unread=unread, deadline=deadline)

    def names(self, refs: Iterable[str], *, deadline: float | None = None) -> Mapping[str, str]:
        """`EnrichmentLookup.names`, which reads past the cache.

        Raises:
            NamesUnread: as `lookup` raises it.
        """
        requested = list(dict.fromkeys(refs))
        return self._read(self._enrichment.names, requested, unread=requested, deadline=deadline)

    def _read[V](
        self,
        read: Callable[..., Mapping[str, V]],
        requested: list[str],
        *,
        unread: list[str],
        deadline: float | None,
    ) -> Mapping[str, V]:
        """`read` of `requested`, of which the cache lacks `unread`, each server's refs apart."""
        parts: dict[NameServer, list[str]] = {}
        catalogue = current_catalogue()
        for ref in unread:
            if (server := _server_of(ref, catalogue)) is not None:
                parts.setdefault(server, []).append(ref)
        for server in parts:
            if self._failed_in_a_row[server] >= FAILED_READS_BEFORE_GIVING_UP:
                raise NamesUnread(
                    f"{server} is not asked again in this run, after "
                    f"{FAILED_READS_BEFORE_GIVING_UP} failed reads in a row"
                )
        if deadline is None and self._read_seconds is not None:
            deadline = time.monotonic() + self._read_seconds
        live = {ref for part in parts.values() for ref in part}
        held = [ref for ref in requested if ref not in live]
        with ThreadPoolExecutor(len(NameServer), thread_name_prefix="names") as pool:
            # The reads take the bound catalogue and release from a copy of this context.
            futures = [
                pool.submit(
                    contextvars.copy_context().run, self._read_part, read, part, server, deadline
                )
                for server, part in parts.items()
            ]
            answers = self._read_part(read, held, None, deadline)
        for future in futures:
            answers |= future.result()
        return {ref: answers[ref] for ref in requested if ref in answers}

    def _read_part[V](
        self,
        read: Callable[..., Mapping[str, V]],
        refs: list[str],
        server: NameServer | None,
        deadline: float | None,
    ) -> dict[str, V]:
        """`read` of `refs`, all of `server` or, with none, held without one, and its outcome
        counted for `server`."""
        try:
            answer = read(refs, deadline=deadline)
        except (GraphReadError, GraphCapExceededError) as exc:
            if server is not None and not refs_at_fault(exc):
                self._failed_in_a_row[server] += 1
            raise NamesUnread(
                f"{server or 'the graph'} did not answer: {type(exc).__name__}"
            ) from exc
        if server is not None:
            self._failed_in_a_row[server] = 0
        return dict(answer)


def _server_of(ref: str, catalogue: Catalogue) -> NameServer | None:
    """The server `OriginGraphClient` asks for the arcs of `ref`. `None` for a ref that the tables
    of `catalogue` answer, and for one of the UN's when `catalogue` has the UN off."""
    if arcs_mirrored(ref, catalogue=catalogue):
        return None
    if not is_un_dcid(ref):
        return NameServer.OURS
    return NameServer.UN if catalogue.un_system_enabled else None


def refs_at_fault(exc: BaseException) -> bool:
    """Whether the failed read `exc` got an answer that every later read of its refs repeats: a
    node the graph omits, a read that does not advance or passes the byte cap, or a refusal of the
    request (`request_refused`)."""
    repeats = GraphNotAdvancingError | GraphOmittedDcidsError | GraphCapExceededError
    return request_refused(exc) or any(isinstance(link, repeats) for link in _causes(exc))


def request_refused(exc: BaseException) -> bool:
    """Whether the server or its front door refused the request of the failed read `exc` for the
    refs it names: a dcid the front door refuses, or a status in `_REQUEST_REFUSED_STATUSES`. The
    error does not say which ref is at fault."""
    return any(
        isinstance(link, FrontDoorRefused)
        or (isinstance(link, GraphReadError) and link.upstream_status in _REQUEST_REFUSED_STATUSES)
        for link in _causes(exc)
    )


def _causes(exc: BaseException) -> Iterator[BaseException]:
    """`exc` and each error it was raised from."""
    link: BaseException | None = exc
    while link is not None:
        yield link
        link = link.__cause__


def _node_fields(dcid: str, node: Mapping[str, tuple[str, ...]]) -> dict[str, str]:
    """Each graph field's first value, except `label` and `type`. `label` is the node's
    `label_or_self_name`. `type` is every `typeOf` value of the place, sorted and comma-joined
    (`AdministrativeArea1,Country,EurostatNUTS2`), since a place can have several levels at
    once."""
    fields: dict[str, str] = {}
    for property_, field in _FIELDS_BY_PROPERTY.items():
        values = node.get(property_, ())
        if property_ == _NAME_PROPERTY:
            value = label_or_self_name(values, dcid)
        elif property_ == _TYPE_PROPERTY:
            value = ",".join(sorted(values))
        else:
            value = values[0] if values else None
        if value:
            fields[field] = value
    return fields


def is_whole_total(party: PartyRow, *, year: int | None, provenance: str | None) -> bool:
    """Whether `party` is a whole total on a row of `provenance` in `year`: a `total` there
    (`PartyRow.kind_over`) with a marker for `provenance` (`PartyRow.marker_over`, which reads
    a composite of one table through that table) that applies in `year`. A marker applies in
    every year when its `years` is `None`, and otherwise only in a `year` inside that window. A
    row with no `provenance`, or no `year` where a window is set, reads as no whole total, the
    reading used in every dataset and year."""
    if provenance is None:
        return False
    return _is_whole(party, party.marker_over(provenance), year=year, provenance=provenance)


def _is_whole(
    party: PartyRow, marker: WholeMarker | None, *, year: int | None, provenance: str
) -> bool:
    """Whether `marker`, the marker of `party` on rows of `provenance`, makes it a whole total
    there in `year`."""
    return (
        marker is not None
        and party.kind_over(ANY_AXIS, (provenance,)) == "total"
        and _in_window(marker.years, year)
    )


def whole_cell(party: PartyRow, *, year: int | None, provenance: str | None) -> str:
    """The `party_whole` cell of `party` on a row of `provenance` in `year`: `true` when it is a
    whole total there (`is_whole_total`) and `false` when it is not. Empty when the row lacks
    what decides it: a party with whole markers on a row with no `provenance`, or on one with
    no `year` where the marker for `provenance` (`PartyRow.marker_over`) sets a window. A
    pivot's year-free cell, a period across years and a table without the column all read so.
    A party with no marker reads `false` in every dataset and year."""
    if provenance is None:
        return "" if party.whole else "false"
    marker = party.marker_over(provenance)
    if marker is not None and marker.years is not None and year is None:
        return ""
    return "true" if _is_whole(party, marker, year=year, provenance=provenance) else "false"


def party_cell(
    field: str,
    ref: str,
    *,
    axis: RoleAxis | AnyAxis,
    parties: Mapping[str, PartyRow],
    year: int | None = None,
    provenance: str | None = None,
) -> str | None:
    """The `<role>_<field>` cell of the party `ref`, for `field` one of `PARTY_FIELDS`, on a
    row of `provenance` in `year`, for a role on `axis` (`ANY_AXIS` for a reader of no role):
    its kind there (`party_kind_of`), its class there (`PartyRow.class_of`, empty when it has
    none), or whether it is a whole total there (`whole_cell`). With no `provenance` the kind
    and class are those of every dataset that publishes it on `axis`. `None` for a ref the rows
    do not list, and for the kind and class of a party that does not take any one kind for the row
    (`PartyRow.kind_over`), so a reader counts the cell unavailable."""
    return _party_cell(
        field,
        parties.get(ref),
        axis=axis,
        datasets=() if provenance is None else (provenance,),
        year=year,
        provenance=provenance,
    )


def pivot_party_cell(
    field: str,
    ref: object,
    *,
    role: str,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> str | None:
    """The `<role>_<field>` cell a pivot writes for the party `ref`, one cell for every row
    that contain it in the `role` column: its kind and class on the role's axis over `datasets`,
    the datasets the frame serves it from (`PartyRow.kind_over`, the one kind they agree on),
    and its `party_whole` read for no dataset and year (`whole_cell`). `None` for a `ref`
    that is not text, a role on no flow axis, and wherever `party_cell` gives none."""
    if not isinstance(ref, str) or (axis := role_key_axis(role)) is None:
        return None
    return _party_cell(
        field, parties.get(ref), axis=axis, datasets=datasets, year=None, provenance=None
    )


def _party_cell(
    field: str,
    party: PartyRow | None,
    *,
    axis: RoleAxis | AnyAxis,
    datasets: Collection[str],
    year: int | None,
    provenance: str | None,
) -> str | None:
    """`party`'s `field` cell, its kind and class read over `datasets` and its `party_whole`
    for `provenance` in `year`."""
    if party is None:
        return None
    if field in (PARTY_KIND_FIELD, PARTY_CLASS_FIELD):
        kind = party.kind_over(axis, datasets)
        if kind is None:
            return None
        if field == PARTY_KIND_FIELD:
            return kind
        return party.class_of(kind) or ""
    if field == PARTY_WHOLE_FIELD:
        return whole_cell(party, year=year, provenance=provenance)
    raise ValueError(f"{field!r} is not a party field; expected one of {PARTY_FIELDS!r}")


def row_party_cell(
    field: str,
    ref: object,
    *,
    role: str,
    parties: Mapping[str, PartyRow],
    period: object,
    provenance: object,
) -> str | None:
    """The `<role>_<field>` cell of a frame row whose `role` cell is `ref`, `time_period` cell
    `period` and `provenance` cell `provenance` (`None` for a table without that column): the
    `party_cell` on the role's axis (`role_key_axis`) for the year of `period` (`period_year`)
    and that dataset. `None` for a `ref` that is not text and for a role on no flow axis. A
    `provenance` that is not text reads as no dataset."""
    if not isinstance(ref, str) or (axis := role_key_axis(role)) is None:
        return None
    return party_cell(
        field,
        ref,
        axis=axis,
        parties=parties,
        year=period_year(period),
        provenance=provenance if isinstance(provenance, str) else None,
    )


_POINT = r"(\d{4})(?:-\d{2}(?:-\d{2})?)?"
_PERIOD = re.compile(rf"{_POINT}(?:/{_POINT})?")
"""A `time_period` cell as the frame grammar spells it: `YYYY`, `YYYY-MM` or `YYYY-MM-DD`, or two
such points joined by `/`. The years are captured; this module reads no more of the grammar."""


def period_year(cell: object) -> int | None:
    """The one year a row's `time_period` cell lies in, for `party_cell`: the year of a point
    (`2021`, `2021-06`, `2021-06-30`) or of an interval inside one year. `None` for an interval
    across years, an empty cell and any other spelling, so such a row reads as no whole total,
    the reading used in every year. An integer cell (a year already written as a number)
    is its year."""
    if isinstance(cell, int) and not isinstance(cell, bool):
        return cell
    return _text_year(cell) if isinstance(cell, str) else None


@functools.cache
def _text_year(text: str) -> int | None:
    if (match := _PERIOD.fullmatch(text)) is None:
        return None
    start, end = match.groups()
    return int(start) if end is None or end == start else None


def _in_window(years: tuple[int, int] | None, year: int | None) -> bool:
    if years is None:
        return True
    first, last = years
    return year is not None and first <= year <= last


def is_party_role(role: str) -> bool:
    """Whether an entity in `role` is a party of a flow: a role on a flow axis (`origin`,
    `destination`, or a graph role placed on one, `dfo_data_tools.platform.vocabulary.roles.role_key_axis`). A subject
    role (`observationAbout`) has no party."""
    return role_key_axis(role) is not None


def read_party_kinds(
    entities: Iterable[tuple[str, str]],
    *,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> dict[tuple[str, str], PartyKind]:
    """The kind of each `(role, ref)` entity whose role is a party role (`is_party_role`) in
    `datasets`, the provenances the reader serves, keyed by the pair: `party_kind_of` on the
    role's axis over the code index's `parties` rows. An entity the rows do not list, one that
    does not take any one kind on that axis in `datasets`, or one in a subject role, is absent."""
    kinds: dict[tuple[str, str], PartyKind] = {}
    for role, ref in dict.fromkeys(entities):
        if (axis := role_key_axis(role)) is None:
            continue
        kind = party_kind_of(ref, axis=axis, parties=parties, datasets=datasets)
        if kind is not None:
            kinds[role, ref] = kind
    return kinds
