"""Graph lookups for enrichment fields, and party fields from the code index.

A party's kind comes from the code index alone, on the role's axis and for the datasets served, as
it can differ between them.
"""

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
"""All read in one batch, so extra fields cost no extra read."""

PARTY_KIND_FIELD = "party_kind"
"""Unavailable where the datasets read give the party different kinds."""

PARTY_CLASS_FIELD = "party_class"
"""For a total, the one class its whole markers cover or its kind override declares."""

PARTY_WHOLE_FIELD = "party_whole"
"""Empty where the row names no one dataset and year that decides it."""

PARTY_FIELDS: tuple[str, ...] = (PARTY_KIND_FIELD, PARTY_CLASS_FIELD, PARTY_WHOLE_FIELD)
ENRICHMENT_FIELDS: tuple[str, ...] = (*ENRICHMENT_PROPERTIES, PARTY_KIND_FIELD)
_NAME_PROPERTY = "name"
_TYPE_PROPERTY = "typeOf"
_CONTAINER_PROPERTY = "containedInPlace"

PROPERTIES = tuple(ENRICHMENT_PROPERTIES.values())
_FIELDS_BY_PROPERTY = {property_: field for field, property_ in ENRICHMENT_PROPERTIES.items()}

CACHE_CEILING = 50_000
INDIVIDUAL_PROBE_BUDGET = 200
"""Avoids one POST per ref when a large frame has many absent refs."""


class EnrichmentLookup:
    """Resolves refs to their graph fields, with an LRU cache per ref.

    Keys include the release's content key and the graph's generation stamp, as either can change an
    answer. Graph calls run unlocked, and every requested ref is returned even past the cap.
    """

    def __init__(self, graph: GraphReader, *, timer: Callable[[], float] = time.monotonic) -> None:
        self._graph = graph
        self._lock = threading.Lock()
        # `ttu_from_stamp_key` reads the stamp first.
        self._cache: cachetools.TLRUCache[tuple[str, str, str], Mapping[str, str]] = (
            cachetools.TLRUCache(maxsize=CACHE_CEILING, ttu=ttu_from_stamp_key, timer=timer)
        )

    def lookup(
        self, refs: Iterable[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        """Absent refs map to `{}`. Party fields depend on the column's axis, so they are not here."""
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
        return self._hits_and_missing(list(dict.fromkeys(refs)), self._scope())[1]

    def names(self, refs: Iterable[str], *, deadline: float | None = None) -> Mapping[str, str]:
        """Reads `name` alone, as a read of several properties can leave out a name the graph has. A
        reader that stores a label asks here before it takes a node as unnamed.
        """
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
        """Reads `typeOf` alone, for a reader that a type `lookup` left out would mislead."""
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
        """Direct containers only, not cached."""
        requested = list(dict.fromkeys(refs))
        nodes = self._graph.node_arcs_many(
            requested,
            properties=(_CONTAINER_PROPERTY,),
            individual_probe_budget=INDIVIDUAL_PROBE_BUDGET,
            deadline=deadline,
        )
        return {ref: (nodes.get(ref) or {}).get(_CONTAINER_PROPERTY, ()) for ref in requested}

    def _scope(self) -> tuple[str, str]:
        """Read once per lookup, so hits and stores key alike."""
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
_REQUEST_REFUSED_STATUSES = frozenset({400, 413, 422})
"""Statuses with which a server that is up refuses the refs of one read."""


class NamesUnread(Exception):
    """A graph server did not give the names, or the run has given up on it."""


class NamesByServer:
    """An `EnrichmentLookup` for one run that goes on past a server that is down.

    A failed read raises, so no caller takes a bare id for a name. After several failures in a row a
    server is given up on, while the other goes on. A failure that the refs caused does not count.
    """

    def __init__(self, enrichment: EnrichmentLookup, *, read_seconds: float | None = None) -> None:
        self._enrichment = enrichment
        self._read_seconds = read_seconds
        self._failed_in_a_row = dict.fromkeys(NameServer, 0)

    def lookup(
        self, refs: Iterable[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        """Raises:
        NamesUnread: a server the read needs failed or was given up on.
        """
        requested = list(dict.fromkeys(refs))
        unread = self._enrichment.unread(requested)
        return self._read(self._enrichment.lookup, requested, unread=unread, deadline=deadline)

    def names(self, refs: Iterable[str], *, deadline: float | None = None) -> Mapping[str, str]:
        """Reads past the cache.

        Raises:
            NamesUnread: as `lookup` does.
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
    """`None` for a ref that does not need a server. Must match which server `OriginGraphClient`
    asks.
    """
    if arcs_mirrored(ref, catalogue=catalogue):
        return None
    if not is_un_dcid(ref):
        return NameServer.OURS
    return NameServer.UN if catalogue.un_system_enabled else None


def refs_at_fault(exc: BaseException) -> bool:
    """Whether every later read of these refs would fail the same way."""
    repeats = GraphNotAdvancingError | GraphOmittedDcidsError | GraphCapExceededError
    return request_refused(exc) or any(isinstance(link, repeats) for link in _causes(exc))


def request_refused(exc: BaseException) -> bool:
    """The error does not say which ref is at fault."""
    return any(
        isinstance(link, FrontDoorRefused)
        or (isinstance(link, GraphReadError) and link.upstream_status in _REQUEST_REFUSED_STATUSES)
        for link in _causes(exc)
    )


def _causes(exc: BaseException) -> Iterator[BaseException]:
    link: BaseException | None = exc
    while link is not None:
        yield link
        link = link.__cause__


def _node_fields(dcid: str, node: Mapping[str, tuple[str, ...]]) -> dict[str, str]:
    """`type` joins every `typeOf` value, as a place can have several levels at once."""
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
    """A total with a marker for `provenance` that applies in `year`.

    A row lacking what decides it reads as no whole total.
    """
    if provenance is None:
        return False
    return _is_whole(party, party.marker_over(provenance), year=year, provenance=provenance)


def _is_whole(
    party: PartyRow, marker: WholeMarker | None, *, year: int | None, provenance: str
) -> bool:
    return (
        marker is not None
        and party.kind_over(ANY_AXIS, (provenance,)) == "total"
        and _in_window(marker.years, year)
    )


def whole_cell(party: PartyRow, *, year: int | None, provenance: str | None) -> str:
    """`true` or `false`, empty when a party with markers lacks the provenance or year that decides."""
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
    """`None` for an unlisted ref, or a party with no one kind for the row, which readers count as
    unavailable.
    """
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
    """One cell for every row of a party, read for no dataset and year."""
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
    """A `provenance` that is not text reads as no dataset."""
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
"""The frame grammar's `time_period` spellings; only the years are captured."""


def period_year(cell: object) -> int | None:
    """`None` for an interval across years, an empty cell or another spelling."""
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
    """A subject role (`observationAbout`) has no party."""
    return role_key_axis(role) is not None


def read_party_kinds(
    entities: Iterable[tuple[str, str]],
    *,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> dict[tuple[str, str], PartyKind]:
    """Entities with no one kind, unlisted or in a subject role are absent."""
    kinds: dict[tuple[str, str], PartyKind] = {}
    for role, ref in dict.fromkeys(entities):
        if (axis := role_key_axis(role)) is None:
            continue
        kind = party_kind_of(ref, axis=axis, parties=parties, datasets=datasets)
        if kind is not None:
            kinds[role, ref] = kind
    return kinds
