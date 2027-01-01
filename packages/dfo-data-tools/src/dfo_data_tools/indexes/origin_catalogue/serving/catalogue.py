"""The origin catalogue in memory: `CatalogueSnapshot` answers every admission question from one
build's tables with no graph read.

Admission works on provenance ids, but the registry may also exclude single series of an admitted
base provenance, which `Catalogue.admit_series` does not see. A figure is therefore admitted by
`admitted_provenances`, which takes the variable too.

Where DFO and base facets are both present, both are admitted and `dfo_precedence` elects one origin
for the whole request.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Final, Protocol
from urllib.parse import urlsplit

from dfo_data_tools.indexes.binding.release import current_release, served_origin
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import (
    EMPTY_ARC_TABLES,
    EMPTY_WALK_PAGES,
    ArcTables,
    WalkPage,
    WalkPages,
)
from dfo_data_tools.indexes.origin_catalogue.tables.families import (
    EMPTY_FAMILY_TABLES,
    FamilyKey,
    FamilySummary,
    FamilyTables,
    ReleaseFamilies,
)
from dfo_data_tools.indexes.origin_catalogue.tables.frozen_arcs import ArcAnswers, FrozenArcs
from dfo_data_tools.indexes.origin_catalogue.tables.origins import (
    BASE,
    DFO,
    UN_ID_PREFIX,
    UN_SYSTEM,
    DataCommons,
)
from dfo_data_tools.indexes.origin_catalogue.tables.registry import base_series_exclusions
from dfo_data_tools.indexes.origin_catalogue.tables.schema import CatalogueManifest, ScanLevel
from dfo_data_tools.indexes.origin_catalogue.tables.topic_walk import TOPIC_EXPAND_MAX_MEMBERS
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import (
    EMPTY_UN_MIRROR,
    UnArc,
    UnMirror,
    UnVariable,
)
from dfo_data_tools.platform.publication.jobs import Ingestion

if TYPE_CHECKING:
    from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import UnitHold

logger = logging.getLogger(__name__)

STALE_AFTER: Final[timedelta] = timedelta(days=14)


@dataclass(frozen=True, slots=True)
class SourceRef:
    """A provenance's source: the `dc/s/*` node its `source` arc names on
    base Data Commons, the agency provenance itself on the UN deployment."""

    ref: str
    label: str


@dataclass(frozen=True, slots=True)
class DatasetRef:
    """The `dc/d/*` Dataset a provenance's `isPartOf` arc names."""

    ref: str
    label: str


@dataclass(frozen=True, slots=True)
class Licence:
    """A provenance's licence. Each field is `None` where the provenance states none or more than
    one.
    """

    type: str | None = None
    label: str | None = None
    url: str | None = None


@dataclass(frozen=True, slots=True)
class ProvenanceRow:
    """One admitted provenance. `segment` is set on UN rows only, and `dataset` never is on them."""

    id: str
    data_commons: DataCommons
    source: SourceRef
    name: str
    url: str
    segment: str | None = None
    dataset: DatasetRef | None = None
    licence: Licence = Licence()


def entry_ref(row: ProvenanceRow) -> str:
    """The source-index entry `row` belongs to: its parent Dataset, else the provenance itself."""
    return row.dataset.ref if row.dataset is not None else row.id


@dataclass(frozen=True, slots=True)
class CardFacts:
    """Facts of a source-index entry. `update_cadence` is a raw ISO 8601 duration token."""

    description: str | None = None
    license_type: str | None = None
    update_cadence: str | None = None
    years_covered: str | None = None
    source_url: str | None = None


@dataclass(frozen=True, slots=True)
class SourceDocumentation:
    """The facts of a source-index entry's documentation beyond its
    `CardFacts`, each `None` when the graph gives none
    (`dfo_data_tools.indexes.origin_catalogue.serving.card_facts.source_documentation_of`).

    `provenances` are the Provenances the documentation covers: the rows
    typed `Provenance` that name the entry's Dataset in `isPartOf`, the
    orphan itself when it is typed `Provenance`, else none. `publisher` is
    the `name` of the Dataset's `isPartOf` Source, or of an orphan's `source`.
    `source_data_url` (`sourceDataUrl`), `citation` (`licenseAttribution`)
    and `license_url` (`license`) are the value every child agrees on.
    `last_update` is the latest child `lastDataRefreshDate` and
    `next_expected_update` the earliest `nextDataRefreshDate`.
    `partial_periods` maps each child that states a `partialObservationDate`
    to it: the period (`2025`) for which the child's import has only part
    of the source's data, as the pipeline marks it. A child the pipeline does
    not mark is left out. `citations` maps each child that states one
    `licenseAttribution` to it, for children that do not agree on `citation`.
    `documents` maps each of the four document
    properties that every child states alike to its distinct stored values,
    MCF-escaped Markdown."""

    provenances: tuple[str, ...] = ()
    publisher: str | None = None
    source_data_url: str | None = None
    citation: str | None = None
    license_url: str | None = None
    last_update: str | None = None
    next_expected_update: str | None = None
    documents: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    partial_periods: Mapping[str, str] = field(default_factory=dict)
    citations: Mapping[str, str] = field(default_factory=dict)


class Undocumented(LookupError):
    """The catalogue cannot say whether a provenance's import marks a partial period."""

    def __init__(self, provenance: str) -> None:
        self.provenance = provenance
        super().__init__(f"the origin catalogue documents no provenance {provenance!r}")


def partial_period_of(catalogue: Catalogue, provenance: str) -> str | None:
    """The period `provenance`'s import has only part of, `None` when none is marked.

    Raises:
        Undocumented: no row or entry documentation covers `provenance`, so the answer is unknown.
    """
    row = catalogue.provenance(provenance)
    documentation = None if row is None else catalogue.source_documentation(entry_ref(row))
    if documentation is None or provenance not in documentation.provenances:
        raise Undocumented(provenance)
    return documentation.partial_periods.get(provenance)


@dataclass(frozen=True, slots=True)
class BaseVariable:
    """A variable with admitted base data. Bit `i` of `places` is set for scan place `i`, but which
    provenance has which place is not kept.
    """

    provenances: tuple[str, ...]
    places: int


@dataclass(frozen=True, slots=True)
class SeriesAdmission:
    admitted: tuple[str, ...]
    withheld: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TopicLeaves:
    """A topic's leaves by how they stand. `with_successor` counts those `superseded` leaves that a
    UN variable stands for.
    """

    base: int
    dfo_only: int
    superseded: int
    with_successor: int

    @property
    def admitted_before_supersession(self) -> bool:
        return 0 < self.base + self.dfo_only + self.superseded <= TOPIC_EXPAND_MAX_MEMBERS


class CatalogueTableError(ValueError):
    """The tables break an invariant the admission rules rely on."""


@dataclass(frozen=True, slots=True)
class BaseTables:
    """The tables the catalogue job enumerates from base Data Commons, as in `CatalogueTables`."""

    base_variables: Mapping[str, BaseVariable]
    provenance_places: Mapping[str, int]
    withheld_variables: frozenset[str]
    topics: Mapping[str, tuple[str, ...]]
    scan_places: tuple[str, ...]
    scan_levels: Mapping[str, tuple[ScanLevel, ...]]


@dataclass(frozen=True, slots=True)
class CatalogueTables:
    """One build's tables. Construction raises `CatalogueTableError` when they disagree.

    Bit `i` of `provenance_places` is set when one of the provenance's variables has data at
    `scan_places[i]`. `withheld_variables` have data at a scan place only under provenances that are
    neither admitted base ones nor DFO's. `superseded` maps a withheld variable to its UN successor,
    or `None`.

    Topic admission counts every superseded leaf against `TOPIC_EXPAND_MAX_MEMBERS` as the base leaf
    it was, so supersession admits no topic the bound refused before.
    """

    provenances: Mapping[str, ProvenanceRow]
    dfo_variables: frozenset[str]
    base_variables: Mapping[str, BaseVariable]
    provenance_places: Mapping[str, int]
    withheld_variables: frozenset[str]
    topics: Mapping[str, tuple[str, ...]]
    scan_places: tuple[str, ...]
    scan_levels: Mapping[str, tuple[ScanLevel, ...]]
    dataset_facts: Mapping[str, CardFacts]
    source_documentation: Mapping[str, SourceDocumentation]
    un_blocked_places: frozenset[str] = frozenset()
    """Places the UN front door refuses in an observation GET, so UN reads answer them empty."""
    superseded: Mapping[str, str | None] = field(default_factory=dict)
    topic_leaves: Mapping[str, TopicLeaves] = field(init=False)
    dfo_provenances: frozenset[str] = field(init=False)
    un_segments: frozenset[str] = field(init=False)
    mixer_domains: tuple[str, ...] = field(init=False)
    scan_place_set: frozenset[str] = field(init=False)
    variables_by_provenance: Mapping[str, tuple[str, ...]] = field(init=False)

    def __post_init__(self) -> None:
        for provenance_id, row in self.provenances.items():
            if row.id != provenance_id:
                raise CatalogueTableError(
                    f"provenance row {row.id!r} is keyed as {provenance_id!r}"
                )
            if (row.data_commons == UN_SYSTEM) != (row.segment is not None):
                raise CatalogueTableError(
                    f"provenance {provenance_id!r} ({row.data_commons.id}) has segment "
                    f"{row.segment!r}; UN rows carry a segment and no others do"
                )
        entry_refs = {entry_ref(row) for row in self.provenances.values()}
        for table, keyed in (
            ("dataset facts", self.dataset_facts),
            ("source documentation", self.source_documentation),
        ):
            if entry_refs != keyed.keys():
                missing = sorted(entry_refs - keyed.keys())
                extra = sorted(keyed.keys() - entry_refs)
                raise CatalogueTableError(
                    f"{table} miss {len(missing)} entry ref(s), e.g. {missing[:3]!r}, and "
                    f"hold {len(extra)} unknown one(s), e.g. {extra[:3]!r}"
                )
        base_ids = {pid for pid, row in self.provenances.items() if row.data_commons == BASE}
        limit = 1 << len(self.scan_places)
        held_by: dict[str, int] = {}
        listed: dict[str, set[str]] = {}
        for variable, entry in self.base_variables.items():
            unknown = [pid for pid in entry.provenances if pid not in base_ids]
            if unknown or not entry.provenances:
                raise CatalogueTableError(
                    f"base variable {variable!r} names {list(entry.provenances)!r}; each must be "
                    "a base provenance row and there must be at least one"
                )
            if not 0 <= entry.places < limit:
                raise CatalogueTableError(
                    f"base variable {variable!r} has place bits past the "
                    f"{len(self.scan_places)} scan places"
                )
            covered = 0
            for pid in entry.provenances:
                covered |= self.provenance_places.get(pid, 0)
                held_by[pid] = held_by.get(pid, 0) | entry.places
                listed.setdefault(pid, set()).add(variable)
            if entry.places & ~covered:
                raise CatalogueTableError(
                    f"base variable {variable!r} has places none of its provenances "
                    f"{list(entry.provenances)!r} has"
                )
        for pid, places in self.provenance_places.items():
            if places & ~held_by.get(pid, 0) or not places:
                raise CatalogueTableError(
                    f"provenance {pid!r} has places no base variable naming it has, or none"
                )
        both = sorted(self.withheld_variables.intersection(self.base_variables))
        if both:
            raise CatalogueTableError(
                f"{len(both)} variable(s) are both admitted and withheld, e.g. {both[:3]!r}"
            )
        for topic, leaves in self.topics.items():
            if topic.startswith(UN_ID_PREFIX) or not leaves:
                raise CatalogueTableError(
                    f"topic {topic!r} has leaves {list(leaves)!r}; the topic table holds "
                    "our mixer's topics, each with at least one leaf"
                )
        for variable, successor in self.superseded.items():
            if (
                variable not in self.withheld_variables
                or variable in self.dfo_variables
                or not (successor is None or successor.startswith(UN_ID_PREFIX))
            ):
                raise CatalogueTableError(
                    f"{variable!r} is superseded with successor {successor!r}; a superseded "
                    "variable is withheld and not DFO's, and its successor is a UN variable"
                )
        object.__setattr__(self, "topic_leaves", self._count_topic_leaves())
        object.__setattr__(
            self,
            "dfo_provenances",
            frozenset(pid for pid, row in self.provenances.items() if row.data_commons == DFO),
        )
        object.__setattr__(
            self,
            "un_segments",
            frozenset(row.segment for row in self.provenances.values() if row.segment is not None),
        )
        hostnames = (
            urlsplit(row.url).hostname
            for row in self.provenances.values()
            if row.data_commons != UN_SYSTEM
        )
        object.__setattr__(
            self, "mixer_domains", tuple(sorted({host for host in hostnames if host}))
        )
        object.__setattr__(self, "scan_place_set", frozenset(self.scan_places))
        object.__setattr__(
            self,
            "variables_by_provenance",
            {pid: tuple(sorted(variables)) for pid, variables in listed.items()},
        )

    def _count_topic_leaves(self) -> dict[str, TopicLeaves]:
        counts: dict[str, TopicLeaves] = {}
        for topic, leaves in self.topics.items():
            base = dfo_only = superseded = with_successor = 0
            for leaf in leaves:
                if leaf in self.base_variables or not (
                    leaf in self.dfo_variables or leaf in self.withheld_variables
                ):
                    base += 1
                elif leaf in self.dfo_variables:
                    dfo_only += 1
                elif leaf in self.superseded:
                    superseded += 1
                    with_successor += self.superseded[leaf] is not None
            counts[topic] = TopicLeaves(
                base=base, dfo_only=dfo_only, superseded=superseded, with_successor=with_successor
            )
        return counts

    def admit_topic(self, topic: str, *, successors: bool) -> DataCommons | None:
        """The origin admitting `topic`, or `None`. A leaf with a successor counts only when
        `successors`.
        """
        leaves = self.topic_leaves.get(topic)
        if leaves is None or not leaves.admitted_before_supersession:
            return None
        if leaves.base + leaves.dfo_only + (leaves.with_successor if successors else 0) == 0:
            return None
        return BASE if leaves.base else DFO if leaves.dfo_only else UN_SYSTEM


@dataclass(frozen=True, slots=True)
class UnTables:
    mirror: UnMirror = EMPTY_UN_MIRROR
    series_members: Mapping[str, tuple[str, ...]] = field(init=False)
    nodes: Mapping[str, UnArc] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "series_members", self.mirror.series_members())
        nodes: dict[str, UnArc] = {}
        # Variables share arc rows.
        seen: set[int] = set()
        for variable in self.mirror.variables.values():
            for arc in variable.arcs:
                if id(arc) in seen:
                    continue
                seen.add(id(arc))
                if arc.dcid is not None:
                    nodes.setdefault(arc.dcid, arc)
        object.__setattr__(self, "nodes", nodes)

    def is_candidate(self, dcid: str) -> bool:
        return dcid in self.mirror.variables or dcid in self.mirror.topics

    def superseded_by(self, variable: str) -> str | None:
        series = self.mirror.excluded_variables.get(variable)
        return None if series is None else self.mirror.exclusions[series]


EMPTY_UN_TABLES: Final = UnTables()


class Catalogue(Protocol):
    @property
    def build_id(self) -> str: ...

    @property
    def built_at(self) -> datetime: ...

    @property
    def ingestion(self) -> Ingestion | None:
        """`None` for a build made outside the job."""
        ...

    @property
    def un_system_enabled(self) -> bool: ...

    @property
    def mixer_domains(self) -> tuple[str, ...] | None:
        """`None` means send no `filter.domains`."""
        ...

    @property
    def un_blocked_places(self) -> frozenset[str]: ...

    def is_stale(self, *, now: datetime | None = None) -> bool: ...

    def is_scan_place(self, place: str) -> bool: ...

    def source_documentation(self, ref: str) -> SourceDocumentation | None: ...

    def provenance(self, provenance_id: str) -> ProvenanceRow | None: ...

    def provenance_rows(self) -> tuple[ProvenanceRow, ...]: ...

    def dataset_facts(self, ref: str) -> CardFacts | None: ...

    @property
    def scope(self) -> frozenset[str] | None:
        """The provenances a request allows, or `None` for all. Only `admit_series` honours it."""
        ...

    def scoped(self, allowed: frozenset[str]) -> Catalogue:
        """A copy whose scope is narrowed: it intersects with any scope already set."""
        ...

    def unscoped(self) -> Catalogue:
        """This catalogue with neither scope nor unit filter."""
        ...

    @property
    def unit_hold(self) -> UnitHold | None: ...

    def holding_unit(self, hold: UnitHold | None) -> Catalogue: ...

    def is_admitted(self, provenance_id: str) -> bool:
        """Provenance only. A figure needs `admitted_provenances`, which knows excluded series."""
        ...

    def admits_in_scope(self, provenance_id: str) -> bool:
        """Enough to decide a figure only for DFO provenances, which have no excluded series."""
        ...

    def admit_series(self, provenance_ids: Iterable[str]) -> SeriesAdmission:
        """Which provenances in scope are admitted. Those outside scope appear in neither list, and
        series exclusions are not applied (`admitted_provenances` does that).
        """
        ...

    def admit_candidate(self, dcid: str) -> DataCommons | None:
        """The origin admitting a search candidate, or `None`."""
        ...

    def data_commons(self, variable: str) -> tuple[DataCommons, ...]:
        """Every origin with admitted data for `variable`, in wire order."""
        ...

    def base_places(self, variable: str) -> tuple[str, ...] | None:
        """`None` when the variable table does not list `variable`."""
        ...

    def variable_provenances(self, variable: str) -> tuple[ProvenanceRow, ...]:
        """In first-occurrence order. Empty for DFO variables and unlisted dcids."""
        ...

    def provenance_variables(self, provenance: str) -> tuple[str, ...]:
        """Base variables only, sorted."""
        ...

    def un_variable(self, dcid: str) -> UnVariable | None:
        """`None` for any dcid the UN tables do not have, and for every dcid with the UN origin off."""
        ...

    def un_series_members(self, series: str) -> tuple[str, ...]: ...

    def un_topic_leaves(self, topic: str) -> tuple[str, ...] | None:
        """In walk order and uncapped. `None` for an unknown topic or with the UN origin off."""
        ...

    def un_node(self, dcid: str) -> UnArc | None: ...

    def held_arcs(self, dcid: str) -> tuple[UnArc, ...] | None:
        """The `->*` arcs of `dcid` without a graph read. Empty means the node is stored as having
        none, and `None` that it must be read from the graph.
        """
        ...

    def arc_answer(self, dcid: str, rows: tuple[UnArc, ...]) -> FrozenArcs:
        """The `->*` answer built from `rows`, memoised for the life of the build."""
        ...

    def walk_current(self) -> bool:
        """Whether the walk table may answer. Raises `ReleaseNotBound`."""
        ...

    def walk_arcs(self, dcid: str) -> tuple[UnArc, ...] | None:
        """`None` unless the walk table is current and has `dcid`."""
        ...

    def walk_page(
        self, dcid: str, *, property: str, filters: Mapping[str, str] | None = None
    ) -> WalkPage | None:
        """The stored first page for exactly these `filters`, `None` unless the walk table is
        current.
        """
        ...

    def held_family(self, key: FamilyKey) -> FamilySummary | None: ...

    def arc_target(self, dcid: str) -> UnArc | None: ...

    def arc_label(self, dcid: str) -> str | None: ...

    def mixer_topic_leaves(self, topic: str) -> tuple[str, ...] | None:
        """Every leaf, admitted or not, in walk order and uncapped. `None` for an unlisted topic."""
        ...

    def superseded_by(self, variable: str) -> str | None:
        """The DFO provenance a registry-excluded UN variable is derived from, else `None`."""
        ...

    def successor(self, dcid: str) -> str | None:
        """The UN variable standing for a superseded one. `None` without one or with the UN origin
        off.
        """
        ...

    def is_superseded(self, dcid: str) -> bool:
        """Whether `dcid` is withheld as superseded by the UN System, with or without a successor,
        and with the UN origin on or off. A Topic refused for its size is not superseded.
        """
        ...

    def un_excluded_series_name(self, series: str) -> str | None:
        """The name of a UN indicator the registry excludes, else `None`."""
        ...


@dataclass(frozen=True, slots=True, weakref_slot=True)
class CatalogueSnapshot:
    """One loaded catalogue version.

    `base_families` summarises the `base` arc table and must be given with `arcs`. `excluded_series`
    maps variables to the provenances the registry excludes them under; `tables` and `base_families`
    are given without those (`without_series`).
    """

    manifest: CatalogueManifest
    tables: CatalogueTables
    un: UnTables = EMPTY_UN_TABLES
    arcs: ArcTables = EMPTY_ARC_TABLES
    families: FamilyTables = EMPTY_FAMILY_TABLES
    walk_pages: WalkPages = EMPTY_WALK_PAGES
    un_system_enabled: bool = True
    scope: frozenset[str] | None = None
    unit_hold: UnitHold | None = None
    base_families: Mapping[FamilyKey, FamilySummary] = field(default_factory=dict)
    excluded_series: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # `scoped` copies share it, so every request of the build reads one memo.
    arc_answers: ArcAnswers = field(default_factory=ArcAnswers, compare=False, repr=False)

    @property
    def build_id(self) -> str:
        return self.manifest.build_id

    @property
    def built_at(self) -> datetime:
        return self.manifest.built_at

    @property
    def ingestion(self) -> Ingestion | None:
        return self.manifest.ingestion

    @property
    def mixer_domains(self) -> tuple[str, ...]:
        return self.tables.mixer_domains

    @property
    def un_blocked_places(self) -> frozenset[str]:
        return self.tables.un_blocked_places

    def is_stale(self, *, now: datetime | None = None) -> bool:
        return (now or datetime.now(UTC)) - self.manifest.built_at > STALE_AFTER

    def is_scan_place(self, place: str) -> bool:
        return place in self.tables.scan_place_set

    def source_documentation(self, ref: str) -> SourceDocumentation | None:
        return self.tables.source_documentation.get(ref)

    def provenance(self, provenance_id: str) -> ProvenanceRow | None:
        return self.tables.provenances.get(provenance_id)

    def provenance_rows(self) -> tuple[ProvenanceRow, ...]:
        return tuple(row for row in self.tables.provenances.values() if self.is_admitted(row.id))

    def dataset_facts(self, ref: str) -> CardFacts | None:
        return self.tables.dataset_facts.get(ref)

    def is_admitted(self, provenance_id: str) -> bool:
        row = self.tables.provenances.get(provenance_id)
        if row is None:
            return False
        return row.data_commons != UN_SYSTEM or self.un_system_enabled

    def scoped(self, allowed: frozenset[str]) -> CatalogueSnapshot:
        scope = allowed if self.scope is None else self.scope & allowed
        return replace(self, scope=scope)

    def unscoped(self) -> CatalogueSnapshot:
        return replace(self, scope=None, unit_hold=None)

    def holding_unit(self, hold: UnitHold | None) -> CatalogueSnapshot:
        return replace(self, unit_hold=hold)

    def admits_in_scope(self, provenance_id: str) -> bool:
        return (self.scope is None or provenance_id in self.scope) and self.is_admitted(
            provenance_id
        )

    def admit_series(self, provenance_ids: Iterable[str]) -> SeriesAdmission:
        present = tuple(dict.fromkeys(provenance_ids))
        if self.scope is not None:
            present = tuple(pid for pid in present if pid in self.scope)
        admitted = [pid for pid in present if self.admits_in_scope(pid)]
        kept = set(admitted)
        return SeriesAdmission(
            admitted=tuple(admitted), withheld=tuple(pid for pid in present if pid not in kept)
        )

    def admit_candidate(self, dcid: str) -> DataCommons | None:
        if dcid.startswith(UN_ID_PREFIX):
            return UN_SYSTEM if self._is_admitted_un_candidate(dcid) else None
        if dcid in self.tables.dfo_variables:
            return DFO
        if self._is_admitted_base(dcid):
            return BASE
        return self.tables.admit_topic(dcid, successors=self.un_system_enabled)

    def data_commons(self, variable: str) -> tuple[DataCommons, ...]:
        if variable.startswith(UN_ID_PREFIX):
            return (UN_SYSTEM,) if self._is_admitted_un_candidate(variable) else ()
        held = (
            (DFO, variable in self.tables.dfo_variables),
            (BASE, self._is_admitted_base(variable)),
        )
        return tuple(origin for origin, holds in held if holds)

    def base_places(self, variable: str) -> tuple[str, ...] | None:
        entry = self.tables.base_variables.get(variable)
        if entry is None:
            return None
        places = self.tables.scan_places
        bits = entry.places
        return tuple(places[i] for i in range(bits.bit_length()) if bits >> i & 1)

    def variable_provenances(self, variable: str) -> tuple[ProvenanceRow, ...]:
        entry = self.tables.base_variables.get(variable)
        if entry is not None:
            return tuple(self.tables.provenances[pid] for pid in entry.provenances)
        if not variable.startswith(UN_ID_PREFIX) or not self._is_admitted_un_candidate(variable):
            return ()
        segment = _un_segment(variable)
        return tuple(row for row in self.tables.provenances.values() if row.segment == segment)

    def provenance_variables(self, provenance: str) -> tuple[str, ...]:
        return self.tables.variables_by_provenance.get(provenance, ())

    def un_variable(self, dcid: str) -> UnVariable | None:
        return self.un.mirror.variables.get(dcid) if self.un_system_enabled else None

    def un_series_members(self, series: str) -> tuple[str, ...]:
        return self.un.series_members.get(series, ()) if self.un_system_enabled else ()

    def un_topic_leaves(self, topic: str) -> tuple[str, ...] | None:
        return self.un.mirror.topics.get(topic) if self.un_system_enabled else None

    def un_node(self, dcid: str) -> UnArc | None:
        return self.un.nodes.get(dcid) if self.un_system_enabled else None

    def held_arcs(self, dcid: str) -> tuple[UnArc, ...] | None:
        return release_held_arcs(self.arcs, dcid)

    def arc_answer(self, dcid: str, rows: tuple[UnArc, ...]) -> FrozenArcs:
        return self.arc_answers.answer(dcid, rows)

    def walk_current(self) -> bool:
        """The release check runs first, so even a stale build raises `ReleaseNotBound`. Age bounds
        the stored members because the public base graph publishes no revision.
        """
        release_current = release_walk_current(self.walk_pages, build_id=self.build_id)
        if self.is_stale():
            if _first_stale((self.build_id, _EXPIRED)):
                logger.warning(
                    "origin_catalogue_walk_stale %s",
                    json.dumps(
                        {
                            "catalogue_build": self.build_id,
                            "built_at": self.built_at.isoformat(),
                            "stale_after_days": STALE_AFTER.days,
                        }
                    ),
                )
            return False
        return release_current

    def walk_arcs(self, dcid: str) -> tuple[UnArc, ...] | None:
        rows = self.arcs.walk_arcs(dcid)
        if rows is None or not self.walk_current():
            return None
        return rows

    def walk_page(
        self, dcid: str, *, property: str, filters: Mapping[str, str] | None = None
    ) -> WalkPage | None:
        page = self.walk_pages.page(dcid, property=property, filters=filters)
        if page is None or not self.walk_current():
            return None
        return page

    def held_family(self, key: FamilyKey) -> FamilySummary | None:
        return release_held_family(
            key,
            build_id=self.build_id,
            arcs=self.arcs,
            families=self.families,
            base_families=self.base_families,
            un_system_enabled=self.un_system_enabled,
        )

    def arc_target(self, dcid: str) -> UnArc | None:
        return self.arcs.targets.get(dcid)

    def arc_label(self, dcid: str) -> str | None:
        return self.arcs.labels.get(dcid)

    def mixer_topic_leaves(self, topic: str) -> tuple[str, ...] | None:
        return self.tables.topics.get(topic)

    def superseded_by(self, variable: str) -> str | None:
        return self.un.superseded_by(variable)

    def successor(self, dcid: str) -> str | None:
        return self.tables.superseded.get(dcid) if self.un_system_enabled else None

    def is_superseded(self, dcid: str) -> bool:
        tables = self.tables
        if dcid in tables.superseded:
            return True
        leaves = tables.topic_leaves.get(dcid)
        return (
            leaves is not None
            and leaves.superseded > 0
            and leaves.admitted_before_supersession
            and tables.admit_topic(dcid, successors=self.un_system_enabled) is None
        )

    def un_excluded_series_name(self, series: str) -> str | None:
        if not self.un_system_enabled:
            return None
        return self.un.mirror.excluded_series_names.get(series)

    def _is_admitted_base(self, dcid: str) -> bool:
        tables = self.tables
        return dcid in tables.base_variables or not (
            dcid in tables.dfo_variables
            or dcid in tables.withheld_variables
            or dcid in tables.topics
            or dcid in self.excluded_series
            or self._is_recorded_absent(dcid)
        )

    def _is_recorded_absent(self, dcid: str) -> bool:
        """A listed base variable can also be stored with no arcs, since our mixer has no node for
        some, so `_is_admitted_base` checks the table first.
        """
        return self.arcs.arcs(dcid) == () and not release_held_arcs(self.arcs, dcid)

    def _is_admitted_un_candidate(self, dcid: str) -> bool:
        return self.un_system_enabled and self.un.is_candidate(dcid)


def admitted_provenances(
    catalogue: Catalogue, variable: str, provenance_ids: Iterable[str]
) -> frozenset[str]:
    """The provenances a figure of `variable` may be read from: the admitted ones, less the packaged
    registry's series exclusions, whichever build is bound.
    """
    excluded = base_series_exclusions().get(variable, frozenset())
    return frozenset(catalogue.admit_series(provenance_ids).admitted) - excluded


def without_series(
    tables: CatalogueTables, excluded: Mapping[str, frozenset[str]]
) -> CatalogueTables:
    """`tables` with no base variable listed under a provenance `excluded` maps it to.

    A variable left with no provenance is withheld. One that keeps a provenance keeps that
    provenance's places, since the tables do not say which provenance has which place.
    """
    base = dict(tables.base_variables)
    withheld: set[str] = set()
    narrowed: set[str] = set()
    for variable, provenances in excluded.items():
        entry = base.get(variable)
        if entry is None or provenances.isdisjoint(entry.provenances):
            continue
        narrowed.update(provenances.intersection(entry.provenances))
        kept = tuple(pid for pid in entry.provenances if pid not in provenances)
        if not kept:
            del base[variable]
            withheld.add(variable)
            continue
        reach = 0
        for pid in kept:
            reach |= tables.provenance_places.get(pid, 0)
        base[variable] = BaseVariable(provenances=kept, places=entry.places & reach)
    if not narrowed:
        return tables
    places = dict(tables.provenance_places)
    for pid in narrowed:
        held_at = 0
        for variable in tables.variables_by_provenance[pid]:
            if (entry := base.get(variable)) is not None and pid in entry.provenances:
                held_at |= entry.places
        if left := places.pop(pid, 0) & held_at:
            places[pid] = left
    return replace(
        tables,
        base_variables=base,
        provenance_places=places,
        withheld_variables=tables.withheld_variables | withheld,
    )


def release_held_arcs(arcs: ArcTables, dcid: str) -> tuple[UnArc, ...] | None:
    """`dcid`'s arcs from the bound graph release, else from `arcs` minus its stale DFO rows.

    Raises `ReleaseNotBound`.
    """
    released = served_origin().arcs.get(dcid)
    if released is not None:
        return released
    held = arcs.arcs(dcid)
    return None if held and dcid in arcs.dfo else held


def release_walk_current(pages: WalkPages, *, build_id: str) -> bool:
    """Whether `pages` were read for the bound release's ingestion, logging a warning once if not.

    A stored page lists that ingestion's DFO variables only, so another release could miss a member.
    A build with no ingestion never answers. The check covers DFO alone: base pages are bounded by
    age.

    Raises `ReleaseNotBound` with no release bound and an ingestion recorded.
    """
    ours = pages.ingestion
    if ours is None:
        if _first_stale((build_id, None)):
            logger.warning(
                "origin_catalogue_walk_stale %s",
                json.dumps({"catalogue_build": build_id, "catalogue_ingestion": None}),
            )
        return False
    release = current_release()
    theirs = release.manifest.import_execution_id
    if ours.workflow_execution_id == theirs:
        return True
    if _first_stale((build_id, release.release_id)):
        logger.warning(
            "origin_catalogue_walk_stale %s",
            json.dumps(
                {
                    "catalogue_build": build_id,
                    "catalogue_ingestion": ours.workflow_execution_id,
                    "release": release.release_id,
                    "release_ingestion": theirs,
                }
            ),
        )
    return False


def _first_stale(pair: tuple[str, str | None]) -> bool:
    with _walk_stale_lock:
        if pair in _walk_stale_logged:
            return False
        _walk_stale_logged.add(pair)
        return True


_EXPIRED: Final = "expired"
_walk_stale_lock = threading.Lock()
_walk_stale_logged: set[tuple[str, str | None]] = set()


def release_held_family(
    key: FamilyKey,
    *,
    build_id: str,
    arcs: ArcTables,
    families: FamilyTables,
    base_families: Mapping[FamilyKey, FamilySummary],
    un_system_enabled: bool,
) -> FamilySummary | None:
    """Family `key`'s summary: the release's DFO members, then base ones not in the release, then UN
    ones with that origin on. Raises `ReleaseNotBound`.
    """
    origin = served_origin()
    return families.family(
        key,
        un_system_enabled=un_system_enabled,
        release=ReleaseFamilies(
            dfo=origin.families,
            base=base_families,
            base_without_dfo=origin.base_families_without_dfo(
                build_id, base=arcs.base, families=base_families
            ),
        ),
    )


def _un_segment(variable: str) -> str:
    return variable[len(UN_ID_PREFIX) :].split("/")[0]


__all__ = [
    "EMPTY_UN_TABLES",
    "STALE_AFTER",
    "BaseTables",
    "BaseVariable",
    "CardFacts",
    "Catalogue",
    "CatalogueSnapshot",
    "CatalogueTableError",
    "CatalogueTables",
    "DatasetRef",
    "ProvenanceRow",
    "SeriesAdmission",
    "SourceRef",
    "UnTables",
    "Undocumented",
    "admitted_provenances",
    "entry_ref",
    "partial_period_of",
    "release_held_arcs",
    "release_held_family",
    "release_walk_current",
    "without_series",
]
