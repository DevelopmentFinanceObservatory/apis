"""The origin catalogue in memory, and the admission rules that read it.

`CatalogueTables` has one build's tables. `CatalogueSnapshot` pairs them
with the build's manifest and the UN origin setting, and answers every
admission question from them with no graph read. Request code reads the
`Catalogue` protocol, which `CatalogueSnapshot` and test doubles implement.

Admission works on provenance ids:

- a DFO provenance is always admitted.
- a base provenance is admitted when the provenance table lists it. The job
  lists each registered source's provenances minus DFO's and the entry's
  exclusions.
- a UN agency provenance is admitted when the table lists it and the UN
  origin is enabled.

The registry may exclude single series of an admitted base provenance. An exclusion is a
pair of a variable and a provenance, and `Catalogue.admit_series` judges provenances alone,
so every facet a figure is read from is admitted by `admitted_provenances`, which takes the
variable too. `without_series` takes the same pairs out of a build's tables, which withholds a
variable no other admitted provenance has.

A UN candidate is admitted when the UN tables have it: a variable of a
registered agency whose indicator the registry does not exclude, or a topic
reaching one. `UnTables` has those tables with the lookups request code
reads them through, so a UN variable's facts do not cost any read of the UN
deployment.

A base variable had only under a provenance the registry excludes as
`superseded_by_un_system` is superseded: it is withheld, and where the UN
tables have a variable standing for it, `Catalogue.successor` names that
variable. With the UN origin on, a leaf with a successor counts towards a
base Topic's admission as an admitted leaf does, so search can expand the
Topic and replace its leaves.

Where a DFO facet and a base facet are both present for a variable and
place, both are admitted; the facet election picks one origin for the whole
request (`dfo_data_tools.materialise.facets.facets.dfo_precedence`).

A search candidate in `withheld_variables` is refused unless DFO has it:
its data at the scan places is known to sit under provenances the catalogue
does not admit. A base variable
the base variable table lists, or one that neither the withheld set nor a
topic names, passes, since every facet read still admits facet by facet, and
`data_commons` names base for it.

`CatalogueSnapshot` reads its DFO half from the request's graph release
(`dfo_data_tools.indexes.binding.release.served_origin`): a DFO variable's arcs come from the release's origin
view, and so do the DFO members of each family, joined to the build's base summaries
(`families.ReleaseFamilies`), which leave out a base variable already in the release. The build's
base and schema arcs, and its empty node entries, still answer, and a DFO variable absent from the release is read from the graph.

The build's walk table (`arc_tables.WalkPages` and the `walk` arc table) answers only while
the bound release comes from the ingestion the build read (`release_walk_current`): a stored
page lists the DFO variables of that ingestion alone.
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
"""Answers carry a staleness warning once the loaded build is older than this."""


@dataclass(frozen=True, slots=True)
class SourceRef:
    """A provenance's source: the `dc/s/*` node its `source` arc names on
    base Data Commons, the agency provenance itself on the UN deployment."""

    ref: str
    label: str


@dataclass(frozen=True, slots=True)
class DatasetRef:
    """The `dc/d/*` Dataset a provenance's `isPartOf` arc names, labelled
    with the Dataset's `name`, else its dcid."""

    ref: str
    label: str


@dataclass(frozen=True, slots=True)
class Licence:
    """A provenance's licence as its arcs state it
    (`dfo_data_tools.indexes.origin_catalogue.serving.card_facts.licence_of`). `type` is the dcid of its one
    `licenseType`, `label` that node's `name`, else its dcid, and `url` its
    one `license` terms page. Each is `None` where the provenance states none
    or more than one."""

    type: str | None = None
    label: str | None = None
    url: str | None = None


@dataclass(frozen=True, slots=True)
class ProvenanceRow:
    """One admitted provenance. `segment` is the UN agency's id segment and
    is set on UN rows only. `dataset` is the provenance's parent Dataset,
    `None` on UN rows and on rows with no `isPartOf` arc. `licence` is what
    the provenance's arcs state, on the UN deployment for a UN row."""

    id: str
    data_commons: DataCommons
    source: SourceRef
    name: str
    url: str
    segment: str | None = None
    dataset: DatasetRef | None = None
    licence: Licence = Licence()


def entry_ref(row: ProvenanceRow) -> str:
    """The source-index entry `row` belongs to: its parent Dataset, else the
    provenance itself. `CatalogueTables.dataset_facts` is keyed by it."""
    return row.dataset.ref if row.dataset is not None else row.id


@dataclass(frozen=True, slots=True)
class CardFacts:
    """The facts a source-index entry and its documentation page share, each
    `None` when the graph gives none (`dfo_data_tools.indexes.origin_catalogue.serving.card_facts`).
    `license_type` is the licence's label, the `name` of its `licenseType`
    node. `update_cadence` is the raw ISO 8601 `sourceReleaseFrequency`
    token, which readers map to a label."""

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
    properties a sole child includes to its distinct stored values,
    MCF-escaped Markdown. It is empty for an entry with several children."""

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
    """The catalogue cannot say whether a provenance's import marks a partial period: it has
    no row for the provenance, or no documentation of its entry that covers it."""

    def __init__(self, provenance: str) -> None:
        self.provenance = provenance
        super().__init__(f"the origin catalogue documents no provenance {provenance!r}")


def partial_period_of(catalogue: Catalogue, provenance: str) -> str | None:
    """The period `provenance`'s import has only part of, as its source-index entry's
    documentation states it (`SourceDocumentation.partial_periods`), `None` when the pipeline
    marks none.

    Raises:
        Undocumented: `catalogue` does not list any row for `provenance`, or no documentation of its
            entry naming it among its `provenances`, so whether it is marked is unknown.
    """
    row = catalogue.provenance(provenance)
    documentation = None if row is None else catalogue.source_documentation(entry_ref(row))
    if documentation is None or provenance not in documentation.provenances:
        raise Undocumented(provenance)
    return documentation.partial_periods.get(provenance)


@dataclass(frozen=True, slots=True)
class BaseVariable:
    """A variable an admitted base provenance has data for. Bit `i` of
    `places` is set when an admitted provenance has data at scan place `i`.
    Which of `provenances` has data at which place is not kept per variable.
    `CatalogueTables.provenance_places` keeps it per provenance."""

    provenances: tuple[str, ...]
    places: int


@dataclass(frozen=True, slots=True)
class SeriesAdmission:
    """The provenances admitted and withheld for one variable at one place,
    each in first-occurrence order."""

    admitted: tuple[str, ...]
    withheld: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TopicLeaves:
    """How a topic's leaves stand: `base` as admitted base variables,
    `dfo_only` as variables found only in DFO, and `superseded` as superseded
    variables, `with_successor` of them with a UN variable standing for
    them. A superseded leaf was a base leaf before its provenance was
    superseded, so `admitted_before_supersession` reads the topic as the
    bound read it then."""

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
    """The tables the catalogue job enumerates from base Data Commons: the
    base variable table, each admitted base provenance's places, the
    withheld variable set, the topic table, and the scan places and levels
    the bitsets index. Fields mean what `CatalogueTables`' fields of the
    same names mean."""

    base_variables: Mapping[str, BaseVariable]
    provenance_places: Mapping[str, int]
    withheld_variables: frozenset[str]
    topics: Mapping[str, tuple[str, ...]]
    scan_places: tuple[str, ...]
    scan_levels: Mapping[str, tuple[ScanLevel, ...]]


@dataclass(frozen=True, slots=True)
class CatalogueTables:
    """One build's tables.

    `provenances` maps every admitted provenance id to its row.
    `provenance_places` maps each base provenance with a base variable to
    a bitset over `scan_places`: bit `i` is set when one of its variables
    has a facet under it at scan place `i`. `withheld_variables` has each variable our mixer has a facet for at a
    scan place under a provenance that is neither an admitted base
    provenance nor DFO's, and none under an admitted base provenance. `topics` maps each Topic on our mixer to
    every leaf variable search's topic walk reaches from it
    (`topic_walk.walk_topics`, uncapped). `scan_places` orders the places the
    variable bitsets index. `scan_levels` records, per source ref, the
    levels the job scanned beyond every country, Earth and the regional
    aggregates. `dataset_facts` maps the `entry_ref` of every row to its
    entry's `CardFacts`, read from the UN deployment for a UN row.
    `source_documentation` maps the same entry refs to each entry's
    `SourceDocumentation`. `superseded` maps
    every withheld variable of a base provenance a UN agency supersedes to
    the UN variable that stands for it, or to `None` where none does
    (`dfo_data_tools.indexes.origin_catalogue.tables.successors`).

    `topic_leaves` counts each topic's leaves by how they stand, and
    `admit_topic` answers admission from it. A leaf is admitted when
    `dfo_variables` has it or `withheld_variables` does not. A topic
    admitted on an admitted leaf that is not DFO's alone maps to base, and
    one admitted on DFO-only leaves to DFO. The cap is
    `TOPIC_EXPAND_MAX_MEMBERS`, the cap search applies after the same
    admission. The topic table depends on no DFO data, so a build after an
    ingestion includes it forward and admission follows the new DFO variable
    set. The member bound counts every
    superseded leaf as the base leaf it was, so supersession admits no topic
    the bound refused before it. A topic within the bound is admitted when a
    leaf stands: an admitted leaf, or, with `successors` set, a leaf with a
    successor. A topic admitted on such leaves alone maps to the UN System.

    Construction refuses a base variable naming a provenance that is not a
    base row, a bitset reaching past `scan_places`, a base variable with a
    place absent from all of its provenances' places, a provenance place absent
    from every base variable that names it, a variable both in
    `base_variables` and `withheld_variables`, a UN row with no segment
    or a non-UN row with one, a UN topic or a topic with no leaves,
    `dataset_facts` or `source_documentation` keys other than the rows'
    entry refs, and
    a superseded variable that is not withheld or that DFO contains, and a
    successor that is not a UN id.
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
    """Places the UN front door refused to have named in an observation GET
    when the job probed it: UN reads leave them out and answer them empty."""
    superseded: Mapping[str, str | None] = field(default_factory=dict)
    topic_leaves: Mapping[str, TopicLeaves] = field(init=False)
    dfo_provenances: frozenset[str] = field(init=False)
    un_segments: frozenset[str] = field(init=False)
    mixer_domains: tuple[str, ...] = field(init=False)
    """The URL hostnames of the admitted DFO and base provenances, sorted."""
    scan_place_set: frozenset[str] = field(init=False)
    variables_by_provenance: Mapping[str, tuple[str, ...]] = field(init=False)
    """Each base provenance a base variable names, mapped to every variable naming it, sorted.
    The inverse of `base_variables`."""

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
        """The origin that admits `topic`, or `None`: a topic the bound
        admitted before supersession (`TopicLeaves.admitted_before_supersession`)
        that has at least one standing leaf. A leaf with a successor stands
        only when `successors` is set."""
        leaves = self.topic_leaves.get(topic)
        if leaves is None or not leaves.admitted_before_supersession:
            return None
        if leaves.base + leaves.dfo_only + (leaves.with_successor if successors else 0) == 0:
            return None
        return BASE if leaves.base else DFO if leaves.dfo_only else UN_SYSTEM


@dataclass(frozen=True, slots=True)
class UnTables:
    """One build's UN tables and the lookups derived from them.

    `series_members` maps each admitted indicator to its member variables,
    sorted. `nodes` maps each node a variable's arc names (a constraint
    property, a constraint value, an indicator) to the first arc row naming it,
    which includes the node's name and types.
    """

    mirror: UnMirror = EMPTY_UN_MIRROR
    series_members: Mapping[str, tuple[str, ...]] = field(init=False)
    nodes: Mapping[str, UnArc] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "series_members", self.mirror.series_members())
        nodes: dict[str, UnArc] = {}
        # Variables share arc rows, so each row is read once.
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
        """Whether `dcid` is an admitted variable or a topic reaching one."""
        return dcid in self.mirror.variables or dcid in self.mirror.topics

    def superseded_by(self, variable: str) -> str | None:
        series = self.mirror.excluded_variables.get(variable)
        return None if series is None else self.mirror.exclusions[series]


EMPTY_UN_TABLES: Final = UnTables()
"""The UN tables of a build whose registry lists no UN agency."""


class Catalogue(Protocol):
    """What request code reads from one catalogue version."""

    @property
    def build_id(self) -> str: ...

    @property
    def built_at(self) -> datetime: ...

    @property
    def ingestion(self) -> Ingestion | None:
        """The `IngestionHistory` row the build's DFO tables read, which a coverage build
        records too, or `None` for a build made outside the job."""
        ...

    @property
    def un_system_enabled(self) -> bool:
        """Whether the UN origin is served. With it off, UN dcids are read nowhere."""
        ...

    @property
    def mixer_domains(self) -> tuple[str, ...] | None:
        """The hostnames sent as `filter.domains` on facet reads to our mixer,
        or `None` to do not send any filter."""
        ...

    @property
    def un_blocked_places(self) -> frozenset[str]:
        """Places the UN front door refuses to have named in an observation
        GET, as the catalogue job found them."""
        ...

    def is_stale(self, *, now: datetime | None = None) -> bool:
        """Whether the build is older than `STALE_AFTER`."""
        ...

    def is_scan_place(self, place: str) -> bool:
        """Whether the variable table's place bitsets cover `place`."""
        ...

    def source_documentation(self, ref: str) -> SourceDocumentation | None:
        """The documentation facts of the source-index entry `ref` (an
        `entry_ref`), or `None` for one the build does not list."""
        ...

    def provenance(self, provenance_id: str) -> ProvenanceRow | None:
        """The row for an admitted provenance id: origin, source, name, URL and licence."""
        ...

    def provenance_rows(self) -> tuple[ProvenanceRow, ...]:
        """Every admitted provenance's row, in table order."""
        ...

    def dataset_facts(self, ref: str) -> CardFacts | None:
        """The facts of the source-index entry `ref` (an `entry_ref`), or
        `None` for one the build does not list."""
        ...

    @property
    def scope(self) -> frozenset[str] | None:
        """The provenances a request allows (a source scope), or `None` for every one.
        `admit_series` drops a provenance outside it before admission.
        Every other answer of the catalogue ignores it."""
        ...

    def scoped(self, allowed: frozenset[str]) -> Catalogue:
        """This catalogue with its scope narrowed to `allowed`: the scope is `allowed`, or
        its intersection with the scope already set. Every other answer is unchanged."""
        ...

    def unscoped(self) -> Catalogue:
        """This catalogue with no scope (`scope` None) and no unit filter (`unit_hold` None).
        Every other answer is unchanged."""
        ...

    @property
    def unit_hold(self) -> UnitHold | None:
        """The unit pin restricts each pair's admitted facets to
        (`dfo_data_tools.indexes.origin_catalogue.serving.graph_reads.admit_facets`), or `None` for none. `scoped` keeps it and
        `unscoped` clears it. Every other answer of the catalogue ignores it."""
        ...

    def holding_unit(self, hold: UnitHold | None) -> Catalogue:
        """This catalogue with `hold` as its unit filter. Every other answer is
        unchanged."""
        ...

    def is_admitted(self, provenance_id: str) -> bool:
        """Whether the provenance is admitted at all. A figure needs `admitted_provenances`,
        which also knows the series excluded under an admitted provenance."""
        ...

    def admits_in_scope(self, provenance_id: str) -> bool:
        """Whether `provenance_id` lies in `scope` and is admitted (`is_admitted`). The answer
        is the provenance's alone, so it decides a figure only for DFO's provenances, which
        have no excluded series, as the coverage index's rows are read. `admitted_provenances`
        decides any other."""
        ...

    def admit_series(self, provenance_ids: Iterable[str]) -> SeriesAdmission:
        """Admission for the facets of one variable at one place: every admitted provenance
        (`is_admitted`) in `scope`, whichever origin it comes from. The facet election chooses
        between DFO and base (`dfo_data_tools.materialise.facets.facets.dfo_precedence`). A provenance outside
        `scope` is left out of both `admitted` and `withheld`. `admitted` contains exactly the
        provenances `admits_in_scope` admits, each judged alone, so it does not know the series
        the registry excludes under one of them (`admitted_provenances`)."""
        ...

    def admit_candidate(self, dcid: str) -> DataCommons | None:
        """The origin that admits a search candidate, or `None` when none does.
        A base candidate in `withheld_variables` and outside `dfo_variables`
        is refused: its data at the scan places sits under provenances the
        catalogue does not admit. A candidate no table lists is refused when the
        build recorded that the graph has no node for it and the bound graph
        release does not hold it."""
        ...

    def data_commons(self, variable: str) -> tuple[DataCommons, ...]:
        """Every origin with admitted data for `variable`, in wire order. It
        names base for every variable `admit_candidate` admits as base."""
        ...

    def base_places(self, variable: str) -> tuple[str, ...] | None:
        """The scan places where admitted base provenances have `variable`,
        or `None` when the variable table does not list it."""
        ...

    def variable_provenances(self, variable: str) -> tuple[ProvenanceRow, ...]:
        """The admitted provenance rows known to have `variable`, in
        first-occurrence order. Empty for DFO variables and anything the
        catalogue does not list."""
        ...

    def provenance_variables(self, provenance: str) -> tuple[str, ...]:
        """The base variables the variable table lists under `provenance`, sorted. It inverts
        `variable_provenances` for base rows and is empty for a DFO or UN provenance and for
        one the table does not name."""
        ...

    def un_variable(self, dcid: str) -> UnVariable | None:
        """The indicator and arcs of a UN variable the UN tables have, or `None`
        for any other dcid, an excluded variable included, and for every
        dcid with the UN origin off."""
        ...

    def un_series_members(self, series: str) -> tuple[str, ...]:
        """Every admitted member variable of a UN indicator, sorted. Empty for a
        indicator the UN tables do not have and with the UN origin off."""
        ...

    def un_topic_leaves(self, topic: str) -> tuple[str, ...] | None:
        """The admitted variables the topic walk reaches from a UN topic, in
        walk order and uncapped, or `None` for a dcid the UN topic table does
        not contain and with the UN origin off."""
        ...

    def un_node(self, dcid: str) -> UnArc | None:
        """An arc row naming `dcid`, which includes the name and types of a
        node some UN variable's arc points at: a constraint property, a
        constraint value or an indicator. `None` for any other dcid and with the
        UN origin off."""
        ...

    def held_arcs(self, dcid: str) -> tuple[UnArc, ...] | None:
        """The `->*` arcs of a DFO variable in the bound graph release, or of a base
        variable or schema node the arc tables have (`release_held_arcs`): empty for a node
        stored as empty for a node absent from the graph, and `None` for a dcid absent from both,
        which is read from the graph."""
        ...

    def arc_answer(self, dcid: str, rows: tuple[UnArc, ...]) -> FrozenArcs:
        """`dcid`'s `->*` answer from `rows`, the arcs `held_arcs` or `un_variable` gives it
        (`frozen_arcs.served_arcs`), built on the first read of those rows and served again
        from this catalogue's build for every later one (`frozen_arcs.ArcAnswers`)."""
        ...

    def walk_current(self) -> bool:
        """Whether the build's walk table answers: the bound graph release comes from the
        ingestion the build read (`release_walk_current`, which raises
        `dfo_data_tools.indexes.binding.release.ReleaseNotBound` with no release bound and an ingestion
        recorded) and the build is within `STALE_AFTER`. `walk_arcs` and `walk_page` answer
        only while it does."""
        ...

    def walk_arcs(self, dcid: str) -> tuple[UnArc, ...] | None:
        """The `->*` arcs the walk table has for `dcid`, a subject of a stored walk page no
        other arc table has or a denominator one of them names (`ArcTables.walk_arcs`), while
        the bound graph release comes from the build's ingestion (`release_walk_current`).
        `None` for any other dcid, and for every dcid while the release comes from another
        ingestion."""
        ...

    def walk_page(
        self, dcid: str, *, property: str, filters: Mapping[str, str] | None = None
    ) -> WalkPage | None:
        """The stored first page of the member walk's reverse read naming `dcid`, `property`
        and exactly `filters` (`WalkPages.page`), while the bound graph release comes from the
        build's ingestion (`release_walk_current`). `None` otherwise."""
        ...

    def held_family(self, key: FamilyKey) -> FamilySummary | None:
        """The summary of every variable of family `key` in the bound graph release, then
        the base arc table's and, with the UN origin on, the UN tables'
        (`release_held_family`). `None` when they have none."""
        ...

    def arc_target(self, dcid: str) -> UnArc | None:
        """An arc row naming `dcid` that some node the arc tables have has,
        which includes the name and types the graph gave `dcid` on that arc
        (`arc_tables.ArcTables.targets`). `None` for any other dcid."""
        ...

    def arc_label(self, dcid: str) -> str | None:
        """The label `GraphClient.node_label` gives a node an arc the arc
        tables have names (`arc_tables.ArcTables.labels`). `None` for such a
        node with no name and for any other dcid."""
        ...

    def mixer_topic_leaves(self, topic: str) -> tuple[str, ...] | None:
        """Every leaf variable the topic walk reaches from a Topic of our
        mixer, in walk order and uncapped, admitted or not
        (`CatalogueTables.topics`). `None` for a dcid the topic table does
        not list."""
        ...

    def superseded_by(self, variable: str) -> str | None:
        """The DFO provenance with the data a UN variable is derived
        from, when the registry excludes the variable's indicator, else
        `None`. Such a variable is admitted nowhere."""
        ...

    def successor(self, dcid: str) -> str | None:
        """The UN variable that stands for a withheld variable of a base
        provenance a UN agency supersedes: an admitted variable of the UN
        tables. `None` for a variable with no successor, for any other
        dcid, and with the UN origin off."""
        ...

    def is_superseded(self, dcid: str) -> bool:
        """Whether `dcid` is a variable had only under a base provenance a
        UN agency supersedes, with a successor or without one, or a base
        Topic that the member bound admitted before supersession and that
        has no standing leaf since: a Topic refused for its size is not
        superseded. A superseded variable is withheld with the UN origin on
        or off."""
        ...

    def un_excluded_series_name(self, series: str) -> str | None:
        """The name of a UN indicator the registry excludes, which the UN tables
        list though they do not keep any node for it. `None` for any other dcid, for
        an indicator the registry excludes and the build predates, and with the
        UN origin off."""
        ...


@dataclass(frozen=True, slots=True, weakref_slot=True)
class CatalogueSnapshot:
    """One loaded catalogue version. `un` has the build's UN tables, `arcs`
    its arc tables, `families` the family summaries of both and `walk_pages` the first
    page of the member walk's largest base families (`arc_tables.WalkPages`), whose
    subjects the `walk` arc table has. `base_families` summarises
    the `base` arc table alone (`families.summarise_table`), which `held_family` joins to the
    bound graph release's DFO summaries; it is empty, as it is for `EMPTY_ARC_TABLES`, unless
    given with `arcs`.
    `un_system_enabled` gates UN admission; with it off, no UN provenance or
    candidate is admitted and the UN tables answer nothing.
    `scope` narrows `admit_series` to a request's allowed provenances (`scoped`), and
    `unit_hold` restricts admitted facets to an indicator code's unit pin (`holding_unit`).
    `arc_answers` keeps the `->*` answer its tables give each dcid read (`arc_answer`).
    `excluded_series` maps each variable the registry excludes under an admitted provenance to
    those provenances. `tables` and `base_families` are given without them (`without_series`)."""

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
        """UN rows are left out when the UN origin is off, as they are not admitted."""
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
        """Base variables name their rows in the variable table. An admitted
        `undata/<segment>/...` variable maps to the UN rows of its segment."""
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
        """Whether the walk table answers: the bound release's ingestion is the one the pages
        were read for (`release_walk_current`) and the build is within `STALE_AFTER`. The
        release check runs first, so with no release bound a stale build that recorded an
        ingestion raises `dfo_data_tools.indexes.binding.release.ReleaseNotBound` too. The
        public base graph publishes no revision, so age alone bounds how long its stored
        members serve."""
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
        """A variable the base table lists, or one no table places: not DFO's,
        not withheld, not a topic, not excluded under a provenance (`excluded_series`) and not
        recorded as absent (`_is_recorded_absent`)."""
        tables = self.tables
        return dcid in tables.base_variables or not (
            dcid in tables.dfo_variables
            or dcid in tables.withheld_variables
            or dcid in tables.topics
            or dcid in self.excluded_series
            or self._is_recorded_absent(dcid)
        )

    def _is_recorded_absent(self, dcid: str) -> bool:
        """Whether the arc tables hold `dcid` with no arcs, as the build records a subject of a
        resolver index that the graph has no node for, and the bound graph release does not hold
        it (`release_held_arcs`). A listed base variable can have such a row too, since our mixer
        has no node for some, and `_is_admitted_base` admits it first."""
        return self.arcs.arcs(dcid) == () and not release_held_arcs(self.arcs, dcid)

    def _is_admitted_un_candidate(self, dcid: str) -> bool:
        """A variable or topic the UN tables have. They have no variable of
        an excluded indicator and no dcid outside the registered agencies."""
        return self.un_system_enabled and self.un.is_candidate(dcid)


def admitted_provenances(
    catalogue: Catalogue, variable: str, provenance_ids: Iterable[str]
) -> frozenset[str]:
    """The provenances of `provenance_ids` a figure of `variable` may be read from: those
    `catalogue` admits (`Catalogue.admit_series`), less those the packaged registry excludes
    `variable` under (`base_series_exclusions`), whichever build is bound."""
    excluded = base_series_exclusions().get(variable, frozenset())
    return frozenset(catalogue.admit_series(provenance_ids).admitted) - excluded


def without_series(
    tables: CatalogueTables, excluded: Mapping[str, frozenset[str]]
) -> CatalogueTables:
    """`tables` with no base variable listed under a provenance `excluded` maps it to.

    A variable left with no provenance is withheld. One that keeps a provenance keeps the
    places that provenance has data at, since the tables do not say which of a variable's
    provenances has it where. A provenance keeps the places its remaining variables have.
    Tables a build enumerated under the same registry come back unchanged."""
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
    """`dcid`'s arcs from the bound graph release's origin view, else from a build's `arcs`,
    whose DFO rows give way to the release's. A DFO variable absent from the release is
    read from the graph. Raises `dfo_data_tools.indexes.binding.release.ReleaseNotBound` with no release
    bound."""
    released = served_origin().arcs.get(dcid)
    if released is not None:
        return released
    held = arcs.arcs(dcid)
    return None if held and dcid in arcs.dfo else held


def release_walk_current(pages: WalkPages, *, build_id: str) -> bool:
    """Whether the bound graph release's import is the ingestion `pages` were read for, so the
    build `build_id`'s walk table answers. A stored page lists the DFO variables of its
    build's ingestion, so a release from another ingestion may contain a DFO member the page lacks, so until
    the catalogue rebuilds, the walk reads the graph. A build that records no ingestion never
    answers. Either case logs one WARNING line, `origin_catalogue_walk_stale` followed by a
    JSON object. A mismatch logs once per catalogue build and release. A build with no
    ingestion logs once per build, with `catalogue_ingestion` null and no release fields. Raises
    `dfo_data_tools.indexes.binding.release.ReleaseNotBound` with no release bound and an ingestion recorded.

    The check covers the DFO import alone. The pages and walk rows were read through our mixer
    from the public base Data Commons graph, which publishes no revision, so they serve under
    the same ISO-week base freshness as the `base` arc table: the ISO week in the build identity
    bounds base staleness to a week. `CatalogueSnapshot.walk_current` adds the build's age
    bound, `STALE_AFTER`."""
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
    """Whether `pair` is a catalogue build and release, `None` for a build with no ingestion,
    that `release_walk_current` has not logged yet, marking it logged."""
    with _walk_stale_lock:
        if pair in _walk_stale_logged:
            return False
        _walk_stale_logged.add(pair)
        return True


_EXPIRED: Final = "expired"
"""The release slot of the `_walk_stale_logged` pair for a build past `STALE_AFTER`."""

_walk_stale_lock = threading.Lock()
_walk_stale_logged: set[tuple[str, str | None]] = set()
"""The catalogue build and release pairs `release_walk_current` has logged, release `None` for
a build with no ingestion, and `_EXPIRED` for a build past `STALE_AFTER` that
`CatalogueSnapshot.walk_current` has logged."""


def release_held_family(
    key: FamilyKey,
    *,
    build_id: str,
    arcs: ArcTables,
    families: FamilyTables,
    base_families: Mapping[FamilyKey, FamilySummary],
    un_system_enabled: bool,
) -> FamilySummary | None:
    """Family `key`'s summary: the bound graph release's DFO members joined to a build's base
    ones, `base_families` over its `arcs.base`, excluding members in the release, then its UN ones
    from `families` with the UN origin on. Raises `dfo_data_tools.indexes.binding.release.ReleaseNotBound` with
    no release bound."""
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
    """The id segment of a UN variable, `undata/<segment>/...`, which its
    agency's provenance row includes."""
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
