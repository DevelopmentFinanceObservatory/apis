"""A graph client over two Data Commons: our mixer and the UN System Data Commons.

`OriginGraphClient` uses our `dc_graph.GraphClient`, which serves DFO and
base Data Commons, and a UN one. It routes each read by dcid: a dcid goes to
the UN when it starts with `undata/`, or is a UN property (`undataAge`).
Everything else goes to our mixer. Batch methods split their dcids, read
both halves, and merge in first-occurrence input order. Methods that include
no UN dcids (place containment, resolve, currency units) go to our mixer
whole.

A read of a node's schema facts (its arcs, names, label, type and
observation properties, and whether it exists) is answered from the
request's catalogue where its tables have the node, and does not send any backend
anything. The UN tables have each admitted UN variable, the nodes its arcs
name, each UN topic's admitted leaves, and the variables of each indicator
(the subjects of a reverse read naming the indicator as `populationType`). A
variable of an indicator the registry excludes reads as an absent node, and
such an indicator has no subjects. The arc tables have every DFO and base
variable the catalogue lists and the schema nodes their arcs depend on: a
denominator, a role property's `rangeIncludes`, and the `subClassOf` chain
of each type in that range (`dfo_data_tools.indexes.origin_catalogue.tables.arc_tables`). A node they
record empty reads as absent. The topic table has our Topics' leaves.

The walk table answers the two reads a member walk of one of the largest base families
sends (`dfo_data_tools.indexes.statvar_members.enumerate`): its reverse read, by the first page stored for that
exact request (`Catalogue.walk_page`), and the `->*` arcs of that page's unlisted subjects
(`Catalogue.walk_arcs`), which every reader of a node's arcs and existence serves as it
serves the arc tables'. A release's or arc table's rows win over the walk table's, and a
subject's names, label and types stay live. The walk table answers only while the bound
release comes from the build's ingestion.

A dcid the tables do not have is out of their scope, not absent: it is read
from its backend, as an unlisted base variable, an entity node or a UN unit
is. So is a reverse read that names no indicator the UN tables have: our
graph has variables the arc tables do not list, so they cannot say which
variables have an arc. Table
answers pass through no backend cache, which keeps only what the graph
answered. An observation read names only the UN variables the catalogue
admits. The others read as with no data there.

Every facet it returns has passed admission: a facet whose provenance the
request's catalogue does not admit is dropped (`admit_facets`), and DFO's and
base facets for one variable and place are kept alike, so the election
(`dfo_data_tools.materialise.facets.facets.dfo_precedence`) chooses between them. A catalogue under
a source scope (`Catalogue.scope`) drops every provenance outside it first, so
the election runs among the provenances the request allows. A catalogue with
an indicator code's unit pin (`Catalogue.unit_hold`) then keeps only the facets the
pin keeps at each place, and records each pair it leaves empty. Facet reads to
our mixer send the catalogue's admitted hostnames as `filter.domains`, which
only shrinks the response. Admission decides what serves. With the UN
origin off, UN dcids read as absent and go to neither backend.

An observation read naming UN and other variables serves the other part
when the UN read fails, if the caller records UN unavailability
(`recording_un_blocked_places`). The failure joins that record as an
`UnReadFailure`. Without a record, and for a read naming only UN variables,
the failure raises.

Each method reads the request's catalogue once, at entry, on the caller's
thread. A method that reads both backends at once runs the UN half on a
worker thread under a copy of the caller's context, and admits the merged
result on the caller's thread with the catalogue it read at entry.
"""

from __future__ import annotations

import contextvars
import logging
import math
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import Enum
from typing import Any, Final, Protocol, Self, TypedDict, Unpack

import httpx

from dfo_data_tools.datacommons.graph.client import (
    DEFAULT_FACET_ARCS,
    UNRESOLVED_NODE,
    ArcSubject,
    ArcSubjectPage,
    ArcTarget,
    Facet,
    FacetDefaultPolicy,
    GraphClient,
    SubjectPage,
    SubjectsCoverageFlag,
    declared_facet_policies,
    declared_facet_policy,
    label_or_self_name,
    parse_arcs,
)
from dfo_data_tools.datacommons.graph.errors import (
    CapErrorFactory,
    GraphReadError,
    ReadErrorFactory,
)
from dfo_data_tools.indexes.binding.catalogue import (
    current_catalogue,
    note_un_blocked_places,
    note_unit_emptied,
    record_un_read_failure,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units import (
    unit_for_stat_type,
    with_stated_unit,
)
from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import UnitHold
from dfo_data_tools.indexes.origin_catalogue.tables.frozen_arcs import served_arcs, serves_arcs
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO, UN_ID_PREFIX, UN_SYSTEM
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc, wire_arcs
from dfo_data_tools.platform.generation.protocol import (
    GenerationProvider,
)
from dfo_data_tools.platform.generation.provider import (
    UNKNOWN_GENERATION,
)
from dfo_data_tools.platform.generation.registry import (
    CacheRegistry,
    RegistrationHandle,
)
from dfo_data_tools.platform.generation.stamp import (
    GenerationStamp,
)

logger = logging.getLogger(__name__)

UN_BASE_URL: Final[str] = "https://unsd-datacommons.gcp.un-icc.cloud/core/api"
"""The UN System Data Commons API root. It needs no token."""

UN_BASE_URL_ENV: Final[str] = "UN_GRAPH_BASE_URL"
"""The one environment variable that overrides `UN_BASE_URL`, read by the
catalogue job and every serving surface. The job records UN rows and the
places the UN front door refuses from the deployment it read, so serving
must read the same one."""

DUPLICATE_LONE_NODE_READS_ENV: Final[str] = "GRAPH_DUPLICATE_LONE_NODE_READS"
"""Turns on `dc_graph.GraphClient`'s `duplicate_lone_node_reads` for our mixer when `true`."""

UN_DUPLICATE_LONE_NODE_READS_ENV: Final[str] = "UN_GRAPH_DUPLICATE_LONE_NODE_READS"
"""Turns on `dc_graph.GraphClient`'s `duplicate_lone_node_reads` for the UN deployment when
`true`."""


def duplicate_lone_node_reads_from_env(name: str) -> bool:
    """Read `GraphClient.duplicate_lone_node_reads` from environment variable `name`
    (`DUPLICATE_LONE_NODE_READS_ENV` or `UN_DUPLICATE_LONE_NODE_READS_ENV`).
    Missing, empty or `false` disables it. `true` enables it. Other values raise. Every builder of
    a client to that backend reads it here."""
    value = os.environ.get(name, "").strip().lower()
    if value in ("", "false"):
        return False
    if value == "true":
        return True
    raise ValueError(f"{name} must be true or false, got {value!r}")


UN_OBSERVATION_GET_URL_BUDGET_BYTES: Final[int] = 7_000
"""Query-string budget for UN observation GETs. The UN front door answers
HTTP 414 once the request line passes 8 KiB. On `/core/api/v2/observation`,
a query string of 8,151 bytes passes and one of 8,153 bytes fails."""

_UN_PROPERTY_PREFIX: Final[str] = "undata"

_RESOLVE_PATH: Final[str] = "/v2/resolve"


@dataclass(frozen=True, slots=True)
class IndicatorCandidate:
    """One candidate of an indicator `/v2/resolve` answer: its `dcid`, its `score`, its first
    `typeOf`, `None` where it names none or that first value is not a string, every string
    `typeOf` value in `types`, and the `sentence` its match came from."""

    dcid: str
    score: float
    type_of: str | None
    types: tuple[str, ...]
    sentence: str | None


def _type_of_values(raw_type_of: object) -> tuple[str, ...]:
    if isinstance(raw_type_of, list):
        return tuple(value for value in raw_type_of if isinstance(value, str))
    if isinstance(raw_type_of, str):
        return (raw_type_of,)
    return ()


def _first_type_of(raw_type_of: object) -> str | None:
    if isinstance(raw_type_of, list):
        first = raw_type_of[0] if raw_type_of else None
        return first if isinstance(first, str) else None
    if isinstance(raw_type_of, str):
        return raw_type_of
    return None


def _indicator_candidate(cand: object) -> IndicatorCandidate | None:
    """One candidate of a resolve answer, `None` for one with no dcid.

    Raises:
        ValueError: the candidate is not an object, its dcid is not a string, its score is
            missing, not a number or not finite, or its sentence is not a string.
    """
    if not isinstance(cand, dict):
        raise ValueError(f"graph resolve returned malformed body: candidate {cand!r}")
    dcid = cand.get("dcid")
    if not dcid:
        return None
    if not isinstance(dcid, str):
        raise ValueError(f"graph resolve candidate dcid is not a string: {dcid!r}")
    metadata = cand.get("metadata", {}) or {}
    if not isinstance(metadata, dict):
        raise ValueError(f"graph resolve candidate metadata is not a dict: {metadata!r}")
    raw_score = metadata.get("score")
    try:
        score = float(raw_score)  # ty: ignore[invalid-argument-type]
        if not math.isfinite(score):
            raise ValueError("score is not finite")
    except (TypeError, ValueError):
        raise ValueError(
            f"graph resolve candidate {dcid!r} has a missing/non-numeric score: {raw_score!r}"
        ) from None
    sentence = metadata.get("sentence")
    if sentence is not None and not isinstance(sentence, str):
        raise ValueError(
            f"graph resolve candidate {dcid!r} has a non-string sentence: {sentence!r}"
        )
    return IndicatorCandidate(
        dcid=dcid,
        score=score,
        type_of=_first_type_of(cand.get("typeOf")),
        types=_type_of_values(cand.get("typeOf")),
        sentence=sentence,
    )


def parse_indicator_candidates(
    body: dict, *, skip_invalid: bool = False
) -> list[IndicatorCandidate]:
    """Every candidate of every entity of a `resolve_indicators` answer, in the answer's order,
    skipping a candidate with no dcid, and with `skip_invalid` one that fails
    `_indicator_candidate`'s checks.

    Raises:
        ValueError: the body is not the resolve answer's shape, or, without `skip_invalid`, a
            candidate is invalid: not an object, a dcid that is not a string, a score missing,
            not a number or not finite, or a sentence that is not a string.
    """
    try:
        entities = body.get("entities", [])
        if not isinstance(entities, list):
            raise ValueError(f"graph resolve returned non-list entities: {entities!r}")
        result: list[IndicatorCandidate] = []
        for entity in entities:
            candidates = entity.get("candidates", [])
            if not isinstance(candidates, list):
                raise ValueError(f"graph resolve returned non-list candidates: {candidates!r}")
            for cand in candidates:
                try:
                    candidate = _indicator_candidate(cand)
                except ValueError:
                    if not skip_invalid:
                        raise
                    continue
                if candidate is not None:
                    result.append(candidate)
        return result
    except (AttributeError, TypeError) as exc:
        raise ValueError(f"graph resolve returned malformed body: {exc}") from exc


def is_un_dcid(dcid: str) -> bool:
    """Whether `dcid` is on the UN deployment: a node under `undata/`, or
    a UN property such as `undataAge`, which base Data Commons does not know."""
    return dcid.startswith(UN_ID_PREFIX) or (
        dcid.startswith(_UN_PROPERTY_PREFIX) and dcid[len(_UN_PROPERTY_PREFIX) :][:1].isupper()
    )


class _Unmirrored(Enum):
    """Why the catalogue tables cannot answer a fact for a dcid."""

    LIVE = "live"
    """The tables do not hold the dcid, so its backend is read."""
    OMITTED = "omitted"
    """The tables hold the dcid and it has no such fact, so the result leaves it out."""


_LIVE: Final = _Unmirrored.LIVE
_OMITTED: Final = _Unmirrored.OMITTED

_SERIES_ARC: Final[str] = "populationType"
_NAME_PROPERTIES: Final[tuple[str, str]] = ("name", "alternateName")
_TOPIC_MEMBER_ARC: Final[str] = "relevantVariable"
_TOPIC_TYPE: Final[str] = "Topic"


def _topic_arcs(leaves: Iterable[tuple[str, list[str]]]) -> dict:
    """A topic's arcs as the tables answer them: its type and its leaves, each with its
    types, as `relevantVariable` targets. The topic walk reaches the same leaves in one
    level."""
    return {
        "typeOf": {"nodes": [{"dcid": _TOPIC_TYPE}]},
        _TOPIC_MEMBER_ARC: {"nodes": [{"dcid": leaf, "types": types} for leaf, types in leaves]},
    }


def _types(arcs: Iterable[UnArc]) -> list[str]:
    return [arc.dcid for arc in arcs if arc.property == "typeOf" and arc.dcid is not None]


@dataclass(frozen=True, slots=True)
class _HeldRows:
    """The arc rows the tables have for a dcid, whose `->*` answer is `served_arcs` of them.
    With `absent_when_empty`, an answer with no arc reads as absent, `None`. With `shared`,
    the answer comes from the catalogue's memo of answers (`Catalogue.arc_answer`). Without
    it, the answer is built on each read and never enters that memo."""

    rows: tuple[UnArc, ...]
    absent_when_empty: bool
    shared: bool = True


def _table_entry(
    catalogue: Catalogue, dcid: str
) -> _HeldRows | Callable[[], dict] | _Unmirrored | None:
    """What the catalogue's tables have for a dcid's `->*` arcs, read without building its
    answer: the rows that answer it, a topic's answer to build, `None` for a dcid the tables
    record as absent, or `_LIVE` for a node without an entry (`_table_arcs`)."""
    if is_un_dcid(dcid):
        variable = catalogue.un_variable(dcid)
        if variable is not None:
            return _HeldRows(variable.arcs, absent_when_empty=False)
        un_leaves = catalogue.un_topic_leaves(dcid)
        if un_leaves is not None:
            return lambda: _topic_arcs(
                (leaf, _types(member.arcs))
                for leaf in un_leaves
                if (member := catalogue.un_variable(leaf)) is not None
            )
        return None if catalogue.superseded_by(dcid) is not None else _LIVE
    held = catalogue.held_arcs(dcid)
    if held is not None:
        return _HeldRows(held, absent_when_empty=True)
    walked = catalogue.walk_arcs(dcid)
    if walked is not None:
        return _HeldRows(walked, absent_when_empty=True, shared=False)
    leaves = catalogue.mixer_topic_leaves(dcid)
    if leaves is not None:
        return lambda: _topic_arcs(
            (leaf, _types(catalogue.held_arcs(leaf) or ())) for leaf in leaves
        )
    return _LIVE


def _table_arcs(catalogue: Catalogue, dcid: str) -> dict | _Unmirrored | None:
    """A dcid's `->*` arcs from the catalogue's tables, as `GraphClient.node_arcs_batch`
    returns them, read-only.

    Return the copied arcs of a UN variable, or `None` for a variable of an excluded
    indicator. The arc tables cover DFO and base variables, schema nodes, and resolver
    index nodes, including subjects the graph dropped. An empty entry returns `None`.
    `Catalogue.arc_answer` builds these answers once per catalogue build. For a node
    present only in the walk table, `Catalogue.walk_arcs` builds an answer on each
    read outside that memo: a member walk reads each subject once and the member caches
    (`dfo_data_tools.indexes.statvar_members.cache`) keep the walk's page and arcs, while the `Count_Person` walk
    alone adds about 3,800 answers, enough to evict from the memo's 8,192
    (`frozen_arcs.ARC_ANSWERS_HELD`) the cached family members a bind decodes next. A topic, UN
    or ours, has its type and its leaves as `relevantVariable` targets, and nothing else: a UN
    topic its admitted leaves, ours every leaf of the topic table. `_LIVE` for a dcid the
    tables do not have."""
    entry = _table_entry(catalogue, dcid)
    if isinstance(entry, _HeldRows):
        answer = catalogue.arc_answer(dcid, entry.rows) if entry.shared else served_arcs(entry.rows)
        return None if entry.absent_when_empty and not answer else answer
    return entry() if callable(entry) else entry


def arcs_mirrored(dcid: str, *, catalogue: Catalogue) -> bool:
    """Whether `catalogue`'s tables answer `dcid`'s `->*` arcs, so
    `OriginGraphClient.node_arcs_batch` reads it from neither backend. Builds no answer."""
    return _table_entry(catalogue, dcid) is not _LIVE


def mirrored_arcs(dcid: str, *, catalogue: Catalogue) -> dict | None:
    """`dcid`'s `->*` arcs as `catalogue`'s tables answer them, in the shape
    `GraphClient.node_arcs_batch` returns, or None when the tables record the dcid
    as absent or do not cover it. Reads no backend."""
    arcs = _table_arcs(catalogue, dcid)
    return None if isinstance(arcs, _Unmirrored) else arcs


def _table_exists(catalogue: Catalogue, dcid: str) -> bool | _Unmirrored:
    """Whether the tables have `dcid` present (`_table_arcs` is not `None`), read without
    building its answer, so an existence check does not keep any answer in `Catalogue.arc_answer`."""
    entry = _table_entry(catalogue, dcid)
    if isinstance(entry, _HeldRows):
        return not entry.absent_when_empty or serves_arcs(entry.rows)
    if isinstance(entry, _Unmirrored):
        return entry
    return entry is not None


def _table_arc_values(
    catalogue: Catalogue, dcid: str, properties: Sequence[str]
) -> dict[str, tuple[str, ...]] | _Unmirrored | None:
    """The named arcs of a dcid, as `GraphClient.node_arcs_many` returns them."""
    arcs = _table_arcs(catalogue, dcid)
    if arcs is None or isinstance(arcs, _Unmirrored):
        return arcs
    return parse_arcs(arcs, properties, mark_unresolved=True)


def _table_observation_properties(catalogue: Catalogue, dcid: str) -> tuple[str, ...] | _Unmirrored:
    arcs = _table_arc_values(catalogue, dcid, ("observationProperties",))
    if isinstance(arcs, _Unmirrored):
        return arcs
    if arcs is None:
        return ()
    return tuple(v for v in arcs["observationProperties"] if v != UNRESOLVED_NODE)


def _node_arcs(catalogue: Catalogue, dcid: str) -> tuple[UnArc, ...] | None:
    """The arc rows the tables have for `dcid` as a node: a UN variable's or an arc
    table's. `None` for a dcid with no entry in either."""
    if is_un_dcid(dcid):
        variable = catalogue.un_variable(dcid)
        return None if variable is None else variable.arcs
    return catalogue.held_arcs(dcid)


def _absent(catalogue: Catalogue, dcid: str) -> bool:
    """Whether the tables say `dcid` has no node to read: a UN variable of an
    excluded indicator."""
    return is_un_dcid(dcid) and catalogue.superseded_by(dcid) is not None


def _table_names(catalogue: Catalogue, dcid: str) -> tuple[str, ...] | _Unmirrored:
    """A stored node's `name` then `alternateName` values. The tables have one name of
    a node an arc names, so its names are read live."""
    arcs = _node_arcs(catalogue, dcid)
    if arcs is None:
        return () if _absent(catalogue, dcid) else _LIVE
    names = parse_arcs(wire_arcs(arcs), _NAME_PROPERTIES)
    return tuple(dict.fromkeys(name for prop in _NAME_PROPERTIES for name in names[prop]))


def _table_label(catalogue: Catalogue, dcid: str) -> str | _Unmirrored:
    """A dcid's label as `GraphClient.node_label` picks it: a stored node's
    `label_or_self_name`, the label the arc tables read for a node an arc of theirs names, or
    the name a UN arc naming the node includes."""
    arcs = _node_arcs(catalogue, dcid)
    if arcs is not None:
        names = [arc.value for arc in arcs if arc.property == "name" and arc.value]
        label = label_or_self_name(names, dcid)
        return _OMITTED if label is None else label
    if _absent(catalogue, dcid):
        return _OMITTED
    if is_un_dcid(dcid):
        node = catalogue.un_node(dcid)
        return node.name if node is not None and node.name else _LIVE
    if catalogue.arc_target(dcid) is None:
        return _LIVE
    return catalogue.arc_label(dcid) or _OMITTED


def _table_types(catalogue: Catalogue, dcid: str) -> tuple[str, ...] | _Unmirrored:
    """A dcid's distinct types in the graph's order, as `GraphClient.node_types_batch` reads
    them: a stored node's `typeOf` targets, `Topic` for a topic, or the type an arc naming the
    node includes. An arc of ours naming a node of several types includes them in no order the
    graph's `typeOf` read is known to share, so that node's types are read live."""
    arcs = _node_arcs(catalogue, dcid)
    if arcs is not None:
        return tuple(dict.fromkeys(_types(arcs))) or _OMITTED
    if is_un_dcid(dcid):
        if catalogue.un_topic_leaves(dcid) is not None:
            return (_TOPIC_TYPE,)
        if catalogue.superseded_by(dcid) is not None:
            return _OMITTED
        node = catalogue.un_node(dcid)
        return tuple(dict.fromkeys(node.types)) if node is not None and node.types else _LIVE
    if catalogue.mixer_topic_leaves(dcid) is not None:
        return (_TOPIC_TYPE,)
    target = catalogue.arc_target(dcid)
    return tuple(target.types) if target is not None and len(target.types) == 1 else _LIVE


def _table_type(catalogue: Catalogue, dcid: str) -> str | _Unmirrored:
    """A dcid's first type (`_table_types`), as `GraphClient.node_type` picks it."""
    types = _table_types(catalogue, dcid)
    return types if isinstance(types, _Unmirrored) else types[0]


def _table_subjects(
    catalogue: Catalogue, arcs: Sequence[tuple[str, str]], *, max_results: int
) -> SubjectPage | _Unmirrored:
    """The variables with every arc in `arcs`, pairs of property and target dcid, from
    the catalogue's UN tables, as `GraphClient.node_subjects` pages them.

    A `populationType` arc naming an indicator the tables have decides the read: every
    variable of that indicator is in the tables with all its arcs, so the subjects are the
    indicator's members with the other arcs too, in the tables' sorted order. More than
    `max_results` of them is a truncated page, at any indicator size. an indicator the registry
    excludes has no subjects. `_LIVE` when no arc names an indicator the tables know."""
    members: tuple[str, ...] = ()
    for prop, target in arcs:
        if prop != _SERIES_ARC:
            continue
        members = catalogue.un_series_members(target)
        if members:
            break
        if catalogue.un_excluded_series_name(target) is not None:
            return SubjectPage(dcids=(), truncated=False)
    if not members:
        return _LIVE
    wanted = set(arcs)
    held = [
        member
        for member in members
        if (variable := catalogue.un_variable(member)) is not None
        and wanted <= {(arc.property, arc.dcid) for arc in variable.arcs}
    ]
    return SubjectPage(dcids=tuple(held[:max_results]), truncated=len(held) > max_results)


def _walk_subjects(
    catalogue: Catalogue,
    dcid: str,
    *,
    property: str,
    filters: Mapping[str, str] | None,
    max_results: int,
) -> SubjectPage | None:
    """The reverse read the walk table stores for exactly `dcid`, `property` and `filters`,
    as `GraphClient.node_subjects` pages it: the stored page's first `max_results` subjects,
    truncated when the stored read was or when it has more. `None` when the table stores no
    such read or `max_results` passes the stored cap, since the subjects past the cap are
    unknown, and that read goes to our mixer. One INFO line, `origin_catalogue.walk_page`, logs
    each read served."""
    page = catalogue.walk_page(dcid, property=property, filters=filters)
    if page is None or max_results > page.cap:
        return None
    subjects = page.subjects[:max_results]
    truncated = page.truncated or len(page.subjects) > max_results
    logger.info(
        "origin_catalogue.walk_page dcid=%s filters=%d subjects=%d truncated=%s",
        dcid,
        len(filters or {}),
        len(subjects),
        truncated,
    )
    return SubjectPage(dcids=subjects, truncated=truncated)


class UnGeneration:
    """The UN backend's cache generation: the build id of the catalogue bound
    to the calling request, and the UTC date. The UN deployment exposes no
    serving revision, so a UN read is served from cache for at most the rest
    of its UTC day, and a new catalogue build starts afresh. A request bound
    to one build reads and writes only that build's entries, so one still
    running when a new build loads cannot seed its refused places into the
    new build's cache. `stamp` raises `CatalogueNotBound` when no catalogue
    is bound."""

    def __init__(self, *, today: Callable[[], date] | None = None) -> None:
        self._today = today if today is not None else lambda: datetime.now(UTC).date()
        self._registry = CacheRegistry()

    def stamp(self) -> GenerationStamp:
        build_id = current_catalogue().build_id
        return GenerationStamp(token=f"{build_id}+{self._today().isoformat()}")

    def register(
        self,
        name: str,
        *,
        stats: Callable[[], Mapping[str, int]],
        clear: Callable[[], None],
    ) -> RegistrationHandle:
        return self._registry.register(name, stats=stats, clear=clear)

    async def refresh_if_stale(self, *, timeout_s: float = 1.0) -> None:
        return None


class UnAvailabilityClient(Protocol):
    """The UN deployment's SDMX `/availability` read: a `dc_sdmx.SdmxClient` on the UN API
    root, typed here so this module stays free of `dc_sdmx`'s pyarrow dependency."""

    def availability_values(
        self,
        *,
        variables: Sequence[str],
        component: str,
        filters: Mapping[str, Any] | None = None,
        max_values: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
        read_seconds: float | None = None,
    ) -> list[str]: ...

    def source_key(self) -> str: ...

    def close(self) -> None: ...


def _subject_arcs(
    dcid: str, property: str, filters: Mapping[str, str] | None
) -> list[tuple[str, str]]:
    """Every `(property, value)` arc a reverse read includes: the lead under `property`, then
    each filter."""
    return [(property, dcid), *(filters or {}).items()]


class OriginGraphClient:
    """Routes reads between our mixer (`ours`) and the UN deployment (`un`)
    and admits every facet against the request's catalogue. Each backend
    owns its caches under its generation. Satisfies `GraphReader` and
    every method `search`'s `LiveGraphClient` delegates.

    `un_availability` reads the UN deployment's SDMX `/availability`, which places a UN
    variable for a request that names no place (`dfo_data_tools.materialise.reads.place_scope`). A client built
    without it serves no such request for a UN variable.

    Reads raise `CatalogueNotBound` when no catalogue is bound to the
    caller's context. Where both backends are read in one call, `max_bytes`
    caps each backend's read separately, and `node_arcs_many` and
    `node_arc_targets_many` give each backend the whole `individual_probe_budget`.
    """

    def __init__(
        self,
        *,
        ours: GraphClient,
        un: GraphClient,
        un_availability: UnAvailabilityClient | None = None,
    ) -> None:
        self._ours = ours
        self._un = un
        self._un_availability = un_availability

    def close(self) -> None:
        """Close both backends and the UN availability client. Safe to call more than once."""
        try:
            self._ours.close()
        finally:
            try:
                self._un.close()
            finally:
                if self._un_availability is not None:
                    self._un_availability.close()

    def generation_stamp(self) -> GenerationStamp:
        """Our mixer's generation stamp, read without I/O. The UN backend's caches key on
        `UnGeneration` instead."""
        return self._ours.generation_stamp()

    def source_key(self) -> str:
        """Both backends' API roots, ours first."""
        return f"{self._ours.source_key()}+{self._un.source_key()}"

    def mixer_graph(self) -> GraphClient:
        """Our mixer's client. A read through it skips this client's routing and the
        catalogue's tables, so its caller sends it only the dcids the mixer serves."""
        return self._ours

    def un_graph(self) -> GraphClient:
        """The UN deployment's client. A read through it skips this client's routing and
        the catalogue's `un_system_enabled` gate, so its caller checks the gate."""
        return self._un

    def un_availability(self) -> UnAvailabilityClient | None:
        """The UN deployment's `/availability` read, or `None` when this client was built
        without one. With the UN origin off, its places have no admitted facet."""
        return self._un_availability

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        """POST to our mixer."""
        return self._ours.post(path, payload, deadline=deadline)

    # -- node reads --

    def node_label(self, dcid: str) -> str | None:
        return self._route_one(
            current_catalogue(), dcid, _table_label, lambda backend: backend.node_label(dcid)
        )

    def node_type(self, dcid: str) -> str | None:
        return self._route_one(
            current_catalogue(), dcid, _table_type, lambda backend: backend.node_type(dcid)
        )

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_labels_batch(part),
            tables=_table_label,
        )

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_types_batch(part),
            tables=_table_types,
        )

    def node_arcs(self, dcid: str) -> dict | None:
        return self._route_one(
            current_catalogue(), dcid, _table_arcs, lambda backend: backend.node_arcs(dcid)
        )

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_arcs_batch(part, deadline=deadline),
            disabled=lambda: None,
            tables=_table_arcs,
        )

    def exists(self, dcid: str) -> bool:
        return bool(
            self._route_one(
                current_catalogue(), dcid, _table_exists, lambda backend: backend.exists(dcid)
            )
        )

    def exists_batch(self, dcids: list[str]) -> set[str]:
        catalogue = current_catalogue()
        ours, un = self._split(catalogue, dcids)
        held = {dcid: _table_exists(catalogue, dcid) for dcid in (*ours, *un)}
        ours = [dcid for dcid in ours if held[dcid] is _LIVE]
        un = [dcid for dcid in un if held[dcid] is _LIVE]
        found_ours, found_un = self._read_both(
            (lambda: self._ours.exists_batch(ours)) if ours else None,
            (lambda: self._un.exists_batch(un)) if un else None,
        )
        mirrored = {dcid for dcid, answer in held.items() if answer is True}
        return (found_ours or set()) | (found_un or set()) | mirrored

    def node_arc_values(
        self, dcid: str, *, properties: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        def tables(catalogue: Catalogue, dcid: str) -> dict[str, tuple[str, ...]] | _Unmirrored:
            arcs = _table_arcs(catalogue, dcid)
            if isinstance(arcs, _Unmirrored):
                return arcs
            return parse_arcs(arcs or {}, properties)

        found = self._route_one(
            current_catalogue(),
            dcid,
            tables,
            lambda backend: backend.node_arc_values(dcid, properties=properties),
        )
        return dict.fromkeys(properties, ()) if found is None else found

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_arcs_many(
                part,
                properties=properties,
                individual_probe_budget=individual_probe_budget,
                deadline=deadline,
            ),
            disabled=lambda: None,
            tables=lambda catalogue, dcid: _table_arc_values(catalogue, dcid, properties),
        )

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = 0,
        cached: bool = True,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Each backend's `node_arc_targets_many` of its dcids, each backend given the whole
        `individual_probe_budget`. The catalogue's tables have no target names, so every dcid
        is read live."""
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_arc_targets_many(
                part,
                properties=properties,
                individual_probe_budget=individual_probe_budget,
                cached=cached,
                deadline=deadline,
            ),
            disabled=lambda: None,
        )

    def node_all_arc_targets_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Each backend's `node_all_arc_targets_many` of its dcids. Every dcid is read live,
        as `node_arc_targets_many` reads it."""
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_all_arc_targets_many(part, deadline=deadline),
            disabled=lambda: None,
        )

    def arcs_complete(self, dcid: str) -> bool:
        """Whether the bound catalogue's tables answer `dcid`'s arcs (`arcs_mirrored`), so a
        read of them drops none (`statvar_members.CompleteArcReads`)."""
        return arcs_mirrored(dcid, catalogue=current_catalogue())

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_names_many(part, deadline=deadline),
            disabled=tuple,
            tables=_table_names,
        )

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        """A read naming an indicator the catalogue's UN tables have, as the lead under
        `populationType` or as that filter's value, is answered from the tables
        (`_table_subjects`) and sends the UN deployment nothing. A read for our mixer that the
        catalogue's walk table stores, the same `dcid`, `property` and exactly the same
        `filters`, is answered from the stored page (`_walk_subjects`) while `max_results` is
        at most the page's cap, and sends our mixer nothing.

        Any other read routes on every name it includes: the lead, the property, and each filter's
        property and value. A subject with an arc to a UN node lives only on the UN
        deployment, so one UN name anywhere sends the read there, in any filter order. The
        UN deployment also has the base vocabulary a UN `StatVar` points at (`value`,
        `measuredValue`), so a UN population type filtered beside those matches there. A read
        that also names a node only our graph has matches no subject on either graph and
        returns the UN deployment's empty page."""
        catalogue = current_catalogue()
        arcs = _subject_arcs(dcid, property, filters)
        held = _table_subjects(catalogue, arcs, max_results=max_results)
        if not isinstance(held, _Unmirrored):
            return held
        backend = self._subjects_backend(catalogue, arcs)
        if backend is None:
            return SubjectPage(dcids=(), truncated=False)
        if backend is self._ours:
            stored = _walk_subjects(
                catalogue, dcid, property=property, filters=filters, max_results=max_results
            )
            if stored is not None:
                return stored
        return backend.node_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )

    def node_arc_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> ArcSubjectPage:
        """`node_subjects` with each subject's names and declaring provenances, routed
        on every name the read includes as `node_subjects` routes a read its tables do not
        answer. The catalogue's tables have no subject names or provenances, so every read is
        live, and one that needs the UN deployment with the UN off returns an empty page, as
        `node_subjects` does, since the UN origin off has nothing to list."""
        backend = self._subjects_backend(
            current_catalogue(), _subject_arcs(dcid, property, filters)
        )
        if backend is None:
            return ArcSubjectPage(subjects=(), truncated=False)
        return backend.node_arc_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )

    def node_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[str, ...], SubjectsCoverageFlag]]:
        """A UN `property` sends every lead to the UN. Any other property routes leads by
        dcid, and under `populationType` a lead the catalogue's UN tables know as an indicator is
        answered from them (`_table_subjects`)."""
        catalogue = current_catalogue()

        def read(
            backend: GraphClient, part: list[str]
        ) -> dict[str, tuple[tuple[str, ...], SubjectsCoverageFlag]]:
            return backend.node_subjects_many(
                part, property=property, max_results=max_results, deadline=deadline
            )

        def disabled() -> tuple[tuple[str, ...], SubjectsCoverageFlag]:
            return ((), "complete")

        def tables(
            catalogue: Catalogue, dcid: str
        ) -> tuple[tuple[str, ...], SubjectsCoverageFlag] | _Unmirrored:
            page = _table_subjects(catalogue, [(property, dcid)], max_results=max_results)
            if isinstance(page, _Unmirrored):
                return page
            return (page.dcids, "capped" if page.truncated else "complete")

        return self._route_subjects_many(
            catalogue,
            dcids,
            property=property,
            read=read,
            disabled=disabled,
            tables=tables if property == _SERIES_ARC else None,
        )

    def node_arc_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]]:
        """`node_subjects_many` with each subject's names and declaring provenances,
        with leads routed as `node_subjects_many` routes its live reads. The catalogue's tables
        have no subject names or provenances, so every lead is read live, and a lead that needs
        the UN deployment with the UN off answers no subjects, `"complete"`, as
        `node_subjects_many` does."""

        def read(
            backend: GraphClient, part: list[str]
        ) -> dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]]:
            return backend.node_arc_subjects_many(
                part, property=property, max_results=max_results, deadline=deadline
            )

        def disabled() -> tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]:
            return ((), "complete")

        return self._route_subjects_many(
            current_catalogue(), dcids, property=property, read=read, disabled=disabled
        )

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_observation_properties_batch(part),
            disabled=tuple,
            tables=_table_observation_properties,
        )

    def enum_members(self, property_dcid: str) -> list[str]:
        """Routes on the property: UN properties enumerate on the UN deployment."""
        backend = self._backend(current_catalogue(), property_dcid)
        return [] if backend is None else backend.enum_members(property_dcid)

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]:
        return self._ours.resolve_by_arc(names, arc=arc, deadline=deadline)

    def resolve_indicators(
        self, query: str, *, target: str, un: bool = False, deadline: float | None = None
    ) -> dict:
        """POST one `/v2/resolve` with the indicator resolver and `target` for `query`, to our
        mixer or, with `un`, to the UN deployment, and return the body. With the UN origin
        off, a UN resolve sends nothing and does not return any entities."""
        backend = self._backend(current_catalogue(), UN_ID_PREFIX) if un else self._ours
        if backend is None:
            return {"entities": []}
        return backend.post(
            _RESOLVE_PATH,
            {"nodes": [query], "resolver": "indicator", "target": target},
            deadline=deadline,
        )

    def child_places_batch(
        self, parent_dcids: Sequence[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        return self._ours.child_places_batch(parent_dcids, child_type, deadline=deadline)

    def child_dcids(self, parent_dcid: str) -> list[str]:
        return self._ours.child_dcids(parent_dcid)

    def currency_units(self, *, deadline: float | None = None) -> dict[str, str]:
        return self._ours.currency_units(deadline=deadline)

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None:
        """The default `stat_var` declares for `axis` on its `DEFAULT_FACET_ARCS` arc
        (`dc_graph.declared_facet_policy`), read through `node_arc_values`. A variable the
        catalogue's tables have answers with no graph request, and any other reads its
        backend. Every DFO, base and UN variable listed by the catalogue is known present."""
        arc = DEFAULT_FACET_ARCS.get(axis)
        if arc is None:
            return None
        dcid = stat_var.removeprefix("dcid:")
        refs = self.node_arc_values(dcid, properties=[arc])[arc]
        return declared_facet_policy(dcid, arc=arc, refs=refs)

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, FacetDefaultPolicy]]:
        """The defaults each of `stat_vars`, bare dcids, declares
        (`dc_graph.declared_facet_policies`), read through one `node_arcs_batch`. The
        variables the catalogue's tables have answer with no graph request, and the rest go
        to their backend in one batch by `deadline`."""
        dcids = list(dict.fromkeys(stat_vars))
        return declared_facet_policies(self.node_arcs_batch(dcids, deadline=deadline))

    # -- facet reads, admitted --

    def observation_facets(
        self, *, stat_var: str, entity: str, needs_dates: bool = False
    ) -> list[Facet]:
        return (
            self.observation_facets_batch([stat_var], [entity], needs_dates)
            .get(stat_var, {})
            .get(entity, [])
        )

    def observation_facets_batch(
        self,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        """Admitted facets for every pair, through each backend's observation cache."""
        return self._admitted_facets(
            current_catalogue(),
            stat_vars,
            entities,
            lambda backend, part, domains: backend.observation_facets_batch(
                part, entities, needs_dates, max_bytes=max_bytes, domains=domains, deadline=deadline
            ),
        )

    def observation_read_groups(
        self, stat_vars: Sequence[str], entities: Sequence[str], needs_dates: bool = False
    ) -> list[list[str]]:
        """`stat_vars` split, in order, into the groups an `observation_facets_batch` read of
        them at `entities` sends apart: a new group starts at each `StatVar` that starts a
        request group of the UN backend, which reads by GET under a URL budget
        (`GraphClient.observation_read_groups`). Our mixer names every `StatVar` of a read in
        one POST, so a read naming none of the UN's admitted variables is one group. A
        caller that may stop reading early reads a group at a time."""
        if not stat_vars:
            return []
        catalogue = current_catalogue()
        _, un = self._split_variables(catalogue, stat_vars)
        if not un:
            return [list(stat_vars)]
        un_groups = self._un_observations(catalogue).observation_read_groups(
            un, entities, needs_dates
        )
        starts = {group[0] for group in un_groups[1:]}
        groups: list[list[str]] = [[]]
        for stat_var in stat_vars:
            if stat_var in starts:
                groups.append([])
            groups[-1].append(stat_var)
        return groups

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        return self._admitted_facets(
            current_catalogue(),
            stat_vars,
            entities,
            lambda backend, part, domains: backend.observation_facets_batch_many(
                stat_vars=part,
                entities=entities,
                needs_dates=needs_dates,
                deadline=deadline,
                max_bytes=max_bytes,
                domains=domains,
            ),
        )

    def variable_facets_batch(
        self,
        *,
        stat_var: str,
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
    ) -> dict[str, list[Facet]]:
        return self.observation_facets_batch_many(
            stat_vars=[stat_var], entities=entities, needs_dates=needs_dates, deadline=deadline
        ).get(stat_var, {})

    def un_observation_reader(self) -> Self:
        """This client: its `observation_facets_batch` reads UN rows from the UN deployment."""
        return self

    def withheld_at(
        self,
        variables: Sequence[str],
        entities: Sequence[str],
        *,
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Per entity, in input order, the provenances with data for a pair of one of
        `variables` and that entity where the catalogue admits none of the pair's facets, in
        first-occurrence order over variables. An entity where every pair with data has an
        admitted facet is absent: its data serves, so nothing is withheld there.

        One read per backend with no domain filter, bounded by `deadline` and `max_bytes`
        (each backend's read separately). UN variables read the UN deployment, and read
        nothing with the UN origin off. A UN variable of an indicator the registry excludes is
        admitted under no provenance, so every provenance with data for it is named. A UN
        variable the catalogue's UN tables do not have is not read. Under a source scope
        (`Catalogue.scope`) a provenance outside it is not named, since the request left it
        out and it withholds nothing."""
        catalogue = current_catalogue()
        if not entities:
            return {}
        ours, un = self._split_variables(catalogue, variables)
        excluded = [
            variable
            for variable in self._split(catalogue, variables)[1]
            if catalogue.superseded_by(variable) is not None
        ]
        un = [*un, *excluded]

        def read(reader: GraphClient, part: list[str]) -> dict[str, dict[str, list[Facet]]]:
            return reader.observation_facets_batch(
                part, entities, max_bytes=max_bytes, deadline=deadline
            )

        from_ours, from_un = self._read_both(
            (lambda: read(self._ours, ours)) if ours else None,
            (
                lambda: self._read_un_observations(
                    catalogue, un, entities, lambda backend: read(backend, un), alongside=bool(ours)
                )
            )
            if un
            else None,
        )
        facets = {**(from_ours or {}), **(from_un or {})}
        scope = catalogue.scope
        withheld: dict[str, tuple[str, ...]] = {}
        for entity in dict.fromkeys(entities):
            held: dict[str, None] = {}
            for variable in dict.fromkeys(variables):
                provenances = [
                    provenance_id
                    for facet in facets.get(variable, {}).get(entity, [])
                    if (provenance_id := facet.provenance_id) is not None
                    and (scope is None or provenance_id in scope)
                ]
                if variable in excluded or not catalogue.admit_series(provenances).admitted:
                    held.update(dict.fromkeys(provenances))
            if held:
                withheld[entity] = tuple(held)
        return withheld

    def withheld_provenances(
        self,
        variables: Sequence[str],
        entities: Sequence[str],
        *,
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> tuple[str, ...]:
        """`withheld_at`'s provenances over every entity, in first-occurrence order."""
        by_entity = self.withheld_at(variables, entities, deadline=deadline, max_bytes=max_bytes)
        return tuple(
            dict.fromkeys(provenance for held in by_entity.values() for provenance in held)
        )

    # -- presence --

    def entities_with_data(
        self, variable_dcids: list[str], entity_dcids: list[str], *, max_bytes: int | None = None
    ) -> list[str]:
        """Entities where any of the variables has admitted data, in input order.

        A base variable answers places in the catalogue's scan set from the
        variable table and reads the rest live. A DFO variable answers the
        places the table lists for it, when base Data Commons also has it,
        and reads every other place live, since the table lists only base
        data. Both live reads select admitted facets, so a place whose only
        data comes from a non-admitted provenance does not count. Under a source
        scope (`Catalogue.scope`) every place is read live, since the variable
        table does not say which provenance has a variable where, and so is
        every place of a variable whose unit the catalogue has
        (`UnitHold.stat_vars`), since it does not say in which unit. A UN
        variable reads from the UN. Reads run cheapest first and stop once
        every entity has data. `max_bytes` caps each read.
        """
        catalogue = current_catalogue()
        if not variable_dcids or not entity_dcids:
            return []
        dfo, base, un = self._by_origin(catalogue, variable_dcids)
        live_base, table_base = _split_live(catalogue, base)
        wanted = list(dict.fromkeys(entity_dcids))
        off_scan = [entity for entity in wanted if not catalogue.is_scan_place(entity)]
        present = set(wanted).intersection(
            place for variable in (*base, *dfo) for place in _scan_places(catalogue, variable)
        )

        def missing(entities: list[str]) -> list[str]:
            return [entity for entity in entities if entity not in present]

        def admitted(variables: list[str], entities: list[str]) -> None:
            by_variable = self._facet_presence(
                catalogue, self._ours, variables, entities, catalogue.mixer_domains, max_bytes
            )
            present.update(entity for entities in by_variable.values() for entity in entities)

        if dfo and (rest := missing(wanted)):
            admitted(dfo, rest)
        if live_base and (rest := missing(wanted)):
            admitted(live_base, rest)
        if table_base and (rest := missing(off_scan)):
            admitted(table_base, rest)
        if un and (rest := missing(wanted)):
            by_variable = self._read_un_observations(
                catalogue,
                un,
                rest,
                lambda backend: self._facet_presence(catalogue, backend, un, rest, None, max_bytes),
                alongside=bool(dfo or base),
            )
            present.update(entity for entities in by_variable.values() for entity in entities)
        return [entity for entity in entity_dcids if entity in present]

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        """Entities with admitted data per variable, in input order, by the
        rules of `entities_with_data`. Every read takes `deadline`."""
        catalogue = current_catalogue()
        if not variable_dcids or not entity_dcids:
            return {}
        dfo, base, un = self._by_origin(catalogue, variable_dcids)
        live_base, table_base = _split_live(catalogue, base)
        present: dict[str, set[str]] = {variable: set() for variable in variable_dcids}
        for variable in (*base, *dfo):
            present[variable].update(_scan_places(catalogue, variable))
        wanted = list(dict.fromkeys(entity_dcids))
        off_scan = [entity for entity in wanted if not catalogue.is_scan_place(entity)]
        reads: list[Mapping[str, Sequence[str]]] = []
        if dfo:
            reads.append(
                self._facet_presence(
                    catalogue, self._ours, dfo, wanted, catalogue.mixer_domains, None, deadline
                )
            )
        for variables, entities in ((live_base, wanted), (table_base, off_scan)):
            if variables and entities:
                reads.append(
                    self._facet_presence(
                        catalogue,
                        self._ours,
                        variables,
                        entities,
                        catalogue.mixer_domains,
                        None,
                        deadline,
                    )
                )
        if un:
            reads.append(
                self._read_un_observations(
                    catalogue,
                    un,
                    wanted,
                    lambda backend: self._facet_presence(
                        catalogue, backend, un, wanted, None, None, deadline
                    ),
                    alongside=bool(dfo or base),
                )
            )
        for read in reads:
            for variable, entities in read.items():
                present[variable].update(entities)
        return {
            variable: [entity for entity in entity_dcids if entity in present[variable]]
            for variable in variable_dcids
        }

    def un_blocked_places(self) -> frozenset[str]:
        """Places the UN front door refuses to have named in an observation GET: those the
        request's catalogue build found, and those UN reads have met since under the UN
        backend's current generation. UN reads leave them out and answer them empty, so an
        answer whose UN reads named one should say the UN could not serve it there."""
        return self._un_observations(current_catalogue()).blocked_observation_entities()

    # -- caches --

    def stats(self) -> Mapping[str, int]:
        """Our backend's counters, and the UN backend's prefixed `un_`."""
        return {**self._ours.stats(), **{f"un_{k}": v for k, v in self._un.stats().items()}}

    def clear(self) -> None:
        self._ours.clear()
        self._un.clear()

    # -- routing --

    def _backend(self, catalogue: Catalogue, *dcids: str) -> GraphClient | None:
        """The backend for a read naming `dcids`, or `None` for a UN read with the UN off."""
        if not any(is_un_dcid(dcid) for dcid in dcids):
            return self._ours
        return self._un if catalogue.un_system_enabled else None

    def _subjects_backend(
        self, catalogue: Catalogue, arcs: Sequence[tuple[str, str]]
    ) -> GraphClient | None:
        """The backend for a reverse read including `arcs`, chosen from every property and value
        they name, so one UN name anywhere sends the read to the UN deployment."""
        return self._backend(catalogue, *(name for arc in arcs for name in arc))

    def _route_subjects_many[V](
        self,
        catalogue: Catalogue,
        dcids: Sequence[str],
        *,
        property: str,
        read: Callable[[GraphClient, list[str]], Mapping[str, V]],
        disabled: Callable[[], V],
        tables: Callable[[Catalogue, str], V | _Unmirrored] | None = None,
    ) -> dict[str, V]:
        """Route a batched reverse read. A UN `property` sends every distinct lead to the UN
        deployment, or answers each `disabled()` with the UN off. Any other property routes the
        leads by dcid through `_route_many`, with `tables` answering the leads they contain."""
        if is_un_dcid(property):
            unique = list(dict.fromkeys(dcids))
            if not catalogue.un_system_enabled:
                return {dcid: disabled() for dcid in unique}
            return dict(read(self._un, unique)) if unique else {}
        return self._route_many(catalogue, dcids, read, disabled=disabled, tables=tables)

    def _un_observations(self, catalogue: Catalogue) -> GraphClient:
        """The UN backend for an observation read, seeded with the places the catalogue build
        found the UN front door refuses, so no read pays to find them again. A place refused
        since the build is found by the backend's bisection."""
        self._un.seed_blocked_observation_entities(catalogue.un_blocked_places)
        return self._un

    def _read_un_observations[V](
        self,
        catalogue: Catalogue,
        variables: Sequence[str],
        entities: Sequence[str],
        read: Callable[[GraphClient], Mapping[str, V]],
        *,
        alongside: bool,
    ) -> Mapping[str, V]:
        """Run one UN observation read of `variables` at `entities`, and note those the UN
        front door refuses for the caller's `recording_un_blocked_places` record.

        `alongside` says the caller's read also names our variables. Then a `GraphReadError`
        (a deadline included, a byte cap excluded) joins the caller's record as an
        `UnReadFailure` and the UN part reads as empty, so our part still serves. With no
        record bound, or with `alongside` false, it raises."""
        backend = self._un_observations(catalogue)
        try:
            result = read(backend)
        except GraphReadError as exc:
            if not record_un_read_failure(
                exc, variables=variables, places=entities, alongside_ours=alongside
            ):
                raise
            result = {}
        blocked = backend.blocked_observation_entities()
        note_un_blocked_places(entity for entity in entities if entity in blocked)
        return result

    def _split(self, catalogue: Catalogue, dcids: Sequence[str]) -> tuple[list[str], list[str]]:
        """Distinct dcids for our mixer and for the UN, in input order. UN
        dcids are left out when the UN origin is off."""
        ours: list[str] = []
        un: list[str] = []
        for dcid in dict.fromkeys(dcids):
            (un if is_un_dcid(dcid) else ours).append(dcid)
        return ours, un if catalogue.un_system_enabled else []

    def _split_variables(
        self, catalogue: Catalogue, variables: Sequence[str]
    ) -> tuple[list[str], list[str]]:
        """Distinct variables whose observations our mixer and the UN serve,
        in input order. A UN variable the catalogue does not admit is left
        out: one of an excluded indicator, one the UN tables do not have, and
        every one with the UN origin off."""
        ours, un = self._split(catalogue, variables)
        return ours, [v for v in un if UN_SYSTEM in catalogue.data_commons(v)]

    def _route_one[V](
        self,
        catalogue: Catalogue,
        dcid: str,
        tables: Callable[[Catalogue, str], V | _Unmirrored],
        read: Callable[[GraphClient], V],
    ) -> V | None:
        """One dcid's fact: from the catalogue's tables where they have it,
        else from its backend. `None` for a UN dcid with the UN off and for a
        fact the tables say the node lacks."""
        backend = self._backend(catalogue, dcid)
        if backend is None:
            return None
        answer = tables(catalogue, dcid)
        if answer is _OMITTED:
            return None
        if not isinstance(answer, _Unmirrored):
            return answer
        return read(backend)

    def _route_many[V](
        self,
        catalogue: Catalogue,
        dcids: Sequence[str],
        read: Callable[[GraphClient, list[str]], Mapping[str, V]],
        *,
        disabled: Callable[[], V] | None = None,
        tables: Callable[[Catalogue, str], V | _Unmirrored] | None = None,
    ) -> dict[str, V]:
        """Read each backend's dcids and merge in first-occurrence input
        order. A dcid `tables` answers is read from neither backend, and one
        they answer `_OMITTED` is left out. With the UN off, UN dcids map to
        `disabled()`, or are left out when `disabled` is `None`, as the
        backend leaves out a dcid absent from it."""
        ours, un = self._split(catalogue, dcids)
        mirrored: dict[str, V] = {}
        if tables is not None:
            answers = {dcid: tables(catalogue, dcid) for dcid in (*ours, *un)}
            mirrored = {
                dcid: answer
                for dcid, answer in answers.items()
                if not isinstance(answer, _Unmirrored)
            }
            ours = [dcid for dcid in ours if answers[dcid] is _LIVE]
            un = [dcid for dcid in un if answers[dcid] is _LIVE]
        from_ours, from_un = self._read_both(
            (lambda: read(self._ours, ours)) if ours else None,
            (lambda: read(self._un, un)) if un else None,
        )
        merged = {**(from_ours or {}), **(from_un or {}), **mirrored}
        result: dict[str, V] = {}
        for dcid in dict.fromkeys(dcids):
            if dcid in merged:
                result[dcid] = merged[dcid]
            elif disabled is not None and is_un_dcid(dcid) and not catalogue.un_system_enabled:
                result[dcid] = disabled()
        return result

    def _read_both[A, B](
        self, ours: Callable[[], A] | None, un: Callable[[], B] | None
    ) -> tuple[A | None, B | None]:
        """Run each present half. When both are, the UN half runs on a worker
        thread under a copy of the caller's context while ours runs here."""
        if ours is None or un is None:
            return (None if ours is None else ours(), None if un is None else un())
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="origin-un") as pool:
            context = contextvars.copy_context()
            future: Future[B] = pool.submit(lambda: context.run(un))
            from_ours = ours()
            return from_ours, future.result()

    def _admitted_facets(
        self,
        catalogue: Catalogue,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        read: Callable[
            [GraphClient, list[str], tuple[str, ...] | None],
            Mapping[str, Mapping[str, list[Facet]]],
        ],
    ) -> dict[str, dict[str, list[Facet]]]:
        """Read facets from each backend, our mixer under the catalogue's
        domain filter and the UN under none, and admit each pair's facets.
        Every requested pair maps to a list, an empty one for a UN variable
        the catalogue does not admit, which is not read."""
        if not stat_vars or not entities:
            return {}
        ours, un = self._split_variables(catalogue, stat_vars)
        from_ours, from_un = self._read_both(
            (lambda: read(self._ours, ours, catalogue.mixer_domains)) if ours else None,
            (
                lambda: self._read_un_observations(
                    catalogue,
                    un,
                    entities,
                    lambda backend: read(backend, un, None),
                    alongside=bool(ours),
                )
            )
            if un
            else None,
        )
        merged = {**(from_ours or {}), **(from_un or {})}
        return {
            stat_var: {
                entity: admit_facets(
                    catalogue,
                    merged.get(stat_var, {}).get(entity, []),
                    stat_var=stat_var,
                    entity=entity,
                )
                for entity in entities
            }
            for stat_var in stat_vars
        }

    def _facet_presence(
        self,
        catalogue: Catalogue,
        backend: GraphClient,
        variables: Sequence[str],
        entities: Sequence[str],
        domains: tuple[str, ...] | None,
        max_bytes: int | None,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        """Entities per variable where an admitted facet has data, from one
        uncached facet read under `deadline`."""
        facets = backend.observation_facets_batch_many(
            stat_vars=variables,
            entities=entities,
            max_bytes=max_bytes,
            domains=domains,
            deadline=deadline,
        )
        return {
            variable: [
                entity
                for entity in entities
                if admit_facets(
                    catalogue,
                    facets.get(variable, {}).get(entity, []),
                    stat_var=variable,
                    entity=entity,
                )
            ]
            for variable in variables
        }

    @staticmethod
    def _by_origin(
        catalogue: Catalogue, variables: Sequence[str]
    ) -> tuple[list[str], list[str], list[str]]:
        """Distinct variables split into DFO, base and UN, in input order.
        A variable in the DFO variable set is DFO. A UN variable the
        catalogue does not admit is left out, as every one is with the UN
        origin off."""
        dfo: list[str] = []
        base: list[str] = []
        un: list[str] = []
        for variable in dict.fromkeys(variables):
            origins = catalogue.data_commons(variable)
            if is_un_dcid(variable):
                if catalogue.un_system_enabled and UN_SYSTEM in origins:
                    un.append(variable)
            elif DFO in origins:
                dfo.append(variable)
            else:
                base.append(variable)
        return dfo, base, un


def _reads_live(catalogue: Catalogue, variable: str) -> bool:
    """Whether `variable` is read live at every place: the variable table has no
    provenance and no unit, so a catalogue under a source scope, or with `variable`'s unit
    (`UnitHold.stat_vars`), cannot read its presence from it."""
    hold = catalogue.unit_hold
    return catalogue.scope is not None or (hold is not None and variable in hold.stat_vars)


def _split_live(catalogue: Catalogue, variables: Sequence[str]) -> tuple[list[str], list[str]]:
    """`variables` split into those read live at every place (`_reads_live`) and those whose
    presence at a scan place the variable table answers, in input order."""
    live = [variable for variable in variables if _reads_live(catalogue, variable)]
    return live, [variable for variable in variables if variable not in live]


def _scan_places(catalogue: Catalogue, variable: str) -> tuple[str, ...]:
    """The scan places the variable table has `variable` at, none for a variable read live
    (`_reads_live`)."""
    return () if _reads_live(catalogue, variable) else (catalogue.base_places(variable) or ())


def admit_facets(
    catalogue: Catalogue, facets: Sequence[Facet], *, stat_var: str, entity: str
) -> list[Facet]:
    """The facets of `stat_var` at `entity` that `catalogue` admits, in input order, DFO's
    and base's alike, each one stating no unit in the unit its `statType` fixes
    (`stated_unit_of_variable`). A facet with no provenance is dropped. With a unit filter
    (`Catalogue.unit_hold`) only the facets that pass admission and the unit filter are, and a
    pair the unit filter leaves with none of the admitted ones is recorded
    (`context.note_unit_emptied`)."""
    admitted = set(
        catalogue.admit_series(
            facet.provenance_id for facet in facets if facet.provenance_id is not None
        ).admitted
    )
    kept = [facet for facet in facets if facet.provenance_id in admitted]
    if any(facet.unit is None for facet in kept):
        kept = with_stated_unit(kept, stated_unit_of_variable(catalogue, stat_var))
    return held_facets(catalogue.unit_hold, kept, stat_var=stat_var, entity=entity)


def stated_unit_of_variable(catalogue: Catalogue, stat_var: str) -> str | None:
    """The unit `stat_var`'s `statType`, as `catalogue`'s arc tables state it (`_table_arcs`),
    fixes for a facet stating none (`stat_type_units.unit_for_stat_type`). `None` for a
    variable the tables do not list, which is read live and so has no `statType` in hand, and
    for one whose `statType` fixes no unit."""
    arcs = _table_arcs(catalogue, stat_var)
    if arcs is None or isinstance(arcs, _Unmirrored):
        return None
    stat_types = parse_arcs(arcs, ("statType",)).get("statType", ())
    return unit_for_stat_type(stat_types[0] if stat_types else None)


def held_facets(
    hold: UnitHold | None, facets: Sequence[Facet], *, stat_var: str, entity: str
) -> list[Facet]:
    """The facets of `stat_var` at `entity` that `hold` keeps, in input order, all of them
    with no unit filter or for a `StatVar` it does not restrict (`UnitHold.stat_vars`). A pair
    with facets all excluded by the unit filter is recorded (`context.note_unit_emptied`)."""
    if hold is None or not facets or stat_var not in hold.stat_vars:
        return list(facets)
    held = hold.admit(stat_var, entity, facets)
    if not held:
        note_unit_emptied(stat_var, entity)
    return held


LABEL_TYPE_CACHE_SIZE: Final[int] = 50_000
"""The label entries, and the type entries, an origin client keeps, enough for the deployment's
referenced dcids. Search and the Datasets API size their clients from these four constants."""

ARCS_CACHE_SIZE: Final[int] = 4096
"""`node_arcs` entries, keyed by dcid."""

OBS_PROPERTIES_CACHE_SIZE: Final[int] = 5000
"""`node_observation_properties_batch` entries, kept apart from the full-arc cache."""

OBS_CACHE_SIZE: Final[int] = 512
"""Observation-facet entries, keyed by (stat_var, entity, needs_dates)."""


class GraphClientOptions(TypedDict, total=False):
    """`dc_graph.GraphClient` settings shared by both backends. An omitted
    key keeps `GraphClient`'s default."""

    timeout: float
    transport: httpx.BaseTransport
    user_agent: str
    max_attempts: int
    timer: Callable[[], float]
    node_arc_call_concurrency: int
    node_arc_total_concurrency: int
    label_cache_size: int
    type_cache_size: int
    arcs_cache_size: int
    obs_properties_cache_size: int
    observation_properties_flight_timeout_s: float
    obs_cache_size: int
    single_value_cache_enabled: bool
    read_error_cls: ReadErrorFactory
    deadline_error_cls: ReadErrorFactory
    cap_error_cls: CapErrorFactory


def build_graph_client(
    *,
    base_url: str,
    token: str | None,
    generation: GenerationProvider = UNKNOWN_GENERATION,
    un_base_url: str = UN_BASE_URL,
    un_observation_get_url_budget_bytes: int = UN_OBSERVATION_GET_URL_BUDGET_BYTES,
    un_availability: UnAvailabilityClient | None = None,
    duplicate_lone_node_reads: bool | None = None,
    un_duplicate_lone_node_reads: bool | None = None,
    **options: Unpack[GraphClientOptions],
) -> OriginGraphClient:
    """Build the origin client. `base_url` and `token` address our mixer,
    whose caches key on `generation`. The UN backend does not send any token, reads
    observations by GET under `un_observation_get_url_budget_bytes`, and
    keys its caches on `UnGeneration`, the request's bound build and the UTC
    date. `un_availability` is the UN deployment's SDMX client, which the
    client closes with its backends. `duplicate_lone_node_reads` and
    `un_duplicate_lone_node_reads` set each backend's `GraphClient` setting of that name, read
    from `DUPLICATE_LONE_NODE_READS_ENV` and `UN_DUPLICATE_LONE_NODE_READS_ENV` when `None`."""
    if duplicate_lone_node_reads is None:
        duplicate_lone_node_reads = duplicate_lone_node_reads_from_env(
            DUPLICATE_LONE_NODE_READS_ENV
        )
    if un_duplicate_lone_node_reads is None:
        un_duplicate_lone_node_reads = duplicate_lone_node_reads_from_env(
            UN_DUPLICATE_LONE_NODE_READS_ENV
        )
    ours = GraphClient(
        base_url=base_url,
        token=token,
        generation=generation,
        duplicate_lone_node_reads=duplicate_lone_node_reads,
        **options,
    )
    try:
        un = GraphClient(
            base_url=un_base_url,
            generation=UnGeneration(),
            observation_get_url_budget_bytes=un_observation_get_url_budget_bytes,
            duplicate_lone_node_reads=un_duplicate_lone_node_reads,
            **options,
        )
    except BaseException:
        ours.close()
        raise
    return OriginGraphClient(ours=ours, un=un, un_availability=un_availability)


__all__ = [
    "ARCS_CACHE_SIZE",
    "DUPLICATE_LONE_NODE_READS_ENV",
    "LABEL_TYPE_CACHE_SIZE",
    "OBS_CACHE_SIZE",
    "OBS_PROPERTIES_CACHE_SIZE",
    "UN_BASE_URL",
    "UN_BASE_URL_ENV",
    "UN_DUPLICATE_LONE_NODE_READS_ENV",
    "UN_OBSERVATION_GET_URL_BUDGET_BYTES",
    "GraphClientOptions",
    "OriginGraphClient",
    "UnAvailabilityClient",
    "UnGeneration",
    "admit_facets",
    "arcs_mirrored",
    "build_graph_client",
    "duplicate_lone_node_reads_from_env",
    "is_un_dcid",
    "mirrored_arcs",
]
