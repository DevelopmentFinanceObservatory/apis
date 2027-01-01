from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import Enum
from typing import Any, Final, Protocol

from dfo_data_tools.datacommons.graph.wire.arcs import (
    label_or_self_name,
    parse_arcs,
)
from dfo_data_tools.datacommons.graph.wire.facets import (
    Facet,
)
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, note_unit_emptied
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    Catalogue,
    admitted_provenances,
)
from dfo_data_tools.indexes.origin_catalogue.serving.stat_type_units import (
    unit_for_stat_type,
    with_stated_unit,
)
from dfo_data_tools.indexes.origin_catalogue.serving.unit_hold import UnitHold
from dfo_data_tools.indexes.origin_catalogue.tables.frozen_arcs import served_arcs, serves_arcs
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc, wire_arcs
from dfo_data_tools.platform.generation.registry import CacheRegistry, RegistrationHandle
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

__all__ = [
    "UN_OBSERVATION_GET_URL_BUDGET_BYTES",
    "UN_TYPE_ARC_CHUNK_SIZE",
    "UnAvailabilityClient",
    "UnGeneration",
    "admit_facets",
    "arcs_mirrored",
    "is_un_dcid",
    "mirrored_arcs",
]


UN_TYPE_ARC_CHUNK_SIZE: Final[int] = 50
"""Dcids in one `typeOf` read of the UN System Data Commons, whose front door refuses some
batches. The halves of a refused batch are read in series, so a batch stays small."""

UN_OBSERVATION_GET_URL_BUDGET_BYTES: Final[int] = 7_000
"""Query-string budget for UN observation GETs. The UN front door answers
HTTP 414 once the request line passes 8 KiB. On `/core/api/v2/observation`,
a query string of 8,151 bytes passes and one of 8,153 bytes fails."""


_UN_PROPERTY_PREFIX: Final[str] = "undata"


RESOLVE_PATH: Final[str] = "/v2/resolve"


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


class Unmirrored(Enum):
    """Why the catalogue tables cannot answer a fact for a dcid."""

    LIVE = "live"
    """The tables do not hold the dcid, so its backend is read."""
    OMITTED = "omitted"
    """The tables hold the dcid and it has no such fact, so the result leaves it out."""


LIVE: Final = Unmirrored.LIVE


OMITTED: Final = Unmirrored.OMITTED


SERIES_ARC: Final[str] = "populationType"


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


def _held_arcs(catalogue: Catalogue, dcid: str) -> tuple[UnArc, ...] | None:
    """`Catalogue.held_arcs`, or `None` for an empty row of a variable with observations. The
    graph can gain that variable's node after the build read its arcs, so it is read live."""
    arcs = catalogue.held_arcs(dcid)
    return None if arcs == () and catalogue.variable_provenances(dcid) else arcs


def _table_entry(
    catalogue: Catalogue, dcid: str
) -> _HeldRows | Callable[[], dict] | Unmirrored | None:
    """What the catalogue's tables have for a dcid's `->*` arcs, read without building its
    answer: the rows that answer it, a topic's answer to build, `None` for a dcid the tables
    record as absent, or `LIVE` for a node without an entry (`table_arcs`)."""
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
        return None if catalogue.superseded_by(dcid) is not None else LIVE
    held = _held_arcs(catalogue, dcid)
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
    return LIVE


def table_arcs(catalogue: Catalogue, dcid: str) -> dict | Unmirrored | None:
    """A dcid's `->*` arcs from the catalogue's tables, as `GraphClient.node_arcs_batch`
    returns them, read-only.

    Return the copied arcs of a UN variable, or `None` for a variable of an excluded
    indicator. The arc tables cover DFO and base variables, schema nodes, and resolver
    index nodes, including subjects the graph dropped. An empty entry returns `None`, except
    for a variable with observations (`_held_arcs`).
    `Catalogue.arc_answer` builds these answers once per catalogue build. For a node
    present only in the walk table, `Catalogue.walk_arcs` builds an answer on each
    read outside that memo: a member walk reads each subject once and the member caches
    (`dfo_data_tools.indexes.statvar_members.cache`) keep the walk's page and arcs, while the `Count_Person` walk
    alone adds about 3,800 answers, enough to evict from the memo's 8,192
    (`frozen_arcs.ARC_ANSWERS_HELD`) the cached family members a bind decodes next. A topic, UN
    or ours, has its type and its leaves as `relevantVariable` targets, and nothing else: a UN
    topic its admitted leaves, ours every leaf of the topic table. `LIVE` for a dcid the
    tables do not have."""
    entry = _table_entry(catalogue, dcid)
    if isinstance(entry, _HeldRows):
        answer = catalogue.arc_answer(dcid, entry.rows) if entry.shared else served_arcs(entry.rows)
        return None if entry.absent_when_empty and not answer else answer
    return entry() if callable(entry) else entry


def arcs_mirrored(dcid: str, *, catalogue: Catalogue) -> bool:
    """Whether `catalogue`'s tables answer `dcid`'s `->*` arcs, so
    `OriginGraphClient.node_arcs_batch` reads it from neither backend. Builds no answer."""
    return _table_entry(catalogue, dcid) is not LIVE


def mirrored_arcs(dcid: str, *, catalogue: Catalogue) -> dict | None:
    """`dcid`'s `->*` arcs as `catalogue`'s tables answer them, in the shape
    `GraphClient.node_arcs_batch` returns, or None when the tables record the dcid
    as absent or do not cover it. Reads no backend."""
    arcs = table_arcs(catalogue, dcid)
    return None if isinstance(arcs, Unmirrored) else arcs


def table_exists(catalogue: Catalogue, dcid: str) -> bool | Unmirrored:
    """Whether the tables have `dcid` present (`table_arcs` is not `None`), read without
    building its answer, so an existence check does not keep any answer in `Catalogue.arc_answer`."""
    entry = _table_entry(catalogue, dcid)
    if isinstance(entry, _HeldRows):
        return not entry.absent_when_empty or serves_arcs(entry.rows)
    if isinstance(entry, Unmirrored):
        return entry
    return entry is not None


def table_arc_values(
    catalogue: Catalogue, dcid: str, properties: Sequence[str]
) -> dict[str, tuple[str, ...]] | Unmirrored | None:
    """The named arcs of a dcid, as `GraphClient.node_arcs_many` returns them."""
    arcs = table_arcs(catalogue, dcid)
    if arcs is None or isinstance(arcs, Unmirrored):
        return arcs
    return parse_arcs(arcs, properties, mark_unresolved=True)


def table_observation_properties(catalogue: Catalogue, dcid: str) -> tuple[str, ...] | Unmirrored:
    arcs = table_arc_values(catalogue, dcid, ("observationProperties",))
    if isinstance(arcs, Unmirrored):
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
    return _held_arcs(catalogue, dcid)


def _absent(catalogue: Catalogue, dcid: str) -> bool:
    """Whether the tables say `dcid` has no node to read: a UN variable of an
    excluded indicator."""
    return is_un_dcid(dcid) and catalogue.superseded_by(dcid) is not None


def table_names(catalogue: Catalogue, dcid: str) -> tuple[str, ...] | Unmirrored:
    """A stored node's `name` then `alternateName` values. The tables have one name of
    a node an arc names, so its names are read live."""
    arcs = _node_arcs(catalogue, dcid)
    if arcs is None:
        return () if _absent(catalogue, dcid) else LIVE
    names = parse_arcs(wire_arcs(arcs), _NAME_PROPERTIES)
    return tuple(dict.fromkeys(name for prop in _NAME_PROPERTIES for name in names[prop]))


def table_label(catalogue: Catalogue, dcid: str) -> str | Unmirrored:
    """A dcid's label as `GraphClient.node_label` picks it: a stored node's
    `label_or_self_name`, the label the arc tables read for a node an arc of theirs names, or
    the name a UN arc naming the node includes."""
    arcs = _node_arcs(catalogue, dcid)
    if arcs is not None:
        names = [arc.value for arc in arcs if arc.property == "name" and arc.value]
        label = label_or_self_name(names, dcid)
        return OMITTED if label is None else label
    if _absent(catalogue, dcid):
        return OMITTED
    if is_un_dcid(dcid):
        node = catalogue.un_node(dcid)
        return node.name if node is not None and node.name else LIVE
    if catalogue.arc_target(dcid) is None:
        return LIVE
    return catalogue.arc_label(dcid) or OMITTED


def table_types(catalogue: Catalogue, dcid: str) -> tuple[str, ...] | Unmirrored:
    """A dcid's distinct types in the graph's order, as `GraphClient.node_types_batch` reads
    them: a stored node's `typeOf` targets, `Topic` for a topic, or the type an arc naming the
    node includes. An arc of ours naming a node of several types includes them in no order the
    graph's `typeOf` read is known to share, so that node's types are read live."""
    arcs = _node_arcs(catalogue, dcid)
    if arcs is not None:
        return tuple(dict.fromkeys(_types(arcs))) or OMITTED
    if is_un_dcid(dcid):
        if catalogue.un_topic_leaves(dcid) is not None:
            return (_TOPIC_TYPE,)
        if catalogue.superseded_by(dcid) is not None:
            return OMITTED
        node = catalogue.un_node(dcid)
        return tuple(dict.fromkeys(node.types)) if node is not None and node.types else LIVE
    if catalogue.mixer_topic_leaves(dcid) is not None:
        return (_TOPIC_TYPE,)
    target = catalogue.arc_target(dcid)
    return tuple(target.types) if target is not None and len(target.types) == 1 else LIVE


def table_type(catalogue: Catalogue, dcid: str) -> str | Unmirrored:
    """A dcid's first type (`table_types`), as `GraphClient.node_type` picks it."""
    types = table_types(catalogue, dcid)
    return types if isinstance(types, Unmirrored) else types[0]


def table_subjects(
    catalogue: Catalogue, arcs: Sequence[tuple[str, str]], *, max_results: int
) -> SubjectPage | Unmirrored:
    """The variables with every arc in `arcs`, pairs of property and target dcid, from
    the catalogue's UN tables, as `GraphClient.node_subjects` pages them.

    A `populationType` arc naming an indicator the tables have decides the read: every
    variable of that indicator is in the tables with all its arcs, so the subjects are the
    indicator's members with the other arcs too, in the tables' sorted order. More than
    `max_results` of them is a truncated page, at any indicator size. an indicator the registry
    excludes has no subjects. `LIVE` when no arc names an indicator the tables know."""
    members: tuple[str, ...] = ()
    for prop, target in arcs:
        if prop != SERIES_ARC:
            continue
        members = catalogue.un_series_members(target)
        if members:
            break
        if catalogue.un_excluded_series_name(target) is not None:
            return SubjectPage(dcids=(), truncated=False)
    if not members:
        return LIVE
    wanted = set(arcs)
    held = [
        member
        for member in members
        if (variable := catalogue.un_variable(member)) is not None
        and wanted <= {(arc.property, arc.dcid) for arc in variable.arcs}
    ]
    return SubjectPage(dcids=tuple(held[:max_results]), truncated=len(held) > max_results)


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
    """The UN deployment's SDMX `/availability` read: a `dfo_data_tools.datacommons.sdmx.client.SdmxClient` on the UN API
    root, typed here so this module stays free of `dfo_data_tools.datacommons.sdmx`'s pyarrow dependency."""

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


def subject_arcs(
    dcid: str, property: str, filters: Mapping[str, str] | None
) -> list[tuple[str, str]]:
    """Every `(property, value)` arc a reverse read includes: the lead under `property`, then
    each filter."""
    return [(property, dcid), *(filters or {}).items()]


def _reads_live(catalogue: Catalogue, variable: str) -> bool:
    """Whether `variable` is read live at every place: the variable table has no
    provenance and no unit, so a catalogue under a source scope, or with `variable`'s unit
    (`UnitHold.stat_vars`), cannot read its presence from it."""
    hold = catalogue.unit_hold
    return catalogue.scope is not None or (hold is not None and variable in hold.stat_vars)


def split_live(catalogue: Catalogue, variables: Sequence[str]) -> tuple[list[str], list[str]]:
    """`variables` split into those read live at every place (`_reads_live`) and those whose
    presence at a scan place the variable table answers, in input order."""
    live = [variable for variable in variables if _reads_live(catalogue, variable)]
    return live, [variable for variable in variables if variable not in live]


def scan_places(catalogue: Catalogue, variable: str) -> tuple[str, ...]:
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
    admitted = admitted_provenances(
        catalogue,
        stat_var,
        (facet.provenance_id for facet in facets if facet.provenance_id is not None),
    )
    kept = [facet for facet in facets if facet.provenance_id in admitted]
    if any(facet.unit is None for facet in kept):
        kept = with_stated_unit(kept, stated_unit_of_variable(catalogue, stat_var))
    return held_facets(catalogue.unit_hold, kept, stat_var=stat_var, entity=entity)


def stated_unit_of_variable(catalogue: Catalogue, stat_var: str) -> str | None:
    """The unit `stat_var`'s `statType`, as `catalogue`'s arc tables state it (`table_arcs`),
    fixes for a facet stating none (`stat_type_units.unit_for_stat_type`). `None` for a
    variable the tables do not list, which is read live and so has no `statType` in hand, and
    for one whose `statType` fixes no unit."""
    arcs = table_arcs(catalogue, stat_var)
    if arcs is None or isinstance(arcs, Unmirrored):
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
