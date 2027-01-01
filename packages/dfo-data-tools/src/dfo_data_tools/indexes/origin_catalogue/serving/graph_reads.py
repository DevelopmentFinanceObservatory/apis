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
"""The UN front door refuses some batches, and the halves of a refused batch are read in series."""

UN_OBSERVATION_GET_URL_BUDGET_BYTES: Final[int] = 7_000
"""Query-string budget for UN observation GETs: the front door answers HTTP 414 once the request
line passes 8 KiB.
"""


_UN_PROPERTY_PREFIX: Final[str] = "undata"


RESOLVE_PATH: Final[str] = "/v2/resolve"


@dataclass(frozen=True, slots=True)
class IndicatorCandidate:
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
        ValueError: the candidate is malformed.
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
    """Every candidate of a `resolve_indicators` answer, in order, skipping those with no dcid.

    Raises:
        ValueError: the body has the wrong shape, or, without `skip_invalid`, a candidate is malformed.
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
    """Base Data Commons does not know UN properties such as `undataAge`."""
    return dcid.startswith(UN_ID_PREFIX) or (
        dcid.startswith(_UN_PROPERTY_PREFIX) and dcid[len(_UN_PROPERTY_PREFIX) :][:1].isupper()
    )


class Unmirrored(Enum):
    """Why the catalogue tables cannot answer a fact for a dcid."""

    LIVE = "live"
    OMITTED = "omitted"
    """The tables have the dcid and it has no such fact."""


LIVE: Final = Unmirrored.LIVE


OMITTED: Final = Unmirrored.OMITTED


SERIES_ARC: Final[str] = "populationType"


_NAME_PROPERTIES: Final[tuple[str, str]] = ("name", "alternateName")


_TOPIC_MEMBER_ARC: Final[str] = "relevantVariable"


_TOPIC_TYPE: Final[str] = "Topic"


def _topic_arcs(leaves: Iterable[tuple[str, list[str]]]) -> dict:
    return {
        "typeOf": {"nodes": [{"dcid": _TOPIC_TYPE}]},
        _TOPIC_MEMBER_ARC: {"nodes": [{"dcid": leaf, "types": types} for leaf, types in leaves]},
    }


def _types(arcs: Iterable[UnArc]) -> list[str]:
    return [arc.dcid for arc in arcs if arc.property == "typeOf" and arc.dcid is not None]


@dataclass(frozen=True, slots=True)
class _HeldRows:
    """Rows answering a dcid's `->*`. Only `shared` answers enter the catalogue's memo."""

    rows: tuple[UnArc, ...]
    absent_when_empty: bool
    shared: bool = True


def _held_arcs(catalogue: Catalogue, dcid: str) -> tuple[UnArc, ...] | None:
    """An empty row of a variable with observations reads live: the graph can gain its node after
    the build.
    """
    arcs = catalogue.held_arcs(dcid)
    return None if arcs == () and catalogue.variable_provenances(dcid) else arcs


def _table_entry(
    catalogue: Catalogue, dcid: str
) -> _HeldRows | Callable[[], dict] | Unmirrored | None:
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
    """A dcid's `->*` arcs from the catalogue's tables, read-only, in `node_arcs_batch` shape.

    `None` means the node reads as absent and `LIVE` that the tables do not cover it. Walk-table
    answers stay out of `Catalogue.arc_answer`'s memo: each is read once and a large walk would
    evict the family members a bind decodes next.
    """
    entry = _table_entry(catalogue, dcid)
    if isinstance(entry, _HeldRows):
        answer = catalogue.arc_answer(dcid, entry.rows) if entry.shared else served_arcs(entry.rows)
        return None if entry.absent_when_empty and not answer else answer
    return entry() if callable(entry) else entry


def arcs_mirrored(dcid: str, *, catalogue: Catalogue) -> bool:
    return _table_entry(catalogue, dcid) is not LIVE


def mirrored_arcs(dcid: str, *, catalogue: Catalogue) -> dict | None:
    arcs = table_arcs(catalogue, dcid)
    return None if isinstance(arcs, Unmirrored) else arcs


def table_exists(catalogue: Catalogue, dcid: str) -> bool | Unmirrored:
    """Builds no answer, so an existence check keeps nothing in the arc memo."""
    entry = _table_entry(catalogue, dcid)
    if isinstance(entry, _HeldRows):
        return not entry.absent_when_empty or serves_arcs(entry.rows)
    if isinstance(entry, Unmirrored):
        return entry
    return entry is not None


def table_arc_values(
    catalogue: Catalogue, dcid: str, properties: Sequence[str]
) -> dict[str, tuple[str, ...]] | Unmirrored | None:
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
    if is_un_dcid(dcid):
        variable = catalogue.un_variable(dcid)
        return None if variable is None else variable.arcs
    return _held_arcs(catalogue, dcid)


def _absent(catalogue: Catalogue, dcid: str) -> bool:
    return is_un_dcid(dcid) and catalogue.superseded_by(dcid) is not None


def table_names(catalogue: Catalogue, dcid: str) -> tuple[str, ...] | Unmirrored:
    """The tables have only one name of a node an arc names, so its names are read live."""
    arcs = _node_arcs(catalogue, dcid)
    if arcs is None:
        return () if _absent(catalogue, dcid) else LIVE
    names = parse_arcs(wire_arcs(arcs), _NAME_PROPERTIES)
    return tuple(dict.fromkeys(name for prop in _NAME_PROPERTIES for name in names[prop]))


def table_label(catalogue: Catalogue, dcid: str) -> str | Unmirrored:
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
    """Distinct types in the graph's order. A node of several types named only by our arcs is read
    live, since that order is unknown.
    """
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
    types = table_types(catalogue, dcid)
    return types if isinstance(types, Unmirrored) else types[0]


def table_subjects(
    catalogue: Catalogue, arcs: Sequence[tuple[str, str]], *, max_results: int
) -> SubjectPage | Unmirrored:
    """The variables with every arc in `arcs`, from the UN tables.

    Only a `populationType` arc naming a known indicator decides the read, since the tables have all
    that indicator's variables; otherwise `LIVE`.
    """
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
    """The UN backend's cache generation: the bound catalogue build and the UTC date.

    The UN exposes no serving revision. Keying on the request's bound build stops a request still
    running across a reload from seeding the new build's cache. `stamp` raises `CatalogueNotBound`.
    """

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
    """Typed here so this module stays free of `datacommons.sdmx`'s pyarrow dependency."""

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
    return [(property, dcid), *(filters or {}).items()]


def _reads_live(catalogue: Catalogue, variable: str) -> bool:
    """The variable table records neither provenance nor unit, so a source scope or unit pin forces
    a live read.
    """
    hold = catalogue.unit_hold
    return catalogue.scope is not None or (hold is not None and variable in hold.stat_vars)


def split_live(catalogue: Catalogue, variables: Sequence[str]) -> tuple[list[str], list[str]]:
    live = [variable for variable in variables if _reads_live(catalogue, variable)]
    return live, [variable for variable in variables if variable not in live]


def scan_places(catalogue: Catalogue, variable: str) -> tuple[str, ...]:
    return () if _reads_live(catalogue, variable) else (catalogue.base_places(variable) or ())


def admit_facets(
    catalogue: Catalogue, facets: Sequence[Facet], *, stat_var: str, entity: str
) -> list[Facet]:
    """The admitted facets, DFO and base alike, each with `stated_unit_of_variable` applied.

    A facet with no provenance is dropped. A pair the unit filter empties is recorded.
    """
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
    """`None` for a variable the tables do not list, whose `statType` is not in hand."""
    arcs = table_arcs(catalogue, stat_var)
    if arcs is None or isinstance(arcs, Unmirrored):
        return None
    stat_types = parse_arcs(arcs, ("statType",)).get("statType", ())
    return unit_for_stat_type(stat_types[0] if stat_types else None)


def held_facets(
    hold: UnitHold | None, facets: Sequence[Facet], *, stat_var: str, entity: str
) -> list[Facet]:
    """The facets `hold` keeps. A pair it empties is recorded."""
    if hold is None or not facets or stat_var not in hold.stat_vars:
        return list(facets)
    held = hold.admit(stat_var, entity, facets)
    if not held:
        note_unit_emptied(stat_var, entity)
    return held
