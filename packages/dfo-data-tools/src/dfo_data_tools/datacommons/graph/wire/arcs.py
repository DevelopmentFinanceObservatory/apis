from __future__ import annotations

import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence

from dfo_data_tools.datacommons.graph.visible_arcs import dfo_visible
from dfo_data_tools.datacommons.graph.wire.records import ArcSubject, ArcTarget, InArcSubject
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from dfo_data_tools.platform.vocabulary.place_names import place_name


def pick_arc_values[T](
    node_data: dict,
    *,
    arc_name: str,
    field: str,
    pick: Callable[[list[str], str], T | None],
    dcid: str,
) -> T | None:
    arcs = node_data.get("arcs", {})
    values = [n.get(field) for n in arcs.get(arc_name, {}).get("nodes", []) if n.get(field)]
    return pick(values, dcid)


def pick_types(values: list[str], dcid: str) -> tuple[str, ...] | None:
    return tuple(dict.fromkeys(value for value in values if value)) or None


def _arc_entries(arcs: dict, prop: str) -> list[dict]:
    return [e for e in arcs.get(prop, {}).get("nodes", []) if dfo_visible(prop, e.get("dcid"))]


def dedup_wire_arcs(arcs: dict) -> dict:
    """Keep the first arc node per `dcid` or `value`, and one unresolved entry per property."""
    deduped: dict = {}
    for prop in arcs:
        seen: set[str | None] = set()
        kept = []
        for entry in _arc_entries(arcs, prop):
            key = entry.get("dcid") or entry.get("value")
            if key in seen:
                continue
            seen.add(key)
            kept.append(entry)
        deduped[prop] = {"nodes": kept}
    return deduped


def merge_node_arcs_page(merged: dict[str, dict], page_data: dict) -> None:
    for dcid, node_data in page_data.items():
        node_entry = merged.setdefault(dcid, {"arcs": {}})
        page_arcs = (node_data or {}).get("arcs", {})
        for prop, prop_data in page_arcs.items():
            nodes = node_entry["arcs"].setdefault(prop, {"nodes": []})["nodes"]
            nodes.extend(prop_data.get("nodes", []))


def parse_arcs(
    arcs: dict, properties: Sequence[str], *, mark_unresolved: bool = False
) -> dict[str, tuple[str, ...]]:
    """Distinct values per property, `()` when missing.

    `mark_unresolved` keeps an entry without `dcid` or `value` as `UNRESOLVED_NODE`, distinct from
    an absent arc.
    """

    def resolved_value(entry: dict) -> str | None:
        value = entry.get("dcid") or entry.get("value")
        if value is not None:
            return value
        return UNRESOLVED_NODE if mark_unresolved else None

    return {
        prop: tuple(
            dict.fromkeys(
                value
                for entry in _arc_entries(arcs, prop)
                if (value := resolved_value(entry)) is not None
            )
        )
        for prop in properties
    }


def parse_arc_targets(
    arcs: dict, properties: Sequence[str], *, mark_unresolved: bool = False
) -> dict[str, tuple[ArcTarget, ...]]:
    """Distinct targets per property.

    A node and a literal with the same text are two targets. A target's name and types come from its
    first entry, its provenances from all of them.
    """
    parsed: dict[str, tuple[ArcTarget, ...]] = {}
    for prop in properties:
        entries: dict[tuple[bool, str], list[dict]] = {}
        for entry in _arc_entries(arcs, prop):
            is_node = bool(entry.get("dcid"))
            value = entry.get("dcid") or entry.get("value")
            if value is None and mark_unresolved:
                is_node, value = True, UNRESOLVED_NODE
            if value is not None:
                entries.setdefault((is_node, value), []).append(entry)
        targets: list[ArcTarget] = []
        for (is_node, value), value_entries in entries.items():
            first = value_entries[0]
            targets.append(
                ArcTarget(
                    value=value,
                    name=place_name(value, first.get("name")) if is_node else None,
                    types=tuple(first.get("types", ())) if is_node else (),
                    provenances=_entry_provenances(value_entries),
                    literal=not is_node,
                )
            )
        parsed[prop] = tuple(targets)
    return parsed


class ArcSubjectFold:
    def __init__(self) -> None:
        self._names: dict[str, set[str]] = {}
        self._provenances: dict[str, set[str]] = {}

    def __call__(self, dcid: str, entry: dict) -> None:
        if dcid not in self._names:
            self._names[dcid] = set()
            self._provenances[dcid] = set()
        if (name := entry.get("name")) is not None:
            self._names[dcid].add(name)
        if provenance := entry.get("provenanceId"):
            self._provenances[dcid].add(provenance)

    def subject(self, dcid: str) -> ArcSubject:
        return ArcSubject(
            dcid=dcid,
            names=tuple(sorted(self._names[dcid])),
            provenances=tuple(sorted(self._provenances[dcid])),
        )


class InArcFold:
    def __init__(self) -> None:
        self._entries: dict[str, list[dict]] = {}

    @property
    def count(self) -> int:
        return len(self._entries)

    def holds(self, entry: dict) -> bool:
        return entry["dcid"] in self._entries

    def add(self, entry: dict, *, limit: int) -> bool:
        """Fold `entry`. False when it names a subject beyond the `limit`th, which is left out."""
        dcid = entry["dcid"]
        if dcid not in self._entries and len(self._entries) >= limit:
            return False
        self._entries.setdefault(dcid, []).append(entry)
        return True

    def subjects(self, prop: str) -> Iterator[InArcSubject]:
        for dcid, entries in self._entries.items():
            yield InArcSubject(
                dcid=dcid,
                property=prop,
                name=display_name((n for e in entries if (n := e.get("name"))), dcid),
                types=tuple(dict.fromkeys(t for e in entries for t in e.get("types", ()))),
                provenances=_entry_provenances(entries),
            )


def _entry_provenances(entries: Iterable[dict]) -> tuple[str, ...]:
    """Sorted and interned, so cached targets share one string per provenance."""
    return tuple(sorted({sys.intern(p) for entry in entries if (p := entry.get("provenanceId"))}))


def display_name(names: Iterable[str], dcid: str) -> str | None:
    """The node's one display name: the reviewed one, else the greatest by code point.

    The graph returns names in no fixed order. A name equal to the dcid, an empty one and
    `UNRESOLVED_NODE` are no name.
    """
    name = max(
        (name for name in names if name and name not in (dcid, UNRESOLVED_NODE)), default=None
    )
    return None if name is None else place_name(dcid, name)


def label_or_self_name(names: Collection[str], dcid: str) -> str | None:
    """`display_name`, or the dcid for a node named only by it, which counts as existing."""
    return display_name(names, dcid) or (dcid if dcid in names else None)
