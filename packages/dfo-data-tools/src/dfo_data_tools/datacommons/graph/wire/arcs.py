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
    """`pick` over the non-empty `field` values of `node_data`'s `arc_name` arc nodes, a
    `/v2/node` entry that `_checked_node_page` has checked."""
    arcs = node_data.get("arcs", {})
    values = [n.get(field) for n in arcs.get(arc_name, {}).get("nodes", []) if n.get(field)]
    return pick(values, dcid)


def pick_types(values: list[str], dcid: str) -> tuple[str, ...] | None:
    """The distinct non-empty `values` in first-occurrence order, `None` for none."""
    return tuple(dict.fromkeys(value for value in values if value)) or None


def _arc_entries(arcs: dict, prop: str) -> list[dict]:
    """Return the wire entries of `prop` that `dfo_visible` keeps. Both forward-arc parsers read
    through it."""
    return [e for e in arcs.get(prop, {}).get("nodes", []) if dfo_visible(prop, e.get("dcid"))]


def dedup_wire_arcs(arcs: dict) -> dict:
    """Keep the first arc node for each `dcid` or `value`, preserving order. Keep one unresolved
    entry per property, keyed by `None`. Entries are read through `_arc_entries`.
    """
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
    """Append each page's nodes to the existing `(dcid, property)` entry in page order."""
    for dcid, node_data in page_data.items():
        node_entry = merged.setdefault(dcid, {"arcs": {}})
        page_arcs = (node_data or {}).get("arcs", {})
        for prop, prop_data in page_arcs.items():
            nodes = node_entry["arcs"].setdefault(prop, {"nodes": []})["nodes"]
            nodes.extend(prop_data.get("nodes", []))


def parse_arcs(
    arcs: dict, properties: Sequence[str], *, mark_unresolved: bool = False
) -> dict[str, tuple[str, ...]]:
    """Return distinct values for each requested property in first-occurrence order. Missing
    properties map to `()`. Entries without `dcid` or `value` are dropped unless
    `mark_unresolved=True`, which inserts `UNRESOLVED_NODE` to distinguish an unresolvable target
    from an absent arc. Entries are read through `_arc_entries`.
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
    """Each of `properties` with its distinct targets in first-occurrence order, `()` for a
    missing property. A target is a node `dcid` or a literal `value`, so a node and a literal
    with the same text are two targets, each with the provenances of its entries. A
    target's name and types come from its first entry, its provenances from all of them. An
    entry with neither `dcid` nor `value` is dropped, or with `mark_unresolved` is one node
    target `UNRESOLVED_NODE` per property. Entries are read through `_arc_entries`."""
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
    """Each subject's facts, folded from the wire entries of a reverse-arc walk as they
    arrive: every distinct name and every `provenanceId`."""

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
        """`dcid` as an `ArcSubject` over the entries folded for it."""
        return ArcSubject(
            dcid=dcid,
            names=tuple(sorted(self._names[dcid])),
            provenances=tuple(sorted(self._provenances[dcid])),
        )


class InArcFold:
    """One `(node, property)` listing of a bracket in-arc read: its distinct subjects in
    first-occurrence order, each with the names, types and provenances of every entry read for it."""

    def __init__(self) -> None:
        self._entries: dict[str, list[dict]] = {}

    @property
    def count(self) -> int:
        """The distinct subjects folded."""
        return len(self._entries)

    def holds(self, entry: dict) -> bool:
        """Whether `entry` names a subject already folded."""
        return entry["dcid"] in self._entries

    def add(self, entry: dict, *, limit: int) -> bool:
        """Fold `entry`. False once it names a subject beyond the `limit`th, which it leaves
        out."""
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
    """The distinct `provenanceId`s of `entries`, sorted and interned, so cached
    targets share one string per provenance. Entries without one add nothing."""
    return tuple(sorted({sys.intern(p) for entry in entries if (p := entry.get("provenanceId"))}))


def display_name(names: Iterable[str], dcid: str) -> str | None:
    """The one display name of node `dcid` among its `name` values: the reviewed one where
    `place_names` has one, else the greatest by code point, `None` where it has none. The graph keys
    arcs on provenance, so a node can include several names in an order the read does not fix.
    Taking the greatest gives the same name whatever the order.
    A name equal to the dcid, which some imports assert, an empty name, and `UNRESOLVED_NODE` are
    no name."""
    name = max(
        (name for name in names if name and name not in (dcid, UNRESOLVED_NODE)), default=None
    )
    return None if name is None else place_name(dcid, name)


def label_or_self_name(names: Collection[str], dcid: str) -> str | None:
    """The `display_name` of node `dcid`, or the dcid itself for a node named only by its
    dcid. `node_label` answers this, and `exists_batch` reads the self-name as evidence the
    node exists."""
    return display_name(names, dcid) or (dcid if dcid in names else None)
