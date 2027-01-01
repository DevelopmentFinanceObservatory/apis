from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from types import MappingProxyType
from typing import Final

from dfo_data_tools.datacommons.graph.errors import GraphNotAdvancingError, ReadErrorFactory
from dfo_data_tools.datacommons.graph.reads.caches import CacheCounters
from dfo_data_tools.datacommons.graph.transport import NODE_PATH, GraphTransport
from dfo_data_tools.datacommons.graph.wire.arc_spec import (
    arc_spec,
    reject_unsafe_filter_token,
    reject_unsafe_property_token,
    reverse_arc_spec,
)
from dfo_data_tools.datacommons.graph.wire.arcs import (
    ArcSubjectFold,
    InArcFold,
    merge_node_arcs_page,
    parse_arc_targets,
)
from dfo_data_tools.datacommons.graph.wire.records import (
    ArcSubject,
    ArcSubjectPage,
    ArcTarget,
    InArcs,
    SubjectPage,
    SubjectsCoverageFlag,
)
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.stamp import GenerationStamp

logger = logging.getLogger(__name__)

CURRENCY_UNIT_OF_MEASURE_ISO_CODES: Final[Mapping[str, str]] = MappingProxyType(
    {"USDollar": "USD", "Euro": "EUR", "CanadianDollar": "CAD", "IndianRupee": "INR"}
)
"""ISO 4217 codes for the four `CurrencyUnitOfMeasure` currencies of base Data Commons.

The graph gives them no `iso4217AlphaCode` and no `CurrencyUnit` type, yet facets report units in
them, and their `shortDisplayName` is display text.
"""


_CURRENCY_CLASS: Final[str] = "Currency"


_ISO_4217_SHAPE: Final = re.compile(r"[A-Z]{3}")
"""A `Currency` dcid is its ISO 4217 code, except a few four-letter legacy ones (`MYAD`)."""


ARC_SPEC_MAX_PAGES = 200


NODE_SUBJECTS_MAX_PAGES = 200


NODE_SUBJECTS_STUCK_PAGE_LIMIT: Final[int] = 3


NODE_SUBJECTS_MANY_MAX_PAGES = 200


ENUM_MEMBERS_TYPEOF_MAX_PAGES = 200


class _NodeLists:
    """The node lists one paged walk reads in turn.

    A token belongs to the list it was given for, so a list with a node past its cap is dropped for
    the remaining nodes, from their first page.
    """

    def __init__(self, nodes: Sequence[str]) -> None:
        self.nodes = list(nodes)
        self.token: str | None = None
        self._met: set[str] = set()
        self._later: list[list[str]] = []

    def unfinished(self, token: str | None) -> list[str]:
        later = [node for nodes in self._later for node in nodes]
        return later if token is None else [*self.nodes, *later]

    def turn(self, token: str | None, *, met: Collection[str], capped: Collection[str]) -> bool:
        """Move past the page that gave `token`. False when no page is left to read."""
        self._met.update(met)
        if token is not None:
            left = [node for node in self.nodes if node not in capped]
            if len(left) == len(self.nodes):
                self.token = token
                return True
            parts = (
                [node for node in left if node in self._met],
                [node for node in left if node not in self._met],
            )
            self._later.extend(part for part in parts if part)
        if not self._later:
            return False
        self.nodes, self.token, self._met = self._later.pop(), None, set()
        return True


class ArcWalks:
    """Reads that follow `nextToken` to exhaustion over one arc expression.

    `cache_lock` is the client's one cache lock.
    """

    def __init__(
        self,
        *,
        transport: GraphTransport,
        generation: GenerationProvider,
        timer: Callable[[], float],
        cache_lock: threading.Lock,
        read_error_cls: ReadErrorFactory,
        single_value_cache_enabled: bool,
    ) -> None:
        self._transport = transport
        self._generation = generation
        self._timer = timer
        self._cache_lock = cache_lock
        self._read_error_cls = read_error_cls
        self._single_value_cache_enabled = single_value_cache_enabled
        self._earth_countries_cache: tuple[GenerationStamp, float, list[str]] | None = None
        self._earth_countries_counters = CacheCounters()
        self._currency_units_cache: tuple[GenerationStamp, float, dict[str, str]] | None = None
        self._currency_units_counters = CacheCounters()

    def child_places_batch(
        self,
        parent_dcids: Sequence[str],
        child_type: str,
        *,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        """Child places of each parent.

        Parents are fetched one at a time, because the mixer times out when one request names two or
        more non-trivial ones. An empty `Earth`/`Country` listing is a failed read and is not
        memoised.
        """
        if not parent_dcids:
            return {}
        stamp = self._generation.stamp()
        is_earth_countries = (
            self._single_value_cache_enabled
            and list(parent_dcids) == ["Earth"]
            and child_type == "Country"
        )
        if is_earth_countries:
            with self._cache_lock:
                cached = self._earth_countries_cache
                if (
                    cached is not None
                    and cached[0].key == stamp.key
                    and self._timer() - cached[1] < cached[0].max_age_s
                ):
                    self._earth_countries_counters.hits += 1
                    return {"Earth": list(cached[2])}
                self._earth_countries_counters.misses += 1
        reject_unsafe_filter_token(child_type)
        prop = f"<-containedInPlace+{{typeOf:{child_type}}}"
        result = {
            parent: self._child_places_for_one_parent(parent, prop, child_type, deadline=deadline)
            for parent in parent_dcids
        }
        if is_earth_countries and result["Earth"]:
            with self._cache_lock:
                self._earth_countries_cache = (stamp, self._timer(), list(result["Earth"]))
        return result

    def _child_places_for_one_parent(
        self, parent: str, prop: str, child_type: str, *, deadline: float | None = None
    ) -> list[str]:
        children: list[str] = []
        seen: set[str] = set()
        token: str | None = None
        for _ in range(ARC_SPEC_MAX_PAGES):
            payload: dict = {"nodes": [parent], "property": prop}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post(NODE_PATH, payload, deadline=deadline)
            node_data = body.get("data", {}).get(parent)
            if node_data is not None:
                for n in node_data.get("arcs", {}).get("containedInPlace+", {}).get("nodes", []):
                    child_dcid = n.get("dcid")
                    if child_dcid is not None and child_dcid not in seen:
                        seen.add(child_dcid)
                        children.append(child_dcid)
            next_token = body.get("nextToken")
            if next_token is not None and next_token == token:
                stuck = GraphNotAdvancingError(
                    f"graph repeated the same nextToken paging child places for {parent!r} "
                    f"via {child_type!r} instead of making progress",
                    dcid=parent,
                    property=prop,
                )
                raise self._read_error_cls(str(stuck)) from stuck
            token = next_token
            if token is None:
                return children
        capped = GraphNotAdvancingError(
            f"graph still reported a nextToken after {ARC_SPEC_MAX_PAGES} pages "
            f"paging child places for {parent!r} via {child_type!r}",
            dcid=parent,
            property=prop,
        )
        raise self._read_error_cls(str(capped)) from capped

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        """Distinct subjects pointing to `dcid` via `property`, in first-occurrence order.

        A page that only repeats earlier subjects still advances the walk, as a listing naming a
        subject once per declaring provenance does. A repeated token or too many empty pages raises
        `GraphNotAdvancingError`.
        """
        dcids, truncated = self._walk_subjects(
            dcid,
            property=property,
            filters=filters,
            max_results=max_results,
            deadline=deadline,
            fold=None,
        )
        return SubjectPage(dcids=dcids, truncated=truncated)

    def node_arc_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> ArcSubjectPage:
        """`node_subjects` with each subject's names and declaring provenances."""
        facts = ArcSubjectFold()
        dcids, truncated = self._walk_subjects(
            dcid,
            property=property,
            filters=filters,
            max_results=max_results,
            deadline=deadline,
            fold=facts,
        )
        return ArcSubjectPage(subjects=tuple(map(facts.subject, dcids)), truncated=truncated)

    def _walk_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None,
        max_results: int,
        deadline: float | None,
        fold: Callable[[str, dict], None] | None,
    ) -> tuple[tuple[str, ...], bool]:
        spec = reverse_arc_spec(property, filters)
        dcids: list[str] = []
        seen: set[str] = set()
        tokens: set[str] = set()
        token: str | None = None
        empty_pages = 0
        for _ in range(NODE_SUBJECTS_MAX_PAGES):
            payload: dict = {"nodes": [dcid], "property": spec}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post(NODE_PATH, payload, deadline=deadline)
            node_data = body.get("data", {}).get(dcid) or {}
            arcs = node_data.get("arcs", {})
            entries = 0
            for entry in arcs.get(property, {}).get("nodes", []):
                entry_dcid = entry.get("dcid")
                if entry_dcid is None:
                    continue
                entries += 1
                if entry_dcid not in seen:
                    seen.add(entry_dcid)
                    dcids.append(entry_dcid)
                if fold is not None:
                    fold(entry_dcid, entry)
            next_token = body.get("nextToken")
            if next_token is not None and next_token in tokens:
                raise GraphNotAdvancingError(
                    f"graph repeated a nextToken paging subjects for {dcid!r} via "
                    f"{property!r} instead of making progress",
                    dcid=dcid,
                    property=property,
                )
            if next_token is not None and not entries:
                empty_pages += 1
                if empty_pages >= NODE_SUBJECTS_STUCK_PAGE_LIMIT:
                    raise GraphNotAdvancingError(
                        f"graph reported a fresh nextToken paging subjects for {dcid!r} via "
                        f"{property!r} without an entry across {empty_pages} consecutive pages",
                        dcid=dcid,
                        property=property,
                    )
            else:
                empty_pages = 0
            if next_token is not None:
                tokens.add(next_token)
            token = next_token
            if len(dcids) > max_results or token is None:
                break
        else:
            capped = GraphNotAdvancingError(
                f"graph still reported a nextToken after {NODE_SUBJECTS_MAX_PAGES} pages "
                f"paging subjects for {dcid!r} via {property!r}",
                dcid=dcid,
                property=property,
            )
            raise self._read_error_cls(str(capped)) from capped
        if len(dcids) > max_results:
            return tuple(dcids[:max_results]), True
        return tuple(dcids), token is not None

    def node_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[str, ...], SubjectsCoverageFlag]]:
        """Incoming `<-{property}` subjects of each lead, with a coverage flag, over one token walk.

        A lead still unfinished at the page cap returns `"budget_exhausted"`, without raising.
        """
        return self._walk_subjects_many(
            dcids, property=property, max_results=max_results, deadline=deadline, fold=None
        )

    def node_arc_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]]:
        """`node_subjects_many` with each subject's names and declaring provenances."""
        facts: dict[str, ArcSubjectFold] = {}

        def fold(lead: str, subject: str, entry: dict) -> None:
            lead_facts = facts.get(lead)
            if lead_facts is None:
                lead_facts = facts[lead] = ArcSubjectFold()
            lead_facts(subject, entry)

        walked = self._walk_subjects_many(
            dcids, property=property, max_results=max_results, deadline=deadline, fold=fold
        )
        return {
            lead: (tuple(map(facts[lead].subject, subjects)) if subjects else (), flag)
            for lead, (subjects, flag) in walked.items()
        }

    def _walk_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None,
        fold: Callable[[str, str, dict], None] | None,
    ) -> dict[str, tuple[tuple[str, ...], SubjectsCoverageFlag]]:
        if not dcids:
            return {}
        unique_dcids = list(dict.fromkeys(dcids))
        reject_unsafe_property_token(property)
        arc_spec = f"<-{property}"
        seen: dict[str, set[str]] = {dcid: set() for dcid in unique_dcids}
        collected: dict[str, list[str]] = {dcid: [] for dcid in unique_dcids}
        capped: set[str] = set()
        lists = _NodeLists(unique_dcids)

        def result(
            uncapped: SubjectsCoverageFlag,
        ) -> dict[str, tuple[tuple[str, ...], SubjectsCoverageFlag]]:
            return {
                dcid: (
                    (tuple(collected[dcid][:max_results]), "capped")
                    if dcid in capped
                    else (tuple(collected[dcid]), uncapped)
                )
                for dcid in unique_dcids
            }

        for _ in range(NODE_SUBJECTS_MANY_MAX_PAGES):
            payload: dict = {"nodes": lists.nodes, "property": arc_spec}
            if lists.token is not None:
                payload["nextToken"] = lists.token
            body = self._transport.post(NODE_PATH, payload, deadline=deadline)
            data = body.get("data", {})
            met: set[str] = set()
            for dcid in lists.nodes:
                node_data = data.get(dcid) or {}
                for entry in node_data.get("arcs", {}).get(property, {}).get("nodes", []):
                    met.add(dcid)
                    subject_dcid = entry.get("dcid")
                    if subject_dcid is None:
                        continue
                    if subject_dcid not in seen[dcid]:
                        seen[dcid].add(subject_dcid)
                        collected[dcid].append(subject_dcid)
                        if len(collected[dcid]) > max_results:
                            capped.add(dcid)
                            break
                    if fold is not None:
                        fold(dcid, subject_dcid, entry)
            next_token = body.get("nextToken")
            if next_token is not None and next_token == lists.token:
                stuck = GraphNotAdvancingError(
                    f"graph repeated the same nextToken paging subjects for {unique_dcids!r} "
                    f"via {property!r} instead of making progress",
                    dcid=", ".join(unique_dcids),
                    property=arc_spec,
                )
                raise self._read_error_cls(str(stuck)) from stuck
            if not lists.turn(next_token, met=met, capped=capped):
                return result("complete")
        return result("budget_exhausted")

    def node_in_arcs(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        max_results: int,
        max_total: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, InArcs]:
        """The incoming arcs of each dcid, one bracket-form `<-[p]` walk per property.

        `max_results` caps subjects per node and property. `max_total` caps a property's subjects
        over all nodes, and marks unfinished nodes capped. `max_bytes` caps each decoded response.
        """
        if not dcids:
            return {}
        if not properties:
            raise ValueError("node_in_arcs needs at least one property")
        unique_dcids = list(dict.fromkeys(dcids))
        unique_properties = list(dict.fromkeys(properties))
        for prop in unique_properties:
            reject_unsafe_property_token(prop)
        folds: dict[tuple[str, str], InArcFold] = {}
        capped: set[tuple[str, str]] = set()
        for prop in unique_properties:
            walked = self._walk_in_arcs(
                unique_dcids,
                property=prop,
                max_results=max_results,
                max_total=max_total,
                max_bytes=max_bytes,
                deadline=deadline,
            )
            for dcid, (fold, prop_capped) in walked.items():
                folds[dcid, prop] = fold
                if prop_capped:
                    capped.add((dcid, prop))
        return {
            dcid: InArcs(
                subjects=tuple(
                    subject
                    for prop in unique_properties
                    for subject in folds[dcid, prop].subjects(prop)
                ),
                capped=frozenset(prop for prop in unique_properties if (dcid, prop) in capped),
            )
            for dcid in unique_dcids
        }

    def _walk_in_arcs(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        max_total: int | None,
        max_bytes: int | None,
        deadline: float | None,
    ) -> dict[str, tuple[InArcFold, bool]]:
        spec = f"<-[{property}]"
        folds = {dcid: InArcFold() for dcid in dcids}
        capped: set[str] = set()
        lists = _NodeLists(dcids)
        total = 0
        full = False
        for _ in range(NODE_SUBJECTS_MANY_MAX_PAGES):
            payload: dict = {"nodes": lists.nodes, "property": spec}
            if lists.token is not None:
                payload["nextToken"] = lists.token
            body = self._transport.post_node(payload, deadline=deadline, max_bytes=max_bytes)
            if body is None:
                return self._transport.read_refused_halves(
                    dcids,
                    lambda part: self._walk_in_arcs(
                        part,
                        property=property,
                        max_results=max_results,
                        max_total=max_total,
                        max_bytes=max_bytes,
                        deadline=deadline,
                    ),
                )
            data = body.get("data", {})
            met: set[str] = set()
            for dcid in lists.nodes:
                arcs = (data.get(dcid) or {}).get("arcs", {})
                fold = folds[dcid]
                for entry in arcs.get(property, {}).get("nodes", []):
                    met.add(dcid)
                    if entry.get("dcid") is None:
                        continue
                    if full and not fold.holds(entry):
                        capped.add(dcid)
                        break
                    before = fold.count
                    if not fold.add(entry, limit=max_results):
                        capped.add(dcid)
                        break
                    total += fold.count - before
                    full = max_total is not None and total >= max_total
            next_token = body.get("nextToken")
            if next_token is not None and next_token == lists.token:
                stuck = GraphNotAdvancingError(
                    f"graph repeated the same nextToken paging {spec!r} for "
                    f"{list(dcids)!r} instead of making progress",
                    dcid=", ".join(dcids),
                    property=spec,
                )
                raise self._read_error_cls(str(stuck)) from stuck
            if full:
                capped.update(lists.unfinished(next_token))
            if full or not lists.turn(next_token, met=met, capped=capped):
                return {dcid: (fold, dcid in capped) for dcid, fold in folds.items()}
        exhausted = GraphNotAdvancingError(
            f"graph still reported a nextToken after {NODE_SUBJECTS_MANY_MAX_PAGES} pages "
            f"reading {spec!r} for {list(dcids)!r}",
            dcid=", ".join(dcids),
            property=spec,
        )
        raise self._read_error_cls(str(exhausted)) from exhausted

    def node_closure(
        self,
        dcid: str,
        *,
        property: str,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> tuple[ArcTarget, ...]:
        """Every node reachable from `dcid` by `->{property}+`, `()` when there is none."""
        reject_unsafe_property_token(property)
        key = f"{property}+"
        merged = self._post_arc_spec_paged(
            [dcid], f"->{key}", max_bytes=max_bytes, deadline=deadline
        )
        arcs = (merged.get(dcid) or {}).get("arcs", {})
        return parse_arc_targets(arcs, [key])[key]

    def child_dcids(self, parent_dcid: str) -> list[str]:
        body = self._transport.post(NODE_PATH, {"nodes": [parent_dcid], "property": "<-isPartOf"})
        node_data = body.get("data", {}).get(parent_dcid)
        arcs = (node_data or {}).get("arcs", {}) if node_data is not None else {}
        if not arcs:
            return []
        return list(
            dict.fromkeys(
                n["dcid"] for n in arcs.get("isPartOf", {}).get("nodes", []) if "dcid" in n
            )
        )

    def typeof_members_paged(self, class_dcids: list[str]) -> dict[str, list[str]]:
        seen_per_class: dict[str, set[str]] = {dcid: set() for dcid in class_dcids}
        members: dict[str, list[str]] = {dcid: [] for dcid in class_dcids}
        tokens_seen: set[str] = set()
        token: str | None = None
        for _ in range(ENUM_MEMBERS_TYPEOF_MAX_PAGES):
            payload: dict = {"nodes": class_dcids, "property": "<-typeOf"}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post(NODE_PATH, payload)
            data = body.get("data", {})
            for class_dcid in class_dcids:
                node_data = data.get(class_dcid)
                if node_data is None:
                    continue
                for n in node_data.get("arcs", {}).get("typeOf", {}).get("nodes", []):
                    dcid = n.get("dcid")
                    if dcid and dcid not in seen_per_class[class_dcid]:
                        seen_per_class[class_dcid].add(dcid)
                        members[class_dcid].append(dcid)
            next_token = body.get("nextToken")
            if next_token is None:
                return members
            if next_token in tokens_seen:
                stuck = GraphNotAdvancingError(
                    f"graph repeated a nextToken paging <-typeOf members for "
                    f"{class_dcids!r} instead of making progress",
                    dcid=", ".join(class_dcids),
                    property="<-typeOf",
                )
                raise self._read_error_cls(str(stuck)) from stuck
            tokens_seen.add(next_token)
            token = next_token
        capped = GraphNotAdvancingError(
            f"graph still reported a nextToken after {ENUM_MEMBERS_TYPEOF_MAX_PAGES} pages "
            f"reading <-typeOf members for {class_dcids!r}",
            dcid=", ".join(class_dcids),
            property="<-typeOf",
        )
        raise self._read_error_cls(str(capped)) from capped

    def currency_units(self, *, deadline: float | None = None) -> dict[str, str]:
        """Map currency unit dcids to ISO 4217 codes, cached only when the read is complete.

        Precedence rises from `CURRENCY_UNIT_OF_MEASURE_ISO_CODES`, to `Currency` members (named by
        their code but without `iso4217AlphaCode`), to `CurrencyUnit` members' `iso4217AlphaCode`.
        An empty `CurrencyUnit` roster raises the read error.
        """
        stamp = self._generation.stamp()
        if self._single_value_cache_enabled:
            with self._cache_lock:
                cached = self._currency_units_cache
                if (
                    cached is not None
                    and cached[0].key == stamp.key
                    and self._timer() - cached[1] < cached[0].max_age_s
                ):
                    self._currency_units_counters.hits += 1
                    return dict(cached[2])
                self._currency_units_counters.misses += 1

        hop1 = self._post_arc_spec_paged(
            ["CurrencyUnit", _CURRENCY_CLASS], "<-typeOf", deadline=deadline
        )

        def class_members(class_dcid: str) -> list[str]:
            entry = hop1.get(class_dcid) or {}
            nodes = entry.get("arcs", {}).get("typeOf", {}).get("nodes", [])
            return list(dict.fromkeys(dcid for n in nodes if (dcid := n.get("dcid"))))

        member_dcids = class_members("CurrencyUnit")
        named_by_code = {
            dcid: dcid for dcid in class_members(_CURRENCY_CLASS) if _ISO_4217_SHAPE.fullmatch(dcid)
        }

        if not member_dcids:
            raise self._read_error_cls(
                "graph reported no CurrencyUnit members under <-typeOf; a graph with no "
                "currency units is a fault, not an empty roster"
            )

        hop2 = self._post_arc_spec_paged(
            member_dcids, arc_spec(["iso4217AlphaCode"]), deadline=deadline
        )
        result: dict[str, str] = {**CURRENCY_UNIT_OF_MEASURE_ISO_CODES, **named_by_code}
        for dcid in member_dcids:
            node_entry = hop2.get(dcid)
            values = (
                [
                    v
                    for n in node_entry.get("arcs", {}).get("iso4217AlphaCode", {}).get("nodes", [])
                    if (v := n.get("value"))
                ]
                if node_entry is not None
                else []
            )
            if len(values) != 1:
                logger.warning(
                    "CurrencyUnit %r carries %d iso4217AlphaCode value(s), expected exactly 1; "
                    "dropped from currency_units()",
                    dcid,
                    len(values),
                )
                continue
            result[dcid] = values[0]

        if self._single_value_cache_enabled:
            with self._cache_lock:
                self._currency_units_cache = (stamp, self._timer(), dict(result))
        return result

    def _post_arc_spec_paged(
        self,
        dcids: Sequence[str],
        arc_spec: str,
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> dict:
        merged: dict[str, dict] = {}
        token: str | None = None
        for _ in range(ARC_SPEC_MAX_PAGES):
            payload: dict = {"nodes": list(dcids), "property": arc_spec}
            if token is not None:
                payload["nextToken"] = token
            body = self._transport.post_capped_bytes(
                NODE_PATH, payload, max_bytes=max_bytes, deadline=deadline
            )
            merge_node_arcs_page(merged, body.get("data", {}))
            next_token = body.get("nextToken")
            if next_token is not None and next_token == token:
                stuck = GraphNotAdvancingError(
                    f"graph repeated the same nextToken paging {arc_spec!r} for "
                    f"{list(dcids)!r} instead of making progress",
                    dcid=", ".join(dcids),
                    property=arc_spec,
                )
                raise self._read_error_cls(str(stuck)) from stuck
            token = next_token
            if token is None:
                return merged
        capped = GraphNotAdvancingError(
            f"graph still reported a nextToken after {ARC_SPEC_MAX_PAGES} pages "
            f"reading {arc_spec!r} for {list(dcids)!r}",
            dcid=", ".join(dcids),
            property=arc_spec,
        )
        raise self._read_error_cls(str(capped)) from capped

    def cache_stats(self) -> dict[str, int]:
        """The caller has the cache lock."""
        return {
            "earth_countries_hits": self._earth_countries_counters.hits,
            "earth_countries_misses": self._earth_countries_counters.misses,
            "earth_countries_entries": 0 if self._earth_countries_cache is None else 1,
            "currency_units_hits": self._currency_units_counters.hits,
            "currency_units_misses": self._currency_units_counters.misses,
            "currency_units_entries": 0 if self._currency_units_cache is None else 1,
        }

    def clear_caches(self) -> None:
        """The caller has the cache lock."""
        self._earth_countries_cache = None
        self._currency_units_cache = None
