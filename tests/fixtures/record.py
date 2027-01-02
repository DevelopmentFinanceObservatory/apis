"""Records LLM, graph and SDMX fixtures from live services with credentials stripped.

Run as `just record-fixtures --file <corpus stem> --ids <ids>`. A case whose every attempt fails
stops the run before any fixture file is written.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel

from dfo_apis.search.families.series.facts import dcids_for
from dfo_apis.search.retrieval.clients.graph import Detection, DetectLegs, SubjectsPage, admit_legs
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.datacommons.graph.wire.arcs import (
    dedup_wire_arcs,
    display_name,
)
from dfo_data_tools.datacommons.graph.wire.facets import (
    FacetDefaultPolicy,
)
from dfo_data_tools.datacommons.graph.wire.records import (
    ArcTarget,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from tests.apis.search.support._fake_sdmx import filter_text
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.fixtures import PinnedDatetime, _arc_type_of, detect_legs_to_json
from tests.fixtures.keys import fixture_key

if TYPE_CHECKING:
    from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import UnAvailabilityClient
    from dfo_data_tools.platform.generation.stamp import GenerationStamp
    from search.eval.cases import Case

_FIXTURES_DIR = Path(__file__).parent

# Heavy queries fire one node read per SV, and without a pause the staging node endpoint returns
# 503.
_RECORD_THROTTLE_S = float(os.getenv("SEARCH_RECORD_THROTTLE_S", "0.3"))

_T = TypeVar("_T", bound=BaseModel)

_SECRET_RE = re.compile(
    r"api[_-]?key|authorization|x-goog-api-key|token|credential|secret",
    re.IGNORECASE,
)


def _strip_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_secrets(v) for k, v in obj.items() if not _SECRET_RE.search(k)}
    if isinstance(obj, list):
        return [_strip_secrets(i) for i in obj]
    return obj


def _facet_to_graph_obs_dict(f) -> dict:
    return {
        "earliestDate": f.earliest_date,
        "latestDate": f.latest_date,
        "obsCount": f.obs_count,
        **({"dates": list(f.dates), "values": list(f.values)} if f.dates else {}),
        **({"provenanceId": f.provenance_id} if f.provenance_id else {}),
        **({"measurementMethod": f.measurement_method} if f.measurement_method else {}),
        **({"unit": f.unit} if f.unit else {}),
        **({"facetId": f.facet_id} if f.facet_id else {}),
    }


_IDENTITY_FIELDS = (
    ("provenanceId", "provenance_id"),
    ("measurementMethod", "measurement_method"),
    ("unit", "unit"),
)


def _facets_agree_on_identity(stored_entry: dict, f) -> bool:
    """Facet order can change between select sets, so legacy entries need identity evidence: one
    shared field and no conflict.
    """
    corroborated = False
    for json_key, attr in _IDENTITY_FIELDS:
        stored_value = stored_entry.get(json_key)
        incoming_value = getattr(f, attr)
        if stored_value is None or incoming_value is None:
            continue
        if stored_value != incoming_value:
            return False
        corroborated = True
    return corroborated


def _summary_fields_agree(stored_entry: dict, f) -> bool:
    """A stored entry with none of the three fields can never pass; `_claim_facets_for_key` reports
    that refusal.
    """
    return (
        stored_entry.get("earliestDate") == f.earliest_date
        and stored_entry.get("latestDate") == f.latest_date
        and stored_entry.get("obsCount") == f.obs_count
    )


def _claim_facets_for_key(
    candidates: list[dict], facets: list
) -> dict[int, tuple[Any | None, str | None]]:
    """Unique facetId matches claim first; legacy entries then match unclaimed facets by identity
    and summary, uniquely on both sides. Refused entries stay unchanged.
    """
    result: dict[int, tuple[Any | None, str | None]] = {}
    fid_candidates = [c for c in candidates if c.get("facetId")]
    legacy_candidates = [c for c in candidates if not c.get("facetId")]

    by_fid: dict[str, list[dict]] = {}
    for c in fid_candidates:
        by_fid.setdefault(c["facetId"], []).append(c)

    claimed_facet_ids: set[int] = set()
    for fid, sharing in by_fid.items():
        fid_facets = [f for f in facets if f.facet_id == fid]
        if len(sharing) > 1:
            reason = f"ambiguous identity: facetId {fid!r} is stored on {len(sharing)} entries"
            for c in sharing:
                result[id(c)] = (None, reason)
        elif len(fid_facets) != 1:
            reason = (
                f"no corroborating match: no incoming facet carries facetId {fid!r}"
                if not fid_facets
                else f"ambiguous identity: {len(fid_facets)} incoming facets carry facetId {fid!r}"
            )
            result[id(sharing[0])] = (None, reason)
        else:
            result[id(sharing[0])] = (fid_facets[0], None)
            claimed_facet_ids.add(id(fid_facets[0]))

    available = [f for f in facets if id(f) not in claimed_facet_ids]
    tentative: dict[int, Any] = {}
    for c in legacy_candidates:
        agreeing = [f for f in available if _facets_agree_on_identity(c, f)]
        if len(agreeing) == 1:
            tentative[id(c)] = agreeing[0]
        else:
            reason = (
                "no corroborating match: no incoming facet agrees on identity"
                if not agreeing
                else f"ambiguous identity: {len(agreeing)} incoming facets agree on identity"
            )
            result[id(c)] = (None, reason)

    genuine_claimant_ids: dict[int, list[int]] = {}
    for c in legacy_candidates:
        f = tentative.get(id(c))
        if f is not None and _summary_fields_agree(c, f):
            genuine_claimant_ids.setdefault(id(f), []).append(id(c))

    for c in legacy_candidates:
        if id(c) in result:
            continue
        f = tentative[id(c)]
        claimant_ids = genuine_claimant_ids.get(id(f), [])
        if len(claimant_ids) > 1:
            reason = (
                "ambiguous identity: identity-agreeing facet also matches "
                f"{len(claimant_ids) - 1} other stored entry(ies) whose summary agrees with it"
            )
            result[id(c)] = (None, reason)
        elif id(c) not in claimant_ids:
            reason = (
                "disagreeing summary: no earliestDate/latestDate/obsCount to compare"
                if not any(k in c for k in ("earliestDate", "latestDate", "obsCount"))
                else "disagreeing summary: earliestDate/latestDate/obsCount don't match "
                "the identity-agreeing facet"
            )
            result[id(c)] = (None, reason)
        else:
            result[id(c)] = (f, None)

    return result


class _RecordingLLM:
    def __init__(self, live_llm, store: dict):
        self._llm = live_llm
        self._store = store

    async def generate_structured(
        self, *, prompt: str, system: str, schema: type[_T]
    ) -> tuple[_T, dict | None]:
        result, usage = await self._llm.generate_structured(
            prompt=prompt, system=system, schema=schema
        )
        key = fixture_key(schema, system, prompt)
        self._store[key] = result.model_dump(mode="json")
        return result, usage


def _merge_arcs(existing: dict, new: dict) -> dict:
    """Live node reads can return partial slices, so union them."""
    merged = {prop: {"nodes": list(data.get("nodes", []))} for prop, data in existing.items()}
    for prop, data in new.items():
        merged.setdefault(prop, {"nodes": []})["nodes"].extend(data.get("nodes", []))
    return dedup_wire_arcs(merged)


class _RecordingGraph:
    def __init__(
        self,
        live_graph,
        nodes: dict,
        obs: dict,
        detect: dict,
        resolve: dict,
        places: dict | None = None,
        children: dict | None = None,
        enum_members: dict | None = None,
        currency_units: dict | None = None,
    ):
        self._graph = live_graph
        self._nodes = nodes
        self._obs = obs
        self._detect = detect
        self._resolve = resolve
        self._places = places if places is not None else {}
        self._children = children if children is not None else {}
        self._enum_members = enum_members if enum_members is not None else {}
        self._currency_units = currency_units if currency_units is not None else {}

    def _merge_node(
        self,
        dcid: str,
        *,
        label: str | None = None,
        type_of: str | None = None,
        arcs: dict | None = None,
    ) -> None:
        node = self._nodes.setdefault(dcid, {"label": None, "type": None})
        if label is not None:
            node["label"] = label
        if type_of is not None:
            node["type"] = type_of
        if arcs is not None:
            node["arcs"] = _merge_arcs(node.get("arcs", {}), arcs)

    def node_label(self, dcid: str) -> str | None:
        result = self._graph.node_label(dcid)
        self._record_node(dcid)
        return result

    def node_arcs(self, dcid: str) -> dict | None:
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.node_arcs(dcid)
        if result is not None:
            label = self._graph.node_label(dcid)
            node_type = self._graph.node_type(dcid)
            self._merge_node(dcid, label=label, type_of=node_type, arcs=_strip_secrets(result))
        return result

    def node_type(self, dcid: str) -> str | None:
        return self._graph.node_type(dcid)

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None:
        # Unrecorded: the replaying `FakeGraph` reads declarations from node arcs.
        return self._graph.default_facet_policy(stat_var=stat_var, axis=axis)

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, FacetDefaultPolicy]]:
        return self._graph.default_facet_policies(stat_vars, deadline=deadline)

    def generation_stamp(self) -> GenerationStamp:
        return self._graph.generation_stamp()

    def source_key(self) -> str:
        return self._graph.source_key()

    def un_availability(self) -> UnAvailabilityClient | None:
        return self._graph.un_availability()

    def _record_node(self, dcid: str) -> None:
        if dcid not in self._nodes:
            time.sleep(_RECORD_THROTTLE_S)
            arcs = self._graph.node_arcs(dcid)
            if arcs is not None:
                label = self._graph.node_label(dcid)
                node_type = self._graph.node_type(dcid)
                self._merge_node(dcid, label=label, type_of=node_type, arcs=_strip_secrets(arcs))

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.node_arcs_many(dcids, properties=properties, deadline=deadline)
        for dcid, arcs in result.items():
            if arcs is None:
                continue
            type_values = arcs.get("typeOf", ())
            name_values = arcs.get("name", ())
            self._merge_node(
                dcid,
                label=name_values[0] if name_values else None,
                type_of=type_values[0] if type_values else None,
            )
        return result

    def node_arc_targets_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[ArcTarget, ...]] | None]:
        """Records what `FakeGraph.node_arc_targets_many` replays, including each target's name and
        type on its node.
        """
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.node_arc_targets_many(dcids, properties=properties, deadline=deadline)
        for dcid, targets in result.items():
            if targets is None:
                continue
            type_values = targets.get("typeOf", ())
            arcs: dict[str, dict[str, list[dict[str, str]]]] = {}
            for prop, values in targets.items():
                if prop in ("name", "typeOf"):
                    continue
                arcs[prop] = {
                    "nodes": [
                        {"dcid": t.value} if t.name or t.types else {"value": t.value}
                        for t in values
                    ]
                }
                for target in values:
                    if target.name or target.types:
                        self._merge_node(
                            target.value,
                            label=target.name,
                            type_of=target.types[0] if target.types else None,
                        )
            self._merge_node(
                dcid,
                label=display_name((t.value for t in targets.get("name", ())), dcid),
                type_of=type_values[0].value if type_values else None,
                arcs=arcs or None,
            )
        return result

    def node_names_many(
        self,
        dcids: Sequence[str],
        *,
        deadline: float | None = None,
    ) -> dict[str, tuple[str, ...]]:
        return self._graph.node_names_many(dcids, deadline=deadline)

    def resolve_by_arc(
        self,
        names: Sequence[str],
        *,
        arc: str,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.resolve_by_arc(names, arc=arc, deadline=deadline)
        type_of = _arc_type_of(arc)
        for name, dcids in result.items():
            if not dcids:
                continue
            dcid = dcids[0]
            if type_of == "Country":
                self._resolve[name] = dcid
            elif type_of in ("Continent", "UNGeoRegion"):
                self._places[name] = {"dcid": dcid, "type_of": type_of}
        return result

    def child_places_batch(
        self,
        parent_dcids: list[str],
        child_type: str,
        *,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.child_places_batch(parent_dcids, child_type, deadline=deadline)
        for parent, children in result.items():
            self._children.setdefault(parent, {})[child_type] = children
        return result

    def detect_svs(self, query: str) -> Detection:
        return admit_legs(
            self.detect_legs(query), catalogue=current_catalogue(), detect_k=settings().detect_k
        )

    def detect_legs(self, query: str) -> DetectLegs:
        time.sleep(_RECORD_THROTTLE_S)
        legs = self._graph.detect_legs(query)
        self._detect[query] = detect_legs_to_json(legs)
        return legs

    def observation_facets(self, *, stat_var: str, entity: str, needs_dates: bool = False):
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.observation_facets(
            stat_var=stat_var, entity=entity, needs_dates=needs_dates
        )
        self._upsert_obs(f"{stat_var}|{entity}", result)
        return result

    def _upsert_obs(self, key: str, facets: list) -> None:
        """Only date-less entries are upgraded. A facetId match replaces the entry; a legacy match
        adds dates and values only. To refresh a key, delete it from `graph_obs.json`.
        """
        if key not in self._obs:
            self._obs[key] = [_facet_to_graph_obs_dict(f) for f in facets]
            return
        candidates = [entry for entry in self._obs[key] if "dates" not in entry]
        claims = _claim_facets_for_key(candidates, facets)
        for stored_entry in candidates:
            f, reason = claims[id(stored_entry)]
            if f is None:
                print(f"refusing upgrade for {key!r}: {reason}", file=sys.stderr)
                continue
            if not f.dates:
                continue
            if stored_entry.get("facetId"):
                stored_entry.clear()
                stored_entry.update(_facet_to_graph_obs_dict(f))
                continue
            stored_entry["dates"] = list(f.dates)
            stored_entry["values"] = list(f.values)

    def observation_facets_batch(
        self,
        stat_vars: list[str],
        entities: list[str],
        needs_dates: bool = False,
        *,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ):
        if not stat_vars or not entities:
            return {}
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.observation_facets_batch(
            stat_vars, entities, needs_dates, max_bytes=max_bytes, deadline=deadline
        )
        for sv, by_entity in result.items():
            for entity, facets in by_entity.items():
                self._upsert_obs(f"{sv}|{entity}", facets)
        return result

    def observation_read_groups(
        self, stat_vars: list[str], entities: list[str], needs_dates: bool = False
    ) -> list[list[str]]:
        return self._graph.observation_read_groups(stat_vars, entities, needs_dates)

    def entities_with_data(
        self,
        variable_dcids: list[str],
        entity_dcids: list[str],
        *,
        max_bytes: int | None = None,
    ) -> list[str]:
        if not variable_dcids or not entity_dcids:
            return []
        facets = self.observation_facets_batch(variable_dcids, entity_dcids)
        return [
            entity for entity in entity_dcids if any(facets[var][entity] for var in variable_dcids)
        ]

    def entities_with_data_by_variable(
        self, variable_dcids: list[str], entity_dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        if not variable_dcids or not entity_dcids:
            return {}
        facets = self.observation_facets_batch(variable_dcids, entity_dcids)
        return {
            var: [entity for entity in entity_dcids if facets[var][entity]]
            for var in variable_dcids
        }

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.node_arcs_batch(dcids, deadline=deadline)
        for dcid, arcs in result.items():
            if arcs is not None:
                self._merge_node(dcid, arcs=_strip_secrets(arcs))
        return result

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.node_labels_batch(dcids)
        for dcid, label in result.items():
            self._merge_node(dcid, label=label)
        return result

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        """A node of several types is recorded as a `typeOf` arc too, which the fake reads first."""
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.node_types_batch(dcids)
        for dcid, types in result.items():
            arcs = {"typeOf": {"nodes": [{"dcid": t} for t in types]}} if len(types) > 1 else None
            self._merge_node(dcid, type_of=types[0], arcs=arcs)
        return result

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        missing = [
            dcid
            for dcid in dcids
            if self._nodes.get(dcid) is None or "arcs" not in self._nodes[dcid]
        ]
        if missing:
            time.sleep(_RECORD_THROTTLE_S)
            fetched = self._graph.node_arcs_batch(missing)
            for dcid, arcs in fetched.items():
                if arcs is not None:
                    self._merge_node(dcid, arcs=_strip_secrets(arcs))
        result: dict[str, tuple[str, ...]] = {}
        for dcid in dcids:
            node = self._nodes.get(dcid)
            arcs = node.get("arcs") if node is not None else None
            result[dcid] = tuple(dcids_for(arcs, "observationProperties")) if arcs else ()
        return result

    def exists(self, dcid: str) -> bool:
        return self._graph.exists(dcid)

    def child_dcids(self, parent_dcid: str) -> list[str]:
        time.sleep(_RECORD_THROTTLE_S)
        children = self._graph.child_dcids(parent_dcid)
        for dcid in children:
            self._record_node(dcid)
        return children

    def enum_members(self, property_dcid: str) -> list[str]:
        time.sleep(_RECORD_THROTTLE_S)
        members = self._graph.enum_members(property_dcid)
        self._enum_members[property_dcid] = members
        return members

    def currency_units(self, *, deadline: float | None = None) -> dict[str, str]:
        time.sleep(_RECORD_THROTTLE_S)
        units = self._graph.currency_units(deadline=deadline)
        self._currency_units.update(units)
        return units

    def node_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, SubjectsPage]:
        time.sleep(_RECORD_THROTTLE_S)
        result = self._graph.node_subjects_many(
            dcids, property=property, max_results=max_results, deadline=deadline
        )
        for page in result.values():
            for subject_dcid in page.dcids:
                self._record_node(subject_dcid)
        return result


def _facet_to_dict(facet) -> dict:
    return {
        "earliestDate": facet.earliest_date,
        "latestDate": facet.latest_date,
        "obsCount": facet.obs_count,
        "dates": list(facet.dates),
        "values": list(facet.values),
        **({"provenanceId": facet.provenance_id} if facet.provenance_id else {}),
        **({"measurementMethod": facet.measurement_method} if facet.measurement_method else {}),
        **({"unit": facet.unit} if facet.unit else {}),
        **({"scalingFactor": facet.scaling_factor} if facet.scaling_factor else {}),
        **({"facetId": facet.facet_id} if facet.facet_id else {}),
    }


def _availability_key(
    component: str,
    variables: Sequence[str],
    filters: Mapping[str, Sequence[str]] | None,
    time_period: str | Sequence[str] | None = None,
) -> str:
    key = f"{component}|variables={','.join(sorted(set(variables)))}"
    if filters:
        parts = ";".join(f"{role}={filter_text(filt)}" for role, filt in sorted(filters.items()))
        key = f"{key}|{parts}"
    if time_period is not None:
        period_text = time_period if isinstance(time_period, str) else ",".join(time_period)
        key = f"{key}@time_period={period_text}"
    return key


def _role_tuple_key(variable: str, role_tuple: Sequence[tuple[str, str]]) -> str:
    parts = ",".join(f"{role}={dcid}" for role, dcid in sorted(role_tuple))
    return f"{variable}|{parts}"


class _RecordingSdmx:
    def __init__(self, live_sdmx, obs: dict, availability: dict):
        self._sdmx = live_sdmx
        self._obs = obs
        self._availability = availability

    def source_key(self) -> str:
        return self._sdmx.source_key()

    def _upsert_role_facets(self, key: str, facets) -> None:
        stored = self._obs.setdefault(key, [])
        for f in facets:
            if f.facet_id is None:
                continue
            existing_idx = next(
                (i for i, entry in enumerate(stored) if entry.get("facetId") == f.facet_id),
                None,
            )
            if existing_idx is None:
                stored.append(_facet_to_dict(f))
                continue

            existing = stored[existing_idx]
            observations = dict(
                zip(existing.get("dates", []), existing.get("values", []), strict=True)
            )
            observations.update(zip(f.dates, f.values, strict=True))
            dates = sorted(observations)
            merged = _facet_to_dict(f)
            merged["dates"] = dates
            merged["values"] = [observations[date] for date in dates]
            merged["obsCount"] = len(dates)
            merged["earliestDate"] = dates[0] if dates else None
            merged["latestDate"] = dates[-1] if dates else None
            stored[existing_idx] = merged

    def role_series(
        self,
        *,
        variables,
        entities,
        facet_ids,
        time_period=None,
        max_rows,
        max_bytes,
        deadline=None,
    ):
        time.sleep(_RECORD_THROTTLE_S)
        result = self._sdmx.role_series(
            variables=variables,
            entities=entities,
            facet_ids=facet_ids,
            time_period=time_period,
            max_rows=max_rows,
            max_bytes=max_bytes,
            deadline=deadline,
        )
        for variable, role_groups in result.items():
            for role_tuple, facets in role_groups.items():
                self._upsert_role_facets(_role_tuple_key(variable, role_tuple), facets)
        return result

    def availability_values(
        self,
        *,
        variables,
        component,
        filters=None,
        time_period=None,
        max_values=None,
        max_bytes=None,
        deadline=None,
        read_seconds=None,
    ):
        time.sleep(_RECORD_THROTTLE_S)
        result = self._sdmx.availability_values(
            variables=variables,
            component=component,
            filters=filters,
            time_period=time_period,
            max_values=max_values,
            max_bytes=max_bytes,
            deadline=deadline,
            read_seconds=read_seconds,
        )
        self._availability[_availability_key(component, variables, filters, time_period)] = list(
            result
        )
        return result

    def subject_observations(
        self,
        *,
        variables,
        places,
        facet_ids=None,
        latest_only: bool = True,
        max_rows=None,
        max_bytes=None,
    ):
        time.sleep(_RECORD_THROTTLE_S)
        return self._sdmx.subject_observations(
            variables=variables,
            places=places,
            facet_ids=facet_ids,
            latest_only=latest_only,
            max_rows=max_rows,
            max_bytes=max_bytes,
        )


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)
    print(f"  Wrote {path}")


_MAX_ATTEMPTS = 5


def record_cases(
    cases: Sequence[Case],
    resolve: Callable[[Case], None],
    *,
    attempts: int = _MAX_ATTEMPTS,
) -> dict[str, Exception]:
    failures: dict[str, Exception] = {}
    for case in cases:
        print(f"  Recording {case.id}: {case.query!r}")
        for attempt in range(1, attempts + 1):
            try:
                resolve(case)
                break
            except Exception as exc:
                if attempt == attempts:
                    failures[case.id] = exc
                    break
                wait = 2**attempt
                print(f"    attempt {attempt} FAIL ({exc}); retrying in {wait}s")
                time.sleep(wait)
    return failures


def failure_report(failures: Mapping[str, Exception]) -> str:
    lines = [f"  {case_id}: {exc!r}" for case_id, exc in failures.items()]
    return "\n".join(
        [f"Recording failed for {len(failures)} case(s); no fixture file was written:", *lines]
    )


def main() -> None:
    import argparse

    from dfo_apis.search.models.request import ResolveRequest
    from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
    from dfo_apis.search.runtime.clients.llm import LLM
    from search.eval.cases import load_case_files
    from search.eval.live_clients import bind_run_catalogue
    from search.eval.runner import build_request

    parser = argparse.ArgumentParser(description="Search fixture recorder")
    parser.add_argument(
        "--file",
        default="standard",
        help="Corpus case file to record, by stem (default: standard; other values: 'sdg').",
    )
    parser.add_argument(
        "--ids",
        default=None,
        help="Comma-separated case ids to record (intersected with --file).",
    )
    args = parser.parse_args()
    if not os.environ.get("RESOLVEKIT_CACHE_DIR"):
        raise SystemExit(
            "RESOLVEKIT_CACHE_DIR is unset: the entity resolver needs a cache directory. "
            "Run `just record-fixtures` (which defaults it), or export it."
        )
    stem = args.file
    only_ids = {i.strip() for i in args.ids.split(",")} if args.ids else None

    print(f"Search fixture recorder (file={stem!r}; requires GEMINI_API_KEY and graph access)")

    case_files = load_case_files()
    if stem not in case_files:
        raise SystemExit(f"no corpus case file {stem!r}; choose from {sorted(case_files)}")
    cases = [c for c in case_files[stem] if only_ids is None or c.id in only_ids]
    if only_ids:
        print(f"Recording only ids: {sorted(only_ids)}")
    print(f"Found {len(cases)} cases in {stem!r} to record")

    def _load_existing(name: str) -> dict:
        path = _FIXTURES_DIR / name
        if path.exists():
            with open(path) as _f:
                return json.load(_f)
        return {}

    llm_store: dict = _load_existing("llm_responses.json")
    nodes_store: dict = _load_existing("graph_nodes.json")
    obs_store: dict = _load_existing("graph_obs.json")
    detect_store: dict = _load_existing("graph_detect.json")
    resolve_store: dict = _load_existing("graph_resolve.json")
    places_store: dict = _load_existing("graph_places.json")
    children_store: dict = _load_existing("graph_children.json")
    enum_members_store: dict = _load_existing("graph_enum_members.json")
    currency_units_store: dict = _load_existing("graph_currency_units.json")
    sdmx_obs_store: dict = _load_existing("sdmx_obs.json")
    sdmx_availability_store: dict = _load_existing("sdmx_availability.json")

    # Recording binds the served release and catalogue for the code index, and each resolve the
    # permissive catalogue replay binds, so every read replay makes is recorded before admission.
    bind_run_catalogue()
    catalogue = FakeCatalogue()
    live_graph = LiveGraphClient.from_search_settings()
    live_llm = LLM()
    rec_graph = _RecordingGraph(
        live_graph,
        nodes_store,
        obs_store,
        detect_store,
        resolve_store,
        places_store,
        children_store,
        enum_members_store,
        currency_units_store,
    )
    rec_llm = _RecordingLLM(live_llm, llm_store)

    from dfo_apis.search.retrieval.clients.sdmx import LiveSdmxClient

    live_sdmx = LiveSdmxClient()
    rec_sdmx = _RecordingSdmx(live_sdmx, sdmx_obs_store, sdmx_availability_store)

    import asyncio
    from unittest.mock import patch

    from search.engine.core import resolve_async

    def resolve(case: Case) -> None:
        request = ResolveRequest.model_validate(build_request(case))
        with (
            bound_catalogue(catalogue),
            patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime),
        ):
            asyncio.run(
                resolve_async(
                    request, identity_version="spec1", graph=rec_graph, llm=rec_llm, sdmx=rec_sdmx
                )
            )

    failures = record_cases(cases, resolve)
    if failures:
        raise SystemExit(failure_report(failures))

    print("\nWriting fixture files...")
    _write_json(_FIXTURES_DIR / "llm_responses.json", llm_store)
    _write_json(_FIXTURES_DIR / "graph_nodes.json", nodes_store)
    _write_json(_FIXTURES_DIR / "graph_obs.json", obs_store)
    _write_json(_FIXTURES_DIR / "graph_detect.json", detect_store)
    _write_json(_FIXTURES_DIR / "graph_resolve.json", resolve_store)
    _write_json(_FIXTURES_DIR / "graph_places.json", places_store)
    _write_json(_FIXTURES_DIR / "graph_children.json", children_store)
    _write_json(_FIXTURES_DIR / "graph_enum_members.json", enum_members_store)
    _write_json(_FIXTURES_DIR / "graph_currency_units.json", currency_units_store)
    _write_json(_FIXTURES_DIR / "sdmx_obs.json", sdmx_obs_store)
    _write_json(_FIXTURES_DIR / "sdmx_availability.json", sdmx_availability_store)

    print("\nDone. Run 'uv run pytest -q tests/fixtures tests/apis/search' to verify.")


if __name__ == "__main__":
    main()
