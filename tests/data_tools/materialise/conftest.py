from __future__ import annotations

import itertools
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from tests.data_tools.materialise._scope_availability import ScopeAvailability
from tests.fixtures.provenance import arc_targets

if TYPE_CHECKING:
    from dfo_frame_grammar import Frame

    from dfo_data_tools.materialise.run.request import MaterialisationResult

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def read_fixture_text(name: str) -> str:
    """Line endings are not normalised."""
    return (FIXTURES_DIR / name).read_bytes().decode("utf-8")


def only_chunk(result: MaterialisationResult) -> Frame:
    chunks = list(result.frame_chunks())
    assert len(chunks) == 1, f"expected exactly one frame chunk, got {len(chunks)}"
    return chunks[0]


# A generation token per fake, so no two share memoised default scopes; the prefix keeps them apart
# from `tests.fixtures.FakeGraph`'s.
_FAKE_GENERATIONS = itertools.count()

_PLACE_NODE: Mapping[str, tuple[str, ...]] = {"typeOf": ("Place",)}


def as_read(facets: Sequence[Facet], *, needs_dates: bool) -> list[Facet]:
    """Without `needs_dates`, facets come complete but undated, as the graph's undated parse leaves
    them.
    """
    if needs_dates:
        return list(facets)
    return [replace(facet, dates=(), values=(), dates_complete=True) for facet in facets]


class FakeGraphReader:
    """`facets` keys are `(stat_var, entity)`, `policies` `(stat_var, axis)` and `child_places`
    `(parent, child_type)`. A place in `facets` is a node typed `Place` unless `arcs` has it.
    Without a `subjects` page, `node_subjects` scans `arcs` in reverse.
    """

    def __init__(
        self,
        *,
        facets: Mapping[tuple[str, str], list[Facet]] = {},
        policies: Mapping[tuple[str, str], FacetDefaultPolicy] = {},
        labels: Mapping[str, str] = {},
        arcs: Mapping[str, Mapping[str, tuple[str, ...]]] = {},
        subjects: Mapping[tuple[str, str], SubjectPage] = {},
        child_places: Mapping[tuple[str, str], list[str]] = {},
    ) -> None:
        self._facets = facets
        self._policies = policies
        self._labels = labels
        self._calls_lock = threading.Lock()
        self._arcs = arcs
        self._subjects = subjects
        self._child_places = child_places
        self.calls: dict[str, int] = {
            "node_label": 0,
            "node_labels_batch": 0,
            "variable_facets_batch": 0,
            "observation_facets_batch_many": 0,
            "child_places_batch": 0,
            "entities_with_data_by_variable": 0,
            "default_facet_policy": 0,
            "node_arc_values": 0,
            "node_subjects": 0,
            "node_arcs_many": 0,
            "node_arc_targets_many": 0,
            "node_names_many": 0,
        }
        self.last_individual_probe_budget: int | None = None
        self.node_arcs_many_calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.presence_reads: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.facet_reads: list[tuple[str, bool]] = []
        self._place_nodes = frozenset(entity for _stat_var, entity in facets)
        self._generation = FakeGeneration(token=f"fake-graph-reader-{next(_FAKE_GENERATIONS)}")

    def source_key(self) -> str:
        return "fake-graph"

    def generation_stamp(self) -> GenerationStamp:
        return self._generation.stamp()

    def un_availability(self) -> None:
        return None

    def scope_availability(self) -> ScopeAvailability:
        return ScopeAvailability(data=[key for key, found in self._facets.items() if found])

    def _count(self, method: str) -> None:
        with self._calls_lock:
            self.calls[method] += 1

    def node_label(self, dcid: str) -> str | None:
        self._count("node_label")
        return self._labels.get(dcid)

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        self._count("node_labels_batch")
        return {dcid: self._labels[dcid] for dcid in dict.fromkeys(dcids) if dcid in self._labels}

    def _facets_at(self, stat_var: str, entity: str, *, needs_dates: bool) -> list[Facet]:
        return as_read(self._facets.get((stat_var, entity), []), needs_dates=needs_dates)

    def variable_facets_batch(
        self,
        *,
        stat_var: str,
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
    ) -> dict[str, list[Facet]]:
        self._count("variable_facets_batch")
        with self._calls_lock:
            self.facet_reads.append(("variable_facets_batch", needs_dates))
        return {
            entity: self._facets_at(stat_var, entity, needs_dates=needs_dates)
            for entity in entities
        }

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        needs_dates: bool = False,
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        self._count("observation_facets_batch_many")
        with self._calls_lock:
            self.facet_reads.append(("observation_facets_batch_many", needs_dates))
        return {
            stat_var: {
                entity: self._facets_at(stat_var, entity, needs_dates=needs_dates)
                for entity in entities
            }
            for stat_var in stat_vars
        }

    def child_places_batch(
        self, parent_dcids: Sequence[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]:
        self._count("child_places_batch")
        return {
            parent: list(self._child_places.get((parent, child_type), []))
            for parent in parent_dcids
        }

    def entities_with_data_by_variable(
        self,
        variable_dcids: Sequence[str],
        entity_dcids: Sequence[str],
        *,
        deadline: float | None = None,
    ) -> dict[str, list[str]]:
        self._count("entities_with_data_by_variable")
        with self._calls_lock:
            self.presence_reads.append((tuple(variable_dcids), tuple(entity_dcids)))
        return {
            stat_var: [entity for entity in entity_dcids if self._facets.get((stat_var, entity))]
            for stat_var in variable_dcids
        }

    def default_facet_policy(self, *, stat_var: str, axis: str) -> FacetDefaultPolicy | None:
        self._count("default_facet_policy")
        return self._policies.get((stat_var, axis))

    def un_observation_reader(self) -> None:
        return None

    def node_arc_values(
        self, dcid: str, *, properties: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        self._count("node_arc_values")
        node = self._arcs.get(dcid, {})
        return {prop: tuple(dict.fromkeys(node.get(prop, ()))) for prop in properties}

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        self._count("node_subjects")
        page = self._subjects.get((dcid, property))
        if page is not None:
            return SubjectPage(dcids=tuple(dict.fromkeys(page.dcids)), truncated=page.truncated)
        matches = [
            subject
            for subject, node in self._arcs.items()
            if dcid in node.get(property, ())
            and all(value in node.get(key, ()) for key, value in (filters or {}).items())
        ]
        return SubjectPage(dcids=tuple(matches[:max_results]), truncated=len(matches) > max_results)

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        self._count("node_arcs_many")
        self.last_individual_probe_budget = individual_probe_budget
        self.node_arcs_many_calls.append((tuple(dcids), tuple(properties)))
        result: dict[str, dict[str, tuple[str, ...]] | None] = {}
        for dcid in dcids:
            node = self._arcs.get(dcid, _PLACE_NODE if dcid in self._place_nodes else None)
            result[dcid] = (
                {prop: tuple(dict.fromkeys(node.get(prop, ()))) for prop in properties}
                if node is not None
                else None
            )
        return result

    def node_arc_targets_many(self, dcids, *, properties, deadline=None):
        self._count("node_arc_targets_many")
        return arc_targets(
            self.node_arcs_many(dcids, properties=properties, deadline=deadline), self._arcs
        )

    def node_names_many(
        self,
        dcids: Sequence[str],
        *,
        deadline: float | None = None,
    ) -> dict[str, tuple[str, ...]]:
        self._count("node_names_many")
        result: dict[str, tuple[str, ...]] = {}
        for dcid in dict.fromkeys(dcids):
            node = self._arcs.get(dcid, {})
            result[dcid] = tuple(
                dict.fromkeys(
                    value for prop in ("name", "alternateName") for value in node.get(prop, ())
                )
            )
        return result
