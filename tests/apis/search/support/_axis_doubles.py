from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from tests.fixtures import FakeGraph

_GENERATION_TOKENS = itertools.count()


@dataclass
class AxisConfirmingGraphReader:
    """The reverse query reads the family alone; `graph` answers the arcs of a node outside it."""

    family_arcs: Mapping[str, Mapping[str, object]]
    inner: GraphReader | None = None
    graph: FakeGraph | None = None
    _token: str = field(
        default_factory=lambda: f"axis-confirming-{next(_GENERATION_TOKENS)}", init=False
    )

    def generation_stamp(self) -> GenerationStamp:
        """A separate token, so two doubles' families never share a cached member group."""
        return GenerationStamp(token=self._token)

    def source_key(self) -> str:
        return f"axis-double-{self._token}"

    def _asserted_dcids(self, arcs: Mapping[str, object], prop: str) -> set[str]:
        nodes = arcs.get(prop, {}).get("nodes", [])  # type: ignore[union-attr]
        return {n["dcid"] for n in nodes if "dcid" in n}

    def _asserted_values(self, arcs: Mapping[str, object], prop: str) -> tuple[str, ...]:
        nodes = arcs.get(prop, {}).get("nodes", [])  # type: ignore[union-attr]
        return tuple(n["dcid"] if "dcid" in n else n.get("value", UNRESOLVED_NODE) for n in nodes)

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        matches = []
        for stat_var, arcs in self.family_arcs.items():
            if dcid not in self._asserted_dcids(arcs, property):
                continue
            if all(
                want in self._asserted_dcids(arcs, key) for key, want in (filters or {}).items()
            ):
                matches.append(stat_var)
        ordered = tuple(sorted(matches))
        if len(ordered) > max_results:
            return SubjectPage(dcids=ordered[:max_results], truncated=True)
        return SubjectPage(dcids=ordered, truncated=False)

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        known = [dcid for dcid in dcids if dcid in self.family_arcs]
        unknown = [dcid for dcid in dcids if dcid not in self.family_arcs]
        result: dict[str, dict[str, tuple[str, ...]] | None] = {
            dcid: {prop: self._asserted_values(self.family_arcs[dcid], prop) for prop in properties}
            for dcid in known
        }
        if unknown and self.graph is not None:
            for dcid in unknown:
                arcs = self.graph.node_arcs(dcid)
                result[dcid] = (
                    None
                    if arcs is None
                    else {prop: self._asserted_values(arcs, prop) for prop in properties}
                )
        elif unknown:
            result.update(self._delegate("node_arcs_many", unknown, properties=properties))
        return result

    def node_names_many(
        self,
        dcids: Sequence[str],
        *,
        deadline: float | None = None,
    ) -> dict[str, tuple[str, ...]]:
        known = [dcid for dcid in dcids if dcid in self.family_arcs]
        unknown = [dcid for dcid in dcids if dcid not in self.family_arcs]
        result: dict[str, tuple[str, ...]] = {
            dcid: self._asserted_values(self.family_arcs[dcid], "name") for dcid in known
        }
        if unknown:
            delegated = self._delegate("node_names_many", unknown)
            assert isinstance(delegated, dict)
            result.update(delegated)
        return result

    def _delegate(self, method: str, *args: object, **kwargs: object) -> object:
        if self.inner is None:
            raise NotImplementedError(
                f"AxisConfirmingGraphReader.{method} has no inner double to delegate to"
            )
        return getattr(self.inner, method)(*args, **kwargs)

    def node_label(self, dcid: str) -> str | None:
        return self._delegate("node_label", dcid)

    def variable_facets_batch(
        self, *, stat_var: str, entities, needs_dates: bool = False, deadline: float | None = None
    ):
        return self._delegate(
            "variable_facets_batch",
            stat_var=stat_var,
            entities=entities,
            needs_dates=needs_dates,
            deadline=deadline,
        )

    def default_facet_policy(self, *, stat_var: str, axis: str):
        return self._delegate("default_facet_policy", stat_var=stat_var, axis=axis)

    def node_arc_values(self, dcid: str, *, properties):
        return self._delegate("node_arc_values", dcid, properties=properties)


def axis_confirming_reader(
    *stat_var_dcids: str, graph: FakeGraph | None = None, inner: GraphReader | None = None
) -> AxisConfirmingGraphReader:
    reader_graph = graph if graph is not None else FakeGraph()
    return AxisConfirmingGraphReader(
        family_arcs={sv: reader_graph.node_arcs(sv) for sv in stat_var_dcids},
        inner=inner,
        graph=reader_graph,
    )


TOTAL_POPULATION_INDIA_FAMILY = (
    "dc/v78t45118s0bb",
    "Count_Person_Female_ForeignBorn_PlaceOfBirthEurope",
    "Count_Person_Employed_NACE/F",
    "indianCensus/Count_Person_Religion_Muslim",
    "Count_Person_Female_TwoOrMoreRaces",
    "Count_Person_Urban_Female",
    "Count_Person_Literate",
    "Count_Person_EducationalAttainment1StGrade",
    "Count_Person_ResidesInGroupQuarters",
    "Count_Person_WithHealthInsurance",
    "Count_Person_Female_MarriedAndNotSeparated",
)
