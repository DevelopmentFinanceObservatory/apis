"""A graph client over two Data Commons, our mixer (DFO and base) and the UN System Data Commons,
routing each read by dcid.

Every facet returned has passed the request catalogue's admission (`admit_facets`). Node schema
facts are answered from the catalogue's tables where they have the node; a dcid they lack is out of
their scope, not absent, and is read from its backend. With the UN origin off, UN dcids read as
absent and go to neither backend.

Each method reads the request's catalogue once, at entry, on the caller's thread.
"""

from __future__ import annotations

import contextvars
import logging
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Self

from dfo_data_tools.datacommons.graph.client import (
    GraphClient,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphReadError,
)
from dfo_data_tools.datacommons.graph.wire.arcs import (
    parse_arcs,
)
from dfo_data_tools.datacommons.graph.wire.facets import (
    DEFAULT_FACET_ARCS,
    Facet,
    FacetDefaultPolicy,
    declared_facet_policies,
    declared_facet_policy,
)
from dfo_data_tools.datacommons.graph.wire.records import (
    ArcSubject,
    ArcSubjectPage,
    ArcTarget,
    SubjectPage,
    SubjectsCoverageFlag,
)
from dfo_data_tools.indexes.binding.catalogue import (
    current_catalogue,
    note_un_blocked_places,
    record_un_read_failure,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    Catalogue,
    admitted_provenances,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import (
    LIVE,
    OMITTED,
    RESOLVE_PATH,
    SERIES_ARC,
    UnAvailabilityClient,
    Unmirrored,
    admit_facets,
    arcs_mirrored,
    is_un_dcid,
    scan_places,
    split_live,
    subject_arcs,
    table_arc_values,
    table_arcs,
    table_exists,
    table_label,
    table_names,
    table_observation_properties,
    table_subjects,
    table_type,
    table_types,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO, UN_ID_PREFIX, UN_SYSTEM
from dfo_data_tools.platform.generation.stamp import (
    GenerationStamp,
)

logger = logging.getLogger(__name__)


def _walk_subjects(
    catalogue: Catalogue,
    dcid: str,
    *,
    property: str,
    filters: Mapping[str, str] | None,
    max_results: int,
) -> SubjectPage | None:
    """The stored walk page for exactly this read, or `None` when there is none or `max_results`
    passes the stored cap, since subjects past the cap are unknown.
    """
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


class OriginGraphClient:
    """Routes reads between our mixer (`ours`) and the UN deployment (`un`) and admits every facet.

    Reads raise `CatalogueNotBound` when no catalogue is bound. Where both backends are read,
    `max_bytes` and `individual_probe_budget` apply to each separately. Without `un_availability`,
    a request that names no place is not served for a UN variable.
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
        try:
            self._ours.close()
        finally:
            try:
                self._un.close()
            finally:
                if self._un_availability is not None:
                    self._un_availability.close()

    def generation_stamp(self) -> GenerationStamp:
        """Our mixer's stamp only: the UN backend's caches key on `UnGeneration`."""
        return self._ours.generation_stamp()

    def source_key(self) -> str:
        return f"{self._ours.source_key()}+{self._un.source_key()}"

    def mixer_graph(self) -> GraphClient:
        """Reads through it skip routing and the catalogue's tables, so send it only mixer dcids."""
        return self._ours

    def un_graph(self) -> GraphClient:
        """Reads through it skip the `un_system_enabled` gate, so the caller checks it."""
        return self._un

    def un_availability(self) -> UnAvailabilityClient | None:
        return self._un_availability

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        return self._ours.post(path, payload, deadline=deadline)

    def node_label(self, dcid: str) -> str | None:
        return self._route_one(
            current_catalogue(), dcid, table_label, lambda backend: backend.node_label(dcid)
        )

    def node_type(self, dcid: str) -> str | None:
        return self._route_one(
            current_catalogue(), dcid, table_type, lambda backend: backend.node_type(dcid)
        )

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_labels_batch(part),
            tables=table_label,
        )

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_types_batch(part),
            tables=table_types,
        )

    def node_arcs(self, dcid: str) -> dict | None:
        return self._route_one(
            current_catalogue(), dcid, table_arcs, lambda backend: backend.node_arcs(dcid)
        )

    def node_arcs_batch(
        self, dcids: list[str], *, deadline: float | None = None
    ) -> dict[str, dict | None]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_arcs_batch(part, deadline=deadline),
            disabled=lambda: None,
            tables=table_arcs,
        )

    def exists(self, dcid: str) -> bool:
        return bool(
            self._route_one(
                current_catalogue(), dcid, table_exists, lambda backend: backend.exists(dcid)
            )
        )

    def exists_batch(self, dcids: list[str]) -> set[str]:
        catalogue = current_catalogue()
        ours, un = self._split(catalogue, dcids)
        held = {dcid: table_exists(catalogue, dcid) for dcid in (*ours, *un)}
        ours = [dcid for dcid in ours if held[dcid] is LIVE]
        un = [dcid for dcid in un if held[dcid] is LIVE]
        found_ours, found_un = self._read_both(
            (lambda: self._ours.exists_batch(ours)) if ours else None,
            (lambda: self._un.exists_batch(un)) if un else None,
        )
        mirrored = {dcid for dcid, answer in held.items() if answer is True}
        return (found_ours or set()) | (found_un or set()) | mirrored

    def node_arc_values(
        self, dcid: str, *, properties: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        def tables(catalogue: Catalogue, dcid: str) -> dict[str, tuple[str, ...]] | Unmirrored:
            arcs = table_arcs(catalogue, dcid)
            if isinstance(arcs, Unmirrored):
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
            tables=lambda catalogue, dcid: table_arc_values(catalogue, dcid, properties),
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
        """Read live: the tables have no target names."""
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
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_all_arc_targets_many(part, deadline=deadline),
            disabled=lambda: None,
        )

    def arcs_complete(self, dcid: str) -> bool:
        return arcs_mirrored(dcid, catalogue=current_catalogue())

    def node_names_many(
        self, dcids: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, tuple[str, ...]]:
        return self._route_many(
            current_catalogue(),
            dcids,
            lambda backend, part: backend.node_names_many(part, deadline=deadline),
            disabled=tuple,
            tables=table_names,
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
        """Routes on every name in the read, since a subject with an arc to a UN node lives only on
        the UN deployment: one UN name anywhere sends it there. A read also naming a node only
        our graph has therefore returns an empty page.
        """
        catalogue = current_catalogue()
        arcs = subject_arcs(dcid, property, filters)
        held = table_subjects(catalogue, arcs, max_results=max_results)
        if not isinstance(held, Unmirrored):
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
        """`node_subjects` with names and declaring provenances. The tables have neither, so every
        read is live.
        """
        backend = self._subjects_backend(current_catalogue(), subject_arcs(dcid, property, filters))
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
        ) -> tuple[tuple[str, ...], SubjectsCoverageFlag] | Unmirrored:
            page = table_subjects(catalogue, [(property, dcid)], max_results=max_results)
            if isinstance(page, Unmirrored):
                return page
            return (page.dcids, "capped" if page.truncated else "complete")

        return self._route_subjects_many(
            catalogue,
            dcids,
            property=property,
            read=read,
            disabled=disabled,
            tables=tables if property == SERIES_ARC else None,
        )

    def node_arc_subjects_many(
        self,
        dcids: Sequence[str],
        *,
        property: str,
        max_results: int,
        deadline: float | None = None,
    ) -> dict[str, tuple[tuple[ArcSubject, ...], SubjectsCoverageFlag]]:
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
            tables=table_observation_properties,
        )

    def enum_members(self, property_dcid: str) -> list[str]:
        backend = self._backend(current_catalogue(), property_dcid)
        return [] if backend is None else backend.enum_members(property_dcid)

    def resolve_by_arc(
        self, names: Sequence[str], *, arc: str, deadline: float | None = None
    ) -> dict[str, list[str]]:
        return self._ours.resolve_by_arc(names, arc=arc, deadline=deadline)

    def resolve_indicators(
        self, query: str, *, target: str, un: bool = False, deadline: float | None = None
    ) -> dict:
        """With the UN origin off, a UN resolve sends nothing."""
        backend = self._backend(current_catalogue(), UN_ID_PREFIX) if un else self._ours
        if backend is None:
            return {"entities": []}
        return backend.post(
            RESOLVE_PATH,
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
        arc = DEFAULT_FACET_ARCS.get(axis)
        if arc is None:
            return None
        dcid = stat_var.removeprefix("dcid:")
        refs = self.node_arc_values(dcid, properties=[arc])[arc]
        return declared_facet_policy(dcid, arc=arc, refs=refs)

    def default_facet_policies(
        self, stat_vars: Sequence[str], *, deadline: float | None = None
    ) -> dict[str, dict[str, FacetDefaultPolicy]]:
        dcids = list(dict.fromkeys(stat_vars))
        return declared_facet_policies(self.node_arcs_batch(dcids, deadline=deadline))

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
        """`stat_vars` split, in order, into groups read separately, for a caller that may stop
        early. The UN backend reads by GET under a URL budget.
        """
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
        return self

    def withheld_at(
        self,
        variables: Sequence[str],
        entities: Sequence[str],
        *,
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, tuple[str, ...]]:
        """Per entity, the provenances with data where the catalogue admits no facet of that
        variable and entity.

        Reads each backend with no domain filter. Provenances outside the source scope are not
        named, since the request left them out. A UN variable the tables do not have is not read,
        except that one of an excluded indicator names every provenance.
        """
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
                if variable in excluded or not admitted_provenances(
                    catalogue, variable, provenances
                ):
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
        by_entity = self.withheld_at(variables, entities, deadline=deadline, max_bytes=max_bytes)
        return tuple(
            dict.fromkeys(provenance for held in by_entity.values() for provenance in held)
        )

    def entities_with_data(
        self, variable_dcids: list[str], entity_dcids: list[str], *, max_bytes: int | None = None
    ) -> list[str]:
        """Entities where any of the variables has admitted data, in input order.

        The variable table answers only for base data. It does not say which provenance or unit a
        variable has at a place, so under a source scope or a unit pin every place is read live.
        """
        catalogue = current_catalogue()
        if not variable_dcids or not entity_dcids:
            return []
        dfo, base, un = self._by_origin(catalogue, variable_dcids)
        live_base, table_base = split_live(catalogue, base)
        wanted = list(dict.fromkeys(entity_dcids))
        off_scan = [entity for entity in wanted if not catalogue.is_scan_place(entity)]
        present = set(wanted).intersection(
            place for variable in (*base, *dfo) for place in scan_places(catalogue, variable)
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
        catalogue = current_catalogue()
        if not variable_dcids or not entity_dcids:
            return {}
        dfo, base, un = self._by_origin(catalogue, variable_dcids)
        live_base, table_base = split_live(catalogue, base)
        present: dict[str, set[str]] = {variable: set() for variable in variable_dcids}
        for variable in (*base, *dfo):
            present[variable].update(scan_places(catalogue, variable))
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
        """UN reads answer these places empty, so an answer that named one should say the UN could
        not serve it there.
        """
        return self._un_observations(current_catalogue()).blocked_observation_entities()

    def stats(self) -> Mapping[str, int]:
        return {**self._ours.stats(), **{f"un_{k}": v for k, v in self._un.stats().items()}}

    def clear(self) -> None:
        self._ours.clear()
        self._un.clear()

    def _backend(self, catalogue: Catalogue, *dcids: str) -> GraphClient | None:
        """`None` for a UN read with the UN origin off."""
        if not any(is_un_dcid(dcid) for dcid in dcids):
            return self._ours
        return self._un if catalogue.un_system_enabled else None

    def _subjects_backend(
        self, catalogue: Catalogue, arcs: Sequence[tuple[str, str]]
    ) -> GraphClient | None:
        return self._backend(catalogue, *(name for arc in arcs for name in arc))

    def _route_subjects_many[V](
        self,
        catalogue: Catalogue,
        dcids: Sequence[str],
        *,
        property: str,
        read: Callable[[GraphClient, list[str]], Mapping[str, V]],
        disabled: Callable[[], V],
        tables: Callable[[Catalogue, str], V | Unmirrored] | None = None,
    ) -> dict[str, V]:
        if is_un_dcid(property):
            unique = list(dict.fromkeys(dcids))
            if not catalogue.un_system_enabled:
                return {dcid: disabled() for dcid in unique}
            return dict(read(self._un, unique)) if unique else {}
        return self._route_many(catalogue, dcids, read, disabled=disabled, tables=tables)

    def _un_observations(self, catalogue: Catalogue) -> GraphClient:
        """Seeded with the refused places the build found, so no read pays to find them again."""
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
        """When the read also names our variables (`alongside`) and the caller records UN
        unavailability, a `GraphReadError` (not a byte cap) is recorded and the UN part reads as
        empty, so our part still serves. Otherwise it raises.
        """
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
        ours: list[str] = []
        un: list[str] = []
        for dcid in dict.fromkeys(dcids):
            (un if is_un_dcid(dcid) else ours).append(dcid)
        return ours, un if catalogue.un_system_enabled else []

    def _split_variables(
        self, catalogue: Catalogue, variables: Sequence[str]
    ) -> tuple[list[str], list[str]]:
        ours, un = self._split(catalogue, variables)
        return ours, [v for v in un if UN_SYSTEM in catalogue.data_commons(v)]

    def _route_one[V](
        self,
        catalogue: Catalogue,
        dcid: str,
        tables: Callable[[Catalogue, str], V | Unmirrored],
        read: Callable[[GraphClient], V],
    ) -> V | None:
        """`None` for a UN dcid with the UN off, and for a fact the tables say the node lacks."""
        backend = self._backend(catalogue, dcid)
        if backend is None:
            return None
        answer = tables(catalogue, dcid)
        if answer is OMITTED:
            return None
        if not isinstance(answer, Unmirrored):
            return answer
        return read(backend)

    def _route_many[V](
        self,
        catalogue: Catalogue,
        dcids: Sequence[str],
        read: Callable[[GraphClient, list[str]], Mapping[str, V]],
        *,
        disabled: Callable[[], V] | None = None,
        tables: Callable[[Catalogue, str], V | Unmirrored] | None = None,
    ) -> dict[str, V]:
        """Merges in first-occurrence input order. A dcid `tables` answers `OMITTED` is left out, as
        are UN dcids with the UN off and no `disabled`.
        """
        ours, un = self._split(catalogue, dcids)
        mirrored: dict[str, V] = {}
        if tables is not None:
            answers = {dcid: tables(catalogue, dcid) for dcid in (*ours, *un)}
            mirrored = {
                dcid: answer
                for dcid, answer in answers.items()
                if not isinstance(answer, Unmirrored)
            }
            ours = [dcid for dcid in ours if answers[dcid] is LIVE]
            un = [dcid for dcid in un if answers[dcid] is LIVE]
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
        """The UN half runs on a worker thread under a copy of the caller's context."""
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


__all__ = [
    "OriginGraphClient",
]
