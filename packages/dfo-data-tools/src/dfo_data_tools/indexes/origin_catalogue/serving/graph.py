"""A graph client over two Data Commons: our mixer and the UN System Data Commons.

`OriginGraphClient` uses our `dfo_data_tools.datacommons.graph.client.GraphClient`, which serves DFO and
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
        read of them drops none (`dfo_data_tools.indexes.statvar_members.types.CompleteArcReads`)."""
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
        """A read naming an indicator the catalogue's UN tables have, as the lead under
        `populationType` or as that filter's value, is answered from the tables
        (`table_subjects`) and sends the UN deployment nothing. A read for our mixer that the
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
        """`node_subjects` with each subject's names and declaring provenances, routed
        on every name the read includes as `node_subjects` routes a read its tables do not
        answer. The catalogue's tables have no subject names or provenances, so every read is
        live, and one that needs the UN deployment with the UN off returns an empty page, as
        `node_subjects` does, since the UN origin off has nothing to list."""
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
        """A UN `property` sends every lead to the UN. Any other property routes leads by
        dcid, and under `populationType` a lead the catalogue's UN tables know as an indicator is
        answered from them (`table_subjects`)."""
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
            tables=table_observation_properties,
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
        """The default `stat_var` declares for `axis` on its `DEFAULT_FACET_ARCS` arc
        (`dfo_data_tools.datacommons.graph.wire.facets.declared_facet_policy`), read through `node_arc_values`. A variable the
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
        (`dfo_data_tools.datacommons.graph.wire.facets.declared_facet_policies`), read through one `node_arcs_batch`. The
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
        """Entities with admitted data per variable, in input order, by the
        rules of `entities_with_data`. Every read takes `deadline`."""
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
        tables: Callable[[Catalogue, str], V | Unmirrored] | None = None,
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
        tables: Callable[[Catalogue, str], V | Unmirrored],
        read: Callable[[GraphClient], V],
    ) -> V | None:
        """One dcid's fact: from the catalogue's tables where they have it,
        else from its backend. `None` for a UN dcid with the UN off and for a
        fact the tables say the node lacks."""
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
        """Read each backend's dcids and merge in first-occurrence input
        order. A dcid `tables` answers is read from neither backend, and one
        they answer `OMITTED` is left out. With the UN off, UN dcids map to
        `disabled()`, or are left out when `disabled` is `None`, as the
        backend leaves out a dcid absent from it."""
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


__all__ = [
    "OriginGraphClient",
]
