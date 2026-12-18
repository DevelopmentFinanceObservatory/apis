"""Serve `GET /api/graph/node/{dcid}` and `POST /api/graph/nodes` as one envelope per node.

Both routes make at most one job on the shared DCP-read executor: the allowlisted arc read,
then the classification of every node found (`dfo_data_tools.indexes.entity_resolution.kinds.classify`, over the code index and
the membership policy), then one batched name read for the label targets the kinds show, skipped
when none has a target. `GRAPH_NODE_TIMEOUT_SECONDS` bounds the client wait and the deadline
both reads share. Every worker busy refuses the read at once. The GET route checks
`DCID_MAX_LENGTH` before reading and returns 400 for longer ids. The batch request model applies
the same ceiling and caps the list at `NODES_MAX_DCIDS`. The allowlist excludes multi-kilobyte
`geoJson` arcs.

The single read is a batch of one: a missing node answers 404 `node_not_held`, and in a batch
it is `{ref, status: "not_held"}`. A group or region the membership policy has opens with or
without a graph node, since the membership authority vouches for it until the graph includes it,
as the members route and resolve have it. A code row the code index has opens the same way:
a parent code DFO declares (`dfo_data_tools.indexes.code_index.model.declarations.DeclaredParent`) is a row with no graph
node until the graph enumerates one, and its envelope takes the row's name as the label and
its definition as the description. A graph that has the node serves its name and
description.

Labels skip names equal to the target dcid. A Provenance's label prefers its parent Dataset's
name. A group, and a region the membership policy has, take the membership authority's
canonical name, as resolve labels them. The code index fills the code system and code blocks, the membership policy the group
block and a region's membership, `dfo_data_tools.indexes.unit_words` the unit block, and the origin catalogue a
source family's `data_commons`. An organisation's or aggregate's roles come from the role
ranges the graph declares (`dfo_data_tools.indexes.entity_resolution.admission.Admission`), over the role properties
the code index's variables declare, under the deadline the availability read takes; that read
failing, refused by a busy or shut DCP-read executor, or due after the deadline leaves `roles`
null with a transient gap.

A variable's block has its `definition`, built in the same job from the code index, the
measure index and at most two more batched reads (`dfo_apis.graph.nodes.card_definition`), and its
`availability` (`dfo_apis.graph.nodes.availability`). After the job, every variable in the request takes
one facet profile read awaited on the event loop, then one read of the names and place types its
folds need and, once per graph generation, the national currencies (`dfo_apis.graph.reads.card_reads`),
waiting until immediately before the request's deadline while those reads run on and fill their
caches. A failed profile read leaves `availability` null with a transient gap. A surface with
no profile cache leaves it null with the permanent gap `stat_var.availability.not_served`.

`as_of` on the GET route dates a group's or region's membership. On an undated membership it
refuses 400 `request_invalid` at `/as_of`. Any other kind ignores it.

The GET route answers `public, max-age=300` with an `ETag` when every gap is permanent, and
`no-store` when a gap comes from a failed read (`gapped_public_json`). The batch is a POST and
is not cached over HTTP.

The batch keeps each envelope it builds with no transient gap in `GraphDeps.node_entries`
(`dfo_apis.graph.reads.node_cache`), keyed by the generation stamp, the code index, origin catalogue,
coverage and membership builds, and the dcid, and reads only the dcids it misses there, so a
batch fully present in the cache skips the graph read. The GET route reads and fills the same
entries when it has no `as_of`. A GET with `as_of` dates a membership and always reads.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Body, Path, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, TypeAdapter

from dfo_apis.graph.config import GRAPH_NODE_TIMEOUT_SECONDS
from dfo_apis.graph.nodes.availability import NOT_SERVED, UNAVAILABLE, AvailabilityRead
from dfo_apis.graph.nodes.card_definition import CardDefinition, build_definitions
from dfo_apis.graph.nodes.node_models import (
    Authority,
    BuiltFromTable,
    CodeBlock,
    CodeSystemBlock,
    CodeSystemDeclarations,
    Freshness,
    LinkRelation,
    MembershipBlock,
    NodeResponse,
    NodesEntry,
    NodesRequest,
    NodesResponse,
    NotHeldEntry,
    PartyBlock,
    PlaceBlock,
    PriceBasisWords,
    ProjectionCount,
    SourceBlock,
    StatVarBlock,
    UnitBlock,
    members_link,
)
from dfo_apis.graph.nodes.origin_models import GraphDataCommonsRef
from dfo_apis.graph.reader import GraphNodeReader, NodeArcsByDcid
from dfo_apis.graph.reads.card_reads import read_availability, read_profiles
from dfo_apis.graph.reads.deps import (
    DcpExecutorSaturated,
    DcpExecutorShutDown,
    GraphDeps,
    GraphDepsDep,
    GraphRuntime,
    run_dcp_read,
)
from dfo_apis.graph.reads.node_cache import NodeKey
from dfo_apis.graph.wire import routing
from dfo_apis.graph.wire.kinds import code_system_of
from dfo_apis.graph.wire.openapi_examples import AS_OF, NODE_DCID, NODES_BODY
from dfo_apis.graph.wire.refs import DOCUMENTATION_PATH, NodeRef, first_value
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index, per_index
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.kinds import classify
from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    AsOfNotRecorded,
    Membership,
    MembershipPolicy,
    NotRecorded,
    Projection,
)
from dfo_data_tools.indexes.entity_resolution.types import PLACE_KINDS, Kind
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.indexes.unit_words.price_basis import price_basis
from dfo_data_tools.indexes.unit_words.unit_class import classify_unit
from dfo_data_tools.materialise.reads.cadence import cadence_label
from dfo_data_tools.platform.web.doors import DoorContribution, path_registry_endpoints
from dfo_data_tools.platform.web.refusal import TIMEOUT_DEFAULT
from dfo_data_tools.platform.web.state import StateNotSet, StateSlot
from dfo_data_tools.platform.web.static_response import gapped_public_json
from dfo_data_tools.platform.wire.problem import ProblemSpec

logger = logging.getLogger(__name__)

ALLOWLIST: tuple[str, ...] = (
    "typeOf",
    "name",
    "description",
    "definition",
    "populationType",
    "measuredProperty",
    "observationProperties",
    "constraintProperties",
    "sourceIndicatorCode",
    "license",
    "licenseType",
    "source",
    "sourceReleaseFrequency",
    "automaticRefreshType",
    "url",
    "sourceDataUrl",
    "descriptionUrl",
    "dataTransformationLogic",
    "lastDataRefreshDate",
    "nextDataRefreshDate",
    "earliestObservationDate",
    "latestObservationDate",
    "partialObservationDate",
    "isPartOf",
    "provenanceCategory",
    "containedInPlace",
    "iso4217AlphaCode",
)

_LABEL_PROPERTY = "name"
_SOURCE_FAMILY: frozenset[Kind] = frozenset({"source", "dataset", "provenance"})
# The base Data Commons names a `Currency` member by its ISO 4217 code (`INR`) and gives it no
# `iso4217AlphaCode` arc, as `dfo_data_tools.datacommons.graph.client.GraphClient.currency_units` reads it.
_CURRENCY_TYPE = "Currency"

NODE_ADMISSION_STATE = "graph_node_admission"
# A card stops waiting for its availability and role reads this long before the door's
# timeout, so it answers with their gaps instead of timing out.
_ANSWER_MARGIN_SECONDS = 0.5
_NODE_ADAPTER: TypeAdapter[NodeResponse] = TypeAdapter(NodeResponse)

type Arcs = dict[str, tuple[str, ...]]

NODE_MEMBERSHIP_SLOT: StateSlot[MembershipPolicy] = StateSlot("graph_node_membership")
"""The membership policy the node routes classify groups and regions by. The surface's lifespan
sets it; while it is unset no node is a group or region."""


class NodeNotHeld(Exception):
    """This deployment's graph has no node for the dcid. The door maps it to 404 `node_not_held`."""

    def __init__(self, dcid: str) -> None:
        self.dcid = dcid
        super().__init__(f"graph does not hold {dcid!r}")


class DcidTooLong(Exception):
    """The dcid exceeded the path limit. Raised before a DCP read. Stores only its length
    so the 400 detail omits the oversized identifier.
    """

    def __init__(self, length: int) -> None:
        self.length = length
        super().__init__(
            f"dcid length {length} exceeds the {routing.DCID_MAX_LENGTH}-character ceiling"
        )


def _label(arcs: Arcs, dcid: str) -> str | None:
    return display_name(arcs.get(_LABEL_PROPERTY, ()), dcid)


@dataclass(frozen=True, slots=True)
class _Tables:
    """The in-process tables one read classifies and builds against, captured once."""

    code_index: CodeIndex
    measure_index: MeasureIndex
    membership: MembershipPolicy | None

    def held_membership(self, dcid: str) -> Membership | None:
        if self.membership is None or dcid not in self.membership:
            return None
        return self.membership.get(dcid)

    def holds_code(self, dcid: str) -> bool:
        return self.code_index.code_by_dcid(dcid) is not None


@dataclass(frozen=True, slots=True)
class _Read:
    """The arcs of every node the read has, its kind, the names of its label targets, and
    each variable's definition. A group or region the membership policy has without a graph
    node has empty arcs, and a code row the graph has no node of has empty arcs and is listed
    in `from_index`."""

    arcs: dict[str, Arcs]
    kinds: dict[str, Kind]
    labels: NodeArcsByDcid
    definitions: dict[str, CardDefinition]
    from_index: frozenset[str] = frozenset()

    @property
    def stat_vars(self) -> list[str]:
        return [dcid for dcid, kind in self.kinds.items() if kind == "stat_var"]


def _label_targets(kind: Kind, dcid: str, arcs: Arcs, tables: _Tables) -> tuple[str, ...]:
    """The second-hop dcids whose names a node's block shows: a source family's publisher and
    parent, a place's containing places, or a code's system node."""
    if kind in _SOURCE_FAMILY:
        return tuple(v[0] for prop in ("source", "isPartOf") if (v := arcs.get(prop, ())))
    if kind in PLACE_KINDS:
        return arcs.get("containedInPlace", ())
    if kind == "code":
        row = tables.code_index.code_by_dcid(dcid)
        declaration = tables.code_index.declarations.get(row.code_system) if row else None
        if declaration is not None and declaration.enum_dcid is not None:
            return (declaration.enum_dcid,)
    return ()


def _read_nodes_sync(
    graph: GraphNodeReader, dcids: list[str], tables: _Tables, *, deadline: float
) -> _Read:
    """Read the allowlisted arcs of `dcids`, classify each node found, read the names of their
    label targets in one batched second read, skipped when no node has a target, then build
    every variable's definition (`card_definition.build_definitions`). Runs on the DCP
    executor, so every read shares one worker and one deadline."""
    confirmed = graph.node_arcs_many(dcids, properties=ALLOWLIST, deadline=deadline)
    arcs: dict[str, Arcs] = {}
    kinds: dict[str, Kind] = {}
    from_index: set[str] = set()
    for dcid in dcids:
        node_arcs = confirmed.get(dcid)
        if node_arcs is None:
            if tables.held_membership(dcid) is None:
                if not tables.holds_code(dcid):
                    continue
                from_index.add(dcid)
            node_arcs = {}
        arcs[dcid] = node_arcs
        kinds[dcid] = classify(
            dcid=dcid,
            types=node_arcs.get("typeOf", ()),
            code_index=tables.code_index,
            membership=tables.membership,
        )
    targets = dict.fromkeys(
        target
        for dcid, kind in kinds.items()
        for target in _label_targets(kind, dcid, arcs[dcid], tables)
    )
    labels = (
        graph.node_arcs_many(list(targets), properties=(_LABEL_PROPERTY,), deadline=deadline)
        if targets
        else {}
    )
    variables = {dcid: arcs[dcid] for dcid, kind in kinds.items() if kind == "stat_var"}
    definitions = (
        build_definitions(
            variables,
            graph=graph,
            code_index=tables.code_index,
            measure_index=tables.measure_index,
            deadline=deadline,
        )
        if variables
        else {}
    )
    return _Read(
        arcs=arcs,
        kinds=kinds,
        labels=labels,
        definitions=definitions,
        from_index=frozenset(from_index),
    )


@dataclass(slots=True)
class _Built:
    """What a block builder adds to the envelope beside its block."""

    links: dict[LinkRelation, str] = field(default_factory=dict)
    gaps: list[str] = field(default_factory=list)
    built_from: dict[BuiltFromTable, str] = field(default_factory=dict)
    transient: bool = False


@dataclass(frozen=True, slots=True)
class Availability:
    """Each variable's availability in one response, and the builds it read. A variable with
    no entry has none (`availability.UNAVAILABLE`)."""

    reads: dict[str, AvailabilityRead] = field(default_factory=dict)
    built_from: dict[BuiltFromTable, str] = field(default_factory=dict)


class _NodeBuilder:
    """Builds envelopes for one request from its read, its tables and its `as_of` date."""

    def __init__(
        self,
        *,
        read: _Read,
        tables: _Tables,
        admission: Admission,
        role_properties: tuple[str, ...],
        as_of: date | None,
        availability: Availability,
        deadline: float,
    ) -> None:
        self._read = read
        self._tables = tables
        self._admission = admission
        self._role_properties = role_properties
        self._as_of = as_of
        self._availability = availability
        self._deadline = deadline

    def _ref(self, dcid: str) -> NodeRef:
        return NodeRef(ref=dcid, label=_label(self._read.labels.get(dcid) or {}, dcid))

    async def build(self, dcid: str) -> tuple[NodeResponse, bool]:
        """The envelope for a `dcid` found in the graph, and whether any of its gaps is transient."""
        arcs = self._read.arcs[dcid]
        kind = self._read.kinds[dcid]
        built = _Built(built_from={"code_index": self._tables.code_index.stamp.content_hash})
        label = _label(arcs, dcid)
        description = first_value(arcs, "description")
        if dcid in self._read.from_index:
            row = self._tables.code_index.code_by_dcid(dcid)
            assert row is not None, "from_index names a code row only"
            label, description = row.label, row.definition
        block: BaseModel | None
        match kind:
            case "stat_var":
                built.links["facets"] = members_link(dcid, "facets")
                block = self._stat_var(dcid, built)
            case "code_system":
                built.links["codes"] = members_link(dcid, "codes")
                block = self._code_system(dcid)
            case "code":
                block = self._code(dcid, built)
            case "group":
                membership = self._membership(dcid)
                built.links["members"] = members_link(dcid, "members", as_of=self._as_of)
                block = self._membership_block(membership, "group", built)
                label = membership.label
            case "country" | "continent" | "subregion" | "continental_union" | "place_other":
                block = self._place(kind, dcid, arcs, built)
                region = self._tables.held_membership(dcid)
                if region is not None and region.kind == "region":
                    label = region.label
            case "organisation" | "aggregate":
                block = await self._party(kind, arcs, built)
            case "unit":
                block = self._unit(dcid, arcs, label)
            case "source" | "dataset" | "provenance":
                block = self._source_family(kind, dcid, arcs, built)
                label = block.parent.label if block.parent is not None else None
                label = label if label is not None else _label(arcs, dcid)
            case "other":
                block = None
        if label is None:
            built.gaps.insert(0, "label")
        fields: dict[str, object] = {
            "ref": dcid,
            "label": label,
            "kind": kind,
            "types": list(arcs.get("typeOf", ())),
            "description": description,
            "links": built.links,
            "gaps": built.gaps,
            "built_from": built.built_from,
        }
        if block is not None:
            fields[kind] = block
        return _NODE_ADAPTER.validate_python(fields), built.transient

    def _stat_var(self, dcid: str, built: _Built) -> StatVarBlock:
        definition = self._read.definitions[dcid]
        availability = self._availability.reads.get(dcid, UNAVAILABLE)
        built.gaps.extend((*definition.gaps, *availability.gaps))
        built.transient = built.transient or definition.transient or availability.transient
        built.built_from.update(self._availability.built_from)
        return StatVarBlock(
            definition=definition.definition, availability=availability.availability
        )

    def _code_system(self, dcid: str) -> CodeSystemBlock:
        index = self._tables.code_index
        declaration = code_system_of(index, dcid)
        assert declaration is not None, "classify names code_system only for a declared system"
        return CodeSystemBlock(
            property=declaration.code_system,
            plain_name=declaration.plain_name,
            declarations=CodeSystemDeclarations(
                hierarchical=declaration.hierarchical,
                disjoint_from_children=declaration.disjoint_from_children,
                summable=declaration.summable,
                absent_reading=declaration.absent_reading,
            ),
            code_count=len(index.codes_by_system.get(declaration.code_system, ())),
        )

    def _code(self, dcid: str, built: _Built) -> CodeBlock:
        index = self._tables.code_index
        row = index.code_by_dcid(dcid)
        assert row is not None, "classify names code only for a code row"
        declaration = index.declarations.get(row.code_system)
        enum_dcid = declaration.enum_dcid if declaration is not None else None
        if enum_dcid is None:
            built.gaps.append("code.code_system")
        if index.has_children(dcid):
            built.links["children"] = members_link(dcid, "children")
        parent = index.code_by_dcid(row.parent) if row.parent is not None else None
        return CodeBlock(
            code_system=self._ref(enum_dcid) if enum_dcid is not None else None,
            property=row.code_system,
            code=row.code,
            parent=(
                NodeRef(ref=row.parent, label=parent.label if parent is not None else None)
                if row.parent is not None
                else None
            ),
            synonyms=list(row.synonyms),
        )

    def _membership(self, dcid: str) -> Membership:
        membership = self._tables.held_membership(dcid)
        assert membership is not None, "classify names group or region only for a held ref"
        return membership

    def _membership_block(
        self, membership: Membership, path: str, built: _Built
    ) -> MembershipBlock:
        """The membership at the read's `as_of`. Raises `AsOfNotRecorded` for `as_of` on an
        undated membership."""
        effective_date = membership.effective_date(self._as_of)
        if effective_date is None:
            built.gaps.append(f"{path}.effective_date")
        projections: list[ProjectionCount] = []
        for projection in Projection:
            found = membership.member_count(projection, self._as_of)
            count = None if isinstance(found, NotRecorded) else found
            if count is None:
                built.gaps.append(f"{path}.projections.{projection.value}")
            projections.append(
                ProjectionCount(
                    projection=projection,
                    count=count,
                    complete=count is not None and membership.gap(projection) is None,
                )
            )
        built.built_from["membership"] = membership.authority.version
        return MembershipBlock(
            authority=Authority(
                name=membership.authority.name, version=membership.authority.version
            ),
            as_of=self._as_of,
            effective_date=effective_date,
            projections=projections,
        )

    def _place(self, kind: Kind, dcid: str, arcs: Arcs, built: _Built) -> PlaceBlock:
        region = self._tables.held_membership(dcid)
        membership = None
        if region is not None and region.kind == "region":
            built.links["countries"] = members_link(dcid, "countries", as_of=self._as_of)
            membership = self._membership_block(region, f"{kind}.membership", built)
        return PlaceBlock(
            contained_in=[self._ref(target) for target in arcs.get("containedInPlace", ())],
            membership=membership,
        )

    async def _party(self, kind: Kind, arcs: Arcs, built: _Built) -> PartyBlock:
        """The role properties any of the node's types can fill. A range read that fails, is
        refused by the DCP-read executor, or is due after the deadline leaves `roles` null
        with a transient gap."""
        types = arcs.get("typeOf", ())
        roles: list[str] = []
        try:
            for role in self._role_properties:
                for graph_type in types:
                    if await self._admission.admits(role, graph_type, deadline=self._deadline):
                        roles.append(role)
                        break
        except (GraphReadError, DcpExecutorSaturated, DcpExecutorShutDown):
            logger.warning("Graph node door's role-range read failed", exc_info=True)
            built.gaps.append(f"{kind}.roles")
            built.transient = True
            return PartyBlock(roles=None)
        return PartyBlock(roles=roles)

    def _unit(self, dcid: str, arcs: Arcs, label: str | None) -> UnitBlock:
        iso = first_value(arcs, "iso4217AlphaCode")
        if iso is None and _CURRENCY_TYPE in arcs.get("typeOf", ()) and _is_iso_code(dcid):
            iso = dcid
        unit_class = classify_unit(
            unit=dcid, denominator=None, currency_units={dcid: iso} if iso else {}
        )
        basis = price_basis(requested=None, unit_class=unit_class, stated=None)
        return UnitBlock(
            unit_class=unit_class.kind,
            currency=unit_class.currency,
            currency_noun=(
                currency_noun(unit_class.currency, label=label)
                if unit_class.currency is not None
                else None
            ),
            price_basis=(
                PriceBasisWords(prices=basis.prices, base_year=basis.base_year)
                if basis is not None
                else None
            ),
            changes_magnitude=unit_class.changes_magnitude,
        )

    def _source_family(self, kind: Kind, dcid: str, arcs: Arcs, built: _Built) -> SourceBlock:
        """`publisher` (the `source` arc's target) and `parent` (the `isPartOf` arc's target)
        take their labels from the second-hop name read."""
        publisher_dcid = first_value(arcs, "source")
        parent_dcid = first_value(arcs, "isPartOf")
        catalogue = current_catalogue()
        built.built_from["origin_catalogue"] = catalogue.build_id
        row = catalogue.provenance(dcid) if catalogue.is_admitted(dcid) else None
        release_frequency = first_value(arcs, "sourceReleaseFrequency")
        if kind == "source":
            built.links["datasets"] = members_link(dcid, "datasets")
        else:
            built.links["variables"] = members_link(dcid, "variables")
        return SourceBlock(
            publisher=self._ref(publisher_dcid) if publisher_dcid is not None else None,
            parent=self._ref(parent_dcid) if parent_dcid is not None else None,
            license=first_value(arcs, "license"),
            license_type=first_value(arcs, "licenseType"),
            url=first_value(arcs, "url"),
            source_data_url=first_value(arcs, "sourceDataUrl"),
            description_url=first_value(arcs, "descriptionUrl"),
            transformation_logic_url=first_value(arcs, "dataTransformationLogic"),
            last_data_refresh_date=first_value(arcs, "lastDataRefreshDate"),
            next_data_refresh_date=first_value(arcs, "nextDataRefreshDate"),
            earliest_observation_date=first_value(arcs, "earliestObservationDate"),
            latest_observation_date=first_value(arcs, "latestObservationDate"),
            partial_observation_date=first_value(arcs, "partialObservationDate"),
            freshness=Freshness(
                release_frequency=release_frequency,
                release_frequency_label=cadence_label(release_frequency),
                refresh_type=first_value(arcs, "automaticRefreshType"),
            ),
            data_commons=GraphDataCommonsRef.of(row.data_commons) if row is not None else None,
            documentation=DOCUMENTATION_PATH.format(ref=dcid),
        )


def _is_iso_code(dcid: str) -> bool:
    return len(dcid) == 3 and dcid.isascii() and dcid.isalpha() and dcid.isupper()


@per_index
def _role_properties(code_index: CodeIndex) -> tuple[str, ...]:
    """The role properties the code index's variables declare, sorted."""
    return tuple(
        sorted(
            {
                role
                for row in (*code_index.statvars, *code_index.listed_statvars)
                for role in row.observation_properties
            }
        )
    )


def published_membership(request: Request) -> MembershipPolicy | None:
    """The membership policy the surface's lifespan published, or `None` where none is."""
    try:
        return NODE_MEMBERSHIP_SLOT(request)
    except StateNotSet:
        return None


def request_runtime(request: Request, deps: GraphDeps) -> GraphRuntime:
    """The v1 runtime, sharing the generation-keyed admission cache across requests."""
    held: tuple[GraphDeps, Admission] | None = getattr(
        request.app.state, NODE_ADMISSION_STATE, None
    )
    if held is None or held[0] is not deps:
        held = (
            deps,
            Admission(deps.graph, graph_executor=deps.dcp_executor, generation=deps.generation),
        )
        setattr(request.app.state, NODE_ADMISSION_STATE, held)
    return GraphRuntime(deps, published_membership(request), held[1])


def node_tables(runtime: GraphRuntime) -> _Tables:
    return _Tables(
        code_index=get_index(),
        measure_index=get_measure_index(),
        membership=runtime.membership,
    )


async def _read_held(deps: GraphDeps, dcids: list[str], tables: _Tables) -> tuple[_Read, float]:
    """Run `_read_nodes_sync` as one job on the shared DCP-read executor, and return the read
    and its deadline.

    Compute the deadline before submission so queue time counts against it."""
    deadline = time.monotonic() + GRAPH_NODE_TIMEOUT_SECONDS
    read = await run_dcp_read(
        deps.dcp_executor, _read_nodes_sync, deps.graph, dcids, tables, deadline=deadline
    )
    return read, deadline


async def holds_node(runtime: GraphRuntime, dcid: str) -> bool:
    """Whether the deployment has `dcid`: a node the graph has, or a group or region the
    membership policy has with or without a graph node, or a code row the code index has."""
    membership = runtime.membership
    if membership is not None and dcid in membership:
        return True
    tables = node_tables(runtime)
    if tables.holds_code(dcid):
        return True
    read, _ = await _read_held(runtime.deps, [dcid], tables)
    return dcid in read.kinds


async def _read(
    runtime: GraphRuntime,
    dcids: list[str],
    tables: _Tables,
    *,
    as_of: date | None,
    with_availability: bool,
) -> tuple[_Read, _NodeBuilder]:
    """The result of `_read_held` for the batch and a builder for it."""
    deps = runtime.deps
    read, deadline = await _read_held(deps, dcids, tables)
    code_index = tables.code_index
    answer_deadline = deadline - _ANSWER_MARGIN_SECONDS
    builder = _NodeBuilder(
        read=read,
        tables=tables,
        admission=runtime.admission,
        role_properties=_role_properties(code_index),
        as_of=as_of,
        availability=(
            await availability(deps, read.stat_vars, tables, deadline=answer_deadline)
            if with_availability
            else Availability(reads=dict.fromkeys(read.stat_vars, NOT_SERVED))
        ),
        deadline=answer_deadline,
    )
    return read, builder


async def availability(
    deps: GraphDeps, stat_vars: list[str], tables: _Tables, *, deadline: float
) -> Availability:
    """Every variable's availability in one profile read and one read of its inputs."""
    if not stat_vars:
        return Availability()
    profiles = await read_profiles(deps, stat_vars, deadline=deadline)
    if profiles is None:
        return Availability(reads=dict.fromkeys(stat_vars, NOT_SERVED))
    reads = await read_availability(
        profiles, code_index=tables.code_index, membership=tables.membership, deadline=deadline
    )
    return Availability(
        reads=reads,
        built_from={
            "origin_catalogue": profiles.catalogue.build_id,
            "coverage_index": profiles.coverage_build,
        },
    )


def _lookup_keys(deps: GraphDeps, tables: _Tables, dcids: list[str]) -> dict[str, NodeKey]:
    """The key each dcid's envelope is looked up under, from the builds the request sees
    before its read."""
    stamp = deps.generation.stamp().key
    code_index = tables.code_index.stamp.content_hash
    catalogue = current_catalogue().build_id
    coverage = deps.coverage.snapshot().manifest.build_id
    keys: dict[str, NodeKey] = {}
    for dcid in dcids:
        membership = tables.held_membership(dcid)
        keys[dcid] = NodeKey(
            stamp=stamp,
            code_index=code_index,
            origin_catalogue=catalogue,
            coverage_index=coverage,
            membership=membership.authority.version if membership is not None else None,
            dcid=dcid,
        )
    return keys


async def build_node_response(
    runtime: GraphRuntime, dcid: str, as_of: date | None, *, with_availability: bool = True
) -> tuple[NodeResponse, bool]:
    """Build `dcid`'s envelope and whether it has a transient gap. Without `as_of` the read
    goes through `deps.node_entries` as the batch's does. A dated read always reads."""
    deps = runtime.deps
    tables = node_tables(runtime)
    key = _lookup_keys(deps, tables, [dcid])[dcid] if as_of is None else None
    if key is not None and (held := deps.node_entries.get(key)) is not None:
        return held, False
    read, builder = await _read(
        runtime, [dcid], tables, as_of=as_of, with_availability=with_availability
    )
    if dcid not in read.kinds:
        raise NodeNotHeld(dcid)
    node, transient = await builder.build(dcid)
    if key is not None and not transient and (with_availability or node.kind != "stat_var"):
        deps.node_entries.put(key, node)
    return node, transient


async def build_node_batch(
    runtime: GraphRuntime, dcids: list[str], *, with_availability: bool = True
) -> tuple[NodesResponse, bool]:
    """Serve envelopes cached in `deps.node_entries`, read only the rest, and store each one
    built with no transient gap. The batch does not take any `as_of`, so every envelope it builds is
    one the cache can have."""
    unique = list(dict.fromkeys(dcids))
    deps = runtime.deps
    tables = node_tables(runtime)
    keys = _lookup_keys(deps, tables, unique)
    entries: dict[str, NodesEntry] = {}
    for dcid, key in keys.items():
        node = deps.node_entries.get(key)
        if node is not None:
            entries[dcid] = node
    misses = [dcid for dcid in unique if dcid not in entries]
    cut = False
    if misses:
        read, builder = await _read(
            runtime, misses, tables, as_of=None, with_availability=with_availability
        )
        for dcid in misses:
            if dcid not in read.kinds:
                entries[dcid] = NotHeldEntry(ref=dcid)
                continue
            node, transient = await builder.build(dcid)
            entries[dcid] = node
            cut |= transient
            if not transient and (with_availability or node.kind != "stat_var"):
                deps.node_entries.put(keys[dcid], node)
    return NodesResponse(nodes=[entries[dcid] for dcid in dcids]), cut


def classify_node_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, DcidTooLong):
        return ProblemSpec(
            status=400,
            code="request_invalid",
            detail=(
                f"dcid exceeds the {routing.DCID_MAX_LENGTH}-character ceiling "
                f"(received {exc.length} characters)"
            ),
            pointer="/dcid",
            retryable=False,
        )
    if isinstance(exc, AsOfNotRecorded):
        return ProblemSpec(
            status=400, code="request_invalid", detail=str(exc), pointer="/as_of", retryable=False
        )
    if isinstance(exc, NodeNotHeld):
        return ProblemSpec(
            status=404, code="node_not_held", detail=str(exc), pointer="/dcid", retryable=False
        )
    if isinstance(exc, GraphDeadlineExceededError):
        # This subclass maps to 504, so it must precede `GraphReadError`.
        return ProblemSpec(
            status=TIMEOUT_DEFAULT.status,
            code=TIMEOUT_DEFAULT.code,
            detail="the request's deadline expired during the graph node read; retry",
            retryable=TIMEOUT_DEFAULT.retryable,
        )
    if isinstance(exc, GraphReadError):
        return graph_read_problem(exc)._replace(
            log=f"Graph node door's DCP read failed: {exc}", log_traceback=True
        )
    return None


def graph_read_problem(exc: GraphReadError) -> ProblemSpec:
    """Refuse a failed graph read short of its deadline: 502 `upstream_error` where the graph
    answered 4xx, 503 `service_unavailable` otherwise."""
    upstream_status = exc.upstream_status
    if isinstance(upstream_status, int) and 400 <= upstream_status < 500:
        return ProblemSpec(status=502, code="upstream_error", retryable=True)
    return ProblemSpec(status=503, code="service_unavailable", retryable=True)


async def get_node(
    dcid: Annotated[str, Path(openapi_examples=NODE_DCID)],
    deps: GraphDepsDep,
    request: Request,
    as_of: Annotated[date | None, Query(openapi_examples=AS_OF)] = None,
) -> Response:
    if len(dcid) > routing.DCID_MAX_LENGTH:
        raise DcidTooLong(len(dcid))
    node, transient_gap = await asyncio.wait_for(
        build_node_response(request_runtime(request, deps), dcid, as_of),
        timeout=GRAPH_NODE_TIMEOUT_SECONDS,
    )
    return gapped_public_json(node.model_dump(mode="json"), request, transient_gap=transient_gap)


async def get_nodes(
    body: Annotated[NodesRequest, Body(openapi_examples=NODES_BODY)],
    deps: GraphDepsDep,
    request: Request,
) -> JSONResponse:
    response, _ = await asyncio.wait_for(
        build_node_batch(request_runtime(request, deps), body.dcids),
        timeout=GRAPH_NODE_TIMEOUT_SECONDS,
    )
    return JSONResponse(response.model_dump(mode="json"))


def build_node_door() -> DoorContribution:
    # Load the code index now, so the first node request does not parse it.
    _role_properties(get_index())
    router = APIRouter()
    # `response_model` documents the union in OpenAPI. The handlers' responses pass through.
    router.add_api_route(
        "/api/graph/node/{dcid:dcid}",
        get_node,
        methods=["GET"],
        response_model=NodeResponse,
    )
    router.add_api_route(
        "/api/graph/nodes",
        get_nodes,
        methods=["POST"],
        response_model=NodesResponse,
    )
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(
            router, {"/api/graph/node/{dcid:dcid}": "graph.node", "/api/graph/nodes": "graph.nodes"}
        ),
        classify=classify_node_exception,
        exception_types=(
            DcidTooLong,
            AsOfNotRecorded,
            NodeNotHeld,
            GraphDeadlineExceededError,
            GraphReadError,
        ),
        exception_exemplars=(
            DcidTooLong(routing.DCID_MAX_LENGTH + 1),
            AsOfNotRecorded("exemplar/dcid"),
            NodeNotHeld("exemplar/dcid"),
            GraphDeadlineExceededError("exemplar"),
            GraphReadError("exemplar", upstream_status=502),
        ),
    )
