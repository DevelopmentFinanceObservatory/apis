"""The v2 Graph routes, over the composed Graph surface's release-bound readers.

`graph_router` serves routes 13 to 15. Route 13 answers one of three bodies, each naming its
`mode`: `batch` for `id=`, `lookup` for `name=` and `browse` for `kind=`. A looked-up name is
`found`, `ambiguous` or `not_held`, which names the held nodes with a near name. Routes 13 and 14
take no `view=`, which answers `400 request_invalid` naming the parameter.

`internal_graph_router` serves the first-party graph operations in the `no-store` class,
for a caller whose principal holds the `refresh` grant (`service.first_party_route_class`):

- `GET /internal/graph/nodes?id=` answers route 13's batch with each held node's public facts
  in `detail` (`_typed_detail`).
- `GET /internal/graph/codes?code_system=&name=` resolves code names within one system.
- `GET /internal/graph/names?name=&expand_members=` answers route 13's lookup over places,
  organisations and groups, each node with its exact `entity_kind` and each name with the
  resolver's full `resolution`, near matches for a name with no match, and the members of a
  group or region inline when `expand_members` is true.
"""

from __future__ import annotations

import asyncio
import bisect
import logging
import math
import re
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import date
from functools import lru_cache
from typing import Annotated, Any, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse

from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.execution.deps import DepsNotStarted
from dfo_apis.graph.config import (
    GRAPH_NODE_TIMEOUT_SECONDS,
    GRAPH_RESOLVE_TIMEOUT_SECONDS,
)
from dfo_apis.graph.nodes.node_models import (
    DatasetNode,
    NodeResponse,
    NotHeldEntry,
    OtherNode,
    ProvenanceNode,
    SourceNode,
    StatVarNode,
)
from dfo_apis.graph.nodes.resolve_models import (
    DEFAULT_RESOLVE_KINDS,
    RESOLVE_TEXT_MAX_LENGTH,
    EntityRef,
    GraphResolveRequest,
)
from dfo_apis.graph.nodes.source_models import SourceCatalogue
from dfo_apis.graph.nodes.variables_table import TABLE_MEDIA_TYPE
from dfo_apis.graph.operations import explorer
from dfo_apis.graph.operations.members import (
    CodeItem,
    ListRequestInvalid,
    MembershipUnavailable,
    MembersRelation,
    NodeTypesUnread,
    catalogue_lists,
    code_roots,
    members_failure,
    membership_policy,
    read_members_page,
)
from dfo_apis.graph.operations.node import (
    NODE_MEMBERSHIP_SLOT,
    DcidTooLong,
    NodeNotHeld,
    build_node_batch,
    build_node_response,
    node_failure,
)
from dfo_apis.graph.operations.resolve import ResolveFailure, resolve_failure, run_resolve
from dfo_apis.graph.operations.runtime import RuntimeFailure, runtime_failure
from dfo_apis.graph.operations.schema import (
    CHECK_BUSY_RETRY_AFTER_SECONDS,
    GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS,
    SCHEMA_REFUSAL_TTL_SECONDS,
    SCHEMA_RETRY_AFTER_SECONDS,
    NodeViewNotAdvancing,
    NodeViewTimedOut,
    NodeViewTooLarge,
    OriginUsageNotServed,
    SchemaBuildExpired,
    SchemaBuildPending,
    SchemaCheckBusy,
    SchemaReadFailed,
    SchemaReadKind,
    UnOriginNotServed,
    frozen_node_view,
    frozen_schema,
    frozen_un_terms,
    schema_failure,
    schema_read_kind,
)
from dfo_apis.graph.operations.schema_search import (
    SchemaSearchRateLimited,
    SearchQuery,
    schema_search_failure,
)
from dfo_apis.graph.operations.sources import (
    frozen_source_catalogue,
    read_source_documentation,
    sources_failure,
)
from dfo_apis.graph.operations.variables import (
    FilterNotHeld,
    VariablesNotServed,
    bind_variables,
    variable_page,
    variables_failure,
    variables_of,
)
from dfo_apis.graph.reads.deps import GraphDepsCell, GraphRuntime, run_dcp_read
from dfo_apis.graph.schema.node_view import NodeNotHeldError
from dfo_apis.graph.schema.node_view_models import SchemaNodeView
from dfo_apis.graph.schema.schema_models import SchemaCheckRequest, SchemaTerm, SchemaTerms
from dfo_apis.graph.wire import cursor, routing
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError, ArtifactStoreError
from dfo_apis.stores.artifacts.signing import SignedMethod
from dfo_apis.stores.artifacts.store import ArtifactStore, RenewingArtifactStore, Tier
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.head import read_method
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import SIGNED_URL_TTL
from dfo_apis.v2.service import first_party_route_class, refuse_view
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.transport import FrontDoorRefused
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, recording_un_blocked_places
from dfo_data_tools.indexes.binding.release import served_origin_key
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.kinds import classify
from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    DEFAULT_PROJECTION,
    AsOfNotRecorded,
    Projection,
)
from dfo_data_tools.indexes.entity_resolution.types import (
    PLACE_KINDS,
    EntityKind,
    Kind,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid
from dfo_data_tools.indexes.origin_catalogue.tables.origins import OriginId
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.source_facts.held_back import HELD_KINDS
from dfo_data_tools.materialise.reads.provenance_doc import (
    NotASourceNode,
    SourceDocumentNotFound,
    TooManyChildProvenances,
)
from dfo_data_tools.platform.vocabulary.roles import axis_for_role
from dfo_data_tools.platform.web.state import StateNotSet

logger = logging.getLogger(__name__)

type NodeKind = Literal[
    "place", "group", "organisation", "indicator", "source", "code", "class", "property", "other"
]
type Relation = Literal["includes", "child", "code", "variable", "dataset"]
type PageSize = Annotated[int, Query(ge=1, le=500)]

_PATH = "/v2/graph/node"
NODES_PATH = "/internal/graph/nodes"
NAMES_PATH = "/internal/graph/names"
CODES_PATH = "/internal/graph/codes"
_RELATIONS: dict[Relation, MembersRelation] = {
    "includes": "members",
    "child": "children",
    "code": "codes",
    "variable": "variables",
    "dataset": "datasets",
}
_KINDS: dict[Kind, NodeKind] = {
    "aggregate": "organisation",
    "organisation": "organisation",
    "group": "group",
    "stat_var": "indicator",
    "source": "source",
    "dataset": "source",
    "provenance": "source",
    "code_system": "code",
    "code": "code",
}


def _invalid(parameter: str, detail: str) -> ProblemError:
    return ProblemError("request_invalid", parameter=parameter, detail=detail)


_GRAPH_PARAMETERS = {"/dcid": "id", "/cursor": "page_token", "/limit": "page_size"}
"""The `/v2` query parameter for each shared graph input whose name differs."""


def _parameter(pointer: str | None) -> str | None:
    """The `/v2` query parameter a shared graph failure `pointer` names. Every `/v2` graph
    operation reads its query alone, so each pointer names a query parameter."""
    if pointer is None:
        return None
    return _GRAPH_PARAMETERS.get(pointer, pointer.removeprefix("/"))


def _as_of(value: str | None) -> date | None:
    if value is None:
        return None
    try:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError
        return date.fromisoformat(value)
    except ValueError:
        raise _invalid("as_of", "Use an ISO date in YYYY-MM-DD form.") from None


def _node_id(value: str, parameter: str) -> None:
    if len(value) > routing.DCID_MAX_LENGTH or not re.fullmatch(routing.DCID_PATTERN, value):
        raise _invalid(
            parameter,
            f"Use a graph id of at most {routing.DCID_MAX_LENGTH} characters: "
            f"{routing.DCID_CHARACTERS}.",
        )


def _classify_node(exc: BaseException) -> ProblemError | None:
    failure = node_failure(exc)
    if isinstance(failure, DcidTooLong):
        return ProblemError(
            "request_invalid",
            detail=f"dcid exceeds the {routing.DCID_MAX_LENGTH}-character ceiling (received {failure.length} characters)",
            parameter=_parameter("/dcid"),
        )
    if isinstance(failure, AsOfNotRecorded):
        return ProblemError("request_invalid", detail=str(failure), parameter="as_of")
    if isinstance(failure, NodeNotHeld):
        return ProblemError("not_found", detail=str(failure), parameter=_parameter("/dcid"))
    if isinstance(failure, GraphDeadlineExceededError):
        return ProblemError(
            "deadline_exceeded",
            detail="the request's deadline expired during the graph node read; retry",
        )
    if isinstance(failure, GraphReadError):
        client = resolve_failure(failure) is ResolveFailure.UPSTREAM_CLIENT
        logger.warning("Graph node door's DCP read failed: %s", failure, exc_info=True)
        return ProblemError("upstream_error" if client else "service_unavailable")
    return None


def _classify_members(exc: BaseException) -> ProblemError | None:
    failure = members_failure(exc)
    if isinstance(failure, ListRequestInvalid):
        return ProblemError(
            "request_invalid", detail=str(failure), parameter=_parameter(failure.pointer)
        )
    if isinstance(failure, MembershipUnavailable | NodeTypesUnread):
        return ProblemError("service_unavailable", detail=str(failure))
    if isinstance(failure, DcidTooLong | NodeNotHeld | GraphDeadlineExceededError):
        return _classify_node(failure)
    if isinstance(failure, GraphReadError):
        client = resolve_failure(failure) is ResolveFailure.UPSTREAM_CLIENT
        logger.warning("Graph members door's DCP read failed: %s", failure, exc_info=True)
        return ProblemError("upstream_error" if client else "service_unavailable")
    return None


def _front_door_refused(exc: BaseException) -> bool:
    link: BaseException | None = exc
    while link is not None:
        if isinstance(link, FrontDoorRefused):
            return True
        link = link.error if isinstance(link, SchemaReadFailed) else link.__cause__
    return False


@contextmanager
def _read(
    cell: GraphDepsCell,
    *,
    classifier: Callable[[BaseException], ProblemError | None] = _classify_node,
    sends_ids: bool = False,
) -> Generator[GraphRuntime]:
    """Bind the same served catalogue and release as v1 for the entire Graph request.
    `sends_ids` marks a read of the caller's `id`s, whose text the graph's front door can
    refuse."""
    try:
        runtime = cell.get()
        with runtime.request_scope():
            yield runtime
    except TimeoutError:
        raise ProblemError("deadline_exceeded", detail="The graph read timed out.") from None
    except Exception as exc:
        if sends_ids and _front_door_refused(exc):
            raise _invalid("id", "The graph refuses the text of an id in this request.") from exc
        spec = classifier(exc)
        if spec is None:
            failure = runtime_failure(exc)
            if failure is None:
                raise
            raise ProblemError(
                "service_unavailable",
                detail=failure.value,
                retry_after=1 if failure is RuntimeFailure.BUSY else None,
                headers={"Retry-After": "1"} if failure is RuntimeFailure.BUSY else None,
            ) from exc
        raise spec from exc


def _json(request: Request, body: dict[str, Any], *, no_store: bool = False) -> Response:
    cache = CacheClass.NO_STORE if no_store else CacheClass.SHORT
    return cached_response(request, bytes(JSONResponse(body).body), cache)


def _origin(dcid: str, kind: NodeKind) -> OriginId:
    catalogue = current_catalogue()
    if is_un_dcid(dcid):
        return "un_system"
    if kind == "indicator" and (origin := catalogue.admit_candidate(dcid)) is not None:
        return origin.id
    row = catalogue.provenance(dcid)
    if row is not None:
        return row.data_commons.id
    if kind == "source":
        held = {
            row.data_commons.id
            for row in catalogue.provenance_rows()
            if dcid in (row.source.ref, row.dataset and row.dataset.ref)
        }
        if held:
            return min(held, key=("dfo", "base", "un_system").index)
    if dcid.startswith("dc/base/"):
        return "base"
    if (
        kind in {"code", "group"}
        or dcid.startswith("dc/dfo/")
        or (kind == "organisation" and dcid in get_index().parties)
    ):
        return "dfo"
    return "base"


def _kind(kind: Kind | None, types: list[str] | None = None) -> NodeKind:
    if kind in PLACE_KINDS:
        return "place"
    if kind in _KINDS:
        return _KINDS[kind]
    if types:
        if "Class" in types:
            return "class"
        if "Property" in types:
            return "property"
    return "other"


def _summary(
    dcid: str, kind: NodeKind, label: str | None, *, origin: OriginId | None = None
) -> dict[str, Any]:
    return {
        "id": dcid,
        "kind": kind,
        "label": label or dcid,
        "origin": origin or _origin(dcid, kind),
    }


def _place_type(kind: Kind | None) -> dict[str, str]:
    """The `place_type` member of a node of the engine's `kind`, or none for any but a place."""
    return {"place_type": kind.removeprefix("place_")} if kind in PLACE_KINDS else {}


@lru_cache(maxsize=1)
def _source_entries(build: str) -> dict[str, dict[str, Any]]:
    """Each publisher's catalogue entry, its datasets merged across the origins serving them. Each
    dataset and provenance states its own origin, since the entry's is the first one's."""
    catalogue = SourceCatalogue.model_validate_json(frozen_source_catalogue(build).identity)
    entries: dict[str, dict[str, Any]] = {}
    for source in catalogue.sources:
        entry = source.model_dump(mode="json")
        for dataset in entry["datasets"]:
            for listed in (dataset, *dataset["provenances"]):
                listed["origin"] = source.data_commons.id
        held = entries.setdefault(source.source.ref, entry)
        if held is entry:
            continue
        datasets = {dataset["ref"]: dataset for dataset in held["datasets"]}
        for dataset in entry["datasets"]:
            same = datasets.get(dataset["ref"])
            if same is None:
                held["datasets"].append(dataset)
                continue
            known = {row["ref"] for row in same["provenances"]}
            same["provenances"] += [r for r in dataset["provenances"] if r["ref"] not in known]
        held["exclusions"] += entry["exclusions"]
    return entries


def _summarize_node(node: NodeResponse) -> dict[str, Any]:
    origin = None
    if isinstance(node, SourceNode):
        publisher = _source_entries(current_catalogue().build_id).get(node.ref)
        if publisher is not None:
            origin = publisher["data_commons"]["id"]
        elif node.source.data_commons is not None:
            origin = node.source.data_commons.id
    elif isinstance(node, DatasetNode) and node.dataset.data_commons is not None:
        origin = node.dataset.data_commons.id
    elif isinstance(node, ProvenanceNode) and node.provenance.data_commons is not None:
        origin = node.provenance.data_commons.id
    summary = _summary(node.ref, _kind(node.kind, node.types), node.label, origin=origin)
    summary |= _place_type(node.kind)
    if node.description:
        summary["description"] = node.description
    return summary


def _walk_build() -> str:
    return f"{served_origin_key()}:{current_catalogue().build_id}"


def _binding(path: str, mode: str, *, listing: str, order: str = "dcid") -> cursor.Binding:
    return cursor.Binding(
        node=path, relation=mode, projection=None, as_of=None, order=order, listing=listing
    )


def _position(token: str | None, binding: cursor.Binding) -> cursor.Position | None:
    if token is None:
        return None
    try:
        return cursor.decode(token, binding)
    except cursor.CursorInvalid as exc:
        raise _invalid("page_token", str(exc)) from exc


def _page_body(items: list[dict[str, Any]], token: str | None) -> dict[str, Any]:
    return {"items": items, **({"next_page_token": token} if token is not None else {})}


def _summary_page(
    items: list[dict[str, Any]], binding: cursor.Binding, token: str | None, limit: int
) -> dict[str, Any]:
    items.sort(key=lambda item: item["id"])
    after = _position(token, binding)
    start = bisect.bisect_right(items, after.dcid, key=lambda item: item["id"]) if after else 0
    page = items[start : start + limit]
    next_token = None
    if start + limit < len(items):
        last = page[-1]["id"]
        next_token = cursor.encode(binding, cursor.Position(key=last, dcid=last))
    return _page_body(page, next_token)


_LINK_RELATIONS = {value: key for key, value in _RELATIONS.items()} | {"countries": "includes"}


def _typed_detail(node: NodeResponse) -> dict[str, Any]:
    """Project the public node, replacing internal navigation with v2 links."""
    detail = node.model_dump(mode="json")
    links = {}
    for key in node.links:
        relation = _LINK_RELATIONS.get(key)
        if relation is None:
            continue
        params = {"id": node.ref, "relation": relation}
        if key == "countries":
            params["projection"] = DEFAULT_PROJECTION.value
        links[key] = f"{_PATH}/members?{urlencode(params)}"
    detail["links"] = links
    if isinstance(node, SourceNode | DatasetNode | ProvenanceNode):
        query = urlencode({"id": node.ref})
        detail[node.kind]["documentation"] = f"{_PATH}/detail?{query}"
    elif isinstance(node, StatVarNode) and node.stat_var.availability is not None:
        availability = detail["stat_var"]["availability"]
        for entry in [availability["default"], *availability["sources"]]:
            if entry is not None and (source := entry["source"]) is not None:
                query = urlencode({"id": source["ref"]})
                source["documentation"] = f"{_PATH}/detail?{query}"
    return detail


async def _node_model(runtime: GraphRuntime, dcid: str) -> SchemaNodeView | None:
    if runtime.deps.node_views is None:
        return None
    try:
        frozen = await frozen_node_view(runtime.deps, dcid)
    except (NodeNotHeldError, UnOriginNotServed):
        return None
    return SchemaNodeView.model_validate_json(frozen.identity)


def _node_from_model(model: SchemaNodeView) -> OtherNode:
    centre = model.centre
    return OtherNode(
        ref=centre.ref,
        label=centre.label,
        types=centre.types,
        description=centre.description,
        links={},
        gaps=[] if centre.label is not None else ["label"],
        built_from={},
    )


def _model_origin(body: dict[str, Any], model: SchemaNodeView | None) -> None:
    if (
        model is not None
        and body["kind"] in {"class", "property", "other"}
        and model.centre.declared_by is not None
    ):
        body["origin"] = model.centre.declared_by


async def _batch(
    runtime: GraphRuntime, ids: list[str], *, typed: bool
) -> tuple[dict[str, Any], bool]:
    response, cut = await build_node_batch(runtime, ids, with_availability=typed)
    items = []
    views = runtime.deps.node_views
    un_available = (
        views is not None and views.un_reader is not None and current_catalogue().un_system_enabled
    )
    models: dict[str, SchemaNodeView | None] = {}
    for node in response.nodes:
        missing = isinstance(node, NotHeldEntry)
        needs_model = (
            un_available if missing else _kind(node.kind, node.types) in {"class", "property"}
        )
        if needs_model and node.ref not in models:
            models[node.ref] = await _node_model(runtime, node.ref)
        model = models.get(node.ref)
        if isinstance(node, NotHeldEntry):
            if model is None:
                items.append({"id": node.ref, "status": "not_held"})
                continue
            node = _node_from_model(model)
        item = _summarize_node(node)
        _model_origin(item, model)
        if typed:
            item["detail"] = _typed_detail(node)
        items.append(item)
        cut |= model is not None and bool(model.capped)
    return {"mode": "batch", "items": items}, cut


NEAR_MATCHES_MAX = 5

_RESOLUTION_STATUS: dict[str, str] = {
    "resolved": "found",
    "ambiguous": "ambiguous",
    "not_found": "not_found",
    "not_held": "not_found",
}
"""The `NameResolution.status` of each resolver status. A name whose entity the graph holds
no node for is `not_found` there, with the entity kept, and `not_held` on its item."""


async def _lookup(
    runtime: GraphRuntime,
    names: list[str],
    *,
    typed: bool,
    expand_members: bool = False,
    code_system: str | None = None,
) -> dict[str, Any]:
    def summary(entity: EntityRef) -> dict[str, Any]:
        node = _summary(entity.ref, _kind(entity.kind), entity.label) | _place_type(entity.kind)
        if description := descriptions.get(entity.ref):
            node["description"] = description
        if typed:
            node["entity_kind"] = entity.kind
        return node

    index = get_index()
    kinds: list[EntityKind] = list(DEFAULT_RESOLVE_KINDS)
    if code_system is not None:
        if not index.is_code_system(code_system):
            raise _invalid("code_system", "Name a code system in the served graph release.")
        kinds = ["code"]
    elif not typed:
        kinds.append("code")
    body = GraphResolveRequest(
        texts=names,
        kinds=kinds,
        code_system=code_system,
        expand=["members"] if expand_members else [],
    )
    resolved = await run_resolve(runtime.deps, body, policy=runtime.membership, near_matches=typed)
    # The typed lookup states the resolver's own near matches as they are.
    near = [
        [] if typed or result.status != "not_found" else (result.near_matches or [])
        for result in resolved.results
    ]
    refs = list(
        dict.fromkeys(
            entity.ref
            for result, suggested in zip(resolved.results, near, strict=True)
            for entity in (result.entity, *(result.candidates or ()), *suggested)
            if entity is not None
        )
    )
    descriptions = {
        ref: code.definition for ref in refs if (code := index.code_by_dcid(ref)) is not None
    }
    kinds_held: dict[str, Kind] = dict.fromkeys(descriptions, "code")
    remaining = [ref for ref in refs if ref not in descriptions]
    if remaining:
        arcs = await run_dcp_read(
            runtime.deps.dcp_executor,
            runtime.deps.graph.node_arcs_many,
            remaining,
            properties=("description", "typeOf"),
            deadline=time.monotonic() + GRAPH_RESOLVE_TIMEOUT_SECONDS,
        )
        kinds_held.update(
            (
                ref,
                classify(dcid=ref, types=types, code_index=index, membership=runtime.membership),
            )
            for ref, node in arcs.items()
            if node is not None and (types := node.get("typeOf"))
        )
        descriptions.update(
            (ref, values[0])
            for ref, node in arcs.items()
            if node is not None and (values := node.get("description"))
        )
    items: list[dict[str, Any]] = []
    for name, result, suggested in zip(names, resolved.results, near, strict=True):
        if result.status == "resolved" and result.entity is not None:
            items.append({"name": name, "status": "found", "node": summary(result.entity)})
        elif result.status == "ambiguous":
            items.append(
                {
                    "name": name,
                    "status": "ambiguous",
                    "choices": [summary(e) for e in result.candidates or []],
                }
            )
        else:
            miss: dict[str, Any] = {"name": name, "status": "not_held"}
            if typed and result.entity is not None:
                miss["node"] = summary(result.entity)
            elif typed:
                miss["near_matches"] = [
                    {"id": e.ref, "label": e.label} for e in result.near_matches or []
                ]
            # The resolver suggests names the graph may have no node for.
            elif matches := [
                summary(e.model_copy(update={"kind": kinds_held[e.ref]}))
                for e in suggested
                if e.ref in kinds_held
            ][:NEAR_MATCHES_MAX]:
                miss["near_matches"] = matches
            items.append(miss)
        if typed:
            resolution = result.model_dump(mode="json", by_alias=True)
            resolution["status"] = _RESOLUTION_STATUS[result.status]
            if isinstance(result.members, str) and result.entity is not None:
                query = urlencode(
                    {
                        "id": result.entity.ref,
                        "relation": "includes",
                        "projection": DEFAULT_PROJECTION.value,
                    }
                )
                resolution["members"] = f"{_PATH}/members?{query}"
            items[-1]["resolution"] = resolution
    return {"mode": "lookup", "items": items}


async def _model_terms(
    runtime: GraphRuntime,
) -> tuple[dict[str, SchemaTerm], bool, str]:
    deadline = time.monotonic() + GRAPH_NODE_TIMEOUT_SECONDS - 0.1
    deps = runtime.deps
    schema = await frozen_schema(deps, code_index=get_index(), deadline=deadline)
    terms = {
        term.ref: term for term in SchemaTerms.model_validate_json(schema.terms.identity).terms
    }
    listing = f"{_walk_build()}:{schema.terms.etag_identity}"
    if deps.un_terms is not None and current_catalogue().un_system_enabled:
        try:
            un = await frozen_un_terms(deps, deadline=deadline)
        except (SchemaBuildPending, SchemaBuildExpired, SchemaReadFailed) as exc:
            logger.warning("Graph UN terms unavailable: %s", type(exc).__name__)
            return terms, True, f"{listing}:un-pending"
        for term in SchemaTerms.model_validate_json(un.identity).terms:
            terms.setdefault(term.ref, term)
        listing = f"{listing}:{un.etag_identity}"
    return terms, False, listing


async def _browse(
    runtime: GraphRuntime, kind: NodeKind, page_token: str | None, limit: int
) -> tuple[dict[str, Any], bool]:
    cut = False
    listing = _walk_build()
    match kind:
        case "indicator":
            variables = await variables_of(bind_variables(runtime.deps.coverage))
            binding = _binding(_PATH, kind, listing=variables.digest)
            rows, next_token = variable_page(
                variables.rows, binding, _position(page_token, binding), limit
            )
            return _page_body([_summary(row.ref, kind, row.label) for row in rows], next_token), cut
        case "source":
            items = [
                _summary(ref, kind, entry["source"]["label"], origin=entry["data_commons"]["id"])
                | {"count": len(entry["datasets"]), "catalogue": entry}
                for ref, entry in _source_entries(current_catalogue().build_id).items()
            ]
        case "code":
            items = [
                _summary(root.ref, kind, root.label) | {"count": root.count}
                for root in code_roots(get_index())
            ]
        case "group" | "place":
            policy = membership_policy(runtime.membership)
            member_kind = "group" if kind == "group" else "region"
            items = [
                _summary(held.ref, kind, held.label)
                | _place_type(policy.kind_of(held.ref))
                | {"count": len(held.places())}
                for held in policy
                if held.kind == member_kind
            ]
        case "class" | "property":
            match_type = kind.capitalize()
            terms, cut, listing = await _model_terms(runtime)
            index = get_index()
            items = [
                _summary(ref, kind, term.label, origin=term.declared_by)
                for ref, term in terms.items()
                if match_type in term.types and not index.is_code_system(ref)
            ]
        case "organisation":
            index = get_index()
            items = [
                _summary(row.dcid, kind, row.label)
                for row in index.parties.values()
                if _kind(
                    classify(
                        dcid=row.dcid,
                        types=row.types,
                        code_index=index,
                        membership=runtime.membership,
                    )
                )
                == kind
            ]
        case "other":
            raise _invalid("kind", "This node kind has no browse listing.")
    return _summary_page(items, _binding(_PATH, kind, listing=listing), page_token, limit), cut


def _indicator_file(data: bytes, digest: str, store: ArtifactStore, method: SignedMethod) -> str:
    if isinstance(store, RenewingArtifactStore):
        try:
            held = store.renew(f"sha256:{digest}", size_bytes=len(data), within=SIGNED_URL_TTL)
        except ArtifactNotFoundError:
            held = store.renewing(within=SIGNED_URL_TTL).put(data, tier=Tier.working)
    else:
        held = store.put(data, tier=Tier.working)
    return store.signed_location_url(
        held.digest,
        tier=held.tier,
        bucket=held.bucket,
        object_name=held.object_name,
        ttl=SIGNED_URL_TTL,
        response_type=TABLE_MEDIA_TYPE,
        response_disposition='attachment; filename="indicators.parquet"',
        method=method,
    )


async def _download(
    runtime: GraphRuntime, artifacts: Callable[[], ArtifactStore] | None
) -> Response:
    if artifacts is None:
        raise ProblemError("service_unavailable", detail="The indicator file store is unavailable.")
    try:
        store = artifacts()
        variables = await variables_of(bind_variables(runtime.deps.coverage))
        url = await asyncio.to_thread(
            _indicator_file, variables.table.identity, variables.digest, store, read_method()
        )
    except (DepsNotStarted, ArtifactStoreError) as exc:
        logger.warning("The indicator file could not be served.", exc_info=True)
        raise ProblemError(
            "service_unavailable", detail="The indicator file is unavailable."
        ) from exc
    return RedirectResponse(url, status_code=302, headers={"Cache-Control": "no-store"})


def _role_years(index: CoverageIndex, variable: str, place: str) -> list[int]:
    roles = index.role_names[variable]
    entities = frozenset({place})
    years: set[int] = set()
    if roles.donor is not None:
        years.update(
            index.years_held(variables=[variable], bound={"donor": entities}, include=HELD_KINDS)
        )
    if roles.recipient is not None:
        years.update(
            index.years_held(
                variables=[variable], bound={"recipient": entities}, include=HELD_KINDS
            )
        )
    return sorted(years)


async def _indicator_coverage(
    runtime: GraphRuntime, node: StatVarNode, place: str | None
) -> tuple[dict[str, Any] | None, bool]:
    if place is None:
        availability = node.stat_var.availability
        return availability.model_dump(mode="json") if availability is not None else None, False
    coverage, cut = await _place_coverage(runtime, node, place)
    if not coverage["years"]:
        try:
            await _refuse_unknown_place(runtime, place)
        except GraphReadError:
            # The years were read without this node, so the answer stands, and is not cached.
            logger.warning("Could not read whether the graph has %s", place, exc_info=True)
            return coverage | {"complete": False}, True
    return coverage, cut


async def _place_coverage(
    runtime: GraphRuntime, node: StatVarNode, place: str
) -> tuple[dict[str, Any], bool]:
    index = runtime.deps.coverage.snapshot().index
    if node.ref in index.role_names:
        years = await asyncio.to_thread(_role_years, index, node.ref, place)
        return {"place": place, "years": years, "complete": True}, False
    if any(
        axis_for_role(role) in {"origin", "destination"} for role in node.stat_var.definition.roles
    ):
        return {"place": place, "years": [], "complete": False}, True
    if runtime.read_observations is None:
        raise ProblemError("service_unavailable", detail="Place coverage is unavailable.")
    with recording_un_blocked_places() as unserved:
        results = await run_dcp_read(
            runtime.deps.dcp_executor,
            runtime.read_observations,
            [node.ref],
            [place],
            True,
            deadline=time.monotonic() + GRAPH_NODE_TIMEOUT_SECONDS,
        )
    facets = results.get(node.ref, {}).get(place, ())
    years = sorted(
        {
            int(observed[:4])
            for facet in facets
            for observed in facet.dates
            if len(observed) >= 4 and observed[:4].isascii() and observed[:4].isdigit()
        }
    )
    complete = (
        place not in unserved.places()
        and not unserved.failures()
        and all(facet.dates_complete for facet in facets)
    )
    return {"place": place, "years": years, "complete": complete}, not complete


async def _refuse_unknown_place(runtime: GraphRuntime, place: str) -> None:
    """Refuse a place the graph does not have, whose empty coverage would read as a real place
    without data.

    Raises:
        ProblemError: `404 not_found` naming `place`.
    """
    try:
        await build_node_response(runtime, place, None, with_availability=False)
    except NodeNotHeld:
        if current_catalogue().un_system_enabled and await _node_model(runtime, place) is not None:
            return
        raise ProblemError(
            "not_found", parameter="place", detail=f"The graph has no place {place}."
        ) from None


def _classify_schema(exc: BaseException) -> ProblemError | None:
    failure = schema_failure(exc)
    if isinstance(failure, SchemaBuildPending | SchemaCheckBusy):
        busy = isinstance(failure, SchemaCheckBusy)
        retry = CHECK_BUSY_RETRY_AFTER_SECONDS if busy else SCHEMA_RETRY_AFTER_SECONDS
        return ProblemError(
            "service_unavailable",
            detail=str(failure),
            cause="check_busy" if busy else "schema_building",
            retry_after=retry,
            headers={"Retry-After": str(retry)},
        )
    if isinstance(failure, UnOriginNotServed | OriginUsageNotServed | NodeNotHeldError):
        return ProblemError(
            "not_found",
            detail=str(failure),
            cause="node_not_held" if isinstance(failure, NodeNotHeldError) else "origin_not_served",
        )
    if isinstance(failure, NodeViewTooLarge):
        logger.warning("Graph schema door refused a node view past its byte cap: %s", failure)
        return ProblemError("internal_error", detail=str(failure), cause="node_view_too_large")
    if isinstance(failure, NodeViewNotAdvancing):
        logger.warning(
            "Graph schema door refused a node view whose paged read did not advance: %s", failure
        )
        return ProblemError("internal_error", detail=str(failure), cause="graph_not_advancing")
    if isinstance(failure, NodeViewTimedOut):
        return ProblemError("deadline_exceeded", detail=str(failure))
    if isinstance(failure, SchemaBuildExpired):
        logger.warning("Graph schema door's build passed its flight deadline")
        return ProblemError(
            "deadline_exceeded", detail="the schema build passed its deadline; retry"
        )
    if not isinstance(failure, SchemaReadFailed):
        return None
    error = failure.error
    kind = schema_read_kind(error)
    if kind is SchemaReadKind.RATE_LIMITED:
        retry = math.ceil(
            error.retry_after
            if error.retry_after is not None
            else GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS
        )
        logger.warning("Graph schema door's graph read still answered 429: %s", error)
        return ProblemError(
            "service_unavailable",
            detail="the graph is limiting the rate of reads; retry",
            cause="upstream_rate_limited",
            retry_after=retry,
            headers={"Retry-After": str(retry)},
        )
    if kind is SchemaReadKind.EMPTY_LISTING:
        retry = math.ceil(
            error.retry_after if error.retry_after is not None else SCHEMA_REFUSAL_TTL_SECONDS
        )
        logger.warning("Graph schema door refused a UN terms build: %s", error)
        return ProblemError(
            "service_unavailable",
            detail=str(error),
            cause="listing_incomplete",
            retry_after=retry,
            headers={"Retry-After": str(retry)},
        )
    if kind is SchemaReadKind.TRUNCATED:
        logger.warning("Graph schema door refused a truncated term listing: %s", error)
        return ProblemError("internal_error", detail=str(error))
    if kind is SchemaReadKind.MISSING_DFO:
        logger.warning("Graph schema door refused a document no DFO provenance declares: %s", error)
        return ProblemError("internal_error", detail=str(error))
    if kind is SchemaReadKind.DEADLINE:
        return ProblemError(
            "deadline_exceeded",
            detail="the deadline expired during the schema door's graph reads; retry",
        )
    logger.warning("Graph schema door's DCP read failed: %s", error, exc_info=True)
    return ProblemError(
        "upstream_error" if kind is SchemaReadKind.UPSTREAM_CLIENT else "service_unavailable"
    )


def _classify_sources(exc: BaseException) -> ProblemError | None:
    failure = sources_failure(exc)
    if isinstance(failure, SourceDocumentNotFound):
        return ProblemError("not_found", detail=str(failure), parameter=_parameter("/dcid"))
    if isinstance(failure, NotASourceNode):
        return ProblemError("request_invalid", detail=str(failure), parameter=_parameter("/dcid"))
    if isinstance(failure, TooManyChildProvenances):
        logger.warning("Graph sources door refused a truncated child set: %s", failure)
        return ProblemError("service_unavailable", detail=str(failure))
    if isinstance(failure, GraphDeadlineExceededError):
        return ProblemError(
            "deadline_exceeded",
            detail="the request's deadline expired during the graph documentation read; retry",
        )
    if isinstance(failure, GraphReadError):
        client = resolve_failure(failure) is ResolveFailure.UPSTREAM_CLIENT
        logger.warning("Graph sources door's DCP read failed: %s", failure, exc_info=True)
        return ProblemError("upstream_error" if client else "service_unavailable")
    return None


def _classify_detail(exc: BaseException) -> ProblemError | None:
    return _classify_sources(exc) or _classify_schema(exc) or _classify_node(exc)


def _classify_schema_search(exc: BaseException) -> ProblemError | None:
    failure = schema_search_failure(exc)
    if failure is None:
        return None
    if isinstance(failure, SchemaSearchRateLimited):
        delay = (
            failure.retry_after
            if failure.retry_after is not None
            else GRAPH_RATE_LIMITED_RETRY_AFTER_SECONDS
        )
        retry = math.ceil(delay)
        logger.warning("Graph schema search's every leg was answered 429")
        return ProblemError(
            "service_unavailable",
            detail=str(failure),
            cause="upstream_rate_limited",
            retry_after=retry,
            headers={"Retry-After": str(retry)},
        )
    logger.warning("Graph schema search answered with no leg: %s", failure)
    return ProblemError("service_unavailable", detail=str(failure))


def _classify_resolve(exc: BaseException) -> ProblemError | None:
    failure = resolve_failure(exc)
    if failure is None:
        return None
    if failure is ResolveFailure.DEADLINE:
        return ProblemError(
            "deadline_exceeded", detail="the request's deadline expired during a graph read; retry"
        )
    logger.warning("Graph resolve door's DCP confirmation read failed: %s", exc, exc_info=True)
    return ProblemError(
        "upstream_error" if failure is ResolveFailure.UPSTREAM_CLIENT else "service_unavailable"
    )


def _classify_variables(exc: BaseException) -> ProblemError | None:
    failure = variables_failure(exc)
    if isinstance(failure, ListRequestInvalid):
        return ProblemError(
            "request_invalid", detail=str(failure), parameter=_parameter(failure.pointer)
        )
    if isinstance(failure, FilterNotHeld):
        return ProblemError("not_found", detail=str(failure), parameter=_parameter(failure.pointer))
    if isinstance(failure, VariablesNotServed):
        return ProblemError("not_found", detail=str(failure), cause="origin_not_served")
    return None


def _classify_browse(exc: BaseException) -> ProblemError | None:
    return (
        _classify_resolve(exc)
        or _classify_members(exc)
        or _classify_schema(exc)
        or _classify_variables(exc)
        or _classify_node(exc)
    )


async def _place_members(
    runtime: GraphRuntime, node_id: str, page_token: str | None, page_size: int
) -> dict[str, Any]:
    bound = bind_variables(runtime.deps.coverage)
    table = await variables_of(bound)
    binding = _binding(f"{_PATH}/members", f"variable:{node_id}", listing=table.digest)
    after = _position(page_token, binding)
    rows = await asyncio.to_thread(
        table.at_place, node_id, catalogue=bound.catalogue, coverage=bound.coverage.index
    )
    page, token = variable_page(rows, binding, after, page_size)
    # Presence is indexed only for the base scan and the covered provider and
    # recipient roles. The index cannot rule out other indicators at any place.
    return _page_body([{"id": r.ref, "label": r.label or r.ref} for r in page], token) | {
        "gaps": list(dict.fromkeys((*table.gaps, "variables_not_indexed"))),
    }


def _check_ids(ids: list[str]) -> None:
    if len(ids) > 50:
        raise _invalid("id", "Send at most 50 node ids.")
    for dcid in ids:
        _node_id(dcid, "id")


def _check_names(names: list[str]) -> None:
    if len(names) > 25 or any(not 1 <= len(n.strip()) <= RESOLVE_TEXT_MAX_LENGTH for n in names):
        raise _invalid("name", "Send up to 25 non-empty names of at most 200 characters.")


async def _batch_response(
    request: Request, cell: GraphDepsCell, ids: list[str], *, typed: bool
) -> Response:
    _check_ids(ids)
    with _read(cell, classifier=_classify_detail, sends_ids=True) as runtime:
        async with asyncio.timeout(GRAPH_NODE_TIMEOUT_SECONDS):
            body, cut = await _batch(runtime, ids, typed=typed)
            # A first-party answer is kept from shared caches, which cannot check the principal.
            return _json(request, body, no_store=cut or typed)


async def _lookup_response(
    request: Request,
    cell: GraphDepsCell,
    names: list[str],
    *,
    typed: bool,
    expand_members: bool = False,
    code_system: str | None = None,
) -> Response:
    _check_names(names)
    with _read(cell, classifier=_classify_browse) as runtime:
        async with asyncio.timeout(GRAPH_RESOLVE_TIMEOUT_SECONDS):
            body = await _lookup(
                runtime, names, typed=typed, expand_members=expand_members, code_system=code_system
            )
            return _json(request, body, no_store=typed)


def graph_router(
    cell: GraphDepsCell, *, artifacts: Callable[[], ArtifactStore] | None = None
) -> APIRouter:
    """Routes 13 to 15. Parquet redirects need storage from the Datasets surface."""
    router = APIRouter()

    @router.get(_PATH)
    async def get_nodes(
        request: Request,
        id: Annotated[list[str] | None, Query()] = None,
        name: Annotated[list[str] | None, Query()] = None,
        kind: NodeKind | None = None,
        format: Literal["json", "parquet"] | None = None,
        page_size: PageSize = 50,
        page_token: str | None = None,
    ) -> Response:
        refuse_view(request)
        if sum(mode is not None for mode in (id, name, kind)) != 1:
            raise _invalid("kind", "Choose one of id, name or kind.")
        if format is not None and kind != "indicator":
            raise _invalid("format", "format requires kind=indicator.")
        if page_token is not None and (kind is None or format == "parquet"):
            raise _invalid("page_token", "page_token requires a paged kind listing.")
        if "page_size" in request.query_params and (kind is None or format == "parquet"):
            raise _invalid("page_size", "page_size requires a paged kind listing.")
        if id is not None:
            return await _batch_response(request, cell, id, typed=False)
        if name is not None:
            return await _lookup_response(request, cell, name, typed=False)
        assert kind is not None
        with _read(cell, classifier=_classify_browse) as runtime:
            if format == "parquet":
                return await _download(runtime, artifacts)
            async with asyncio.timeout(GRAPH_NODE_TIMEOUT_SECONDS):
                page, cut = await _browse(runtime, kind, page_token, page_size)
                return _json(request, {"mode": "browse", "kind": kind, **page}, no_store=cut)

    @router.get(f"{_PATH}/detail")
    async def get_detail(
        request: Request,
        id: str,
        place: str | None = None,
    ) -> Response:
        refuse_view(request)
        _node_id(id, "id")
        if place is not None:
            _node_id(place, "place")
        with _read(cell, classifier=_classify_detail, sends_ids=True) as runtime:
            async with asyncio.timeout(GRAPH_NODE_TIMEOUT_SECONDS):
                model = None
                try:
                    node, cut = await build_node_response(
                        runtime, id, None, with_availability=place is None
                    )
                except NodeNotHeld:
                    if not current_catalogue().un_system_enabled:
                        raise
                    model = await _node_model(runtime, id)
                    if model is None:
                        raise
                    node, cut = _node_from_model(model), False
                body = _summarize_node(node)
                if body["kind"] in {"class", "property"}:
                    model = model or await _node_model(runtime, id)
                    _model_origin(body, model)
                    cut |= model is not None and bool(model.capped)
                if place is not None and not isinstance(node, StatVarNode):
                    raise _invalid("place", "place applies to indicator coverage.")
                if model is not None:
                    body["neighbours"] = model.model_dump(mode="json")
                if isinstance(node, StatVarNode):
                    body["coverage"], coverage_cut = await _indicator_coverage(runtime, node, place)
                    cut |= coverage_cut
                elif isinstance(node, SourceNode):
                    entry = _source_entries(current_catalogue().build_id).get(id)
                    if entry is not None:
                        body["documentation"] = entry
                elif isinstance(node, DatasetNode | ProvenanceNode):
                    try:
                        doc, doc_cut = await read_source_documentation(runtime.deps, id)
                    except SourceDocumentNotFound:
                        pass
                    else:
                        # v1's documentation also sends the block as `license`; /v2 sends
                        # it once, as `licence`.
                        body["documentation"] = doc.model_dump(mode="json", exclude={"license"})
                        cut |= doc_cut
                return _json(request, body, no_store=cut)

    @router.get(f"{_PATH}/members")
    async def get_members(
        request: Request,
        id: str,
        relation: Relation,
        as_of: str | None = None,
        projection: Projection | Literal["places"] | None = None,
        page_size: PageSize = 50,
        page_token: str | None = None,
    ) -> Response:
        _node_id(id, "id")
        if relation != "includes":
            if projection is not None:
                raise _invalid("projection", "projection requires relation=includes.")
            if as_of is not None:
                raise _invalid("as_of", "as_of requires relation=includes.")
        day = _as_of(as_of)
        with _read(cell, classifier=_classify_browse, sends_ids=True) as runtime:
            async with asyncio.timeout(GRAPH_NODE_TIMEOUT_SECONDS):
                v1_relation = _RELATIONS[relation]
                if relation == "includes":
                    policy = membership_policy(runtime.membership)
                    party = None if id in policy else get_index().parties.get(id)
                    if party is not None and party.totals is not None and party.totals in policy:
                        id = party.totals
                    if id in policy and policy.get(id).kind == "region":
                        v1_relation = "countries"
                if (
                    relation == "variable"
                    and id
                    not in catalogue_lists(current_catalogue().build_id).provenances_by_dataset
                ):
                    node, _ = await build_node_response(runtime, id, None, with_availability=False)
                    if node.kind in PLACE_KINDS:
                        return _json(
                            request, await _place_members(runtime, id, page_token, page_size)
                        )

                page, cut = await read_members_page(
                    runtime,
                    id,
                    v1_relation,
                    projection=None if projection == "places" else projection,
                    as_of=day,
                    page_token=page_token,
                    page_size=page_size,
                    listing_build=_walk_build(),
                )
                items = [
                    {"id": item.ref, "label": item.label or item.ref}
                    | (
                        {"code": item.code, "parent": item.parent}
                        if isinstance(item, CodeItem)
                        else {}
                    )
                    for item in page.items
                ]
                body = _page_body(items, page.next_cursor)
                if page.total is not None:
                    body["count"] = page.total
                if page.gaps:
                    body["gaps"] = page.gaps
                return _json(request, body, no_store=cut)

    return router


def _private_response(response: Response) -> Response:
    """Keep the shared body's validator without caching an authenticated response."""
    response.headers["Cache-Control"] = "no-store"
    return response


def internal_graph_router(
    cell: GraphDepsCell, *, principals: Callable[[], Principals]
) -> APIRouter:
    """Typed node, name, and code lookups, admitting a principal of
    `principals` with the `refresh` grant (`service.first_party_route_class`)."""
    router = APIRouter(route_class=first_party_route_class(principals))

    @router.get(NODES_PATH, include_in_schema=False)
    async def get_typed_nodes(request: Request, id: Annotated[list[str], Query()]) -> Response:
        return await _batch_response(request, cell, id, typed=True)

    @router.get(NAMES_PATH, include_in_schema=False)
    async def get_typed_names(
        request: Request, name: Annotated[list[str], Query()], expand_members: bool = False
    ) -> Response:
        return await _lookup_response(
            request, cell, name, typed=True, expand_members=expand_members
        )

    @router.get(CODES_PATH, include_in_schema=False)
    async def get_typed_codes(
        request: Request,
        code_system: Annotated[str, Query(min_length=1, max_length=RESOLVE_TEXT_MAX_LENGTH)],
        name: Annotated[list[str], Query()],
    ) -> Response:
        if len(request.query_params.getlist("code_system")) != 1:
            raise _invalid("code_system", "Send exactly one code system.")
        _node_id(code_system, "code_system")
        return await _lookup_response(request, cell, name, typed=True, code_system=code_system)

    return router


def explorer_router(cell: GraphDepsCell, *, principals: Callable[[], Principals]) -> APIRouter:
    """The website reads the schema even when the Datasets runtime is not mounted."""
    router = APIRouter(route_class=first_party_route_class(principals))

    @router.get("/internal/graph/schema", include_in_schema=False)
    async def get_schema(request: Request) -> Response:
        with _read(cell, classifier=_classify_schema) as runtime:
            return _private_response((await explorer.get_schema(runtime.deps)).respond(request))

    @router.get("/internal/graph/schema/terms", include_in_schema=False)
    async def get_schema_terms(request: Request) -> Response:
        with _read(cell, classifier=_classify_schema) as runtime:
            return _private_response(
                (await explorer.get_schema_terms(runtime.deps)).respond(request)
            )

    @router.get("/internal/graph/schema/terms/un_system", include_in_schema=False)
    async def get_un_schema_terms(request: Request) -> Response:
        with _read(cell, classifier=_classify_schema) as runtime:
            return _private_response(
                (await explorer.get_un_schema_terms(runtime.deps)).respond(request)
            )

    @router.post("/internal/graph/schema/check", include_in_schema=False)
    async def post_schema_check(body: SchemaCheckRequest) -> Response:
        with _read(cell, classifier=_classify_schema) as runtime:
            return _private_response(
                Response(
                    content=await explorer.post_schema_check(runtime.deps, body),
                    media_type="application/json",
                )
            )

    @router.get("/internal/graph/schema/node", include_in_schema=False)
    async def get_schema_node(id: str, request: Request) -> Response:
        _node_id(id, "id")
        with _read(cell, classifier=_classify_schema, sends_ids=True) as runtime:
            return _private_response(
                (await explorer.get_schema_node(id, runtime.deps)).respond(request)
            )

    @router.get("/internal/graph/schema/usage", include_in_schema=False)
    async def get_schema_usage(request: Request) -> Response:
        with _read(cell, classifier=_classify_schema) as runtime:
            return _private_response(
                (await explorer.get_schema_usage(runtime.deps)).respond(request)
            )

    @router.get("/internal/graph/schema/usage/base", include_in_schema=False)
    async def get_schema_usage_base(request: Request) -> Response:
        with _read(cell, classifier=_classify_schema) as runtime:
            return _private_response(
                (await explorer.get_schema_usage_base(runtime.deps)).respond(request)
            )

    @router.get("/internal/graph/schema/usage/un_system", include_in_schema=False)
    async def get_schema_usage_un_system(request: Request) -> Response:
        with _read(cell, classifier=_classify_schema) as runtime:
            return _private_response(
                (await explorer.get_schema_usage_un_system(runtime.deps)).respond(request)
            )

    @router.get("/internal/graph/schema/search", include_in_schema=False)
    async def get_schema_search(
        request: Request, q: SearchQuery, base: bool = False, un: bool = False
    ) -> Response:
        with _read(cell, classifier=_classify_schema_search) as runtime:
            try:
                policy = NODE_MEMBERSHIP_SLOT(request)
            except StateNotSet:
                policy = None
            answer = await explorer.get_schema_search(runtime.deps, policy, q, base, un)
            return _private_response(JSONResponse(answer.model_dump(mode="json")))

    return router
