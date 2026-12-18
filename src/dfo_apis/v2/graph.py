"""The v2 Graph routes, over the composed Graph surface's release-bound readers."""

from __future__ import annotations

import asyncio
import bisect
import logging
import re
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import date
from typing import Annotated, Any, Literal
from urllib.parse import urlencode

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse

from dfo_apis.datasets.doors.deps import DepsNotStarted
from dfo_apis.graph.app import classify_runtime_exception
from dfo_apis.graph.config import GRAPH_NODE_TIMEOUT_SECONDS, GRAPH_RESOLVE_TIMEOUT_SECONDS
from dfo_apis.graph.doors.members import (
    CodeItem,
    MembersRelation,
    catalogue_lists,
    classify_members_exception,
    code_roots,
    membership_policy,
    membership_roots,
    read_members_page,
)
from dfo_apis.graph.doors.node import build_node_batch, build_node_response, classify_node_exception
from dfo_apis.graph.doors.resolve import classify_resolve_exception, run_resolve
from dfo_apis.graph.doors.schema import (
    classify_schema_exception,
    frozen_node_view,
    frozen_schema,
    frozen_un_terms,
)
from dfo_apis.graph.doors.sources import (
    classify_sources_exception,
    frozen_source_catalogue,
    read_source_documentation,
)
from dfo_apis.graph.doors.variables import (
    bind_variables,
    classify_variables_exception,
    variable_page,
    variables_of,
)
from dfo_apis.graph.nodes.node_models import (
    DatasetNode,
    NodeResponse,
    NotHeldEntry,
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
from dfo_apis.graph.reads.deps import GraphDepsCell, GraphRuntime, run_dcp_read
from dfo_apis.graph.schema.node_view_models import SchemaNodeView
from dfo_apis.graph.schema.schema_models import SchemaTerms
from dfo_apis.graph.wire import cursor, routing
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError, ArtifactStoreError
from dfo_apis.stores.artifacts.store import ArtifactStore, RenewingArtifactStore, Tier
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import SIGNED_URL_TTL
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import served_origin_key
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.pack.membership import DEFAULT_PROJECTION, Projection
from dfo_data_tools.indexes.entity_resolution.types import (
    PLACE_KINDS,
    EntityKind,
    Kind,
    entity_kind,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import is_un_dcid, scan_places
from dfo_data_tools.indexes.origin_catalogue.tables.origins import OriginId
from dfo_data_tools.platform.wire.problem import ProblemSpec

logger = logging.getLogger(__name__)

type NodeKind = Literal[
    "place", "group", "organisation", "indicator", "source", "code", "class", "property", "other"
]
type Relation = Literal["includes", "child", "code", "variable", "dataset"]
type PageSize = Annotated[int, Query(ge=1, le=500)]

_PATH = "/v2/graph/node"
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


def _invalid(pointer: str, detail: str) -> ProblemError:
    return ProblemError("request_invalid", pointer=f"/{pointer}", detail=detail)


def _as_of(value: str | None) -> date | None:
    if value is None:
        return None
    try:
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError
        return date.fromisoformat(value)
    except ValueError:
        raise _invalid("as_of", "Use an ISO date in YYYY-MM-DD form.") from None


def _node_id(value: str, pointer: str) -> None:
    if len(value) > routing.DCID_MAX_LENGTH or not re.fullmatch(routing.DcidConvertor.regex, value):
        raise _invalid(pointer, f"Use a graph id of at most {routing.DCID_MAX_LENGTH} characters.")


@contextmanager
def _read(
    cell: GraphDepsCell,
    *,
    classifier: Callable[[BaseException], ProblemSpec | None] = classify_node_exception,
) -> Generator[GraphRuntime]:
    """Bind the same served catalogue and release as v1 for the entire Graph request."""
    try:
        runtime = cell.get()
        with runtime.request_scope():
            yield runtime
    except TimeoutError:
        raise ProblemError("deadline_exceeded", detail="The graph read timed out.") from None
    except Exception as exc:
        spec = classifier(exc) or classify_runtime_exception(exc)
        if spec is None:
            raise
        if spec.log is not None:
            logger.warning("%s", spec.log, exc_info=spec.log_traceback)
        code = {
            "node_not_held": "not_found",
            "timeout": "deadline_exceeded",
        }.get(spec.code, spec.code)
        pointer = {"/dcid": "/id", "/cursor": "/page_token"}.get(spec.pointer, spec.pointer)
        raise ProblemError(
            code, detail=spec.detail, pointer=pointer, cause=spec.cause.code if spec.cause else None
        ) from exc


def _json(request: Request, body: dict[str, Any], *, cut: bool = False) -> Response:
    cache = CacheClass.NO_STORE if cut else CacheClass.SHORT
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
        source = next((row for row in catalogue.provenance_rows() if row.source.ref == dcid), None)
        if source is not None:
            return source.data_commons.id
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


def _summarize_node(node: NodeResponse) -> dict[str, Any]:
    origin = None
    if isinstance(node, SourceNode) and node.source.data_commons is not None:
        origin = node.source.data_commons.id
    elif isinstance(node, DatasetNode) and node.dataset.data_commons is not None:
        origin = node.dataset.data_commons.id
    elif isinstance(node, ProvenanceNode) and node.provenance.data_commons is not None:
        origin = node.provenance.data_commons.id
    summary = _summary(node.ref, _kind(node.kind, node.types), node.label, origin=origin)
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


def _typed_detail(node: NodeResponse, as_of: date | None = None) -> dict[str, Any]:
    """Project the public node, replacing internal navigation with v2 links."""
    detail = node.model_dump(mode="json")
    links = {}
    for key in node.links:
        relation = _LINK_RELATIONS.get(key)
        if relation is None:
            continue
        query = urlencode({"id": node.ref, "relation": relation})
        if relation == "includes" and as_of is not None:
            query += f"&as_of={as_of.isoformat()}"
        links[key] = f"{_PATH}/members?{query}"
    detail["links"] = links
    if isinstance(node, SourceNode | DatasetNode | ProvenanceNode):
        query = urlencode({"id": node.ref})
        detail[node.kind]["documentation"] = f"{_PATH}/detail?{query}"
    return detail


async def _batch(
    runtime: GraphRuntime, ids: list[str], *, typed: bool
) -> tuple[dict[str, Any], bool]:
    response, cut = await build_node_batch(runtime, ids)
    items = []
    for node in response.nodes:
        if isinstance(node, NotHeldEntry):
            items.append({"id": node.ref, "status": "not_held"})
            continue
        item = _summarize_node(node)
        if typed:
            item["detail"] = _typed_detail(node)
        items.append(item)
    return {"items": items}, cut


async def _lookup(
    runtime: GraphRuntime,
    names: list[str],
    *,
    typed: bool,
    kinds: list[EntityKind] | None,
    code_system: str | None,
    expand_members: bool,
) -> dict[str, Any]:
    def summary(entity: EntityRef) -> dict[str, Any]:
        node = _summary(entity.ref, _kind(entity.kind), entity.label)
        if typed:
            node["entity_kind"] = entity.kind
        return node

    selected = list(DEFAULT_RESOLVE_KINDS) if typed else [*DEFAULT_RESOLVE_KINDS, "code"]
    body = GraphResolveRequest(
        texts=names,
        kinds=kinds or selected,
        code_system=code_system,
        expand=["members"] if expand_members else [],
    )
    resolved = await run_resolve(runtime.deps, body, policy=runtime.membership, near_matches=typed)
    items: list[dict[str, Any]] = []
    for name, result in zip(names, resolved.results, strict=True):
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
            items.append(miss)
        if typed:
            resolution = result.model_dump(mode="json", by_alias=True)
            if isinstance(result.members, str) and result.entity is not None:
                query = urlencode({"id": result.entity.ref, "relation": "includes"})
                resolution["members"] = f"{_PATH}/members?{query}"
            items[-1]["resolution"] = resolution
    return {"items": items}


async def _model_terms(
    runtime: GraphRuntime,
) -> dict[str, tuple[set[str], str | None, OriginId | None]]:
    deadline = time.monotonic() + GRAPH_NODE_TIMEOUT_SECONDS
    deps = runtime.deps
    schema = await frozen_schema(deps, code_index=get_index(), deadline=deadline)
    terms = list(SchemaTerms.model_validate_json(schema.terms.identity).terms)
    if deps.un_terms is not None and current_catalogue().un_system_enabled:
        un = await frozen_un_terms(deps, deadline=deadline)
        terms.extend(SchemaTerms.model_validate_json(un.identity).terms)
    return {term.ref: (set(term.types), term.label, term.declared_by) for term in terms}


async def _browse(
    runtime: GraphRuntime, kind: NodeKind, page_token: str | None, limit: int
) -> dict[str, Any]:
    match kind:
        case "indicator":
            variables = await variables_of(bind_variables(runtime.deps.coverage))
            binding = _binding(_PATH, kind, listing=variables.digest)
            rows, next_token = variable_page(
                variables.rows, binding, _position(page_token, binding), limit
            )
            return _page_body([_summary(row.ref, kind, row.label) for row in rows], next_token)
        case "source":
            frozen = frozen_source_catalogue(current_catalogue().build_id)
            catalogue = SourceCatalogue.model_validate_json(frozen.identity)
            items = [
                _summary(e.source.ref, kind, e.source.label, origin=e.data_commons.id)
                | {"count": len(e.datasets), "catalogue": e.model_dump(mode="json")}
                for e in catalogue.sources
            ]
        case "code" | "group" | "place":
            if kind == "code":
                roots = code_roots(get_index())
            else:
                roots = membership_roots(
                    membership_policy(runtime.membership), "group" if kind == "group" else "region"
                )
            items = [_summary(root.ref, kind, root.label) | {"count": root.count} for root in roots]
        case "class" | "property":
            match_type = kind.capitalize()
            items = [
                _summary(ref, kind, label, origin=origin)
                for ref, (types, label, origin) in (await _model_terms(runtime)).items()
                if match_type in types
            ]
        case "organisation":
            items = [
                _summary(row.dcid, kind, row.label)
                for row in get_index().parties.values()
                if _kind(entity_kind(row.types)) == kind
            ]
        case "other":
            raise _invalid("kind", "This node kind has no browse listing.")
    return _summary_page(items, _binding(_PATH, kind, listing=_walk_build()), page_token, limit)


def _indicator_file(data: bytes, digest: str, store: ArtifactStore) -> str:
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
            _indicator_file, variables.table.identity, variables.digest, store
        )
    except (DepsNotStarted, ArtifactStoreError) as exc:
        logger.warning("The indicator file could not be served.", exc_info=True)
        raise ProblemError(
            "service_unavailable", detail="The indicator file is unavailable."
        ) from exc
    return RedirectResponse(url, status_code=302, headers={"Cache-Control": "no-store"})


async def _indicator_coverage(
    runtime: GraphRuntime, node: StatVarNode, place: str | None
) -> tuple[dict[str, Any] | None, bool]:
    if place is None:
        availability = node.stat_var.availability
        return availability.model_dump(mode="json") if availability is not None else None, False
    if runtime.read_observations is None:
        raise ProblemError("service_unavailable", detail="Place coverage is unavailable.")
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
    complete = all(facet.dates_complete for facet in facets)
    return {"place": place, "years": years, "complete": complete}, not complete


def _classify_detail(exc: BaseException) -> ProblemSpec | None:
    return (
        classify_sources_exception(exc)
        or classify_schema_exception(exc)
        or classify_node_exception(exc)
    )


def _classify_browse(exc: BaseException) -> ProblemSpec | None:
    return (
        classify_resolve_exception(exc)
        or classify_members_exception(exc)
        or classify_schema_exception(exc)
        or classify_variables_exception(exc)
    )


def _place_variables(runtime: GraphRuntime, dcid: str, ids: list[str]) -> set[str]:
    """Published coverage at a place: the catalogue's scan bitsets and release coverage rows."""
    catalogue = current_catalogue()
    coverage = runtime.deps.coverage.snapshot().index
    place = frozenset({dcid})
    return (
        {ref for ref in ids if dcid in scan_places(catalogue, ref)}
        | coverage.variables_with_rows(variables=ids, bound={"recipient": place})
        | coverage.variables_with_rows(variables=ids, bound={"donor": place})
    )


async def _place_members(
    runtime: GraphRuntime, node_id: str, page_token: str | None, page_size: int
) -> dict[str, Any]:
    table = await variables_of(bind_variables(runtime.deps.coverage))
    binding = _binding("/v2/graph/node/members", f"variable:{node_id}", listing=table.digest)
    after = _position(page_token, binding)
    found = await asyncio.to_thread(_place_variables, runtime, node_id, [r.ref for r in table.rows])
    rows = tuple(row for row in table.rows if row.ref in found)
    page, token = variable_page(rows, binding, after, page_size)
    return _page_body([{"id": r.ref, "label": r.label or r.ref} for r in page], token) | {
        "count": len(rows),
    }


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
        view: Literal["typed"] | None = None,
        kinds: Annotated[list[EntityKind] | None, Query()] = None,
        code_system: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
        expand_members: bool = False,
        format: Literal["json", "parquet"] | None = None,
        page_size: PageSize = 50,
        page_token: str | None = None,
    ) -> Response:
        if sum(mode is not None for mode in (id, name, kind)) != 1:
            raise _invalid("kind", "Choose one of id, name or kind.")
        if view is not None and kind is not None:
            raise _invalid("view", "view=typed requires id or name.")
        for option in ("kinds", "code_system", "expand_members"):
            if option in request.query_params and (name is None or view != "typed"):
                raise _invalid(option, f"{option} requires name and view=typed.")
        if code_system is not None and "code" not in (kinds or []):
            raise _invalid("code_system", "code_system requires kinds=code.")
        if format is not None and kind != "indicator":
            raise _invalid("format", "format requires kind=indicator.")
        if page_token is not None and (kind is None or format == "parquet"):
            raise _invalid("page_token", "page_token requires a paged kind listing.")
        if "page_size" in request.query_params and (kind is None or format == "parquet"):
            raise _invalid("page_size", "page_size requires a paged kind listing.")
        if id is not None:
            if len(id) > 50:
                raise _invalid("id", "Send at most 50 node ids.")
            for dcid in id:
                _node_id(dcid, "id")
            with _read(cell) as runtime:
                async with asyncio.timeout(GRAPH_NODE_TIMEOUT_SECONDS):
                    body, cut = await _batch(runtime, id, typed=view == "typed")
                    return _json(request, body, cut=cut)
        if name is not None:
            if len(name) > 25 or any(
                not 1 <= len(n.strip()) <= RESOLVE_TEXT_MAX_LENGTH for n in name
            ):
                raise _invalid("name", "Send up to 25 non-empty names of at most 200 characters.")
            with _read(cell, classifier=_classify_browse) as runtime:
                async with asyncio.timeout(GRAPH_RESOLVE_TIMEOUT_SECONDS):
                    return _json(
                        request,
                        await _lookup(
                            runtime,
                            name,
                            typed=view == "typed",
                            kinds=kinds,
                            code_system=code_system,
                            expand_members=expand_members,
                        ),
                    )
        assert kind is not None
        with _read(cell, classifier=_classify_browse) as runtime:
            if format == "parquet":
                return await _download(runtime, artifacts)
            async with asyncio.timeout(GRAPH_NODE_TIMEOUT_SECONDS):
                page = await _browse(runtime, kind, page_token, page_size)
                return _json(request, {"kind": kind, **page})

    @router.get(f"{_PATH}/detail")
    async def get_detail(
        request: Request,
        id: str,
        place: str | None = None,
        view: Literal["model", "typed"] | None = None,
        as_of: str | None = None,
    ) -> Response:
        _node_id(id, "id")
        if place is not None:
            _node_id(place, "place")
            if view is not None:
                raise _invalid("place", "place applies to indicator coverage and takes no view.")
        if as_of is not None and view != "typed":
            raise _invalid("as_of", "as_of requires view=typed.")
        day = _as_of(as_of)
        with _read(cell, classifier=_classify_detail) as runtime:
            async with asyncio.timeout(GRAPH_NODE_TIMEOUT_SECONDS):
                node, cut = await build_node_response(runtime, id, day)
                body = _summarize_node(node)
                if view == "typed":
                    body["detail"] = _typed_detail(node, day)
                    return _json(request, body, cut=cut)
                if place is not None and not isinstance(node, StatVarNode):
                    raise _invalid("place", "place applies to indicator coverage.")
                if view == "model" or body["kind"] in {"class", "property"}:
                    frozen = await frozen_node_view(runtime.deps, id)
                    model = SchemaNodeView.model_validate_json(frozen.identity)
                    body["neighbours"] = model.model_dump(mode="json")
                    if model.centre.declared_by is not None:
                        body["origin"] = model.centre.declared_by
                    cut |= bool(model.capped)
                elif isinstance(node, StatVarNode):
                    body["coverage"], coverage_cut = await _indicator_coverage(runtime, node, place)
                    cut |= coverage_cut
                elif isinstance(node, SourceNode):
                    frozen = frozen_source_catalogue(current_catalogue().build_id)
                    sources = SourceCatalogue.model_validate_json(frozen.identity).sources
                    entry = next((entry for entry in sources if entry.source.ref == id), None)
                    if entry is not None:
                        body["documentation"] = entry.model_dump(mode="json")
                elif isinstance(node, DatasetNode | ProvenanceNode):
                    doc, doc_cut = await read_source_documentation(runtime.deps, id)
                    body["documentation"] = doc.model_dump(mode="json")
                    cut |= doc_cut
                return _json(request, body, cut=cut)

    @router.get(f"{_PATH}/members")
    async def get_members(
        request: Request,
        id: str,
        relation: Relation,
        as_of: str | None = None,
        projection: Projection | None = None,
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
        with _read(cell, classifier=_classify_browse) as runtime:
            async with asyncio.timeout(GRAPH_NODE_TIMEOUT_SECONDS):
                v1_relation = _RELATIONS[relation]
                if relation == "includes":
                    policy = membership_policy(runtime.membership)
                    if id in policy and policy.get(id).kind == "region":
                        v1_relation = "countries"
                    projection = projection or DEFAULT_PROJECTION
                if (
                    relation == "variable"
                    and id
                    not in catalogue_lists(current_catalogue().build_id).provenances_by_dataset
                ):
                    node, _ = await build_node_response(runtime, id, None)
                    if node.kind in PLACE_KINDS:
                        return _json(
                            request, await _place_members(runtime, id, page_token, page_size)
                        )

                page, cut = await read_members_page(
                    runtime,
                    id,
                    v1_relation,
                    projection=projection,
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
                return _json(request, body, cut=cut)

    return router
