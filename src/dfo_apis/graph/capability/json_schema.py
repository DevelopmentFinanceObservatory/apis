"""Serve `GET /api/graph/json-schema`, the JSON Schema of every served request and response body.

`served_wire_schemas` names the models, the same set `dfo_apis.graph.capability.version` hashes into the
capability token. The document is encoded once when the door is built and answers
`public, max-age=300` with a strong `ETag` and a gzip representation, honouring
`If-None-Match` with 304. It changes only with a deploy.
"""

from __future__ import annotations

import functools
from typing import Any

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from dfo_apis.graph.nodes.node_models import NodeResponse, NodesRequest, NodesResponse
from dfo_apis.graph.nodes.resolve_models import GraphResolveRequest, ResolveResponse
from dfo_apis.graph.nodes.source_models import SourceCatalogue, SourceDocumentation
from dfo_apis.graph.operations.members import MembersPage, Roots
from dfo_apis.graph.operations.variables import VariablesPage
from dfo_apis.graph.schema.node_view_models import SchemaNodeView
from dfo_apis.graph.schema.schema_models import (
    DatasetUsage,
    SchemaCheckRequest,
    SchemaCheckResponse,
    SchemaDocument,
    SchemaSearch,
    SchemaTerms,
)
from dfo_data_tools.platform.web.doors import DoorContribution
from dfo_data_tools.platform.web.static_response import FrozenJSON, freeze_public_json
from dfo_data_tools.platform.wire.health import HealthResponse
from dfo_data_tools.platform.wire.problem import ProblemSpec


def served_wire_schemas() -> dict[str, dict[str, Any]]:
    """The JSON Schema of each served request and response body, keyed by name.

    A request schema is built in validation mode, where a defaulted field is optional. A
    response schema is built in serialisation mode, which describes the body the server emits.
    """
    return {
        "health_response": HealthResponse.model_json_schema(mode="serialization"),
        "resolve_request": GraphResolveRequest.model_json_schema(),
        "resolve_response": ResolveResponse.model_json_schema(mode="serialization"),
        "node_response": TypeAdapter(NodeResponse).json_schema(mode="serialization"),
        "nodes_request": NodesRequest.model_json_schema(),
        "nodes_response": NodesResponse.model_json_schema(mode="serialization"),
        "members_response": MembersPage.model_json_schema(mode="serialization"),
        "roots_response": Roots.model_json_schema(mode="serialization"),
        "variables_response": VariablesPage.model_json_schema(mode="serialization"),
        "source_documentation_response": SourceDocumentation.model_json_schema(
            mode="serialization"
        ),
        "source_catalogue_response": SourceCatalogue.model_json_schema(mode="serialization"),
        "schema_response": SchemaDocument.model_json_schema(mode="serialization"),
        "schema_terms_response": SchemaTerms.model_json_schema(mode="serialization"),
        "schema_usage_response": DatasetUsage.model_json_schema(mode="serialization"),
        "schema_node_response": SchemaNodeView.model_json_schema(mode="serialization"),
        "schema_check_request": SchemaCheckRequest.model_json_schema(),
        "schema_check_response": SchemaCheckResponse.model_json_schema(mode="serialization"),
        "schema_search_response": SchemaSearch.model_json_schema(mode="serialization"),
    }


class GraphJsonSchema(BaseModel):
    """The full `GET /api/graph/json-schema` document."""

    model_config = ConfigDict(title="GraphJsonSchema")

    schemas: dict[str, dict[str, Any]] = Field(
        description="JSON Schema of each served request and response body, keyed by name"
    )
    capabilities: str = Field(description="path of this surface's capability document")


@functools.cache
def _frozen_json_schema() -> FrozenJSON:
    document = GraphJsonSchema(
        schemas=served_wire_schemas(), capabilities="/api/graph/capabilities"
    )
    return freeze_public_json(document.model_dump(mode="json"), max_age=300)


def classify_json_schema_exception(_exc: BaseException) -> ProblemSpec | None:
    """This door has no exceptions to classify."""
    return None


async def get_json_schema(request: Request) -> Response:
    return _frozen_json_schema().respond(request)


def build_json_schema_door() -> DoorContribution:
    # Encode the document now, so a model that cannot render a schema fails startup.
    _frozen_json_schema()
    router = APIRouter()
    # `response_model` documents the response body in `/openapi.json`.
    router.add_api_route(
        "/api/graph/json-schema", get_json_schema, methods=["GET"], response_model=GraphJsonSchema
    )
    return DoorContribution(router=router, classify=classify_json_schema_exception)
