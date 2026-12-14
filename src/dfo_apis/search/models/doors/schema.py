"""The document `GET /api/search/json-schema` serves, which the capability token also hashes."""

from __future__ import annotations

from dfo_apis.search.models.doors.request import ResolveRequest
from dfo_apis.search.models.doors.response import RESOLVE_RESPONSE_ADAPTER
from dfo_apis.search.models.terms.vocab import SCHEMA_VERSION
from dfo_apis.stores.specs.runtime import mint_version, public_identity_schema
from dfo_data_tools.indexes.code_index.model.declarations import DATASETS


def _with_declared_datasets(request_schema: dict) -> dict:
    """List the declared datasets (`dfo_data_tools.indexes.code_index.model.declarations.DATASETS`), in rank order, as the
    values a parsed part's `provenance` takes: one `const` per dataset, titled with its label,
    described by its description and flagged with `x-opt-in`. The declarations are code, so
    the schema and the capability version that hashes it are fixed per process. Reading the
    code index would need a bound graph release."""
    field = request_schema["$defs"]["ParsedPart"]["properties"]["provenance"]
    named = next(branch for branch in field["anyOf"] if branch.get("type") == "string")
    named["oneOf"] = [
        {
            "const": dataset.id,
            "title": dataset.label,
            "description": dataset.description,
            "x-opt-in": dataset.opt_in,
        }
        for dataset in sorted(DATASETS, key=lambda dataset: dataset.rank)
    ]
    return request_schema


def _wire_schema(schema: dict) -> dict:
    if mint_version() == 2:
        definitions = schema["$defs"]
        legacy = definitions["BaseIdentity"]
        legacy["properties"]["identity_version"] = {"const": "spec1", "default": "spec1"}
        for field in ("family", "party_totals"):
            legacy["properties"].pop(field, None)
        definitions["BaseIdentity"] = {"oneOf": [legacy, public_identity_schema()]}
    return schema


def schema_payload() -> dict:
    """The versioned, unauthenticated contract schema. Capabilities are linked by relative
    path."""
    return {
        "schema_version": SCHEMA_VERSION,
        "request": _wire_schema(_with_declared_datasets(ResolveRequest.model_json_schema())),
        "response": _wire_schema(RESOLVE_RESPONSE_ADAPTER.json_schema(mode="serialization")),
        "capabilities": "/api/search/capabilities",
    }
