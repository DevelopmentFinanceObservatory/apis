"""The public v1 Search response schemas share the canonical problem cause."""

from tests.apis.app.openapi.test_problem_details_schema_merge import _refs_named
from tests.apis.app.openapi.test_problem_details_schema_merge import (
    composed_schema as composed_schema,
)


def test_search_non_answer_parts_share_the_canonical_cause(composed_schema):
    schemas = composed_schema["components"]["schemas"]
    # Search text-door parts share the `Cause` component.
    assert "Unsupported" in schemas
    assert _refs_named(schemas["Unsupported"]["properties"]["cause"], "Cause")
    assert "NoData" in schemas
    assert _refs_named(schemas["NoData"]["properties"]["cause"], "Cause")
