"""Pin the v1 JSON schema for omitted observations."""

from __future__ import annotations

import pytest

from search.engine.app import create_app
from tests.apis.search.test_observations_omission_contract import _EXPECTED_REASONS
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _schema() -> dict:
    """The composed OpenAPI schema for the search engine surface, built with
    no live credential -- app.openapi() needs no lifespan/materialise client,
    same as test_openapi_response_models.py's own `schema` fixture."""
    graph = FakeGraph()
    app = create_app(graph=graph, resolver=make_resolver(graph), llm=FakeLLM())
    return app.openapi()


class TestObservationsOmissionOpenAPISchema:
    def test_reason_vocabulary_is_pinned(self):
        # Pydantic inlines this `Literal` as the `reason` property's enum.
        schema = _schema()
        omission = schema["components"]["schemas"]["ObservationsOmission"]
        reason_schema = omission["properties"]["reason"]
        assert reason_schema["type"] == "string"
        assert set(reason_schema["enum"]) == _EXPECTED_REASONS
        assert len(reason_schema["enum"]) == len(_EXPECTED_REASONS), (
            "duplicate reason literal in the schema's enum"
        )

    def test_field_set_is_pinned(self):
        schema = _schema()
        omission = schema["components"]["schemas"]["ObservationsOmission"]
        assert set(omission["properties"]) == {
            "reason",
            "message",
            "pairs",
            "cap",
            "dispatched",
            "empty",
            "hard_failed",
            "facet_rejected",
        }
        # Reject fields absent from the pinned wire shape.
        assert omission["additionalProperties"] is False
        assert omission["required"] == ["reason", "message"]
        for optional_field in (
            "pairs",
            "cap",
            "dispatched",
            "empty",
            "hard_failed",
            "facet_rejected",
        ):
            branches = omission["properties"][optional_field]["anyOf"]
            assert any(branch.get("type") == "integer" for branch in branches), optional_field
            assert any(branch.get("type") == "null" for branch in branches), optional_field

    def test_spec_observations_omitted_is_an_optional_ref(self):
        schema = _schema()
        spec_observations = schema["components"]["schemas"]["SpecObservations"]
        omitted = spec_observations["properties"]["omitted"]
        refs = {branch["$ref"] for branch in omitted["anyOf"] if "$ref" in branch}
        assert refs == {"#/components/schemas/ObservationsOmission"}
        assert any(branch.get("type") == "null" for branch in omitted["anyOf"])
        assert "omitted" not in spec_observations.get("required", [])
