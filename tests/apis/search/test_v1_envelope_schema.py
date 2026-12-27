"""Legacy HTTP assertions retained for rollback."""

import jsonschema
import pytest

import tests.apis.search.test_envelope_schema as shared
from dfo_apis.search.models.response import Resolution
from dfo_apis.search.models.terms.grammar import Slot
from search.engine.assemble import build_unsupported_part
from search.engine.envelope import make_diagnostics, make_query_echo
from search.engine.spec_build import build_unsupported_definition
from tests.apis.search.support._base_identity import GDP_SHAPE, make_identity, subject_entity
from tests.apis.search.support._binders import REMITTANCES_CANDIDATES, KeyedBindReplyLLM
from tests.apis.search.test_envelope_schema import (
    _client,
    _iter_descriptions,
    _resolve_raw_text,
)

pytestmark = shared.pytestmark
response_schema = shared.response_schema
resolution_schema = shared.resolution_schema


def test_definite_response_with_facet_options_validates_against_schema(response_schema):
    # Spec.resolved.facet_options only populates under include_option_coverage
    # See FacetOptions' docstring for this option's contract.
    # The default [] alone does not exercise the item schema.
    resp = _client().post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "raw_text",
                "query": "life expectancy in Kenya",
            },
            "response_options": {"include_option_coverage": True},
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "definite"
    facet_options = body["parts"][0]["spec"]["resolved"]["facet_options"]
    assert facet_options
    jsonschema.validate(instance=body, schema=response_schema)


def test_unsupported_response_validates_against_schema(response_schema, monkeypatch):
    """The route has no raw-text trigger for `unsupported`, so the test stubs resolution and checks its wire schema."""

    async def _fake_resolve_async(
        request,
        *,
        identity_version,
        graph=None,
        resolver=None,
        admission=None,
        llm=None,
        sdmx=None,
        materialise_graph=None,
        materialise_sdmx=None,
        rate_cache=None,
        population_memo=None,
        place_options_pool=None,
        shared_skills_index=None,
        response_cache=None,
        withdrawn_datasets=None,
        part_memo=None,
        generation=None,
        budget=None,
        record=None,
        definition_rows=None,
    ):
        echo = make_query_echo("price of X in PPP terms", extract_skipped=True)
        diag = make_diagnostics("test-build", [], {}, 0)
        shape = {"kind": "statvar_schema", "population_type": "sh1"}
        definition = build_unsupported_definition(
            shape, [], identity_version=identity_version, entities=None, requested_window=None
        )
        part = build_unsupported_part(
            "unit_request_unsupported",
            "/identity/facets/unit",
            "a PPP-terms unit request is not expressible at this schema version",
            definition,
            variable_text="price of X in PPP terms",
            warnings=[],
        )
        return Resolution(query_echo=echo, diagnostics=diag, parts=[part])

    monkeypatch.setattr("search.engine.v1.routes.resolve_async", _fake_resolve_async)
    client = _client()
    resp = client.post(
        "/api/search/resolve",
        json={"input": {"kind": "raw_text", "query": "price of X in PPP terms"}},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "unsupported"
    jsonschema.validate(instance=body, schema=response_schema)


def test_resubmit_door_response_validates_against_schema(response_schema):
    client = _client(walk=True)
    entities = [subject_entity("country/IND")]
    resp = client.post(
        "/api/search/resolve",
        json={
            "input": {
                "kind": "dataset_resubmit",
                "entries": [
                    {
                        "entry_kind": "identity",
                        "variable_text": "a resubmitted identity",
                        "identity": make_identity(
                            GDP_SHAPE,
                            [
                                Slot.model_validate(
                                    {
                                        "key": {
                                            "axis": "how",
                                            "property": {
                                                "ref": "activitySource",
                                                "label": "activity source",
                                            },
                                            "label": "activity source",
                                        },
                                        "binding": {"kind": "unbound"},
                                    }
                                )
                            ],
                            entities=entities,
                        ).model_dump(mode="json"),
                    }
                ],
            }
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "definite"
    jsonschema.validate(instance=body, schema=response_schema)


def test_no_served_schema_description_mentions_a_parenthesis():
    """Served schema descriptions must not claim the composer mints parentheses."""
    resp = _client().get("/api/search/json-schema")
    assert resp.status_code == 200
    document = resp.json()

    for description in _iter_descriptions(document):
        assert "parenthes" not in description.lower()


def test_candidates_response_validates_against_schema(response_schema):
    # The hand-built REMITTANCES_CANDIDATES bind reply, since the sampled one answers definite.
    client = _client(llm=KeyedBindReplyLLM(REMITTANCES_CANDIDATES))
    body = _resolve_raw_text(client, "remittances as percentage of GDP in Nigeria")
    assert body["status"] == "candidates"
    jsonschema.validate(instance=body, schema=response_schema)


def test_definite_response_validates_against_schema(response_schema):
    body = _resolve_raw_text(_client(), "fertility rate in Kenya")
    assert body["status"] == "definite"
    jsonschema.validate(instance=body, schema=response_schema)


def test_no_data_response_validates_against_schema(response_schema):
    body = _resolve_raw_text(_client(), "   ")
    assert body["status"] == "no_data"
    jsonschema.validate(instance=body, schema=response_schema)


def test_response_schema_requires_computed_status(response_schema, resolution_schema):
    body = _resolve_raw_text(_client(), "fertility rate in Kenya")
    assert "status" in resolution_schema["required"]
    body_without_status = {key: value for key, value in body.items() if key != "status"}

    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(instance=body_without_status, schema=response_schema)
