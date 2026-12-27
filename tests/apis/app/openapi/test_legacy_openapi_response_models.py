"""Conformance of the rollback wire contract."""

from __future__ import annotations

from typing import Any

import pytest

from tests.apis.app.openapi.test_openapi_response_models import app as app
from tests.apis.app.openapi.test_openapi_response_models import schema as schema
from tests.apis.app.openapi.test_openapi_response_models import surfaces as surfaces


def test_search_resolve_response_marks_status_and_every_part_status_as_required(
    schema: dict[str, Any],
):
    components = schema["components"]["schemas"]
    op = schema["paths"]["/api/search/resolve"]["post"]
    union = op["responses"]["200"]["content"]["application/json"]["schema"]
    assert union["discriminator"]["propertyName"] == "kind"
    ref = union["discriminator"]["mapping"]["resolution"]
    resolve_response = components[ref.rsplit("/", 1)[-1]]
    assert "status" in resolve_response["required"]

    part_union = resolve_response["properties"]["parts"]["items"]
    part_names = {branch["$ref"].rsplit("/", 1)[-1] for branch in part_union["oneOf"]}
    assert part_names, "expected at least one part variant"
    for part_name in part_names:
        assert "status" in components[part_name]["required"], part_name


@pytest.mark.parametrize("kind", ["resolution", "catalogue", "declined"])
def test_every_search_resolve_response_kind_requires_its_discriminator(
    schema: dict[str, Any], kind: str
):
    """Every resolve response carries `kind`, so each kind's served schema lists it as
    required while its constructor keeps the default. No other defaulted field joins it."""
    components = schema["components"]["schemas"]
    op = schema["paths"]["/api/search/resolve"]["post"]
    union = op["responses"]["200"]["content"]["application/json"]["schema"]
    ref = union["discriminator"]["mapping"][kind]
    required = components[ref.rsplit("/", 1)[-1]]["required"]
    assert "kind" in required
    assert "schema_version" not in required


def test_search_headline_requires_its_recent_years(schema: dict[str, Any]):
    components = schema["components"]["schemas"]
    headline = components["Headline"]
    assert "recent_years" in headline["required"]
    assert headline["properties"]["recent_years"]["items"]["$ref"].endswith("/HeadlineYear")
    assert set(components["HeadlineYear"]["required"]) == {
        "year",
        "observations",
        "series",
        "role_counts",
    }


@pytest.mark.parametrize("envelope", ["Manifest", "OptionsEnvelope"])
def test_a_trace_types_the_party_totals_left_out_and_keeps_other_keys_open(
    schema: dict[str, Any], envelope: str
):
    components = schema["components"]["schemas"]
    trace = components[components[envelope]["properties"]["trace"]["$ref"].rsplit("/", 1)[-1]]
    assert trace["additionalProperties"] is True
    assert "required" not in trace
    entry_ref = trace["properties"]["party_totals_left_out"]["items"]["$ref"]
    entry = components[entry_ref.rsplit("/", 1)[-1]]
    assert entry["additionalProperties"] is False
    assert set(entry["required"]) == {"role", "entities"}
    assert set(entry["properties"]) == {"role", "provenance", "entities", "kept_in"}
    kept = components[entry["properties"]["kept_in"]["items"]["$ref"].rsplit("/", 1)[-1]]
    assert kept["additionalProperties"] is False
    assert set(kept["required"]) == set(kept["properties"]) == {"series", "time_periods"}


def test_a_derived_manifest_root_alone_names_the_party_totals_its_read_left_out(
    schema: dict[str, Any],
):
    components = schema["components"]["schemas"]
    root = components["DerivedManifestRoot"]
    assert set(root["required"]) == {"spec_id", "content_version", "rendering"}
    items = next(
        branch["items"]
        for branch in root["properties"]["party_totals_left_out"]["anyOf"]
        if branch.get("type") == "array"
    )
    trace = components[components["Manifest"]["properties"]["trace"]["$ref"].rsplit("/", 1)[-1]]
    assert items == trace["properties"]["party_totals_left_out"]["items"]
