"""Pin release loading, strict and tolerant schemas, and the baked registry."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_data_tools.assembler.catalogue import (
    BakedReleaseRegistry,
    CatalogueShapeError,
    _line_chart_max_series,
    load_release,
)
from dfo_data_tools.assembler.catalogue.constraints import CONSTRAINT_REGISTRY
from dfo_data_tools.assembler.catalogue.limits import COMPONENT_SERIES_LIMIT

_MEMBERS = ("line_chart", "bar_chart", "table", "stat_card", "note_narration", "source_card")
_GRAMMAR_MEMBERS = _MEMBERS


def test_load_release_is_not_run_at_import_time():
    """Importing the package does not load catalogue files."""
    import dfo_data_tools.assembler.catalogue  # noqa: F401 -- import alone must not raise or read files


def test_load_release_populates_every_pinned_field(catalogue_dir):
    release = load_release(catalogue_dir=catalogue_dir)
    assert release.catalog_version == "2026.12.5"
    assert release.schema_version == 1
    assert release.envelope_schema["$id"].endswith("envelope.schema.json")
    assert set(release.component_schemas) == set(_MEMBERS)
    assert set(release.intent_schemas) == set(_MEMBERS)
    assert set(release.intent_schemas_tolerant) == set(_MEMBERS)
    assert set(release.minimal_intents) == set(_MEMBERS)
    assert set(release.grammar_members) == set(_GRAMMAR_MEMBERS)
    assert release.encoding_classes == {
        "line_chart": "position",
        "bar_chart": "position",
        "table": "none",
        "stat_card": "none",
        "note_narration": "none",
        "source_card": "none",
    }
    assert release.constraints == CONSTRAINT_REGISTRY
    assert "significant_digits" in release.formatter_profile
    assert release.retry_modes["schema_invalid"] == "correct_and_retry"
    assert release.retry_modes["release_mismatch"] == "retry_after_delay"
    assert release.line_chart_max_series == 8
    assert release.table_max_rows == 2_000
    assert release.max_points_per_series == 500
    assert release.chart_max_series == 50


def _without_array_cap(schema):
    select = schema["properties"]["select"]
    branches = [
        {key: value for key, value in branch.items() if key != "maxItems"}
        for branch in select["additionalProperties"]["anyOf"]
    ]
    return {
        **schema,
        "properties": {
            **schema["properties"],
            "select": {**select, "additionalProperties": {"anyOf": branches}},
        },
    }


def _with_two_array_caps(schema):
    select = schema["properties"]["select"]
    branches = select["additionalProperties"]["anyOf"]
    (array,) = [branch for branch in branches if branch.get("type") == "array"]
    return {
        **schema,
        "properties": {
            **schema["properties"],
            "select": {
                **select,
                "additionalProperties": {"anyOf": [*branches, {**array, "maxItems": 24}]},
            },
        },
    }


@pytest.mark.parametrize(
    "reshape",
    [
        pytest.param(_without_array_cap, id="array-without-maxItems"),
        pytest.param(_with_two_array_caps, id="two-arrays-with-maxItems"),
        pytest.param(
            lambda schema: {**schema, "properties": {"type": schema["properties"]["type"]}},
            id="no-select",
        ),
    ],
)
def test_a_line_chart_select_without_an_array_cap_fails_the_load(release, reshape):
    with pytest.raises(CatalogueShapeError):
        _line_chart_max_series(tolerant=reshape(release.intent_schemas_tolerant["line_chart"]))


@pytest.mark.parametrize("schemas", ["intent_schemas", "intent_schemas_tolerant"])
def test_a_release_without_a_line_chart_schema_fails_to_build(release, schemas):
    held = getattr(release, schemas)
    without = {member: schema for member, schema in held.items() if member != "line_chart"}
    with pytest.raises(CatalogueShapeError):
        dataclasses.replace(release, **{schemas: without})


def _with_bar_points_cap(schemas, cap):
    bar = schemas["bar_chart"]
    series = bar["$defs"]["bar_series"]
    points = {**series["properties"]["points"], "maxItems": cap}
    bar_series = {**series, "properties": {**series["properties"], "points": points}}
    return {**schemas, "bar_chart": {**bar, "$defs": {**bar["$defs"], "bar_series": bar_series}}}


def _with_line_points_cap(schemas, cap):
    line = schemas["line_chart"]
    series = line["$defs"]["series"]
    points = {**series["properties"]["points"], "maxItems": cap}
    line_series = {**series, "properties": {**series["properties"], "points": points}}
    return {**schemas, "line_chart": {**line, "$defs": {**line["$defs"], "series": line_series}}}


def _with_series_cap(schemas, member, cap):
    schema = schemas[member]
    series = {**schema["properties"]["series"], "maxItems": cap}
    return {**schemas, member: {**schema, "properties": {**schema["properties"], "series": series}}}


def _without_table_rows_cap(schemas):
    table = schemas["table"]
    rows = {k: v for k, v in table["properties"]["rows"].items() if k != "maxItems"}
    return {**schemas, "table": {**table, "properties": {**table["properties"], "rows": rows}}}


@pytest.mark.parametrize(
    "reshape",
    [
        pytest.param(
            lambda schemas: _with_bar_points_cap(schemas, 499), id="bar-and-line-points-differ"
        ),
        pytest.param(_without_table_rows_cap, id="table-rows-without-maxItems"),
        pytest.param(
            lambda schemas: _with_bar_points_cap(_with_line_points_cap(schemas, True), True),
            id="points-maxItems-a-bool",
        ),
        pytest.param(
            lambda schemas: _with_series_cap(schemas, "bar_chart", 49),
            id="bar-and-line-series-differ",
        ),
        pytest.param(
            lambda schemas: _with_series_cap(
                _with_series_cap(schemas, "bar_chart", COMPONENT_SERIES_LIMIT.cap - 1),
                "line_chart",
                COMPONENT_SERIES_LIMIT.cap - 1,
            ),
            id="series-below-the-assembler-cap",
        ),
    ],
)
def test_component_schemas_without_one_row_points_or_series_cap_fail_to_build(release, reshape):
    with pytest.raises(CatalogueShapeError):
        dataclasses.replace(release, component_schemas=reshape(release.component_schemas))


def test_tolerant_intent_schemas_declare_no_required_fields(release):
    for member in _MEMBERS:
        assert release.intent_schemas_tolerant[member]["required"] == []


@pytest.mark.parametrize(
    ("member", "required_fields"),
    [
        pytest.param("line_chart", {"type", "frame_ref", "select"}, id="line_chart"),
        pytest.param("bar_chart", {"type", "frame_ref", "select"}, id="bar_chart"),
        pytest.param("table", {"type", "frame_ref", "select"}, id="table"),
        pytest.param("stat_card", {"type", "frame_ref", "select"}, id="stat_card"),
        pytest.param("note_narration", {"type", "text"}, id="note_narration"),
        pytest.param("source_card", {"type", "frame_ref"}, id="source_card"),
    ],
)
def test_strict_intent_schemas_require_their_member_fields(release, member, required_fields):
    assert set(release.intent_schemas[member]["required"]) == required_fields


def test_tolerant_schema_admits_null_for_a_clearable_field(release):
    import jsonschema

    schema = release.intent_schemas_tolerant["line_chart"]
    jsonschema.Draft202012Validator(schema).validate({"window": None})
    jsonschema.Draft202012Validator(schema).validate({"title": None})


def test_tolerant_schema_refuses_null_for_non_clearable_fields(release):
    import jsonschema

    schema = release.intent_schemas_tolerant["line_chart"]
    for field in ("type", "frame_ref", "select"):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(schema).validate({field: None})


def test_baked_release_registry_pinned_matches_load_release(catalogue_dir):
    registry = BakedReleaseRegistry(catalogue_dir=catalogue_dir)
    assert registry.pinned() == load_release(catalogue_dir=catalogue_dir)


def test_default_catalogue_dir_resolves_the_installed_package():
    """Without a directory override, `load_release()` reads the installed package."""
    pytest.importorskip("dfo_spec_kit_components")
    release = load_release()
    assert release.catalog_version
