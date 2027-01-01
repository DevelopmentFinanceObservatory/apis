"""No shared schema exists to `$ref`, so every copy of a `$defs` name across the component schemas
must describe the same shape.
"""

from __future__ import annotations

import json

from dfo_descriptions import steps_schema

from dfo_spec_kit_components import bundle_dir

_BUNDLE = bundle_dir()
_COMPONENT_SCHEMA_DIR = _BUNDLE / "schemas" / "component"


def _component_defs() -> dict[str, dict[str, dict]]:
    by_name: dict[str, dict[str, dict]] = {}
    for entry in sorted(_COMPONENT_SCHEMA_DIR.glob("*.schema.json")):
        schema = json.loads(entry.read_text(encoding="utf-8"))
        component = entry.name.removesuffix(".schema.json")
        for def_name, definition in schema.get("$defs", {}).items():
            by_name.setdefault(def_name, {})[component] = definition
    return by_name


def test_shared_defs_names_exist() -> None:
    shared = {
        name: by_comp for name, by_comp in _component_defs().items() if len(by_comp) > 1
    }
    assert shared, "expected at least one $defs name shared across component schemas"


def test_shared_defs_are_identical_across_component_schemas() -> None:
    mismatches = []
    for def_name, by_component in _component_defs().items():
        if len(by_component) < 2:
            continue
        components = sorted(by_component)
        reference = by_component[components[0]]
        mismatches.extend(
            (def_name, components[0], component)
            for component in components[1:]
            if by_component[component] != reference
        )
    assert not mismatches, (
        f"$defs drifted between component schemas (name, one component, the diverging "
        f"component): {mismatches}"
    )


_UNIT_BEARING = ("bar_chart", "line_chart", "stat_card", "table")
_COMPOSED_UNIT_DEFS = ("composed_unit", "unit_part", "counted_stat_var")


def test_every_unit_bearing_schema_declares_the_composed_unit_defs() -> None:
    """The identity check compares only existing copies, so a dropped one would pass it."""
    defs = _component_defs()
    for def_name in _COMPOSED_UNIT_DEFS:
        assert sorted(defs[def_name]) == list(_UNIT_BEARING), def_name


def test_the_unit_slot_admits_the_same_forms_in_every_unit_bearing_schema() -> None:
    """`stat_card` states its unit slot inline, which the `$defs` comparison never sees."""
    slots = {}
    for component in _UNIT_BEARING:
        path = _COMPONENT_SCHEMA_DIR / f"{component}.schema.json"
        schema = json.loads(path.read_text(encoding="utf-8"))
        slot = schema["$defs"].get("unit") or schema["properties"]["unit"]
        slots[component] = slot["oneOf"]
    reference = slots["line_chart"]
    assert {"$ref": "#/$defs/composed_unit"} in reference
    assert all(forms == reference for forms in slots.values()), slots


_SOURCE_BEARING = ("bar_chart", "line_chart", "source_card", "table")


def test_every_source_bearing_schema_declares_the_source_ref_def() -> None:
    """Member schemas reference nothing outside themselves, so each must keep its copy."""
    assert sorted(_component_defs()["source_ref"]) == list(_SOURCE_BEARING)


def test_the_source_ref_def_admits_a_description_source_ref() -> None:
    """The step schema types a description's source `ref` as `text`."""
    source_ref = _component_defs()["source_ref"]["line_chart"]
    text = steps_schema()["$defs"]["text"]
    assert {key: source_ref[key] for key in text} == text
