"""Loads the versioned presentation catalogue from `dfo_spec_kit_components`.

Schemas, intents, fixtures, and the digest manifest ship as package data. The envelope
references the description and step schemas of `dfo_descriptions` by `$id`. Those load from
that package, and the manifest's `referenced_schemas` digests pin their bytes. `CatalogueRelease` lives here because `dfo_data_tools.assembler.core.ports` imports it for the
`ReleaseRegistry` protocol's return type.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from dfo_data_tools.assembler.catalogue.constraints import CONSTRAINT_REGISTRY, ConstraintSpec
from dfo_data_tools.assembler.catalogue.limits import COMPONENT_SERIES_LIMIT

_MEMBERS = ("line_chart", "stat_card", "bar_chart", "table", "note_narration", "source_card")
_DESCRIPTION_SCHEMA_FILES = ("description.schema.json", "steps.schema.json")
"""The `dfo_descriptions` schemas the envelope's `description` and `source_ref` reference."""
_NON_CLEARABLE_FIELDS = frozenset({"type", "frame_ref", "select"})
"""Tolerant schemas keep `type`, `frame_ref`, and `select` non-null.

`type` and `frame_ref` are create-only. A revise may omit or replace `select`."""


@dataclass(frozen=True)
class CatalogueRelease:
    """Immutable, digest-verified release. Its fields define the `ReleaseRegistry` contract.

    `referenced_schemas` has the schemas of other kit packages the envelope references by
    `$id`, keyed by `$id`."""

    catalog_version: str
    schema_version: int
    envelope_schema: Mapping[str, object]
    component_schemas: Mapping[str, Mapping[str, object]]
    intent_schemas: Mapping[str, Mapping[str, object]]
    intent_schemas_tolerant: Mapping[str, Mapping[str, object]]
    minimal_intents: Mapping[str, Mapping[str, object]]
    grammar_members: tuple[str, ...]
    encoding_classes: Mapping[str, str]
    constraints: tuple[ConstraintSpec, ...]
    formatter_profile: Mapping[str, object]
    retry_modes: Mapping[str, str]
    referenced_schemas: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    line_chart_max_series: int = field(init=False)
    """Series a `line_chart` draws, the `maxItems` of its tolerant select schema's one array
    (`intent_schemas_tolerant`). Derived on construction, as `write_schemas` is, so a
    release with no `line_chart` schema in `intent_schemas` or `intent_schemas_tolerant`, or
    one naming no single cap, fails (`CatalogueShapeError`)."""
    table_max_rows: int = field(init=False)
    """Rows a `table` lists, the `maxItems` of its component schema's `rows`. Derived on
    construction from `component_schemas`, so the write path's row cap and the minted
    envelope's schema hold one value."""
    max_points_per_series: int = field(init=False)
    """Periods one series spans, the `maxItems` of the `points` of a `line_chart` and a
    `bar_chart` series in their component schemas. Derived on construction; a release whose
    two schemas name different caps fails (`CatalogueShapeError`)."""
    chart_max_series: int = field(init=False)
    """Series a `line_chart` or `bar_chart` component can hold, the `maxItems` of its
    component schema's `series`. Derived on construction; a release whose two schemas name
    different caps, or a cap below `dfo_data_tools.assembler.catalogue.limits.COMPONENT_SERIES_LIMIT`'s, fails
    (`CatalogueShapeError`), so every series the assembler accepts fits the envelope."""
    write_schemas: Mapping[str, Mapping[str, object]] = field(init=False)
    """`intent_schemas` as a write validates against them: `line_chart`'s without its select
    array's `maxItems` (`without_select_list_cap`), the series cap a write checks only where
    it applies. Derived from `intent_schemas` on construction, so `dataclasses.replace`
    derives it again."""
    write_schemas_tolerant: Mapping[str, Mapping[str, object]] = field(init=False)
    """`intent_schemas_tolerant` as a write validates against them, as `write_schemas`."""

    def __post_init__(self) -> None:
        if (
            "line_chart" not in self.intent_schemas
            or "line_chart" not in self.intent_schemas_tolerant
        ):
            msg = "the catalogue release holds no line_chart intent schema"
            raise CatalogueShapeError(msg)
        object.__setattr__(
            self,
            "line_chart_max_series",
            line_chart_max_series(tolerant=self.intent_schemas_tolerant["line_chart"]),
        )
        object.__setattr__(
            self,
            "table_max_rows",
            _component_max_items(self.component_schemas, "table", ("properties", "rows")),
        )
        object.__setattr__(
            self,
            "max_points_per_series",
            _chart_max_items(self.component_schemas, "points", series_defs=True),
        )
        object.__setattr__(
            self,
            "chart_max_series",
            _chart_max_items(self.component_schemas, "series", series_defs=False),
        )
        if self.chart_max_series < COMPONENT_SERIES_LIMIT.cap:
            msg = (
                f"the chart component schemas hold {self.chart_max_series} series, below the "
                f"{COMPONENT_SERIES_LIMIT.cap} the assembler accepts"
            )
            raise CatalogueShapeError(msg)
        object.__setattr__(self, "write_schemas", _write_schemas(self.intent_schemas))
        object.__setattr__(
            self, "write_schemas_tolerant", _write_schemas(self.intent_schemas_tolerant)
        )


class CatalogueIntegrityError(Exception):
    """A bundle artefact's or referenced schema's digest differs from its `manifest.json` entry.
    `path` is the artefact's path in the bundle, or the referenced schema's `$id`."""

    def __init__(self, *, path: str, expected: str, actual: str) -> None:
        self.path = path
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"catalogue artifact {path!r} digest mismatch: manifest says {expected!r}, "
            f"bytes on disk hash to {actual!r}"
        )


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def _digest(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def _verify_digests(
    *, directory: Path, manifest: Mapping[str, object], referenced: Mapping[str, bytes]
) -> None:
    """Checks each bundle artefact's bytes, then each schema the envelope references by `$id`
    (`referenced`, the installed bytes by `$id`), against the manifest's digests. A schema the
    manifest identifies that is not installed, or one installed that it does not name, refuses too."""
    artifacts = cast("Mapping[str, str]", manifest["artifacts"])
    for relative_path, expected in artifacts.items():
        actual = _digest((directory / relative_path).read_bytes())
        if actual != expected:
            raise CatalogueIntegrityError(path=relative_path, expected=expected, actual=actual)
    digests = cast("Mapping[str, str]", manifest["referenced_schemas"])
    for schema_id in sorted(digests.keys() | referenced.keys()):
        expected = digests.get(schema_id, "absent")
        actual = _digest(referenced[schema_id]) if schema_id in referenced else "absent"
        if actual != expected:
            raise CatalogueIntegrityError(path=schema_id, expected=expected, actual=actual)


def _default_catalogue_dir() -> Path:
    """Returns the installed bundle path, resolved lazily so the package imports without it."""
    from importlib import resources

    return cast("Path", resources.files("dfo_spec_kit_components") / "catalogue")


def _installed_description_schemas() -> dict[str, bytes]:
    """The bytes of the installed `dfo_descriptions` description and step schemas, by `$id`."""
    from importlib import resources

    directory = resources.files("dfo_descriptions") / "schemas"
    contents = [(directory / name).read_bytes() for name in _DESCRIPTION_SCHEMA_FILES]
    return {cast("str", json.loads(content)["$id"]): content for content in contents}


def _grammar_member_names(*, grammar: Mapping[str, object]) -> tuple[str, ...]:
    """Returns component names from the grammar's top-level `oneOf` refs."""
    one_of = cast("Sequence[Mapping[str, object]]", grammar["oneOf"])
    return tuple(cast("str", entry["$ref"]).rsplit("/", 1)[-1] for entry in one_of)


def _member_strict_schema(*, grammar: Mapping[str, object], member: str) -> dict[str, object]:
    """Extracts a member's grammar branch with the full `$defs` map so shared refs resolve."""
    defs = cast("Mapping[str, object]", grammar["$defs"])
    branch = cast("Mapping[str, object]", defs[member])
    return {
        "$schema": grammar.get("$schema", "https://json-schema.org/draft/2020-12/schema"),
        "$id": f"{grammar['$id']}/{member}",
        **branch,
        "$defs": defs,
    }


def _derive_tolerant_schema(*, strict: Mapping[str, object]) -> dict[str, object]:
    """Derives the pre-merge schema: fields are optional, and all but
    `_NON_CLEARABLE_FIELDS` admit `null` for RFC 7386 clears."""
    properties = cast("Mapping[str, object]", strict["properties"])
    tolerant_properties = {
        name: (schema if name in _NON_CLEARABLE_FIELDS else {"anyOf": [schema, {"type": "null"}]})
        for name, schema in properties.items()
    }
    return {**strict, "properties": tolerant_properties, "required": []}


class CatalogueShapeError(Exception):
    """A schema in the bundle lacks a value the assembler reads from it."""


def _select_value_branches(schema: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    """The `anyOf` branches a select value of a member's intent schema may take. A tolerant
    schema has `select` as the strict one does (`_NON_CLEARABLE_FIELDS`)."""
    properties = cast("Mapping[str, Mapping[str, object]]", schema.get("properties", {}))
    select = properties.get("select", {})
    values = cast("Mapping[str, object]", select.get("additionalProperties", {}))
    return cast("Sequence[Mapping[str, object]]", values.get("anyOf", ()))


def line_chart_max_series(*, tolerant: Mapping[str, object]) -> int:
    """The `maxItems` of the array a `line_chart` select may bind one dimension to."""
    caps = [
        branch["maxItems"]
        for branch in _select_value_branches(tolerant)
        if branch.get("type") == "array"
        and isinstance(branch.get("maxItems"), int)
        and not isinstance(branch.get("maxItems"), bool)
    ]
    if len(caps) != 1:
        msg = "the line_chart select schema names no single array maxItems"
        raise CatalogueShapeError(msg)
    return cast(int, caps[0])


def _component_max_items(
    component_schemas: Mapping[str, Mapping[str, object]], member: str, path: Sequence[str]
) -> int:
    """The `maxItems` at `path` in `member`'s component schema."""
    node: object = component_schemas.get(member, {})
    for key in path:
        node = node.get(key, {}) if isinstance(node, Mapping) else {}
    cap = node.get("maxItems") if isinstance(node, Mapping) else None
    if not isinstance(cap, int) or isinstance(cap, bool):
        msg = f"the {member} component schema names no maxItems at {'/'.join(path)}"
        raise CatalogueShapeError(msg)
    return cap


_CHART_SERIES_DEFS = {"line_chart": "series", "bar_chart": "bar_series"}
"""The `$defs` entry of each chart component schema that defines one series."""


def _chart_max_items(
    component_schemas: Mapping[str, Mapping[str, object]], field_name: str, *, series_defs: bool
) -> int:
    """The one `maxItems` the `line_chart` and `bar_chart` component schemas share for
    `field_name`, a property of the component itself or, with `series_defs`, of one observation group."""
    caps = {
        _component_max_items(
            component_schemas,
            member,
            ("$defs", series, "properties", field_name)
            if series_defs
            else ("properties", field_name),
        )
        for member, series in _CHART_SERIES_DEFS.items()
    }
    if len(caps) != 1:
        msg = f"the line_chart and bar_chart component schemas name different {field_name} caps"
        raise CatalogueShapeError(msg)
    return caps.pop()


def without_select_list_cap(schema: Mapping[str, object]) -> dict[str, object]:
    """`schema`, a `line_chart` intent schema, without the `maxItems` of its select array.

    The array's `maxItems` is the line chart's observation group cap
    (`CatalogueRelease.line_chart_max_series`), which a write applies to a select only where it
    creates a line chart or changes its select, so the assembler validates against this form
    and checks the cap itself. Every other rule of the schema is kept."""
    properties = cast("Mapping[str, Mapping[str, object]]", schema["properties"])
    select = properties["select"]
    values = cast("Mapping[str, object]", select["additionalProperties"])
    branches = [
        {key: value for key, value in branch.items() if key != "maxItems"}
        if branch.get("type") == "array"
        else branch
        for branch in _select_value_branches(schema)
    ]
    return {
        **schema,
        "properties": {
            **properties,
            "select": {**select, "additionalProperties": {**values, "anyOf": branches}},
        },
    }


def _write_schemas(
    schemas: Mapping[str, Mapping[str, object]],
) -> Mapping[str, Mapping[str, object]]:
    """`schemas` with `line_chart`'s select list cap dropped (`without_select_list_cap`)."""
    return {
        member: without_select_list_cap(schema) if member == "line_chart" else schema
        for member, schema in schemas.items()
    }


def load_release(*, catalogue_dir: Path | None = None) -> CatalogueRelease:
    """Loads and digest-verifies a catalogue bundle, and the schemas it references, into
    `CatalogueRelease`.

    Loads once during surface or door construction. Imports stay side-effect-free."""
    directory = catalogue_dir or _default_catalogue_dir()
    manifest = _load_json(directory / "manifest.json")
    referenced = _installed_description_schemas()
    _verify_digests(directory=directory, manifest=manifest, referenced=referenced)

    envelope_schema = _load_json(directory / "schemas" / "envelope.schema.json")
    component_schemas = {
        member: _load_json(directory / "schemas" / "component" / f"{member}.schema.json")
        for member in _MEMBERS
    }
    grammar = _load_json(directory / "schemas" / "intent.v0.json")
    grammar_members = _grammar_member_names(grammar=grammar)
    intent_schemas = {
        member: _member_strict_schema(grammar=grammar, member=member) for member in _MEMBERS
    }
    intent_schemas_tolerant = {
        member: _derive_tolerant_schema(strict=schema) for member, schema in intent_schemas.items()
    }
    minimal_intents = {
        member: _load_json(directory / "intents" / f"{member}.minimal.json") for member in _MEMBERS
    }

    return CatalogueRelease(
        catalog_version=cast("str", manifest["catalog_version"]),
        schema_version=cast("int", manifest["schema_version"]),
        envelope_schema=envelope_schema,
        component_schemas=component_schemas,
        intent_schemas=intent_schemas,
        intent_schemas_tolerant=intent_schemas_tolerant,
        minimal_intents=minimal_intents,
        grammar_members=grammar_members,
        encoding_classes=cast("Mapping[str, str]", manifest["encoding_classes"]),
        constraints=CONSTRAINT_REGISTRY,
        formatter_profile=cast("Mapping[str, object]", manifest["formatter_profile"]),
        retry_modes=cast("Mapping[str, str]", manifest["retry_modes"]),
        referenced_schemas={
            schema_id: json.loads(content) for schema_id, content in referenced.items()
        },
    )


class BakedReleaseRegistry:
    """JSON-backed `ReleaseRegistry` implementation.

    It satisfies the protocol structurally to avoid an import cycle, and
    loads and verifies its release at construction."""

    def __init__(self, *, catalogue_dir: Path | None = None) -> None:
        self._release = load_release(catalogue_dir=catalogue_dir)

    def pinned(self) -> CatalogueRelease:
        return self._release
