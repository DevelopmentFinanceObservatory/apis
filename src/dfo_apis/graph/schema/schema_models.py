"""Wire models for the deployment's schema: the document, the terms, how datasets use the model, the
check and the search.

Every list is sorted. A `SchemaNode` field named after a Data Commons property has that property's
values. A `label` is `display_name` of the node's names, so every route names a node the same way.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
)

from dfo_apis.graph.wire.routing import DCID_MAX_LENGTH
from dfo_data_tools.indexes.origin_catalogue.tables.origins import OriginId
from dfo_data_tools.platform.wire.response_model import ResponseModel, is_none

CHECK_MAX_ROWS = 2_000

CHECK_MAX_CONSTRAINT_PROPERTIES = 16
"""More than twice what any StatVar of the served code index has."""

CHECK_MAX_OBSERVATION_PROPERTIES = 4

CHECK_MAX_ROW_NAMED_IDS = 5 + 2 * CHECK_MAX_CONSTRAINT_PROPERTIES + CHECK_MAX_OBSERVATION_PROPERTIES
"""Every id one row can name: its shape fields, its constraint properties with their values, and its
observation properties."""

CHECK_MAX_READ_IDS = 200
"""The most ids one check reads from the graph. It is above `CHECK_MAX_ROW_NAMED_IDS`, so the first
row always fits. The worst check is estimated at 13 s on dev, under half of
`GRAPH_SCHEMA_CHECK_TIMEOUT_SECONDS`."""

CHECK_MAX_FINDINGS = 2_000
"""The check stops before the row that would pass it. One row yields at most 79."""

CHECK_MAX_BODY_BYTES = 4_000_000
"""The check stops before the row that would pass it. One row's findings encode to at most 2.2 MB.
"""

type DeclaredBy = OriginId


class SchemaInstances(ResponseModel):
    """The nodes typed by a Class or by any of its subclasses."""

    refs: list[str] = Field(description="the dcids of the instances listed, sorted")
    complete: bool = Field(
        description="true when `refs` is every instance the graph holds: the class and each of "
        "its subclasses were listed from the graph and each listing read all of them; false "
        "when it holds some of them"
    )


class SchemaNodeReference(ResponseModel):
    """A value that names a node of the graph, by its dcid."""

    model_config = ConfigDict(extra="forbid", strict=True)

    ref: str = Field(description="the node's dcid")


class SchemaLiteral(ResponseModel):
    """A literal value as the graph holds it, a string even where it reads as a number, date or
    boolean."""

    model_config = ConfigDict(extra="forbid", strict=True)

    value: str


class SchemaNode(ResponseModel):
    """One node of the schema document."""

    ref: str = Field(description="the node's dcid")
    label: str | None = Field(description="the node's name; null when the graph gives none")
    description: str | None = Field(
        description="the node's prose in the graph; null when it has none"
    )
    types: list[str] = Field(description="the node's typeOf values")
    alternate_name: list[str]
    sub_class_of: list[str]
    sub_property_of: list[str]
    specialization_of: list[str]
    domain_includes: list[str]
    range_includes: list[str]
    classification_code: list[str]
    other_properties: dict[str, list[SchemaNodeReference | SchemaLiteral]] = Field(
        description="every other outgoing property the graph holds on the node, by property "
        "dcid, sorted; the named members are a closed set, and a property promoted to one "
        "leaves this map. Each value has exactly one member, {ref: string} for a node or "
        "{value: string} for a literal, never parsed to a number or boolean, sorted by its "
        "text. A literal longer than 2,000 characters is left out, and a property keeps its "
        "first 100 values. {} when the node holds none"
    )
    provenances: list[str] = Field(
        description="the Provenances declaring the node's typeOf arcs, verbatim, empty when "
        "declared_by is null"
    )
    declared_by: DeclaredBy | None = Field(
        description="the origin declaring the node: dfo when any of its provenances is DFO's, "
        "base when every one is base Data Commons', un_system otherwise; null when the graph "
        "names no declaring Provenance for the node: it has no typeOf arc, or none of its "
        "typeOf targets carries one"
    )
    instances: SchemaInstances | None = Field(
        description="the nodes typed by the Class or any of its subclasses, on a DFO Class that "
        "descends from Enumeration or that a DFO property ranges on, a DFO subclass of one, or "
        "a base enumeration; null on every other node and on a Class whose list holds no node "
        "and is not complete"
    )


class SchemaDocument(ResponseModel):
    """The deployment's model as one document."""

    generation: str | None = Field(
        description="the graph generation the document was built from; null when unknown"
    )
    nodes: list[SchemaNode]


class SchemaTerm(ResponseModel):
    """One Class or Property on the graph."""

    ref: str = Field(description="the term's dcid")
    label: str | None = Field(description="the term's name; null when the graph gives none")
    types: list[Literal["Class", "Property"]] = Field(
        description="whether the term is typed Class, Property or both"
    )
    provenances: list[str] = Field(
        description="the Provenances declaring the term's typeOf arc, verbatim, empty when "
        "declared_by is null"
    )
    declared_by: DeclaredBy | None = Field(
        description="the origin declaring the term, by the node's rule in the DFO "
        "graph's list and always un_system in the UN System's; null when the graph names no declaring "
        "Provenance for the term: its listing entries carry none"
    )


class SchemaTerms(ResponseModel):
    """Every Class and Property one graph lists by `typeOf`. `GET /internal/graph/schema/terms`
    lists the DFO graph's, base Data Commons terms included and the UN origin's left out.
    `GET /internal/graph/schema/terms/un_system` lists those the UN System Data Commons declares."""

    generation: str | None = Field(
        description="the graph generation the list was built from; null when unknown"
    )
    terms: list[SchemaTerm]


class SchemaPattern(ResponseModel):
    """One distinct way a Provenance's StatVars use the model."""

    population_type: str | None
    measured_property: str
    stat_type: str | None
    measurement_qualifier: str | None
    measurement_denominator: str | None
    measurement_denominator_unresolved: bool | None = Field(
        default=None,
        exclude_if=is_none,
        description="on `/schema/usage/base` and `/schema/usage/un_system`: true when the StatVars' "
        "measurementDenominator arc names no value or only ProvisionalNode targets, which "
        "keeps their pattern apart from one with no denominator; absent on `/schema/usage`, "
        "whose StatVars all carry resolved denominators",
    )
    constraint_properties: list[str] = Field(
        description="the names of the constraint properties the StatVars declare, sorted; on "
        "`/schema/usage/base` and `/schema/usage/un_system` a declared property with no value arc is listed here "
        "and adds nothing to `constraint_values`"
    )
    observation_properties: list[str] = Field(
        description="the observation properties the StatVars declare, sorted"
    )
    stat_var_count: int = Field(description="how many of the Provenance's StatVars follow it")
    examples: list[str] = Field(
        description="the first three of those StatVars' dcids in sorted order"
    )


class SchemaValueCount(ResponseModel):
    """One value a constraint property takes, and how many StatVars take it."""

    value: str
    stat_var_count: int


class SchemaConstraintValues(ResponseModel):
    """The values one constraint property takes over a Provenance's StatVars."""

    property: str
    values: list[SchemaValueCount] = Field(description="sorted by value")


class SchemaFacets(ResponseModel):
    """The facet facts of a Provenance's coverage series, each list sorted and distinct."""

    units: list[str]
    scaling_factors: list[str]
    measurement_methods: list[str]
    observation_periods: list[str] = Field(description="ISO 8601 durations, such as `P1Y`")
    currencies: list[str] = Field(description="ISO 4217 codes of the currency units")


class ProvenanceUsage(ResponseModel):
    """How one Provenance's StatVars use the model."""

    ref: str = Field(description="the Provenance's dcid")
    label: str | None = Field(
        description="the Provenance's name: its graph node's on `/schema/usage`, the origin "
        "catalogue's on `/schema/usage/base` and `/schema/usage/un_system`; null when it has none"
    )
    description: str | None = Field(
        description="the Provenance's description: its graph node's on `/schema/usage`, its "
        "source's in the origin catalogue on `/schema/usage/base` and `/schema/usage/un_system`; null when it has "
        "none, "
        "as for every UN System Provenance"
    )
    stat_var_count: int
    patterns: list[SchemaPattern] = Field(
        description="sorted by StatVar count descending, then by the pattern's fields"
    )
    constraint_values: list[SchemaConstraintValues] = Field(
        description="one entry per constraint property the StatVars set, sorted by property"
    )
    facets: SchemaFacets = Field(
        description="facts of the coverage facets; empty lists when coverage holds none, as "
        "for every Provenance on `/schema/usage/base` and `/schema/usage/un_system`"
    )


class UsageTerm(ResponseModel):
    """One node a usage document's patterns or constraint values name, with the label
    `/node/{dcid}` gives it and the types the StatVars' arcs to it carry."""

    ref: str = Field(description="the node's dcid")
    label: str | None = Field(
        description="the node's display name, as `/node/{dcid}` gives it; null when it has "
        "none, and when its only name equals its dcid"
    )
    types: list[str] = Field(
        description="the node's types on the arcs naming it, sorted; empty when they give none"
    )


class DatasetUsage(ResponseModel):
    """How each Provenance a usage route serves uses the model: those of the code index on
    `/schema/usage`, the base or UN System ones of the origin catalogue on
    `/schema/usage/base` and `/schema/usage/un_system`."""

    provenances: list[ProvenanceUsage] = Field(description="sorted by ref")
    terms: list[UsageTerm] | None = Field(
        default=None,
        exclude_if=is_none,
        description="on `/schema/usage/base` and `/schema/usage/un_system`: every node the patterns and "
        "constraint values name, sorted by ref; absent on `/schema/usage`",
    )


CONSTRAINT_NUMBER_BOUND = 2**53
"""Every integer up to it is exact as a JSON number."""


def _refuse_integer(value: object) -> object:
    """Keep an integer out of the float branch, which would round one past the bound into it."""
    if isinstance(value, int) and not isinstance(value, bool):
        raise ValueError(f"an integer is within plus or minus {CONSTRAINT_NUMBER_BOUND}")
    return value


type ConstraintValue = (
    Annotated[str, StringConstraints(max_length=DCID_MAX_LENGTH)]
    | Annotated[int, Field(ge=-CONSTRAINT_NUMBER_BOUND, le=CONSTRAINT_NUMBER_BOUND)]
    | Annotated[
        float,
        BeforeValidator(_refuse_integer),
        Field(allow_inf_nan=False, ge=-CONSTRAINT_NUMBER_BOUND, le=CONSTRAINT_NUMBER_BOUND),
    ]
    | bool
    | None
)
"""A node's dcid. The model takes a literal or null too, so that the check can report it."""

FindingCode = Literal[
    "node_not_held",
    "not_a_node",
    "node_provisional",
    "node_untyped",
    "origin_not_served",
    "value_missing",
    "not_a_property",
    "not_a_class",
    "value_outside_range",
    "range_not_judged",
    "property_outside_domain",
    "definition_differs",
]
"""What a finding says about its cell, by the rules in `schema_check`. Those not plain from the
name:

- `origin_not_served`: a UN id on a deployment without the UN origin, so no read can decide it.
- `range_not_judged`: no known type of the value is in range, but a type or a range class is
  unresolved, UN or too wide to list. `value_outside_range` is certain.
- `definition_differs`: the code index serves the dcid with another value, given in `served`.
"""

ShapeField = Literal[
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
]

FindingField = Literal["dcid", ShapeField, "constraint_properties", "observation_properties"]

type _Text = Annotated[str, StringConstraints(max_length=DCID_MAX_LENGTH)]


def _blank_is_absent(value: str | None) -> str | None:
    return value or None


type _OptionalText = Annotated[_Text | None, AfterValidator(_blank_is_absent)]


def _blank_value_is_absent(values: dict[str, ConstraintValue]) -> dict[str, ConstraintValue]:
    return {prop: None if value == "" else value for prop, value in values.items()}


def _drop_blank(values: list[str]) -> list[str]:
    return [value for value in values if value]


class SchemaCheckRow(BaseModel):
    """A candidate StatisticalVariable definition. Each string is at most 512 characters, and
    an empty string counts as absent."""

    model_config = ConfigDict(extra="forbid", title="GraphSchemaCheckRow")

    dcid: _OptionalText = Field(
        default=None,
        description="the StatVar's dcid; when the code index serves it, the row is compared",
    )
    population_type: _OptionalText = None
    measured_property: _OptionalText = Field(
        default=None, description="absent or empty gets a `value_missing` finding"
    )
    stat_type: _OptionalText = None
    measurement_qualifier: _OptionalText = None
    measurement_denominator: _OptionalText = None
    constraint_properties: Annotated[
        dict[_Text, ConstraintValue], AfterValidator(_blank_value_is_absent)
    ] = Field(
        default_factory=dict,
        max_length=CHECK_MAX_CONSTRAINT_PROPERTIES,
        description="each constraint property and its value node; an empty value counts as null",
    )
    observation_properties: Annotated[list[_Text], AfterValidator(_drop_blank)] = Field(
        default_factory=list, max_length=CHECK_MAX_OBSERVATION_PROPERTIES
    )


class SchemaFinding(ResponseModel):
    """One fault in one checked row."""

    row: int = Field(description="the row's index in the request's `rows`")
    field: FindingField = Field(description="the row member the finding is about")
    property: str | None = Field(
        description="the constraint or observation property the finding is about; null for the "
        "other members"
    )
    subject: Literal["property", "value"] = Field(
        description="`property` when the finding judges a constraint or observation property "
        "itself, `value` otherwise"
    )
    value: ConstraintValue | list[str] = Field(
        description="what the row sent in the judged cell: the property's dcid when `subject` is "
        "`property`, a list for `observation_properties` on `definition_differs`, null where the "
        "row sent none"
    )
    served: ConstraintValue | list[str] = Field(
        description="for `definition_differs`, the value the code index serves (a sorted list "
        "for `observation_properties`, null where it serves none); null for every other code"
    )
    code: FindingCode
    severity: Literal["error", "warning"]


class SchemaCheckRequest(BaseModel):
    """`rows`: 1 to `CHECK_MAX_ROWS` candidate StatVar definitions, checked in order from the
    first."""

    model_config = ConfigDict(extra="forbid", title="GraphSchemaCheckRequest")

    rows: list[SchemaCheckRow] = Field(min_length=1, max_length=CHECK_MAX_ROWS)


class SchemaCheckResponse(ResponseModel):
    """The findings over the rows one check took, from the first."""

    generation: str | None = Field(
        description="the graph generation the rows were checked against; null when unknown"
    )
    rows_checked: int = Field(
        description="how many rows were checked, counted from the first row of the request; at "
        "least 1. A caller resumes at this index when it is less than the rows sent"
    )
    findings: list[SchemaFinding] = Field(
        description="one finding per fault in the rows checked, in row order; empty when none of "
        "them has a fault"
    )


SEARCH_QUERY_MAX_LENGTH = 256

type SearchVia = Literal["dcid", "name", "indicator"]

type SearchSource = Literal["dcid", "names", "dfo", "base", "un_system", "labels"]


class SchemaSearchHit(ResponseModel):
    """One node a search found."""

    ref: str = Field(description="the node's dcid")
    label: str | None = Field(
        description="the node's name; null when the graph gives none, or for an indicator hit "
        "when the label read failed (labels in unavailable)"
    )
    types: list[str] = Field(
        description="the node's typeOf values, sorted; when the label read failed, none for a "
        "name hit and StatisticalVariable for an indicator hit the resolver typed so"
    )
    declared_by: DeclaredBy | None = Field(
        description="the origin declaring the node, by the schema node's rule; null when the "
        "graph names no declaring Provenance for it or the label read failed"
    )
    via: SearchVia = Field(
        description="dcid when the query is the node's whole dcid, name when the entity "
        "resolver named it, indicator when an indicator resolve returned it"
    )
    score: float | None = Field(
        description="the indicator resolver's score for an indicator hit, at least 0.30; null "
        "for a dcid or name hit"
    )


class SchemaSearch(ResponseModel):
    """The nodes a search box query reaches in the graph."""

    query: str = Field(description="the query, stripped of surrounding whitespace")
    hits: list[SchemaSearchHit] = Field(
        description="the dcid hit first, then the entity resolver's, then the indicator "
        "resolves' merged by descending score, ties in source order (dfo, base, un_system), "
        "each ref once; empty when nothing matched"
    )
    unavailable: list[SearchSource] = Field(
        description="the parts that failed or ran out of time: a leg, so its hits are missing, "
        "or labels, so some hits lack their label, types and declared_by"
    )
