"""Labels the release's code indexes override: a measure partition, a `StatVar` family, an index
family, and a node's display label."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import cast

from dfo_data_tools.indexes.code_index.model.composites import composite_ref, without_composite
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    MeasureIndex,
    MeasureValueRow,
    PartitionLabelMatch,
    StatVarRow,
    label_for_pairs,
)
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    MemberQuery,
    elected_pins,
    five_tuple_rows,
)
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, RoleWording

PRICE_BASIS_AXIS = "measurementQualifier"
"""Unit conversion reads this axis as the price basis it converts from."""

PRICES_BY_QUALIFIER: Mapping[str, PricesKind] = MappingProxyType(
    {"Nominal": "current", "RealValue": "constant"}
)
"""Other values on the axis, such as `Adjusted`, are no price basis."""


_ADJECTIVAL_PROPERTIES = (
    "gender",
    "age",
    "race",
    "maritalStatus",
    "nativity",
    "residenceType",
    "veteranStatus",
    "armedForcesStatus",
    "employment",
    "educationalAttainment",
    "povertyStatus",
    "healthInsurance",
    "disabilityStatus",
)
_PLACE_CATEGORY_PROPERTIES = (
    "placeOfBirth",
    "placeOfResidenceClassification",
    "placeOfWork",
    "placeCategory",
    "locationType",
    "jurisdiction",
    "computerUsageLocation",
    "internetUsageLocation",
)

HOW_CONNECTIVES: Mapping[str, str] = MappingProxyType(
    {
        **dict.fromkeys(_ADJECTIVAL_PROPERTIES, ""),
        **dict.fromkeys(_PLACE_CATEGORY_PROPERTIES, " of "),
        "crsPurpose": " for ",
        "crsTypeOfFinance": " as ",
        "crsCooperationModality": " through ",
    }
)
"""The connective before a how value by constraint property, with its spaces. Demographic values
modify the noun directly. Search's heading and the description composer share it.
"""

DEFAULT_HOW_CONNECTIVE = " for "

ROLE_CLASS_PROPERTIES: Mapping[str, RoleAxis] = MappingProxyType({"idsCreditorType": "origin"})
"""Properties whose values name a class of one flow role's entities."""


def how_connective(prop_dcid: str | None, wording: RoleWording) -> str:
    if prop_dcid is None:
        return DEFAULT_HOW_CONNECTIVE
    if (axis := ROLE_CLASS_PROPERTIES.get(prop_dcid)) is not None:
        return f" {wording.noun(axis).preposition} "
    return HOW_CONNECTIVES.get(prop_dcid, DEFAULT_HOW_CONNECTIVE)


def role_class_text(label: str, prop_dcid: str | None, wording: RoleWording) -> str:
    """The label then the role's plural noun unless the label ends in "s". A test pins the ten IDS
    creditor-type labels.
    """
    axis = ROLE_CLASS_PROPERTIES.get(prop_dcid) if prop_dcid is not None else None
    if axis is None or label.endswith("s"):
        return label
    return f"{label} {wording.noun(axis).plural}"


HOW_PHRASE_LEADS_WITH_PREPOSITION = frozenset(
    {
        "with",
        "without",
        "in",
        "on",
        "at",
        "by",
        "for",
        "from",
        "of",
        "to",
        "under",
        "over",
        "among",
        "per",
    }
)
"""A value phrase opening with one of these needs no connective of its own."""


def connective_for_phrase(prop_dcid: str | None, phrase: str, wording: RoleWording) -> str:
    first_word = phrase.split(" ", 1)[0].lower()
    if first_word in HOW_PHRASE_LEADS_WITH_PREPOSITION:
        return " "
    return how_connective(prop_dcid, wording) or DEFAULT_HOW_CONNECTIVE


def how_value_text(
    dcid: str, label: str, *, prop: str | None, property_label: str | None, index: CodeIndex
) -> str:
    row = index.code_by_dcid(dcid)
    if row is not None and row.short_name and row.code_system == prop:
        return row.short_name
    return without_property_suffix(label, property_label)


def without_property_suffix(label: str, property_label: str | None) -> str:
    """Drops the bracketed property name the graph adds: "bilateral (IDS creditor type)"."""
    if not property_label:
        return label
    suffix = f" ({property_label})"
    return label[: -len(suffix)] if label.lower().endswith(suffix.lower()) else label


def is_price_basis(axis: str, value: str | None) -> bool:
    return axis == PRICE_BASIS_AXIS and value in PRICES_BY_QUALIFIER


_SHAPE_AXIS_FIELDS = {
    "populationType": "population_type",
    "measuredProperty": "measured_property",
    "measurementQualifier": "measurement_qualifier",
}


def normalize_label(dcid: str, raw_label: str, *, index: CodeIndex) -> str:
    """Graph labels have a code-system suffix, so every surface that shows a node label passes it
    through here.
    """
    row = index.code_by_dcid(dcid)
    return row.label if row is not None else raw_label


def compose_measure_label(match: PartitionLabelMatch, values: Sequence[MeasureValueRow]) -> str:
    """`match.label` with each uncovered `(axis, value)` appended, which keeps partition labels
    distinct. A price basis is skipped, since the unit phrase states it. A value absent from
    `values` is an index inconsistency and raises `KeyError`.
    """
    uncovered = [dcid for axis, dcid in match.uncovered if not is_price_basis(axis, dcid)]
    if not uncovered:
        return match.label
    by_dcid = {value.dcid: value for value in values}
    qualifiers = ", ".join(by_dcid[dcid].label for dcid in uncovered)
    return f"{match.label} ({qualifiers})"


def variable_measure_label(
    row: StatVarRow, *, index: CodeIndex, measure_index: MeasureIndex
) -> str | None:
    pairs = [
        (
            axis.axis,
            getattr(row, _SHAPE_AXIS_FIELDS[axis.axis])
            if axis.kind == "shape"
            else row.constraint_properties.get(axis.axis),
        )
        for axis in measure_index.axes
    ]
    held = rows_held_codes(index, [row.constraint_properties])
    match = label_for_pairs(pairs, measure_index.partition_labels, held_codes=held)
    return None if match is None else compose_measure_label(match, measure_index.values)


def family_label(
    identity: Mapping[str, object], *, index: CodeIndex, measure_index: MeasureIndex
) -> str | None:
    """Names an identity's family: measure partition label, then bound slot labels in slot order.

    Axis slots, values the partition label names, dataset-pinned, unbound and unindexed slots add
    nothing. A composite is named by its declaration: after the measure label when stacked, and in
    its place when spliced, since its measure changes between periods. A stacked composite of one
    component names its cut by `measure_noun`. Returns `None` when neither part has a label.
    """
    shape = cast("Mapping[str, object]", identity.get("shape", {}))
    bound = identity_bound_refs(identity)

    measure_axes = {axis.axis for axis in measure_index.axes}
    pairs = [
        (
            axis.axis,
            cast("str | None", shape.get(_SHAPE_AXIS_FIELDS[axis.axis]))
            if axis.kind == "shape"
            else _sole_ref(bound.get(axis.axis, ())),
        )
        for axis in measure_index.axes
    ]
    codes = held_codes(
        index, {prop: refs for prop, refs in bound.items() if prop not in measure_axes and refs}
    )
    query = MemberQuery(without_composite(identity)).family_query(index)
    match = label_for_pairs(pairs, measure_index.partition_labels, held_codes=codes)
    if match is not None:
        match = bound_code_label(
            match, bound, index=index, members=_partition_members(index, query, pairs)
        )
    parts = [compose_measure_label(match, measure_index.values)] if match is not None else []
    ref = composite_ref(identity)
    composite = index.composite(ref) if ref is not None else None
    if composite is not None:
        if composite.kind == "spliced":
            parts = [composite.label]
        elif len(composite.components) > 1:
            parts = [*parts, composite.label]
        else:
            lead = parts or [composite.label]
            parts = [f"{label} {composite.measure_noun}" for label in lead]

    pinned = elected_pins(index, query)
    named = frozenset(match.named_values) if match is not None else frozenset()
    for prop, refs in bound.items():
        if prop in measure_axes or prop in pinned or {(prop, ref) for ref in refs} <= named:
            continue
        slot_labels = tuple(
            row.label for ref in refs if (row := index.code_by_dcid(ref)) is not None
        )
        if slot_labels:
            parts.append("/".join(slot_labels))
    return ", ".join(parts) if parts else None


def index_family_label(
    family: IndexFamily,
    *,
    index: CodeIndex,
    measure_index: MeasureIndex,
    denominator_noun: str | None,
    population_type_label: str,
) -> str:
    """Names a family by what every row shares and its serving dataset, so the label is the same
    whichever member recall ranks first.
    """
    shared = _shared_constraints(family)
    five_tuple = family.five_tuple
    pairs = [
        (
            axis.axis,
            cast("str | None", getattr(five_tuple, _SHAPE_AXIS_FIELDS[axis.axis]))
            if axis.kind == "shape"
            else shared.get(axis.axis),
        )
        for axis in measure_index.axes
    ]
    match = label_for_pairs(
        pairs,
        measure_index.partition_labels,
        held_codes=held_codes(
            index, {prop: family.values[prop] for prop in family.common_properties}
        ),
    )
    measure = (
        f"{population_type_label} {_lead_lower(compose_measure_label(match, measure_index.values))}"
        if match is not None
        else population_type_label
    )
    if five_tuple.measurement_denominator is not None and denominator_noun is not None:
        measure = f"{measure} as a share of {denominator_noun}"

    measure_axes = {axis.axis for axis in measure_index.axes}
    named = frozenset(match.named_values) if match is not None else frozenset()
    parts = [measure]
    for prop, value in shared.items():
        if prop in measure_axes or (prop, value) in named:
            continue
        if (row := index.code_by_dcid(value)) is not None:
            parts.append(row.label)
    if family.datasets and (dataset := index.datasets.get(family.datasets[0])) is not None:
        parts.append(dataset.label)
    label = ", ".join(parts)
    return label[:1].upper() + label[1:]


def held_codes(
    index: CodeIndex, values: Mapping[str, Collection[str]]
) -> frozenset[tuple[str, str]]:
    """Per property, the codes every value is or sits below, so adaptation-only and mitigation-only
    together give `ClimateChangePolicyObjective` alone.
    """
    held: set[tuple[str, str]] = set()
    for prop, refs in values.items():
        # Thousands of rows repeat a few codes, so each chain is read once.
        chains = [frozenset(_code_chain(index, ref)) for ref in set(refs)]
        if chains:
            held.update((prop, code) for code in frozenset.intersection(*chains))
    return frozenset(held)


def rows_held_codes(
    index: CodeIndex, rows: Sequence[Mapping[str, str]]
) -> frozenset[tuple[str, str]]:
    if not rows:
        return frozenset()
    shared = set(rows[0]).intersection(*rows[1:])
    return held_codes(index, {prop: [row[prop] for row in rows] for prop in shared})


def _code_chain(index: CodeIndex, dcid: str) -> list[str]:
    """The index refuses a parent cycle when it loads."""
    chain: list[str] = []
    row = index.code_by_dcid(dcid)
    while row is not None:
        chain.append(row.dcid)
        row = index.code_by_dcid(row.parent) if row.parent is not None else None
    return chain


def _lead_lower(text: str) -> str:
    return text[:1].lower() + text[1:] if text[1:2].islower() else text


def _shared_constraints(family: IndexFamily) -> dict[str, str]:
    return {
        prop: family.values[prop][0]
        for prop in sorted(family.common_properties)
        if len(family.values[prop]) == 1
    }


def bound_code_label(
    match: PartitionLabelMatch,
    bound: Mapping[str, Sequence[str]],
    *,
    index: CodeIndex,
    members: Collection[str] | None = None,
) -> PartitionLabelMatch:
    """`match` renamed by a bound code that names the measure, such as IATI's "expenditure" on the
    shared disbursement partition. Where `members` is given, one must have the code or a code
    under it, so a sibling partition keeps its label. Unchanged when no such code with a short
    name is bound.
    """
    for prop, refs in bound.items():
        declaration = index.declarations.get(prop)
        if declaration is None or not declaration.bound_code_names_measure or len(refs) != 1:
            continue
        (code,) = refs
        row = index.code_by_dcid(code)
        if row is None or not row.short_name:
            continue
        if members is not None:
            under = frozenset(index.descendants(code))
            if not any(
                (member := index.statvar_by_dcid(dcid)) is not None
                and member.constraint_properties.get(prop) in under
                for dcid in members
            ):
                continue
        return replace(
            match,
            label=row.short_name,
            named_values=((prop, code),),
            definition=row.definition or match.definition,
        )
    return match


def _partition_members(
    index: CodeIndex, query: FamilyQuery, pairs: Sequence[tuple[str, str | None]]
) -> tuple[str, ...]:
    """Must match the members Search passes, so both name a measure by a code only where the
    partition has it.
    """
    shape_fields = frozenset(_SHAPE_AXIS_FIELDS)
    axis_values = {
        axis: value for axis, value in pairs if value is not None and axis not in shape_fields
    }
    return tuple(
        row.dcid
        for row in five_tuple_rows(index, query.five_tuple)
        if all(row.constraint_properties.get(axis) == value for axis, value in axis_values.items())
    )


def identity_bound_refs(identity: Mapping[str, object]) -> dict[str, tuple[str, ...]]:
    slots = cast("Sequence[Mapping[str, object]]", identity.get("slots", ()))
    return {cast(str, slot["property"]): _bound_refs(slot) for slot in slots}


def _bound_refs(slot: Mapping[str, object]) -> tuple[str, ...]:
    binding = cast("Mapping[str, object]", slot.get("binding", {}))
    state = binding.get("state")
    if state in ("value", "exact"):
        return (cast(str, binding["ref"]),)
    if state == "set":
        return tuple(cast("Sequence[str]", binding["refs"]))
    return ()


def _sole_ref(refs: tuple[str, ...]) -> str | None:
    return refs[0] if len(refs) == 1 else None
