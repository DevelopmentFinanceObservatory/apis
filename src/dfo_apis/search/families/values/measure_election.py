from __future__ import annotations

import weakref
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple, cast

from dfo_apis.search.families.identity_edit import population_refusal
from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.families.shape import ShapeDraft, identity_shape_for
from dfo_apis.search.families.values.measure_families import (
    MEASURE_AXIS_DRAFT_FIELDS,
    MEASURE_AXIS_ELECTED_SHAPE_FIELDS,
    MeasureFamilyElection,
    MeasurePartition,
    OpenAxisFact,
    as_member_five_tuple,
    elect_default_partition,
    family_memo_lock,
    label_for_partition,
    measure_family_partitions,
    open_constraint_axes,
    query_bound_values,
    resolved_family,
    served_cache,
    shape_datasets,
    shape_family,
    shape_five_tuple,
    shape_slot_properties,
    sibling_partitions,
    synthetic_shape_for_identity,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.spec.spec_id import mint_identity
from dfo_apis.search.models.terms.grammar import Expansion, GraphRef
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityShapeDenominatorRef,
    IdentityShapeDenominatorUnresolved,
    IdentityShapeSchema,
)
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.specs.runtime import (
    family_datasets,
    import_search_query,
    member_query,
)
from dfo_data_tools.indexes.code_index.model.composites import PopulationUnavailable, table_identity
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import (
    DatasetDeclaration,
    MeasureAxis,
    MeasurePartitionLabel,
    PartitionLabelMatch,
)
from dfo_data_tools.indexes.code_index.views.labels import PRICE_BASIS_AXIS, is_price_basis
from dfo_data_tools.indexes.code_index.views.members import (
    DatasetFamily,
    DatasetScope,
    FamilyQuery,
    MemberQuery,
    ProvenanceScope,
    SourceNotInFamily,
    antichain_minimal_rows,
    canonical_identity,
    eligible_among,
    eligible_datasets,
    family_among,
    five_tuple_rows,
    index_decides,
    index_family,
    is_opt_in,
)
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding
from dfo_data_tools.indexes.statvar_members.types import FiveTuple as MemberFiveTuple
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, axis_for_role
from dfo_data_tools.platform.wire.named import cut, named_capped

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.code_index.model.types import StatVarRow


def identity_names_measure_family(identity: BaseIdentity, axes: Sequence[MeasureAxis]) -> bool:
    """Whether the identity's shape and measure bindings select a family. False when the index does
    not decide membership. Other slots are ignored, so their mismatch reports as no data later.
    """
    if not index_decides_membership(identity):
        return False
    axis_names = {axis.axis for axis in axes}
    query = identity_query(identity)
    measure_query = replace(
        query,
        slots={
            prop: binding if prop in axis_names else ("unbound",)
            for prop, binding in query.slots.items()
        },
    )
    election = elect_measure_family(
        synthetic_shape_for_identity(cast(IdentityShapeSchema, identity.shape)),
        get_index(),
        axes,
        measure_query,
    )
    return election is not None


def served_open_axes(
    bindings: Sequence[SlotBindingDraft],
    served: Sequence[str],
    member_facts: Mapping[str, MemberFacts],
    *,
    value_labels: Mapping[str, str],
) -> tuple[OpenAxisFact, ...]:
    """Read here by first answers, resubmits and suggestions, so they state the same facts."""
    return open_constraint_axes(
        bound_values_from_bindings(bindings),
        {dcid: member_facts[dcid] for dcid in served},
        value_labels=value_labels,
    )


def elect_measure_family(
    shape: ShapeDraft,
    index: CodeIndex,
    axes: Sequence[MeasureAxis],
    query: FamilyQuery,
) -> MeasureFamilyElection | None:
    """Elect a populated partition consistent with the shape and the query's bounds, or `None`.

    Siblings come from the full family, so a partition the bounds exclude can still be offered.
    """
    partitions = measure_family_partitions(shape, index, axes, query)
    if not partitions:
        return None
    bound_values = query_bound_values(query)

    def _consistent(partition: MeasurePartition) -> bool:
        values = dict(partition.values)
        for axis in axes:
            if axis.kind == "shape" and values.get(axis.axis) != getattr(
                shape, MEASURE_AXIS_DRAFT_FIELDS[axis.axis]
            ):
                return False
        return all(
            values.get(axis.axis) in bound_values[axis.axis]
            for axis in axes
            if axis.axis in bound_values
        )

    consistent = tuple(partition for partition in partitions if _consistent(partition))
    if not consistent:
        return None

    election = elect_default_partition(consistent, axes)
    assert election is not None  # `consistent` is non-empty here
    elected = election.elected
    siblings = sibling_partitions(elected, partitions, axes)

    elected_values = dict(elected.values)
    open_constraint_axes = tuple(
        axis for axis in axes if axis.kind == "constraint" and axis.axis not in bound_values
    )
    forced = tuple(
        (axis.axis, value)
        for axis in open_constraint_axes
        if (value := elected_values.get(axis.axis)) is not None
    )
    dropped = tuple(
        axis.axis for axis in open_constraint_axes if elected_values.get(axis.axis) is None
    )
    return MeasureFamilyElection(elected=elected, siblings=siblings, forced=forced, dropped=dropped)


@dataclass(frozen=True, slots=True)
class SiblingIdentity:
    """`label` is `None` when no authored label covers the partition, and such a sibling is never
    published.
    """

    spec_id: str
    identity: BaseIdentity
    label: PartitionLabelMatch | None


def family_asserted_measure_axes(
    axes: Sequence[MeasureAxis], partition: MeasurePartition
) -> frozenset[str]:
    """Constraint axes this partition's members assert. Axes only siblings assert are left off,
    since no `StatVar` of this partition could confirm such a slot.
    """
    return frozenset(
        axis.axis
        for axis in axes
        if axis.kind == "constraint" and dict(partition.values).get(axis.axis) is not None
    )


def mint_sibling_identity(
    elected: BaseIdentity,
    partition: MeasurePartition,
    axes: Sequence[MeasureAxis],
    labels: Sequence[MeasurePartitionLabel],
    *,
    shape: ShapeDraft | None = None,
) -> SiblingIdentity:
    """Mint a sibling partition's identity by editing the elected one, without inventing labels.

    Entities, window and facets are kept byte-identical, open roles are dropped, and measure slots
    are rebuilt from `partition` alone. A slot key set may differ, and it is part of `spec_id`. With
    `shape`, the identity is what a question electing that shape would mint.

    Raises `ValueError` for a pinned shape, which has no sibling.
    """
    elected_shape = elected.shape
    if not isinstance(elected_shape, IdentityShapeSchema):
        raise ValueError(f"cannot mint a sibling identity from a {elected_shape.kind!r}-kind shape")

    partition_values = dict(partition.values)

    def carried(axis_name: str, elected_value: str | None) -> str | None:
        return partition_values.get(axis_name, elected_value)

    denominator = elected_shape.measurement_denominator
    meas_denom_unresolved = isinstance(denominator, IdentityShapeDenominatorUnresolved)
    meas_denom_dcid = (
        denominator.ref if isinstance(denominator, IdentityShapeDenominatorRef) else None
    )

    # A declared shape axis missing from the table raises `KeyError` instead of being dropped.
    carried_shape_values = {
        axis.axis: carried(
            axis.axis, getattr(elected_shape, MEASURE_AXIS_ELECTED_SHAPE_FIELDS[axis.axis])
        )
        for axis in axes
        if axis.kind == "shape"
    }

    sibling_shape = identity_shape_for(
        pop_type_dcid=carried_shape_values.get("populationType", elected_shape.population_type),
        meas_prop_dcid=carried_shape_values.get(
            "measuredProperty", elected_shape.measured_property
        ),
        stat_type_dcid=elected_shape.stat_type,
        meas_qual_dcid=carried_shape_values.get(
            "measurementQualifier", elected_shape.measurement_qualifier
        ),
        meas_denom_dcid=meas_denom_dcid,
        meas_denom_unresolved=meas_denom_unresolved,
    )

    measure_axis_names = {axis.axis for axis in axes}
    base = dict(member_query(elected.model_dump(exclude_none=True)).document)
    base.pop("open_roles", None)
    sibling_slots = [slot for slot in base["slots"] if slot["property"] not in measure_axis_names]
    if shape is not None:
        carried_slots = {slot["property"]: slot for slot in sibling_slots}
        declared = dict.fromkeys(
            key.property_dcid
            for key in shape.slot_keys
            if key.axis in ("what", "how")
            and key.property_dcid is not None
            and key.property_dcid not in measure_axis_names
        )
        sibling_slots = [
            carried_slots.get(prop, {"property": prop, "binding": {"state": "unbound"}})
            for prop in declared
        ]
        facets = {
            key: value for key, value in base.get("facets", {}).items() if key != "provenance"
        }
        if (source := shape_named_source(shape)) is not None:
            facets["provenance"] = {"state": "value", "ref": source}
        base = {key: value for key, value in base.items() if key != "facets"}
        if facets:
            base["facets"] = facets
    asserted_axes = family_asserted_measure_axes(axes, partition)
    for axis in axes:
        if axis.kind != "constraint" or axis.axis not in asserted_axes:
            continue
        binding = {"state": "value", "ref": partition_values[axis.axis]}
        sibling_slots.append({"property": axis.axis, "binding": binding})

    projection = {**base, "shape": sibling_shape, "slots": sibling_slots}
    if elected.identity_version == 2:
        read = family_datasets(elected.model_dump(exclude_none=True))
        projection = import_search_query(projection, near_family=read)
    elif shape is not None:
        projection = dict(canonical_identity(get_index(), projection))
    spec_id, identity = mint_identity(projection)
    return SiblingIdentity(
        spec_id=spec_id, identity=identity, label=label_for_partition(partition, labels)
    )


def price_basis_sibling(elected: MeasurePartition, sibling: MeasurePartition) -> str | None:
    """The price basis `sibling` switches to when they differ on it alone, else `None`."""
    elected_values = dict(elected.values)
    sibling_values = dict(sibling.values)
    if elected_values.keys() != sibling_values.keys():
        return None
    differing = [axis for axis in elected_values if elected_values[axis] != sibling_values[axis]]
    if differing != [PRICE_BASIS_AXIS]:
        return None
    elected_basis, sibling_basis = (
        elected_values[PRICE_BASIS_AXIS],
        sibling_values[PRICE_BASIS_AXIS],
    )
    if is_price_basis(PRICE_BASIS_AXIS, elected_basis) and is_price_basis(
        PRICE_BASIS_AXIS, sibling_basis
    ):
        return sibling_basis
    return None


def measure_without_price_basis(partition: MeasurePartition) -> tuple[tuple[str, str | None], ...]:
    return tuple(
        (axis, None if is_price_basis(axis, value) else value) for axis, value in partition.values
    )


def collapse_bindings(bindings: Sequence[SlotBindingDraft]) -> dict[str, list[str]]:
    """What the bindings ask for, before widening. A later binding on one property silently wins."""
    return {
        b.property_dcid: list(b.value_dcids)
        for b in bindings
        if b.property_dcid and b.kind in ("value", "set") and b.value_dcids
    }


def expand_values(index: CodeIndex, values: list[str]) -> list[str]:
    """`values` plus each one's descendants. A no-op for flat systems and unindexed properties."""
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        for descendant in index.expansion(value):
            if descendant not in seen:
                seen.add(descendant)
                result.append(descendant)
    return result


type ServedSeries = tuple[str, str]
"""Entity dcids are joined by "|"."""


@dataclass(frozen=True, slots=True)
class SeriesRows:
    """Rows one served group writes, one per year with a point.

    `years` is a year mask, `None` for a facet-metadata count. A bulk read elects one facet for all
    members, so several `bulk_facets` make the count an upper bound.
    """

    rows: int
    exact: bool
    years: int | None = None
    bulk_facets: frozenset[str] = frozenset()

    def union(self, other: SeriesRows) -> SeriesRows:
        """Without both masks, take the larger count, exact only if both are exact and equal."""
        exact = self.exact and other.exact
        bulk_facets = self.bulk_facets | other.bulk_facets
        if self.years is not None and other.years is not None:
            years = self.years | other.years
            return SeriesRows(
                rows=years.bit_count(), exact=exact, years=years, bulk_facets=bulk_facets
            )
        return SeriesRows(
            rows=max(self.rows, other.rows),
            exact=exact and self.rows == other.rows,
            bulk_facets=bulk_facets,
        )


type ServedSeriesRows = Mapping[ServedSeries, SeriesRows]


def union_served(left: ServedSeriesRows, right: ServedSeriesRows) -> dict[ServedSeries, SeriesRows]:
    merged = dict(left)
    for key, rows in right.items():
        merged[key] = merged[key].union(rows) if key in merged else rows
    return merged


class ServedRows(NamedTuple):
    rows: int
    exact: bool


def served_rows(served: ServedSeriesRows) -> ServedRows:
    """Exact only if every count is and bulk groups span at most one facet."""
    bulk_facets = frozenset[str]().union(*(s.bulk_facets for s in served.values()))
    return ServedRows(
        rows=sum(s.rows for s in served.values()),
        exact=all(s.exact for s in served.values()) and len(bulk_facets) <= 1,
    )


@dataclass(frozen=True)
class OptionServedFact:
    """Keyed by group, so overlapping options count each once. `undecided` options stay listed and
    uncounted. `elected` is filled only under `latest`.
    """

    property: str
    served: Mapping[str, ServedSeriesRows]
    undecided: frozenset[str] = frozenset()
    elected: Mapping[str, str] = field(default_factory=dict)

    def rows(self, value: str) -> ServedRows:
        return served_rows(self.served.get(value, {}))


def applies_value(requested: str, held: str | None) -> bool:
    """Whether `held` is `requested` or a descendant a binding of it reads. The one rule for every
    value the request names.
    """
    return held is not None and held in get_index().expansion(requested)


def applies_one_of(requested: Iterable[str], held: str | None) -> bool:
    return any(applies_value(value, held) for value in requested)


def members_by_value(
    member_values: Mapping[str, str | None], values: Iterable[str]
) -> dict[str, list[str]]:
    index = get_index()
    admitted: dict[str, list[str]] = {}
    for value in values:
        codes = frozenset(expand_values(index, [value]))
        admitted[value] = [sv for sv, code in member_values.items() if code in codes]
    return admitted


def bound_values_from_bindings(bindings: Sequence[SlotBindingDraft]) -> dict[str, list[str]]:
    """The `{property: [values]}` map both resolve paths and bind repair treat as asked for, widened
    to descendants. It adds no key.
    """
    index = get_index()
    collapsed = collapse_bindings(bindings)
    return {prop: expand_values(index, values) for prop, values in collapsed.items()}


def without_values(
    bindings: Sequence[SlotBindingDraft], properties: Collection[str]
) -> list[SlotBindingDraft]:
    return [
        SlotBindingDraft(axis=b.axis, property_dcid=b.property_dcid, kind="unbound")
        if b.property_dcid in properties
        else b
        for b in bindings
    ]


def slot_expansions(bindings: Sequence[SlotBindingDraft]) -> dict[str, Expansion]:
    """What the descendant walk added beyond what was asked, per property. Empty ones are omitted."""
    index = get_index()
    collapsed = collapse_bindings(bindings)
    expansions: dict[str, Expansion] = {}
    for prop, values in collapsed.items():
        original = set(values)
        added_dcids = [d for d in expand_values(index, values) if d not in original]
        if not added_dcids:
            continue
        expansions[prop] = Expansion(
            added=[
                GraphRef(
                    ref=dcid,
                    label=row.label if (row := index.code_by_dcid(dcid)) else dcid,
                )
                for dcid in added_dcids
            ]
        )
    return expansions


def identity_document(identity: BaseIdentity) -> Mapping[str, object]:
    """A composite reads as the identity its option was set on. Refuses an unavailable population."""
    document = identity.model_dump(mode="json", exclude_none=True)
    try:
        return table_identity(get_index(), member_query(document).document).identity
    except PopulationUnavailable as exc:
        raise population_refusal(exc, pointer="/input/identity") from exc


def identity_query(identity: BaseIdentity) -> FamilyQuery:
    """Read with the Datasets mint's `MemberQuery`."""
    return MemberQuery(identity_document(identity)).family_query(get_index())


class PartNotServed(Exception):
    """No dataset a part may answer its shape from has a row matching its bindings."""


def part_source(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: Callable[[], RoleKeys],
    *,
    scope: ProvenanceScope | None = None,
) -> str | None:
    """The dataset a part's identity names for `shape`, or `None`.

    It names the elected table unless the plain question elects it under both the asked and the
    served role keys, since an identity cannot state an exclusion and every door must elect the same
    table. A shape naming a table, or one the index does not decide, keeps its name.

    Raises `PartNotServed` when another table could serve the part and none of its tables matches
    the bindings.
    """
    index = get_index()
    if not shape_datasets(shape, index):
        return shape.named_dataset
    query = replace(shape_query(shape, bindings, ()), source=None)
    if not index_decides(index, query):
        return shape.named_dataset
    dataset = shape.named_dataset
    own = part_datasets(shape, scope, index)
    selected = eligible_datasets(index, query)
    if (
        (scope is None or scope.named)
        and len(own) <= 1
        and set(selected) <= set(own)
        and (dataset is None or (dataset in own and is_opt_in(index, dataset)))
    ):
        return dataset
    if dataset is not None:
        family = _named_family(index, replace(query, source=dataset))
        if family is None or not family.rows:
            raise PartNotServed
        return dataset
    if len(own) > 1 or len(selected) > 1:
        keys = role_keys()
        query = replace(query, role_keys=keys.bound, open_role_keys=keys.open)
    elected = family_among(index, query, own)
    if elected is None or elected.provenance is None:
        raise PartNotServed
    dataset = elected.provenance
    settled = replace(query, open_role_keys=elected.role_keys - query.role_keys)
    family = _named_family(index, replace(settled, source=dataset))
    if family is None or not family.rows:
        raise PartNotServed
    if all(
        (plain := resolved_family(index, unnamed)) is not None and plain.provenance == dataset
        for unnamed in (query, settled)
    ):
        return None
    return dataset


def _named_family(index: CodeIndex, query: FamilyQuery) -> DatasetFamily | None:
    """`None` where the dataset is outside the family the slot keys select."""
    try:
        return resolved_family(index, query)
    except SourceNotInFamily:
        return None


def shape_named_source(shape: ShapeDraft) -> str | None:
    source = shape.named_dataset
    if source is None or source not in shape_datasets(shape):
        return None
    return source


def source_binding(source: str) -> SlotBindingDraft:
    """A source-axis value binding is the only carrier of a named dataset."""

    return SlotBindingDraft(axis="source", property_dcid=None, kind="value", value_dcids=[source])


def bound_source(bindings: Sequence[SlotBindingDraft]) -> str | None:
    """`None` for a set, unbound or repeated source binding."""
    sources = [
        binding.value_dcids[0]
        for binding in bindings
        if binding.axis == "source" and binding.kind == "value" and len(binding.value_dcids) == 1
    ]
    return sources[0] if len(sources) == 1 else None


def shape_query(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: Collection[str],
    *,
    open_role_keys: Collection[str] = (),
) -> FamilyQuery:
    """The `FamilyQuery` of `shape` under `bindings`, before an identity exists.

    Pass the role keys the minted identity will have, since they elect the dataset: requested axes
    before election, served axes after. A query built after election matches the identity's
    `identity_query`, except that under a source mention the identity names the serving dataset.
    """
    slots: dict[str, SlotBinding] = {
        slot.property_dcid: ("unbound",)
        for slot in shape.slot_keys
        if slot.property_dcid is not None and slot.axis in ("what", "how")
    }
    for prop, values in bound_values_from_bindings(bindings).items():
        slots[prop] = ("value", values[0]) if len(values) == 1 else ("set", tuple(values))
    return FamilyQuery(
        five_tuple=as_member_five_tuple(shape_five_tuple(shape)),
        slots=slots,
        source=bound_source(bindings),
        role_keys=frozenset(role_keys),
        open_role_keys=frozenset(open_role_keys),
    )


@dataclass(frozen=True)
class RoleKeys:
    bound: frozenset[str] = frozenset()
    """Keys as `entities` keys them."""
    open: frozenset[str] = frozenset()
    """Flow axes, as `open_roles` names them."""


def entity_role_keys(
    entities: Mapping[str, Sequence[str]], *, open_axes: Collection[RoleAxis]
) -> RoleKeys:
    """The role keys an identity binds `entities` under and the axes it leaves open.

    Pass requested axes before election and served axes after.
    """
    bound = frozenset(axis_for_role(role) or role for role, dcids in entities.items() if dcids)
    return RoleKeys(bound=bound, open=frozenset(open_axes) - bound)


def index_decides_membership(identity: BaseIdentity) -> bool:
    """The Datasets mint's test. A pinned identity reads no index row."""
    if identity.shape.kind == "stat_var":
        return False
    return index_decides(get_index(), identity_query(identity))


def identity_family(identity: BaseIdentity) -> DatasetFamily | None:
    if not isinstance(identity.shape, IdentityShapeSchema):
        return None
    query = identity_query(identity)
    try:
        return resolved_family(get_index(), query)
    except SourceNotInFamily:
        return None


def index_served_rows(family: DatasetFamily) -> tuple[StatVarRow, ...] | None:
    """Antichain-minimal rows, `None` for no row or a tied election, which the mint refuses."""
    return family_served(family)[0]


def family_served(family: DatasetFamily) -> tuple[tuple[StatVarRow, ...] | None, bool]:
    """Computed once per family object."""
    key = id(family)
    with family_memo_lock:
        found = served_cache.get(key)
    if found is not None:
        return found
    rows = None if family.tied else antichain_minimal_rows(get_index(), family.rows) or None
    if rows is not None and len(rows) == len(family.rows):
        # A family kept whole keeps its tuple.
        rows = family.rows
    about = any("observationAbout" in (row.observation_properties or ()) for row in rows or ())
    served = (rows, about)
    with family_memo_lock:
        if key not in served_cache:
            served_cache[key] = served
            weakref.finalize(family, served_cache.pop, key, None)
    return served


def refuse_source_outside_family(identity: BaseIdentity, *, pointer: str) -> None:
    """Refuse `facet_not_available` when the named dataset does not publish the five-tuple and
    another does, as the mint does.
    """
    try:
        index_family(get_index(), identity_query(identity))
    except SourceNotInFamily as exc:
        detail = (
            f"the identity binds provenance {cut(exc.source)!r}, which does not publish this "
            f"five-tuple; it is published by {named_capped(exc.candidates)}"
        )
        raise EngineInputError(
            detail,
            code="facet_not_available",
            status=422,
            pointer=pointer,
        ) from exc


def identity_dataset(identity: BaseIdentity) -> str | None:
    family = identity_family(identity)
    return family.provenance if family is not None else None


def identity_variables(identity: BaseIdentity) -> tuple[str, tuple[str, ...]] | None:
    family = identity_family(identity)
    if family is None or family.provenance is None:
        return None
    rows = index_served_rows(family)
    return None if not rows else (family.provenance, tuple(row.dcid for row in rows))


def other_families_properties(shape: ShapeDraft, index: CodeIndex | None = None) -> frozenset[str]:
    """Constraint properties only the five-tuple's other families have."""
    index = index or get_index()
    own = shape_family(shape, index)
    families = index.families_by_five_tuple.get(as_member_five_tuple(shape_five_tuple(shape)), ())
    others = frozenset().union(
        *(family.properties for family in families if own is None or family != own)
    )
    return others - shape_slot_properties(shape) if own is not None else frozenset()


def pair_datasets(
    first: ShapeDraft, second: ShapeDraft, index: CodeIndex | None = None
) -> tuple[str, ...]:
    """The datasets of either shape's family, or none (every row) when either has none."""
    index = index or get_index()
    ours, theirs = shape_datasets(first, index), shape_datasets(second, index)
    if not ours or not theirs:
        return ()
    return tuple(dict.fromkeys((*ours, *theirs)))


def shape_vocabulary(shape: ShapeDraft) -> frozenset[str]:
    """A slot a breakdown decision left out stays in, since a term on it is one left unapplied."""
    return (
        frozenset(slot.property_dcid for slot in shape.slot_keys if slot.property_dcid)
        | shape.omitted_slots
    )


def vocabulary_datasets(
    shapes: Iterable[ShapeDraft], index: CodeIndex | None = None
) -> dict[frozenset[str], tuple[str, ...]]:
    """The datasets each vocabulary's reading binds codes in, none when a shape of it has none."""
    index = index or get_index()
    scopes: dict[frozenset[str], tuple[str, ...]] = {}
    every_row: set[frozenset[str]] = set()
    for shape in shapes:
        vocabulary = shape_vocabulary(shape)
        datasets = shape_datasets(shape, index)
        if not datasets:
            every_row.add(vocabulary)
        scopes[vocabulary] = tuple(dict.fromkeys((*scopes.get(vocabulary, ()), *datasets)))
    return {
        vocabulary: () if vocabulary in every_row else datasets
        for vocabulary, datasets in scopes.items()
    }


def declared_datasets(shape: ShapeDraft, index: CodeIndex) -> list[DatasetDeclaration]:
    if shape.named_dataset is not None:
        provenances: Sequence[str] = (shape.named_dataset,)
    elif shape.datasets is not None:
        provenances = shape.datasets
    else:
        provenances = shape_datasets(shape, index)
    return [index.datasets[dataset] for dataset in provenances if dataset in index.datasets]


def part_datasets(
    shape: ShapeDraft, scope: ProvenanceScope | None, index: CodeIndex | None = None
) -> tuple[str, ...]:
    index = index or get_index()
    return eligible_among(index, _publishing_datasets(shape, index), scope=scope)


def named_scope(dataset: str) -> DatasetScope:
    return DatasetScope(allowed=frozenset({dataset}), named=True)


def shape_listed_rows(shape: ShapeDraft, index: CodeIndex | None = None) -> tuple[StatVarRow, ...]:
    index = index or get_index()
    return index.listed_by_five_tuple.get(as_member_five_tuple(shape_five_tuple(shape)), ())


def listed_axis_values(
    five_tuple: MemberFiveTuple, axes: Sequence[str], index: CodeIndex | None = None
) -> dict[str, list[str]] | None:
    """The values of `axes` across the five-tuple's family, or `None` unless the index lists it
    whole.

    Only a listed row shows it is whole, since the export verifies listed five-tuples alone.
    """
    index = index or get_index()
    listed = index.listed_by_five_tuple.get(five_tuple)
    if not listed:
        return None
    values: dict[str, dict[str, None]] = {axis: {} for axis in axes}
    for row in sorted((*five_tuple_rows(index, five_tuple), *listed), key=lambda row: row.dcid):
        for axis in values.keys() & row.constraint_properties.keys():
            values[axis][row.constraint_properties[axis]] = None
    return {axis: list(found) for axis, found in values.items() if found}


def shape_partly_stated(
    shape: ShapeDraft, index: CodeIndex | None = None
) -> Mapping[str, frozenset[tuple[str, str]]]:
    index = index or get_index()
    return index.partly_stated_on(as_member_five_tuple(shape_five_tuple(shape)))


def shape_part_datasets(shape: ShapeDraft, index: CodeIndex) -> tuple[str, ...]:
    if shape.datasets is not None:
        return shape.datasets
    return _publishing_datasets(shape, index)


def ratio_base_axis(shape: ShapeDraft, index: CodeIndex) -> RoleAxis | None:
    """`None` when the shape divides by nothing or the datasets declare no axis or disagree."""
    if shape.meas_denom_dcid is None and not shape.meas_denom_unresolved:
        return None
    axes = {
        dataset.ratio_base_axis
        for provenance in shape_part_datasets(shape, index)
        if (dataset := index.datasets.get(provenance)) is not None
    }
    return next(iter(axes)) if len(axes) == 1 else None


def _publishing_datasets(shape: ShapeDraft, index: CodeIndex) -> tuple[str, ...]:
    family = shape_family(shape, index)
    if family is not None:
        return family.datasets
    return index.datasets_by_five_tuple.get(as_member_five_tuple(shape_five_tuple(shape)), ())


@dataclass(frozen=True)
class StatedMembers:
    """Digest and count are `None` when Search cannot name every member."""

    served_count: int
    family: MemberFamily | None


type WalkKey = tuple[
    MemberFiveTuple, tuple[tuple[str, SlotBinding], ...], frozenset[str], frozenset[str]
]


def walk_key(query: FamilyQuery) -> WalkKey:
    """Set bindings are keyed sorted and deduplicated, as the identity states them."""
    return (
        query.five_tuple,
        tuple(sorted((prop, walked_binding(binding)) for prop, binding in query.slots.items())),
        query.role_keys,
        query.open_role_keys,
    )


def walked_binding(binding: SlotBinding) -> SlotBinding:
    """A set of one ref reads as a value binding."""
    match binding:
        case ("set", refs):
            ordered = tuple(sorted(set(refs)))
            return ("set", ordered) if len(ordered) > 1 else ("value", ordered[0])
        case _:
            return binding
