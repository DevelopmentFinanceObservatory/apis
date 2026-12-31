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
    legacy_member_document,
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
    ProvenanceScope,
    SourceNotInFamily,
    antichain_minimal_rows,
    canonical_identity,
    eligible_among,
    eligible_datasets,
    family_among,
    five_tuple_rows,
    identity_family_query,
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
    """Return whether a described identity's shape and measure bindings select a family.

    A resubmit elects such an identity's statistical variables from the index. Shape axes are fixed by
    the identity.
    constraint axes are fixed only when bound, with their role affecting only
    open-axis preference. Other slots are excluded here,
    so an unrelated bound-value mismatch is reported later as no data, not an
    invalid identity. Return false when the index does not decide the identity's
    membership (`index_decides_membership`, the mint's test), so an IDS identity on a
    five-tuple CRS rows share names no index family, and when no family partition is
    consistent.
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
    """The constraint axes of the members an answer's read serves, `served`, in that order,
    each read from `member_facts` (`open_constraint_axes`): the axes `bindings` leave
    unbound, and those they bind, marked so. A first answer, its resubmit and a nearest-real
    suggestion state the same facts because each reads them here."""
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
    """Elect a populated partition consistent with the shape and `query`'s bounds.

    Candidates must match the shape axes and every bound measure value.
    Elect by declared preference. Return `None` if no candidate is consistent.
    Siblings come from the full family, so a bound-inconsistent partition can
    remain an alternative when it matches the elected partition's basis axes.

    `forced` contains non-`None` values for open constraint axes. `dropped`
    lists open constraint axes with no value on the elected partition. Existing
    bound axes remain unchanged.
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
    """One sibling measure partition's minted identity: its `spec_id`,
    the `BaseIdentity` document that hashes to it, and the authored label
    match for the partition it was minted from (`label_for_partition`). `label` is `None` when no authored label covers the partition --
    an unlabelled sibling is never published, and `None` is how a caller
    knows to drop it rather than compose a substitute.
    """

    spec_id: str
    identity: BaseIdentity
    label: PartitionLabelMatch | None


def family_asserted_measure_axes(
    axes: Sequence[MeasureAxis], partition: MeasurePartition
) -> frozenset[str]:
    """The `kind="constraint"` axes with non-`None` entries in `partition.values`.
    These values come from the members of that partition (`MeasurePartition`).
    `mint_sibling_identity` uses this set to decide which axes belong on
    `partition`'s minted identity at all.

    An axis `partition` itself leaves `None` is omitted here regardless of
    whether some OTHER partition in the same measure family includes a value
    for it: a `financialObligationType` value some `FinancialObligation`
    sibling asserts says nothing about whether a `FinancialFlow` partition's
    members of that partition can assert it too, and they cannot -- the two
    populations are mutually exclusive on that axis by the graph's data
    model, so a slot naming it on the `FinancialFlow` partition would
    describe a spec no `StatVar` in that partition's five-tuple family
    could ever confirm (`region.definition_phases`'s axis-admission
    check refuses exactly such a slot).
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
    """Mint one sibling measure partition's identity by editing the elected
    spec's already-minted `BaseIdentity`, rather than assembling a fresh
    projection from `Slot`/`Entity` objects: a sibling has no grounded
    `GraphRef` to build a `Slot` from, and identity never hashes labels
    anyway, so fabricating one to satisfy a type would be inventing data
    (see `engine.spec_id.mint_identity`'s docstring, the seam this mints
    through).

    `elected`'s entities, requested_window and facets describe a fact the
    sibling agrees with -- being a sibling means sharing every axis but the
    declared measure ones -- so they retain byte-identical, read
    straight off `elected`'s validated document.
    Its open roles are dropped, since they name roles of the elected family that the
    sibling's family need not declare.

    The measure axes do not retain from `elected.slots` unmodified.
    Every slot in `elected.slots` whose property is a declared measure axis
    is dropped, and a fresh slot is added only for a `kind="constraint"`
    axis named in `partition`'s `family_asserted_measure_axes(axes,
    partition)` -- computed here, from `partition` alone, never from a
    sibling's: bound to `partition`'s value on that axis where it has
    one, unbound where it does not. An axis `axes` declares but `partition`
    itself never asserts does not get any slot at all, bound or unbound: no member of
    `partition`'s five-tuple family includes a value for it, so a slot
    naming it would have no support from the sibling's members. The omitted value
    can signify an open axis or an axis of a different `populationType`. Both yield
    the same identity here because `partition.values` cannot distinguish them.

    `partition`'s slot key set can still differ from `elected`'s -- an
    axis `elected` left bound may be open (or absent) on `partition`, or the
    reverse -- and that difference is a fact about the sibling's
    identity, not an inconsistency to smooth over: `spec_id.py`'s
    `_slots_member` hashes every what/how slot including unbound ones, so the
    key set itself is part of `spec_id`.

    Including `elected`'s non-measure slots over byte-identical only covers
    an axis `elected` itself already named a slot for. `partition`'s
    real members can declare a non-measure "how" axis `elected`'s members
    never did at all. That axis is never padded onto the minted sibling
    here. A resubmit's declared slot set is the posted identity's
    slot properties, so a resubmit of this sibling can freely post a wider slot set
    naming such an axis: it is admitted as an edit (an open axis the sibling
    itself left undeclared, now bound), never refused for omitting a slot
    this identity never declared in the first place.

    The `shape` member is rebuilt through `identity_shape_for`, from
    `partition`'s value on each declared `kind="shape"` axis and
    `elected.shape`'s value on the two five-tuple fields no declared
    axis ever names (`stat_type`, `measurement_denominator`). Those two are
    shared across the whole measure family rather than elected per-partition
    (see `_measure_family_free_fields`), so `elected`'s value is the
    sibling's value too.

    The label is `label_for_partition(partition, labels)`, computed once
    here rather than left for the caller to re-derive.

    `shape`, when given, is the sibling's candidate shape, and the identity is the one
    a question electing that shape under `elected`'s bindings mints: its non-measure slots
    are the ones `shape` declares, each including `elected`'s binding where `elected`
    declares the property and unbound where it does not, its source is the dataset `shape`
    names (`shape_named_source`), as `named_source.with_named_source` writes it for an
    elected shape, and the identity takes its canonical form (`canonicalise_identity`), so
    a named dataset's invariants bind. Without `shape` the sibling keeps `elected`'s
    non-measure slots and facets, as applies to a sibling of `elected`'s dataset.

    Raises `ValueError` when `elected.shape` is not the described arm
    (`kind="statvar_schema"`): a pinned shape (`kind="stat_var"`, a single
    `StatVar` dcid with no slots) has no measure family to have a sibling of.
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

    # Read through MEASURE_AXIS_ELECTED_SHAPE_FIELDS for every declared
    # `kind="shape"` axis, the same way `measure_axis_value` and `_family_key`
    # read through their two tables -- an axis the table does not name
    # raises KeyError here too, rather than being silently dropped. An axis
    # `axes` never declares at all keeps `elected_shape`'s value, same as
    # before.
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
    base = dict(legacy_member_document(elected.model_dump(exclude_none=True)))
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
    # asserted_axes names exactly the constraint axes `partition_values` is
    # non-None on (family_asserted_measure_axes reads it off nothing else),
    # so every axis reached here binds to a real value -- there is no
    # "asserted but unbound" case left to represent.
    asserted_axes = family_asserted_measure_axes(axes, partition)
    for axis in axes:
        if axis.kind != "constraint" or axis.axis not in asserted_axes:
            continue
        binding = {"state": "value", "ref": partition_values[axis.axis]}
        sibling_slots.append({"property": axis.axis, "binding": binding})

    projection = {**base, "shape": sibling_shape, "slots": sibling_slots}
    if elected.identity_version == 2:
        # A sibling reads the datasets of the elected measure's family.
        read = family_datasets(elected.model_dump(exclude_none=True))
        projection = import_search_query(projection, near_family=read)
    elif shape is not None:
        projection = dict(canonical_identity(get_index(), projection))
    spec_id, identity = mint_identity(projection)
    return SiblingIdentity(
        spec_id=spec_id, identity=identity, label=label_for_partition(partition, labels)
    )


def price_basis_sibling(elected: MeasurePartition, sibling: MeasurePartition) -> str | None:
    """The price-basis value `sibling` switches to when it differs from `elected` on the
    price-basis axis alone and both state a price basis, else `None`. Such a sibling is an
    option of the unit token and absent from the measure menu."""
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
    """`partition.values` with a price-basis value blanked, which is the measure a menu entry names."""
    return tuple(
        (axis, None if is_price_basis(axis, value) else value) for axis, value in partition.values
    )


def collapse_bindings(bindings: Sequence[SlotBindingDraft]) -> dict[str, list[str]]:
    """The pre-expansion {property_dcid: [value_dcids]} map: what `bindings`
    itself asks for (kind=value/set bindings that include a value),
    before the code index's descendant walk widens any of it. Two bindings
    naming the same property_dcid collide on the dict key; the later one in
    `bindings` order wins, silently. Shared by bound_values_from_bindings and
    slot_expansions so the two can never disagree about the query
    baseline.
    """
    return {
        b.property_dcid: list(b.value_dcids)
        for b in bindings
        if b.property_dcid and b.kind in ("value", "set") and b.value_dcids
    }


def expand_values(index: CodeIndex, values: list[str]) -> list[str]:
    """`values` widened by each value's code-index expansion
    (``CodeIndex.expansion``: its descendants in a system whose parent-coded records are
    apart from its children's), deduped, first-seen order (each value's dcid first,
    then its descendants, across every value in `values` in turn).

    A genuine no-op -- returns `values` unchanged, same order -- for a value
    naming a flat code system (e.g. crsTypeOfFlow, per A4c) or one this index
    has no code row for at all (see the ``descendants`` docstring). The
    latter covers every non-CRS property, since this deployment's index
    includes CRS code systems alone.
    """
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        for descendant in index.expansion(value):
            if descendant not in seen:
                seen.add(descendant)
                result.append(descendant)
    return result


type ServedSeries = tuple[str, str]
"""One series an answer serves: its StatVar and the dcids of the entities it is read at,
joined by "|" (`plan_series.PlanSeries.key`). An answer's download counts these
(`DownloadFacts.series`)."""


@dataclass(frozen=True, slots=True)
class SeriesRows:
    """The rows one served observation group writes to a pick's file, one for each year
    with a point. The count is exact or an upper bound (`DownloadFacts.rows_exact`).

    `years` has the group's year mask from the coverage index
    (`CoverageIndex.series_years`), bit `i` for the horizon's epoch year plus `i`, or None
    for an observation group counted from a read plan's facet metadata. `bulk_facets` records, for an
    answer read in bulk, the facet ids its `StatVar`'s rows sit in: a bulk read elects one
    facet for every member, so a pick whose groups span multiple facets gives an upper
    bound (`served_rows`). Empty for a pair read.
    """

    rows: int
    exact: bool
    years: int | None = None
    bulk_facets: frozenset[str] = frozenset()

    def union(self, other: SeriesRows) -> SeriesRows:
        """Combine two reads of the same group. Union the masks if both have them.
        Otherwise take the larger count, exact only if both counts are exact and equal."""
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
"""The series a pick serves, each with the rows it writes."""


def union_served(left: ServedSeriesRows, right: ServedSeriesRows) -> dict[ServedSeries, SeriesRows]:
    """Combine the groups served by `left` and `right` using `SeriesRows.union` for overlaps."""
    merged = dict(left)
    for key, rows in right.items():
        merged[key] = merged[key].union(rows) if key in merged else rows
    return merged


class ServedRows(NamedTuple):
    """The row count in a pick's file and whether it is exact
    (`SlotOption.served_rows`, `SlotOption.served_rows_exact`)."""

    rows: int
    exact: bool


def served_rows(served: ServedSeriesRows) -> ServedRows:
    """Sum `served` row counts. The total is exact if every group count is exact and the
    bulk groups span at most one facet (`SeriesRows.bulk_facets`)."""
    bulk_facets = frozenset[str]().union(*(s.bulk_facets for s in served.values()))
    return ServedRows(
        rows=sum(s.rows for s in served.values()),
        exact=all(s.exact for s in served.values()) and len(bulk_facets) <= 1,
    )


@dataclass(frozen=True)
class OptionServedFact:
    """The observation groups served by each option of one slot menu.

    `served` maps an option's value dcid to its groups and row counts. Keying rows by group
    means overlapping answers count each group once. `undecided` names the options whose
    members are unknown, which stay listed and uncounted. `elected` maps an option to the
    period its pick elects under `latest`, and is empty under any other window.
    """

    property: str
    served: Mapping[str, ServedSeriesRows]
    undecided: frozenset[str] = frozenset()
    elected: Mapping[str, str] = field(default_factory=dict)

    def rows(self, value: str) -> ServedRows:
        """The rows a pick of `value` would serve. Zero for a value not counted."""
        return served_rows(self.served.get(value, {}))


def applies_value(requested: str, held: str | None) -> bool:
    """Whether `requested` applies when the member or binding has that value in `held`: `held` is `requested` or, in a system whose parent-coded records are
    apart from its children's, one of its descendants, as a binding of `requested` reads
    (`CodeIndex.expansion`). The one rule for every value the request names, a code term
    (`requirements.judge` on a `CodeRule`), a value named by its graph label or drafted on a
    slot the elected reading lacks (`phase_rank_bind.judge_value_requirements`), and the
    stray values the alternate guard pins (`alternate_guard.AlternateJudge`)."""
    return held is not None and held in get_index().expansion(requested)


def applies_one_of(requested: Iterable[str], held: str | None) -> bool:
    """Whether `held` applies any value in a set that the request names together, as a set bound on a slot reads: by membership, `held` applying one of them
    (`applies_value`). The one rule for a value or set the bind drafted on a slot the
    elected reading lacks, in the alternate guard (`AlternateJudge._stray_refusal`) and in
    the ledger (`phase_rank_bind.judge_value_requirements`)."""
    return any(applies_value(value, held) for value in requested)


def members_by_value(
    member_values: Mapping[str, str | None], values: Iterable[str]
) -> dict[str, list[str]]:
    """The members of `member_values` including each of `values` or one of its descendants,
    in member order: the members a binding of that value would admit, widened as
    `bound_values_from_bindings` widens a bound value (`expand_values`)."""
    index = get_index()
    admitted: dict[str, list[str]] = {}
    for value in values:
        codes = frozenset(expand_values(index, [value]))
        admitted[value] = [sv for sv, code in member_values.items() if code in codes]
    return admitted


def bound_values_from_bindings(bindings: Sequence[SlotBindingDraft]) -> dict[str, list[str]]:
    """Collapse a bindings list to the {property_dcid: [value_dcids]} map both
    resolve paths, and engine.bind_repair, treat as "asked for" (kind=value/set
    bindings that include a value). Two bindings naming the same
    property_dcid collide on the dict key. The later one in `bindings` order
    wins, silently. Shared by standard_resolve's member filter,
    graph_confirm_resolve's member filter, and engine.bind_repair's
    realizability check, so all three compute "what was bound" the same way.

    Each property's value list is then widened to every bound value's
    descendants, via the release's code index's descendant walk (see
    expand_values). This is the resolver's whole expansion step: a value
    bound on a dimension the index declares ``hierarchical`` resolves to that
    node and its descendants that include members, and every caller of this
    function sees the widened set by construction -- no dispatch here on
    which resolve path, or which code system, is in play. The widening is a
    genuine no-op for a flat code system or an unindexed property (see
    expand_values), which is what keeps this safe to call unconditionally
    for every shape, CRS or not. Adds values under an existing key only, and
    never adds a key -- collapse_bindings above already decided which
    properties are bound.
    """
    index = get_index()
    collapsed = collapse_bindings(bindings)
    return {prop: expand_values(index, values) for prop, values in collapsed.items()}


def without_values(
    bindings: Sequence[SlotBindingDraft], properties: Collection[str]
) -> list[SlotBindingDraft]:
    """`bindings` with the slot of each property in `properties` left unbound, in order."""

    return [
        SlotBindingDraft(axis=b.axis, property_dcid=b.property_dcid, kind="unbound")
        if b.property_dcid in properties
        else b
        for b in bindings
    ]


def slot_expansions(bindings: Sequence[SlotBindingDraft]) -> dict[str, Expansion]:
    """Per-property ``Expansion`` for a caller building the wire
    ``Slot.expansion`` field: what the descendant walk in ``bound_values_from_bindings`` added beyond what `bindings` itself asked for, keyed by
    property_dcid.

    Reads the same process-wide code index ``bound_values_from_bindings``
    itself reads (``dfo_data_tools.indexes.code_index.model.shared.get_index``), so the two can never
    disagree about what was added. Omit a property from the result when
    ``Expansion.added`` would be empty, as with a flat code
    system (crsTypeOfFlow), a property this index has no code row for at
    all, or a bound value already at a leaf.
    """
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
    """Return `identity` as the document a reader of one table's family reads: the document
    the Datasets mint reads, or for a composite the identity its option was set on
    (`dfo_data_tools.indexes.code_index.model.composites.table_identity`). Refuses a composite whose population is
    unavailable as Search's doors refuse it (`identity_edit.population_refusal`)."""
    document = identity.model_dump(mode="json", exclude_none=True)
    try:
        return table_identity(get_index(), legacy_member_document(document)).identity
    except PopulationUnavailable as exc:
        raise population_refusal(exc, pointer="/input/identity") from exc


def identity_query(identity: BaseIdentity) -> FamilyQuery:
    """Return the `FamilyQuery` of a described `identity`.

    The reader is the Datasets mint's, `dfo_data_tools.indexes.code_index.views.members.identity_family_query`, over the
    document the mint reads: the identity's five-tuple, its slots widened to their
    descendants, and the dataset its provenance facet names. A composite reads the family of
    the identity its option was set on (`identity_document`).
    """
    return identity_family_query(get_index(), identity_document(identity))


class PartNotServed(Exception):
    """No dataset a part may answer its shape from has a row matching its bindings."""


def part_source(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    role_keys: Callable[[], RoleKeys],
    *,
    scope: ProvenanceScope | None = None,
) -> str | None:
    """The dataset the identity of a part under the source scope `scope` names for `shape`
    under `bindings` and the role keys `role_keys` returns, or `None` when it names none.

    The part is served from one of its tables: the dataset the shape names
    (`ShapeDraft.named_dataset`), else the one elected among the tables a part naming none
    may answer the shape from (`part_datasets`), by the election every door runs
    (`dfo_data_tools.indexes.code_index.views.members.family_among`). That table's naming identity must resolve rows in
    the index (`dfo_data_tools.indexes.code_index.views.members.index_family`), which is what naming it does at the
    mint. The identity Search mints names only the open roles the elected members serve
    (`DatasetFamily.role_keys` of that election), so the naming identity is read under
    those: a table whose rows tie under the open keys the part asks, and serve under the
    ones that joined, is read as the mint reads it.

    A shape that names a table keeps it. Otherwise the identity names the elected table
    unless the unnamed query elects it twice over: under the role keys the part asks, as
    Search reads the part's members, and under the keys that election ran under, as the
    mint reads the identity. An identity cannot state an exclusion, and its slot keys may
    select another family than the one the shape is built from, so naming the table is
    what makes every door elect it. An identity that names none is the plain question's,
    and every door elects the same table of the part's for it.

    A shape the index does not include (`shape_datasets`) keeps the name it has, and so does
    a part whose membership the index does not decide: the mint walks the graph there and
    elects no table. A part that excludes no source and has at most one eligible table,
    and whose slot keys select no other table can be served from no other table, so
    its shape keeps the name it has regardless of the rows in that table, and no row is read:
    it names none, or the one opt-in table that alone publishes the shape
    (`shape_for_part`). `role_keys` is
    called once, and only when the shape names no table and its tables or those its slot
    keys select are several, since the role keys decide nothing among fewer.

    Raises `PartNotServed` when another table could serve the part and no table of the
    part's has a row matching the bindings together, even if a table outside its
    scope or a table of another family has a matching row. The part then has no identity that resolves rows for the part at every door, and the caller refuses it."""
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
    """The family the index resolves for `query`, which names a dataset
    (`dfo_data_tools.indexes.code_index.views.members.index_family`), or `None` where the election refuses the dataset
    as outside the family the query's slot keys select."""
    try:
        return resolved_family(index, query)
    except SourceNotInFamily:
        return None


def shape_named_source(shape: ShapeDraft) -> str | None:
    """The dataset a part electing `shape` binds as its source: the one the shape names
    (`ShapeDraft.named_dataset`) when it publishes the shape's family
    (`shape_datasets`), else `None`."""
    source = shape.named_dataset
    if source is None or source not in shape_datasets(shape):
        return None
    return source


def source_binding(source: str) -> SlotBindingDraft:
    """The binding that names the dataset `source`: a source-axis value binding. It is the
    one carrier of a named dataset in a bindings list, and `shape_query` reads it."""

    return SlotBindingDraft(axis="source", property_dcid=None, kind="value", value_dcids=[source])


def bound_source(bindings: Sequence[SlotBindingDraft]) -> str | None:
    """The dataset `bindings` name: the value of their one source-axis value binding
    (`source_binding`), else `None`. A set or an unbound source binding names none, and
    neither do two value bindings."""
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
    """Return the `FamilyQuery` of `shape` under `bindings`, for a caller that resolves
    members before an identity exists.

    The five-tuple is the shape's, with no denominator ref when the shape's denominator is
    unresolved, as an identity states it (`dfo_data_tools.indexes.statvar_members.member_groups.five_tuple_from_identity`). The
    slots are its what and how slot keys, and each property `bound_values_from_bindings`
    reads from `bindings` binds its widened values.
    `role_keys` has the role keys the caller binds entities under, the keys the minted
    identity's `entities` will include, and `open_role_keys` the open axes
    (`entity_role_keys` over the shape's place binding and open axes). Before election
    these are the requested axes. After it, they are the axes the elected members
    serve (`PlaceContext.settled`), which the minted identity's `open_roles` names.
    Every caller states them, since they elect the dataset on a five-tuple several datasets
    publish. A caller reading only the five-tuple, or a shape bound to no place, passes
    none.
    The query identifies the dataset a source-axis binding binds to one value (`source_binding`),
    as an identity names the dataset its provenance facet binds to one ref. A query built
    after election elects the same family and members as the minted identity's
    `identity_query`, and equals it when the part has no source mention. A part with one
    binds the identity's source to the provenances that served
    (`spec_build.with_served_provenance`), so under an exclusion the plain election already
    honours, the shape names no dataset and this query names none, while the identity's
    query identifies the dataset that served.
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
    """The role keys an identity minted for a shape elects under (`entity_role_keys`)."""

    bound: frozenset[str] = frozenset()
    """The keys it binds entities under, as its `entities` keys them."""
    open: frozenset[str] = frozenset()
    """The flow axes it asks every member of, as its `open_roles` names them."""


def entity_role_keys(
    entities: Mapping[str, Sequence[str]], *, open_axes: Collection[RoleAxis]
) -> RoleKeys:
    """Return the role keys an identity binds `entities` under and the flow axes of
    `open_axes` it leaves open.

    `entities` is keyed as `ShapeDraft.entities_by_role` keys it: `observationAbout`, or
    a role name the shape declares. A declared role maps to its flow axis, the key
    `spec_id.entity_role_key` mints, and keeps its name when the axis vocabulary does
    not place it. A role with no entity binds nothing. The open keys are the axes of
    `open_axes` that no bound key binds, whatever roles the shape declares. Before election
    the caller passes the requested axes, and the members' election decides
    which of them it serves. After election it passes the served axes
    (`PlaceContext.settled`)."""
    bound = frozenset(axis_for_role(role) or role for role, dcids in entities.items() if dcids)
    return RoleKeys(bound=bound, open=frozenset(open_axes) - bound)


def index_decides_membership(identity: BaseIdentity) -> bool:
    """Whether the release's code index decides which statistical variables `identity` denotes.

    The test is the Datasets mint's: a described identity whose deciding slot keys cover
    every constraint property of at least one index row of its five-tuple
    (`dfo_data_tools.indexes.code_index.views.members.index_decides`). A pinned identity names its one `StatVar` and
    reads no index row.
    """
    if identity.shape.kind == "stat_var":
        return False
    return index_decides(get_index(), identity_query(identity))


def identity_family(identity: BaseIdentity) -> DatasetFamily | None:
    """The family the code index resolves for `identity`, or None.

    The resolution is the Datasets mint's, `dfo_data_tools.indexes.code_index.views.members.index_family`, over the
    identity's `identity_query`. None for a pinned identity, when the index does not decide
    the identity's membership, and when the election refuses.
    """
    if not isinstance(identity.shape, IdentityShapeSchema):
        return None
    query = identity_query(identity)
    try:
        return resolved_family(get_index(), query)
    except SourceNotInFamily:
        return None


def index_served_rows(family: DatasetFamily) -> tuple[StatVarRow, ...] | None:
    """The rows the Datasets mint serves from `family`, the family the code index resolves
    for an identity it decides: its antichain-minimal rows. `None` when the family has no
    row or its role election ties (`DatasetFamily.tied`), which the mint refuses."""
    return family_served(family)[0]


def family_served(family: DatasetFamily) -> tuple[tuple[StatVarRow, ...] | None, bool]:
    """`family`'s served rows (`index_served_rows`) and whether one of them declares an
    `observationAbout` role, computed once per family object."""
    key = id(family)
    with family_memo_lock:
        found = served_cache.get(key)
    if found is not None:
        return found
    rows = None if family.tied else antichain_minimal_rows(get_index(), family.rows) or None
    if rows is not None and len(rows) == len(family.rows):
        # The antichain keeps the rows in their order, so a family it keeps whole is
        # retained as the family's tuple.
        rows = family.rows
    about = any("observationAbout" in (row.observation_properties or ()) for row in rows or ())
    served = (rows, about)
    with family_memo_lock:
        if key not in served_cache:
            served_cache[key] = served
            weakref.finalize(family, served_cache.pop, key, None)
    return served


def refuse_source_outside_family(identity: BaseIdentity, *, pointer: str) -> None:
    """Refuse `facet_not_available` when `identity` names a dataset that does not publish
    its five-tuple while another dataset does (`dfo_data_tools.indexes.code_index.views.members.index_family`), whatever
    slots it declares, as the Datasets mint refuses it. The resubmit and the options door
    read a posted identity through it. `pointer` is the door's path to the identity's
    provenance facet."""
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
    """The provenance of the dataset elected for `identity`'s family, or None.

    None wherever `identity_family` is, and when no index row matches.
    """
    family = identity_family(identity)
    return family.provenance if family is not None else None


def identity_variables(identity: BaseIdentity) -> tuple[str, tuple[str, ...]] | None:
    """The dataset elected for `identity`'s family and the statistical variables the Datasets
    mint serves from it (`index_served_rows`), or None wherever `identity_dataset` is and
    where the family serves no row."""
    family = identity_family(identity)
    if family is None or family.provenance is None:
        return None
    rows = index_served_rows(family)
    return None if not rows else (family.provenance, tuple(row.dcid for row in rows))


def other_families_properties(shape: ShapeDraft, index: CodeIndex | None = None) -> frozenset[str]:
    """The constraint properties only the other families of `shape`'s five-tuple include:
    those of every family but the shape's family (`shape_family`) that the shape declares no
    slot for. On a CRS shape, `dac1AidType`; none on a five-tuple with one family."""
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
    """The datasets within which a comparison of `first` and `second` reads both shapes'
    codes (`bind.covered_leaves`). They are those publishing either shape's family
    (`shape_datasets`), in first-seen order, or none (every row) when either shape has
    none, so a shape the index does not include never assigns the other shape to a different dataset's
    familys."""
    index = index or get_index()
    ours, theirs = shape_datasets(first, index), shape_datasets(second, index)
    if not ours or not theirs:
        return ()
    return tuple(dict.fromkeys((*ours, *theirs)))


def shape_vocabulary(shape: ShapeDraft) -> frozenset[str]:
    """The constraint properties `shape` can pass into binding, its slots' properties, which
    are also the code systems it reads qualifier text in. A slot a breakdown decision left out
    (`ShapeDraft.omitted_slots`) stays in it. The query was read in the family's vocabulary,
    and a term on that slot is one the answer leaves unapplied."""
    return (
        frozenset(slot.property_dcid for slot in shape.slot_keys if slot.property_dcid)
        | shape.omitted_slots
    )


def vocabulary_datasets(
    shapes: Iterable[ShapeDraft], index: CodeIndex | None = None
) -> dict[frozenset[str], tuple[str, ...]]:
    """Each vocabulary of `shapes` (`shape_vocabulary`) and the datasets whose rows its
    reading binds codes in (`qualifier_lookup.bindable_codes`). They are those publishing the
    family of each of its shapes (`shape_datasets`), in first-seen order, or none (every
    row) when one of its shapes has none.

    A reading is keyed by its vocabulary alone, so the shapes sharing one read a text alike,
    and a code binds in it when one of them can bind it. Each shape then judges its
    codes against its datasets' rows (`bind.covered_leaves`, the unbindable qualifiers and
    the exclusion judgement)."""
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
    """The declared datasets `shape` answers from: the dataset it names
    (`ShapeDraft.named_dataset`), else those candidacy stamped on it (`ShapeDraft.datasets`),
    and before candidacy, as in the family election, those publishing its family
    (`shape_datasets`), none for a shape the index does not include."""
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
    """The datasets a part under the source scope `scope`, `None` for none, may answer
    `shape` from, in serving order: the datasets publishing the shape
    (`_publishing_datasets`) that `dfo_data_tools.indexes.code_index.views.members.eligible_among` keeps, so the family
    is not selected again by the shape's slot keys. Shape candidacy stamps them on the
    shape (`ShapeDraft.datasets`)."""
    index = index or get_index()
    return eligible_among(index, _publishing_datasets(shape, index), scope=scope)


def named_scope(dataset: str) -> DatasetScope:
    """The scope of a part that names `dataset` alone."""
    return DatasetScope(allowed=frozenset({dataset}), named=True)


def shape_listed_rows(shape: ShapeDraft, index: CodeIndex | None = None) -> tuple[StatVarRow, ...]:
    """The rows the index lists for `shape`'s five-tuple without a declared dataset
    (`CodeIndex.listed_by_five_tuple`), each with the provenances that contain it."""
    index = index or get_index()
    return index.listed_by_five_tuple.get(as_member_five_tuple(shape_five_tuple(shape)), ())


def listed_axis_values(
    five_tuple: MemberFiveTuple, axes: Sequence[str], index: CodeIndex | None = None
) -> dict[str, list[str]] | None:
    """The values of `axes` across the whole family of `five_tuple`, read from the code index,
    or None when the index does not list the five-tuple whole. An axis no member declares is
    left out.

    Only a five-tuple with a listed row is whole: the export refuses unless the index has
    every `StatVar` a graph read under the five-tuple's own filters returns
    (`_verify_listed_five_tuples` in `code_index/exchange/export.py`). A five-tuple with
    index rows alone can have variables the index leaves out.

    A row's `constraint_properties` are the constraint arcs of its `StatVar`: the export
    refuses a declared property with no value, several values or an unresolved one. Values
    come in the order of the first dcid that declares each."""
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
    """Each dataset mapped to the (property, value) pairs it states partly on `shape`'s
    five-tuple (`CodeIndex.partly_stated_on`)."""
    index = index or get_index()
    return index.partly_stated_on(as_member_five_tuple(shape_five_tuple(shape)))


def shape_part_datasets(shape: ShapeDraft, index: CodeIndex) -> tuple[str, ...]:
    """The datasets stamped on `shape` (`ShapeDraft.datasets`), else every dataset
    publishing it (`_publishing_datasets`)."""
    if shape.datasets is not None:
        return shape.datasets
    return _publishing_datasets(shape, index)


def ratio_base_axis(shape: ShapeDraft, index: CodeIndex) -> RoleAxis | None:
    """The flow axis whose party's total ratio `shape` divides by, as the datasets it
    answers from (`shape_part_datasets`) declare it (`DatasetDeclaration.ratio_base_axis`):
    `origin` for DAC1's ODA as a share of the provider's GNI, `destination` for DAC2a's share
    of the recipient's. `None` for a shape that divides by nothing, and where the datasets
    declare no axis or disagree."""
    if shape.meas_denom_dcid is None and not shape.meas_denom_unresolved:
        return None
    axes = {
        dataset.ratio_base_axis
        for provenance in shape_part_datasets(shape, index)
        if (dataset := index.datasets.get(provenance)) is not None
    }
    return next(iter(axes)) if len(axes) == 1 else None


def _publishing_datasets(shape: ShapeDraft, index: CodeIndex) -> tuple[str, ...]:
    """Every dataset publishing `shape`'s family (`shape_family`), else, for a shape the
    index does not include, every dataset publishing its five-tuple, in serving order."""
    family = shape_family(shape, index)
    if family is not None:
        return family.datasets
    return index.datasets_by_five_tuple.get(as_member_five_tuple(shape_five_tuple(shape)), ())


@dataclass(frozen=True)
class StatedMembers:
    """What a Datasets mint of an identity states of its members: how many it serves (the
    length of its `trace.resolved_stat_vars`), and the digest and size of the family they
    come from (`trace.family_member_digest` and `trace.family_member_count`), `None` when
    Search cannot name every member of that family."""

    served_count: int
    family: MemberFamily | None


type WalkKey = tuple[
    MemberFiveTuple, tuple[tuple[str, SlotBinding], ...], frozenset[str], frozenset[str]
]


def walk_key(query: FamilyQuery) -> WalkKey:
    """What a member walk reads of `query`: its five-tuple, slots, and bound and open role
    keys. A walk admits a member stating any ref of a ``set`` binding, so the key records
    each set exactly as the identity states it, sorted and deduplicated (`IdentityBindingSet`),
    and a query built from the binder's order keys the walk of the identity minted from
    it."""
    return (
        query.five_tuple,
        tuple(sorted((prop, walked_binding(binding)) for prop, binding in query.slots.items())),
        query.role_keys,
        query.open_role_keys,
    )


def walked_binding(binding: SlotBinding) -> SlotBinding:
    """`binding` as a walk reads it: a ``set`` binding's refs sorted and deduplicated, and
    a set of one ref the ``value`` binding of it, as `slot_bindings_from_identity` maps
    one."""
    match binding:
        case ("set", refs):
            ordered = tuple(sorted(set(refs)))
            return ("set", ordered) if len(ordered) > 1 else ("value", ordered[0])
        case _:
            return binding
