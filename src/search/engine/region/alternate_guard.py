"""Decide whether a nominated alternate is another reading of the quantity the query names.

A shape reads onto declared axes: normalisation, measurement qualifier, stat type,
residence, and each constraint property. Structure refuses an alternate through four
operations on those axes, and where structure is silent the bind model's nomination
stands:

- pin: the query names values on the axis, the alternate honours none of them, and its
  value differs from the elected reading's; on normalisation, the alternate fails the
  materialise gate's rule (`quantity.serves_quantity`): it does not honour every form the
  query names, or divides by another denominator than the one the query names, and the
  elected reading serves the rule or is of another class.
- specialisation: the alternate has a value on an axis the elected reading leaves open,
  and the query named nothing the alternate honours.
- concept: both have values on a concept axis and the alternate's lies outside the
  elected reading's.
- default: the alternate's price basis ranks below the elected one's in the declared
  order, the query named none, and the elected shape has data.

`inadmissible_reason` applies them in that order, after the registry twin
exemption, which a twin failing the normalisation pin does not get, and before the
cross-population check, behind every entry point: nominated alternates
(`inadmissible_alternates`), availability substitutes, re-election siblings and candidate
admission. Residence and constraint properties are judged per member, after the shape-level
operations pass, on the members an alternate's bindings select (`DerivedReading`) where
its caller derives them, and a property those bindings name admits its specialisation. A
registry twin is offered through its twin members (`offered_alternates`), and any other
alternate whole. An `AlternateJudge` has one elected reading under one leg's pins, and
every caller judging several sets of alternates under them reuses one.

"""

from __future__ import annotations

import copy
import functools
import re
import weakref
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dfo_apis.search.binding.bind import missing_value_reads_open
from dfo_apis.search.families.series.equivalent_series import CLUSTER_BY_MEMBER, EquivalentCluster
from dfo_apis.search.families.series.facts import read_name
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts, IndexMemberFacts
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing, role_class
from dfo_apis.search.families.values.bound_values import (
    shape_member_facts,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    applies_one_of,
    bound_values_from_bindings,
    shape_query,
)
from dfo_apis.search.families.values.walked_members import (
    narrowed_to,
    serving_member_rows,
    spans_ratio_twins,
)
from dfo_apis.search.reading.matches.qualifier_lookup import (
    normalize,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierReadings,
    match_qualifier_readings,
    match_qualifiers,
)
from dfo_apis.search.reading.matches.quantity import (
    DenominatorKind,
    NamedDenominator,
    NamedNormalisation,
    QuantityRequirement,
    check_denominator,
    honours,
    normalisation_class,
    serves_every_form,
    serves_quantity,
)
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.normalise import casefolded_words
from dfo_apis.search.reading.words.unit_lexicon import AMBIGUOUS_CURRENCY_NAMES, CURRENCY_ALIASES
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from search.engine.region.qualifier_readings import reading_for_shape
from search.engine.region.status_rule import CLOSED_AXES, OpenAxes

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.code_index.model.types import MeasureIndex, StatVarRow
    from dfo_data_tools.indexes.code_index.views.members import FamilyQuery

_QUALIFIER_AXIS = "measurementQualifier"

# The measure axis whose values are the measured properties of one measure family.
_MEASURED_PROPERTY_AXIS = "measuredProperty"

# A lower-to-upper case boundary inside a camelCase dcid such as `MortalityEvent`.
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")

# The constraint properties that state a place of residence, in the SDG and Data Commons
# vocabularies, and residence words found in queries, labels and value names.
_RESIDENCE_PROPERTIES = ("sdg_urbanisation", "placeOfResidenceClassification")
_RESIDENCE_TOKEN_RE = re.compile(r"\b(?:rural|urban)\b")

# The axis a residence read from a label stands on, for a member with no constraint arcs.
_RESIDENCE_LABEL_AXIS = "residence"

# Operation ranks, in the order `inadmissible_reason` applies them, and axis ranks within
# each operation.
_PIN, _SPECIALISATION, _CONCEPT, _DEFAULT, _CROSS_POPULATION = range(5)
_NORMALISATION, _QUALIFIER, _STAT_TYPE, _RESIDENCE, _CONSTRAINT = range(5)

type _Refusal = tuple[int, int, str]


def measure_class(text: str) -> str | None:
    """Return the measure class a query phrase or a label names, as the code index declares
    the patterns naming each (`CodeIndex.measure_classes`). None when it names none, or
    more than one. A fallback pattern names its class only where no other pattern names
    any class."""
    lower = text.lower()
    declarations = get_index().measure_classes
    named = {d.measure_class for d in declarations if not d.fallback and d.pattern.search(lower)}
    if not named:
        named = {d.measure_class for d in declarations if d.fallback and d.pattern.search(lower)}
    return named.pop() if len(named) == 1 else None


def shape_measure_class(shape: ShapeDraft) -> str | None:
    """Return the measure class the shape's population type names.

    No graph arc separates prevalence, incidence and mortality, so the class is read from
    the population type's name (`ShapeDraft.pop_type_name`), the one name every member of
    the family shares: "Cause-specific mortality rate among children" reads mortality. A
    member's name speaks for that member alone, and a family's members are a recall
    sample, so neither the label nor member names decide. A camelCase dcid reads as words,
    so `MortalityEvent` reads mortality and `MedicalConditionIncident` reads None.
    """
    if shape.pop_type_name is None:
        return None
    return measure_class(_CAMEL_BOUNDARY_RE.sub(" ", shape.pop_type_name))


# Currency names from the unit binder's lexicon, as word tuples.
_CURRENCY_NAMES: frozenset[tuple[str, ...]] = frozenset(
    tuple(casefolded_words(name))
    for name in (*CURRENCY_ALIASES, *AMBIGUOUS_CURRENCY_NAMES, *ISO_4217_CODES)
    if casefolded_words(name)
)
_LONGEST_CURRENCY_NAME = max(len(name) for name in _CURRENCY_NAMES)


def _price_basis_words(text: str) -> set[str]:
    """The content words of a price-basis label or synonym outside the currency names in it.

    A currency names the unit, which the user selects apart from the price basis, so
    "constant US dollars" contributes "constant" alone. Names match longest first.
    """
    words = casefolded_words(text)
    kept: set[str] = set()
    i = 0
    while i < len(words):
        span = next(
            (
                length
                for length in range(min(_LONGEST_CURRENCY_NAME, len(words) - i), 0, -1)
                if tuple(words[i : i + length]) in _CURRENCY_NAMES
            ),
            0,
        )
        if span:
            i += span
            continue
        if words[i] not in FUNCTION_WORDS:
            kept.add(words[i])
        i += 1
    return kept


# Key by qualifier text so the cache retains no index object. If a release changes the
# labels, the two entries can cache both vocabularies.
@functools.lru_cache(maxsize=2)
def _price_basis_vocabulary_of(
    qualifier_texts: tuple[tuple[str, tuple[str, ...]], ...],
) -> frozenset[str]:
    """The price-basis words of the given (label, synonyms) pairs (`_price_basis_words`)."""
    return frozenset(
        word
        for label, synonyms in qualifier_texts
        for text in (label, *synonyms)
        for word in _price_basis_words(text)
    )


def _price_basis_vocabulary(measure_index: MeasureIndex) -> frozenset[str]:
    """The price-basis words of the measurement-qualifier axis's value labels and synonyms
    (`_price_basis_words`)."""
    return _price_basis_vocabulary_of(
        tuple(
            (row.label, tuple(row.synonyms))
            for row in measure_index.values
            if row.axis == _QUALIFIER_AXIS
        )
    )


def leaves_price_basis_unread(phrases: Iterable[str], *, operation_phrases: Iterable[str]) -> bool:
    """Whether a dropped qualifier phrase of the leg uses a price-basis word the matcher did
    not read.

    A phrase counts when it is not one of the leg's operation phrases, shares a word with
    the labels and synonyms of the measurement-qualifier axis's values (their content
    words outside currency names, `_price_basis_words`), and neither `match_qualifiers`
    nor a two-reading span (`match_qualifier_readings`, "PPP") finds a
    measurement-qualifier value in it. On such a leg the query may have named a price
    basis that no match records, so no default reading is imposed. "At 2015 base-year
    prices" counts, and "in naira", "in US dollars" and "by sector" do not.
    """
    index, measure_index = get_index(), get_measure_index()
    vocabulary = _price_basis_vocabulary(measure_index)
    operations = {normalize(phrase) for phrase in operation_phrases}
    return any(
        normalize(phrase) not in operations
        and not vocabulary.isdisjoint(casefolded_words(phrase))
        and not any(
            match.code_system == _QUALIFIER_AXIS
            for match in (
                *match_qualifiers(phrase, index, measure_index),
                *(r.measure for r in match_qualifier_readings(phrase, index, measure_index)),
            )
        )
        for phrase in phrases
    )


@dataclass(frozen=True)
class QueryPins:
    """What the query and the bind step say about the reading an alternate must keep.

    `normalisation` and `residence` are named by the query's words: `normalisation` from
    strong signals only, which a pin reads, and `normalisation_framing` from loose ones as
    well, which an alternate may honour (the leg's `QuantityRequirement`). `qualifiers` is the reading set of every
    measurement qualifier a qualifier match names, and `constraint_matches` the values
    other qualifier matches name, by property, widened as a binding of each reads
    (`CodeIndex.expansion`).
    `qualifier_readings` are spans naming a code and a price basis ("PPP"). A span pins
    the price basis only when the elected shape includes that reading. `bindings` narrow
    the elected reading, and a property in `engine_authored` (a measure election, a
    declared default) narrows it and counts as unnamed. `stray_values` are the values the
    bind drafted on properties the elected shape has no slot for
    (`requirements.stray_values`), by property, as drafted, whether or not the elected
    reading's members have the property at a fixed value. The request names them, so a
    member with a value that applies one of those drafted on a property
    (`measure_election.applies_one_of`, the rule the ledger judges it by) is admitted on that
    property. Refuse a member with a different value or no value there, regardless of
    the elected reading's value or the alternate's family. `unread_price_basis` and
    `elected_has_data` gate the default operation. `denominator_kinds` classifies the
    `StatVar` denominators of the shapes judged (`normalisation_class`), and
    `named_denominator` is the denominator the question names, as the quantity read chose
    it, `None` when it names none or no bind has run. `open_axes` are the measure axes the
    question leaves open for the elected reading (`status_rule.open_axes`): a stat-type
    difference, or a price basis ranked below the elected one, is
    refused only on a closed axis. Every axis is closed by default.
    """

    normalisation: frozenset[NamedNormalisation] = frozenset()
    normalisation_framing: frozenset[NamedNormalisation] = frozenset()
    residence: frozenset[str] = frozenset()
    qualifiers: frozenset[str] = frozenset()
    constraint_matches: Mapping[str, frozenset[str]] = field(default_factory=dict)
    qualifier_readings: tuple[QualifierReadings, ...] = ()
    bindings: tuple[SlotBindingDraft, ...] = ()
    stray_values: Mapping[str, frozenset[str]] = field(default_factory=dict)
    engine_authored: frozenset[str] = frozenset()
    unread_price_basis: bool = False
    elected_has_data: bool = False
    denominator_kinds: Mapping[str, DenominatorKind] = field(default_factory=dict)
    named_denominator: NamedDenominator | None = None
    open_axes: OpenAxes = CLOSED_AXES


def query_pins(
    variable: str,
    *,
    bindings: Sequence[SlotBindingDraft] = (),
    stray_values: Iterable[tuple[str, str]] = (),
    engine_authored: frozenset[str] = frozenset(),
    qualifier_matches: Sequence[QualifierMatch] = (),
    qualifier_readings: Sequence[QualifierReadings] = (),
    unread_price_basis: bool = False,
    elected_has_data: bool = False,
    denominator_kinds: Mapping[str, DenominatorKind] | None = None,
    named_denominator: NamedDenominator | None = None,
    quantity: QuantityRequirement,
    open_axes: OpenAxes = CLOSED_AXES,
) -> QueryPins:
    """Read the pins of one leg from its phrase, bindings, the values the bind drafted
    on properties the elected shape has no slot for, qualifier matches and two-reading
    spans. The normalisation pins are the leg's `quantity`
    (`ResolveState.quantity_requirement`), and `named_denominator` the denominator the
    quantity read chose (`ResolveState.named_denominator`). `open_axes` are the measure axes
    the status rule reads as open (`ResolveState.open_measure_axes`)."""
    index, measure_index = get_index(), get_measure_index()
    qualifiers: set[str] = set()
    constraint_matches: dict[str, set[str]] = {}
    for match in qualifier_matches:
        if match.code_system == _QUALIFIER_AXIS:
            qualifiers |= measure_index.reading_set(match.code_dcid)
        else:
            constraint_matches.setdefault(match.code_system, set()).update(
                index.expansion(match.code_dcid)
            )
    strays: dict[str, set[str]] = {}
    for prop, value in stray_values:
        strays.setdefault(prop, set()).add(value)
    return QueryPins(
        normalisation=quantity.named,
        normalisation_framing=quantity.framing,
        residence=frozenset(_RESIDENCE_TOKEN_RE.findall(variable.lower())),
        qualifiers=frozenset(qualifiers),
        constraint_matches={prop: frozenset(values) for prop, values in constraint_matches.items()},
        qualifier_readings=tuple(qualifier_readings),
        bindings=tuple(bindings),
        stray_values={prop: frozenset(values) for prop, values in strays.items()},
        engine_authored=engine_authored,
        unread_price_basis=unread_price_basis,
        elected_has_data=elected_has_data,
        denominator_kinds=denominator_kinds or {},
        named_denominator=named_denominator,
        open_axes=open_axes,
    )


def _one_measure(first: str, second: str) -> bool:
    """Whether two measured properties measure one quantity: equal, or both values of the
    declared `measuredProperty` measure axis, as an amount and a grant equivalent of one
    flow are (`MeasureIndex.axes`)."""
    if first == second:
        return True
    measure_index = get_measure_index()
    if not any(axis.axis == _MEASURED_PROPERTY_AXIS for axis in measure_index.axes):
        return False
    on_axis = {row.dcid for row in measure_index.values if row.axis == _MEASURED_PROPERTY_AXIS}
    return first in on_axis and second in on_axis


def is_cross_population_false_friend(elected: ShapeDraft, alternate: ShapeDraft) -> bool:
    """Return whether all three structural fields differ.

    The fields are population type, measured property, and role structure.
    Any one difference can mark a valid variant, such as a rate and its count;
    all three leave label wording as the only link. Equal population types
    protect same-population siblings. Alternate admission applies it, with the
    registry-twin exemption.
    """
    return (
        elected.pop_type_dcid != alternate.pop_type_dcid
        and elected.meas_prop_dcid != alternate.meas_prop_dcid
        and is_role_bearing(elected) != is_role_bearing(alternate)
    )


def _registry_twins(
    served_dcids: Collection[str], alternate: ShapeDraft
) -> dict[str, EquivalentCluster]:
    """Return the alternate's members that share a twin cluster with another member of the
    elected reading, each with that cluster.

    Members are compared one each, because a shape may include members outside the
    cluster. Nominal GDP's shape includes sector value added beside GDP. Both member sets are
    intersected with the registry first, so a reading outside it, such as any CRS flow,
    does not cost any lookup. The downstream diversion applies its corroboration gate.
    """
    registered = CLUSTER_BY_MEMBER.keys()
    served: dict[EquivalentCluster, set[str]] = {}
    for dcid in registered & served_dcids:
        served.setdefault(CLUSTER_BY_MEMBER[dcid], set()).add(dcid)
    if not served:
        return {}
    return {
        dcid: cluster
        for dcid in alternate.sv_arc_facts or {}
        if dcid in registered
        and (cluster := CLUSTER_BY_MEMBER[dcid]) in served
        and served[cluster] - {dcid}
    }


def _family(shape: ShapeDraft) -> tuple[object, ...]:
    """The family a shape belongs to: population type, measured property and role
    structure. Constraint values compare only inside one family."""
    return (
        shape.pop_type_dcid,
        shape.meas_prop_dcid,
        role_class(shape),
        shape.optional_roles,
    )


@dataclass(frozen=True)
class _Member:
    """One member's readings on the per-member axes. `dcid` is `None` for the stand-in of
    a shape with no member facts."""

    dcid: str | None
    constraints: Mapping[str, str]
    unresolved: frozenset[str]
    residence: frozenset[str]
    residence_axis: str

    @property
    def properties(self) -> tuple[str, ...]:
        """The constraint properties the member asserts, resolved or not, residence aside."""
        return tuple(
            prop
            for prop in (*self.constraints, *sorted(self.unresolved - self.constraints.keys()))
            if prop not in _RESIDENCE_PROPERTIES
        )


def _label_residence(label: str) -> frozenset[str]:
    return frozenset(_RESIDENCE_TOKEN_RE.findall(label.lower()))


def _read_member(
    dcid: str, facts: MemberFacts, label: str, value_labels: Mapping[str, str]
) -> _Member:
    """Read a member. A member with no constraint arcs, such as a World Bank variable
    whose code includes the slice, takes its residence from `label`. Any other takes it from
    the labels `value_labels` gives its residence values, or from the values' dcids."""
    constraints = facts.read_constraints()
    unresolved = facts.read_unresolved_constraints()
    if not facts.read_declared_constraint_properties():
        return _Member(
            dcid, constraints, unresolved, _label_residence(label), _RESIDENCE_LABEL_AXIS
        )
    residence_props = [prop for prop in _RESIDENCE_PROPERTIES if prop in constraints]
    tokens = frozenset(
        token
        for prop in residence_props
        for token in _RESIDENCE_TOKEN_RE.findall(
            value_labels.get(constraints[prop], constraints[prop]).lower()
        )
    )
    axis = residence_props[0] if residence_props else _RESIDENCE_LABEL_AXIS
    return _Member(dcid, constraints, unresolved, tokens, axis)


# Index-sourced member readings by index object id, then by the dcids of the rows read,
# since two unstamped shapes of one five-tuple can read different families' rows
# (`shape_family`). A weakref finaliser removes an index's entry before Python can reuse
# its id.
_index_members_cache: dict[int, dict[tuple[str, ...], tuple[_Member, ...]]] = {}


def _index_members(rows: Sequence[StatVarRow], index: CodeIndex) -> tuple[_Member, ...]:
    """The readings of `rows`, the index rows that serve a shape (`serving_member_rows`), read
    once per set of rows per index. A row with no constraint reads its residence from no label
    here."""
    key = id(index)
    by_rows = _index_members_cache.get(key)
    if by_rows is None:
        by_rows = _index_members_cache[key] = {}
        weakref.finalize(index, _index_members_cache.pop, key, None)
    rows_key = tuple(row.dcid for row in rows)
    if rows_key not in by_rows:
        by_rows[rows_key] = tuple(
            _read_member(row.dcid, IndexMemberFacts(row=row), "", {}) for row in rows
        )
    return by_rows[rows_key]


@dataclass(frozen=True)
class DerivedReading:
    """An alternate as a question electing it reads: the shape and bindings the election's
    pipeline settles the reply on it (`phase_election.settle_shape`), the role keys its
    places bind under, and the properties those bindings name (`named`), from where each
    binding came (`phase_election.binding_provenance`)."""

    shape: ShapeDraft
    bindings: tuple[SlotBindingDraft, ...]
    role_keys: RoleKeys
    named: frozenset[str]


def _selects_no_member(reading: DerivedReading) -> str:
    """Explain why no member of the alternate satisfies its bindings together
    (`AlternateJudge.selected_members`)."""
    bound = sorted(bound_values_from_bindings(reading.bindings))
    axis = bound[0] if bound else "members"
    return f"pin:{axis}: the alternate's own bindings select no member of its shape"


@dataclass(frozen=True)
class _Verdict:
    """An alternate's first refusal, or `None`, the members that pass the per-member axes,
    in member order, and whether it passed as a registry twin of the elected reading. An
    alternate a shape-level operation refuses has no member judged."""

    reason: str | None
    passing: tuple[_Member, ...]
    twin: bool = False


class AlternateJudge:
    """One elected reading under one leg's pins, judged against any number of alternates.

    The elected reading is the elected shape's members that have every bound value, or
    every member when none does. A shape the index includes reads the rows of the dataset
    that serves it (`serving_member_rows`), elected under the query the answer path builds
    for it (`_serving_query`): the leg's bindings on the slots it declares, its named
    source, and the role keys `role_keys` gives for it, the keys its identity binds the
    query's places under and the axes it leaves open, none by default. Member readings and
    verdicts are memoised on object identity, since distinct shapes can share one `shape_id`.
    Each memo entry has its shape, so no other shape takes the same identity while the
    judge lives.

    `derive` gives an alternate's reading (`DerivedReading`), the reason a question
    electing it would refuse or drop it, which refuses it, or `None` for a shape the caller
    excludes from the menu. The per-member axes of an alternate with a reading are judged on the
    members its bindings select, and a property counts as named where its bindings name it.
    Without one, they are judged on the members `_serving_query` selects, and a property
    counts as named where the leg's bindings name it (`named`). Either way the alternate
    passes when any member passes.
    """

    def __init__(
        self,
        pins: QueryPins,
        elected: ShapeDraft,
        *,
        role_keys: Callable[[ShapeDraft], RoleKeys] = lambda _shape: RoleKeys(),
        derive: Callable[[ShapeDraft], DerivedReading | str | None] = lambda _shape: None,
    ) -> None:
        self.pins = pins
        self.elected = elected
        self._role_keys = role_keys
        self.derive = derive
        self._members: dict[int, tuple[ShapeDraft, tuple[_Member, ...], bool]] = {}
        self._verdicts: dict[int, tuple[ShapeDraft, _Verdict]] = {}
        self._reading_properties = frozenset(
            axis.axis
            for axis in get_measure_index().axes
            if axis.kind == "constraint" and axis.role == "free"
        )
        bound = bound_values_from_bindings(pins.bindings)
        members, _ = self.members(elected)
        self.served = (
            tuple(
                member
                for member in members
                if all(member.constraints.get(prop) in values for prop, values in bound.items())
            )
            or members
        )
        self.served_maps = [dict(member.constraints) for member in self.served]
        self.served_dcids = frozenset(
            member.dcid for member in self.served if member.dcid is not None
        )
        self.qualifiers = pins.qualifiers | frozenset(
            dcid
            for readings in pins.qualifier_readings
            if reading_for_shape(readings, elected) is readings.measure
            for dcid in get_measure_index().reading_set(readings.measure.code_dcid)
        )
        self.normalisation = normalisation_class(elected, kinds=pins.denominator_kinds)
        # Whether the elected shape serves the query's quantity by the materialise gate's
        # rule. When it does, judge an alternate against the request alone. Otherwise an
        # alternate of the elected class is no further from the request than the election,
        # and the gate refuses any answer that rests on such readings alone.
        self.elected_serves = serves_quantity(
            QuantityRequirement(pins.normalisation),
            pins.named_denominator,
            elected,
            pins.denominator_kinds,
        )
        self.residence = frozenset().union(*(member.residence for member in self.served))
        self.holds = frozenset(prop for member in self.served for prop in member.properties)
        index = get_index()
        values: dict[str, set[str]] = {}
        for member in self.served:
            for prop, value in member.constraints.items():
                values.setdefault(prop, set()).add(value)
        self.values = {
            prop: frozenset(found for value in held for found in index.expansion(value))
            for prop, held in values.items()
        }
        self.named = frozenset(
            binding.property_dcid
            for binding in pins.bindings
            if binding.property_dcid
            and binding.property_dcid not in pins.engine_authored
            and (
                (binding.kind in ("value", "set") and binding.evidence == "mentioned")
                or (binding.kind == "unbound" and binding.evidence == "requested_all")
            )
        )

    def deriving(
        self, derive: Callable[[ShapeDraft], DerivedReading | str | None]
    ) -> AlternateJudge:
        """This judge with `derive` for its alternates' readings, sharing its members and
        verdicts, so an alternate either has judged is not judged again. A part's state keeps
        the judge, and `derive` reads that state, so only the caller holds the two together."""
        judge = copy.copy(self)
        judge.derive = derive
        return judge

    def _serving_query(self, shape: ShapeDraft) -> FamilyQuery:
        """The family query `shape` is served under (`shape_query`): the leg's bindings on
        the slots `shape` declares, with the source binding, under `shape`'s role keys. For
        the elected shape these are the answer's bindings."""
        declared = {slot.property_dcid for slot in shape.slot_keys if slot.property_dcid}
        bindings = [
            binding
            for binding in self.pins.bindings
            if binding.property_dcid is None or binding.property_dcid in declared
        ]
        role_keys = self._role_keys(shape)
        return shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)

    def members(self, shape: ShapeDraft) -> tuple[tuple[_Member, ...], bool]:
        """The shape's members, from the index rows of the dataset that serves it
        (`serving_member_rows`) when the index includes it, else every member it stands for
        (`shape_population_arcs`), with whether they came from the index. A shape with no
        member facts reads as one stand-in.

        A lone member reads its residence label from the shape's label. A member of a
        larger shape reads its name, since the shape is labelled from whichever member
        recall ranked first and a total must not read as its rural sibling.
        """
        key = id(shape)
        if key not in self._members:
            index = get_index()
            _, rows = serving_member_rows(shape, index, self._serving_query(shape))
            arcs = shape_population_arcs(shape)
            count = len(rows) if rows else len(arcs)

            def label(dcid: str) -> str:
                if count == 1:
                    return shape.label
                return read_name(arcs.get(dcid) or {}, dcid) or ""

            if rows:
                # A row with no constraint reads its residence from a label, which belongs
                # to this shape, so only the cached readings of constrained rows stand.
                members = tuple(
                    member
                    if member.constraints
                    else _read_member(row.dcid, IndexMemberFacts(row=row), label(row.dcid), {})
                    for row, member in zip(rows, _index_members(rows, index), strict=True)
                )
            else:
                members = tuple(
                    _read_member(
                        dcid, ArcsMemberFacts(arcs=a), label(dcid), shape.value_labels or {}
                    )
                    for dcid, a in arcs.items()
                )
            self._members[key] = (
                shape,
                members
                or (
                    _Member(
                        None, {}, frozenset(), _label_residence(shape.label), _RESIDENCE_LABEL_AXIS
                    ),
                ),
                bool(rows),
            )
        _, members, index_sourced = self._members[key]
        return members, index_sourced

    def selected_members(self, reading: DerivedReading) -> tuple[_Member, ...]:
        """The members of `reading.shape` its bindings select under its role keys
        (`shape_query`, `shape_member_facts`), each applying every value they bind. Each
        claim resting on a recall sample reads open, as the walk reads it until it confirms
        the claim (`phase_election.without_sampled_claims`, `candidates.walk_alternate`).

        On an incomplete family, treat a bound value as open if none of the known
        members includes it (`bind.missing_value_reads_open`). If none of the known members
        has every bound value together, select
        every member read: the walk settles which members the bindings select. A shape with
        no member facts reads as one stand-in, which no per-member axis refuses, as in
        `members`. A whole population none of whose members has the bound values together
        selects none, and `_judge` refuses it."""
        # Imported here because `phase_election` imports this module through `phase_rank_bind`.
        from search.engine.region.phase_election import without_sampled_claims

        shape = reading.shape
        bindings = without_sampled_claims(reading.bindings)
        query = shape_query(
            shape, bindings, reading.role_keys.bound, open_role_keys=reading.role_keys.open
        )
        facts, index_sourced = shape_member_facts(shape, query)
        arcs = shape_population_arcs(shape)
        bound = bound_values_from_bindings(bindings)
        read = [
            _read_member(
                dcid,
                member_facts,
                shape.label if len(facts) == 1 else read_name(arcs.get(dcid) or {}, dcid) or "",
                {} if index_sourced else shape.value_labels or {},
            )
            for dcid, member_facts in facts.items()
        ]
        reads_open = missing_value_reads_open(shape, index_decided=index_sourced)
        if reads_open:
            bound = {
                prop: values
                for prop, values in bound.items()
                if any(member.constraints.get(prop) in values for member in read)
            }
        members = [
            member
            for member in read
            if all(member.constraints.get(prop) in values for prop, values in bound.items())
        ]
        if not members and read and reads_open:
            return tuple(read)
        if members or facts or index_sourced or arcs:
            return tuple(members)
        return (
            _Member(None, {}, frozenset(), _label_residence(shape.label), _RESIDENCE_LABEL_AXIS),
        )

    def verdict(self, alternate: ShapeDraft) -> _Verdict:
        key = id(alternate)
        if key not in self._verdicts:
            self._verdicts[key] = (alternate, self._judge(alternate))
        return self._verdicts[key][1]

    def _judge(self, alternate: ShapeDraft) -> _Verdict:
        shape_level = self._shape_verdict(alternate)
        if shape_level is not None:
            return shape_level
        same_family = _family(alternate) == _family(self.elected)
        reading = self.derive(alternate)
        if isinstance(reading, str):
            return _Verdict(reading, ())
        if reading is None:
            members, named = self.members(alternate)[0], self.named
        else:
            members, named = self.selected_members(reading), reading.named
            if not members:
                return _Verdict(_selects_no_member(reading), ())
        failures = [
            self._member_refusal(member, same_family=same_family, named=named) for member in members
        ]
        passing = tuple(m for m, failure in zip(members, failures, strict=True) if failure is None)
        if passing:
            return _Verdict(None, passing)
        return _Verdict(min(f for f in failures if f is not None)[2], ())

    def _shape_verdict(self, alternate: ShapeDraft) -> _Verdict | None:
        """The verdict the shape-level checks give `alternate` with no member judged and
        nothing derived. A registry twin that serves the quantity passes through its twin
        members, and an alternate a shape-level check refuses is refused. `None` where the
        members decide."""
        quantity = self._quantity_refusal(alternate)
        # A twin that serves the quantity passes for diversion through its twin members
        # alone, so the representative and offered members use the registered encoding of
        # the elected reading.
        twins = _registry_twins(self.served_dcids, alternate)
        if twins and quantity is None:
            members, _ = self.members(alternate)
            return _Verdict(None, tuple(m for m in members if m.dcid in twins), twin=True)
        same_family = _family(alternate) == _family(self.elected)
        refusals = [
            refusal
            for refusal in (
                quantity,
                self._normalisation_refusal(alternate),
                self._qualifier_pin(alternate),
                self._stat_type_concept(alternate),
                self._default_refusal(alternate) if same_family else None,
                self._cross_population(alternate),
            )
            if refusal is not None
        ]
        if refusals:
            return _Verdict(min(refusals)[2], ())
        return None

    def _quantity_refusal(self, alternate: ShapeDraft) -> _Refusal | None:
        """The materialise gate's rule (`quantity.serves_quantity`), as a pin: the
        alternate must honour every form the query names, and divide by the denominator it
        names unless its arc leaves the base unverified (`quantity.check_denominator`).
        Beside an election that fails the rule, an alternate of the elected class passes
        (`elected_serves`)."""
        named = self.pins.normalisation
        kinds = self.pins.denominator_kinds
        cls = normalisation_class(alternate, kinds=kinds)
        if not self.elected_serves and cls == self.normalisation:
            return None
        if not serves_every_form(QuantityRequirement(named), alternate, kinds):
            return (
                _PIN,
                _NORMALISATION,
                f"pin:normalisation: the query names {sorted(named)}, and a {cls} "
                "alternate does not honour every one",
            )
        denominator = self.pins.named_denominator
        if denominator is not None and check_denominator(alternate, denominator) == "refused":
            asked = (
                denominator.ref.ref
                if denominator.ref is not None
                else f'"{denominator.base_words}"'
            )
            return (
                _PIN,
                _NORMALISATION,
                f"pin:normalisation: the query names the denominator {asked}, and the "
                f"alternate divides by {alternate.meas_denom_dcid or 'nothing'}",
            )
        return None

    def _normalisation_refusal(self, alternate: ShapeDraft) -> _Refusal | None:
        cls = normalisation_class(alternate, kinds=self.pins.denominator_kinds)
        honoured = any(honours(alternate, cls, n) for n in self.pins.normalisation_framing)
        # Any denominator arc makes the alternate a quotient of the elected level, and a
        # `series` ratio is one only when its numerator measures that level: the same
        # population type, and a measured property that is the elected one or shares the
        # declared measure axis with it (`_one_measure`). Grant equivalents as a share of GNI
        # divide an amount of aid. Education spending as a share of GDP does not divide a
        # count of education facilities. An `other` alternate states no denominator, so
        # nothing shows it divides the level.
        divides = cls in ("per_person", "per_area", "unknown") or (
            cls == "series"
            and alternate.pop_type_dcid == self.elected.pop_type_dcid
            and _one_measure(alternate.meas_prop_dcid, self.elected.meas_prop_dcid)
        )
        if self.normalisation == "level" and divides:
            if honoured:
                return None
            divisor = alternate.meas_denom_dcid or "an unresolved arc"
            return (
                _SPECIALISATION,
                _NORMALISATION,
                f"specialisation:normalisation: the alternate divides the elected level "
                f"({cls}, by {divisor}) and the query names no such framing",
            )
        return None

    def _qualifier_pin(self, alternate: ShapeDraft) -> _Refusal | None:
        named = self.qualifiers
        value = alternate.meas_qual_dcid
        if not named or value is None or value in named or value == self.elected.meas_qual_dcid:
            return None
        return (
            _PIN,
            _QUALIFIER,
            f"pin:qualifier: the query names {sorted(named)} and the alternate measures {value}",
        )

    def _stat_type_concept(self, alternate: ShapeDraft) -> _Refusal | None:
        """Refuse another stat type than the elected one's while the stat-type axis is
        closed: the question names one, or the elected reading has the default."""
        elected, value = self.elected.stat_type_dcid, alternate.stat_type_dcid
        if self.pins.open_axes.stat_type or not elected or not value or elected == value:
            return None
        return (
            _CONCEPT,
            _STAT_TYPE,
            f"concept:statType: the alternate is a {value} where the elected reading is a "
            f"{elected}",
        )

    def _default_refusal(self, alternate: ShapeDraft) -> _Refusal | None:
        """Refuse a lower-ranked price basis of the elected one's family while the
        price-basis axis is closed. An elected reading off the default price basis leaves
        the axis open when the question names none (`status_rule.open_axes`), and the
        status rule offers its other price bases.

        A two-reading span ("PPP") names a price basis when the elected shape or the
        alternate includes its measure reading, as for the pre-bind collapse
        (`phase_rank_bind._default_reading`), so "GDP PPP" keeps a PPP alternate beside a
        nominal election that includes neither reading.
        """
        pins = self.pins
        if (
            not pins.elected_has_data
            or pins.open_axes.price_basis
            or self.qualifiers
            or pins.unread_price_basis
            or any(
                reading_for_shape(readings, alternate) is readings.measure
                for readings in pins.qualifier_readings
            )
        ):
            return None
        order = get_measure_index().reading_order(_QUALIFIER_AXIS)
        elected, value = self.elected.meas_qual_dcid, alternate.meas_qual_dcid
        if elected not in order or value not in order or order.index(value) <= order.index(elected):
            return None
        return (
            _DEFAULT,
            _QUALIFIER,
            f"default:qualifier: the query names no price basis, and {value} ranks below the "
            f"elected {elected}, which has data",
        )

    def _cross_population(self, alternate: ShapeDraft) -> _Refusal | None:
        if not is_cross_population_false_friend(self.elected, alternate):
            return None
        return (
            _CROSS_POPULATION,
            0,
            "cross_population: the alternate differs in population type, measured property "
            "and role structure, leaving only label wording shared",
        )

    def _member_refusal(
        self, member: _Member, *, same_family: bool, named: frozenset[str]
    ) -> _Refusal | None:
        strays = self.pins.stray_values
        refusals = [
            self._residence_refusal(member),
            *(self._stray_refusal(member, prop) for prop in strays),
        ]
        if same_family:
            refusals += [
                self._constraint_refusal(member, prop, named=named)
                for prop in member.properties
                if prop not in strays
            ]
        return min((refusal for refusal in refusals if refusal is not None), default=None)

    def _stray_refusal(self, member: _Member, prop: str) -> _Refusal | None:
        """Refuse a member that applies none of the values the bind drafted on `prop`, a
        property the elected reading has no slot for (`QueryPins.stray_values`), in any
        family. The values drafted on one property are a set, which a member applies by
        membership (`applies_one_of`), as a set bound on a slot reads; a member with a
        value outside it, or none on `prop`, does not. The ledger judges an answer by the
        same rule on each member it selects (`requirements.meets_stray_values`)."""
        value = member.constraints.get(prop)
        stray = self.pins.stray_values[prop]
        if applies_one_of(stray, value):
            return None
        return (
            _PIN,
            _CONSTRAINT,
            f"pin:{prop}: the bind names {sorted(stray)} and a member holds "
            f"{value or 'no value there'}",
        )

    def _residence_refusal(self, member: _Member) -> _Refusal | None:
        tokens, axis, named = member.residence, member.residence_axis, self.pins.residence
        if not tokens:
            return None
        if named and tokens.isdisjoint(named) and tokens != self.residence:
            return (
                _PIN,
                _RESIDENCE,
                f"pin:{axis}: the query names {sorted(named)} and a member reads {sorted(tokens)}",
            )
        if not self.residence and tokens.isdisjoint(named):
            return (
                _SPECIALISATION,
                _RESIDENCE,
                f"specialisation:{axis}: a member narrows to {sorted(tokens)}, which neither "
                "the query nor the elected reading names",
            )
        if self.residence and not tokens <= self.residence:
            return (
                _CONCEPT,
                _RESIDENCE,
                f"concept:{axis}: a member reads {sorted(tokens)} where the elected reading "
                f"reads {sorted(self.residence)}",
            )
        return None

    def _constraint_refusal(
        self, member: _Member, prop: str, *, named: frozenset[str]
    ) -> _Refusal | None:
        """Refuse a member's value on `prop`: outside the values the query names on a reading
        property, outside the elected reading's values on a property it binds (`concept`),
        or on an open property absent from `named` (`specialisation`)."""
        value = member.constraints.get(prop)
        elected_values = self.values.get(prop, frozenset())
        if prop in self._reading_properties:
            matched = self.pins.constraint_matches.get(prop)
            if matched and elected_values <= matched and value is not None and value not in matched:
                return (
                    _PIN,
                    _CONSTRAINT,
                    f"pin:{prop}: the query names {sorted(matched)} and a member holds {value}",
                )
            return None
        if prop in self.holds:
            if value is None or value in elected_values:
                return None
            return (
                _CONCEPT,
                _CONSTRAINT,
                f"concept:{prop}: a member holds {value} where the elected reading holds "
                f"{sorted(elected_values)}",
            )
        if prop in named:
            return None
        return (
            _SPECIALISATION,
            _CONSTRAINT,
            f"specialisation:{prop}: a member holds {value or 'an unresolved value'} on a "
            "property neither the query nor the elected reading names",
        )

    def offered(self, alternate: ShapeDraft) -> ShapeDraft:
        """The members a registry twin of the elected reading is offered through: its twin
        members among every member it stands for (`shape_population_arcs`), those whose
        constraint map matches one from the elected reading first, then member
        order, standing for them alone (`narrowed_to`). A twin the index includes is offered
        whole, as is one with no member facts and one spanning a ratio family's classes
        (`spans_ratio_twins`), whose walk elects its class
        (`bound_values.elected_role_class_shape`).

        Any other alternate is offered whole, as recalled, since a question electing it
        settles its bindings on the whole shape (`phase_election.settle_shape`). A narrowed
        population would change the slots one value fills and the partition values. Only
        the shape-level checks decide which alternate is a twin (`is_twin`), so offering
        one settles nothing."""
        if spans_ratio_twins(alternate) or not self.is_twin(alternate):
            return alternate
        _, index_sourced = self.members(alternate)
        facts = shape_population_arcs(alternate)
        if index_sourced or not facts:
            return alternate
        passing = self.verdict(alternate).passing
        counterparts = [m for m in passing if dict(m.constraints) in self.served_maps]
        ordered = [*counterparts, *(m for m in passing if m not in counterparts)]
        narrowed = {m.dcid: facts[m.dcid] for m in ordered if m.dcid is not None}
        if list(narrowed) == list(facts):
            return alternate
        return narrowed_to(alternate, narrowed)

    def is_twin(self, alternate: ShapeDraft) -> bool:
        """Whether `alternate` passes as a registry twin of the elected reading
        (`_shape_verdict`): offered through its twin members (`offered`) and walked under
        the bindings of the `StatVar` it is offered as
        (`phase_place_materialise._walk_plan`)."""
        verdict = self._shape_verdict(alternate)
        return verdict is not None and verdict.twin

    def shape_inadmissible(self, alternates: Sequence[tuple[int, ShapeDraft]]) -> dict[int, str]:
        """The alternate indices the shape-level checks refuse, mapped to their reasons,
        with no member judged and no reading derived (`_shape_verdict`). An alternate they
        pass may still fail on its members (`inadmissible`)."""
        return {
            index: verdict.reason
            for index, alternate in alternates
            if (verdict := self._shape_verdict(alternate)) is not None
            and verdict.reason is not None
        }

    def inadmissible(self, alternates: Sequence[tuple[int, ShapeDraft]]) -> dict[int, str]:
        """Refused alternate indices mapped to their reasons (`inadmissible_reason`)."""
        return {
            index: reason
            for index, alternate in alternates
            if (reason := self.verdict(alternate).reason) is not None
        }

    def twin_alternates(self, alternates: Sequence[tuple[int, ShapeDraft]]) -> list[int]:
        """The indices of the alternates including a registry twin of the elected reading
        that the elected reading does not serve, the cluster's preferred member
        (`EquivalentCluster.preferred`) first, then in `alternates` order."""
        found: list[tuple[bool, int]] = []
        for index, alternate in alternates:
            twins = {
                dcid: cluster
                for dcid, cluster in _registry_twins(self.served_dcids, alternate).items()
                if dcid not in self.served_dcids
            }
            if twins:
                preferred = any(cluster.preferred == dcid for dcid, cluster in twins.items())
                found.append((not preferred, index))
        return [index for _, index in sorted(found, key=lambda item: item[0])]


def inadmissible_reason(pins: QueryPins, elected: ShapeDraft, alternate: ShapeDraft) -> str | None:
    """Return why `alternate` is not a reading of `elected` under `pins`, or `None`.

    The reason opens with its code and a colon: `pin:<axis>`, `specialisation:<axis>`,
    `concept:<axis>`, `default:qualifier` or `cross_population`, where `<axis>` is
    `normalisation`, `qualifier`, `statType`, `residence` (read from a label), a
    constraint property dcid, or `members` where an alternate's bindings bind no value
    and select no member. A registered twin passes for diversion.
    """
    return AlternateJudge(pins, elected).verdict(alternate).reason


def inadmissible_alternates(
    pins: QueryPins, elected: ShapeDraft, alternates: Sequence[tuple[int, ShapeDraft]]
) -> dict[int, str]:
    """Return refused alternate indices mapped to their reasons (`inadmissible_reason`).

    Alternate indices refer to the caller's ``capped_shapes``.
    """
    return AlternateJudge(pins, elected).inadmissible(alternates)


def twin_alternates(
    pins: QueryPins, elected: ShapeDraft, alternates: Sequence[tuple[int, ShapeDraft]]
) -> list[int]:
    """Return the indices of the alternates including a registry twin of the elected
    reading that it does not serve (`AlternateJudge.twin_alternates`).

    Candidate admission adds them whether or not bind nominated them, so an answer lists
    every registered twin on the menu and the registry's preference decides the served
    one. Alternate indices refer to the caller's ``capped_shapes``.
    """
    return AlternateJudge(pins, elected).twin_alternates(alternates)


def offered_alternates(
    pins: QueryPins, elected: ShapeDraft, alternates: Mapping[int, ShapeDraft]
) -> dict[int, ShapeDraft]:
    """Return each alternate as it is offered, by index (`AlternateJudge.offered`): a
    registry twin narrowed to its twin members, with constraint maps matching the elected
    reading first. Return other alternates whole."""
    judge = AlternateJudge(pins, elected)
    return {index: judge.offered(alternate) for index, alternate in alternates.items()}
