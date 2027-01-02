"""Decide whether a nominated alternate is another reading of the quantity the query names.

Code refuses an alternate on the declared axes, else the bind model's nomination stands:

- pin: the query names a value on the axis, and the alternate honours none and differs from the
  elected reading.
- specialisation: a value on an axis the elected reading leaves open.
- concept: a concept-axis value outside the elected one's.
- default: a lower-ranked price basis where none was named.

Registry twins are exempt unless they fail the normalisation pin.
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

_MEASURED_PROPERTY_AXIS = "measuredProperty"

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")

_RESIDENCE_PROPERTIES = ("sdg_urbanisation", "placeOfResidenceClassification")
_RESIDENCE_TOKEN_RE = re.compile(r"\b(?:rural|urban)\b")

_RESIDENCE_LABEL_AXIS = "residence"

_PIN, _SPECIALISATION, _CONCEPT, _DEFAULT, _CROSS_POPULATION = range(5)
_NORMALISATION, _QUALIFIER, _STAT_TYPE, _RESIDENCE, _CONSTRAINT = range(5)

type _Refusal = tuple[int, int, str]


def measure_class(text: str) -> str | None:
    """The measure class a phrase or label names, None for none or more than one. A fallback pattern
    counts only where no other pattern names a class.
    """
    lower = text.lower()
    declarations = get_index().measure_classes
    named = {d.measure_class for d in declarations if not d.fallback and d.pattern.search(lower)}
    if not named:
        named = {d.measure_class for d in declarations if d.fallback and d.pattern.search(lower)}
    return named.pop() if len(named) == 1 else None


def shape_measure_class(shape: ShapeDraft) -> str | None:
    """The measure class the shape's population type names.

    No graph arc separates prevalence, incidence and mortality, and member names are a recall
    sample, so only the population type's name is read.
    """
    if shape.pop_type_name is None:
        return None
    return measure_class(_CAMEL_BOUNDARY_RE.sub(" ", shape.pop_type_name))


_CURRENCY_NAMES: frozenset[tuple[str, ...]] = frozenset(
    tuple(casefolded_words(name))
    for name in (*CURRENCY_ALIASES, *AMBIGUOUS_CURRENCY_NAMES, *ISO_4217_CODES)
    if casefolded_words(name)
)
_LONGEST_CURRENCY_NAME = max(len(name) for name in _CURRENCY_NAMES)


def _price_basis_words(text: str) -> set[str]:
    """The words of a price-basis label outside currency names, since "constant US dollars" names
    the basis "constant" and a unit the user selects separately.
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


# Keyed by label text so the cache retains no index object.
@functools.lru_cache(maxsize=2)
def _price_basis_vocabulary_of(
    qualifier_texts: tuple[tuple[str, tuple[str, ...]], ...],
) -> frozenset[str]:
    return frozenset(
        word
        for label, synonyms in qualifier_texts
        for text in (label, *synonyms)
        for word in _price_basis_words(text)
    )


def _price_basis_vocabulary(measure_index: MeasureIndex) -> frozenset[str]:
    return _price_basis_vocabulary_of(
        tuple(
            (row.label, tuple(row.synonyms))
            for row in measure_index.values
            if row.axis == _QUALIFIER_AXIS
        )
    )


def leaves_price_basis_unread(phrases: Iterable[str], *, operation_phrases: Iterable[str]) -> bool:
    """Whether a dropped qualifier phrase uses a price-basis word the matcher did not read.

    The query may then have named a price basis that no match records, so no default reading is
    imposed. "At 2015 base-year prices" counts, "in US dollars" does not.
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
    """What the query and bind step say about the reading an alternate must keep.

    `normalisation` has strong signals only, which a pin reads, and `normalisation_framing` loose
    ones too, which an alternate may honour. A span in `qualifier_readings` ("PPP") pins the price
    basis only when the elected shape includes that reading. Properties in `engine_authored` narrow
    the elected reading but count as unnamed. A member must apply a value of `stray_values`, which
    the request named on a slot the elected shape lacks. Every axis not in `open_axes` is closed.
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
    """Read the pins of one leg."""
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
    if first == second:
        return True
    measure_index = get_measure_index()
    if not any(axis.axis == _MEASURED_PROPERTY_AXIS for axis in measure_index.axes):
        return False
    on_axis = {row.dcid for row in measure_index.values if row.axis == _MEASURED_PROPERTY_AXIS}
    return first in on_axis and second in on_axis


def is_cross_population_false_friend(elected: ShapeDraft, alternate: ShapeDraft) -> bool:
    """Whether population type, measured property and role structure all differ.

    Any one alone can mark a valid variant, such as a rate and its count. With all three different
    only label wording links them.
    """
    return (
        elected.pop_type_dcid != alternate.pop_type_dcid
        and elected.meas_prop_dcid != alternate.meas_prop_dcid
        and is_role_bearing(elected) != is_role_bearing(alternate)
    )


def _registry_twins(
    served_dcids: Collection[str], alternate: ShapeDraft
) -> dict[str, EquivalentCluster]:
    """The alternate's members that share a twin cluster with another member of the elected reading.

    Members are compared one by one because a shape may include members outside the cluster.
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
    """Read a member. One with no constraint arcs takes its residence from `label`."""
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


# Index-sourced member readings by index id, then row dcids, since two shapes of one five-tuple can
# read different rows. A finaliser drops an index's entry before its id can be reused.
_index_members_cache: dict[int, dict[tuple[str, ...], tuple[_Member, ...]]] = {}


def _index_members(rows: Sequence[StatVarRow], index: CodeIndex) -> tuple[_Member, ...]:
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
    """An alternate as a question electing it reads it. `named` has the properties its bindings
    name.
    """

    shape: ShapeDraft
    bindings: tuple[SlotBindingDraft, ...]
    role_keys: RoleKeys
    named: frozenset[str]


def _selects_no_member(reading: DerivedReading) -> str:
    bound = sorted(bound_values_from_bindings(reading.bindings))
    axis = bound[0] if bound else "members"
    return f"pin:{axis}: the alternate's own bindings select no member of its shape"


@dataclass(frozen=True)
class _Verdict:
    """An alternate's first refusal, or None, and the members that pass the per-member axes. A
    shape-level refusal judges no member.
    """

    reason: str | None
    passing: tuple[_Member, ...]
    twin: bool = False


class AlternateJudge:
    """One elected reading under one leg's pins, judged against any number of alternates.

    Verdicts are memoised on object identity, since distinct shapes can share a `shape_id`, and each
    entry holds its shape so the id is not reused. `derive` gives an alternate's `DerivedReading`,
    the reason to refuse it, or None for a shape excluded from the menu. An alternate passes when
    any member passes.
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
        # Beside an election that fails the materialise gate's rule, an alternate of the elected
        # class is no further from the request, and the gate refuses answers that rest on such
        # readings alone.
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
        """This judge with `derive`, sharing its members and verdicts. `derive` reads the part's
        state, so only the caller holds the two together.
        """
        judge = copy.copy(self)
        judge.derive = derive
        return judge

    def _serving_query(self, shape: ShapeDraft) -> FamilyQuery:
        declared = {slot.property_dcid for slot in shape.slot_keys if slot.property_dcid}
        bindings = [
            binding
            for binding in self.pins.bindings
            if binding.property_dcid is None or binding.property_dcid in declared
        ]
        role_keys = self._role_keys(shape)
        return shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)

    def members(self, shape: ShapeDraft) -> tuple[tuple[_Member, ...], bool]:
        """The shape's members and whether they came from the index. A shape with no member facts
        reads as one stand-in.

        Only a lone member reads residence from the shape's label, since a larger shape's label
        comes from whichever member recall ranked first.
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
                # A residence read from a label belongs to this shape, so only constrained rows
                # reuse the cache.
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
        """The members of `reading.shape` its bindings select.

        On an incomplete family a bound value that no known member includes reads open, and where no
        member has every bound value together all are selected for the walk to settle. A whole
        population in that state selects none.
        """
        # Imported here to break the cycle through `phase_rank_bind`.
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
        """The verdict of the shape-level checks with no member judged, or None where the members
        decide.
        """
        quantity = self._quantity_refusal(alternate)
        # A twin passes through its twin members alone, so the offered members use the registered
        # encoding of the elected reading.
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
        """The materialise gate's quantity rule, applied as a pin."""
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
        # Any denominator arc makes the alternate a quotient of the elected level, but a `series`
        # ratio only when its numerator measures that level. Education spending over GDP does not
        # divide a count of schools, and an `other` alternate states no denominator.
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
        """Refuse a lower-ranked price basis of the elected family while that axis is closed.

        A two-reading span ("PPP") counts when either shape includes its measure reading, so "GDP
        PPP" keeps a PPP alternate beside a nominal election.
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
        """Refuse a member that applies none of the values the bind drafted on `prop`, by the same
        rule the ledger judges answers.
        """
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
        """The shape a registry twin of the elected reading is offered through, narrowed to its twin
        members. Every other alternate is offered whole.

        Narrowing one would change the slots one value fills, and its bindings are settled on the
        whole shape.
        """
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
        verdict = self._shape_verdict(alternate)
        return verdict is not None and verdict.twin

    def shape_inadmissible(self, alternates: Sequence[tuple[int, ShapeDraft]]) -> dict[int, str]:
        """The refusals of the shape-level checks alone. An alternate they pass may still fail on
        its members.
        """
        return {
            index: verdict.reason
            for index, alternate in alternates
            if (verdict := self._shape_verdict(alternate)) is not None
            and verdict.reason is not None
        }

    def inadmissible(self, alternates: Sequence[tuple[int, ShapeDraft]]) -> dict[int, str]:
        return {
            index: reason
            for index, alternate in alternates
            if (reason := self.verdict(alternate).reason) is not None
        }

    def twin_alternates(self, alternates: Sequence[tuple[int, ShapeDraft]]) -> list[int]:
        """Alternates including a registry twin that the elected reading does not serve, the
        cluster's preferred member first.
        """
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
    """Why `alternate` is not a reading of `elected` under `pins`, or None.

    The reason opens with its code and a colon: `pin:<axis>`, `specialisation:<axis>`,
    `concept:<axis>`, `default:qualifier` or `cross_population`.
    """
    return AlternateJudge(pins, elected).verdict(alternate).reason


def inadmissible_alternates(
    pins: QueryPins, elected: ShapeDraft, alternates: Sequence[tuple[int, ShapeDraft]]
) -> dict[int, str]:
    return AlternateJudge(pins, elected).inadmissible(alternates)


def twin_alternates(
    pins: QueryPins, elected: ShapeDraft, alternates: Sequence[tuple[int, ShapeDraft]]
) -> list[int]:
    """Alternates including a registry twin the elected reading does not serve.

    Admission adds them whether or not bind nominated them, so the registry's preference decides the
    served one.
    """
    return AlternateJudge(pins, elected).twin_alternates(alternates)


def offered_alternates(
    pins: QueryPins, elected: ShapeDraft, alternates: Mapping[int, ShapeDraft]
) -> dict[int, ShapeDraft]:
    judge = AlternateJudge(pins, elected)
    return {index: judge.offered(alternate) for index, alternate in alternates.items()}
