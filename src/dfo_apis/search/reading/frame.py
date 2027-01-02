"""The frame: what one part of a question asks, each field with who stated it.

Built in two passes, and complete before bind: `door_frame` takes the request's fields, and the
fields that need the recalled shapes' vocabularies (a phrase's codes are read per vocabulary) follow
after recall. A field the question leaves unstated takes a default, marked `stated_by="default"`. A
described dataset resolves without recall or bind and builds no frame.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.search.models.request import (
    Operation,
    SourceMention,
)
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.vocab import (
    EntryPath,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierReadings,
    QualifierTie,
)
from dfo_apis.search.reading.matches.quantity import (
    NamedDenominator,
    NamedNormalisation,
    QuantityRequirement,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.scope.sources import SourceScope
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)

if TYPE_CHECKING:
    from search.engine.region.place_set import PlaceSet

type StatedBy = Literal["caller", "extraction", "reader", "default"]
"""`reader` is a code reader over the request's words."""

type Direction = Literal["origin", "destination", "both", "undirected"]
"""`both` is a self-flow; `undirected` is a place named with no axis."""

type FrameReading = Literal["default", "members"]
"""`default` is the set's node where it has one, else its members."""

type FrameWindow = Literal["all", "latest"] | TimeWindow
type UnresolvedKind = Literal["direction", "span", "group_reading"]

_DEFAULT_STAT_TYPE = "measuredValue"
_DEFAULT_FORM = "level"
_PRICE_BASIS_PROPERTY = "measurementQualifier"


class _FrameModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Stated[T](_FrameModel):
    """A frame value and who stated it."""

    value: T
    stated_by: StatedBy


class FramePlace(_FrameModel):
    """One place the part names, keyed by the request's text for it."""

    name: str = Field(description="the request's text for the place")
    stated_by: StatedBy = Field(description="who named the place")
    direction: Direction = Field(description="the flow axis the place is named on")
    direction_stated: bool = Field(
        description=(
            "whether the request's words give the place its direction; a role read off "
            "the measure, as in a possessive, states none"
        )
    )
    reading: FrameReading = Field(description="the reading asked of the place")
    pin: str | None = Field(
        default=None, description="the dcid the caller pinned for the place, when it gave one"
    )
    dcids: tuple[str, ...] = Field(
        default=(),
        description=(
            "the places the name stands for under its reading, once resolved; empty before "
            "place resolution and for a name that did not resolve"
        ),
    )


class VocabularyCodes(_FrameModel):
    """The codes the part's words match in one recalled vocabulary."""

    vocabulary: tuple[str, ...] = Field(
        description="the vocabulary's constraint properties, sorted"
    )
    codes: tuple[str, ...] = Field(description="the code dcids matched, in match order")


class SlotDefault(_FrameModel):
    """The value a constraint slot takes where the question names none."""

    property: str
    value: str
    stated_by: Literal["default"] = "default"


class FrameMeasure(_FrameModel):
    """What the part measures, as the recalled vocabularies read its words."""

    codes: Stated[tuple[VocabularyCodes, ...]] = Field(
        description="the codes the words match, per recalled vocabulary"
    )
    measure_class: Stated[str] | None = Field(
        default=None,
        description="the measure class a word names (prevalence, incidence, mortality)",
    )
    stat_type: Stated[str] = Field(
        description="the statType: measuredValue unless a measure word states another"
    )
    dropped: Stated[tuple[str, ...]] = Field(
        description="the qualifier phrases the door dropped from the variable"
    )
    slot_defaults: tuple[SlotDefault, ...] = Field(
        default=(),
        description="the declared default of each constraint slot the recalled shapes hold",
    )


class FrameNormalisation(_FrameModel):
    """The form the part asks its measure in."""

    form: Stated[tuple[str, ...]] = Field(
        description=(
            "the normalisations the words name (per_person, per_head_base, per_area, rate, "
            "share), sorted; level when they name none"
        )
    )
    denominator: Stated[str] | None = Field(
        default=None,
        description=(
            "the denominator the words name, as the quantity read chose it: a base the "
            "eligible shapes divide by under its graph name, else the words that name it; "
            "None when the words name none"
        ),
    )


class Unresolved(_FrameModel):
    """Something the frame could not settle, with its possible readings."""

    kind: UnresolvedKind = Field(
        description=(
            "direction: a place named with no axis on a question a recalled shape gives "
            "roles; span: words that match two or more codes, or a code and a measure "
            "value; group_reading: a set holding both a node and members, read by default"
        )
    )
    subject: str = Field(description="the place name or the words")
    readings: tuple[str, ...] = Field(description="the readings the subject admits")


class Frame(_FrameModel):
    """What one part asks.

    `variable`, `places`, `window`, `unit`, `sources`, `operations`, `open_roles` and
    `price_basis` are door-time. `measure`, `normalisation` and `unresolved` are set after
    recall (`with_recall`). A place's `dcids` and resolved reading are set then too.
    """

    variable: Stated[str]
    places: tuple[FramePlace, ...] = ()
    window: Stated[FrameWindow]
    unit: Stated[str | IdentityUnitRequest] | None = Field(
        default=None,
        description="the unit request, as the request's phrase",
    )
    sources: Stated[tuple[SourceMention, ...]] | None = Field(
        default=None, description="the sources the part names or excludes, when it names any"
    )
    operations: Stated[tuple[Operation, ...]]
    open_roles: Stated[tuple[RoleAxis, ...]] = Field(
        description="the flow axes asked member by member, sorted"
    )
    price_basis: Stated[str | None] = Field(
        description=(
            "the measurementQualifier the words name; None stated by default reads the "
            "dataset's declared default reading"
        )
    )
    measure: FrameMeasure | None = None
    normalisation: FrameNormalisation | None = None
    unresolved: tuple[Unresolved, ...] = ()

    def directions(self, undirected_axis: RoleAxis | None = None) -> list[Direction]:
        """A place named without a direction reads on `undirected_axis` where given."""
        return [
            undirected_axis
            if place.direction == "undirected" and undirected_axis is not None
            else place.direction
            for place in self.places
        ]

    def asked_directions(self, undirected_axis: RoleAxis | None = None) -> list[Direction]:
        """Each flow axis the part asks about, from places, `open_roles` and operations, so that a
        ranking asks about the destination as "US aid to Kenya" does.
        """
        flows: list[Direction] = [
            op.over
            for op in self.operations.value
            if op.over == "origin" or op.over == "destination"
        ]
        return [*self.directions(undirected_axis), *self.open_roles.value, *flows]

    @property
    def window_defaulted(self) -> bool:
        return self.window.stated_by == "default"


def _language(door: EntryPath) -> StatedBy:
    return "extraction" if door == "raw_text" else "caller"


def _reader(door: EntryPath) -> StatedBy:
    return "reader" if door == "raw_text" else "caller"


def _direction(roles: Sequence[DoorRole]) -> Direction:
    axes = {role.axis for role in roles}
    if not axes:
        return "undirected"
    if len(axes) == 2:
        return "both"
    return next(iter(axes))


def _window(date_request: DateRequest | None, stated_by: StatedBy) -> Stated[FrameWindow]:
    if date_request is None:
        return Stated[FrameWindow](value="all", stated_by="default")
    if date_request.latest:
        return Stated[FrameWindow](value="latest", stated_by=stated_by)
    if (window := date_request.window) is None:
        return Stated[FrameWindow](value="all", stated_by="default")
    return Stated[FrameWindow](value=window, stated_by=stated_by)


def _stated_operations(
    operations: Iterable[Operation], stated_by: StatedBy
) -> Stated[tuple[Operation, ...]]:
    return Stated[tuple[Operation, ...]](value=tuple(operations), stated_by=stated_by)


def _stated_open_roles(
    open_roles: Iterable[RoleAxis], stated_by: StatedBy
) -> Stated[tuple[RoleAxis, ...]]:
    return Stated[tuple[RoleAxis, ...]](value=tuple(sorted(set(open_roles))), stated_by=stated_by)


def _default_price_basis() -> Stated[str | None]:
    return Stated[str | None](value=None, stated_by="default")


def door_frame(
    *,
    door: EntryPath,
    variable: str,
    entities: Sequence[str],
    entity_roles: Mapping[str, Sequence[DoorRole]],
    member_entities: Collection[str],
    pins: Mapping[str, str],
    date_request: DateRequest | None,
    unit_text: str | None,
    scope: SourceScope | None,
    operations: Sequence[Operation],
    open_axes: Collection[RoleAxis],
) -> Frame:
    """The door-time frame of a part posted on the raw_text or parsed door.

    `pins` maps a name to the caller's pinned dcid. `open_axes` includes the operations' axes.
    """
    language = _language(door)
    places = tuple(
        FramePlace(
            name=name,
            stated_by=language,
            direction=_direction(entity_roles.get(name, ())),
            direction_stated=any(role.stated for role in entity_roles.get(name, ())),
            reading="members" if name in member_entities else "default",
            pin=pins.get(name),
        )
        for name in dict.fromkeys(entities)
    )
    return Frame(
        variable=Stated[str](value=variable, stated_by=language),
        places=places,
        window=_window(date_request, language),
        unit=(
            None
            if unit_text is None
            else Stated[str | IdentityUnitRequest](value=unit_text, stated_by=_reader(door))
        ),
        sources=(
            None
            if scope is None
            else Stated[tuple[SourceMention, ...]](value=scope.mentions, stated_by=_reader(door))
        ),
        operations=_stated_operations(operations, language),
        open_roles=_stated_open_roles(open_axes, language),
        price_basis=_default_price_basis(),
    )


def _stat_type(variable: str) -> Stated[str]:
    text = variable.lower()
    for declaration in get_index().stat_type_words:
        if declaration.pattern.search(text):
            return Stated[str](value=declaration.stat_type, stated_by="reader")
    return Stated[str](value=_DEFAULT_STAT_TYPE, stated_by="default")


def _normalisation(
    requirement: QuantityRequirement,
    stated_form: NamedNormalisation | None,
    denominator: NamedDenominator | None,
    *,
    posted_by: StatedBy,
) -> FrameNormalisation:
    """The forms the quantity requirement names, else a level.

    A form a wording pattern names is stated by the reader; a posted form and base by whoever stated
    the part.
    """
    named = tuple(sorted(requirement.named))
    if not named:
        form = Stated[tuple[str, ...]](value=(_DEFAULT_FORM,), stated_by="default")
    else:
        stated_by: StatedBy = "reader" if stated_form is None else posted_by
        form = Stated[tuple[str, ...]](value=named, stated_by=stated_by)
    base = (
        None
        if denominator is None
        else Stated[str](
            value=denominator.base_words if denominator.ref is None else denominator.ref.label,
            stated_by=posted_by,
        )
    )
    return FrameNormalisation(form=form, denominator=base)


def _price_basis(matches: Iterable[QualifierMatch]) -> Stated[str | None]:
    named = {match.code_dcid for match in matches if match.code_system == _PRICE_BASIS_PROPERTY}
    if len(named) == 1:
        return Stated[str | None](value=named.pop(), stated_by="reader")
    return _default_price_basis()


def _unresolved(
    places: Sequence[FramePlace],
    place_sets: Mapping[str, PlaceSet],
    *,
    role_bearing: bool,
    ties: Iterable[QualifierTie],
    readings: Iterable[QualifierReadings],
) -> tuple[Unresolved, ...]:
    unresolved: list[Unresolved] = []
    if role_bearing:
        unresolved.extend(
            Unresolved(kind="direction", subject=place.name, readings=("origin", "destination"))
            for place in places
            if place.direction == "undirected" and place.name in place_sets
        )
    unresolved.extend(
        Unresolved(
            kind="span",
            subject=tie.matched_text,
            readings=tuple(dict.fromkeys(row.code_dcid for row in tie.rows)),
        )
        for tie in ties
    )
    unresolved.extend(
        Unresolved(
            kind="span",
            subject=reading.matched_text,
            readings=(reading.code.code_dcid, reading.measure.code_dcid),
        )
        for reading in readings
    )
    unresolved.extend(
        Unresolved(kind="group_reading", subject=name, readings=("node", "members"))
        for name, place_set in place_sets.items()
        if place_set.node is not None and place_set.members and place_set.reading == "default"
    )
    return tuple(unresolved)


def with_recall(
    frame: Frame,
    *,
    dropped_phrases: Sequence[str],
    matches: Mapping[frozenset[str], Sequence[QualifierMatch]],
    ties: Iterable[QualifierTie],
    readings: Iterable[QualifierReadings],
    requirement: QuantityRequirement,
    stated_form: NamedNormalisation | None = None,
    named_denominator: NamedDenominator | None = None,
    measure_class: str | None,
    place_sets: Mapping[str, PlaceSet],
    role_bearing: bool,
    slot_defaults: Iterable[SlotDefault],
) -> Frame:
    """`frame` completed after recall, leaving out the dropped phrases."""
    places = tuple(
        place
        if (place_set := place_sets.get(place.name)) is None
        else place.model_copy(update={"reading": place_set.reading, "dcids": place_set.dcids()})
        for place in frame.places
    )
    operation_phrases = {operation.phrase for operation in frame.operations.value}
    measure = FrameMeasure(
        codes=Stated[tuple[VocabularyCodes, ...]](
            value=tuple(
                VocabularyCodes(
                    vocabulary=tuple(sorted(vocabulary)),
                    codes=tuple(dict.fromkeys(match.code_dcid for match in vocabulary_matches)),
                )
                for vocabulary, vocabulary_matches in matches.items()
            ),
            stated_by="reader",
        ),
        measure_class=(
            None if measure_class is None else Stated[str](value=measure_class, stated_by="reader")
        ),
        stat_type=_stat_type(frame.variable.value),
        dropped=Stated[tuple[str, ...]](
            value=tuple(phrase for phrase in dropped_phrases if phrase not in operation_phrases),
            stated_by=frame.variable.stated_by,
        ),
        slot_defaults=tuple(slot_defaults),
    )
    return frame.model_copy(
        update={
            "places": places,
            "measure": measure,
            "normalisation": _normalisation(
                requirement,
                stated_form,
                named_denominator,
                posted_by=frame.variable.stated_by,
            ),
            "price_basis": _price_basis(
                match for vocabulary_matches in matches.values() for match in vocabulary_matches
            ),
            "unresolved": _unresolved(
                places, place_sets, role_bearing=role_bearing, ties=ties, readings=readings
            ),
        }
    )
