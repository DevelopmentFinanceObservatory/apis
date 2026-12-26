"""The op-spec schema: the closed verb set every toolkit tool call expands into.

Nine verbs, closed at the `Verb` enum: `aggregate`, `compare`, `growth`,
`rank`, `share_of`, `join`, `filter`, `sum_of`, and `quotient_of`. Each verb is
its pydantic model with `frame_ref` plus that verb's keyword-only
parameters. Every model uses `extra="forbid"` and Pydantic's
`BaseModel.__init__` refuses positional arguments. `OpSpec` unions
the nine, discriminated on `verb`, so parsing a verb outside the closed set
(or a positional call, or an unknown key) refuses at parse time rather than
reaching an engine.

Per-verb parameter *content* is minimal here. Each verb's
correctness policy (aggregate's null-skip rule, share_of's coverage-match
rule, and so on) belongs to that verb's implementation, not to this
schema. This schema locks the outer shape: the verb field, the
keyword-only/no-positional/no-unknown-key discipline, and the one piece of
parameter vocabulary shared across verbs today -- `filter`'s row-value
predicates, closed to `OrderedThresholdPredicate`, `CategoryMatchPredicate` and
`PlaceLevelPredicate`.

`frame_ref` is `dfo_analysis_engine.spec.frame_ref.FrameRef`: one pair type,
`{spec_id, content_version}`, naming either a Datasets snapshot or a prior
toolkit result -- see that model's docstring for the two families it
accepts.

A period can be stated as rolling. The op-spec keeps the literal period
(`window_start`, `window_end`, a threshold's `value`), which is all an engine
reads, and a `rolling` overlay beside it says how that literal follows the
latest period of the data: `RollingRef` on a window bound of `growth` or
`rank` (`WindowRolling`) and on a `time_period` threshold of `filter`. The
overlay is hashed with the literals, so a rolling call and a fixed call over
the same periods compute the same rows under different `ops_` ids. Nothing in
this module reads a frame. Whoever builds the call resolves the latest period
and writes the literals.

An offset, in `RollingRef` and in `RelativeYear`, counts periods at the frame's
grain: one year on an annual frame, one quarter on a quarterly one.
`RelativeYear` is named for the annual frames most data has. A `growth` or
`rank` window takes annual bounds only (`Year`), so a relative bound there
filled from a month or a quarter, such as `2024-06`, is refused.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Literal, NotRequired, Self, TypedDict, get_args

from dfo_frame_grammar import ANCHOR_RULE, shift_period
from dfo_frame_grammar.grammar import (
    TIME_PERIOD_COLUMN,
    DeflationBasis,
    UnitCell,
    UnitRequest,
    unit_cell_from_json,
    validate_time_period,
)
from dfo_frame_grammar.grammar import ComposedUnit as ComposedUnitCell
from dfo_frame_grammar.grammar import StatVarPart as StatVarPartCell
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    PlainSerializer,
    PlainValidator,
    SerializerFunctionWrapHandler,
    Tag,
    TypeAdapter,
    WithJsonSchema,
    field_validator,
    model_serializer,
    model_validator,
    with_config,
)

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.hashed_fields import HASHED_WHEN_SET
from dfo_analysis_engine.spec.rolling import (
    ANCHOR_KEY_PATTERN,
    canonical_bindings,
    canonical_keys,
    canonical_levels,
    canonical_strict_levels,
    population_order,
)
from dfo_analysis_engine.vocabulary.place_type import PlaceLevel
from dfo_analysis_engine.vocabulary.units import unit_json

_MAX_COLUMN_NAME_CHARS = 200
_MAX_CATEGORY_VALUE_CHARS = 500
_MAX_AGGREGATION_NAME_CHARS = 64
# The longest period the frame grammar accepts is a day-grain span,
# YYYY-MM-DD/YYYY-MM-DD, so an interval operand at any grain reaches the
# filter's typed interval refusal.
_MAX_ORDERED_THRESHOLD_STRING_CHARS = 21
MAX_RANK_LIMIT = 1000
# The furthest a rolling period can sit behind the latest one, since the frame
# grammar's years run from 0000 to 9999.
MIN_ROLLING_OFFSET = -9999


class Verb(StrEnum):
    """The closed verb set of nine. No synonym, no free-text escape hatch."""

    AGGREGATE = "aggregate"
    COMPARE = "compare"
    GROWTH = "growth"
    RANK = "rank"
    SHARE_OF = "share_of"
    JOIN = "join"
    FILTER = "filter"
    SUM_OF = "sum_of"
    QUOTIENT_OF = "quotient_of"


class RollingRef(BaseModel):
    """A period stated relative to the latest period of the data.

    `anchor` names the reference period. `latest` is the only one. `offset`
    counts whole periods from it, 0 for the latest period itself and -5 for
    five periods earlier. `rule` names how the latest period is chosen:
    `half1`, the value of `dfo_frame_grammar.ANCHOR_RULE`, is the newest
    period that at least half of the time series have data for. Another rule is another string
    here, and so another `ops_` id.
    """

    model_config = ConfigDict(extra="forbid")

    anchor: Literal["latest"]
    offset: int = Field(strict=True, ge=MIN_ROLLING_OFFSET, le=0)
    rule: Literal["half1"]


class ParameterInvalid(ValueError):
    """A request or stored op-spec parameter at `at`, such as `window_start` or
    `predicates.0.value`, that one of this module's models or rules refuses with
    `error`."""

    def __init__(self, at: str, error: Exception) -> None:
        self.at = at
        self.error = error
        super().__init__(f"{at}: {error}")


# The offset of a `RelativeYear`, as the model and a tool's listing describe it.
_RELATIVE_OFFSET_DESCRIPTION = (
    "Periods back from the latest period of the data, at the frame's grain: one year on an "
    "annual frame, one quarter on a quarterly one. 0 is the latest period itself."
)


class RelativeYear(BaseModel):
    """A period given as its distance from the latest period of the data, in
    periods at the frame's grain: on an annual frame 0 is the latest year and
    -9 the year nine years before it, and on a quarterly frame -1 is the
    quarter before the latest. It is the frame grammar's relative-period form
    `{anchor: "latest", offset: n}`, which states no rule.

    A request states one in place of a window bound or a `time_period`
    threshold (`OpSpecRequest`). The analysis door lifts it into the op-spec's
    `rolling` overlay (`as_rolling_ref`) and fills the literal year from the
    tree's latest year, so the `OpSpec` an engine runs contains none.
    """

    model_config = ConfigDict(extra="forbid")

    anchor: Literal["latest"]
    offset: int = Field(
        strict=True, ge=MIN_ROLLING_OFFSET, le=0, description=_RELATIVE_OFFSET_DESCRIPTION
    )

    def as_rolling_ref(self) -> RollingRef:
        """The overlay entry that follows this year: its offset under `ANCHOR_RULE`."""
        return RollingRef(anchor="latest", offset=self.offset, rule=ANCHOR_RULE)


# A `RelativeYear` as a tool lists it: the model's schema without its titles, and a
# description saying where it is taken, since a verb called alone (`calls.call_verb`)
# refuses it.
_RELATIVE_YEAR_SCHEMA = {
    "type": "object",
    "description": (
        "A period relative to the latest period of the data. Only an analysis request "
        "takes it, filling it from the latest period of the tree's data; a verb called "
        "on its own refuses it, so state a calendar year there."
    ),
    "properties": {
        "anchor": {"const": "latest", "type": "string"},
        "offset": {
            "type": "integer",
            "minimum": MIN_ROLLING_OFFSET,
            "maximum": 0,
            "description": _RELATIVE_OFFSET_DESCRIPTION,
        },
    },
    "required": ["anchor", "offset"],
    "additionalProperties": False,
}
ListedRelativeYear = Annotated[RelativeYear, WithJsonSchema(_RELATIVE_YEAR_SCHEMA)]
# A `RelativeYear` as a `growth` or `rank` window bound, which takes a year alone.
_RELATIVE_WINDOW_YEAR_SCHEMA = {
    **_RELATIVE_YEAR_SCHEMA,
    "description": (
        f"{_RELATIVE_YEAR_SCHEMA['description']} A growth or rank window takes annual bounds "
        "only: over data whose latest period is a month or a quarter, such as 2024-06, the "
        "filled bound is no calendar year and the step is refused."
    ),
}
Year = Annotated[str, Field(pattern=r"^[0-9]{4}$")]
# A window bound: a calendar year, or one relative to the latest year.
WindowYear = Year | Annotated[RelativeYear, WithJsonSchema(_RELATIVE_WINDOW_YEAR_SCHEMA)]


class RootPopulation(BaseModel):
    """The time series of one root dataset that count towards the latest period.

    `spec_id` names the dataset, with no `content_version`, so the value
    stays valid on newer data. `bindings` narrows its time series, each column to the
    values kept. Empty keeps every time series. `levels` limits a place-type column,
    such as `observationAbout_type`, to one level of place, such as `Country`,
    as a `place_level` predicate does. It is written only when set.
    """

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(pattern=r"^spec_[0-9a-f]{32}$")
    bindings: Annotated[
        dict[
            Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)],
            Annotated[
                tuple[
                    Annotated[str, Field(min_length=1, max_length=_MAX_CATEGORY_VALUE_CHARS)], ...
                ],
                Field(min_length=1),
            ],
        ],
        AfterValidator(canonical_bindings),
    ] = Field(default_factory=dict)
    levels: Annotated[
        dict[Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)], PlaceLevel],
        AfterValidator(canonical_levels),
        HASHED_WHEN_SET,
    ] = Field(default_factory=dict)
    strict_levels: Annotated[
        tuple[Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)], ...],
        AfterValidator(canonical_strict_levels),
        HASHED_WHEN_SET,
    ] = ()

    @model_validator(mode="after")
    def _strict_levels_are_held(self) -> RootPopulation:
        unknown = sorted(set(self.strict_levels) - set(self.levels))
        if unknown:
            raise ValueError(f"strict_levels name columns without a level: {unknown!r}")
        return self

    @model_serializer(mode="wrap")
    def _without_unset_levels(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Leave `levels` out of every dump while it is empty, so a population
        without one is spelled, ordered and compared as `{spec_id, bindings}` alone."""
        dumped = handler(self)
        if not dumped["levels"]:
            del dumped["levels"]
        if not dumped["strict_levels"]:
            del dumped["strict_levels"]
        return dumped


class PairingPopulation(BaseModel):
    """The time series a keyed verb (`share_of` or `quotient_of` with
    `denominator_by`, `join` with `join_keys`) pairs key by key.

    `pair` lists the populations of the verb's two sides, left then right,
    each flat or pairing. `keys` maps each key column of the left side's frame
    to the right side's column containing the same entities, as the verb's
    arguments state them (`dfo_analysis_engine.spec.rolling.anchor_populations`).
    """

    model_config = ConfigDict(extra="forbid")

    # The advertised schema gives a side's populations as plain objects, since a
    # recursive schema keeps every tool schema that has a population from
    # being inlined. The compiler writes the value, and validation has its shape.
    pair: Annotated[
        tuple[Populations, Populations],
        WithJsonSchema(
            {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "array", "minItems": 1, "items": {"type": "object"}},
                "description": "The populations of the left side, then of the right side.",
            }
        ),
    ]
    keys: Annotated[
        dict[
            Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)],
            Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)],
        ],
        Field(min_length=1),
        AfterValidator(canonical_keys),
    ]


def _population_kind(value: object) -> str:
    """`pair` for a pairing population, as a JSON object or a model, else `root`."""
    if isinstance(value, PairingPopulation) or (isinstance(value, Mapping) and "pair" in value):
        return "pair"
    return "root"


Population = Annotated[
    Annotated[RootPopulation, Tag("root")] | Annotated[PairingPopulation, Tag("pair")],
    Discriminator(_population_kind),
]


def _canonical_populations(populations: tuple[Population, ...]) -> tuple[Population, ...]:
    """`populations` in its one spelling (`dfo_analysis_engine.spec.rolling`): flat entries
    ordered by `spec_id`, then pairings, each by its RFC 8785 bytes, with an
    entry stated twice kept once."""
    keyed = {
        population_order(population.model_dump(mode="json")): population
        for population in populations
    }
    return tuple(keyed[key] for key in sorted(keyed))


# The populations the latest period is taken over: one `RootPopulation` for
# each root dataset of the recipe a rolling call belongs to, and one
# `PairingPopulation` for each keyed verb whose two sides both count. The
# caller builds it, since a call on one branch of a recipe cannot see the other
# roots, and every rolling call of one recipe includes the same value.
# `_canonical_populations` gives it one spelling, so the same populations hash
# the same however they were listed.
Populations = Annotated[
    tuple[Population, ...], Field(min_length=1), AfterValidator(_canonical_populations)
]
PairingPopulation.model_rebuild()


class WindowRolling(BaseModel):
    """Which bounds of a `growth` or `rank` window are rolling.

    `window_start` and `window_end` each contain the `RollingRef` governing the
    op-spec's literal of the same name, and at least one is set. `population`
    lists the populations the latest period is taken over.
    """

    model_config = ConfigDict(extra="forbid")

    window_start: Annotated[RollingRef | None, HASHED_WHEN_SET] = None
    window_end: Annotated[RollingRef | None, HASHED_WHEN_SET] = None
    population: Populations

    @model_validator(mode="after")
    def _names_a_rolling_bound(self) -> WindowRolling:
        if self.window_start is None and self.window_end is None:
            raise ValueError("rolling must name window_start, window_end, or both")
        return self


class FilterRolling(BaseModel):
    """The populations the latest period is taken over, for a `filter` whose
    predicates contain a rolling threshold."""

    model_config = ConfigDict(extra="forbid")

    population: Populations


def _implied_anchor(literal: str, ref: RollingRef) -> str:
    """The latest period `literal` stands for under `ref`: `literal` moved
    forward by the periods `ref.offset` puts it behind. `shift_period` refuses
    a span, and a day at any offset but 0."""
    return shift_period(literal, -ref.offset)


def _check_window_rolling(
    rolling: WindowRolling | None,
    *,
    window_start: str | RelativeYear | None,
    window_end: str | RelativeYear | None,
) -> None:
    """Refuse an overlay on a bound the op-spec does not state, and two rolling
    bounds whose literals are not the same latest period at their offsets:
    `window_start` must be `shift_period(window_end, start.offset - end.offset)`."""
    if rolling is None:
        return
    anchors: set[str] = set()
    for name, literal, ref in (
        ("window_start", window_start, rolling.window_start),
        ("window_end", window_end, rolling.window_end),
    ):
        if ref is None:
            continue
        if literal is None:
            raise ValueError(f"rolling.{name} is set, but {name} is not")
        check_relative_bound(name, literal, ref)
        if isinstance(literal, str):
            anchors.add(_implied_anchor(literal, ref))
    if len(anchors) > 1:
        raise ValueError(
            "window_start and window_end disagree with their rolling offsets: "
            f"they imply the latest periods {sorted(anchors)}"
        )


def check_relative_bound(name: str, literal: object, ref: RollingRef | None) -> None:
    """Refuse a window bound `name` that is a `RelativeYear` and is also governed by
    the rolling overlay's `ref`: a relative bound follows the latest year by itself.

    Raises:
        ParameterInvalid: at `rolling.<name>`, when `literal` is relative and `ref`
            is set.
    """
    if ref is not None and isinstance(literal, RelativeYear):
        raise ParameterInvalid(
            f"rolling.{name}", ValueError(f"must be unset, since {name} is relative")
        )


def _window_order(start: str | RelativeYear | None, end: str | RelativeYear | None) -> int | None:
    """How many periods `end` lies after `start`: years between two calendar
    years, and periods at the frame's grain between two relative bounds. `None`
    when that is unknown here: a bound is unset, or one is a year and the other
    relative."""
    if isinstance(start, RelativeYear) and isinstance(end, RelativeYear):
        return end.offset - start.offset
    if isinstance(start, str) and isinstance(end, str):
        return int(end) - int(start)
    return None


class _OrderedThreshold[V: float | str | RelativeYear](BaseModel):
    """`column <op> value` over an ordered column: `value >= 1_000_000`, or
    `time_period >= "2015"`, comparing the period string lexically against
    `time_period`'s zero-padded `YYYY`/`YYYY-MM`/`YYYY-MM-DD` forms,
    which sort in true chronological order at every grain. A coarser period
    compares at its start, not its span, so a `"2015"` row satisfies
    `gt "2014"` but fails `gte "2015-06"`.

    `value` is a number against the numeric `value` column, or a string
    against `time_period` or any other column. A string against
    `time_period` must be a well-formed period string, checked here ahead
    of the engine. A string against any other column passes op-spec
    validation unchecked and reaches the engine's type check instead.

    `rolling` marks a `time_period` threshold as following the latest period:
    `value` stays the literal period the comparison runs on. It sits on the
    predicate because `dfo_analysis_engine.identity.identity` reorders predicates, so nothing
    outside one could address it.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["ordered_threshold"] = "ordered_threshold"
    column: str = Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)
    op: Literal["gt", "gte", "lt", "lte", "eq", "ne"]
    value: V
    rolling: Annotated[
        RollingRef | None,
        HASHED_WHEN_SET,
        Field(
            description=(
                "Marks a time_period threshold as following the latest period of the data, "
                "{anchor: 'latest', offset: 0, rule: 'half1'}, with offset counting whole "
                "periods back: value stays the literal period the comparison runs on."
            )
        ),
    ] = None

    @model_validator(mode="after")
    def _validate_value(self) -> Self:
        """A numeric operand must be finite. A string operand against
        `time_period` must be a well-formed period string. A string operand
        against any other column passes through unchecked here. A relative
        year is a `time_period` threshold's value, which follows the latest
        period with no `rolling` beside it."""
        if isinstance(self.value, RelativeYear):
            if self.column != TIME_PERIOD_COLUMN:
                raise ValueError(f"a relative year is a {TIME_PERIOD_COLUMN} threshold's value")
            if self.rolling is not None:
                raise ValueError("a relative year already follows the latest period")
        elif isinstance(self.value, str):
            if self.column == TIME_PERIOD_COLUMN:
                validate_time_period(self.value)
        elif not math.isfinite(self.value):
            raise ValueError("value must be a finite number")
        return self

    @model_validator(mode="after")
    def _rolling_governs_a_period(self) -> Self:
        self.implied_anchor()
        return self

    def implied_anchor(self) -> str | None:
        """The latest period a rolling threshold's `value` stands for, `None`
        when the threshold is fixed.

        Raises:
            ValueError: `rolling` is set on a column other than `time_period`,
                over a numeric `value`, or over a period that cannot roll by
                `rolling.offset`.
        """
        if self.rolling is None:
            return None
        if self.column != TIME_PERIOD_COLUMN or not isinstance(self.value, str):
            raise ValueError(
                f"rolling is legal only on a {TIME_PERIOD_COLUMN} threshold "
                "whose value is a period string"
            )
        return _implied_anchor(self.value, self.rolling)


_ThresholdValue = float | Annotated[str, Field(max_length=_MAX_ORDERED_THRESHOLD_STRING_CHARS)]


class OrderedThresholdPredicate(_OrderedThreshold[_ThresholdValue]):
    """An ordered threshold an engine runs, over a literal `value`."""


class OrderedThresholdPredicateRequest(_OrderedThreshold[_ThresholdValue | ListedRelativeYear]):
    """An `OrderedThresholdPredicate` as a request states it, whose `value` may
    instead be a `RelativeYear`: a `time_period` threshold the analysis door
    fills."""


class CategoryMatchPredicate(BaseModel):
    """`column in values`, over a closed, caller-supplied set of category values."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["category_match"] = "category_match"
    column: str = Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)
    values: tuple[
        Annotated[str, Field(min_length=1, max_length=_MAX_CATEGORY_VALUE_CHARS)], ...
    ] = Field(min_length=1)

    @field_validator("values")
    @classmethod
    def _normalise_values(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        """NFC-normalise every value, the same normalisation `Frame.build`
        already applies to every cell it stores. `run_filter` matches a
        `category_match` verbatim against already-NFC cells, and
        `dfo_analysis_engine.identity.identity` separately NFC-normalises this same field
        before hashing -- normalising here, at construction, is the one
        place that feeds both, so an NFD- and an NFC-spelled predicate include
        identical values into each.
        """
        return tuple(unicodedata.normalize("NFC", value) for value in values)


class PlaceLevelPredicate(BaseModel):
    """`column`, a place's type enrichment, names a place at `level`.

    Reads a `{role}_type` column such as the `observationAbout_type` column a
    `get_data(place_types=true)` frame has (`Country`,
    `AdministrativeArea1,State`), by `dfo_analysis_engine.vocabulary.place_type.levels_of`: a place sits
    at each of its types, except that one with a Eurostat NUTS type is not
    at `Country`. `level="Country"` keeps every country and territory and
    leaves out Åland (`nuts/FI2`), whose numbers Finland's include.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["place_level"] = "place_level"
    column: str = Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)
    level: PlaceLevel
    strict: Annotated[bool, HASHED_WHEN_SET] = False


# The closed predicate vocabulary: a row-value predicate is one of these
# shapes, discriminated on `kind`, and nothing else. Scope-narrowing
# predicates (roles, windows, facet bindings) are out of this grammar
# They are Datasets-door input, and a verb's parameters
# cannot express them (see `FilterOpSpec`'s docstring).
Predicate = Annotated[
    OrderedThresholdPredicate | CategoryMatchPredicate | PlaceLevelPredicate,
    Field(discriminator="kind"),
]
# A predicate as a request states it, whose threshold may contain a relative year.
PredicateRequest = Annotated[
    OrderedThresholdPredicateRequest | CategoryMatchPredicate | PlaceLevelPredicate,
    Field(discriminator="kind"),
]

# Rebuilds one predicate from its canonical dict, whichever kind it is.
PredicateAdapter: TypeAdapter[Predicate] = TypeAdapter(Predicate)


@with_config(ConfigDict(extra="forbid"))
class ConvertedUnit(TypedDict):
    """A converted unit, as `get_data` writes it into a frame's `unit` cells:
    `currency` is an upper-case ISO 4217 code, `prices` is `current` or
    `constant`, `base_year` is present exactly when prices are constant, and
    `deflation_basis`, whose prices deflated the values, may be present only then."""

    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    prices: Literal["current", "constant"]
    base_year: NotRequired[int]
    deflation_basis: NotRequired[DeflationBasis]


# A composed pin as a tool's input schema advertises it. A caller copies one
# from a `unit_heterogeneous` refusal and never writes one, so the schema
# states where the object comes from and `_parse_pinned_unit` has its shape.
_ComposedUnitPin = Annotated[
    dict[str, object],
    WithJsonSchema(
        {
            "type": "object",
            "description": ("A composed unit's object, as a unit_heterogeneous refusal lists it."),
        }
    ),
]


def _parse_pinned_unit(value: object) -> UnitCell:
    """A unit pin as the engines compare it against a frame's `unit` cells:
    a unit ref stays a string, a converted-unit object becomes the
    `UnitRequest` a converted cell has, and a composed-unit object the
    `ComposedUnit` a composed cell has. `unit_cell_from_json` decides
    which objects are units, the same check a frame's cells pass, so a
    pin and a cell can never disagree on the shape."""
    if isinstance(value, (UnitRequest, ComposedUnitCell)):
        return value
    if isinstance(value, str):
        if len(value) > _MAX_COLUMN_NAME_CHARS:
            raise ValueError(f"a unit ref has at most {_MAX_COLUMN_NAME_CHARS} characters")
        return value
    if isinstance(value, Mapping):
        unit = unit_cell_from_json(value)
        assert unit is not None
        if isinstance(unit, ComposedUnitCell):
            for part in (unit.numerator, unit.denominator):
                ref = part.stat_var if isinstance(part, StatVarPartCell) else part
                if isinstance(ref, str) and len(ref) > _MAX_COLUMN_NAME_CHARS:
                    raise ValueError(
                        f"a composed unit's ref has at most {_MAX_COLUMN_NAME_CHARS} characters"
                    )
        return unit
    raise ValueError(
        "a unit pin is a unit ref string, a converted-unit object or a composed-unit object"
    )


# A verb's unit pin: a unit ref, a converted unit, or a composed unit. Each
# form is exactly what a `unit_heterogeneous` refusal's `fix["units"]` lists,
# and the op-spec dumps a converted or composed unit as that same object.
PinnedUnit = Annotated[
    UnitCell,
    PlainValidator(
        _parse_pinned_unit,
        json_schema_input_type=Annotated[str, Field(max_length=_MAX_COLUMN_NAME_CHARS)]
        | ConvertedUnit
        | _ComposedUnitPin,
    ),
    PlainSerializer(unit_json),
]


class _OpSpecBase(BaseModel):
    """Fields every verb's op-spec has."""

    model_config = ConfigDict(extra="forbid")

    frame_ref: FrameRef


type _CellValue = Annotated[str, Field(min_length=1, max_length=_MAX_CATEGORY_VALUE_CHARS)]


def _one_spelling(values: tuple[str, ...]) -> tuple[str, ...]:
    """`values` NFC-normalised, sorted and each once, so one set has one spelling."""
    return tuple(sorted({unicodedata.normalize("NFC", value) for value in values}))


class Coverage(BaseModel):
    """What one name in a `leave_out` covers: the cells `refs` besides the name's own whose rows
    go with it, whether the name is a `group`, which `refs` are then the members of, and the
    column's cells for rows that state no code, `unstated`, which a sum counts where they stay."""

    model_config = ConfigDict(extra="forbid")

    refs: Annotated[tuple[_CellValue, ...], AfterValidator(_one_spelling)]
    group: Annotated[bool, HASHED_WHEN_SET] = False
    unstated: Annotated[tuple[_CellValue, ...], AfterValidator(_one_spelling), HASHED_WHEN_SET] = ()


MAX_LEFT_OUT_VALUES = 100
"""The most names one `leave_out` entry takes. A step served with a frame has at most
`MAX_STEPS_BYTES` (65,536) for all its steps, and one over it is published with none. A
hundred dcids of up to 80 bytes are about 8 KB, an eighth of that, and more than any source
lists of donors in one group."""


class LeaveOut(BaseModel):
    """Members of `column` a sum leaves out, each by its own cell value. `values` are held
    NFC-normalised, sorted and each once, so one set of members has one spelling.

    `covered` states what each of `values` covers. A caller names members only, and the
    analysis runner fills it from its code index before the op-spec is run
    (`dfo_analysis_engine.verbs.leave_out.with_coverage`), so the hash moves with a group's
    membership and a stored op-spec sums the same rows whatever the index says later. A run
    refuses an op-spec without it."""

    model_config = ConfigDict(extra="forbid")

    column: str = Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)
    values: Annotated[tuple[_CellValue, ...], AfterValidator(_one_spelling)] = Field(
        min_length=1, max_length=MAX_LEFT_OUT_VALUES
    )
    covered: Annotated[dict[str, Coverage] | None, HASHED_WHEN_SET] = None

    @field_validator("column")
    @classmethod
    def _normalise_column(cls, column: str) -> str:
        return unicodedata.normalize("NFC", column)

    @model_validator(mode="after")
    def _covers_each_value(self) -> Self:
        if self.covered is None:
            return self
        self.covered = {
            unicodedata.normalize("NFC", name): coverage for name, coverage in self.covered.items()
        }
        if set(self.covered) != set(self.values):
            raise ValueError("covered states what each of values covers, and no other name")
        return self


def _one_entry_per_column(entries: tuple[LeaveOut, ...]) -> tuple[LeaveOut, ...]:
    """`entries` with those of one column merged, in column order. A row goes when any entry
    matches it, so the split of a column's values between entries means nothing. Merged
    entries state their coverage when each of them does."""
    by_column: dict[str, list[LeaveOut]] = {}
    for entry in entries:
        by_column.setdefault(entry.column, []).append(entry)
    return tuple(
        LeaveOut(
            column=column,
            values=tuple(value for entry in held for value in entry.values),
            covered=None
            if any(entry.covered is None for entry in held)
            else {name: one for entry in held for name, one in (entry.covered or {}).items()},
        )
        for column, held in sorted(by_column.items())
    )


class AggregateOpSpec(_OpSpecBase):
    """`aggregate`'s reduction parameters.

    `aggregation` is deliberately a plain, length-bounded `str` rather than a
    pydantic `Literal`. The closed vocabulary (`dfo_analysis_engine.verbs.
    aggregate.AGGREGATIONS`) is enforced by the engine at runtime, so a
    caller naming an aggregation outside the closed set reaches the tool's
    `operation_uncovered` refusal, with the vocabulary listed in `fix`,
    rather than a generic pydantic schema error indistinguishable from a
    malformed request.

    `unit` disambiguates a heterogeneous input frame. Left `None`, aggregate
    refuses over more than one distinct unit (`unit_heterogeneous`, with the
    candidate units in the refusal's `fix["units"]`). A retry supplying one
    of those values here, a unit ref or the object of a converted or
    composed unit, pins the aggregate to that unit's rows.

    `allow_sparse_breakdowns`, left `False`, counts every `group_by` column in
    the coverage grid. Set, the `stat_var_<axis>` columns a summable groupby
    keeps leave the grid, so a breakdown cell no row fills counts as no gap
    (`dfo_analysis_engine.kernel.common.grid_columns`).

    `leave_out` names members a `sum` leaves out of each total, on columns it
    adds across. The totals and units are settled as for the whole first
    (`dfo_analysis_engine.verbs.leave_out`). The named members are hashed with
    what each covers (`LeaveOut.covered`).
    """

    verb: Literal[Verb.AGGREGATE] = Verb.AGGREGATE
    group_by: tuple[
        Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)], ...
    ] = ()
    aggregation: str = Field(min_length=1, max_length=_MAX_AGGREGATION_NAME_CHARS)
    unit: PinnedUnit | None = None
    allow_sparse_breakdowns: Annotated[bool, HASHED_WHEN_SET] = False
    leave_out: Annotated[
        tuple[LeaveOut, ...], AfterValidator(_one_entry_per_column), HASHED_WHEN_SET
    ] = ()

    @model_validator(mode="after")
    def _leaves_out_of_a_pooled_sum(self) -> Self:
        if not self.leave_out:
            return self
        if self.aggregation != "sum":
            raise ValueError("leave_out takes the sum aggregation only")
        if grouped := [one.column for one in self.leave_out if one.column in self.group_by]:
            raise ValueError(
                f"leave_out names {grouped}, which group_by keeps apart; it takes columns the "
                "sum adds across"
            )
        return self


_Column = Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)]


def _pairing_mapping(value: object) -> object:
    """`on` as a mapping: a list identifies each column on both sides, so it is the
    mapping of each column to itself, and both spellings hash alike."""
    if not isinstance(value, list | tuple):
        return value
    if not all(isinstance(column, str) for column in value):
        raise ValueError(f"on lists something other than a column name: {list(value)}")
    if len(set(value)) != len(value):
        raise ValueError(f"on names a column twice: {list(value)}")
    return {column: column for column in value}


def _one_other_column_each(on: dict[str, str]) -> dict[str, str]:
    """Refuse two columns of `data` paired with one column of `other`."""
    paired = list(on.values())
    if len(set(paired)) != len(paired):
        raise ValueError(f"on pairs two columns of data with one column of other: {on}")
    return on


class _SlicePairOpSpec(_OpSpecBase):
    """The two-slice parameters `compare` and `sum_of` share.

    Each side is a *slice*: `frame_ref` (the base class's
    field) plus `left_entity`, a `{role_column: value}` binding narrowing it
    to one entity's time series -- empty when `frame_ref` already names
    exactly one entity. `right_frame_ref` names the other side; left `None`,
    the other side is a *second slice of the same frame_ref* (`right_entity`
    then does the narrowing), which is what makes "two frame_refs" and "two
    slices of one frame" the same shape with one field left unset rather
    than two different op-specs.

    `left_unit`/`right_unit` pin each side's unit independently, the same
    disambiguation-retry shape `AggregateOpSpec.unit` uses -- one side's
    heterogeneous unit refusal never blocks resolving the other.

    `on` pairs the two sides member by member
    (`dfo_analysis_engine.paired_verbs.paired`). It maps each member column of the
    call's `data` side to the column of its `other` side containing the same
    entities, as `{"destination": "observationAbout"}`, or lists columns both
    sides name alike, which it stores as each column mapped to itself. `data`
    is `sum_of`'s `frame_ref` and `compare`'s `right_frame_ref` side, so a
    call gives `data` plus or minus `other`. Left empty, each side is one
    time series, and the op-spec hashes as it did before `on` existed.
    """

    right_frame_ref: FrameRef | None = None
    left_entity: dict[
        Annotated[str, Field(max_length=_MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(max_length=_MAX_CATEGORY_VALUE_CHARS)],
    ] = Field(default_factory=dict)
    right_entity: dict[
        Annotated[str, Field(max_length=_MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(max_length=_MAX_CATEGORY_VALUE_CHARS)],
    ] = Field(default_factory=dict)
    left_unit: PinnedUnit | None = None
    right_unit: PinnedUnit | None = None
    on: Annotated[
        dict[_Column, _Column],
        BeforeValidator(
            _pairing_mapping, json_schema_input_type=dict[_Column, _Column] | list[_Column]
        ),
        AfterValidator(_one_other_column_each),
        HASHED_WHEN_SET,
    ] = Field(default_factory=dict)


class CompareOpSpec(_SlicePairOpSpec):
    """`compare`'s parameters: two slices, compared over their intersected periods."""

    verb: Literal[Verb.COMPARE] = Verb.COMPARE


class SumOfOpSpec(_SlicePairOpSpec):
    """`sum_of`'s parameters: two slices, added over their intersected periods."""

    verb: Literal[Verb.SUM_OF] = Verb.SUM_OF


class _GrowthOpSpec[W: str | RelativeYear](_OpSpecBase):
    """The `growth` fields and rules `GrowthOpSpec` and `GrowthOpSpecRequest`
    share. Each leaf types the window bounds (`W`)."""

    verb: Literal[Verb.GROWTH] = Verb.GROWTH
    window_start: W
    window_end: W
    entity_by: tuple[
        Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)], ...
    ] = ()
    unit: PinnedUnit | None = None
    change: Literal["relative", "absolute"] = "relative"
    rolling: Annotated[WindowRolling | None, HASHED_WHEN_SET] = None

    @model_validator(mode="after")
    def _window_is_ordered(self) -> Self:
        order = _window_order(self.window_start, self.window_end)
        if order is not None and order <= 0:
            raise ValueError("window_end must be a later year than window_start")
        return self

    @model_validator(mode="after")
    def _rolling_agrees_with_the_window(self) -> Self:
        _check_window_rolling(
            self.rolling, window_start=self.window_start, window_end=self.window_end
        )
        return self


class GrowthOpSpec(_GrowthOpSpec[Year]):
    """`growth`'s endpoint policy parameters.

    `window_start`/`window_end` are whole calendar years (`YYYY`) -- the
    endpoint policy (`dfo_analysis_engine.verbs.growth`'s docstring) reads each
    entity's rows in those two years and counts coverage over the integer
    calendar span between them, so both are pinned to that
    format at the schema layer rather than the general `time_period` grammar
    (which also allows `YYYY-MM`/`YYYY-MM-DD`).

    `entity_by` names the role column(s) identifying each entity whose
    growth rate is computed -- the same "grouping columns" shape
    `AggregateOpSpec.group_by` uses, empty meaning the whole frame is one
    entity's time series.

    `change` picks the arithmetic: `relative` (the default) computes
    `(value_end - value_start) / value_start`, undefined -- and refused --
    over a zero or sign-crossing base; `absolute` computes
    `value_end - value_start` directly, defined over any base including
    zero or a sign crossing (`dfo_analysis_engine.verbs.growth`'s docstring).
    A `Literal` rather than `AggregateOpSpec.aggregation`'s open,
    engine-enforced `str`: the vocabulary is fixed at two members forever,
    so there is no retry-friendlier engine refusal being traded away by
    catching an unknown mode at the schema layer instead.

    `rolling` says which of the two years follow the latest period
    (`WindowRolling`). The years stay literal and keep the ordering rule.
    """


class GrowthOpSpecRequest(_GrowthOpSpec[WindowYear]):
    """A `GrowthOpSpec` as a request states it. A bound may instead be a
    `RelativeYear`, which the analysis door fills; two relative bounds keep the
    ordering rule by their offsets. The window takes annual bounds only: a
    relative bound filled from data whose latest period is a month or a
    quarter, such as `2024-06`, is no `YYYY` year and is refused.
    """


class _RankOpSpec[W: str | RelativeYear](_OpSpecBase):
    """The `rank` fields and rules `RankOpSpec` and `RankOpSpecRequest` share.
    Each leaf types the window bounds (`W`)."""

    verb: Literal[Verb.RANK] = Verb.RANK
    rank_by: tuple[Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)], ...] = (
        Field(min_length=1)
    )
    aggregation: str | None = Field(default=None, max_length=_MAX_AGGREGATION_NAME_CHARS)
    window_start: W | None = None
    window_end: W | None = None
    unit: PinnedUnit | None = None
    ascending: bool = False
    per_period: bool = False
    limit: Annotated[int | None, HASHED_WHEN_SET] = Field(default=None, ge=1, le=MAX_RANK_LIMIT)
    rolling: Annotated[WindowRolling | None, HASHED_WHEN_SET] = None
    partition_by: Annotated[
        tuple[Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)], ...],
        HASHED_WHEN_SET,
    ] = ()
    allow_sparse_breakdowns: Annotated[bool, HASHED_WHEN_SET] = False

    @model_validator(mode="after")
    def _partition_is_apart_from_the_ranked(self) -> Self:
        if shared := sorted(set(self.partition_by) & set(self.rank_by)):
            raise ValueError(f"partition_by names columns rank_by names too: {shared}")
        return self

    @model_validator(mode="after")
    def _window_bounds_are_paired(self) -> Self:
        if (self.window_start is None) != (self.window_end is None):
            raise ValueError("window_start and window_end must both be set, or both be None")
        order = _window_order(self.window_start, self.window_end)
        if order is not None and order < 0:
            raise ValueError("window_end must not be earlier than window_start")
        return self

    @model_validator(mode="after")
    def _rolling_agrees_with_the_window(self) -> Self:
        _check_window_rolling(
            self.rolling, window_start=self.window_start, window_end=self.window_end
        )
        return self


class RankOpSpec(_RankOpSpec[Year]):
    """`rank`'s coverage-floor parameters.

    `rank_by` names the role column(s) identifying each ranked entity --
    required and non-empty, since ranking with no entity-identifying column
    would rank a single, undifferentiated row. `aggregation`, left `None`,
    ranks each entity's single already-present value directly. Set to
    one of `dfo_analysis_engine.verbs.aggregate.AGGREGATIONS`, it reduces each
    entity's rows first (optionally windowed by `window_start`/`window_end`,
    which -- like `GrowthOpSpec`'s fields -- must both be set or both be
    `None`) via the aggregate engine before ranking the reduced values.

    `per_period`, left `False` (the default), collapses the window into one
    ranking, one row per entity. Set to
    `True`, the window's periods stay apart: each period is ranked separately, and the output has one row per entity per period whose
    `value` is that entity's rank *position* in that period, not the
    measured value the collapsing mode emits (`dfo_analysis_engine.verbs.rank`'s
    module docstring). `aggregation` still means "reduce to one value
    before ranking", now per (entity, period) cell rather than per entity,
    needed only when a cell contains more than one row.

    `limit`, left `None`, keeps every ranked entity. Set, it keeps every
    entity whose rank number is at most `limit`, within each period under
    `per_period`; a value shared at the boundary keeps every entity that
    shares it. A limited per-period ranking's `value` is the measured value,
    not the rank position.

    `rolling` says which of the window's years follow the latest period
    (`WindowRolling`), and names only a bound that is set.

    `partition_by`, left empty, ranks every entity in one ranking. Set, it
    names the role columns of each partition. The entities sharing a
    partition's values are ranked among themselves, and `limit` keeps the
    top of each partition ("the top 6 providers per recipient"). It names no
    column `rank_by` names.

    `allow_sparse_breakdowns` is `AggregateOpSpec`'s, over the grid of
    `partition_by` and `rank_by`.
    """


class RankOpSpecRequest(_RankOpSpec[WindowYear]):
    """A `RankOpSpec` as a request states it. A bound may instead be a
    `RelativeYear`, as on `GrowthOpSpecRequest`, and the window takes annual
    bounds only, as there."""


class _TwoSidedOpSpec(_OpSpecBase):
    """The numerator/denominator parameters `share_of` and `quotient_of`
    share: two slices, each narrowed and unit-pinned separately, and the
    columns that key the result. `ShareOfOpSpec`'s docstring describes each
    field.
    """

    denominator_frame_ref: FrameRef | None = None
    numerator_entity: dict[
        Annotated[str, Field(max_length=_MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(max_length=_MAX_CATEGORY_VALUE_CHARS)],
    ] = Field(default_factory=dict)
    denominator_entity: dict[
        Annotated[str, Field(max_length=_MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(max_length=_MAX_CATEGORY_VALUE_CHARS)],
    ] = Field(default_factory=dict)
    numerator_unit: PinnedUnit | None = None
    denominator_unit: PinnedUnit | None = None
    numerator_by: tuple[
        Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)], ...
    ] = ()
    denominator_by: dict[
        Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)],
        Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)],
    ] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _denominator_by_keys_are_known(self) -> Self:
        """Every `denominator_by` key must be a column `numerator_by` itself
        names -- a key outside `numerator_by` names nothing this call could
        ever key its output by.
        """
        unknown = sorted(set(self.denominator_by) - set(self.numerator_by))
        if unknown:
            raise ValueError(
                f"denominator_by names column(s) numerator_by does not carry: {unknown}. "
                f"numerator_by: {list(self.numerator_by)}."
            )
        return self


class ShareOfOpSpec(_TwoSidedOpSpec):
    """`share_of`'s numerator/denominator parameters.

    Mirrors `CompareOpSpec`'s two-side shape exactly, renamed left/right to
    numerator/denominator: `frame_ref` (the base class's field) is the
    numerator's slice, `denominator_frame_ref` left `None` means "the
    other side is a second slice of the same frame_ref" (the same "two
    frame_refs, or two slices of one frame" unification `CompareOpSpec`'s
    docstring explains). `numerator_entity`/`denominator_entity` narrow
    each side; empty binds nothing, and -- unlike `compare`'s ambiguous-
    slice refusal -- more than one row per period on a side is not an
    error here, it is summed (`dfo_analysis_engine.paired_verbs.share_of`'s
    docstring: `sums.summed_total` totals any summed side).

    `numerator_unit`/`denominator_unit` pin each side's unit independently,
    the same disambiguation-retry shape `CompareOpSpec.left_unit`/
    `right_unit` use.

    `numerator_by` names role column(s), on the numerator's frame, to
    key the output by -- one row per (key, period) instead of one row per
    period. `denominator_by` pairs each `numerator_by` column with the
    denominator's column with that same role, **by name, never by
    position**: `dfo_analysis_engine.identity.identity._normalise_parameters` and
    `calls.canonical_columns` both sort every
    array-shaped field, so two independently sorted column lists would
    silently pair the wrong columns whenever the two sides'
    alphabetical orders disagree. `denominator_by` is a JSON
    object precisely so JCS sorts its *members*, not the pairing itself --
    the same reason `numerator_entity`/`denominator_entity` do not need
    canonicalisation beyond key order (see
    `calls.call_verb`, which sorts a binding's keys).
    `denominator_by` left empty means a pooled denominator, the total every
    numerator key divides by. When non-empty it must name every
    `numerator_by` column -- a partial mapping is refused at the engine
    (`ShareOfKeyUnknownError`), not here.
    """

    verb: Literal[Verb.SHARE_OF] = Verb.SHARE_OF


class QuotientOfOpSpec(_TwoSidedOpSpec):
    """`quotient_of`'s parameters: `ShareOfOpSpec`'s two slices and keying,
    divided per key and period over the periods each key shares with its
    denominator (`dfo_analysis_engine.paired_verbs.quotient_of`).

    A non-empty `denominator_by` names every `numerator_by` column. A
    partial mapping pairs the columns it leaves out with nothing, so it is
    refused here and never reaches the engine.
    """

    verb: Literal[Verb.QUOTIENT_OF] = Verb.QUOTIENT_OF

    @model_validator(mode="after")
    def _denominator_by_is_total(self) -> Self:
        missing = sorted(set(self.numerator_by) - set(self.denominator_by))
        if self.denominator_by and missing:
            raise ValueError(
                f"denominator_by leaves out numerator_by column(s): {missing}. Name the "
                "denominator's column for each, or leave denominator_by empty to divide "
                "every key by one pooled denominator."
            )
        return self


class JoinOpSpec(_OpSpecBase):
    """`join`'s key parameters.

    Unlike `compare`/`share_of`, `join` always needs two distinct
    frames -- there is no "two slices of one frame_ref" reading of joining a
    frame with itself, so `right_frame_ref` (the frame joined against
    `frame_ref`, the left side) is required rather than defaulting to
    `None`.

    `join_keys` names the role columns to match rows on, beyond the
    `time_period` every join also matches on implicitly
    (`dfo_analysis_engine.verbs.join`'s docstring). Left empty (the default),
    the engine auto-detects the role columns both frames declare in common.
    A non-empty tuple pins the key list explicitly instead of relying on
    that auto-detection. The key list stays minimal and closed: no facet
    or unit column may be named here, only a role column present on both
    sides, or, under `right_keys`, a left column and its right counterpart.

    `right_keys` pairs each `join_keys` column with the right frame's
    column containing the same entities, by name, as `denominator_by` does for
    `numerator_by`: `{"observationAbout": "destination"}` matches a WHO
    time series' Kenya with a CRS time series' Kenya by value, and the output's key
    column takes the left name. Left empty, each `join_keys` column keys
    both sides under that name. When non-empty it names every
    `join_keys` column and nothing else. A partial mapping pairs the columns
    it leaves out with nothing, so it is refused here.

    `left_unit`/`right_unit` pin each side's unit independently, the same
    shape `CompareOpSpec.left_unit`/`right_unit` use.
    """

    verb: Literal[Verb.JOIN] = Verb.JOIN
    right_frame_ref: FrameRef
    join_keys: tuple[
        Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)], ...
    ] = ()
    right_keys: Annotated[
        dict[
            Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)],
            Annotated[str, Field(min_length=1, max_length=_MAX_COLUMN_NAME_CHARS)],
        ],
        HASHED_WHEN_SET,
    ] = Field(default_factory=dict)
    left_unit: PinnedUnit | None = None
    right_unit: PinnedUnit | None = None

    @model_validator(mode="after")
    def _right_keys_name_every_join_key(self) -> Self:
        unknown = sorted(set(self.right_keys) - set(self.join_keys))
        if unknown:
            raise ValueError(
                f"right_keys names column(s) join_keys does not carry: {unknown}. "
                f"join_keys: {list(self.join_keys)}."
            )
        missing = sorted(set(self.join_keys) - set(self.right_keys))
        if self.right_keys and missing:
            raise ValueError(
                f"right_keys leaves out join_keys column(s): {missing}. Name the right "
                "frame's column for each, or leave right_keys empty to match every key "
                "under its own name."
            )
        return self


class _FilterOpSpec[P: BaseModel](_OpSpecBase):
    """The `filter` fields and rules `FilterOpSpec` and `FilterOpSpecRequest`
    share. Each leaf types the predicates (`P`)."""

    verb: Literal[Verb.FILTER] = Verb.FILTER
    predicates: tuple[P, ...] = ()
    rolling: Annotated[FilterRolling | None, HASHED_WHEN_SET] = None

    @model_validator(mode="after")
    def _rolling_thresholds_share_one_anchor(self) -> Self:
        thresholds = [
            predicate for predicate in self.predicates if isinstance(predicate, _OrderedThreshold)
        ]
        anchors = {
            anchor for threshold in thresholds if (anchor := threshold.implied_anchor()) is not None
        }
        relative = any(isinstance(threshold.value, RelativeYear) for threshold in thresholds)
        if self.rolling is not None and not anchors and not relative:
            raise ValueError("rolling is set, but no predicate is rolling")
        if self.rolling is None and anchors:
            raise ValueError("a predicate is rolling, but rolling states no population")
        if len(anchors) > 1:
            raise ValueError(
                "the rolling predicates disagree with their offsets: "
                f"they imply the latest periods {sorted(anchors)}"
            )
        return self


class FilterOpSpec(_FilterOpSpec[Predicate]):
    """Row-value predicates only.

    `filter` operates on a frame the materialisation library has already
    narrowed by entity, window, and facet scope. Narrowing that scope is
    Datasets-door input that this verb's parameters cannot express. This
    schema enforces that boundary structurally. `predicates` accepts only the
    closed `Predicate` vocabulary, so a role, a window, or a facet binding has
    no field to occupy even if a caller tried to supply one.

    A rolling threshold has its `RollingRef`. `rolling` lists the
    populations the latest period is taken over (`FilterRolling`), and is set
    exactly when a threshold is rolling. Every rolling threshold of one filter
    stands for the same latest period.
    """


class FilterOpSpecRequest(_FilterOpSpec[PredicateRequest]):
    """A `FilterOpSpec` as a request states it. A threshold may contain a
    `RelativeYear` (`OrderedThresholdPredicateRequest`), which follows the
    latest period too, so `rolling` may stand beside one."""


class _AnchorKeyUse(BaseModel):
    """One call's `anchor_key` beside whether its op-spec is rolling."""

    anchor_key: Annotated[str, Field(pattern=ANCHOR_KEY_PATTERN)] | None
    rolling: bool

    @model_validator(mode="after")
    def _key_accompanies_a_rolling_call(self) -> _AnchorKeyUse:
        if self.rolling and self.anchor_key is None:
            raise ValueError("a rolling call needs an anchor_key")
        if not self.rolling and self.anchor_key is not None:
            raise ValueError("anchor_key is set, but the call is not rolling")
        return self


def with_anchor_key[T: GrowthOpSpec | RankOpSpec | FilterOpSpec](
    op_spec: T, anchor_key: str | None
) -> T:
    """`op_spec`, once `anchor_key` is checked against it.

    An anchor key identifies the stored record of the latest period a rolling
    call's literals were written from. It is a handle beside the op-spec, so
    two calls that differ only in their key share one `ops_` id.

    Raises:
        pydantic.ValidationError: the key is malformed, is missing from a
            rolling call, or is given to a fixed one.
    """
    _AnchorKeyUse(anchor_key=anchor_key, rolling=op_spec.rolling is not None)
    return op_spec


OpSpec = Annotated[
    AggregateOpSpec
    | CompareOpSpec
    | GrowthOpSpec
    | RankOpSpec
    | ShareOfOpSpec
    | JoinOpSpec
    | FilterOpSpec
    | SumOfOpSpec
    | QuotientOfOpSpec,
    Field(discriminator="verb"),
]

# One shared adapter for parsing an op-spec from wire JSON -- refuses an
# unrecognised `verb` (outside the closed `Literal` set on every branch) the
# same way it refuses any other schema violation.
OpSpecAdapter: TypeAdapter[OpSpec] = TypeAdapter(OpSpec)

# An op-spec as a request states it: `OpSpec`, with a window bound or a `time_period`
# threshold that may be a `RelativeYear` the analysis door fills. An engine runs only
# an `OpSpec`.
OpSpecRequestVariant = (
    AggregateOpSpec
    | CompareOpSpec
    | GrowthOpSpecRequest
    | RankOpSpecRequest
    | ShareOfOpSpec
    | JoinOpSpec
    | FilterOpSpecRequest
    | SumOfOpSpec
    | QuotientOfOpSpec
)
OpSpecRequest = Annotated[OpSpecRequestVariant, Field(discriminator="verb")]
OpSpecRequestAdapter: TypeAdapter[OpSpecRequest] = TypeAdapter(OpSpecRequest)

# The parameters each verb's op-spec declares, by verb.
DECLARED_PARAMETERS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        str(model.model_fields["verb"].default): frozenset(model.model_fields)
        for model in get_args(get_args(OpSpec)[0])
    }
)
# The parameters that give a window bound, a period a rolling overlay can govern.
WINDOW_BOUNDS = ("window_start", "window_end")


def latest_fills(verb: object) -> frozenset[str]:
    """The literals a rolling reference may govern on `verb`'s op-spec, each of which a
    `latest` run writes and a stored recipe may therefore leave out: each window bound
    (`WINDOW_BOUNDS`) the op-spec declares, kept in its parameters, and `value`, kept in
    an ordered threshold, when it declares `predicates`. A `verb` no op-spec names
    declares none."""
    declared = DECLARED_PARAMETERS.get(str(verb), frozenset())
    bounds = declared.intersection(WINDOW_BOUNDS)
    return (bounds | {"value"}) if "predicates" in declared else bounds
