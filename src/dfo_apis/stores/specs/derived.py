"""Identity of ordered analysis steps over live datasets and fixed versions."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal, NotRequired, get_args
from unicodedata import normalize

from dfo_spec_kit import identity
from dfo_spec_kit.identity import IdentityError
from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, with_config
from pydantic.config import JsonDict
from typing_extensions import TypedDict

from dfo_analysis_engine.definition.periods import bound_offset, several_periods
from dfo_analysis_engine.spec.op_spec import (
    MAX_CATEGORY_VALUE_CHARS,
    MAX_COLUMN_NAME_CHARS,
    MAX_LEFT_OUT_VALUES,
    MAX_ORDERED_THRESHOLD_STRING_CHARS,
    MIN_ROLLING_OFFSET,
)
from dfo_analysis_engine.vocabulary.place_type import ATTRIBUTE_HEADERS, ATTRIBUTE_WORDS, PlaceLevel
from dfo_apis.stores.specs.definition import invalid
from dfo_data_tools.platform.vocabulary.columns import RESERVED_COLUMN_NOUNS

Name = Annotated[str, Field(min_length=1)]
# A column, role or grouping name, bounded as the engine bounds it.
ColumnName = Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)]
CategoryCode = Annotated[str, Field(min_length=1, max_length=MAX_CATEGORY_VALUE_CHARS)]
ThresholdString = Annotated[str, Field(max_length=MAX_ORDERED_THRESHOLD_STRING_CHARS)]
DatasetId = Annotated[str, Field(pattern=r"^spec_[a-f0-9]{32}$")]
MAX_PAIRS = 8
# The most columns an `aggregate` groups by or a `rank` ranks within.
MAX_COLUMNS = 8
# The columns a two-sided step matches its `input` and `of` on: one column or a list, named alike
# on both sides, or a map from each column of `input` to the column of `of` with the same members.
Pairing = (
    ColumnName
    | Annotated[list[ColumnName], Field(min_length=1, max_length=MAX_PAIRS)]
    | Annotated[dict[ColumnName, ColumnName], Field(min_length=1, max_length=MAX_PAIRS)]
)


_CLOSED = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


@with_config(_CLOSED)
class Closed(TypedDict):
    pass


class FixedInput(Closed):
    dataset: DatasetId
    version: Annotated[str, Field(pattern=r"^cv_[a-f0-9]{32}$")]


class Latest(Closed):
    latest: Annotated[int, Field(ge=MIN_ROLLING_OFFSET, le=0)]


class Last(Closed):
    # A window of n periods starts at offset 1 - n, which the engine bounds below.
    last: Annotated[int, Field(ge=1, le=1 - MIN_ROLLING_OFFSET)]


# A year as the frame grammar writes it, four digits.
Year = Annotated[int, Field(ge=1000, le=9999)]
Bound = Literal["latest"] | Year | Latest


class Interval(Closed):
    start: NotRequired[Annotated[Bound, Field(alias="from")]]
    to: NotRequired[Bound]


class Span(Closed):
    start: Annotated[Bound, Field(alias="from")]
    to: Bound


class Level(Closed):
    role: ColumnName
    level: Annotated[int, Field(ge=0)]


Reduction = Literal["sum", "mean", "max", "min"]


class Step(Closed):
    name: Annotated[Name, Field(alias="as")]
    input: Name


# What `_canonical_rank` checks of `operation`, as the published schema states it: it goes with a
# period of several years, which one year, the latest among them, is not.
_OPERATION_NEEDS_YEARS: JsonDict = {
    "dependentSchemas": {
        "operation": {
            "required": ["period"],
            "properties": {
                "period": {
                    "anyOf": [
                        {"const": "all"},
                        {
                            "type": "object",
                            "properties": {"last": {"minimum": 2}},
                            "required": ["last"],
                        },
                        {"type": "object", "required": ["from", "to"]},
                    ]
                }
            },
        }
    }
}


@with_config(ConfigDict(**_CLOSED, json_schema_extra=_OPERATION_NEEDS_YEARS))
class Rank(Step):
    op: Literal["rank"]
    by: Literal["value"]
    order: NotRequired[Literal["asc", "desc"]]
    # The engine's cap (`dfo_analysis_engine.spec.op_spec.MAX_RANK_LIMIT`).
    limit: NotRequired[
        Annotated[
            Annotated[int, Field(ge=1, le=1000)] | Literal["all"],
            Field(description="Lines that tie with the last one are kept above it."),
        ]
    ]
    period: NotRequired[Bound | Last | Span | Literal["all"]]
    # How the years of a line become the one value it ranks by.
    operation: NotRequired[Reduction]
    per_period: NotRequired[bool]
    output: NotRequired[Literal["amount", "position"]]
    partition_by: NotRequired[
        ColumnName | Annotated[list[ColumnName], Field(min_length=1, max_length=MAX_COLUMNS)]
    ]
    allow_sparse: NotRequired[bool]


class LeftOut(Closed):
    """The members of a column that a sum leaves out, by name."""

    # They leave each total, or the lines where the step's `by` names the column too.
    # What each covered is a fact of each version (`stored_facts.LeftOutFacts`).
    column: ColumnName
    values: Annotated[list[CategoryCode], Field(min_length=1, max_length=MAX_LEFT_OUT_VALUES)]


class Aggregate(Step):
    op: Literal["aggregate"]
    # Empty only beside `period: "all"`, for one figure over every line and year.
    by: Annotated[
        ColumnName | Level | Annotated[list[ColumnName | Level], Field(max_length=MAX_COLUMNS)],
        Field(
            description="The columns to keep apart. One can be the class or type of a party or "
            "place of the input: provider_party_class, recipient_party_class, provider_type, "
            "recipient_type or place_type."
        ),
    ]
    operation: NotRequired[Reduction]
    period: NotRequired[Literal["all"]]
    allow_sparse: NotRequired[bool]
    leave_out: NotRequired[Annotated[list[LeftOut], Field(max_length=MAX_COLUMNS)]]


class Share(Step):
    op: Literal["share"]
    of: Name
    by: NotRequired[Pairing]
    operation: NotRequired[Literal["share", "quotient"]]
    # How a share by `by` divides: `keyed` by the line of `of` with the same `by`, `pooled` by
    # the total of `of`. A map is keyed. Route 5 states it from the inputs' lines for any other
    # `by` whose caller does not.
    match: NotRequired[Literal["keyed", "pooled"]]


class Growth(Step):
    op: Literal["growth"]
    period: NotRequired[Interval]
    operation: NotRequired[Literal["difference", "relative"]]


class Compare(Step):
    op: Literal["compare"]
    of: Name
    # Left out where the sides have the same key columns and match on all of them, which route 5
    # reads from their lines.
    by: NotRequired[Pairing]
    operation: NotRequired[Literal["difference", "sum"]]


class Join(Step):
    op: Literal["join"]
    of: Name
    by: Pairing


class Comparison(Closed):
    column: ColumnName
    comparison: Literal[">", ">=", "<", "<=", "=", "!="]
    value: ThresholdString | int | float | Latest


class CodeSelection(Closed):
    """The rows whose cell in `column` is one of `in`. A column is a provider, recipient or place, a
    column of codes, or the class or type of a party or place: `provider_party_class`,
    `recipient_party_class`, `provider_type`, `recipient_type` or `place_type`."""

    column: ColumnName
    codes: Annotated[list[CategoryCode], Field(alias="in", min_length=1)]


class PlaceLevelSelection(Closed):
    """The rows whose place or party in `column` sits at one level of place, by the types that the
    graph gives it when the version is built. An aggregate such as the euro area sits at none. With
    `strict`, a place whose level is not known refuses the build. Without it, that place is left
    out, and a `members_left_out` warning names it."""

    column: ColumnName
    place_level: PlaceLevel
    strict: NotRequired[bool]


class Filter(Step):
    op: Literal["filter"]
    where: Comparison | CodeSelection | PlaceLevelSelection


Operation = Annotated[
    Rank | Aggregate | Share | Growth | Compare | Join | Filter, Field(discriminator="op")
]
OPERATIONS: tuple[str, ...] = tuple(
    get_args(step.__annotations__["op"])[0] for step in get_args(get_args(Operation)[0])
)
"""Every `op` a step can have."""
PAIRED = frozenset({"share", "compare", "join"})
"""The `op` of each step whose `by` pairs columns of `input` and `of` (`Pairing`)."""


class DerivedDefinition(Closed):
    identity_version: Literal[2]
    inputs: Annotated[dict[Name, DatasetId | FixedInput], Field(min_length=1, max_length=8)]
    steps: Annotated[list[Operation], Field(min_length=1, max_length=20)]


DERIVED = TypeAdapter(DerivedDefinition)


class StepInvalid(IdentityError):
    """A step whose members contradict one another: the step's index and the member at fault."""

    def __init__(self, message: str, *, step: int, member: str) -> None:
        super().__init__("schema_violation", message)
        self.step = step
        self.member = member


def _nfc(value: Any) -> Any:
    if isinstance(value, str):
        return normalize("NFC", value)
    if isinstance(value, list):
        return [_nfc(item) for item in value]
    if isinstance(value, dict):
        result = {_nfc(key): _nfc(item) for key, item in value.items()}
        if len(result) != len(value):
            raise invalid("Names collide after Unicode normalisation")
        return result
    return value


def column_name(name: str, aliases: Mapping[str, str]) -> str:
    """Frame column tokens are stable even if a graph node has the same spelling. The class or type
    column of a party or place, as a dataset's file heads it, is the word for its side."""
    name = normalize("NFC", name)
    name = ATTRIBUTE_HEADERS.get(name, name)
    if name in RESERVED_COLUMN_NOUNS or name in {
        "provider",
        "recipient",
        "place",
        "period",
        "series",
        *ATTRIBUTE_WORDS,
    }:
        return name
    return aliases.get(name, name)


def canonical_pairing(
    by: str | list[str] | Mapping[str, str], aliases: Mapping[str, str]
) -> str | list[str] | dict[str, str]:
    """The one form of the pairs `by` states: the column for one pair of the same name, a sorted
    list for several, and a map where a pair names two columns.

    Raises:
        IdentityError: `by` repeats a column on either side, or names `period`, which every
            step matches.
    """
    if isinstance(by, str):
        stated = [(by, by)]
    elif isinstance(by, list):
        stated = [(word, word) for word in by]
    else:
        stated = list(by.items())
    pairs = {column_name(left, aliases): column_name(right, aliases) for left, right in stated}
    if len(pairs) < len(stated) or len({*pairs.values()}) < len(stated):
        raise invalid("A by names each column of a side once")
    if "period" in pairs or "period" in pairs.values():
        raise invalid("A by names no period, which every step matches")
    if any(left != right for left, right in pairs.items()):
        return pairs
    names = sorted(pairs)
    return names[0] if len(names) == 1 else names


def canonical_bound(bound: Any) -> Any:
    """`bound` with the latest period in its one spelling, `"latest"`."""
    return "latest" if bound_offset(bound) == 0 else bound


def canonical_period(period: Any) -> Any:
    """The one form of a rank's `period`: the last n periods as `{"last": n}`, a span of one
    period as that period, and the latest period as `"latest"`."""
    if period == {"last": 1}:
        return "latest"
    if not isinstance(period, Mapping) or "from" not in period:
        return canonical_bound(period)
    start, end = canonical_bound(period["from"]), canonical_bound(period["to"])
    if start == end:
        return start
    first = bound_offset(start)
    if end == "latest" and first is not None:
        return {"last": 1 - first}
    return {"from": start, "to": end}


def runs_backwards(start: object, end: object) -> bool:
    """Whether the bound `start` is after `end`, where the two alone say so."""
    first, last = bound_offset(start), bound_offset(end)
    if isinstance(start, int) and isinstance(end, int):
        return start > end
    return first is not None and last is not None and first > last


def _canonical_rank(step: dict, *, index: int, aliases: Mapping[str, str]) -> None:
    def refuse(message: str, member: str) -> StepInvalid:
        return StepInvalid(message, step=index, member=member)

    step.setdefault("order", "desc")
    step.setdefault("limit", 10)
    stated = "period" in step
    period = step.setdefault("period", "latest")
    if (
        isinstance(period, dict)
        and "from" in period
        and runs_backwards(period["from"], period["to"])
    ):
        raise refuse("A rank's from is not after its to", "period")
    period = step["period"] = canonical_period(period)
    several = several_periods(period)
    per_period = step.get("per_period", False)
    if per_period and not several:
        raise refuse(
            "A rank with per_period ranks each year of a span, so its period is a span, the last "
            "years or all",
            "period" if stated else "per_period",
        )
    if "operation" in step and (per_period or not several):
        raise refuse(
            "A rank's operation makes one value of several years. With per_period or one year, "
            "each line has one value already, so leave operation out",
            "operation",
        )
    if step.get("output") == "position":
        if not per_period or step["limit"] != "all":
            raise refuse(
                'A rank gives positions with per_period true and limit "all" alone', "output"
            )
    elif per_period and step["limit"] == "all":
        raise refuse(
            'A rank of every line in each year gives positions. Send output "position", or a '
            "limit for the amounts of the first lines",
            "limit",
        )
    if step.get("operation") == "sum":
        del step["operation"]
    if step.get("output") == "amount":
        del step["output"]
    if not per_period:
        step.pop("per_period", None)
    if "partition_by" in step:
        words = step["partition_by"]
        words = [
            column_name(word, aliases) for word in ([words] if isinstance(words, str) else words)
        ]
        if len(set(words)) < len(words):
            raise refuse("A partition_by names each column once", "partition_by")
        if "period" in words:
            raise refuse(
                "A partition_by names no period. Send per_period true to rank each year apart",
                "partition_by",
            )
        step["partition_by"] = sorted(words)


def _canonical_aggregate(step: dict, *, index: int, aliases: Mapping[str, str]) -> None:
    step.setdefault("operation", "sum")
    if not isinstance(step["by"], list):
        step["by"] = [step["by"]]
    for i, item in enumerate(step["by"]):
        if isinstance(item, str):
            step["by"][i] = column_name(item, aliases)
        else:
            item["role"] = column_name(item["role"], aliases)
    groups = {item if isinstance(item, str) else item["role"]: item for item in step["by"]}
    if len(groups) != len(step["by"]):
        raise invalid("Duplicate grouping role")
    if step.get("period") == "all":
        if "period" in groups:
            raise StepInvalid(
                'An aggregate with period "all" gives one row for all years, so its by names no '
                "period",
                step=index,
                member="by",
            )
    elif not groups:
        raise StepInvalid(
            'An aggregate names a column in by, unless its period is "all"',
            step=index,
            member="by",
        )
    step["by"] = [groups[role] for role in sorted(groups)]
    _canonical_leave_out(step, index=index, aliases=aliases)


def _canonical_leave_out(step: dict, *, index: int, aliases: Mapping[str, str]) -> None:
    """The one form of what `step` leaves out: an entry for each column, in column order, with each
    member once by its bare id. Left out where it names nothing."""

    def refuse(message: str) -> StepInvalid:
        return StepInvalid(message, step=index, member="leave_out")

    by_column: dict[str, set[str]] = {}
    for entry in step.pop("leave_out", ()):
        named = (value.removeprefix("dcid:") for value in entry["values"])
        members = {aliases.get(value, value) for value in named}
        by_column.setdefault(column_name(entry["column"], aliases), set()).update(members)
    if not by_column:
        return
    if step["operation"] != "sum":
        raise refuse("Only an aggregate whose operation is sum leaves members out")
    if "period" in by_column:
        raise refuse(
            "A leave_out names no period. Add a filter step on period before the aggregate"
        )
    if any(len(members) > MAX_LEFT_OUT_VALUES for members in by_column.values()):
        raise refuse(f"A leave_out names at most {MAX_LEFT_OUT_VALUES} members of one column")
    step["leave_out"] = [
        {"column": column, "values": sorted(by_column[column])} for column in sorted(by_column)
    ]


def _canonical_filter(step: dict, *, index: int, aliases: Mapping[str, str]) -> None:
    where = step["where"]
    where["column"] = column_name(where["column"], aliases)
    # Only the code-list form names nodes. Comparison values are literals.
    if "in" in where:
        where["in"] = sorted({aliases.get(code, code) for code in where["in"]})
    elif "place_level" in where:
        if where.get("strict") is False:
            del where["strict"]
    elif isinstance(where["value"], dict):
        if where["column"] != "period":
            raise StepInvalid(
                "A value counted from the latest period is compared with period alone",
                step=index,
                member="where/value",
            )
        where["value"] = canonical_bound(where["value"])


def canonical_derived(document: dict, *, aliases: Mapping[str, str]) -> bytes:
    """Resolve references in declaration order. Relative periods stay symbolic."""
    try:
        validated = DERIVED.validate_python(document, strict=True)
        result = _nfc(DERIVED.dump_python(validated, by_alias=True))
    except ValidationError as error:
        raise invalid("Invalid derived definition") from error
    available = set(result["inputs"])
    for index, step in enumerate(result["steps"]):
        if step["input"] not in available or ("of" in step and step["of"] not in available):
            raise invalid("An input must name a dataset or an earlier step")
        if step["as"] in available:
            raise invalid("Duplicate input or step name")
        available.add(step["as"])
        match step["op"]:
            case "rank":
                _canonical_rank(step, index=index, aliases=aliases)
            case "growth":
                step.setdefault("operation", "difference")
                period = step.setdefault("period", {})
                period.setdefault("to", "latest")
                for bound in ("from", "to"):
                    if bound in period:
                        period[bound] = canonical_bound(period[bound])
            case "aggregate":
                _canonical_aggregate(step, index=index, aliases=aliases)
            case "filter":
                _canonical_filter(step, index=index, aliases=aliases)
            case "share":
                step.setdefault("operation", "share")
                if (
                    isinstance(step.get("by"), dict)
                    and step.setdefault("match", "keyed") != "keyed"
                ):
                    raise invalid("A share by a map of columns is keyed")
            case "compare":
                step.setdefault("operation", "difference")
        if step["op"] in PAIRED and "by" in step:
            step["by"] = canonical_pairing(step["by"], aliases)
        if step.get("allow_sparse") is False:
            del step["allow_sparse"]
    try:
        return identity.canonicalize(result)
    except ValueError as error:
        raise invalid("Invalid canonical JSON in derived definition") from error
