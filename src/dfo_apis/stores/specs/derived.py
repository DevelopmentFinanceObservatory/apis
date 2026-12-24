"""Identity of ordered analysis steps over live datasets and fixed versions."""

from collections.abc import Mapping
from typing import Annotated, Any, Literal, NotRequired, get_args
from unicodedata import normalize

from dfo_spec_kit import identity
from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, with_config
from typing_extensions import TypedDict

from dfo_analysis_engine.spec.op_spec import (
    MAX_CATEGORY_VALUE_CHARS,
    MAX_COLUMN_NAME_CHARS,
    MAX_ORDERED_THRESHOLD_STRING_CHARS,
    MIN_ROLLING_OFFSET,
)
from dfo_apis.stores.specs.definition import invalid
from dfo_data_tools.platform.vocabulary.columns import RESERVED_COLUMN_NOUNS

Name = Annotated[str, Field(min_length=1)]
# A column, role or grouping name, bounded as the engine bounds it.
ColumnName = Annotated[str, Field(min_length=1, max_length=MAX_COLUMN_NAME_CHARS)]
CategoryCode = Annotated[str, Field(min_length=1, max_length=MAX_CATEGORY_VALUE_CHARS)]
ThresholdString = Annotated[str, Field(max_length=MAX_ORDERED_THRESHOLD_STRING_CHARS)]
DatasetId = Annotated[str, Field(pattern=r"^spec_[a-f0-9]{32}$")]


@with_config(ConfigDict(extra="forbid", strict=True, allow_inf_nan=False))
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


class Level(Closed):
    role: ColumnName
    level: Annotated[int, Field(ge=0)]


class Step(Closed):
    name: Annotated[Name, Field(alias="as")]
    input: Name


class Rank(Step):
    op: Literal["rank"]
    by: Literal["value"]
    order: NotRequired[Literal["asc", "desc"]]
    # The engine's cap (`dfo_analysis_engine.spec.op_spec.MAX_RANK_LIMIT`).
    limit: NotRequired[Annotated[int, Field(ge=1, le=1000)]]
    period: NotRequired[Bound | Last]


class Aggregate(Step):
    op: Literal["aggregate"]
    by: ColumnName | Level | Annotated[list[ColumnName | Level], Field(min_length=1)]
    operation: NotRequired[Literal["sum", "mean", "max", "min"]]


class Share(Step):
    op: Literal["share"]
    of: Name
    by: NotRequired[ColumnName]
    operation: NotRequired[Literal["share", "quotient"]]
    # How a share by `by` divides: `keyed` by the line of `of` with the same `by`, `pooled` by
    # the total of `of`. Route 5 states it from the inputs' lines where the caller does not.
    match: NotRequired[Literal["keyed", "pooled"]]


class Growth(Step):
    op: Literal["growth"]
    period: NotRequired[Interval]
    operation: NotRequired[Literal["difference", "relative"]]


class Compare(Step):
    op: Literal["compare"]
    of: Name
    operation: NotRequired[Literal["difference", "sum"]]


class Join(Step):
    op: Literal["join"]
    of: Name
    by: ColumnName


class Comparison(Closed):
    column: ColumnName
    comparison: Literal[">", ">=", "<", "<=", "=", "!="]
    value: ThresholdString | int | float


class CodeSelection(Closed):
    column: ColumnName
    codes: Annotated[list[CategoryCode], Field(alias="in", min_length=1)]


class Filter(Step):
    op: Literal["filter"]
    where: Comparison | CodeSelection


Operation = Annotated[
    Rank | Aggregate | Share | Growth | Compare | Join | Filter, Field(discriminator="op")
]
OPERATIONS: tuple[str, ...] = tuple(
    get_args(step.__annotations__["op"])[0] for step in get_args(get_args(Operation)[0])
)
"""Every `op` a step can have."""


class DerivedDefinition(Closed):
    identity_version: Literal[2]
    inputs: Annotated[dict[Name, DatasetId | FixedInput], Field(min_length=1, max_length=8)]
    steps: Annotated[list[Operation], Field(min_length=1, max_length=20)]


DERIVED = TypeAdapter(DerivedDefinition)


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
    """Frame column tokens are stable even if a graph node has the same spelling."""
    name = normalize("NFC", name)
    if name in RESERVED_COLUMN_NOUNS or name in {
        "provider",
        "recipient",
        "place",
        "period",
        "series",
    }:
        return name
    return aliases.get(name, name)


def canonical_derived(document: dict, *, aliases: Mapping[str, str]) -> bytes:
    """Resolve references in declaration order. Relative periods stay symbolic."""
    try:
        validated = DERIVED.validate_python(document, strict=True)
        result = _nfc(DERIVED.dump_python(validated, by_alias=True))
    except ValidationError as error:
        raise invalid("Invalid derived definition") from error
    available = set(result["inputs"])
    for step in result["steps"]:
        if step["input"] not in available or ("of" in step and step["of"] not in available):
            raise invalid("An input must name a dataset or an earlier step")
        if step["as"] in available:
            raise invalid("Duplicate input or step name")
        available.add(step["as"])
        if step["op"] != "rank" and isinstance(step.get("by"), str):
            step["by"] = column_name(step["by"], aliases)
        match step["op"]:
            case "rank":
                step.setdefault("order", "desc")
                step.setdefault("limit", 10)
                # A one-period window contains only the shared latest anchor.
                if step.setdefault("period", "latest") in ({"latest": 0}, {"last": 1}):
                    step["period"] = "latest"
            case "growth":
                step.setdefault("operation", "difference")
                period = step.setdefault("period", {})
                period.setdefault("to", "latest")
                for bound in ("from", "to"):
                    if period.get(bound) == {"latest": 0}:
                        period[bound] = "latest"
            case "aggregate":
                step.setdefault("operation", "sum")
                if not isinstance(step["by"], list):
                    step["by"] = [step["by"]]
                for i, item in enumerate(step["by"]):
                    if isinstance(item, str):
                        step["by"][i] = column_name(item, aliases)
                    else:
                        item["role"] = column_name(item["role"], aliases)
                groups = {
                    item if isinstance(item, str) else item["role"]: item for item in step["by"]
                }
                if len(groups) != len(step["by"]):
                    raise invalid("Duplicate grouping role")
                step["by"] = [groups[role] for role in sorted(groups)]
            case "filter":
                where = step["where"]
                where["column"] = column_name(where["column"], aliases)
                # Only the code-list form names nodes. Comparison values are literals.
                if "in" in where:
                    where["in"] = sorted({aliases.get(code, code) for code in where["in"]})
            case "share":
                step.setdefault("operation", "share")
            case "compare":
                step.setdefault("operation", "difference")
    try:
        return identity.canonicalize(result)
    except ValueError as error:
        raise invalid("Invalid canonical JSON in derived definition") from error
