"""Column order, cell domains and row collation of a materialised frame, per
`contract/docs/frame-grammar-v1.md`. Where this module and the golden vectors disagree, the
vectors win.

Strings compare by Unicode code point after NFC normalisation.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast, get_args

from dfo_spec_kit.currency import is_currency_code
from dfo_spec_kit.identity import canonicalize

STAT_VAR_COLUMN = "stat_var"
TIME_PERIOD_COLUMN = "time_period"
VALUE_COLUMN = "value"
UNIT_COLUMN = "unit"
STATUS_COLUMN = "status"

# Present only when the builder is handed it, so other frames keep their bytes.
REPORTING_ORGANISATION_COLUMN = "reporting_organisation"

# `unit` is its own column. Sorted, so the order does not depend on the vocabulary's spelling.
FACET_IDENTITY_COLUMNS: tuple[str, ...] = tuple(
    sorted(("measurementMethod", "provenance"))
)

# A role with one of these names would give two columns one name.
_RESERVED_COLUMN_NAMES: frozenset[str] = frozenset(
    (
        STAT_VAR_COLUMN,
        TIME_PERIOD_COLUMN,
        VALUE_COLUMN,
        UNIT_COLUMN,
        STATUS_COLUMN,
        REPORTING_ORGANISATION_COLUMN,
    )
) | frozenset(FACET_IDENTITY_COLUMNS)

_NON_GRAIN_COLUMNS: frozenset[str] = frozenset(
    (VALUE_COLUMN, STATUS_COLUMN, REPORTING_ORGANISATION_COLUMN)
)

# Separate from `FRAME_GRAMMAR_VERSION`, so a document edit leaves every `content_version`
# unchanged.
FRAME_VERSION = "frame1"

# Any other spelling would mint different bytes for one indicator, so it is refused.
STAT_VAR_REF_PREFIX = "dcid:"

# `recipe` and `deflation_basis` describe the conversion and are not part of the requested unit's
# identity.
_UNIT_CELL_KEYS = frozenset(
    {"currency", "prices", "base_year", "recipe", "deflation_basis"}
)
_UNIT_REQUEST_PRICES = frozenset({"current", "constant"})

# A plain alias, so pydantic inlines the enum in its JSON schema.
DeflationBasis = Literal["donor", "recipient", "national"]
DEFLATION_BASES: frozenset[DeflationBasis] = frozenset(get_args(DeflationBasis))

# An object with either member is read as a composed unit, never as a unit request.
_COMPOSED_UNIT_KEYS = frozenset({"numerator", "denominator"})
_STAT_VAR_PART_KEYS = frozenset({"stat_var"})

# The JCS safe-integer bound, rejected here to give a stable error category.
_JCS_MAX_SAFE_INTEGER = 2**53 - 1

# Calendar validity is not checked, since the source's period is preserved. `re.ASCII` stops other
# digit scripts giving one period several spellings.
_PERIOD_POINT = r"\d{4}(?:-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?)?"

_TIME_PERIOD_RE = re.compile(
    rf"(?P<start>{_PERIOD_POINT})(?:/(?P<end>{_PERIOD_POINT}))?", re.ASCII
)

TimeGrain = Literal["year", "month", "day"]

_GRAIN_BY_LENGTH: dict[int, TimeGrain] = {
    len("YYYY"): "year",
    len("YYYY-MM"): "month",
    len("YYYY-MM-DD"): "day",
}


@dataclass(frozen=True, slots=True)
class TimePeriod:
    """A point has `start == end`, an interval `start < end`."""

    start: str
    end: str
    grain: TimeGrain


class FrameError(ValueError):
    """`category` is stable so callers can match on it."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


def reject_lone_surrogates(text: str) -> None:
    """An unpaired surrogate cannot round-trip through UTF-8."""
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in text):
        raise FrameError(
            "lone_surrogate", "string contains an unpaired UTF-16 surrogate"
        )


def normalize_role_keys(role_keys: Iterable[str]) -> tuple[str, ...]:
    """NFC-normalise, de-duplicate and sort `role_keys`.

    Refuses keys that collide after NFC, which would silently drop a role, and reserved column
    names.
    """
    seen: dict[str, str] = {}
    for raw_key in role_keys:
        if not isinstance(raw_key, str):
            raise FrameError(
                "schema_violation", f"role key must be a string, got {type(raw_key)!r}"
            )
        reject_lone_surrogates(raw_key)
        key = unicodedata.normalize("NFC", raw_key)
        if key in _RESERVED_COLUMN_NAMES:
            raise FrameError(
                "schema_violation",
                f"role key {raw_key!r} collides with the reserved column name {key!r}",
            )
        if key in seen and seen[key] != raw_key:
            raise FrameError(
                "schema_violation",
                f"role key {raw_key!r} collides with {seen[key]!r} after NFC "
                "normalisation",
            )
        seen[key] = raw_key
    return tuple(sorted(seen))


def derive_columns(
    role_keys: Iterable[str], *, reporting_organisation: bool = False
) -> tuple[str, ...]:
    roles = normalize_role_keys(role_keys)
    return (
        STAT_VAR_COLUMN,
        *roles,
        TIME_PERIOD_COLUMN,
        VALUE_COLUMN,
        UNIT_COLUMN,
        *FACET_IDENTITY_COLUMNS,
        *((REPORTING_ORGANISATION_COLUMN,) if reporting_organisation else ()),
        STATUS_COLUMN,
    )


def _is_derived_columns(columns: Sequence[str]) -> bool:
    roles = [column for column in columns if column not in _RESERVED_COLUMN_NAMES]
    return tuple(columns) == derive_columns(
        roles, reporting_organisation=REPORTING_ORGANISATION_COLUMN in columns
    )


def parse_time_period(value: str) -> TimePeriod:
    """A one-period window is spelled as the point, and `time_period` is never a number.

    Raises:
        FrameError: `invalid_time_period`.
    """
    match = _TIME_PERIOD_RE.fullmatch(value)
    if match is None:
        raise FrameError(
            "invalid_time_period",
            "time_period must be YYYY, YYYY-MM, or YYYY-MM-DD, zero-padded, "
            f"or two of them joined by '/': {value!r}",
        )
    start, end = match["start"], match["end"]
    grain = _GRAIN_BY_LENGTH[len(start)]
    if end is None:
        return TimePeriod(start=start, end=start, grain=grain)
    if len(end) != len(start):
        raise FrameError(
            "invalid_time_period",
            f"time_period interval ends must share one grain: {value!r}",
        )
    if start >= end:
        raise FrameError(
            "invalid_time_period",
            "time_period interval start must be before its end; "
            f"write a one-period window as the point: {value!r}",
        )
    return TimePeriod(start=start, end=end, grain=grain)


def validate_time_period(value: str) -> None:
    parse_time_period(value)


def validate_stat_var_ref(value: str) -> None:
    """`value` is already a non-empty NFC string."""
    if not value.startswith(STAT_VAR_REF_PREFIX):
        raise FrameError(
            "schema_violation",
            f"stat_var must be a dcid:-prefixed reference, got {value!r}",
        )


def validate_unit_request(request: Mapping[str, object]) -> None:
    """Validate a materialised cell's unit request. `currency` is a concrete code, never a role.

    Raises:
        FrameError: `invalid_unit`.
    """
    extra = set(request) - _UNIT_CELL_KEYS
    if extra:
        raise FrameError(
            "invalid_unit", f"unit request carries unknown member(s): {sorted(extra)!r}"
        )
    if "currency" not in request or "prices" not in request:
        raise FrameError(
            "invalid_unit", "unit request requires 'currency' and 'prices'"
        )

    currency = request["currency"]
    if not is_currency_code(currency):
        raise FrameError(
            "invalid_unit", f"currency must be upper-case ISO 4217: {currency!r}"
        )

    prices = request["prices"]
    # The type check runs first: an unhashable value would make `in` raise `TypeError`.
    if not isinstance(prices, str) or prices not in _UNIT_REQUEST_PRICES:
        raise FrameError("invalid_unit", f"invalid 'prices' enum value: {prices!r}")

    has_base_year = "base_year" in request
    if prices == "constant" and not has_base_year:
        raise FrameError("invalid_unit", "prices='constant' requires 'base_year'")
    if prices == "current" and has_base_year:
        raise FrameError(
            "invalid_unit", "'base_year' is only valid when prices='constant'"
        )
    if has_base_year:
        base_year = request["base_year"]
        if isinstance(base_year, bool) or not isinstance(base_year, int):
            raise FrameError("invalid_unit", "base_year must be an integer")
        if abs(base_year) > _JCS_MAX_SAFE_INTEGER:
            raise FrameError(
                "invalid_unit",
                f"base_year must be within the JCS-serialisable integer domain "
                f"(magnitude at most 2**53 - 1), got {base_year}",
            )
    if "recipe" in request:
        recipe = request["recipe"]
        if not isinstance(recipe, str) or not recipe:
            raise FrameError("invalid_unit", "recipe must be a non-empty string")
        try:
            reject_lone_surrogates(recipe)
        except FrameError as exc:
            raise FrameError("invalid_unit", f"recipe: {exc}") from exc
    if "deflation_basis" in request:
        basis = request["deflation_basis"]
        if not isinstance(basis, str) or basis not in DEFLATION_BASES:
            raise FrameError(
                "invalid_unit", f"invalid 'deflation_basis' enum value: {basis!r}"
            )
        if prices != "constant":
            raise FrameError(
                "invalid_unit",
                "'deflation_basis' is only valid when prices='constant'",
            )


@dataclass(frozen=True, slots=True)
class UnitRequest:
    """A converted frame's `unit` cell, immutable so a cell cannot change after rows are checked and
    sorted.
    """

    currency: str
    prices: str
    base_year: int | None = None
    recipe: str | None = None
    deflation_basis: DeflationBasis | None = None

    def as_json(self) -> dict[str, object]:
        result: dict[str, object] = {"currency": self.currency, "prices": self.prices}
        if self.base_year is not None:
            result["base_year"] = self.base_year
        if self.recipe is not None:
            result["recipe"] = self.recipe
        if self.deflation_basis is not None:
            result["deflation_basis"] = self.deflation_basis
        return result


@dataclass(frozen=True, slots=True)
class StatVarPart:
    """The side of a composed unit whose rows declare no unit: the indicator it counts."""

    stat_var: str

    def as_json(self) -> dict[str, object]:
        return {"stat_var": self.stat_var}


type UnitPart = str | UnitRequest | StatVarPart


@dataclass(frozen=True, slots=True)
class ComposedUnit:
    """A `unit` cell stating the unit of a quotient of two measures: the
    closed `{numerator, denominator}` shape `unit_cell_from_json` accepts,
    stored as a deeply immutable value like `UnitRequest`.

    Each side is a `UnitPart`. A side is never null and never itself a
    `ComposedUnit`.
    """

    numerator: UnitPart
    denominator: UnitPart

    def as_json(self) -> dict[str, object]:
        return {
            "numerator": unit_cell_to_json(self.numerator),
            "denominator": unit_cell_to_json(self.denominator),
        }


type UnitCell = str | UnitRequest | ComposedUnit


def unit_cell_to_json(
    cell: UnitCell | UnitPart | None,
) -> str | dict[str, object] | None:
    if cell is None or isinstance(cell, str):
        return cell
    return cell.as_json()


def unit_cell_from_json(value: object) -> UnitCell | None:
    """Validate the JSON form of a `unit` cell and return the cell.

    Raises:
        FrameError: `schema_violation`, `lone_surrogate` or `invalid_unit`.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = _normalize_text(value)
        if not text:
            raise FrameError("schema_violation", "unit must be a non-empty string")
        return text
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise FrameError("schema_violation", "unit request keys must be strings")
        unit = cast("Mapping[str, object]", value)
        if _COMPOSED_UNIT_KEYS & unit.keys():
            return _composed_unit_from_json(unit)
        return unit_request_from_json(unit)
    raise FrameError(
        "schema_violation",
        f"unit must be a string, mapping, or null, got {type(value)!r}",
    )


def validate_unit_cell(cell: object) -> None:
    """Refuse a hand-built cell that `unit_cell_from_json` would not return.

    Raises:
        FrameError: `invalid_unit`.
    """
    if cell is not None and not isinstance(cell, (str, UnitRequest, ComposedUnit)):
        raise FrameError(
            "invalid_unit",
            f"unit cell must be a string, UnitRequest, ComposedUnit, or None, "
            f"got {type(cell)!r}",
        )
    if isinstance(cell, ComposedUnit):
        for side in ("numerator", "denominator"):
            part = getattr(cell, side)
            if not isinstance(part, (str, UnitRequest, StatVarPart)):
                raise FrameError(
                    "invalid_unit",
                    f"composed unit {side} must be a string, UnitRequest, or "
                    f"StatVarPart, got {type(part)!r}",
                )
    try:
        canonical = unit_cell_from_json(unit_cell_to_json(cell))
    except FrameError as exc:
        raise FrameError("invalid_unit", f"invalid unit cell {cell!r}: {exc}") from exc
    if canonical != cell:
        raise FrameError(
            "invalid_unit",
            f"unit cell {cell!r} is not in the form validation gives it: {canonical!r}",
        )


def unit_request_from_json(request: Mapping[str, object]) -> UnitRequest:
    """Raises:
    FrameError: `invalid_unit`.
    """
    validate_unit_request(request)
    recipe = request.get("recipe")
    return UnitRequest(
        currency=unicodedata.normalize("NFC", cast(str, request["currency"])),
        prices=cast(str, request["prices"]),
        base_year=cast("int | None", request.get("base_year")),
        recipe=None
        if recipe is None
        else unicodedata.normalize("NFC", cast(str, recipe)),
        deflation_basis=cast("DeflationBasis | None", request.get("deflation_basis")),
    )


def _normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFC", value)
    reject_lone_surrogates(text)
    return text


def _composed_unit_from_json(unit: Mapping[str, object]) -> ComposedUnit:
    extra = set(unit) - _COMPOSED_UNIT_KEYS
    if extra:
        raise FrameError(
            "invalid_unit",
            f"composed unit carries unknown member(s): {sorted(extra)!r}",
        )
    if unit.keys() != _COMPOSED_UNIT_KEYS:
        raise FrameError(
            "invalid_unit", "composed unit requires 'numerator' and 'denominator'"
        )
    return ComposedUnit(
        numerator=_unit_part_from_json(unit["numerator"], side="numerator"),
        denominator=_unit_part_from_json(unit["denominator"], side="denominator"),
    )


def _unit_part_from_json(value: object, *, side: str) -> UnitPart:
    if isinstance(value, str):
        text = _normalize_text(value)
        if not text:
            raise FrameError(
                "invalid_unit", f"composed unit {side} must be a non-empty string"
            )
        return text
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise FrameError(
            "invalid_unit",
            f"composed unit {side} must be a unit ref, a unit request, or a "
            f"stat_var object, got {type(value)!r}",
        )
    part = cast("Mapping[str, object]", value)
    if _COMPOSED_UNIT_KEYS & part.keys():
        raise FrameError(
            "invalid_unit", f"composed unit {side} may not itself be a composed unit"
        )
    if STAT_VAR_COLUMN not in part:
        return unit_request_from_json(part)
    extra = set(part) - _STAT_VAR_PART_KEYS
    if extra:
        raise FrameError(
            "invalid_unit",
            f"composed unit {side} carries unknown member(s) beside 'stat_var': "
            f"{sorted(extra)!r}",
        )
    stat_var = part[STAT_VAR_COLUMN]
    if not isinstance(stat_var, str):
        raise FrameError(
            "invalid_unit",
            f"composed unit {side} stat_var must be a string, got {type(stat_var)!r}",
        )
    text = _normalize_text(stat_var)
    # Refused under the unit's category, since the `unit` cell is at fault.
    try:
        validate_stat_var_ref(text)
    except FrameError as exc:
        raise FrameError("invalid_unit", f"composed unit {side}: {exc}") from exc
    return StatVarPart(stat_var=text)


def cell_sort_key(cell: object) -> tuple:
    """Order: `None`, string, unit request, composed unit. Objects compare by their JCS text, whose
    byte order is code-point order.

    Strings must already be NFC-normalised.
    """
    if cell is None:
        return (0,)
    if isinstance(cell, str):
        return (1, cell)
    if isinstance(cell, UnitRequest):
        return (2, canonicalize(cell.as_json()))
    if isinstance(cell, ComposedUnit):
        return (3, canonicalize(cell.as_json()))
    if isinstance(cell, Mapping):
        rank = 3 if _COMPOSED_UNIT_KEYS & cell.keys() else 2
        return (rank, canonicalize(dict(cell)))
    raise FrameError(
        "schema_violation", f"cell of unsupported type for sorting: {type(cell)!r}"
    )


def row_sort_key(columns: Sequence[str], cells: Sequence[object]) -> tuple:
    """`value`, `status` and `reporting_organisation` are outside the grain, so rows differing only
    there are duplicates.
    """
    return tuple(
        cell_sort_key(cell)
        for column, cell in zip(columns, cells, strict=True)
        if column not in _NON_GRAIN_COLUMNS
    )
