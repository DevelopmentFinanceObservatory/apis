"""One typed value per unit ref, from `registries/units.json` through its packaged mirror.

Money with unstated prices is `UnpricedMoney`, and it and constant-price money with no `base_year`
raise `TypeError` on comparison or hashing. `parse_unit` returns a new object each call, so `in` on
two parses raises too.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib import resources
from types import MappingProxyType
from typing import Any, Literal

from dfo_spec_kit.currency import is_currency_code

Prices = Literal["current", "constant"]

_PRICES: frozenset[str] = frozenset(("current", "constant"))

_QUALIFIER_PRICES: dict[str, Prices] = {
    "Nominal": "current",
    "RealValue": "constant",
}


def _require_currency(currency: object) -> None:
    if not is_currency_code(currency):
        raise ValueError(f"currency must be a currency code: {currency!r}")


@dataclass(frozen=True, slots=True, eq=False)
class Money:
    """An amount of one currency at a stated price basis.

    A chain-linked amount never equals a fixed-base one. A constant-price value with no `base_year`
    raises `TypeError` on `==`, `!=` and `hash`.
    """

    currency: str
    prices: Prices
    base_year: int | None = None
    chained: bool = False

    def __post_init__(self) -> None:
        _require_currency(self.currency)
        # The str check runs first: `in` on a frozenset raises `TypeError` for an unhashable value.
        if not isinstance(self.prices, str) or self.prices not in _PRICES:
            raise ValueError(f"invalid prices: {self.prices!r}")
        if self.base_year is not None:
            # bool is an int subclass, and True would equal 1.
            if type(self.base_year) is not int:
                raise ValueError(f"base_year must be an int: {self.base_year!r}")
            if self.prices != "constant":
                raise ValueError("base_year is only valid when prices='constant'")
        if type(self.chained) is not bool:
            raise ValueError(f"chained must be a bool: {self.chained!r}")
        if self.chained and self.prices != "constant":
            raise ValueError("chained is only valid when prices='constant'")

    @property
    def base_year_unknown(self) -> bool:
        return self.prices == "constant" and self.base_year is None

    def _key(self) -> tuple[object, ...]:
        return (self.currency, self.prices, self.base_year, self.chained)

    def _refuse_unknown_base_year(self) -> None:
        if self.base_year_unknown:
            raise TypeError(
                f"money in {self.currency} at constant prices in an unstated "
                "base year cannot be compared"
            )

    def __eq__(self, other: object) -> bool:
        self._refuse_unknown_base_year()
        if not isinstance(other, Money):
            return NotImplemented
        other._refuse_unknown_base_year()
        return self._key() == other._key()

    def __hash__(self) -> int:
        self._refuse_unknown_base_year()
        return hash((Money, *self._key()))

    def as_json(self) -> dict[str, object]:
        return {
            "kind": "money",
            "currency": self.currency,
            "prices": self.prices,
            "base_year": self.base_year,
            "chained": self.chained,
        }


@dataclass(frozen=True, slots=True, eq=False)
class UnpricedMoney:
    """Money whose ref states no price basis. It raises `TypeError` on comparison and is unhashable.
    `complete_prices` makes it comparable.
    """

    currency: str

    def __post_init__(self) -> None:
        _require_currency(self.currency)

    def __eq__(self, other: object) -> bool:
        raise TypeError(
            f"money in {self.currency} with unstated prices cannot be compared; "
            "complete it with complete_prices"
        )

    __hash__ = None

    def as_json(self) -> dict[str, object]:
        return {"kind": "unpriced_money", "currency": self.currency}


@dataclass(frozen=True, slots=True)
class Percent:
    """A stored 5 is 5 per cent."""

    def as_json(self) -> dict[str, object]:
        return {"kind": "percent"}


@dataclass(frozen=True, slots=True)
class RelativeChange:
    """A stored 0.05 is a rise of 5 per cent. Distinct from `Percent`, so a growth rate never pairs
    with a share.
    """

    def as_json(self) -> dict[str, object]:
        return {"kind": "relative_change"}


@dataclass(frozen=True, slots=True)
class Count:
    def as_json(self) -> dict[str, object]:
        return {"kind": "count"}


@dataclass(frozen=True, slots=True)
class Rate:
    """A stored 12 with `count_base` 1000 and `counted` `people` is 12 per 1,000 people."""

    count_base: int
    counted: str | None

    def __post_init__(self) -> None:
        # bool is an int subclass, and True would equal 1.
        if type(self.count_base) is not int or self.count_base < 2:
            raise ValueError(f"count_base must be an int above 1: {self.count_base!r}")
        if self.counted is not None and (
            not isinstance(self.counted, str) or not self.counted
        ):
            raise ValueError(
                f"counted must be a non-empty string or None: {self.counted!r}"
            )

    def as_json(self) -> dict[str, object]:
        return {
            "kind": "rate",
            "count_base": self.count_base,
            "counted": self.counted,
        }


@dataclass(frozen=True, slots=True)
class Other:
    ref: str

    def as_json(self) -> dict[str, object]:
        return {"kind": "other", "ref": self.ref}


type Unit = Money | UnpricedMoney | Percent | RelativeChange | Count | Rate | Other


def _currency_of(
    ref: str, prefixes: tuple[str, ...], codes: frozenset[str]
) -> str | None:
    """After the empty prefix the code must be in `codes`, so `TEU` is not money."""
    for prefix in prefixes:
        code = ref[len(prefix) :]
        if (
            ref.startswith(prefix)
            and is_currency_code(code)
            and (prefix or code in codes)
        ):
            return code
    return None


_MONEY_MEMBERS = frozenset(
    ("ref", "kind", "currency", "prices", "base_year", "chained", "evidence")
)
_UNPRICED_MONEY_MEMBERS = frozenset(("ref", "kind", "currency", "prices", "evidence"))
_BARE_MEMBERS = frozenset(("ref", "kind", "evidence"))
_RATE_MEMBERS = frozenset(("ref", "kind", "count_base", "counted", "evidence"))


def _require_members(row: dict[str, Any], members: frozenset[str]) -> None:
    if set(row) != members:
        raise ValueError(
            f"unit row {row.get('ref')!r} of kind {row.get('kind')!r} must carry "
            f"exactly {sorted(members)}, got {sorted(row)}"
        )
    evidence = row["evidence"]
    if not isinstance(evidence, str) or not evidence:
        raise ValueError(
            f"unit row {row.get('ref')!r} evidence must be a non-empty string: "
            f"{evidence!r}"
        )


_BARE_KINDS: dict[str, type[Percent | RelativeChange | Count]] = {
    "percent": Percent,
    "relative_change": RelativeChange,
    "count": Count,
}


def _row_to_unit(row: dict[str, Any]) -> Unit:
    match row.get("kind"):
        case "money" if row.get("prices") is None:
            _require_members(row, _UNPRICED_MONEY_MEMBERS)
            return UnpricedMoney(currency=row["currency"])
        case "money":
            _require_members(row, _MONEY_MEMBERS)
            return Money(
                currency=row["currency"],
                prices=row["prices"],
                base_year=row["base_year"],
                chained=row["chained"],
            )
        case "percent" | "relative_change" | "count" as kind:
            _require_members(row, _BARE_MEMBERS)
            return _BARE_KINDS[kind]()
        case "rate":
            _require_members(row, _RATE_MEMBERS)
            return Rate(count_base=row["count_base"], counted=row["counted"])
        case kind:
            raise ValueError(f"unit row {row.get('ref')!r} has unknown kind {kind!r}")


def _read_registry() -> dict[str, Any]:
    text = (
        resources.files("dfo_spec_kit.units")
        .joinpath("units.json")
        .read_text(encoding="utf-8")
    )
    data = json.loads(text)
    if data["format_version"] != 2:
        raise ValueError(
            f"unknown units.json format_version {data['format_version']!r}"
        )
    return data


def _load_registry(
    data: dict[str, Any],
) -> tuple[tuple[str, ...], frozenset[str], dict[str, Unit]]:
    prefixes = tuple(data["currency_prefixes"])
    codes = frozenset(data["currency_codes"])
    declared: dict[str, Unit] = {}
    for row in data["units"]:
        ref = row["ref"]
        if ref in declared:
            raise ValueError(f"unit ref declared twice: {ref!r}")
        if _currency_of(ref, prefixes, codes) is not None:
            raise ValueError(f"unit ref {ref!r} is declared and matches a prefix rule")
        declared[ref] = _row_to_unit(row)
    return prefixes, codes, declared


def _load_nouns(
    data: dict[str, Any], codes: frozenset[str]
) -> tuple[Mapping[str, str], Mapping[str, str]]:
    plural: dict[str, str] = {}
    singular: dict[str, str] = {}
    for code, nouns in data["currency_nouns"].items():
        if code not in codes:
            raise ValueError(f"currency noun for an unlisted code: {code!r}")
        plural[code] = nouns["plural"]
        singular[code] = nouns["singular"]
    return MappingProxyType(plural), MappingProxyType(singular)


_REGISTRY = _read_registry()
_CURRENCY_PREFIXES, _CURRENCY_CODES, _DECLARED = _load_registry(_REGISTRY)

_PLURAL_NOUNS, _SINGULAR_NOUNS = _load_nouns(_REGISTRY, _CURRENCY_CODES)

# Cased as it reads mid-sentence.
CURRENCY_NOUNS: Mapping[str, str] = _PLURAL_NOUNS

CURRENCY_SINGULAR_NOUNS: Mapping[str, str] = _SINGULAR_NOUNS


def currency_noun(currency: str, *, label: str | None = None) -> str:
    """The registry's noun, else a non-empty `label`, else the code."""
    return CURRENCY_NOUNS.get(currency) or label or currency


def parse_unit(ref: str) -> Unit:
    """Returns a new object on every call, since a shared instance would let `x in [y]` match an
    incomparable value by identity.
    """
    currency = _currency_of(ref, _CURRENCY_PREFIXES, _CURRENCY_CODES)
    if currency is not None:
        return UnpricedMoney(currency=currency)
    declared = _DECLARED.get(ref)
    return replace(declared) if declared is not None else Other(ref=ref)


def complete_prices(unit: Unit, *, measurement_qualifier: str | None) -> Unit:
    """Give unpriced money the price basis the indicator's `measurementQualifier` states."""
    if not isinstance(unit, UnpricedMoney):
        return unit
    prices = _QUALIFIER_PRICES.get(measurement_qualifier or "")
    return unit if prices is None else Money(currency=unit.currency, prices=prices)


__all__ = [
    "CURRENCY_NOUNS",
    "CURRENCY_SINGULAR_NOUNS",
    "Count",
    "Money",
    "Other",
    "Percent",
    "Prices",
    "Rate",
    "RelativeChange",
    "Unit",
    "UnpricedMoney",
    "complete_prices",
    "currency_noun",
    "parse_unit",
]
