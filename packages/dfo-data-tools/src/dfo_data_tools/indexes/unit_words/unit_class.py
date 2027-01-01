"""Which class an indicator's unit falls in, and whether it changes what the number means, so that a
heading states it.

Per head is a `PerCapita` or `Count_Person` denominator, except under a percentage or a registry
rate, which state their base.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal

from dfo_spec_kit.units import (
    Money,
    Other,
    Percent,
    Rate,
    RelativeChange,
    UnpricedMoney,
    parse_unit,
)

PER_CAPITA_DENOMINATOR: Final = "PerCapita"
"""A `Count_Person` denominator is per person too, except under a rate or percentage."""

PER_HEAD_DENOMINATORS: Final = frozenset({"Count_Person", PER_CAPITA_DENOMINATOR})
_DENOMINATOR_NOUNS: Final[Mapping[str, str]] = {
    "Amount_EconomicActivity_ExportsOfGoodsServicesAndPrimaryIncome_Nominal": (
        "exports of goods, services and primary income"
    ),
    "Amount_EconomicActivity_GrossNationalIncome_Nominal": "GNI",
    "PrimaryIncome_EconomicUnit_GrossOfFixedCapitalConsumption_Nominal": "GNI",
    "ValueAdded_EconomicProduction_IncludingProductTaxes_GrossOfFixedCapitalConsumption_Nominal": (
        "GDP"
    ),
    (
        "ValueAdded_EconomicProduction_IncludingProductTaxes_GrossOfFixedCapitalConsumption"
        "_CyclicallyAdjusted_RealValue"
    ): "potential GDP",
}
"""Nouns for the ratio denominators of IDS and WEO."""

_PURCHASING_POWER_UNITS: Final = frozenset(
    {"PPPInternationalDollar", "InternationalDollar", "PurchasingPowerStandard"}
)
_PLAIN_CURRENCY: Final = "USD"

_NATIONAL_CURRENCY: Final = "NationalCurrency"
_UN_UNITS: Final = "undata/UNIT_MEASURE-"
_CURRENCY_PART: Final = re.compile(
    r"(?:RATIO_)?CR_(?P<currency>[A-Z]{3})?(?P<purchasing_power>_PPP)?"
)

type UnnamedCurrency = Literal["USD", "international", "local", "other"]
"""`local` is each place's currency, `international` is purchasing-power dollars, and `other` one
unnamed or the same everywhere.
"""

type UnitKind = Literal[
    "currency", "purchasing_power", "percent", "relative_change", "other", "none"
]
"""`relative_change` is a fraction of the start value, and `none` means the series names no unit."""

RATIO_KINDS: Final[frozenset[UnitKind]] = frozenset({"percent", "relative_change"})
"""These add across no entities, and a per-person denominator makes no per-head amount of them."""

type Prices = Literal["current", "constant"]


def is_known_non_currency(unit: str) -> bool:
    """Such a unit cannot be a graph currency, so classification need not read `currency_units()`."""
    value = parse_unit(unit)
    return not isinstance(value, Money | UnpricedMoney | Other) or unit in _PURCHASING_POWER_UNITS


def is_purchasing_power(unit: str) -> bool:
    return unit in _PURCHASING_POWER_UNITS


def is_unnamed_currency(unit: str) -> bool:
    return unnamed_currency(unit) is not None


def unnamed_currency(unit: str) -> UnnamedCurrency | None:
    """The currency of a money unit the unit registry cannot read, else `None`. A ratio to a
    currency is no money.
    """
    if isinstance(parse_unit(unit), Money | UnpricedMoney):
        return None
    if unit == _NATIONAL_CURRENCY:
        return "local"
    if not unit.startswith(_UN_UNITS):
        return None
    found = _CURRENCY_PART.match(unit.removeprefix(_UN_UNITS))
    if found is None:
        return None
    if found["currency"] == "USD":
        return "international" if found["purchasing_power"] else "USD"
    return "local" if found["currency"] in ("LCU", "XDC") else "other"


def is_per_head_denominator(denominator: str | None) -> bool:
    return denominator in PER_HEAD_DENOMINATORS


def denominator_noun(denominator: str | None) -> str | None:
    """Per-head denominators have none, since the unit class says "per capita"."""
    if denominator is None:
        return None
    return _DENOMINATOR_NOUNS.get(denominator)


@dataclass(frozen=True, slots=True)
class UnitClass:
    """The class of an indicator's unit and denominator.

    A `rate` sets neither `per_head` nor `ratio_denominator`, since its base is the denominator.
    """

    kind: UnitKind
    unit: str | None
    currency: str | None
    per_head: bool
    ratio_denominator: str | None
    base_year: int | None = None
    rate: Rate | None = None
    prices: Prices | None = None
    chained: bool = False

    @property
    def changes_magnitude(self) -> bool:
        """False for US dollars and unclassified units, which the byline states."""
        if self.per_head or self.rate is not None or self.ratio_denominator is not None:
            return True
        if self.kind in RATIO_KINDS or self.kind == "purchasing_power":
            return True
        return self.kind == "currency" and self.currency != _PLAIN_CURRENCY


def rate_phrase(rate: Rate) -> str:
    base = f"per {rate.count_base:,}"
    return base if rate.counted is None else f"{base} {rate.counted}"


def classify_unit(
    *,
    unit: str | None,
    denominator: str | None,
    currency_units: Mapping[str, str],
) -> UnitClass:
    """Classify an indicator's unit and denominator.

    A rate takes the place of the denominator. A per-head denominator under a percentage sets
    neither `per_head` nor `ratio_denominator`.
    """
    value = parse_unit(unit) if unit is not None else None
    currency: str | None = None
    if isinstance(value, Money | UnpricedMoney):
        currency = value.currency
    elif unit is not None:
        currency = currency_units.get(unit)
    kind: UnitKind
    if unit is None:
        kind = "none"
    elif currency is not None:
        kind = "currency"
    elif unit in _PURCHASING_POWER_UNITS:
        kind = "purchasing_power"
    elif isinstance(value, Percent):
        kind = "percent"
    elif isinstance(value, RelativeChange):
        kind = "relative_change"
    else:
        kind = "other"
    rate = value if isinstance(value, Rate) else None
    per_head = rate is None and kind not in RATIO_KINDS and is_per_head_denominator(denominator)
    money = value if isinstance(value, Money) else None
    return UnitClass(
        kind=kind,
        unit=unit,
        currency=currency,
        per_head=per_head,
        ratio_denominator=None
        if rate is not None or is_per_head_denominator(denominator)
        else denominator,
        base_year=money.base_year if money is not None else None,
        rate=rate,
        prices=money.prices if money is not None else None,
        chained=money is not None and money.chained,
    )
