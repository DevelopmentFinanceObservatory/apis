"""The model price table and the spend settings of `/v2`.

Spend is counted in integer micro-USD. A price per million tokens in US dollars is the price
per token in micro-USD, so a call's cost is its tokens times the prices, plus the per-call
price, rounded up to a whole micro-USD.

The most a call can cost is priced from its bounded input and the model's output-token limit,
the `max_output_tokens` the call is sent with. On Gemini that limit covers thinking and answer
together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MICROS_PER_USD = 1_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelPrice:
    """One model's prices and output-token limit.

    `assumed` marks a row whose prices are not the provider's published list prices for the
    model, so a reviewer replaces them before the ceiling is relied on.
    """

    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    call_usd: Decimal = Decimal(0)
    max_output_tokens: int
    assumed: bool


# Every row is assumed. The Gemini rows take the list prices of Gemini 2.5 Flash-Lite (US$0.10
# input and US$0.40 output per million tokens), and the output-token limits are round numbers
# to be set from the largest output and thought totals in recorded usage. Jev, TypeSafe's
# System One model, is priced per token like the others, with a per-call price on top.
PRICES: dict[str, ModelPrice] = {
    # `SearchSettings.engine_model`.
    "gemini-3.5-flash-lite": ModelPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal("0.40"),
        max_output_tokens=8_192,
        assumed=True,
    ),
    # `SearchSettings.move_decision_model`.
    "gemini-decision-1": ModelPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal("0.40"),
        max_output_tokens=1_024,
        assumed=True,
    ),
    # `SearchSettings.jev_model`. `max_output_tokens` is per question: answers are choices.
    "jev-1.13.0": ModelPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal("0.40"),
        call_usd=Decimal("0.0001"),
        max_output_tokens=16,
        assumed=True,
    ),
    "jev-1.14.0": ModelPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal("0.40"),
        call_usd=Decimal("0.0001"),
        max_output_tokens=16,
        assumed=True,
    ),
}


class UnpricedModel(LookupError):
    """The price table has no row for a model, so no reservation can be priced for its call."""


def price_of(model: str) -> ModelPrice:
    """The price table's row for `model`.

    Raises:
        UnpricedModel: the table has no row for `model`.
    """
    try:
        return PRICES[model]
    except KeyError:
        raise UnpricedModel(f"no price for model {model!r}") from None


def cost_micros(price: ModelPrice, *, input_tokens: int, output_tokens: int, calls: int = 1) -> int:
    """What `calls` calls cost in micro-USD, with `input_tokens` and `output_tokens` summed over
    them, rounded up to a whole micro-USD."""
    usd_micros = (
        input_tokens * price.input_usd_per_million
        + output_tokens * price.output_usd_per_million
        + calls * price.call_usd * MICROS_PER_USD
    )
    return math.ceil(usd_micros)


def max_cost_micros(price: ModelPrice, *, input_tokens: int, calls: int = 1) -> int:
    """The most `calls` calls can cost in micro-USD, each with at most `input_tokens` of input
    and the model's output-token limit."""
    return cost_micros(
        price,
        input_tokens=calls * input_tokens,
        output_tokens=calls * price.max_output_tokens,
        calls=calls,
    )


class SpendSettings(BaseSettings):
    """The daily model-spend ceiling and its split by tier.

    `DFO_SPEND_CEILING_USD` is the owner's ceiling for one UTC day. Anonymous callers share
    `DFO_SPEND_ANONYMOUS_SHARE` of it, and spend at most `DFO_SPEND_ANONYMOUS_HOURLY_FRACTION`
    of that share in one clock hour. Signed-in and first-party callers share the rest.
    """

    model_config = SettingsConfigDict(env_prefix="DFO_SPEND_", extra="ignore")

    ceiling_usd: Decimal = Field(default=Decimal(10), ge=0)
    anonymous_share: Decimal = Field(default=Decimal("0.4"), ge=0, le=1)
    anonymous_hourly_fraction: Decimal = Field(default=Decimal(1) / Decimal(6), gt=0, le=1)

    @property
    def ceiling_micros(self) -> int:
        return int(self.ceiling_usd * MICROS_PER_USD)

    @property
    def anonymous_micros(self) -> int:
        """The anonymous tier's share of a day, in micro-USD."""
        return int(self.ceiling_usd * self.anonymous_share * MICROS_PER_USD)

    @property
    def other_micros(self) -> int:
        """The signed-in and first-party tiers' share of a day, in micro-USD."""
        return self.ceiling_micros - self.anonymous_micros

    @property
    def anonymous_hourly_micros(self) -> int:
        """The most anonymous callers spend in one clock hour, in micro-USD."""
        return int(self.anonymous_micros * self.anonymous_hourly_fraction)
