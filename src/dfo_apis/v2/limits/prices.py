"""The model price table and the spend settings of `/v2`.

Spend is counted in integer micro-USD. A price per million tokens in US dollars is the price
per token in micro-USD, so a call's cost is its tokens times the prices, plus the per-call
price, rounded up to a whole micro-USD.

The most a call can cost is priced from its bounded input and the model's output-token limit.
Every Gemini generate_content call is sent with that limit as its `max_output_tokens`, which
covers thinking and answer together, so its reservation bounds it
(`dfo_apis.search.runtime.clients.llm`). The Gemini Decisions API bills no output tokens, so its
row's limit is 0. Jev's limit is per question, since its answers are choices.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MICROS_PER_USD = 1_000_000


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelPrice:
    """One model's prices and output-token limit (module docstring).

    `assumed` marks a row whose prices are not the provider's
    published list prices for the model, so a reviewer replaces them before the ceiling is
    relied on.
    """

    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    call_usd: Decimal = Decimal(0)
    max_output_tokens: int
    assumed: bool


# Every row is assumed. The Gemini rows take the list prices of Gemini 2.5 Flash-Lite (US$0.10
# input and US$0.40 output per million tokens). Jev, TypeSafe's System One model, is priced per
# token like the others, with a per-call price on top.
PRICES: dict[str, ModelPrice] = {
    # `SearchSettings.engine_model`. The bank's largest finished answers in candidate tokens,
    # over 3,386 calls, by stage: bind 2,044, extract 249, exclusion_read 155, stated_words
    # 112, quantity 35. One more bind answer looped to 65,519 tokens, the model's own limit;
    # the cap cuts such an answer, which fails as `LLMInfraError`. The cap of 16,384 is eight
    # times the largest finished answer, leaving room for thinking tokens, which the bank does
    # not record. The bank should record `thoughts_token_count` before the release that turns
    # spend on, to confirm the cap cuts no answer the model finishes today.
    "gemini-3.5-flash-lite": ModelPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal("0.40"),
        max_output_tokens=16_384,
        assumed=True,
    ),
    # `SearchSettings.move_decision_model`. The Decisions API bills input tokens only; the
    # bank's 15 decision calls carry no usage.
    "gemini-decision-1": ModelPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal("0.40"),
        max_output_tokens=0,
        assumed=True,
    ),
    # `SearchSettings.jev_model`. `max_output_tokens` is per question: answers are choices.
    # The bank holds no Jev call.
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


def check_priced(models: Iterable[str]) -> None:
    """Refuse to start serving spend with a configured model the price table lacks.

    Raises:
        UnpricedModel: the table has no row for one of `models`, all of them named.
    """
    missing = sorted({model for model in models if model not in PRICES})
    if missing:
        raise UnpricedModel(f"no price for configured models {missing!r}; add rows to PRICES")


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
