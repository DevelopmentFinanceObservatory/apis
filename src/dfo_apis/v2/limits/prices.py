"""The model price table and the spend settings of `/v2`.

Spend is counted in integer micro-USD. A price per million tokens in US dollars is the price
per token in micro-USD, so a call's cost is its tokens times the prices, plus the per-call
fee, rounded up to a whole micro-USD.

A row bounds a call's cost one of two ways. A `TokenPrice` row prices the call's bounded input
and the model's output-token limit, which the client sends with the call, so the provider stops
the answer there: every Gemini generate_content call is sent with that limit as its
`max_output_tokens`, which covers thinking and answer together
(`dfo_apis.search.runtime.clients.llm`). A client that sends no cap can use a `TokenPrice` row
only when the row bills no output, as the Gemini Decisions API's does. A `FlatPrice` row
reserves a fixed amount per call, for a model whose output no client can cap. Both settle a call
to its reported tokens at the row's prices, and a settlement above the reservation is recorded
as it is and logged as an overshoot (`dfo_apis.v2.limits.spend`).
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
class TokenPrice:
    """A model's prices and the output-token limit its client sends with every call (module
    docstring). A row with no output price bills no output, so a client without a cap can use
    it.

    `assumed` marks a row whose prices are not the provider's published list prices for the
    model, so they need replacing before the ceiling is relied on.
    """

    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    call_usd: Decimal = Decimal(0)
    max_output_tokens: int
    assumed: bool

    @property
    def bills_output(self) -> bool:
        return self.output_usd_per_million > 0


@dataclass(frozen=True, slots=True, kw_only=True)
class FlatPrice:
    """A model reserved at `reserve_usd` per call, and settled at its reported tokens at the
    per-token prices plus `call_usd` (module docstring). `assumed` as on `TokenPrice`."""

    reserve_usd: Decimal
    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    call_usd: Decimal = Decimal(0)
    assumed: bool


type ModelPrice = TokenPrice | FlatPrice

_JEV_INPUT_USD_PER_MILLION = Decimal("0.10")
_JEV_OUTPUT_USD_PER_MILLION = Decimal("0.40")
_JEV_CALL_USD = Decimal("0.0001")
# The p99.9 Jev request below at Jev's per-token prices, plus the per-call fee:
# 94,684 x 0.10 + 21,812 x 0.40 micro-USD + 100 micro-USD = US$0.0182932.
_JEV_RESERVE_USD = (
    94_684 * _JEV_INPUT_USD_PER_MILLION + 21_812 * _JEV_OUTPUT_USD_PER_MILLION
) / MICROS_PER_USD + _JEV_CALL_USD


def _jev_price() -> FlatPrice:
    return FlatPrice(
        reserve_usd=_JEV_RESERVE_USD,
        input_usd_per_million=_JEV_INPUT_USD_PER_MILLION,
        output_usd_per_million=_JEV_OUTPUT_USD_PER_MILLION,
        call_usd=_JEV_CALL_USD,
        assumed=True,
    )


# Every row is assumed. The Gemini rows take the list prices of Gemini 2.5 Flash-Lite (US$0.10
# input and US$0.40 output per million tokens). Jev, TypeSafe's System One model, is priced per
# token like the others, with a per-call fee on top.
PRICES: dict[str, ModelPrice] = {
    # `SearchSettings.engine_model`. The bank's largest finished answers in candidate tokens,
    # over 3,386 calls, by stage: bind 2,044, extract 249, exclusion_read 155, stated_words
    # 112, quantity 35. One more bind answer looped to 65,519 tokens, the model's own limit;
    # the cap cuts such an answer, which fails as `LLMInfraError`. The cap of 16,384 is eight
    # times the largest finished answer, leaving room for thinking tokens, which the bank does
    # not record. Recording `thoughts_token_count` in the bank would confirm that the cap cuts
    # no answer the model finishes.
    "gemini-3.5-flash-lite": TokenPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal("0.40"),
        max_output_tokens=16_384,
        assumed=True,
    ),
    # `SearchSettings.move_decision_model`. The Decisions API bills input tokens only, so the
    # row has no output price and its client sends no cap. The bank's 15 decision calls carry
    # no usage.
    "gemini-decision-1": TokenPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal(0),
        max_output_tokens=0,
        assumed=True,
    ),
    # `SearchSettings.jev_model`. Jev takes no output-token cap, so each call reserves a flat
    # US$0.0182932: the p99.9 of the Jev tokens one search request used, at Jev's per-token
    # prices plus the fee. The figures are per-request sums over the 6,043 requests with Jev
    # usage in 25 recorded e2e runs, so the row over-reserves a single call:
    #
    #   Jev tokens per request   p50     p99      p99.9    max
    #   input                    8,189   60,357   94,684   97,907
    #   output                   1,824   13,480   21,812   22,694
    #
    # The next measurement is per call, from the Jev tokens and chunks each `binder_part` log
    # line records.
    "jev-1.13.0": _jev_price(),
    "jev-1.14.0": _jev_price(),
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
    """The most `calls` calls can cost in micro-USD: for a `TokenPrice` row, each with at most
    `input_tokens` of input and the model's output-token limit; for a `FlatPrice` row, its
    reservation per call."""
    if isinstance(price, FlatPrice):
        return calls * math.ceil(price.reserve_usd * MICROS_PER_USD)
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
