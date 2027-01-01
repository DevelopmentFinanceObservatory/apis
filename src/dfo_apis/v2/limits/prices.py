"""The model price table and the spend settings of `/v2`, in integer micro-USD.

A price in US dollars per million tokens is the price per token in micro-USD. Every row bounds a
call's cost by construction: its input is bounded, and its output is either capped by the client,
thinking tokens included, or not billed. A client with no output cap may only use a row that bills
no output.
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
    """A row with no output price bills no output."""

    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    call_usd: Decimal = Decimal(0)
    max_output_tokens: int

    @property
    def bills_output(self) -> bool:
        return self.output_usd_per_million > 0


# List price from docs.typesafe.ai/models, output free. Every request reserves Jev's documented
# maximum input (`jev_split.JEV_REQUEST_TOKENS`).
_JEV = TokenPrice(
    input_usd_per_million=Decimal("0.042"),
    output_usd_per_million=Decimal(0),
    max_output_tokens=0,
)

# List prices: Gemini from aistudio.google.com/docs/pricing, thinking tokens billed as output.
PRICES: dict[str, TokenPrice] = {
    # The cap is eight times the largest finished answer seen (bind, 2,044 tokens), leaving room for
    # thinking tokens. A looping answer is cut there and fails as `LLMInfraError`.
    "gemini-3.5-flash-lite": TokenPrice(
        input_usd_per_million=Decimal("0.30"),
        output_usd_per_million=Decimal("2.50"),
        max_output_tokens=16_384,
    ),
    # Bills input only, so its client sends no cap.
    "gemini-decision-1": TokenPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal(0),
        max_output_tokens=0,
    ),
    "jev-1.13.0": _JEV,
    "jev-1.14.0": _JEV,
}


class UnpricedModel(LookupError):
    """The price table has no row for a model."""


def check_priced(models: Iterable[str]) -> None:
    """Refuse to start serving spend with a configured model the price table lacks."""
    missing = sorted({model for model in models if model not in PRICES})
    if missing:
        raise UnpricedModel(f"no price for configured models {missing!r}; add rows to PRICES")


def price_of(model: str) -> TokenPrice:
    """Raises `UnpricedModel`."""
    try:
        return PRICES[model]
    except KeyError:
        raise UnpricedModel(f"no price for model {model!r}") from None


def cost_micros(price: TokenPrice, *, input_tokens: int, output_tokens: int, calls: int = 1) -> int:
    """`input_tokens` and `output_tokens` are summed over the `calls`. Rounds up."""
    usd_micros = (
        input_tokens * price.input_usd_per_million
        + output_tokens * price.output_usd_per_million
        + calls * price.call_usd * MICROS_PER_USD
    )
    return math.ceil(usd_micros)


def max_cost_micros(price: TokenPrice, *, input_tokens: int, calls: int = 1) -> int:
    """Assumes the row's output-token limit."""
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

    One anonymous or signed-in caller is refused once it has spent `DFO_SPEND_CALLER_FRACTION`
    of its share in a day, so it passes that by at most its last answer. An address that calls
    through the public MCP server has `DFO_SPEND_MCP_ADDRESS_FRACTION` in its place, since the
    users of an assistant share it. An address, by both ways of asking together, also spends at most
    `DFO_SPEND_CALLER_HOURLY_FRACTION` of the anonymous hour, so no address takes the hour from
    the others. A fraction of 1 sets no such cap (`ledger.SpendLedger.reserve`).
    """

    model_config = SettingsConfigDict(env_prefix="DFO_SPEND_", extra="ignore")

    ceiling_usd: Decimal = Field(default=Decimal(10), ge=0)
    anonymous_share: Decimal = Field(default=Decimal("0.4"), ge=0, le=1)
    anonymous_hourly_fraction: Decimal = Field(default=Decimal(1) / Decimal(6), gt=0, le=1)
    caller_fraction: Decimal = Field(default=Decimal("0.1"), gt=0, le=1)
    mcp_address_fraction: Decimal = Field(default=Decimal("0.5"), gt=0, le=1)
    caller_hourly_fraction: Decimal = Field(default=Decimal("0.5"), gt=0, le=1)

    @property
    def ceiling_micros(self) -> int:
        return int(self.ceiling_usd * MICROS_PER_USD)

    @property
    def anonymous_micros(self) -> int:
        return int(self.ceiling_usd * self.anonymous_share * MICROS_PER_USD)

    @property
    def other_micros(self) -> int:
        return self.ceiling_micros - self.anonymous_micros

    @property
    def anonymous_hourly_micros(self) -> int:
        return int(self.anonymous_micros * self.anonymous_hourly_fraction)
