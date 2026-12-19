"""The model price table and the spend settings of `/v2`.

Spend is counted in integer micro-USD. A price per million tokens in US dollars is the price
per token in micro-USD. So a call's cost is its tokens times the prices, plus the per-call
fee, rounded up to a whole micro-USD.

Every row bounds a call's cost by construction: its input is bounded, and its output is either
capped by the client or not billed. A Gemini generate_content call is sent with the row's
output-token limit as its `max_output_tokens`. That limit covers thinking and answer together
(`dfo_apis.search.runtime.clients.llm`), so the provider stops the answer there. Flash-Lite
bills thinking tokens at its output price. A client that
puts no cap on output can use a row only when the row bills no output, as the Gemini Decisions API's
and Jev's do. A call settles to its reported tokens at the row's prices. The ledger charges a
settlement at most its reservation, so no settlement passes a ceiling, and a cost above the
reservation is logged as an overshoot, a broken bound (`dfo_apis.v2.limits.spend`).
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
    """A model's list prices and the output-token limit its client sends with every call
    (module docstring). A row with no output price bills no output, so a client without a cap
    can use it.
    """

    input_usd_per_million: Decimal
    output_usd_per_million: Decimal
    call_usd: Decimal = Decimal(0)
    max_output_tokens: int

    @property
    def bills_output(self) -> bool:
        return self.output_usd_per_million > 0


# Jev's documented list price is US$0.042 per million input tokens, output free, no call fee
# (docs.typesafe.ai/models, "Current models"). The rows bill no output, so the client puts
# no cap on output, and every request reserves Jev's documented per-request maximum input
# (`jev_split.JEV_REQUEST_TOKENS`).
_JEV = TokenPrice(
    input_usd_per_million=Decimal("0.042"),
    output_usd_per_million=Decimal(0),
    max_output_tokens=0,
)

# The Gemini rows are Google's list prices (aistudio.google.com/docs/pricing). Flash-Lite is
# # US$0.30 input and US$2.50 output per million tokens, thinking tokens billed as output. The
# # Decisions API is US$0.10 input, output not billed.
PRICES: dict[str, TokenPrice] = {
    # `SearchSettings.engine_model` and `SearchSettings.parser_fallback_model`. The bank's
    # largest finished answers in candidate tokens, by stage: bind 2,044, stated_words 112. The
    # largest fallback reading of the 533 in `tests/fixtures/llm_responses.json` is 753
    # characters of JSON. One more bind answer looped to 65,519 tokens, the model's limit;
    # the cap cuts such an answer, which fails as `LLMInfraError`. The cap of 16,384 is eight
    # times the largest finished answer, leaving room for thinking tokens, which the bank does
    # not record.
    "gemini-3.5-flash-lite": TokenPrice(
        input_usd_per_million=Decimal("0.30"),
        output_usd_per_million=Decimal("2.50"),
        max_output_tokens=16_384,
    ),
    # `SearchSettings.move_decision_model`. The Decisions API bills input tokens only, so the
    # row has no output price and its client does not send a cap. The bank's 15 decision calls have
    # no usage.
    "gemini-decision-1": TokenPrice(
        input_usd_per_million=Decimal("0.10"),
        output_usd_per_million=Decimal(0),
        max_output_tokens=0,
    ),
    # `SearchSettings.jev_model`, at the documented price above.
    "jev-1.13.0": _JEV,
    "jev-1.14.0": _JEV,
}


ANSWER_STAGE_CALLS = {"extract": 1, "exclusion_read": 2, "stated_words": 1, "quantity": 1}
"""The model calls a route 4 answer can run before it binds, by stage: two samples of the
exclusion read (`clients.llm.two_samples`), one call of each other stage. Binding adds one
call per part (`ANSWER_BIND_CALLS_PER_PART`)."""
ANSWER_BIND_CALLS_PER_PART = 1
ANSWER_INPUT_TOKENS_PER_CALL = 16_384
"""The input allowance of each stage call in an answer's reservation (`answer_reserve_micros`).
A call whose bound passes what the answer has left reserves more for itself."""


def answer_reserve_micros(price: TokenPrice, *, parts: int) -> int:
    """The most the stages of one answer of `parts` parts can cost on `price`'s row: every stage
    call (`ANSWER_STAGE_CALLS`, a bind for each part, one at the least) at the row's output-token
    limit and `ANSWER_INPUT_TOKENS_PER_CALL` of input."""
    calls = sum(ANSWER_STAGE_CALLS.values()) + ANSWER_BIND_CALLS_PER_PART * max(1, parts)
    return max_cost_micros(price, input_tokens=ANSWER_INPUT_TOKENS_PER_CALL, calls=calls)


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


def price_of(model: str) -> TokenPrice:
    """The price table's row for `model`.

    Raises:
        UnpricedModel: the table has no row for `model`.
    """
    try:
        return PRICES[model]
    except KeyError:
        raise UnpricedModel(f"no price for model {model!r}") from None


def cost_micros(price: TokenPrice, *, input_tokens: int, output_tokens: int, calls: int = 1) -> int:
    """What `calls` calls cost in micro-USD, with `input_tokens` and `output_tokens` summed over
    them, rounded up to a whole micro-USD."""
    usd_micros = (
        input_tokens * price.input_usd_per_million
        + output_tokens * price.output_usd_per_million
        + calls * price.call_usd * MICROS_PER_USD
    )
    return math.ceil(usd_micros)


def max_cost_micros(price: TokenPrice, *, input_tokens: int, calls: int = 1) -> int:
    """The most `calls` calls can cost in micro-USD, with at most `input_tokens` of input
    and the row's output-token limit."""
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
