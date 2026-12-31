"""Check unit requests against graph unit dcids and the request grammar.

`satisfies` and `admits` test a native facet. The unit registry
(`dfo_spec_kit.units.parse_unit`) gives a money unit's currency, and a priced one's prices
and base year; the graph maps any other unit dcid to an ISO 4217 code, and a unit whose
prices the registry leaves unstated covers current prices with no base year. Unknown dcids
and failed reads return False, and a role-shaped currency never matches a concrete
graph code. Every graph read takes the caller's absolute monotonic `deadline`, and an
expired deadline raises instead of naming no currency. `expressible` asks whether the engine can serve a request at all, which
conversion widens to every ISO code and role shape at either price basis. Whether
each `StatVar` can be converted is decided later, per member, by
`dfo_data_tools.materialise.conversion.member_conversion.decide_member_conversion`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Final, Literal, NamedTuple

from dfo_spec_kit.units import Money, UnpricedMoney, parse_unit

from dfo_apis.search.models.terms.identity import IdentityCurrencyRole, IdentityUnitRequest
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.runtime.degraded_reads import note_degraded_read
from dfo_apis.search.runtime.errors import GraphInfraError, may_answer_later
from dfo_data_tools.datacommons.graph import errors
from dfo_data_tools.indexes.code_index.views.labels import PRICES_BY_QUALIFIER
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.indexes.unit_words.price_basis import PricesKind
from dfo_data_tools.indexes.unit_words.unit_class import is_known_non_currency, is_purchasing_power

logger = logging.getLogger(__name__)


def graph_currency(
    graph: EngineGraphClient, unit_dcid: str, *, deadline: float | None
) -> str | None:
    """The ISO 4217 code `unit_dcid` is denominated in, or None (`_graph_currency_read`).
    A failed read names no currency."""
    currency, _ = _graph_currency_read(graph, unit_dcid, deadline=deadline)
    return currency


def _graph_currency_read(
    graph: EngineGraphClient, unit_dcid: str, *, deadline: float | None
) -> tuple[str | None, bool]:
    """The ISO 4217 code `unit_dcid` is denominated in, or None, and whether the answer is
    known. A unit the registry reads as money names its currency, and any other unit it
    types, or a PPP unit (`unit_class.is_known_non_currency`), names none, both with no
    read. The graph's currency units map the rest. An expired `deadline` raises. Any other
    failed read names no currency and is not known, logs a warning naming `unit_dcid` and
    notes the lost read (`degraded_reads.note_degraded_read`)."""
    value = parse_unit(unit_dcid)
    if isinstance(value, Money | UnpricedMoney):
        return value.currency, True
    if is_known_non_currency(unit_dcid):
        return None, True
    try:
        return graph.currency_units(deadline=deadline).get(unit_dcid), True
    except errors.GraphDeadlineExceededError:
        raise
    except GraphInfraError as exc:
        logger.warning("currency units read failed; unit %s names no currency: %s", unit_dcid, exc)
        note_degraded_read("currency units", unfinished=may_answer_later(exc))
        return None, False


def unit_currency(
    graph: EngineGraphClient, unit_dcid: str, *, deadline: float | None
) -> str | None:
    """The ISO 4217 code `unit_dcid` is denominated in, or None when it is no currency.

    A ref the unit registry reads as money (`Currency<ISO>`, `USDollar`, a bare `INR`,
    `SDG_CU_USD`) names its code with no graph read. Any other ref the registry leaves
    untyped is read from the graph's currency units within the absolute monotonic
    `deadline`. An expired deadline raises. Any other failed read names no currency.
    """
    return graph_currency(graph, unit_dcid, deadline=deadline)


PRICES_UNREAD: Final = "unread"
"""What `unit_prices` returns for a unit whose currency the graph read failed to say."""


class UnitPrices(NamedTuple):
    """The price basis of an observation group's unit, and whether the data states it
    (`stated`) or the rule infers it (an unpriced currency read as current prices)."""

    prices: PricesKind
    stated: bool


def unit_prices(
    graph: EngineGraphClient,
    unit_dcid: str,
    qualifier: str | None,
    *,
    deadline: float | None,
) -> UnitPrices | Literal["unread"] | None:
    """The price basis of observations served in `unit_dcid`, under the `measurementQualifier`
    `qualifier` of its `StatVar`, by the rule `satisfies` reads, with whether the data states
    it. A unit the registry prices (`Money`) gives its price basis. A chained unit uses constant prices.
    Any other currency unit (`graph_currency`) is in the prices a priced qualifier states
    (`PRICES_BY_QUALIFIER`: `Nominal` current, `RealValue` constant), else in current prices
    the rule infers. A PPP or international-dollar unit is money in the prices a priced
    qualifier states. None for a unit that is no money, and for a PPP unit whose qualifier
    states no prices. `PRICES_UNREAD` where the graph read of the currency units failed,
    so whether the unit is money is unknown. The graph read honours the absolute monotonic
    `deadline`, and expiry raises."""
    currency, known = _graph_currency_read(graph, unit_dcid, deadline=deadline)
    return prices_in_currency(unit_dcid, qualifier, currency) if known else PRICES_UNREAD


def prices_in_currency(
    unit_dcid: str, qualifier: str | None, currency: str | None
) -> UnitPrices | None:
    """`unit_prices` for a unit whose `currency` is known, None when it is no currency. It
    reads no graph."""
    value = parse_unit(unit_dcid)
    if isinstance(value, Money):
        return UnitPrices(value.prices, stated=True)
    stated = PRICES_BY_QUALIFIER.get(qualifier) if qualifier is not None else None
    if currency is not None:
        return UnitPrices(stated, stated=True) if stated else UnitPrices("current", stated=False)
    if stated is not None and is_purchasing_power(unit_dcid):
        return UnitPrices(stated, stated=True)
    return None


def _is_current_no_base_year(request: IdentityUnitRequest) -> bool:
    """Whether `request` asks for current prices with no base year -- the
    only prices/base_year shape a native unit ref can ever satisfy."""
    return request.prices == "current" and request.base_year is None


def satisfies(
    graph: EngineGraphClient,
    request: IdentityUnitRequest,
    unit_dcid: str,
    *,
    deadline: float | None,
) -> bool:
    """True when the unit is in the request's currency at its prices and base year. A unit
    the registry prices (`Money`) states its currency and basis. A chained unit never satisfies a request. Any other unit covers current prices with no base year. The graph
    read honours the absolute monotonic `deadline`, and expiry raises."""
    value = parse_unit(unit_dcid)
    if isinstance(value, Money):
        return (
            value.currency == request.currency
            and value.prices == request.prices
            and value.base_year == request.base_year
            and not value.chained
        )
    if not _is_current_no_base_year(request):
        return False
    return graph_currency(graph, unit_dcid, deadline=deadline) == request.currency


def admits(
    graph: EngineGraphClient, request: IdentityUnitRequest | None, *, deadline: float | None
) -> Callable[[str], bool] | None:
    """Return a unit-dcid predicate bounded by `deadline`, or None when no request is bound."""
    if request is None:
        return None
    return lambda u: satisfies(graph, request, u, deadline=deadline)


def expressible(request: IdentityUnitRequest) -> bool:
    """Whether the engine can serve `request`, regardless of a Spec's facets.

    A role shape or a registered ISO 4217 code is expressible at either price basis.
    A pattern-valid code outside ISO 4217 is not. A false result maps to
    ``facet_binding_unsupported``. An expressible request that no member can be
    converted to refuses later, per member, with ``recipe_not_declared`` or
    ``rate_coverage_gap``.
    """
    return isinstance(request.currency, IdentityCurrencyRole) or request.currency in ISO_4217_CODES
