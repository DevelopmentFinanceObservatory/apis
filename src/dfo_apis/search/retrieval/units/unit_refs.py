"""Check unit requests against graph unit dcids and the request grammar.

Unknown dcids and failed graph reads match nothing. An expired `deadline` raises instead of naming
no currency. Whether each `StatVar` can be converted is decided later, per member.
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
    currency, _ = _graph_currency_read(graph, unit_dcid, deadline=deadline)
    return currency


def _graph_currency_read(
    graph: EngineGraphClient, unit_dcid: str, *, deadline: float | None
) -> tuple[str | None, bool]:
    """The currency of `unit_dcid` and whether the answer is known. A failed read is logged, noted
    as a degraded read and unknown.
    """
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
    """The ISO 4217 code of `unit_dcid`, or None when it is no currency or the read failed."""
    return graph_currency(graph, unit_dcid, deadline=deadline)


PRICES_UNREAD: Final = "unread"


class UnitPrices(NamedTuple):
    """`stated` is False where current prices are inferred for an unpriced currency."""

    prices: PricesKind
    stated: bool


def unit_prices(
    graph: EngineGraphClient,
    unit_dcid: str,
    qualifier: str | None,
    *,
    deadline: float | None,
) -> UnitPrices | Literal["unread"] | None:
    """The price basis of observations in `unit_dcid` under `qualifier`, by the rule `satisfies`
    reads.

    None for a unit that is no money, and for a PPP unit whose qualifier states no prices.
    `PRICES_UNREAD` when the graph read failed.
    """
    currency, known = _graph_currency_read(graph, unit_dcid, deadline=deadline)
    return prices_in_currency(unit_dcid, qualifier, currency) if known else PRICES_UNREAD


def prices_in_currency(
    unit_dcid: str, qualifier: str | None, currency: str | None
) -> UnitPrices | None:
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
    return request.prices == "current" and request.base_year is None


def satisfies(
    graph: EngineGraphClient,
    request: IdentityUnitRequest,
    unit_dcid: str,
    *,
    deadline: float | None,
) -> bool:
    """Whether the unit is in the request's currency at its prices and base year. A chained unit
    never is.
    """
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
    if request is None:
        return None
    return lambda u: satisfies(graph, request, u, deadline=deadline)


def expressible(request: IdentityUnitRequest) -> bool:
    """Whether the engine can serve `request` at all: a role shape or registered ISO 4217 code, at
    either price basis.

    False maps to `facet_binding_unsupported`; members that cannot convert refuse later.
    """
    return isinstance(request.currency, IdentityCurrencyRole) or request.currency in ISO_4217_CODES
