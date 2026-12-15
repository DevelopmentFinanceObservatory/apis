"""Route 7, `GET /v2/datasets/{id}/options?role=`: the choices for one role, facet or
constraint slot of a stored dataset.

The route serves one list of the dataset's described part (`described_part`, with option
coverage), picked by `role`:

- `provider`, `recipient` and `place` list the entity options on that role axis
  (`stores.specs.definition.ROLES`), with their coverage and no parent.
- `source`, `unit` and `method` list the facet options on provenance, unit and measurement
  method.
- `currency` lists the currencies the part's unit conversion converts to
  (`ResolvedSpec.unit_conversion`), and `base_year` with `currency` the base years a
  constant-price request in that currency converts at, each with the route 5 edit that states
  it as the definition's `unit` and `active` true on the unit in force (`unit_in_force`).
- Any other value is the property id of one of the dataset's constraint slots, and lists that
  slot's options with `rows`, `rows_exact` and `parent`.

The dataset is looked up read-only (`known.known_definition`): an id the id map has answers
`308` whatever its spelling, an `ops_` id included, a quarantined one `404 not_found`, and an
id neither the registry nor a definition row an answer stored records `404 dataset_unknown`.
A GET registers nothing.

Every read is admitted as `read-heavy` before any work (`admission.Admission.admit`): one token
from the caller's per-minute bucket and one more in its daily count, `429` past either. A page
in the `no-store` class has the bucket's `X-RateLimit-*` headers, and a page in the `short`
class none, since the edge can serve it to every caller.

A role outside the dataset's roles answers `400 request_invalid`, its detail listing the
roles it takes, and so does `currency` with any role but `base_year`, `base_year` without it,
or a currency the part does not convert to. A page has at most `page_size` items, and
`page_token` names the next page of the same role and currency. A page is in the `short` cache class with an `ETag`, or `no-store` when a read
behind the part was cut.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response

from dfo_apis.search.models.doors.response import DefinitePart, Part
from dfo_apis.search.models.spec.options import SlotOption
from dfo_apis.search.models.spec.resolved_facts import ConversionCurrency, UnitConversion
from dfo_apis.search.models.spec.spec import ResolvedSpec
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs.definition import ENGINE_ROLES, ROLES
from dfo_apis.v2.answer import edits
from dfo_apis.v2.answer.described import PARTS, DescribedParts, NotDescribed, described_part
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import READ_HEAVY_CLASS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.search import bound_search_deps
from dfo_apis.v2.versions import decode_page_token, encode_page_token
from search.engine.deps import SearchDepsCell

PAGE_SIZE_DEFAULT = 50
PAGE_SIZE_MAX = 500

FACET_ROLES = {"source": "provenance", "unit": "unit", "method": "measurementMethod"}
"""Each facet role and the engine's facet axis it lists."""

CONVERSION_ROLES = ("currency", "base_year")
"""The roles that list the part's unit conversion: its currencies, and one currency's base
years."""

RESERVED_ROLES = (*ENGINE_ROLES, *FACET_ROLES, *CONVERSION_ROLES)


def _dumps(body: object) -> bytes:
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()


def options_router(
    search: SearchDepsCell,
    *,
    store: Callable[[], DatasetStore],
    admission: Admission,
    parts: DescribedParts = PARTS,
) -> APIRouter:
    """Route 7, reading Search's dependencies from `search`, stored definitions from the
    dataset store `store` returns, and described parts through `parts`, each read admitted
    by `admission`."""
    router = APIRouter()

    @router.get("/v2/datasets/{dataset_id}/options")
    async def get_options(
        dataset_id: str,
        request: Request,
        role: Annotated[str, Query()],
        page_size: Annotated[int, Query(ge=1, le=PAGE_SIZE_MAX)] = PAGE_SIZE_DEFAULT,
        page_token: Annotated[str | None, Query()] = None,
        currency: Annotated[str | None, Query()] = None,
    ) -> Response:
        admitted = await admission.admit(request, READ_HEAVY_CLASS)
        _check_currency(role, currency)
        offset = 0 if page_token is None else _offset(page_token, role, currency)
        async with bound_search_deps(search) as deps:
            try:
                described = await described_part(
                    dataset_id, coverage=True, deps=deps, store=store(), parts=parts
                )
            except NotDescribed as exc:
                detail = (
                    "a derived dataset lists no options"
                    if exc.kind == "derived"
                    else "the engine cannot read its definition again"
                )
                raise ProblemError(
                    "not_found", detail=f"{dataset_id} cannot be described: {detail}."
                ) from exc
        items = role_items(
            described.part,
            role,
            base_id=dataset_id,
            base=described.definition,
            currency=currency,
        )
        page: dict[str, Any] = {"items": items[offset : offset + page_size]}
        headers: dict[str, str] = {}
        if offset + page_size < len(items):
            token = encode_page_token(
                {"r": role, "o": offset + page_size} | ({"c": currency} if currency else {})
            )
            page["next_page_token"] = token
            query = request.url.include_query_params(page_token=token)
            headers["Link"] = f'<{query.path}?{query.query}>; rel="next"'
        cache = CacheClass.NO_STORE if described.cut else CacheClass.SHORT
        if cache is CacheClass.NO_STORE:
            headers |= admitted.window.headers()
        response = cached_response(request, _dumps(page), cache)
        response.headers.update(headers)
        return response

    return router


def _check_currency(role: str, currency: str | None) -> None:
    """Refuse `currency` with any role but `base_year`, and `base_year` without it."""
    if role == "base_year" and currency is None:
        raise ProblemError(
            "request_invalid",
            detail="role=base_year lists the base years of one currency, named by currency.",
            pointer="/currency",
        )
    if role != "base_year" and currency is not None:
        raise ProblemError(
            "request_invalid",
            detail="currency goes with role=base_year only.",
            pointer="/currency",
        )


def _offset(page_token: str, role: str, currency: str | None) -> int:
    decoded = decode_page_token(page_token)
    if (
        not isinstance(decoded, dict)
        or decoded.get("r") != role
        or decoded.get("c") != currency
        or not isinstance(offset := decoded.get("o"), int)
        or offset < 0
    ):
        raise ProblemError(
            "request_invalid",
            detail="The page_token is not one this route issued for this role and currency.",
            pointer="/page_token",
        )
    return offset


def role_items(
    part: Part,
    role: str,
    *,
    base_id: str,
    base: Mapping[str, Any] | None,
    currency: str | None = None,
) -> list[dict[str, Any]]:
    """The `OptionItem`s `role` lists on `part`, the part of dataset `base_id`, whose
    public definition is `base` (`identity_entry.base_definition`). With no `base`, no item
    has an `edit`.

    An entity item carries the `edit` of `base_id` that sets its role to the item
    (`edits.option_edit`, which the answer's scope alternatives use), clearing the role from
    `open_roles` when `base` leaves it open. The edit reads `base`, the identity version 2
    definition route 5 edits. A facet or constraint-slot item has no edit form there, so it has
    no `edit`. A `currency` item and a `base_year` item of `currency` carry the edits that
    state their unit (`currency_items`, `base_year_items`).

    Raises:
        ProblemError: `request_invalid` when `role` is neither a reserved role nor the
            property id of one of the part's constraint slots, or is `base_year` and the
            part does not convert to `currency`.
    """
    resolved = part.spec.resolved if isinstance(part, DefinitePart) else None
    if role in CONVERSION_ROLES:
        conversion = None if resolved is None else resolved.unit_conversion
        in_force = unit_in_force(resolved, base)
        if role == "currency":
            return currency_items(conversion, base_id=base_id, base=base, in_force=in_force)
        assert currency is not None  # the route refuses base_year without one
        return base_year_items(conversion, currency, base_id=base_id, base=base, in_force=in_force)
    if role in ENGINE_ROLES:
        axis = ENGINE_ROLES[role]
        menus = [] if resolved is None else resolved.entity_options
        options = [o for menu in menus if menu.role == axis for o in menu.options]
        return [
            _item(o, with_counts=False) | _entity_edit(base_id, base, role, o)
            for o in _named(options)
        ]
    if role in FACET_ROLES:
        axis = FACET_ROLES[role]
        menus = [] if resolved is None else resolved.facet_options
        options = [o for menu in menus if menu.axis == axis for o in menu.options]
        return [_item(o, with_counts=False) for o in _named(options)]
    slots = _slot_properties(part)
    if role not in slots:
        taken = ", ".join([*RESERVED_ROLES, *sorted(slots)])
        raise ProblemError(
            "request_invalid",
            detail=f"This dataset takes role {taken}.",
            pointer="/role",
        )
    assert resolved is not None  # a part with slots is definite
    options = [
        o
        for menu in resolved.slot_options
        if menu.key.property is not None and menu.key.property.ref == role
        for o in menu.options
    ]
    return [_item(o, with_counts=True) for o in _named(options)]


def unit_in_force(resolved: ResolvedSpec | None, base: Mapping[str, Any] | None) -> dict[str, Any]:
    """The unit the dataset serves now, as route 4's active unit option states it: `currency`
    the ISO 4217 code and `prices` the price basis the definition's `unit` states, else the
    unit facet's currency and the price basis the part serves (`price_bases` via `served`),
    and `base_year` the one the definition states at constant prices. A member neither
    states is absent. A currency the definition states as a role's national currency reads
    the code the conversion gives that role."""
    stated = (base or {}).get("unit") or {}
    unit: dict[str, Any] = {}
    code = stated.get("currency")
    if isinstance(code, dict) and resolved is not None and resolved.unit_conversion:
        engine = {public: engine for engine, public in ROLES.items()}.get(code.get("role"))
        code = resolved.unit_conversion.role_currencies.get(engine) if engine else None
    if not isinstance(code, str) and resolved is not None and "unit" in resolved.facets:
        code = resolved.facets["unit"].currency
    if isinstance(code, str):
        unit["currency"] = code
    prices = stated.get("prices")
    if prices is None and resolved is not None:
        bases = resolved.price_bases or []
        prices = next((b.prices for b in bases if b.via == "served"), None)
    if prices is not None:
        unit["prices"] = prices
    if prices == "constant" and isinstance(stated.get("base_year"), int):
        unit["base_year"] = stated["base_year"]
    return unit


def currency_items(
    conversion: UnitConversion | None,
    *,
    base_id: str,
    base: Mapping[str, Any] | None,
    in_force: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One item per currency `conversion` converts to, in its order (by code): `id` the ISO
    4217 code, `label` the noun, `roles` the public roles whose one bound entity has it as
    national currency (`role_currencies`), and `current` and `constant`, the price bases it
    converts at (`_current`, `_constant`), each `active` where it is the currency and price
    basis of `in_force` (`unit_in_force`). No conversion lists none."""
    if conversion is None:
        return []
    roles: dict[str, list[str]] = {}
    for engine_role, code in conversion.role_currencies.items():
        roles.setdefault(code, []).append(ROLES[engine_role])
    items = []
    for currency in conversion.currencies:
        item: dict[str, Any] = {"id": currency.code, "label": currency.noun}
        if currency.code in roles:
            item["roles"] = sorted(roles[currency.code])
        if (current := _current(currency, base_id=base_id, base=base)) is not None:
            item["current"] = current | {"active": _active(in_force, currency.code, "current")}
        constant = _constant(currency, conversion.default_base_year, base_id=base_id, base=base)
        if constant is not None:
            item["constant"] = constant | {"active": _active(in_force, currency.code, "constant")}
        items.append(item)
    return items


def base_year_items(
    conversion: UnitConversion | None,
    code: str,
    *,
    base_id: str,
    base: Mapping[str, Any] | None,
    in_force: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One item per base year a constant-price request in the currency `code` converts at,
    from `base_year_min` to `base_year_max`: `id` and `label` the year, the `edit` that
    states constant prices in `code` at that base year, and `active`, true on the base year
    of `in_force` (`unit_in_force`) where it states constant prices in `code`.

    Raises:
        ProblemError: `request_invalid` when `conversion` does not convert to `code`.
    """
    currencies = [] if conversion is None else conversion.currencies
    currency = next((c for c in currencies if c.code == code), None)
    if currency is None:
        raise ProblemError(
            "request_invalid",
            detail=(
                f"This dataset does not convert to {code}. role=currency lists the "
                "currencies it converts to."
            ),
            pointer="/currency",
        )
    if currency.base_year_min is None or currency.base_year_max is None:
        return []
    active_year = (in_force or {}).get("base_year") if _active(in_force, code, "constant") else None
    return [
        {"id": str(year), "label": str(year), "active": year == active_year}
        | _unit_edit(base_id, base, {"currency": code, "prices": "constant", "base_year": year})
        for year in range(currency.base_year_min, currency.base_year_max + 1)
    ]


def _active(in_force: Mapping[str, Any] | None, code: str, prices: str) -> bool:
    """Whether `in_force` is the currency `code` at the price basis `prices`."""
    return in_force is not None and (in_force.get("currency"), in_force.get("prices")) == (
        code,
        prices,
    )


def _current(
    currency: ConversionCurrency, *, base_id: str, base: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """The current-price offer of `currency`: the years it shows and the edit that states it,
    or `None` when no year converts."""
    if currency.current_years is None:
        return None
    unit = {"currency": currency.code, "prices": "current"}
    return {"coverage": _years(currency.current_years)} | _unit_edit(base_id, base, unit)


def _constant(
    currency: ConversionCurrency,
    default_base_year: int,
    *,
    base_id: str,
    base: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """The constant-price offer of `currency`: the years it shows, its base years, the base
    year a request that names none completes to (`default_base_year` within them, as route
    4's unit alternatives state it), and the edit that states it at that base year. `None`
    when no year or no base year converts."""
    low, high = currency.base_year_min, currency.base_year_max
    if currency.constant_years is None or low is None or high is None:
        return None
    base_year = min(max(default_base_year, low), high)
    unit = {"currency": currency.code, "prices": "constant", "base_year": base_year}
    return {
        "coverage": _years(currency.constant_years),
        "base_years": {"from": low, "to": high},
        "base_year": base_year,
    } | _unit_edit(base_id, base, unit)


def _years(window: TimeWindow) -> dict[str, int]:
    bounds = {"from": window.start_year, "to": window.end_year}
    return {key: year for key, year in bounds.items() if year is not None}


def _unit_edit(
    base_id: str, base: Mapping[str, Any] | None, unit: Mapping[str, Any]
) -> dict[str, Any]:
    """`{"edit": ...}` for the edit that states `unit` as the definition's unit, checked as
    route 5 applies it (`edits.unit_edit`), or `{}` with no `base`, or where route 5 refuses
    it, the unit `base` already states included."""
    if base is None:
        return {}
    edit = edits.unit_edit(base_id, base, unit)
    return {} if isinstance(edit, edits.EditRefused) else {"edit": edit}


def _entity_edit(
    base_id: str, base: Mapping[str, Any] | None, role: str, option: SlotOption
) -> dict[str, Any]:
    """`{"edit": ...}` for the edit that picks the entity `option` on `role`, or `{}`."""
    ref = option.value.ref
    assert ref is not None  # `_named` keeps only options with a node
    binding = {"kind": "side", "role": role, "refs": [ref.ref]}
    edit = edits.option_edit(base_id, base, binding)
    return {} if edit is None else {"edit": edit}


def _slot_properties(part: Part) -> set[str]:
    """The property ids of the part's constraint slots."""
    if not isinstance(part, DefinitePart):
        return set()
    resolved = part.spec.resolved
    keys = [slot.key for slot in resolved.slots] + [menu.key for menu in resolved.slot_options]
    return {key.property.ref for key in keys if key.property is not None}


def _item(option: SlotOption, *, with_counts: bool) -> dict[str, Any]:
    ref = option.value.ref
    assert ref is not None  # `_named` keeps only options with a node
    item: dict[str, Any] = {"id": ref.ref, "label": ref.label}
    window = option.coverage.window if option.coverage is not None else None
    if window is not None:
        item["coverage"] = _years(window)
    if with_counts:
        if option.served_rows is not None:
            item["rows"] = option.served_rows
        if option.served_rows_exact is not None:
            item["rows_exact"] = option.served_rows_exact
        if option.parent is not None:
            item["parent"] = option.parent
    return item


def _named(options: Sequence[SlotOption]) -> list[SlotOption]:
    """The options with a node. A facet axis's option for the facets that declare no value
    on it has none, and `OptionItem.id` needs one."""
    return [o for o in options if o.value.ref is not None]
