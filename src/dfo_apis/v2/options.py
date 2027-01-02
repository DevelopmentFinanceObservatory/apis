"""Serve route 7, `GET /v2/datasets/{id}/options?axis=`: the choices on one axis of a stored
dataset.

An edit route 5 refuses is left out of an item. The read is bounded by the request deadline and
registers nothing. A role's options are listed whole and only the page's items are checked and given
edits, so edit checks grow with the page. Figures of withdrawn or blocked datasets are left out
after every cache, and a page whose withdrawals cannot be read is `partial` and `no-store`. A cut
read behind a listing marks every page `partial`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Request, Response

from dfo_apis.contract import code_rules, document
from dfo_apis.datasets.wire.codes.derive_steps import DERIVE_STEP, DERIVE_STEP_CODES
from dfo_apis.search.models.options import OptionsFor, OptionsRequest
from dfo_apis.search.models.response import DefinitePart, NoDataPart, Part
from dfo_apis.search.models.spec.options import SlotOption
from dfo_apis.search.models.spec.resolved_facts import ConversionCurrency, UnitConversion
from dfo_apis.search.models.spec.spec import ResolvedSpec
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.retrieval.units.conversion import settled_base_year
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import (
    ENGINE_INFRA_ERROR_EVENT,
    EngineInfraError,
    EngineInputError,
)
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.definition import ENGINE_ROLES, ROLES
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer import edits
from dfo_apis.v2.answer.described import (
    PARTS,
    DescribedIdentity,
    DescribedPart,
    DescribedParts,
    NotDescribed,
    described_identity,
    described_part,
)
from dfo_apis.v2.answer.projection import (
    dataset_warnings,
    rate_gap_facts,
    refusal_code,
    unit_in_force,
    unit_label,
)
from dfo_apis.v2.caching import CacheClass, cached_response
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import READ_HEAVY_CLASS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.search import bound_search_deps
from dfo_apis.v2.versions import decode_page_token, encode_page_token
from dfo_apis.v2.work import blocking
from dfo_data_tools.platform.runtime.request_deadline import until_deadline
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from search.engine.deps import SearchDeps, SearchDepsCell
from search.engine.role_options import role_options, role_target
from search.engine.withheld_figures import (
    Content,
    OptionAxis,
    Rows,
    WithheldOptions,
    log_failure,
    states_figures,
    withhold_options,
)

PAGE_SIZE_DEFAULT = 50
PAGE_SIZE_MAX = 500

type PlaceScope = Literal["peers", "inside"]

FACET_ROLES = {"source": "provenance", "unit": "unit", "method": "measurementMethod"}
_FACET_MEMBERS = {"source": "provenance", "unit": "unit", "method": "measurement_method"}
"""Each facet role and the axis of a definition's `facets` its options bind."""

CONVERSION_ROLES = ("currency", "base_year")
RESERVED_ROLES = (*ENGINE_ROLES, *FACET_ROLES, *CONVERSION_ROLES)

UNANCHORED_PEERS = frozenset({"unsupported_peers_anchor_type", "mixed_peers_anchor_types"})
"""The options door's refusals of a bound place whose type its peers scope has no peers for."""

_NOTHING_INSIDE = {
    "children_anchor_required": "place_scope=inside needs a dataset of one place. This one names none.",
    "children_anchor_ambiguous": "place_scope=inside needs a dataset of one place. This one names several.",
    "unsupported_children_anchor_type": "place_scope=inside needs a place of a type with places inside it.",
}
logger = logging.getLogger(__name__)


def item_kind(axis: str) -> str:
    if axis in ENGINE_ROLES:
        return "entity"
    if axis in FACET_ROLES:
        return "facet"
    if axis in CONVERSION_ROLES:
        return axis
    return "slot"


def _dumps(body: object) -> bytes:
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()


def options_router(
    search: SearchDepsCell,
    *,
    store: Callable[[], DatasetStore],
    checks: Callable[[], edit_checks.EditChecks],
    admission: Admission,
    parts: DescribedParts = PARTS,
) -> APIRouter:
    router = APIRouter()

    @router.get("/v2/datasets/{dataset_id}/options")
    async def get_options(
        dataset_id: str,
        request: Request,
        axis: Annotated[str, Query()],
        page_size: Annotated[int, Query(ge=1, le=PAGE_SIZE_MAX)] = PAGE_SIZE_DEFAULT,
        page_token: Annotated[str | None, Query()] = None,
        currency: Annotated[str | None, Query()] = None,
        place_scope: Annotated[PlaceScope | None, Query()] = None,
    ) -> Response:
        admitted = await admission.admit(request, READ_HEAVY_CLASS)
        role = axis
        _check_currency(role, currency)
        if place_scope is not None and role != "place":
            raise ProblemError(
                "request_invalid",
                detail="place_scope goes with axis=place only.",
                parameter="place_scope",
            )
        inside = place_scope == "inside"
        token = None if page_token is None else _page_token(page_token, role, currency, inside)
        deadline = time.monotonic() + settings().request_timeout_s
        try:
            async with bound_search_deps(search) as deps, until_deadline(deadline):
                # A facet option states no figure.
                datasets = None if role in FACET_ROLES else deps.withdrawn_datasets
                if datasets is not None:
                    datasets.begin()
                listing = await _role_listing(
                    dataset_id,
                    role,
                    currency=currency,
                    inside=inside,
                    deps=deps,
                    store=store(),
                    parts=parts,
                )
                # The read answers 308 for a non-canonical id, so the token is compared with the
                # canonical id here.
                offset = 0 if token is None else _offset(token, dataset_id)
                withdrawn = frozenset() if datasets is None else await datasets.current()
                rows = frozenset() if datasets is None else datasets.rows()
                shown = slice(offset, offset + page_size)
                listing, withdrawn = await _with_its_spec(listing, shown, withdrawn, rows)
                listing, held = await blocking(
                    _withheld,
                    listing,
                    shown,
                    withdrawn=withdrawn,
                    rows=rows,
                    dataset_id=dataset_id,
                )
                items, clear, unchecked = await blocking(
                    _decorated,
                    listing,
                    held.options,
                    checks=checks(),
                    subject=f"route 7's {role} options of {dataset_id}",
                    tier=admitted.caller.tier,
                )
        except TimeoutError:
            raise ProblemError(
                "service_unavailable", detail="The options read did not finish in time."
            ) from None
        except EngineInfraError as exc:
            log_event(
                logger,
                logging.ERROR,
                ENGINE_INFRA_ERROR_EVENT,
                exc_info=exc,
                dataset_id=dataset_id,
                axis=role,
            )
            raise ProblemError(
                "service_unavailable", detail="The options could not be read."
            ) from exc
        partial = listing.cut or unchecked or (withdrawn is None and bool(held.warnings))
        kind = item_kind(role)
        page: dict[str, Any] = {
            "items": [{"kind": kind, **item} for item in items],
            "partial": partial,
        } | clear
        if held.warnings:
            stated = [w.model_dump(mode="json", exclude_none=True) for w in held.warnings]
            page["warnings"] = dataset_warnings(stated, dataset_id)
        headers: dict[str, str] = {}
        if offset + page_size < len(listing.options):
            token = encode_page_token(
                {"d": dataset_id, "r": role, "o": offset + page_size}
                | ({"c": currency} if currency else {})
                | ({"i": True} if inside else {})
            )
            page["next_page_token"] = token
            query = request.url.include_query_params(page_token=token)
            headers["Link"] = f'<{query.path}?{query.query}>; rel="next"'
        cache = CacheClass.NO_STORE if partial else CacheClass.SHORT
        if cache is CacheClass.NO_STORE:
            headers |= admitted.window.headers()
        response = cached_response(request, _dumps(page), cache)
        response.headers.update(headers)
        return response

    return router


def _no_clear() -> dict[str, Any]:
    return {}


@dataclass(frozen=True)
class RoleListing:
    """The options one role lists on a dataset, before any edit is offered.

    `decorate` and `clear` offer edits, so they run inside `edit_checks.checking`. `axis` is None
    where the options are not picks that state figures. `described` is set where `content` was read
    from the stored identity, which does not name the sources read.
    """

    options: Sequence[Any]
    cut: bool
    decorate: Callable[[Sequence[Any]], list[dict[str, Any]]]
    clear: Callable[[], dict[str, Any]] = _no_clear
    axis: OptionAxis | None = None
    content: Content | None = None
    own_years: bool = False
    described: Callable[[], Awaitable[Part]] | None = None


async def _with_its_spec(
    listing: RoleListing, page: slice, withdrawn: frozenset[str] | None, rows: Rows
) -> tuple[RoleListing, frozenset[str] | None]:
    """Swap in the described Spec's content, only while something is withdrawn and the page has
    figures. A dataset that cannot be described gives None, which leaves the page without
    figures.
    """
    if withdrawn is None or not (withdrawn or rows) or listing.described is None:
        return listing, withdrawn
    if not any(states_figures(option) for option in listing.options[page]):
        return listing, withdrawn
    try:
        part = await listing.described()
    except Exception as exc:
        log_failure(exc, "option_without_figures")
        return listing, None
    if not isinstance(part, DefinitePart):
        return listing, withdrawn
    return replace(listing, content=Content.of(part.spec)), withdrawn


def _withheld(
    listing: RoleListing,
    page: slice,
    *,
    withdrawn: frozenset[str] | None,
    rows: Rows,
    dataset_id: str,
) -> tuple[RoleListing, WithheldOptions]:
    """`withdrawn` of None strips the figures of every option."""
    shown = listing.options[page]
    if not shown or listing.content is None or not (listing.axis or listing.own_years):
        return listing, WithheldOptions(list(shown))
    held = withhold_options(
        shown if listing.axis else (),
        listing.axis,
        content=listing.content,
        withdrawn=withdrawn,
        rows=rows,
        dataset_id=dataset_id,
    )
    if listing.axis:
        return listing, held
    if held.own:
        return replace(listing, options=()), held
    return listing, replace(held, options=list(shown))


def _decorated(
    listing: RoleListing, shown: Sequence[Any], *, checks: edit_checks.EditChecks, subject: str
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    with edit_checks.checking(checks, subject=subject) as scope:
        items = listing.decorate(shown)
        clear = listing.clear()
    return items, clear, scope.unanswered


async def _role_listing(
    dataset_id: str,
    role: str,
    *,
    currency: str | None,
    inside: bool,
    deps: SearchDeps,
    store: DatasetStore,
    parts: DescribedParts,
) -> RoleListing:
    """The options `role` lists on the dataset `dataset_id`.

    Raises:
        ProblemError: the engine cannot describe or refuses the dataset, the dataset does not take
            the axis, and as `entity_listing` and `role_listing` raise.
    """
    try:
        if role in ENGINE_ROLES:
            found = await described_identity(dataset_id, store=store)

            async def slots() -> set[str]:
                described = await described_part(
                    dataset_id, coverage=False, deps=deps, store=store, parts=parts
                )
                return _slot_properties(described.part)

            async def without_menus() -> Part:
                described = await described_part(
                    dataset_id, coverage=False, menus=False, deps=deps, store=store, parts=parts
                )
                return described.part

            definition = found.definition or {}
            if "unit" not in definition and "unit" not in definition.get("facets", {}):
                listing = await entity_listing(found, role, inside=inside, deps=deps, slots=slots)
                return replace(listing, described=without_menus)
            # The listing reads the identity alone, and the engine refuses an unservable unit only
            # once it reads the rows.
            described, listing = await asyncio.gather(
                described_part(
                    dataset_id, coverage=False, menus=False, deps=deps, store=store, parts=parts
                ),
                entity_listing(found, role, inside=inside, deps=deps, slots=slots),
                return_exceptions=True,
            )
            if refused := _unit_refusal(described, definition.get("unit")):
                raise refused
            if isinstance(listing, BaseException):
                raise listing
            # With the describe lost, a unit no member can serve goes unseen.
            lost = isinstance(described, Exception) and not isinstance(described, NotDescribed)
            return replace(listing, cut=listing.cut or lost, described=without_menus)
        described = await described_part(
            dataset_id,
            coverage=role not in RESERVED_ROLES,
            menus=role not in CONVERSION_ROLES,
            deps=deps,
            store=store,
            parts=parts,
        )
    except NotDescribed as exc:
        raise _undescribed(exc) from exc
    if refused := _part_refusal(described.part):
        raise refused
    if role not in RESERVED_ROLES and role not in (slots := _slot_properties(described.part)):
        entity_roles = await _entity_roles(described.identity, deps=deps)
        raise _axis_refused(entity_roles, slots=slots)
    listing = role_listing(
        described.part, role, base_id=dataset_id, base=described.definition, currency=currency
    )
    menu = "facet" if role in FACET_ROLES else "currency" if role in CONVERSION_ROLES else "slot"
    return replace(listing, cut=described.cuts(menu) or listing.cut)


def _part_refusal(part: Part) -> ProblemError | None:
    """None for a definition with no data in its window, since one of its options can bring data."""
    if not isinstance(part, NoDataPart):
        return None
    refused = part.no_data.model_dump(mode="json", exclude_none=True, context=ROW_IDENTITY_CONTEXT)
    if gap := rate_gap_facts(refused):
        return _rate_gap_problem(*gap)
    if (code := refusal_code(refused)) in _problem_codes():
        return ProblemError(code, detail=refused.get("message"))
    return None


_UNIT_REFUSALS = frozenset({"recipe_not_declared", "facet_binding_unsupported"})


def _unit_refusal(
    described: DescribedPart | BaseException, unit: Mapping[str, Any] | None
) -> ProblemError | None:
    """The problem of a dataset whose `unit` no member of the role can serve. Other refusals give
    None, since another member can bring data, and so does a failed describe, which leaves the
    page cut.
    """
    if isinstance(described, NotDescribed):
        cause = described.cause
        refused = isinstance(cause, EngineInputError) and cause.code in _UNIT_REFUSALS
        return _undescribed(described) if refused else None
    if isinstance(described, BaseException):
        if not isinstance(described, Exception):
            raise described
        logger.warning("route 7 could not describe a dataset beside its options: %r", described)
        return None
    if not isinstance(described.part, NoDataPart):
        return None
    no_data = described.part.no_data
    gap, currency = no_data.rate_gap or {}, (unit or {}).get("currency")
    unrated = (gap.get("unrated") or {}).get(currency, ()) if isinstance(currency, str) else ()
    lacks = unrated if gap.get("asked") is None else gap["asked"] in unrated
    refused = no_data.reason in _UNIT_REFUSALS or lacks
    return _part_refusal(described.part) if refused else None


def _undescribed(exc: NotDescribed) -> ProblemError:
    if exc.kind == "pinned":
        return ProblemError(
            "pinned_variable",
            detail=(
                f"{exc.dataset_id} names one variable, so it has no options to list. POST "
                "/v2/datasets edits its roles, window, unit and facets where it is an identity "
                "version 2 dataset."
            ),
        )
    cause = exc.cause
    if (
        exc.kind == "engine"
        and isinstance(cause, EngineInputError)
        and cause.code in _problem_codes()
    ):
        return ProblemError(cause.code, detail=str(cause))
    detail = (
        "a derived dataset lists no options"
        if exc.kind == "derived"
        else "the engine cannot read its definition again"
    )
    return ProblemError("not_found", detail=f"{exc.dataset_id} cannot be described: {detail}.")


def _rate_gap_problem(detail: str, params: Mapping[str, Any]) -> ProblemError:
    named = {name: value for name, value in params.items() if name != "cause"}
    return ProblemError(
        "rate_coverage_gap", detail=detail, cause=params["cause"], params=named or None
    )


def _problem_codes() -> frozenset[str]:
    return frozenset(document()["paths"]["/v2/datasets/{id}/options"]["get"]["x-problem-codes"])


def _role_clear(described: DescribedIdentity, role: str) -> dict[str, Any]:
    base = described.definition
    edit = None if base is None else edits.role_clearing_edit(described.dataset_id, base, role)
    return {} if edit is None else {"clear": edit}


def _check_currency(role: str, currency: str | None) -> None:
    if role == "base_year" and currency is None:
        raise ProblemError(
            "request_invalid",
            detail="axis=base_year lists the base years of one currency, named by currency.",
            parameter="currency",
        )
    if role != "base_year" and currency is not None:
        raise ProblemError(
            "request_invalid",
            detail="currency goes with axis=base_year only.",
            parameter="currency",
        )


def _page_token(
    page_token: str, role: str, currency: str | None, inside: bool
) -> Mapping[str, Any]:
    decoded = decode_page_token(page_token)
    if (
        not isinstance(decoded, dict)
        or decoded.get("r") != role
        or decoded.get("c") != currency
        or decoded.get("i", False) is not inside
        or not isinstance(offset := decoded.get("o"), int)
        or offset < 0
    ):
        raise _token_refused()
    return decoded


def _offset(token: Mapping[str, Any], dataset_id: str) -> int:
    if token.get("d") != dataset_id:
        raise _token_refused()
    return token["o"]


def _token_refused() -> ProblemError:
    return ProblemError(
        "request_invalid",
        detail="The page_token is not one this route issued for this dataset, axis, currency "
        "and place_scope.",
        parameter="page_token",
    )


async def entity_listing(
    described: DescribedIdentity,
    role: str,
    *,
    inside: bool = False,
    deps: SearchDeps,
    slots: Callable[[], Awaitable[set[str]]],
) -> RoleListing:
    """The options of the entity role `role` on the dataset `described`, with its `clear` member.

    An option of unknown coverage is listed with no edit, since it may have no data. A place the
    peers scope cannot anchor on lists none, as a cut listing, since the dataset does take the role.
    `slots` is read only for the refusal that lists the axes the dataset takes.

    Raises:
        ProblemError: `request_invalid` for a role the variables do not take or for `inside` with
            no single place, and the options door's refusal otherwise.
    """
    request = OptionsRequest(
        identity=described.identity,
        include_coverage=True,
        **{"for": OptionsFor(role=ENGINE_ROLES[role], scope="children" if inside else None)},
    )
    base = described.definition

    def clear() -> dict[str, Any]:
        return _role_clear(described, role)

    try:
        computed = await role_options(request, deps, directional_coverage=True)
    except EngineInputError as exc:
        if exc.code in UNANCHORED_PEERS:
            logger.info(
                "route 7 lists no %s options for %s: %s (%d bound)",
                role,
                described.dataset_id,
                exc.code,
                len(described.identity.entities.get(ENGINE_ROLES[role], [])),
            )
            return RoleListing(options=[], cut=True, decorate=lambda _shown: [], clear=clear)
        if exc.code in _NOTHING_INSIDE:
            raise ProblemError(
                "request_invalid", detail=_NOTHING_INSIDE[exc.code], parameter="place_scope"
            ) from exc
        raise _entity_refusal(exc, slots=await slots() if _lists_roles(exc) else set()) from exc

    def decorate(shown: Sequence[SlotOption]) -> list[dict[str, Any]]:
        if base is not None:
            bound = base.get("roles", {}).get(role, [])
            edit_checks.prime(
                [*(o.value.ref.ref for o in shown if o.value.ref is not None), *bound],
                aliases=runtime.runtime_rules().aliases,
            )
        return [
            _item(
                o,
                _entity_edits(described.dataset_id, base, role, o)
                if o.coverage is not None
                else [],
                with_counts=False,
            )
            for o in shown
        ]

    return RoleListing(
        options=[
            o for o in _named(computed.options.items) if o.coverage is None or o.coverage.has_data
        ],
        cut=computed.transient or computed.degraded,
        decorate=decorate,
        clear=clear,
        axis=("side", ENGINE_ROLES[role]),
        content=Content(described.identity),
    )


async def _entity_roles(identity: BaseIdentity, *, deps: SearchDeps) -> list[str]:
    """The entity roles the dataset takes. A role whose read fails stays listed, so an outage does
    not turn another axis's refusal into a retry. Each is asked alone, since asking for a role
    can elect other variables.
    """

    async def taken(role: str) -> bool:
        request = OptionsRequest(identity=identity, **{"for": OptionsFor(role=ENGINE_ROLES[role])})
        try:
            await role_target(request, deps)
        except EngineInputError:
            return False
        except (EngineInfraError, TimeoutError) as exc:
            log_event(logger, logging.ERROR, ENGINE_INFRA_ERROR_EVENT, exc_info=exc, axis=role)
        return True

    roles = list(ENGINE_ROLES)
    return [
        r for r, takes in zip(roles, await asyncio.gather(*map(taken, roles)), strict=True) if takes
    ]


def _axis_refused(entity_roles: Iterable[str], *, slots: set[str]) -> ProblemError:
    taken = [*sorted(entity_roles), *FACET_ROLES, *CONVERSION_ROLES, *sorted(slots)]
    return ProblemError(
        "request_invalid",
        detail=f"This dataset takes axis {', '.join(taken)}.",
        parameter="axis",
    )


def _lists_roles(exc: EngineInputError) -> bool:
    return exc.code == "option_target_invalid"


def _entity_refusal(exc: EngineInputError, *, slots: set[str]) -> ProblemError:
    if _lists_roles(exc):
        entity_roles = [ROLES[a.ref] for a in exc.alternatives or () if a.ref in ROLES]
        return _axis_refused(entity_roles, slots=slots)
    if exc.code in DERIVE_STEP_CODES:
        return ProblemError(DERIVE_STEP, cause=exc.code, detail=str(exc), parameter="axis")
    code = exc.code if exc.code is not None and exc.code in code_rules() else "request_invalid"
    return ProblemError(code, detail=str(exc), parameter="axis")


def role_listing(
    part: Part,
    role: str,
    *,
    base_id: str,
    base: Mapping[str, Any] | None,
    currency: str | None = None,
) -> RoleListing:
    """The options `role`, a facet or conversion role or a constraint slot, lists on `part`.

    A slot option left uncounted has no edit, since it may have no data. Rows are left out where the
    part's place check did not settle, since they count countries alone.

    Raises:
        ProblemError: `request_invalid` when `role` is `base_year` and the part does not
            convert to `currency`.
    """
    resolved = part.spec.resolved if isinstance(part, DefinitePart) else None
    content = Content.of(part.spec) if isinstance(part, DefinitePart) else None
    if role in CONVERSION_ROLES:
        conversion = None if resolved is None else resolved.unit_conversion
        in_force = _unit_in_force(resolved, base)
        if role == "currency":
            return RoleListing(
                options=[] if conversion is None else conversion.currencies,
                cut=False,
                decorate=lambda shown: currency_items(
                    conversion, base_id=base_id, base=base, in_force=in_force, shown=shown
                ),
                content=content,
                own_years=True,
            )
        assert currency is not None  # the route refuses base_year without one
        years = base_years(conversion, currency)
        return RoleListing(
            options=years,
            cut=False,
            decorate=lambda shown: base_year_items(
                conversion, currency, base_id=base_id, base=base, in_force=in_force, years=shown
            ),
            content=content,
            own_years=True,
        )
    if role in FACET_ROLES:
        axis = FACET_ROLES[role]
        menus = [] if resolved is None else resolved.facet_options
        options = [o for menu in menus if menu.axis == axis for o in menu.options]
        return RoleListing(
            options=_named(options),
            cut=False,
            decorate=lambda shown: _facet_items(base_id, base, role, shown),
        )
    assert resolved is not None  # a part with slots is definite
    settled = resolved.scope is None or not resolved.scope.unsettled
    options = [
        o
        for menu in resolved.slot_options
        if menu.key.property is not None and menu.key.property.ref == role
        for o in menu.options
    ]
    counted = {
        o.value.ref.ref for o in _named(options) if o.value.ref and (o.served_rows or o.counted)
    }
    return RoleListing(
        options=_named(options),
        cut=False,
        decorate=lambda shown: [
            _item(
                o,
                _slot_edits(base_id, base, role, o) if o.value.ref.ref in counted else [],
                with_counts=settled,
            )
            for o in shown
        ],
        axis=("slot", role),
        content=content,
    )


def _unit_in_force(resolved: ResolvedSpec | None, base: Mapping[str, Any] | None) -> dict[str, Any]:
    facet = resolved.facets.get("unit") if resolved is not None else None
    conversion = resolved.unit_conversion if resolved is not None else None
    bases = (resolved.price_bases if resolved is not None else None) or []
    return unit_in_force(
        (base or {}).get("unit"),
        role_currencies=conversion.role_currencies if conversion is not None else {},
        facet_currency=facet.currency if facet is not None else None,
        served_prices=next((b.prices for b in bases if b.via == "served"), None),
    )


def currency_items(
    conversion: UnitConversion | None,
    *,
    base_id: str,
    base: Mapping[str, Any] | None,
    in_force: Mapping[str, Any] | None = None,
    shown: Sequence[ConversionCurrency] | None = None,
) -> list[dict[str, Any]]:
    """One item per currency `conversion` converts to, by code, or per currency of `shown`."""
    if conversion is None:
        return []
    roles: dict[str, list[str]] = {}
    for engine_role, code in conversion.role_currencies.items():
        roles.setdefault(code, []).append(ROLES[engine_role])
    items = []
    for currency in conversion.currencies if shown is None else shown:
        item: dict[str, Any] = {"id": currency.code, "label": currency.noun}
        if currency.code in roles:
            item["roles"] = sorted(roles[currency.code])
        offers: list[dict[str, Any]] = []
        for prices, offer in (
            ("current", _current(currency)),
            ("constant", _constant(currency, conversion.default_base_year)),
        ):
            if offer is None:
                continue
            item[prices] = offer | {"active": _active(in_force, currency.code, prices)}
            unit = {"currency": currency.code, "prices": prices}
            if "base_year" in offer:
                unit["base_year"] = offer["base_year"]
            offers += _conversion_edits(base_id, base, currency, unit)
        items.append(item | {"edits": offers})
    return items


def base_years(conversion: UnitConversion | None, code: str) -> list[int]:
    """The base years constant prices in `code` convert at, which can have gaps.

    Raises:
        ProblemError: `request_invalid` when `conversion` does not convert to `code`.
    """
    currencies = [] if conversion is None else conversion.currencies
    currency = next((c for c in currencies if c.code == code), None)
    if currency is None:
        raise ProblemError(
            "request_invalid",
            detail=(
                f"This dataset does not convert to {code}. axis=currency lists the "
                "currencies it converts to."
            ),
            parameter="currency",
        )
    return list(currency.base_years)


def base_year_items(
    conversion: UnitConversion | None,
    code: str,
    *,
    base_id: str,
    base: Mapping[str, Any] | None,
    in_force: Mapping[str, Any] | None = None,
    years: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """One item per base year of `code`, or per year of `years`.

    Raises:
        ProblemError: `request_invalid` when `conversion` does not convert to `code`.
    """
    if years is None:
        years = base_years(conversion, code)
    if not years:
        return []
    assert conversion is not None  # it converts to `code`, or `base_years` raises
    currency = next(c for c in conversion.currencies if c.code == code)
    active_year = (in_force or {}).get("base_year") if _active(in_force, code, "constant") else None
    return [
        {
            "id": str(year),
            "label": str(year),
            "active": year == active_year,
            "edits": _conversion_edits(
                base_id,
                base,
                currency,
                {"currency": code, "prices": "constant", "base_year": year},
            ),
        }
        for year in years
    ]


def _active(in_force: Mapping[str, Any] | None, code: str, prices: str) -> bool:
    return in_force is not None and (in_force.get("currency"), in_force.get("prices")) == (
        code,
        prices,
    )


def _current(currency: ConversionCurrency) -> dict[str, Any] | None:
    """None when no closed run of years converts."""
    coverage = _years(currency.current_shown)
    if coverage is None:
        return None
    return {"coverage": coverage} | _without_rate(currency.current_unrated)


def _constant(currency: ConversionCurrency, default_base_year: int) -> dict[str, Any] | None:
    """None when no closed run of years or no base year converts."""
    coverage = _years(currency.constant_shown)
    base_year = settled_base_year(currency.base_years, default_base_year)
    if coverage is None or base_year is None:
        return None
    return (
        {"coverage": coverage}
        | _without_rate(currency.constant_unrated)
        | {"base_years": edits.year_spans(currency.base_years), "base_year": base_year}
    )


def _without_rate(years: Sequence[int]) -> dict[str, Any]:
    spans = edits.year_spans(years)
    return {"years_without_rate": spans} if spans else {}


def _years(window: TimeWindow | None) -> dict[str, int] | None:
    """None unless `window` states both years, which `OptionCoverage` requires."""
    if window is None or window.start_year is None or window.end_year is None:
        return None
    return {"from": window.start_year, "to": window.end_year}


def _offer(
    label: str, edit: dict[str, Any], *, change: str = "set", prices: str | None = None
) -> dict[str, Any]:
    offer = {"label": label, "change": change, "edit": edit}
    return offer if prices is None else offer | {"prices": prices}


def _conversion_edits(
    base_id: str,
    base: Mapping[str, Any] | None,
    currency: ConversionCurrency,
    unit: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Empty with no `base`, or where route 5 or a build refuses the edit."""
    current = unit["prices"] == "current"
    coverage = _years(currency.current_shown if current else currency.constant_shown)
    if base is None or coverage is None:
        return []
    edit = edits.conversion_edit(
        base_id,
        base,
        unit,
        years=(coverage["from"], coverage["to"]),
        unrated=currency.current_unrated if current else currency.constant_unrated,
    )
    if isinstance(edit, edits.EditRefused):
        return []
    return [_offer(unit_label(unit, currency.noun), edit, prices=unit["prices"])]


def _slot_edits(
    base_id: str, base: Mapping[str, Any] | None, prop: str, option: SlotOption
) -> list[dict[str, Any]]:
    ref = option.value.ref
    assert ref is not None  # `_named` keeps only options with a node
    edit = None if base is None else edits.slot_edit(base_id, base, prop, ref.ref)
    return [] if edit is None else [_offer(ref.label, edit)]


def _facet_items(
    base_id: str, base: Mapping[str, Any] | None, role: str, shown: Sequence[SlotOption]
) -> list[dict[str, Any]]:
    refs = [ref for o in shown if (ref := o.value.ref) is not None]
    if base is not None:
        edit_checks.prime([ref.ref for ref in refs], aliases=runtime.runtime_rules().aliases)
    items = []
    for option, ref in zip(shown, refs, strict=True):
        edit = (
            None if base is None else edits.facet_edit(base_id, base, _FACET_MEMBERS[role], ref.ref)
        )
        offers = [] if edit is None else [_offer(ref.label, edit)]
        items.append(_item(option, offers, with_counts=False))
    return items


def _entity_edits(
    base_id: str, base: Mapping[str, Any] | None, role: str, option: SlotOption
) -> list[dict[str, Any]]:
    """The edits that bind `role` to `option` alone, then add or remove it. Each is left out where
    route 5 refuses it, and both with no `base`.
    """
    ref = option.value.ref
    assert ref is not None  # `_named` keeps only options with a node
    if base is None:
        return []
    binding = {"kind": "side", "role": role, "refs": [ref.ref]}
    edit = edits.option_edit(base_id, base, binding)
    offers = [] if edit is None else [_offer(ref.label, edit)]
    for change, toggle in edits.member_toggle_edits(base_id, base, role, ref.ref).items():
        offers.append(_offer(f"{change.capitalize()} {ref.label}", toggle, change=change))
    return offers


def _slot_properties(part: Part) -> set[str]:
    if not isinstance(part, DefinitePart):
        return set()
    resolved = part.spec.resolved
    keys = [slot.key for slot in resolved.slots] + [menu.key for menu in resolved.slot_options]
    return {key.property.ref for key in keys if key.property is not None}


def _item(option: SlotOption, offers: list[dict[str, Any]], *, with_counts: bool) -> dict[str, Any]:
    ref = option.value.ref
    assert ref is not None  # `_named` keeps only options with a node
    item: dict[str, Any] = {"id": ref.ref, "label": ref.label}
    window = option.coverage.window if option.coverage is not None else None
    if (years := _years(window)) is not None:
        item["coverage"] = years
    if option.party_kind in ("total", "residual"):
        item["party_kind"] = option.party_kind
    if with_counts:
        if option.served_rows is not None:
            item["rows"] = option.served_rows
        if option.served_rows_exact is not None:
            item["rows_exact"] = option.served_rows_exact
    if option.parent is not None:
        item["parent"] = option.parent
    return item | {"edits": offers}


def _named(options: Sequence[SlotOption]) -> list[SlotOption]:
    """The options with a node, which `OptionItem.id` needs."""
    return [o for o in options if o.value.ref is not None]
