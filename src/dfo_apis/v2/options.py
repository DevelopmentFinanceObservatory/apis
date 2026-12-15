"""Route 7, `GET /v2/datasets/{id}/options?role=`: the choices for one role, facet or
constraint slot of a stored dataset.

The route serves one list of the dataset's described part (`described_part`, with option
coverage), picked by `role`:

- `provider`, `recipient` and `place` list the entity options on that role axis
  (`stores.specs.definition.ROLES`), with their coverage and no parent.
- `source`, `unit` and `method` list the facet options on provenance, unit and measurement
  method.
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

A role the dataset does not take answers `400 request_invalid`, its detail listing the roles
it takes. A page has at most `page_size` items, and `page_token` names the next page of the
same role. A page is in the `short` cache class with an `ETag`, or `no-store` when a read behind the part
was cut.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any

from fastapi import APIRouter, Query, Request, Response

from dfo_apis.search.models.doors.response import DefinitePart, Part
from dfo_apis.search.models.spec.options import SlotOption
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs.definition import ENGINE_ROLES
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

RESERVED_ROLES = (*ENGINE_ROLES, *FACET_ROLES)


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
    ) -> Response:
        admitted = await admission.admit(request, READ_HEAVY_CLASS)
        offset = 0 if page_token is None else _offset(page_token, role)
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
        items = role_items(described.part, role, base_id=dataset_id, base=described.definition)
        page: dict[str, Any] = {"items": items[offset : offset + page_size]}
        headers: dict[str, str] = {}
        if offset + page_size < len(items):
            token = encode_page_token({"r": role, "o": offset + page_size})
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


def _offset(page_token: str, role: str) -> int:
    decoded = decode_page_token(page_token)
    if (
        not isinstance(decoded, dict)
        or decoded.get("r") != role
        or not isinstance(offset := decoded.get("o"), int)
        or offset < 0
    ):
        raise ProblemError(
            "request_invalid",
            detail="The page_token is not one this route issued for this role.",
            pointer="/page_token",
        )
    return offset


def role_items(
    part: Part, role: str, *, base_id: str, base: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """The `OptionItem`s `role` lists on `part`, the part of dataset `base_id`, whose
    public definition is `base` (`identity_entry.base_definition`). With no `base`, no item
    has an `edit`.

    An entity item carries the `edit` of `base_id` that sets its role to the item
    (`edits.option_edit`, which the answer's scope alternatives use), clearing the role from
    `open_roles` when `base` leaves it open. The edit reads `base`, the identity version 2
    definition route 5 edits, and never the member query the engine read for it. A facet or
    constraint-slot item has no edit form there, so it has no `edit`.

    Raises:
        ProblemError: `request_invalid` when `role` is neither a reserved role nor the
            property id of one of the part's constraint slots.
    """
    resolved = part.spec.resolved if isinstance(part, DefinitePart) else None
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
        bounds = {"from": window.start_year, "to": window.end_year}
        item["coverage"] = {key: year for key, year in bounds.items() if year is not None}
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
