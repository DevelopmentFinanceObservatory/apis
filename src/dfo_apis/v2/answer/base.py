"""Route 4's answer for a body that names a stored definition (`{"base"}`).

The base is promoted into the registry first, since the answer names it as a dataset to build. It
calls no model and reserves no spend.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import date
from functools import partial
from typing import Any

from dfo_apis.contract import code_rules, document
from dfo_apis.search.models.response import ResolveResponse
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer import edits
from dfo_apis.v2.answer.candidates import Expanded
from dfo_apis.v2.answer.described import (
    DefinitionWithheld,
    NotDescribed,
    described_part,
)
from dfo_apis.v2.answer.projection import (
    Projected,
    ProjectionContext,
    project_named,
    projection_context,
)
from dfo_apis.v2.answer.request_map import BaseRequest
from dfo_apis.v2.builds import stored_dataset
from dfo_apis.v2.known import DatasetMoved
from dfo_apis.v2.naming import Named, named_ids, quarantined_named
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from search.engine.core import RequestBudget
from search.engine.deps import SearchDeps
from search.engine.withheld_figures import off_the_loop, withhold

_ANSWER_PATH = "/v2/search/resolve"


async def base_answer(
    request: BaseRequest,
    *,
    deps: SearchDeps,
    store: DatasetStore,
    release: str,
    as_of: date,
    named: Named,
    budget: RequestBudget,
    checks: edit_checks.EditChecks,
    on_described: Callable[[], None] = lambda: None,
) -> Projected:
    """The one-part answer for the described dataset. Call inside `bound_search_deps`.

    An id-mapped old id answers under its new id. Raises `dataset_unknown` or
    `identity_quarantined`.
    """
    try:
        await asyncio.to_thread(stored_dataset, store, request.base)
    except DatasetMoved as moved:
        # No redirect.
        request = replace(request, base=moved.new_id)
        await asyncio.to_thread(stored_dataset, store, request.base)
    try:
        described = await described_part(
            request.base,
            coverage=False,
            answer=True,
            skip_cache=request.skip_cache,
            deps=deps,
            store=store,
            named=named,
            budget=budget,
        )
    except DefinitionWithheld as exc:
        raise ProblemError(
            "identity_quarantined",
            detail=f"Two definitions hash to {exc.dataset_id}, so neither is served.",
        ) from exc
    except NotDescribed as exc:
        return refused_answer(
            question=request.base,
            release=release,
            as_of=as_of,
            refusal=description_unavailable(exc),
            named=named,
        )
    on_described()
    context = projection_context(
        release=release, as_of=as_of, question=request.base, described=True
    )
    resolution: ResolveResponse = described.resolution
    if deps.withdrawn_datasets is not None:
        # The describe is cached, so withdrawal is decided here.
        withdrawn = await deps.withdrawn_datasets.current()
        rows = deps.withdrawn_datasets.rows()
        held = await off_the_loop(
            partial(withhold, resolution, withdrawn, rows=rows), withdrawn, rows
        )
        resolution = held.shown
    projected = await project_checked(resolution, context=context, named=named, checks=checks)
    projected.answer["parts"] = [
        {"index": part["index"], "status": part["status"], "question": request.base, **part}
        for part in projected.answer["parts"]
    ]
    return projected


_CHECKS_S = 5.0
"""Bounds the graph reads of one answer's edit checks. On dev one batched read of 24 sources took
0.25 to 1.9 s.
"""

_REST_OF_ANSWER_S = 1.0
"""Left for the rest of the projection and the row writes."""


def _checks_deadline() -> float:
    budget = time.monotonic() + _CHECKS_S
    request = bounded_deadline(None)
    return budget if request is None else min(budget, request - _REST_OF_ANSWER_S)


async def project_checked(
    response: ResolveResponse | Expanded,
    *,
    context: ProjectionContext,
    named: Named,
    checks: edit_checks.EditChecks,
) -> Projected:
    """`project_named` in a worker thread, with option checks as route 5 makes them.

    The edits are an extra: if their reads fail or time out, switches say `service_unavailable` and
    other edits are left out.
    """

    def checked() -> Projected:
        with (
            edits.option_checks(),
            edit_checks.checking(checks, subject="route 4's answer", deadline=_checks_deadline()),
        ):
            return project_named(response, context=context, named=named)

    return await asyncio.to_thread(checked)


def refused_answer(
    *, question: str, release: str, as_of: date, refusal: Mapping[str, Any], named: Named
) -> Projected:
    part = {"index": 0, "status": "unsupported", "refusal": dict(refusal)}
    answer = {
        "release": release,
        "question": question,
        "as_of": as_of.isoformat(),
        "status": "unsupported",
        "parts": [part],
    }
    return Projected(answer=answer, named=named)


async def withhold_quarantined(answer: dict[str, Any], *, store: DatasetStore) -> None:
    """Replace each part naming a quarantined id with an `unsupported` part, so no event names it.

    Raises `upstream_unavailable` when the quarantine cannot be read.
    """
    refused = await asyncio.to_thread(quarantined_named, store, answer)
    if not refused:
        return
    parts = answer["parts"]
    for position, part in enumerate(parts):
        if named_ids(part) & refused:
            parts[position] = {
                "index": part["index"],
                **({"question": part["question"]} if "question" in part else {}),
                "status": "unsupported",
                "refusal": _refusal(
                    "identity_quarantined",
                    "Two definitions hash to a dataset this part names, so neither is served.",
                ),
            }
    statuses = {part["status"] for part in parts}
    answer["status"] = statuses.pop() if len(statuses) == 1 else "mixed"
    if not any(part.get("steps") and part.get("dataset") for part in parts):
        answer.pop("next", None)


def description_unavailable(exc: NotDescribed) -> dict[str, Any]:
    """The engine's code where route 4 lists it as a refusal, else `description_unavailable`."""
    cause = exc.cause
    if (
        exc.kind == "engine"
        and isinstance(cause, EngineInputError)
        and cause.code in _route_refusal_codes()
    ):
        return _refusal(cause.code, str(cause))
    what = {
        "derived": "a derived dataset",
        "pinned": "a dataset of one named variable",
        "engine": "a dataset the engine cannot read again",
    }[exc.kind]
    refusal = _refusal(
        "description_unavailable",
        f"{exc.dataset_id} is {what}, which this route cannot describe. "
        "Read it from its dataset and versions routes.",
    )
    refusal["next"] = [
        {"method": "GET", "href": f"/v2/datasets/{exc.dataset_id}"},
        {"method": "GET", "href": f"/v2/datasets/{exc.dataset_id}/versions"},
    ]
    return refusal


def _route_refusal_codes() -> frozenset[str]:
    return frozenset(document()["paths"][_ANSWER_PATH]["post"]["x-refusal-codes"])


def _refusal(code: str, detail: str) -> dict[str, Any]:
    return {"code": code, "action": code_rules()[code].action, "detail": detail}
