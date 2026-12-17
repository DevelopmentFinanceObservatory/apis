"""Route 4's answer for a body that names a stored definition: `{"base"}`
(`request_map.BaseRequest`).

The base is promoted into the registry first (`builds.stored_dataset`), since the answer
names it as a dataset a version request builds. The answer is the dataset's described part
(`described.described_part`, without option coverage, with the observations and skills an
answer to a question reads), projected as a one-part answer whose question, and its part's,
is the base id: the describe posts no words. Its scope options are the ones the dataset has,
so each rule axis's active option is `settled_by: held`. It calls no model and reserves no
spend, and route 7 shares its cached parts. A derived base, or one the engine refuses, is a one-part
`unsupported` answer (`description_unavailable`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from datetime import date
from typing import Any

from dfo_apis.search.models.doors.response import ResolveResponse
from dfo_apis.search.models.terms.role_kinds import TypeReader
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
from dfo_apis.v2.contract import code_rules, document
from dfo_apis.v2.known import DatasetMoved
from dfo_apis.v2.naming import Named, named_ids, quarantined_named
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.core import RequestBudget
from search.engine.deps import SearchDeps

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
) -> Projected:
    """The one-part answer for `request`: the described dataset. `named` keeps the base's
    stored definition and every id the projection mints.

    Call inside `bound_search_deps`. `store` has the stored definitions. The describe runs
    under `budget`, the request's one budget, which route 4 builds and enforces.

    A base the id map lists under an old id is answered for the id the map gives, so the
    answer names the new id.

    Raises:
        ProblemError: `dataset_unknown` when neither the registry nor a definition row records
            the base, or the registry has no readable definition of it, and
            `identity_quarantined` when its definition is quarantined.
    """
    try:
        await asyncio.to_thread(stored_dataset, store, request.base)
    except DatasetMoved as moved:
        # An old id the id map lists answers for its identity version 2 id, with no redirect.
        request = replace(request, base=moved.new_id)
        await asyncio.to_thread(stored_dataset, store, request.base)
    try:
        described = await described_part(
            request.base,
            coverage=False,
            answer=True,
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
    context = projection_context(
        release=release, as_of=as_of, question=request.base, described=True
    )
    projected = await project_checked(
        described.resolution, context=context, named=named, graph=deps.graph
    )
    # The part states its question beside its index and status, where a question part does.
    projected.answer["parts"] = [
        {"index": part["index"], "status": part["status"], "question": request.base, **part}
        for part in projected.answer["parts"]
    ]
    return projected


async def project_checked(
    response: ResolveResponse | Expanded,
    *,
    context: ProjectionContext,
    named: Named,
    graph: TypeReader,
) -> Projected:
    """`project_named` in a worker thread, so the route 5 option checks (`edits.options_edit`)
    leave the event loop free. It runs inside `edits.option_checks`, which reads each base's
    stored scope once, and inside `edit_checks.checking` over the bound release's code index
    and `graph`, so each edit the answer offers is checked as route 5 checks it. Call inside
    `bound_search_deps`."""
    checks = edit_checks.edit_checks(code_index=get_index(), graph=graph)

    def checked() -> Projected:
        with edits.option_checks(), edit_checks.checking(checks, subject="route 4's answer"):
            return project_named(response, context=context, named=named)

    return await asyncio.to_thread(checked)


def refused_answer(
    *, question: str, release: str, as_of: date, refusal: Mapping[str, Any], named: Named
) -> Projected:
    """The one-part `unsupported` answer whose part has `refusal`."""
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
    """Replace, in `answer`, each part that names a quarantined dataset id (`quarantined_named`,
    the quarantine route 6 applies) with an `unsupported` part whose refusal is
    `identity_quarantined`, so no event names the id. The answer's status follows its parts,
    and its `next` stays only while a part still has steps and a dataset.

    Raises:
        ProblemError: `upstream_unavailable` when the quarantine cannot be read.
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
    """The refusal of a base `describe` cannot state: the engine's code for an identity
    it refuses outright, when route 4 lists that code as a refusal, else
    `description_unavailable`, naming the routes that serve the dataset."""
    cause = exc.cause
    if (
        exc.kind == "engine"
        and isinstance(cause, EngineInputError)
        and cause.code in _route_refusal_codes()
    ):
        return _refusal(cause.code, str(cause))
    what = {
        "derived": "a derived dataset",
        "engine": "a dataset the engine cannot read again",
    }[exc.kind]
    refusal = _refusal(
        "description_unavailable",
        f"{exc.dataset_id} is {what}, which this route cannot describe. "
        "Read it from its dataset and versions routes.",
    )
    refusal["next"] = [
        {"tool": "describe", "method": "GET", "href": f"/v2/datasets/{exc.dataset_id}"},
        {"method": "GET", "href": f"/v2/datasets/{exc.dataset_id}/versions"},
    ]
    return refusal


def _route_refusal_codes() -> frozenset[str]:
    return frozenset(document()["paths"][_ANSWER_PATH]["post"]["x-refusal-codes"])


def _refusal(code: str, detail: str) -> dict[str, Any]:
    return {"code": code, "action": code_rules()[code].action, "detail": detail}
