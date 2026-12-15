"""Route 4's answer for a body that names a stored definition: `{"base"}` with or without
`text` (`request_map.BaseRequest`).

A base alone is the dataset's described part (`described.described_part`, without option
coverage), projected as a one-part answer with no `edit`. It calls no model and reserves no
spend, and route 7 shares its cached parts. A base with text is a text edit of that part
(`text_edit.text_edit_answer`), one model call. A base that cannot be described is a one-part
`unsupported` answer, with or without text, refused before any model call
(`text_edit.description_unavailable`).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2.answer.described import (
    DefinitionWithheld,
    NotDescribed,
    described_part,
)
from dfo_apis.v2.answer.projection import Projected, project_named, projection_context
from dfo_apis.v2.answer.request_map import BaseRequest
from dfo_apis.v2.answer.text_edit import description_unavailable, refused_answer, text_edit_answer
from dfo_apis.v2.known import DatasetMoved
from dfo_apis.v2.limits.spend import RequestSpend
from dfo_apis.v2.problems import ProblemError
from search.engine.deps import SearchDeps


async def base_answer(
    request: BaseRequest,
    *,
    deps: SearchDeps,
    store: DatasetStore,
    release: str,
    as_of: date,
    spend: RequestSpend,
) -> Projected:
    """The one-part answer for `request` and the definition rows it needs: the described
    dataset for a base alone, the edited dataset for a base with `text`.

    Call inside `bound_search_deps` and the request's `spending(spend)` scope. `store` has
    the stored definitions.

    A base the id map holds under an old id is answered for the id the map gives, so the
    answer names the new id.

    Raises:
        ProblemError: `dataset_unknown` when the registry does not record the base or has
            no readable definition of it, `identity_quarantined` when its definition is
            quarantined, and for a text edit the problems of `text_edit_answer`.
    """
    try:
        try:
            described = await described_part(request.base, coverage=False, deps=deps, store=store)
        except DatasetMoved as moved:
            # An old id the id map holds answers for its identity version 2 id, with no redirect.
            request = replace(request, base=moved.new_id)
            described = await described_part(request.base, coverage=False, deps=deps, store=store)
    except DefinitionWithheld as exc:
        raise ProblemError(
            "identity_quarantined",
            detail=f"Two definitions hash to {exc.dataset_id}, so neither is served.",
        ) from exc
    except NotDescribed as exc:
        return refused_answer(
            question=request.text or request.base,
            release=release,
            as_of=as_of,
            refusal=description_unavailable(exc),
        )
    if request.text is None:
        context = projection_context(release=release, as_of=as_of)
        return project_named(described.resolution, context=context)
    return await text_edit_answer(
        request,
        described,
        described.definition,
        deps=deps,
        release=release,
        as_of=as_of,
        spend=spend,
    )
