"""Route 4's answer for a body that names a stored definition: `{"base"}` with or without
`text` (`request_map.BaseRequest`).

A base alone is the dataset's described part (`described.described_part`, without option
coverage), projected as a one-part answer with no `edit`. It calls no model and reserves no
spend, and route 7 shares its cached parts.
"""

from __future__ import annotations

from datetime import date

from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2.answer.described import DefinitionWithheld, described_part
from dfo_apis.v2.answer.projection import Projected, project_named, projection_context
from dfo_apis.v2.answer.request_map import BaseRequest
from dfo_apis.v2.problems import ProblemError
from search.engine.deps import SearchDeps


async def base_answer(
    request: BaseRequest, *, deps: SearchDeps, store: DatasetStore, release: str, as_of: date
) -> Projected:
    """The one-part answer for `request` and the definition rows it needs: the described
    dataset for a base alone, the edited dataset for a base with `text`.

    Call inside `bound_search_deps`. `store` has the stored definitions.

    Raises:
        ProblemError: `dataset_unknown` when the registry does not record the base,
            `identity_quarantined` when its definition is quarantined, and `not_found` when
            it is unread or cannot be described (`described_part`).
        NotImplementedError: `request` has `text`, which route 4 does not serve yet.
    """
    if request.text is not None:
        raise NotImplementedError("route 4 does not serve text edits yet")
    try:
        described = await described_part(request.base, coverage=False, deps=deps, store=store)
    except DefinitionWithheld as exc:
        raise ProblemError(
            "identity_quarantined",
            detail=f"Two definitions hash to {exc.dataset_id}, so neither is served.",
        ) from exc
    context = projection_context(release=release, as_of=as_of)
    return project_named(described.resolution, context=context)
