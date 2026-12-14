"""Route 4's answer for a body that names a stored definition: `{"base"}` with or without
`text` (`request_map.BaseRequest`)."""

from __future__ import annotations

from datetime import date

from dfo_apis.v2.answer.projection import Projected
from dfo_apis.v2.answer.request_map import BaseRequest
from search.engine.deps import SearchDeps


async def base_answer(
    request: BaseRequest, *, deps: SearchDeps, release: str, as_of: date
) -> Projected:
    """The one-part answer for `request` and the definition rows it needs: the described
    dataset for a base alone, the edited dataset for a base with `text`.

    Raises:
        NotImplementedError: route 4 does not serve `base` bodies yet.
    """
    raise NotImplementedError("route 4 does not serve base bodies yet")
