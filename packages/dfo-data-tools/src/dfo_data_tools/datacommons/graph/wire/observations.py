from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from dfo_data_tools.datacommons.graph.errors import ReadErrorFactory


def whole_observations(body: object, variables: Sequence[str], *, error: ReadErrorFactory) -> dict:
    """The `/v2/observation` reply `body`, whose `byVariable` names each of the `variables` asked
    for. The graph names a variable with no data and one it does not know too, so a reply that
    lacks one is broken and raises `error`, as it would otherwise read as no data. A read that
    names no variable gets no `byVariable` when its entities have none, returned here as empty."""
    if isinstance(body, dict):
        by_variable = body.get("byVariable", None if variables else {})
        if (
            isinstance(by_variable, dict)
            and by_variable.keys() >= set(variables)
            and all(isinstance(entry, dict) for entry in by_variable.values())
        ):
            return cast("dict", body | {"byVariable": by_variable})
    raise error("graph gave a malformed observation reply: byVariable does not name what was asked")
