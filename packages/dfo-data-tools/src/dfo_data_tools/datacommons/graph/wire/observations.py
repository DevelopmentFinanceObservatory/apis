from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from dfo_data_tools.datacommons.graph.errors import ReadErrorFactory


def whole_observations(body: object, variables: Sequence[str], *, error: ReadErrorFactory) -> dict:
    """The `/v2/observation` reply, checked to name every variable asked for.

    The graph names a variable with no data or unknown too, so a missing one means a broken reply
    that would otherwise read as no data.
    """
    if isinstance(body, dict):
        by_variable = body.get("byVariable", None if variables else {})
        if (
            isinstance(by_variable, dict)
            and by_variable.keys() >= set(variables)
            and all(isinstance(entry, dict) for entry in by_variable.values())
        ):
            return cast("dict", body | {"byVariable": by_variable})
    raise error("graph gave a malformed observation reply: byVariable does not name what was asked")
