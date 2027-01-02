"""The definition a World Development Indicators `StatVar`'s graph description gives.

The WDI import appends the publisher's series code to the World Bank note. IDS variables sit outside
`worldBank/` and their descriptions give abbreviated titles without a definition.
"""

from __future__ import annotations

import re
from typing import Final

WORLD_BANK_NAMESPACE: Final = "worldBank/"
_SERIES_CODE: Final = re.compile(r"\s*\(WorldBank Series Code: [^()]*(?:\([^()]*\)[^()]*)*\)\s*$")
"""At most one level of nested parentheses, as a source note's can."""


def world_bank_definition(stat_var: str, description: str | None) -> str | None:
    if description is None or not stat_var.startswith(WORLD_BANK_NAMESPACE):
        return None
    return _SERIES_CODE.sub("", description).strip() or None
