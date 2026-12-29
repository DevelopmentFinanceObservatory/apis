"""The definition a World Development Indicators `StatVar`'s graph description gives.

The WDI import stores the World Bank note in `description` and appends the publisher's
code. Strip suffixes such as `"... (WorldBank Series Code: NY.GDP.MKTP.CD)"` and
`"... (WorldBank Series Code: CC.EST, Source: Detailed documentation of the WGI (...))"`.
WDI statistical variables use the `worldBank/` namespace. World Bank IDS variables sit
outside it. Their descriptions give abbreviated titles ("Debt buyback (current US$)")
without a definition.
"""

from __future__ import annotations

import re
from typing import Final

WORLD_BANK_NAMESPACE: Final = "worldBank/"
"""The dcid prefix of every World Development Indicators StatVar."""

WORLD_BANK_PROVENANCE: Final = "dc/base/WorldBankDatasets"
"""The base Data Commons provenance of the `worldBank/` StatVars, "World Bank Datasets"."""

WDI_PROVENANCE: Final = "dc/base/WorldDevelopmentIndicators"
"""The base Data Commons provenance named "World Development Indicators". It has none of the
`worldBank/` StatVars, which are World Development Indicators too."""

_SERIES_CODE: Final = re.compile(r"\s*\(WorldBank Series Code: [^()]*(?:\([^()]*\)[^()]*)*\)\s*$")
"""The parenthesised series code that ends a WDI description, holding at most one level of
nested parentheses, as a source note's can."""


def world_bank_definition(stat_var: str, description: str | None) -> str | None:
    """The definition `description`, a `StatVar`'s graph `description`, gives `stat_var`.

    Returns:
        For a `StatVar` in the `worldBank/` namespace, trim the publisher's code suffix
        and any surrounding whitespace. Return `None` for an empty result, a variable
        outside that namespace, or a missing description.
    """
    if description is None or not stat_var.startswith(WORLD_BANK_NAMESPACE):
        return None
    return _SERIES_CODE.sub("", description).strip() or None


def writes_world_bank_code(stat_var: str, code: str) -> bool:
    """Whether the dcid `stat_var` writes the World Bank series `code`, in any case: base Data
    Commons writes "SP.DYN.TFRT.IN" as `worldBank/SP_DYN_TFRT_IN`, with an underscore for each
    point."""
    written = WORLD_BANK_NAMESPACE + code.replace(".", "_")
    return stat_var.casefold() == written.casefold()
