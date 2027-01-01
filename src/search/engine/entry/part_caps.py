"""The parsed door's caps on a part's lists, applied when a reading maps to the request and again
once its normal form grows a part, so the part and its restatement stay within them.
"""

from __future__ import annotations

from collections.abc import Mapping

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.request import (
    PARSED_MAX_PART_BREAKDOWNS,
    PARSED_MAX_PART_ENTITIES,
    PARSED_MAX_PART_OPERATIONS,
    PARSED_MAX_PART_PURPOSE_CODES,
    PARSED_MAX_PART_QUALIFIERS,
    PARSED_MAX_PART_SOURCES,
    PARSED_MAX_PARTS,
    ParsedPart,
)
from dfo_apis.search.runtime.config import settings

# Each capped list, its cap, and the words its warning counts one and several by.
PART_CAPS: tuple[tuple[str, int, str, str], ...] = (
    ("qualifiers", PARSED_MAX_PART_QUALIFIERS, "unsupported qualifier", "unsupported qualifiers"),
    ("breakdowns", PARSED_MAX_PART_BREAKDOWNS, "breakdown", "breakdowns"),
    ("purpose_codes", PARSED_MAX_PART_PURPOSE_CODES, "purpose code", "purpose codes"),
    ("entities", PARSED_MAX_PART_ENTITIES, "entity", "entities"),
    ("sources", PARSED_MAX_PART_SOURCES, "source", "sources"),
    ("operations", PARSED_MAX_PART_OPERATIONS, "operation", "operations"),
)


def most_parts() -> int:
    return min(settings().max_variables, PARSED_MAX_PARTS)


def dropped_warnings(overflow: Mapping[str, int]) -> list[Warning]:
    warnings: list[Warning] = []
    for field, _, one, several in PART_CAPS:
        if count := overflow.get(field, 0):
            warnings.append(
                Warning(
                    code=QUERY_QUALIFIER_DROPPED,
                    severity="degraded",
                    message=(
                        f"{count} additional {one if count == 1 else several} "
                        f"{'was' if count == 1 else 'were'} not applied."
                    ),
                )
            )
    return warnings


def within_caps(part: ParsedPart) -> tuple[ParsedPart, list[Warning]]:
    """`part` itself when no list is past its cap."""
    update: dict[str, object] = {}
    overflow: dict[str, int] = {}
    for field, cap, _, _ in PART_CAPS:
        entries = getattr(part, field)
        if entries is not None and len(entries) > cap:
            update[field] = list(entries[:cap])
            overflow[field] = len(entries) - cap
    if not update:
        return part, []
    return part.model_copy(update=update), dropped_warnings(overflow)
