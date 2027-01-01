"""Which facet units describe counts.

A `StatVar` measuring `value` (every SDG and UN System variable) says it counts only through its
unit. The UN System names count units by SDMX `UNIT_MEASURE` code: `COUNT` and `COUNT_*` are
counts, while `RATIO_COUNT_*` and `AVG_COUNT_*` are not.
"""

from __future__ import annotations

from typing import Final

_UN_UNIT_PREFIX: Final = "undata/UNIT_MEASURE-"
_UN_COUNT_CODE: Final = "COUNT"

_GRAPH_COUNT_UNITS: Final = frozenset(
    {"SDG_NUMBER", "SDG_NUM_TH", "SDG_NUM_M", "PeopleInThousands"}
)
_PERSON_COUNT_UNITS: Final = frozenset(
    {
        f"{_UN_UNIT_PREFIX}COUNT_PERSONS",
        f"{_UN_UNIT_PREFIX}COUNT_PERSONS_F",
        "PeopleInThousands",
    }
)


def is_count_unit(unit: str | None) -> bool:
    if unit is None:
        return False
    if unit.startswith(_UN_UNIT_PREFIX):
        code = unit.removeprefix(_UN_UNIT_PREFIX)
        return code == _UN_COUNT_CODE or code.startswith(f"{_UN_COUNT_CODE}_")
    return unit in _GRAPH_COUNT_UNITS


def is_person_count_unit(unit: str | None) -> bool:
    return unit in _PERSON_COUNT_UNITS
