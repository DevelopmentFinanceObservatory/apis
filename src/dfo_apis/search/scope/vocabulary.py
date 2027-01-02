"""Option ids: `<axis>:<value>`, one string per option on every part."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import get_args

from dfo_apis.search.models.terms.vocab import SCOPE_AXES, ScopeAxis
from dfo_data_tools.indexes.code_index.model.scope_conventions import MeasureBasis, ProviderScope

REGION_MEMBERS_AND_RESIDUALS = "region:members_and_residuals"
REGION_MEMBERS_ONLY = "region:members_only"
_CODE_NUMBER = re.compile(r"(\d+)$")


def option_id(axis: ScopeAxis, value: str) -> str:
    return f"{axis}:{value}"


def option_axis(option: str) -> ScopeAxis:
    axis = option.partition(":")[0]
    if axis not in SCOPE_AXES:
        raise ValueError(f"option id {option!r} names no scope axis")
    return axis


def ends_in_number(code: str) -> bool:
    return _CODE_NUMBER.search(code) is not None


def sector_option_id(codes: Iterable[str]) -> str:
    """The sector option binding `codes` in ascending number order. Raises `ValueError` for a dcid
    with no number or an empty list.
    """
    numbers = []
    for code in codes:
        if (match := _CODE_NUMBER.search(code)) is None:
            raise ValueError(f"sector code {code!r} ends in no code number")
        numbers.append(match.group(1))
    if not numbers:
        raise ValueError("a sector option binds at least one code")
    return option_id("sector", "+".join(sorted(set(numbers), key=int)))


def measure_basis_option_id(basis: MeasureBasis) -> str:
    return option_id("measure_basis", basis)


def provider_option_id(scope: ProviderScope) -> str:
    return option_id("provider", scope)


MEASURE_BASIS_OPTIONS: tuple[str, ...] = tuple(
    measure_basis_option_id(basis) for basis in get_args(MeasureBasis)
)
PROVIDER_OPTIONS: tuple[str, ...] = tuple(
    provider_option_id(scope) for scope in get_args(ProviderScope)
)
REGION_OPTIONS: tuple[str, ...] = (REGION_MEMBERS_AND_RESIDUALS, REGION_MEMBERS_ONLY)
