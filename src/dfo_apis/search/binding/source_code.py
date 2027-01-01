"""Resolve a part's publisher code to its statistical variables, which replace embedding recall.

A code compiles before any read, against the part's allowed sources. It is refused when none or
several of them file it, or when a `StatVar` of it has another code too, unless the codes pin
different units (WEO NGDPD and NGDP), where the part's unit is bound to the pin.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.families.values.bound_values import elects_within
from dfo_apis.search.models.terms.identity import (
    IdentityBindingValue,
    IdentityCurrencyRole,
    IdentityFacetBinding,
    IdentityFacetValueNationalCurrency,
)
from dfo_apis.search.scope.sources import SourceReference, SourceScope, source_label
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import NationalCurrency, UnitPin

if TYPE_CHECKING:
    from dfo_apis.search.models.terms.identity import BaseIdentity

type SourceCodeRefusalReason = Literal[
    "source_code_not_held", "source_code_ambiguous", "source_code_shares_variable"
]

type NotHeldCause = Literal["unknown", "excluded", "not_served", "unanswerable", "unit"]
"""`unknown`: not in the index. `excluded`: the part's sources leave out every holder. `not_served`:
the catalogue admits or graph confirms none. `unanswerable`: cannot answer as asked. `unit`:
another unit stated.
"""


@dataclass(frozen=True, slots=True)
class SeriesCodeMembers:
    """`code` is upper case and `dcids` sorted."""

    code: str
    provenance: str
    dcids: tuple[str, ...]
    unit: UnitPin | None = None


@dataclass(frozen=True, slots=True)
class SourceCodeRefusal:
    """A part whose code resolves to no `StatVar` it can answer from.

    `sources` lists every dataset with codes for `unknown`, the allowed holders for
    `source_code_ambiguous`, else the datasets that file the code.
    """

    reason: SourceCodeRefusalReason
    code: str
    cause: NotHeldCause | None = None
    sources: tuple[SourceReference, ...] = ()
    shared_codes: tuple[str, ...] = ()
    unit: UnitPin | None = None


type PartCode = SeriesCodeMembers | SourceCodeRefusal


def _provenance_reference(provenance: str) -> SourceReference:
    return SourceReference(ref=provenance, label=source_label(provenance), kind="provenance")


def not_held(code: str, *, cause: NotHeldCause, index: CodeIndex) -> SourceCodeRefusal:
    provenances = (
        sorted(index.source_code_provenances)
        if cause == "unknown"
        else list(index.source_code_members(code))
    )
    return SourceCodeRefusal(
        reason="source_code_not_held",
        code=code,
        cause=cause,
        sources=tuple(_provenance_reference(p) for p in provenances),
    )


def compile_part_code(code: str, *, scope: SourceScope | None, index: CodeIndex) -> PartCode:
    """Holders are datasets, so two members of one declared dataset count once."""
    holding = {
        dataset: dcids
        for dataset, dcids in index.source_code_members(code).items()
        if scope is None or dataset in scope.allowed
    }
    if not holding:
        cause = "excluded" if index.source_code_members(code) else "unknown"
        return not_held(code, cause=cause, index=index)
    if len(holding) > 1:
        return SourceCodeRefusal(
            reason="source_code_ambiguous",
            code=code,
            sources=tuple(_provenance_reference(p) for p in holding),
        )
    ((provenance, dcids),) = holding.items()
    pin = index.source_code_unit(provenance, code)
    if not index.code_stands_alone(provenance, code, pin):
        return SourceCodeRefusal(
            reason="source_code_shares_variable",
            code=code,
            shared_codes=index.shared_codes(provenance, code),
        )
    return SeriesCodeMembers(code=code, provenance=provenance, dcids=dcids, unit=pin)


def unit_refusal(members: SeriesCodeMembers, *, index: CodeIndex) -> SourceCodeRefusal:
    return SourceCodeRefusal(
        reason="source_code_not_held",
        code=members.code,
        cause="unit",
        sources=(_provenance_reference(members.provenance),),
        unit=members.unit,
    )


def bound_pin(binding: IdentityFacetBinding | None) -> UnitPin | None:
    """The unit a binding serves unconverted, or `None` (a set, null ref or conversion)."""
    if isinstance(binding, IdentityFacetValueNationalCurrency):
        return NationalCurrency(role=binding.national_currency.role)
    if isinstance(binding, IdentityBindingValue):
        return binding.ref
    return None


def pin_binding(pin: UnitPin) -> IdentityFacetBinding:
    if isinstance(pin, NationalCurrency):
        return IdentityFacetValueNationalCurrency(
            national_currency=IdentityCurrencyRole.model_validate({"role": pin.role})
        )
    return IdentityBindingValue(ref=pin)


def stands_alone(
    provenance: str,
    code: str,
    unit_binding: IdentityFacetBinding | None,
    index: CodeIndex,
) -> bool:
    """Whether `unit_binding` distinguishes the reading filed under `code`.

    A unit-pinning code needs its pin served unconverted and every sibling pinning another unit. For
    an unpinned code, no other code of its source may share a `StatVar`.
    """
    return index.code_stands_alone(provenance, code, bound_pin(unit_binding))


def stands_for_code(
    code: str,
    *,
    provenance: str,
    identity: BaseIdentity,
    served: Collection[str],
    read: str | None,
    index: CodeIndex,
) -> bool:
    """Whether the Spec of `identity` answers a part naming `code` from `provenance`.

    The election runs last, and for at most one code, since two unshared codes have no `StatVar` in
    common.
    """
    dataset = index.dataset_of(provenance)
    members = index.source_code_members(code).get(dataset, ())
    return (
        read is not None
        and index.dataset_of(read) == dataset
        and stands_alone(dataset, code, (identity.facets or {}).get("unit"), index)
        and set(served) <= set(members)
        and elects_within(identity, members)
    )


def _less_code_words(variable: str, code: str) -> str:
    pattern = r"(?<![\w.])" + re.escape(code) + r"(?![\w])"
    return " ".join(re.sub(pattern, " ", variable, flags=re.IGNORECASE).split())


def without_code_words(variable: str, code: str) -> str:
    """A variable made only of the code stays as it is."""
    return _less_code_words(variable, code) or variable


def names_only_code(variable: str, code: str) -> bool:
    return not _less_code_words(variable, code)
