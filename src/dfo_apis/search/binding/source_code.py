"""Resolve a part's publisher code (`ParsedPart.source_code`) to its statistical variables.

The release's code index groups variables by their `sourceIndicatorCode` arcs and their
dataset (`CodeIndex.source_code_members`). It treats codes from members of one declared
dataset as filed by that dataset. The code's members replace embedding recall
(`interpret.recall`). Shape derivation, the twin election and bind then use them as a
recalled pool. "debt service" under DT.TDS.DEGG.CD elects the by-creditor variable when the
part opens the creditor role and the aggregate when it does not.

A code compiles at the door, before any read, against the provenances the part's sources
allow (`compile_part_code`). It refuses `source_code_not_held` when no allowed provenance
contains it, `source_code_ambiguous` when two allowed provenances contain it and the part names no
source, and `source_code_shares_variable` when its source gives one of its statistical variables another
code too, so the `StatVar` cannot stand for the code alone (IDS gives one net-flow `StatVar` both
DT.NFL.IMFC.CD and DT.NFL.MIDA.CD). A code that pins a unit (`CodeIndex.source_code_unit`)
stands alone when every code sharing its statistical variables pins another (`stands_alone`). WEO's NGDPD
names GDP in US dollars and NGDP the same `StatVar` in each place's national currency. Such a
part binds the unit facet to its code's pin (`SeriesCodeMembers.unit`, `pin_binding`), and a
unit the part states that names another currency refuses `source_code_not_held` with cause
`unit`. A compiled code whose statistical variables cannot answer the part refuses `source_code_not_held`
later, from the part's pipeline (`ResolveState.no_data`). Each `source_code_not_held` names
its cause (`NotHeldCause`).

With `SearchSettings.world_bank_series_codes`, a code that no allowed dataset of the index
contains is also read as a World Development Indicators code. The graph gives those variables no
`sourceIndicatorCode` arc, and their dcids write the code (`writes_world_bank_code`), so it is
looked up among the variables the origin catalogue lists under the World Bank. Each measures a
property of its own dcid, so an identity on that property serves that variable alone
(`bound_values.elects_within`). A part that names or excludes the World Development Indicators
beside such a code means the source these variables are listed under too
(`with_world_bank_tables`).

On the raw-text door the reading posts each part's code (`parser_contract`) as a parsed
client would.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.families.values.bound_values import elects_within
from dfo_apis.search.models.terms.identity import (
    IdentityBindingValue,
    IdentityCurrencyRole,
    IdentityFacetBinding,
    IdentityFacetValueNationalCurrency,
)
from dfo_apis.search.scope.sources import (
    SourceReference,
    SourceScope,
    source_label,
)
from dfo_data_tools.description.words.world_bank import (
    WDI_PROVENANCE,
    WORLD_BANK_PROVENANCE,
    writes_world_bank_code,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import NationalCurrency, UnitPin

if TYPE_CHECKING:
    from dfo_apis.search.models.terms.identity import BaseIdentity
    from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue

type SourceCodeRefusalReason = Literal[
    "source_code_not_held", "source_code_ambiguous", "source_code_shares_variable"
]

type NotHeldCause = Literal["unknown", "excluded", "not_served", "unanswerable", "unit"]
"""Why a part's series code refuses `source_code_not_held`: the index holds no such code
(`unknown`); the part's sources leave out every provenance holding it (`excluded`); the
request's catalogue admits, or the graph confirms, none of its StatVars (`not_served`); its
StatVars cannot answer the part as asked (`unanswerable`); or the part states a unit other
than the one the code names (`unit`)."""


@dataclass(frozen=True, slots=True)
class SeriesCodeMembers:
    """Variables `dcids`, sorted, for upper-case `code` in dataset `provenance`.
    `CodeIndex.dataset_of` maps each provenance that files the code to its dataset.
    `unit` is the code's pinned unit (`CodeIndex.source_code_unit`), if any. `left_out` has the
    index's datasets that file the code and that the part's sources leave out, where a World
    Bank variable answers in their place."""

    code: str
    provenance: str
    dcids: tuple[str, ...]
    unit: UnitPin | None = None
    left_out: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class SourceCodeRefusal:
    """A part whose publisher code `code` resolves to no `StatVar` it can answer from, so it
    answers no_data with `reason`.

    `cause` explains `source_code_not_held` and is `None` for other reasons. `sources`
    names datasets via `CodeIndex.dataset_of`, with a plain table naming itself. An
    `unknown` code lists every dataset with codes in the index. Other `source_code_not_held`
    causes list the datasets that file the code. `source_code_ambiguous` lists the
    allowed datasets that file it.
    `shared_codes` are the other codes the code's source gives its statistical variables, for
    `source_code_shares_variable`. `unit` is the unit the code names, for the cause
    `unit`."""

    reason: SourceCodeRefusalReason
    code: str
    cause: NotHeldCause | None = None
    sources: tuple[SourceReference, ...] = ()
    shared_codes: tuple[str, ...] = ()
    unit: UnitPin | None = None


type PartCode = SeriesCodeMembers | SourceCodeRefusal
"""What a part's series code compiles to (`compile_part_code`)."""


def _provenance_reference(provenance: str) -> SourceReference:
    return SourceReference(ref=provenance, label=source_label(provenance), kind="provenance")


def not_held(
    code: str, *, cause: NotHeldCause, index: CodeIndex, holder: str | None = None
) -> SourceCodeRefusal:
    """The `source_code_not_held` refusal of `code` for `cause`, naming the datasets
    `SourceCodeRefusal.sources` describes (`CodeIndex.source_code_members`), and `holder`,
    a provenance that files the code outside the index. A part that read `holder`'s variable
    read no other, so a refusal of what it served names `holder` alone."""
    provenances = (
        sorted(index.source_code_provenances)
        if cause == "unknown"
        else list(index.source_code_members(code))
    )
    if holder is not None and holder not in provenances:
        read_alone = cause in ("not_served", "unanswerable")
        provenances = [holder] if read_alone else [*provenances, holder]
    return SourceCodeRefusal(
        reason="source_code_not_held",
        code=code,
        cause=cause,
        sources=tuple(_provenance_reference(p) for p in provenances),
    )


def _world_bank_members(code: str, catalogue: Catalogue) -> SeriesCodeMembers | None:
    """The World Development Indicators variable `code` names, or `None` when `catalogue` lists
    none that the World Bank publishes."""
    for dcid in catalogue.provenance_variables(WORLD_BANK_PROVENANCE):
        if writes_world_bank_code(dcid, code):
            return SeriesCodeMembers(code=code, provenance=WORLD_BANK_PROVENANCE, dcids=(dcid,))
    return None


def with_world_bank_tables(scope: SourceScope, *, code: str, catalogue: Catalogue) -> SourceScope:
    """`scope`, where `code` is a World Bank code, with each mention that stands for
    `WDI_PROVENANCE` standing for `WORLD_BANK_PROVENANCE` too. The catalogue gives the World
    Development Indicators two rows, and "WDI" names the one without the code's variable. An
    exclusion of either row leaves the variable out, as `compile_sources` applies exclusions
    after inclusions."""
    if _world_bank_members(code, catalogue) is None:
        return scope

    def widened(refs: frozenset[str]) -> frozenset[str]:
        return refs | {WORLD_BANK_PROVENANCE} if WDI_PROVENANCE in refs else refs

    removals = tuple(map(widened, scope.removals))
    allowed = widened(scope.allowed)
    if any(WORLD_BANK_PROVENANCE in removed for removed in removals):
        allowed -= {WORLD_BANK_PROVENANCE}
    return replace(
        scope,
        allowed=allowed,
        expansions=tuple(map(widened, scope.expansions)),
        removals=removals,
    )


def compile_part_code(
    code: str,
    *,
    scope: SourceScope | None,
    index: CodeIndex,
    base_catalogue: Catalogue | None = None,
) -> PartCode:
    """The statistical variables the publisher code `code` names under the one dataset with it that
    `scope` allows (every dataset when `scope` is `None`), or the refusal the module
    docstring describes. The holders are datasets (`CodeIndex.source_code_members`), so two
    members of one declared dataset with the code are one holder. A code that no allowed dataset
    contains is read as a World Bank code where `base_catalogue` is given
    (`_world_bank_members`)."""
    holding = {
        dataset: dcids
        for dataset, dcids in index.source_code_members(code).items()
        if scope is None or dataset in scope.allowed
    }
    if not holding:
        world_bank = None if base_catalogue is None else _world_bank_members(code, base_catalogue)
        if world_bank is not None and (scope is None or world_bank.provenance in scope.allowed):
            return replace(world_bank, left_out=frozenset(index.source_code_members(code)))
        cause = "excluded" if world_bank or index.source_code_members(code) else "unknown"
        names_world_bank = world_bank is not None or (
            cause == "unknown" and base_catalogue is not None
        )
        return not_held(
            code,
            cause=cause,
            index=index,
            holder=WORLD_BANK_PROVENANCE if names_world_bank else None,
        )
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
    """The `source_code_not_held` refusal, cause `unit`, of a part naming the code of
    `members` and stating a unit other than the one the code names."""
    return SourceCodeRefusal(
        reason="source_code_not_held",
        code=members.code,
        cause="unit",
        sources=(_provenance_reference(members.provenance),),
        unit=members.unit,
    )


def bound_pin(binding: IdentityFacetBinding | None) -> UnitPin | None:
    """The unit an identity's unit binding serves unconverted, as a code's pin states one: a
    literal unit ref as its dcid, a national-currency binding as its `NationalCurrency`, and
    `None` for any other binding (a set, a null ref, a conversion request) or none."""
    if isinstance(binding, IdentityFacetValueNationalCurrency):
        return NationalCurrency(role=binding.national_currency.role)
    if isinstance(binding, IdentityBindingValue):
        return binding.ref
    return None


def pin_binding(pin: UnitPin) -> IdentityFacetBinding:
    """The identity unit binding that serves the code pin `pin` unconverted: the
    literal ref of a unit dcid, or identity v1's national-currency binding."""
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
    """Whether `unit_binding` distinguishes the reading that `provenance` files under
    `code` (`CodeIndex.code_stands_alone`). For a code
    pinning a unit, only when the binding serves that pin, unconverted, and every sibling
    code pins another unit; for an unpinned code, only when no other code of its source
    shares a `StatVar` with it."""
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
    The Spec serves `served` from `read`. Compare `read` and `provenance` by dataset
    (`CodeIndex.dataset_of`), so a declared dataset can answer a code a member files.

    The Spec reads `provenance`'s dataset alone, where a part naming it reads only it. The
    code stands alone in the unit the Spec's identity binds (`stands_alone`), as
    `compile_part_code` requires of its pin. Each of
    `served` is one of the code's, as recall from the code's statistical variables leaves them. The
    statistical variables a Datasets mint of `identity` serves are known and all the code's
    (`bound_values.elects_within`), as the part's pipeline requires
    (`region.pipeline._within_source_code`). The election runs last, and for one code of a
    Spec at most, since two unshared codes have no `StatVar` in common."""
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
    """`variable` less each token that writes `code`, in any case."""
    pattern = r"(?<![\w.])" + re.escape(code) + r"(?![\w])"
    return " ".join(re.sub(pattern, " ", variable, flags=re.IGNORECASE).split())


def without_code_words(variable: str, code: str) -> str:
    """`variable` less each token that writes `code`, in any case. "debt service
    DT.TDS.DEGG.CD" reads "debt service". A variable made only of the code stays as it is."""
    return _less_code_words(variable, code) or variable


def names_only_code(variable: str, code: str) -> bool:
    """Whether `variable` has no word but those writing `code`, or none at all."""
    return not _less_code_words(variable, code)
