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

On the raw-text door the extraction names no code, and `scan_source_codes` finds one in the
query's words: a code in the index or a dotted publisher-code token (`_SERIES_CODE`)
absent from the index. The latter refuses `source_code_not_held` with cause
`unknown`, naming the code.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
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
"""Why a part's series code refuses `source_code_not_held`: the index holds no such code
(`unknown`); the part's sources leave out every provenance holding it (`excluded`); the
request's catalogue admits, or the graph confirms, none of its StatVars (`not_served`); its
StatVars cannot answer the part as asked (`unanswerable`); or the part states a unit other
than the one the code names (`unit`)."""

# A token runs between whitespace, brackets, quotes and the separators prose puts between
# words. `.`, `_` and `-` stay inside it because publisher codes can include them.
_TOKEN = re.compile("[^\\s()\\[\\]{}<>\"'\u2018\u2019\u201c\u201d,;:!?]+")
# The characters that make a token read as a code whatever its case.
_CODE_MARKS = re.compile(r"[._\d]")
# A dotted World Bank code, indexed (DT.TDS.DEGG.CD) or absent
# (NY.GDP.MKTP.KD): a two-letter topic, then two or more segments of two to five capitals or
# digits. The pattern catches unknown dotted codes. A stored code, dotted or not (WEO's
# NGDPD), is found by lookup. No query of the eval corpus or the sentence panel has a token
# of this shape that is not a code; OECD agency ids (OECD.DCD.FSD), web hosts (www.oecd.org)
# and numbered targets (3.3.1) fall outside it.
_SERIES_CODE = re.compile(r"[A-Z]{2}(?:\.[A-Z0-9]{2,5}){2,}")


@dataclass(frozen=True, slots=True)
class SeriesCodeMembers:
    """Variables `dcids`, sorted, for upper-case `code` in dataset `provenance`.
    `CodeIndex.dataset_of` maps each provenance that files the code to its dataset.
    `unit` is the code's pinned unit (`CodeIndex.source_code_unit`), if any."""

    code: str
    provenance: str
    dcids: tuple[str, ...]
    unit: UnitPin | None = None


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


def not_held(code: str, *, cause: NotHeldCause, index: CodeIndex) -> SourceCodeRefusal:
    """The `source_code_not_held` refusal of `code` for `cause`, naming the datasets
    `SourceCodeRefusal.sources` describes (`CodeIndex.source_code_members`)."""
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
    """The statistical variables the publisher code `code` names under the one dataset with it that
    `scope` allows (every dataset when `scope` is `None`), or the refusal the module
    docstring describes. The holders are datasets (`CodeIndex.source_code_members`), so two
    members of one declared dataset with the code are one holder."""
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
    (`parts.pipeline_phases._within_source_code`). The election runs last, and for one code of a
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


def _bare(token: str) -> str:
    """`token` without the full stops prose ends a sentence with."""
    return token.rstrip(".")


def _reads_as_code(token: str, held: str) -> bool:
    """Whether `token` writes the stored code `held`: in any case when it has `.`, `_` or a
    digit, else only in capitals, so "lp" and "Lp" in running text name no code LP."""
    return token == held or (token.upper() == held and _CODE_MARKS.search(token) is not None)


def scan_source_codes(query: str, *, measures: Sequence[str], index: CodeIndex) -> list[str | None]:
    """The publisher code `query` writes for each of `measures`, parallel to them, `None` for a
    measure it writes none for.

    A query token identifies an indexed code when `_reads_as_code` matches it. Also
    recognise the shape of a dotted code (`_SERIES_CODE`, in any case) so `compile_part_code`
    can refuse an unknown one. The code qualifies the measure whose words
    have the token, else the only measure, else no measure. A measure keeps the first code the
    query writes for it."""
    codes: list[str | None] = [None] * len(measures)
    measure_tokens = [{_bare(t).upper() for t in _TOKEN.findall(m)} for m in measures]
    for match in _TOKEN.finditer(query):
        token = _bare(match.group())
        code = token.upper()
        if not token or not _reads_as_code(token, code):
            continue
        if not index.source_code_members(code) and not _SERIES_CODE.fullmatch(code):
            continue
        targets = [i for i, tokens in enumerate(measure_tokens) if code in tokens]
        if not targets and len(measures) == 1:
            targets = [0]
        for position in targets:
            if codes[position] is None:
                codes[position] = code
    return codes
