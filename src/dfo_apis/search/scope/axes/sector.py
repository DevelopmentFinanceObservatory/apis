"""The sector axis: how a part's CRS purpose codes were chosen, and the codes it could bind instead.

A concept the text names binds its declared grouping ("health" is CRS 120 and 130). `sector_rule`
reads the base identity alone, so a described dataset offers what the parsed door offered.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.scope import (
    Entry,
    Option,
    OptionAvailability,
    SlotBinding,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingSet,
    IdentityBindingValue,
    legacy_read_identity,
)
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.scope.composite import table_document
from dfo_apis.search.scope.state import AxisRecord, ScopeState
from dfo_apis.search.scope.tables import AxisTable, ScopeFacts, allowed_values
from dfo_apis.search.scope.vocabulary import ends_in_number, sector_option_id
from dfo_apis.stores.specs.runtime import member_query
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    OPTION_LABELS,
    SECTOR_GROUPINGS,
    SectorGrouping,
    grouping_of,
)
from dfo_data_tools.indexes.code_index.views.members import query_family

if TYPE_CHECKING:
    from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch

SECTOR_PROPERTIES: frozenset[str] = frozenset(g.code_system for g in SECTOR_GROUPINGS)
GROUPING_RULE = "sector_grouping"
CODE_RULE = "sector_code"
_AVAILABLE = OptionAvailability(status="available")
_NOT_COVERED = OptionAvailability(status="unavailable", code="option_not_covered")


def concept_grouping(code_system: str, phrase: str) -> SectorGrouping | None:
    """The grouping `phrase` is a declared word of, else None."""
    folded = phrase.casefold()
    return next(
        (g for g in SECTOR_GROUPINGS if g.code_system == code_system and folded in g.words),
        None,
    )


def grouping_options(grouping: SectorGrouping) -> dict[str, tuple[str, ...]]:
    return {
        sector_option_id(grouping.codes): grouping.codes,
        **{sector_option_id((code,)): (code,) for code in grouping.codes},
    }


@dataclass(frozen=True, kw_only=True)
class SectorReading:
    """`grouped` says a concept bound the codes through its grouping."""

    codes: tuple[str, ...]
    grouped: bool
    record: AxisRecord


def read_sector(
    *,
    codes: Sequence[str],
    matches: Sequence[QualifierMatch],
    variable: str,
    scope: ScopeState,
) -> SectorReading:
    """A concept named alone takes the first applicable entry, else the grouping. Beside other codes
    it binds the whole grouping.
    """
    named = {
        match.code_dcid: grouping
        for match in matches
        if match.code_dcid in codes
        and (grouping := concept_grouping(match.code_system, match.phrase)) is not None
    }
    if not named:
        entry = Entry(
            axis="sector",
            option_id=sector_option_id(codes),
            provenance="explicit",
            origin=scope.origin_of(_words(matches, variable)),
        )
        return SectorReading(
            codes=tuple(codes),
            grouped=False,
            record=AxisRecord(
                axis="sector",
                rule=CODE_RULE,
                active=entry.option_id,
                provenance="explicit",
                entry=entry,
            ),
        )
    groupings = tuple(dict.fromkeys(named.values()))
    concept = groupings[0].concept if len(groupings) == 1 else None
    if len(groupings) == 1 and set(codes) == named.keys():
        (grouping,) = groupings
        options = grouping_options(grouping)
        entry = next(
            (
                entry
                for entry in scope.entries_on("sector", concept=grouping.concept)
                if _applies(entry, options, named=codes)
            ),
            None,
        )
        if entry is not None:
            return SectorReading(
                codes=options[entry.option_id],
                grouped=True,
                record=AxisRecord(
                    axis="sector",
                    rule=GROUPING_RULE,
                    active=entry.option_id,
                    provenance=entry.provenance,
                    entry=entry,
                    concept=concept,
                ),
            )
    bound = tuple(
        sorted({code for code in codes if code not in named}.union(*(g.codes for g in groupings)))
    )
    return SectorReading(
        codes=bound,
        grouped=True,
        record=AxisRecord(
            axis="sector",
            rule=GROUPING_RULE,
            active=sector_option_id(bound),
            provenance="default",
            concept=concept,
        ),
    )


def _applies(entry: Entry, options: dict[str, tuple[str, ...]], *, named: Sequence[str]) -> bool:
    """A code entry applies only when the part's words named each of its codes, so words about
    something else never narrow the grouping.
    """
    codes = options.get(entry.option_id)
    if codes is None:
        return False
    return entry.concept is not None or set(codes) <= set(named)


def _words(matches: Sequence[QualifierMatch], variable: str) -> str:
    starts = [m.start for m in matches]
    ends = [m.end for m in matches]
    if matches and all(s is not None for s in starts) and all(e is not None for e in ends):
        start = min(s for s in starts if s is not None)
        end = max(e for e in ends if e is not None)
        return variable[start:end]
    return matches[0].matched_text if matches else variable


def sector_rule(
    base: BaseIdentity, record: AxisRecord | None, facts: ScopeFacts
) -> AxisTable | None:
    """The sector table of `base`, or None. Read from `base` alone, so a resubmit offers what its
    search offered.
    """
    bound = _sector_binding(base)
    if bound is None or not all(map(ends_in_number, bound[1])):
        return None
    prop, codes = bound
    held = sector_option_id(codes)
    grouping = _grouping_holding(prop, codes)
    options = grouping_options(grouping) if grouping is not None else {held: codes}
    covered = _covered_values(base, prop, facts)
    table_options = tuple(
        Option(
            option_id=option_id,
            label=_label(option_codes, grouping, facts.index),
            binding=SlotBinding(
                slot=prop,
                state="value" if len(option_codes) == 1 else "set",
                refs=sorted(option_codes),
            ),
            availability=_AVAILABLE
            if option_id == held or _serves(option_codes, covered, facts.index)
            else _NOT_COVERED,
        )
        for option_id, option_codes in options.items()
    )
    return AxisTable(
        axis="sector",
        options=table_options,
        preference=(held, *(option_id for option_id in options if option_id != held)),
        held=held,
        rules={held: GROUPING_RULE if grouping is not None else CODE_RULE},
        concept=grouping.concept if grouping is not None else None,
    )


def sector_concept(base: BaseIdentity, index: CodeIndex) -> str | None:
    """The concept or code labels `base` binds, with no code numbers; None without a label."""
    bound = _sector_binding(base)
    if bound is None:
        return None
    prop, codes = bound
    grouping = grouping_of(prop, codes)
    if grouping is not None:
        return grouping.concept
    rows = [index.code_by_dcid(code) for code in codes]
    if any(row is None for row in rows):
        return None
    return join_labels([row.label for row in rows if row is not None])


def _sector_binding(base: BaseIdentity) -> tuple[str, tuple[str, ...]] | None:
    for slot in legacy_read_identity(base).slots:
        if slot.property not in SECTOR_PROPERTIES:
            continue
        if isinstance(slot.binding, IdentityBindingValue):
            return slot.property, (slot.binding.ref,)
        if isinstance(slot.binding, IdentityBindingSet):
            return slot.property, tuple(sorted(slot.binding.refs))
    return None


def _grouping_holding(prop: str, codes: tuple[str, ...]) -> SectorGrouping | None:
    for grouping in SECTOR_GROUPINGS:
        if grouping.code_system != prop:
            continue
        if set(codes) == set(grouping.codes) or (len(codes) == 1 and codes[0] in grouping.codes):
            return grouping
    return None


def _covered_values(base: BaseIdentity, prop: str, facts: ScopeFacts) -> frozenset[str]:
    document = table_document(base, facts.index)
    if document is None:
        return frozenset()
    query = member_query(document).family_query(facts.index)
    family = query_family(facts.index, query)
    if family is None:
        return frozenset()
    others = allowed_values(query.slots, skip=prop)
    properties = tuple(sorted({*others, prop}))
    at = properties.index(prop)
    return frozenset(
        value
        for values in facts.family_values(family, properties).covered
        if (value := values[at]) is not None
        and all(values[i] in others[p] for i, p in enumerate(properties) if p != prop)
    )


def _serves(codes: Sequence[str], covered: frozenset[str], index: CodeIndex) -> bool:
    return any(not covered.isdisjoint(index.expansion(code)) for code in codes)


def _label(codes: Sequence[str], grouping: SectorGrouping | None, index: CodeIndex) -> str:
    if grouping is not None and tuple(codes) == grouping.codes:
        return grouping.label
    template = OPTION_LABELS.sector_code if grouping is None else OPTION_LABELS.sector_code_alone
    return " + ".join(
        template.format(label=row.label, code=row.code)
        if (row := index.code_by_dcid(code))
        else code
        for code in sorted(codes)
    )
