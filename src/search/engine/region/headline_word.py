"""The word "headline" in a question's variable, read on what the answer counts.

"Headline ODA" is the OECD's name for one figure per year of a donor's total ODA
(`scope.axes.headline.is_headline`). Which figure an answer counts is settled only with its
scope, so on a measure of aid the coverage rule leaves the word to `unread_headline`, which both
producers of a definite answer read once the scope is decided, and record (`requirements.record_headline`). On any other measure ("headline
inflation") the word is an ordinary one, and the binder rates it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.scope.axes.basis import names_a_basis
from dfo_apis.search.scope.axes.headline import headline_providers, is_headline
from dfo_data_tools.indexes.code_index.model.scope_conventions import OECD_HEADLINE
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize
from search.engine.region.observations.party_totals import minted_party_totals

if TYPE_CHECKING:
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.models.terms.identity import BaseIdentity
    from search.engine.region.scope_decision import ScopeDecision
    from search.engine.region.state import ResolveState


def headline_positions(tokens: Sequence[Token]) -> tuple[int, ...]:
    """The positions in `tokens` of each word that names the headline, with the noun after
    it where it has one ("headline figure")."""
    words = [token.text.casefold() for token in tokens]
    return tuple(
        position
        for position, word in enumerate(words)
        if word == OECD_HEADLINE.word
        or (
            word in OECD_HEADLINE.nouns
            and position > 0
            and words[position - 1] == OECD_HEADLINE.word
        )
    )


def waits_for_the_scope(shape: ShapeDraft) -> bool:
    """Whether "headline" on an answer of `shape`, a measure of aid, is judged once the
    answer's scope is decided (`unread_headline`)."""
    return names_a_basis(shape.pop_type_dcid, shape.meas_prop_dcid)


def unread_headline(
    state: ResolveState, shape: ShapeDraft, identity: BaseIdentity, decision: ScopeDecision
) -> tuple[ResolvedQualifier, ...]:
    """The record of each "headline" in the question's variable that the answer of `shape`
    leaves unread (`requirements.record_headline`): the answer read for `identity`, stated as `decision`
    compiles it, is another figure of aid. Empty where it is the headline or the measure is
    none of aid. Scans coverage, so an async caller runs it in a thread."""
    tokens = tokenize(state.variable)
    positions = headline_positions(tokens)
    if not positions or not waits_for_the_scope(shape):
        return ()
    stated = identity if decision.scope is None else decision.scope.compiled.identity
    if is_headline(
        stated,
        facts=decision.facts,
        totals_left_out=minted_party_totals(identity) is not None,
    ):
        return ()
    return tuple(
        ResolvedQualifier(
            text=state.variable[token.start : token.end],
            named=[],
            slot=None,
            disposition="no_vocabulary",
            start=token.start,
            end=token.end,
            evidence="uncovered",
        )
        for position in positions
        if (token := tokens[position]).text.casefold() == OECD_HEADLINE.word
    )


def providers_with_the_headline(identity: BaseIdentity, decision: ScopeDecision) -> tuple[str, ...]:
    """The providers whose headline answers in place of the one `unread_headline` found unread
    (`scope.axes.headline.headline_providers`), judged on the same answer. Scans coverage, so
    an async caller runs it in a thread."""
    stated = identity if decision.scope is None else decision.scope.compiled.identity
    return headline_providers(
        stated,
        facts=decision.facts,
        totals_left_out=minted_party_totals(identity) is not None,
    )
