"""The word "headline" in a question's variable, read on what the answer counts.

On a measure of aid it is the OECD's name for one figure per year of a donor's total ODA, judged
only once the scope is decided (`unread_headline`). On any other measure the binder rates it as an
ordinary word.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.scope.axes.basis import names_a_basis
from dfo_apis.search.scope.axes.headline import headline_providers, is_headline
from dfo_apis.search.scope.axes.provider import counts_as_donor
from dfo_data_tools.indexes.code_index.model.scope_conventions import OECD_HEADLINE
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize
from search.engine.region.observations.party_totals import minted_party_totals

if TYPE_CHECKING:
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.models.terms.identity import BaseIdentity
    from search.engine.region.scope_decision import ScopeDecision
    from search.engine.region.state import ResolveState


def headline_positions(tokens: Sequence[Token]) -> tuple[int, ...]:
    """Positions of each word naming the headline, with the noun after it ("headline figure")."""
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
    return names_a_basis(shape.pop_type_dcid, shape.meas_prop_dcid)


def unread_headline(
    state: ResolveState, shape: ShapeDraft, identity: BaseIdentity, decision: ScopeDecision
) -> tuple[ResolvedQualifier, ...]:
    """Record each "headline" the answer of `shape` leaves unread, being another figure of aid.

    A multilateral without data does not make it another figure and has a separate departure, unless
    the question needs every party it names. Scans coverage, so an async caller runs it in a thread.
    """
    tokens = tokenize(state.variable)
    positions = headline_positions(tokens)
    if not positions or not waits_for_the_scope(shape):
        return ()
    stated = _stated(identity, decision)
    if is_headline(
        stated,
        facts=decision.facts,
        totals_left_out=minted_party_totals(identity) is not None,
        skips_empty_parties=not _needs_every_party(state, stated, decision),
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


def stated_headline_phrases(
    state: ResolveState, shape: ShapeDraft, identity: BaseIdentity, decision: ScopeDecision
) -> frozenset[str]:
    """The normalised phrases that say only "headline" where the answer shows that figure.

    No warning then says the word is left out. Scans coverage, so an async caller runs it in a
    thread.
    """
    phrases = frozenset(
        normalize(phrase)
        for phrase in state.dropped_qualifier_phrases
        if (tokens := tokenize(phrase)) and len(headline_positions(tokens)) == len(tokens)
    )
    if not phrases or not waits_for_the_scope(shape):
        return frozenset()
    shown = is_headline(
        _stated(identity, decision),
        facts=decision.facts,
        totals_left_out=minted_party_totals(identity) is not None,
        skips_empty_parties=True,
    )
    return phrases if shown else frozenset()


def providers_with_the_headline(identity: BaseIdentity, decision: ScopeDecision) -> tuple[str, ...]:
    """The providers whose headline answers in place of the unread one.

    Scans coverage, so an async caller runs it in a thread.
    """
    return headline_providers(
        _stated(identity, decision),
        facts=decision.facts,
        totals_left_out=minted_party_totals(identity) is not None,
    )


def _needs_every_party(state: ResolveState, stated: BaseIdentity, decision: ScopeDecision) -> bool:
    """Whether a missing party changes the answer's meaning (a share, total, average or short
    ranking).
    """
    donors = [
        party
        for party in stated.entities.get("origin") or ()
        if counts_as_donor(party, decision.facts.index)
    ]
    return any(
        operation.verb == "share_of"
        or (operation.verb == "aggregate" and operation.over != "year")
        or (operation.verb == "rank" and operation.over != "year" and len(donors) < 2)
        for operation in state.operations
    )


def _stated(identity: BaseIdentity, decision: ScopeDecision) -> BaseIdentity:
    return identity if decision.scope is None else decision.scope.compiled.identity
