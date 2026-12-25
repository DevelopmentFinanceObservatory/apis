"""The word "headline" in a question's variable, read on what the answer counts.

"Headline ODA" is the OECD's name for one figure per year of a provider's total ODA: net flows
to 2017, grant equivalents from 2018 (`scope_conventions.OECD_HEADLINE`). The word is read where
the answer is that figure, and unread on any other measure of aid, so an answer on another basis
refuses on it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.scope.axes.basis import (
    HEADLINE_OPTION,
    counts_headline,
    measure_of,
    names_a_basis,
)
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    NETTING_BASIS_SLOT,
    OECD_HEADLINE,
)
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize

if TYPE_CHECKING:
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


def answers_headline(state: ResolveState) -> bool | None:
    """Whether the elected answer of `state` is the OECD's headline (`basis.counts_headline`).
    None where the question of it does not arise: a measure that is no basis of aid
    ("headline inflation"), a part the conventions read no basis of, and a candidate over
    years on both sides of 2018, whose scope is not decided yet."""
    shape, election = state.shape_draft, state.basis_election
    if election is None or not names_a_basis(shape.pop_type_dcid, shape.meas_prop_dcid):
        return None
    bound = {
        draft.property_dcid: draft.value_dcids
        for draft in state.bindings
        if draft.property_dcid is not None and draft.kind == "value"
    }
    netting = bound.get(NETTING_BASIS_SLOT) or [None]
    held = measure_of(shape.pop_type_dcid, shape.meas_prop_dcid, netting[0])
    if not counts_headline(election, held=held, bound=bound):
        return False
    return state.headline_per_year if election.convention.basis == "oecd_headline" else True


def loses_headline(state: ResolveState, decision: ScopeDecision) -> bool:
    """Whether `decision` serves on one basis for every year an answer whose question asks for
    the headline and which was read as the headline per year, as for a provider with no grant
    equivalents."""
    record = state.scope_selection.records.get("measure_basis")
    return (
        record is not None
        and record.active == HEADLINE_OPTION
        and not decision.composite
        and bool(headline_positions(tokenize(state.variable)))
    )
