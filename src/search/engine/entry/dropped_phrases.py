"""Judge, on either door, the phrases a part's answer may leave unapplied."""

from __future__ import annotations

from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.reading.words.unit_text import names_price_basis
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.units.departures import (
    measure_not_applied,
    names_request,
    price_basis_not_applied,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.region.phase_rank_bind import holds_words, names_value

# Words that narrow a measure to one kind of provider or terms.
NARROWING_WORDS: tuple[str, ...] = ("bilateral", "multilateral", "concessional")


def narrowing_words(variable: str) -> tuple[str, ...]:
    """Whole words only, so "non-concessional flows" has none."""
    return tuple(word for word in NARROWING_WORDS if holds_words(variable, word))


def binds_value_named(phrase: str, spec: Spec) -> bool:
    return any(
        names_value(phrase, prop=slot.key.property.ref, value=ref.ref, label=ref.label)
        for slot in spec.resolved.trace.slot_filters
        if slot.key.property is not None
        for ref in slot.refs
    ) or _binds_party_named(phrase, spec)


def _binds_party_named(phrase: str, spec: Spec) -> bool:
    entities = spec.definition.identity.entities
    return any(
        declared.party in (entities.get(declared.axis) or ())
        for dataset in get_index().datasets.values()
        for declared in dataset.party_words
        if declared.word == phrase.casefold()
    )


def dropped_phrase_fact(phrase: str) -> DepartureFact | None:
    """The departure of a phrase extraction dropped: a refused price basis, which the unit token
    clears, else a request the answer could apply, which no one slot clears. Operation wording
    has none.
    """
    if names_price_basis(phrase):
        return price_basis_not_applied(asked=phrase, shown=None)
    return measure_not_applied(asked=phrase, property_dcid=None) if names_request(phrase) else None
