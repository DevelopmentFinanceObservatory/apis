"""Judge the phrases a part's answer may leave unapplied, on either door.

A part's measure can hold a word that narrows it (`narrowing_words`), and a phrase the
read dropped can name a request the answer could apply (`dropped_phrase_fact`). The answer
applies a narrowing word when every Spec it answers with binds a value or a party the word
names (`binds_value_named`). The raw-text door (`raw_text._ExtractionPrep.onto`) and the
parsed door (`parsed.PartsInterpretation.interpreted`) judge them alike.
"""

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

# Words that narrow a measure to what one kind of provider gives or to one kind of terms.
# Judge each word only for the part whose variable contains it (`narrowing_words`).
NARROWING_WORDS: tuple[str, ...] = ("bilateral", "multilateral", "concessional")


def narrowing_words(variable: str) -> tuple[str, ...]:
    """The narrowing words (`NARROWING_WORDS`) that appear as whole words in `variable`
    (`phase_rank_bind.holds_words`): "bilateral" in "bilateral aid", "multilateral" in
    "imputed multilateral aid", and none in "non-concessional flows"."""
    return tuple(word for word in NARROWING_WORDS if holds_words(variable, word))


def binds_value_named(phrase: str, spec: Spec) -> bool:
    """Whether `spec` binds a value `phrase` names (`phase_rank_bind.names_value`):
    "bilateral" names DAC1 "bilateral ODA" and IDS creditor type "Bilateral", and no name
    of DAC2a "official development assistance". "concessional" names no "official
    non-concessional flow"."""
    return any(
        names_value(phrase, prop=slot.key.property.ref, value=ref.ref, label=ref.label)
        for slot in spec.resolved.trace.slot_filters
        if slot.key.property is not None
        for ref in slot.refs
    ) or _binds_party_named(phrase, spec)


def _binds_party_named(phrase: str, spec: Spec) -> bool:
    """Whether `spec` binds, on its axis, a party a dataset declares `phrase` names
    (`DatasetDeclaration.party_words`): "multilateral" names `DACMultilaterals` as the
    provider of a DAC2a amount."""
    entities = spec.definition.identity.entities
    return any(
        declared.party in (entities.get(declared.axis) or ())
        for dataset in get_index().datasets.values()
        for declared in dataset.party_words
        if declared.word == phrase.casefold()
    )


def dropped_phrase_fact(phrase: str) -> DepartureFact | None:
    """The departure of a phrase extraction dropped as naming no code and binding as no unit
    request (`split_unit_phrases`): a price basis the binder refuses ("constant 2022
    dollars" beside a second currency), which the unit token clears; else a request
    the answer could apply (`departures.names_request`: "fragile states"), which no one
    slot clears. Operation wording ("Trend in", "compare the") writes none, and its
    `query_qualifier_dropped` warning alone discloses it."""
    if names_price_basis(phrase):
        return price_basis_not_applied(asked=phrase, shown=None)
    return measure_not_applied(asked=phrase, property_dcid=None) if names_request(phrase) else None
