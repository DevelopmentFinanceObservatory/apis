"""The labels of the values a bind drafted, and which of them only the bind model read.

`draft_value_labels` names each drafted value, `value_names` lists every name the qualifier
matcher reads for a value, and `named_values` keeps the values the question names for one
shape. Any other value is the bind model's alone."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

from dfo_apis.search.families.values.measure_election import applies_value
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch, token_occurrences
from dfo_apis.search.render.phrases.labels import humanize_ref
from dfo_apis.search.resolve.readings.place_spans import (
    Spans,
    inside_places,
    place_spans,
    provider_texts,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize

if TYPE_CHECKING:
    from dfo_apis.search.resolve.grounding.state import ResolveState


async def draft_value_labels(state: ResolveState, values: Sequence[str]) -> dict[str, str]:
    """The label of each of `values`, drafted values: a menu shape's
    (`ShapeDraft.value_labels`), else the code index's, else the graph's
    (`ResolveState.label_dcids`), read under the fail-open budget (`fail_open_reads`). When
    the graph's read is lost, the values it was to label are named by their dcid's tail in
    words (`humanize_ref`) and the lost read is noted."""
    index = get_index()
    labels: dict[str, str] = {}
    for shape in state.capped_shapes:
        labels.update((shape.value_labels or {}).items())
    for value in values:
        if value not in labels and (row := index.code_by_dcid(value)) is not None:
            labels[value] = row.label
    unlabelled = list(dict.fromkeys(value for value in values if value not in labels))
    if unlabelled:
        read = [humanize_ref(value, None) for value in unlabelled]
        with fail_open_reads(
            "drafted value labels",
            budget_s=settings().fail_open_read_budget_s,
            about={"unlabelled": unlabelled},
        ):
            read = await asyncio.to_thread(state.label_dcids, unlabelled)
        labels.update(zip(unlabelled, read, strict=True))
    return labels


def held_value_labels(state: ResolveState, values: Sequence[str]) -> dict[str, str]:
    """The label each of `values` has with no read: a menu shape's
    (`ShapeDraft.value_labels`), else the code index's, else the label a stray requirement
    names it by (`ResolveState.stray_requirements`, read when the bind drafted it). A value
    none names is left out."""
    named = {
        ref.ref: ref.label
        for requirement in state.stray_requirements
        for ref in requirement.term.named
        if ref.label is not None
    }
    return {**named, **_menu_labels(state, values)}


def _menu_labels(state: ResolveState, values: Sequence[str]) -> dict[str, str]:
    """The label of each of `values` a menu shape (`ShapeDraft.value_labels`) or the code
    index contains."""
    index = get_index()
    labels: dict[str, str] = {}
    for shape in state.capped_shapes:
        labels.update((shape.value_labels or {}).items())
    for value in values:
        if value not in labels and (row := index.code_by_dcid(value)) is not None:
            labels[value] = row.label
    return labels


class SettledMatches(Protocol):
    """What one shape's settling records of the question's codes: the query's qualifier
    matches the shape admits, and the codes the bind model chose from a phrase's candidate
    menu (`phase_rank_bind._menu_choices`). The elected shape's are on the part's state
    (`ResolveState`), an alternate's on its settled reply."""

    @property
    def admitted_qualifiers(self) -> Sequence[QualifierMatch]: ...

    @property
    def menu_choices(self) -> Sequence[QualifierMatch]: ...


def named_values(
    state: ResolveState,
    prop: str,
    values: Sequence[str],
    labels: Mapping[str, str],
    *,
    settled: SettledMatches,
) -> tuple[str, ...]:
    """The `values` on `prop` the question names for one shape, in order: a value a match on
    `prop` covers (`measure_election.applies_value`), among the qualifier matches the shape's
    separate settling (`settled`) admits and its menu choices, or a value one of whose names
    (`value_names`, under its label in `labels`) is a run of the question's texts
    (`_worded_values`). A menu choice names its code although no label of the code is a run
    of the words, since the phrase it reads chose it.

    This is the one test of a named value, used for an alternate's drafted value absent from its shape (`phase_place_materialise._named_unheld`), a stray value
    (`phase_rank_bind._stray_requirements`), a value an unbinding drops
    (`unrealisable.unbind_unrealisable`) and a drafted value a candidate leaves unmet
    (`candidate_collapse._record_unheld_values`). A named value refuses or drops. Any other
    is the bind model's alone and departs or opens its slot."""
    matches = (*settled.admitted_qualifiers, *settled.menu_choices)
    covered = {
        value
        for value in values
        if any(
            match.code_system == prop and applies_value(match.code_dcid, value) for match in matches
        )
    }
    worded = set(_worded_values(state, prop, [v for v in values if v not in covered], labels))
    return tuple(value for value in values if value in covered or value in worded)


def _worded_values(
    state: ResolveState, prop: str, values: Sequence[str], labels: Mapping[str, str]
) -> tuple[str, ...]:
    """The `values` on `prop` one of whose names (`value_names`) is a run of the variable, a
    dropped qualifier phrase or the single-variable query, each read separately. A name of
    the query naming only some of the words of a place the part names, or all of the words
    of a provider it names, is the place's word (`place_spans`), in a variable or dropped
    phrase that is the query's text as well."""
    query_text = state.query_text
    texts = [
        state.variable,
        *state.dropped_qualifier_phrases,
        *([query_text] if query_text else []),
    ]
    query_spans = (
        place_spans(query_text, places, providers=provider_texts(state))
        if query_text and (places := state.entity_texts)
        else ()
    )
    sources: list[tuple[tuple[Token, ...], Spans]] = [
        (tokenize(text), query_spans if text == query_text else ()) for text in dict.fromkeys(texts)
    ]
    return tuple(
        value
        for value in values
        if any(
            not inside_places(start, end, places)
            for tokens, places in sources
            for name in value_names(prop, value, labels.get(value))
            for start, end in token_occurrences(tokens, name)
        )
    )


def value_names(prop: str, value: str, label: str | None) -> tuple[str, ...]:
    """Every name the qualifier matcher reads for `value` on `prop`, and its graph `label`:
    the code index's label and synonyms of the code, and the label and synonyms of each
    matchable measure value on `prop` that spells its reading, aliases included."""
    code = get_index().code_by_dcid(value)
    measure_index = get_measure_index()
    reading = measure_index.reading_set(value)
    return (
        *(() if label is None else (label,)),
        *(() if code is None else (code.label, *code.synonyms)),
        *(
            text
            for row in measure_index.values
            if row.axis == prop and row.matchable and row.dcid in reading
            for text in (row.label, *row.synonyms)
        ),
    )
