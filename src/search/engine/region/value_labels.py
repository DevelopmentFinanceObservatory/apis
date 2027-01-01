"""Label the values a bind drafted and tell which the question names from those only the bind model
read.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

from dfo_apis.search.families.values.measure_election import applies_value
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch, token_occurrences
from dfo_apis.search.render.phrases.labels import humanize_ref
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize
from search.engine.region.place_spans import Spans, inside_places, place_spans, provider_texts

if TYPE_CHECKING:
    from search.engine.region.state import ResolveState


async def draft_value_labels(state: ResolveState, values: Sequence[str]) -> dict[str, str]:
    """A lost graph read names values by their dcid's tail in words and is noted."""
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
    """Labels available with no read. A value none names is left out."""
    named = {
        ref.ref: ref.label
        for requirement in state.stray_requirements
        for ref in requirement.term.named
        if ref.label is not None
    }
    return {**named, **_menu_labels(state, values)}


def _menu_labels(state: ResolveState, values: Sequence[str]) -> dict[str, str]:
    index = get_index()
    labels: dict[str, str] = {}
    for shape in state.capped_shapes:
        labels.update((shape.value_labels or {}).items())
    for value in values:
        if value not in labels and (row := index.code_by_dcid(value)) is not None:
            labels[value] = row.label
    return labels


class SettledMatches(Protocol):
    """What one shape's settling records of the question's codes."""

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
    """The `values` on `prop` that the question names for one shape.

    The one test of a named value: a named one refuses or drops, any other is the bind model's
    alone. A menu choice names its code even where no label of it is in the words, since the phrase
    chose it.
    """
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
    """A query word that is part of a place name is the place's, even in a variable or phrase that
    is the whole query.
    """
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
