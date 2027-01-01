from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.models.outcomes import (
    NoDataDenominator,
)
from dfo_apis.search.models.parts.departure import (
    Departure,
)
from dfo_apis.search.models.spec.spec import (
    NearestRealSpec,
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    SentenceToken,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
    NoDataGate,
    NoDataReason,
    PartyClass,
)
from dfo_apis.search.render.heading import Heading, heading_for, sibling_how_properties
from dfo_apis.search.render.parts.departures import departure_tokens
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.render.phrases.what import lower_first_word
from dfo_apis.search.render.tokens import SENTENCE_ENDS, heading_tokens, possessive_suffix
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.types import NationalCurrency
from dfo_data_tools.indexes.code_index.tokens import words_of
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.materialise.facets.candidates import nominal_currency
from dfo_data_tools.platform.vocabulary.declared_roles import axis_noun
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from dfo_data_tools.platform.vocabulary.whole_sets import whole_set

if TYPE_CHECKING:
    from dfo_apis.search.binding.source_code import SourceCodeRefusal

_NAME_A_DIRECTION = 'Put "from" or "to" before a name.'

_NAME_A_SOURCE = "Try a publisher or dataset name, or leave the source out."

_ASK_IN_WORDS = "Ask for the indicator in words."

# Covers a sector or a purpose within one.
_PURPOSE_CODE_PREFIX = "CRSPurposeCode"

# A no_observations verdict covers only the indicators the search read. A phrase naming only the
# indicator says "matching", since those may have data for other years or places.
_IN_THE_INDICATORS_CHECKED = "in the indicators checked"

_SOURCE_CODE_REASONS = frozenset(
    {"source_code_not_held", "source_code_ambiguous", "source_code_shares_variable"}
)


@dataclass(frozen=True, slots=True)
class ScopeSources:
    """The sources a part's no-data outcome was read under, by label: included, else excluded."""

    polarity: Literal["include", "exclude"]
    labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OtherPartyRatio:
    """What there is data for when a ratio is asked over one party's total where every reading
    divides by the total of the party on the other flow axis, `base_axis`. The three flags say
    what has figures for the named party in the years asked.
    """

    base_axis: RoleAxis
    per: str
    base_label: str | None
    ratio_held: bool
    total_held: bool
    named_as_base_held: bool = False


@dataclass(frozen=True, slots=True)
class UnfilteredRatio:
    """What there is data for when a ratio is asked over a filter that no such ratio has."""

    measures: tuple[str, ...]
    per: str
    dimensions: tuple[str, ...]
    phrases: tuple[str, ...]
    total_held: bool


# Unknown codes use GENERIC_NO_DATA.
NO_DATA_PHRASES: dict[str, str] = {
    "no_observations": f"No matching data for this query {_IN_THE_INDICATORS_CHECKED}.",
    "source_not_resolved": (
        f"Could not match the data source named in this query. {_NAME_A_SOURCE}"
    ),
    "source_ambiguous": (
        "A data source named in this query matches more than one source. Name one of them."
    ),
    "source_code_not_held": (
        f"No source this search reads holds the series code in this query. {_ASK_IN_WORDS}"
    ),
    "source_code_ambiguous": (
        "The series code in this query is held by more than one source. Name one of them."
    ),
    "source_code_shares_variable": (
        "The series code in this query shares its variable with other codes of its source, "
        f"so this search cannot serve it alone. {_ASK_IN_WORDS}"
    ),
    "entity_not_resolved": "Could not use the place named in this query. Try a different place name.",
    "entity_ambiguous": (
        "A name in this query matches more than one place or organisation. "
        "Add a detail that tells them apart, such as a country or a full name."
    ),
    "entity_role_not_admitted": (
        "An entity named in this query is not the kind of entity this query's data is reported for."
    ),
    "entity_set_too_large": (
        "This query names more places, counting the members of any group or region it names, "
        "than this deployment reads in one request. Try naming fewer places or a narrower group."
    ),
    "variable_not_resolved": (
        "Could not tell which indicator this query asks for. "
        "Try adding an indicator such as population or GDP."
    ),
    "role_not_resolved": (
        f"Could not tell who is giving and who is receiving in this query. {_NAME_A_DIRECTION}"
    ),
    "no_matching_slice": "The combination this query asks for was never published as a series.",
    "binding_mismatch": "No published series carries every condition this query asks for.",
    "denominator_not_available": "No series for this query is in the form it asks for.",
    "unit_not_resolved": "Could not read the requested unit in this query.",
    "facet_not_available": (
        "Data exists for this query, but none from the requested source, method, or unit."
    ),
    "role_incompatible": (
        "The matched series is not published as a flow to or from any place named in this query."
    ),
    "role_signature_incompatible": (
        "The matching series disagree about which place gives and which receives, so no "
        "single answer fits this query."
    ),
    "qualifier_not_bound": (
        "A category or condition named in this query could not be applied to the matching series."
    ),
    "timed_out": (
        "Search reached its time limit before answering this part. "
        "Try again, or ask a narrower question."
    ),
}
GENERIC_NO_DATA = "No data is available for this query."


def _source_unanswered_phrase(variable_term: str | None) -> str:
    search = f'The search for "{variable_term}"' if variable_term else "The search"
    return f"{search} did not finish. Ask the same question again."


_VARIABLE_TERM_PHRASES: dict[str, str] = {
    "variable_not_resolved": (
        'Could not match "{t}" to a supported indicator. Try a different wording or a related '
        "indicator."
    ),
    "denominator_not_available": 'No series for "{t}" is in the form it asks for.',
    "no_matching_slice": (
        'No published series for "{t}" matches the combination this query asks for.'
    ),
    "binding_mismatch": (
        'No published series for "{t}" carries every condition this query asks for.'
    ),
    "role_incompatible": ('No data for "{t}" as a flow to or from any place named in this query.'),
}


# The envelope slot already names the variable, so these forms do not repeat it.
_COMPOSED_VARIABLE_TERM_PHRASES: dict[str, tuple[str, str]] = {
    "variable_not_resolved": (
        "No match for ",
        ". Try a different wording or a related indicator.",
    ),
    "denominator_not_available": ("No series for ", " is in the form it asks for."),
    "no_matching_slice": (
        "No published series for ",
        " matches the combination this query asks for.",
    ),
    "binding_mismatch": (
        "No published series for ",
        " carries every condition this query asks for.",
    ),
    "role_incompatible": (
        "No data for ",
        " as a flow to or from any place named in this query.",
    ),
}


def composed_variable_outcome(reason: NoDataReason) -> tuple[str, str] | None:
    return _COMPOSED_VARIABLE_TERM_PHRASES.get(reason)


_MAX_NAMED_CONCEPTS = 3


def _no_observations_concept(
    elected_stat_vars: list[GraphRef] | None, *, variable_term: str | None
) -> str | None:
    """What a no_observations outcome names: elected graph names, else the request's words in
    quotes, or None. A `StatVar` whose label is its dcid is left unnamed.
    """
    quoted = f'"{variable_term}"' if variable_term else None
    if not elected_stat_vars or any(
        not ref.label or ref.label == ref.ref for ref in elected_stat_vars
    ):
        return quoted
    labels = [lower_first_word(ref.label) for ref in elected_stat_vars]
    if len(labels) <= _MAX_NAMED_CONCEPTS:
        return join_labels(labels)
    if quoted:
        return quoted
    remaining = len(labels) - _MAX_NAMED_CONCEPTS
    return join_labels([*labels[:_MAX_NAMED_CONCEPTS], f"{remaining:,} more"])


@dataclass(frozen=True)
class UnlistedPopulation:
    """A population requested member by member on a side no source lists exactly alongside the
    others, which refuses `entity_role_not_admitted`.

    `left_out` is the classes every source reports there that the population leaves out, and is
    never empty unless a flag is set. `listed_alone`: some source lists it, but none also lists the
    others. `unmarked`: the data lists places without marking which are the population's.
    """

    axis: RoleAxis
    left_out: tuple[PartyClass, ...]
    listed_alone: bool = False
    unmarked: bool = False

    def __post_init__(self) -> None:
        if [bool(self.left_out), self.listed_alone, self.unmarked].count(True) != 1:
            raise ValueError(
                "UnlistedPopulation names the classes it leaves out, lists alone or is unmarked: "
                f"left_out={self.left_out!r}, listed_alone={self.listed_alone}, "
                f"unmarked={self.unmarked}"
            )


_LEFT_OUT_WORDS: Mapping[PartyClass, str] = {
    "official": "official {noun}s",
    "private": "private {noun}s",
    "residual": "residual {noun} entries",
}


def _unlisted_phrase(
    terms: Sequence[str], unlisted: Mapping[str, UnlistedPopulation], variable_term: str | None
) -> str:
    """An unmarked population says only that the data found does not mark it, since other data may."""
    data = f'the "{variable_term}" data' if variable_term else "the data"
    if all(unlisted[term].unmarked for term in terms):
        found = f'The "{variable_term}" data found' if variable_term else "The data found"
        return f"{found} does not mark which places are {join_labels(list(terms))}."
    if any(unlisted[term].listed_alone for term in terms):
        joined = join_labels([f'"{term}"' for term in terms])
        return (
            f"No source of {data} can list {joined} member by member together, though each "
            "can be listed alone. Search for them separately, or ask for their totals."
        )
    sentences = []
    for term in terms:
        population = unlisted[term]
        noun = "donor" if population.axis == "origin" else "recipient"
        classes = [_LEFT_OUT_WORDS[cls].format(noun=noun) for cls in population.left_out]
        sentences.append(
            f'"{term}" cannot be listed {noun} by {noun}: every source of {data} also holds '
            f'{join_labels(classes)}, which "{term}" leaves out. Ask for its total, or name '
            f"the {noun}s to list."
        )
    return " ".join(sentences)


def no_data_phrase(
    reason: NoDataReason,
    *,
    variable_term: str | None = None,
    entity_terms: list[str] | None = None,
    unlisted: Mapping[str, UnlistedPopulation] | None = None,
    entity_groups: Sequence[Sequence[str]] | None = None,
    role_axis: EntityRoleKey | None = None,
    ambiguous_candidates: list[str] | None = None,
    ambiguous_roles: Sequence[RoleAxis | None] | None = None,
    elected_stat_vars: list[GraphRef] | None = None,
    qualifier_terms: list[ResolvedQualifier] | None = None,
    without_headline: Sequence[str] = (),
    source_terms: list[str] | None = None,
    scope: ScopeSources | None = None,
    source_code_refusal: SourceCodeRefusal | None = None,
    members_in_words: bool = False,
    source_unanswered: bool = False,
) -> str:
    """Map a reason to its phrase, using query terms where supported. Unknown reasons use the
    generic phrase.

    `variable_term` and `entity_terms` are extracted text, possibly normalised or translated.
    `ambiguous_roles` is parallel to `entity_terms`, and `entity_groups` groups `role_not_resolved`
    terms by the place each names. `members_in_words` is whether the asker typed the question.
    `elected_stat_vars` is used only for no_observations. Embedded double quotes pass through.
    """
    if variable_term is not None:
        variable_term = variable_term.strip() or None
    if reason == "timed_out" and source_unanswered:
        return _source_unanswered_phrase(variable_term)
    if reason in ("source_not_resolved", "source_ambiguous"):
        return _source_phrase(reason, source_terms, ambiguous_candidates)
    if reason in _SOURCE_CODE_REASONS:
        return _source_code_phrase(reason, source_code_refusal)
    if reason == "no_observations":
        concept = _no_observations_concept(elected_stat_vars, variable_term=variable_term)
        axis = axis_noun(role_axis) if role_axis is not None else None
        if axis and concept:
            return f"No {axis} has matching data for {concept} {_IN_THE_INDICATORS_CHECKED}."
        if axis:
            return f"No {axis} has matching data for this query {_IN_THE_INDICATORS_CHECKED}."
        if concept:
            return f"No matching data for {concept} {_IN_THE_INDICATORS_CHECKED}."
        return NO_DATA_PHRASES["no_observations"]
    if reason == "qualifier_not_bound" and without_headline:
        return (
            "Only donor countries and the EU Institutions have a headline figure. "
            f"There is none for {join_labels(list(without_headline))}."
        )
    if reason == "qualifier_not_bound" and qualifier_terms:
        unbound = [q for q in qualifier_terms if q.disposition == "unbound"]
        if unbound:
            joined = join_labels([f'"{q.text}"' for q in unbound])
            verb = "name" if len(unbound) != 1 else "names"
            noun = "categories" if len(unbound) != 1 else "a category"
            verdict = f"{joined} {verb} {noun} the search could not apply to this query."
            closest = _closest_sectors_sentence(unbound)
            return " ".join([verdict, *closest, *_held_by_sentences(unbound)])
        no_vocabulary = [q.text for q in qualifier_terms if q.disposition == "no_vocabulary"]
        if no_vocabulary:
            joined = join_labels([f'"{t}"' for t in no_vocabulary])
            verb = "are" if len(no_vocabulary) != 1 else "is"
            pronoun = "them" if len(no_vocabulary) != 1 else "it"
            return (
                f"{joined} {verb} not a distinction this data records. "
                f"Try the question without {pronoun}."
            )
    if reason == "qualifier_not_bound" and scope is not None:
        return _scope_verdict(scope)
    if variable_term and reason in _VARIABLE_TERM_PHRASES:
        return _VARIABLE_TERM_PHRASES[reason].format(t=variable_term)
    if reason == "entity_ambiguous" and (termed := _termed(entity_terms, ambiguous_roles)):
        quoted = [
            f'{before}"{term}"{after}'
            for (_, term, _), (before, after) in zip(
                termed, _ambiguous_wordings(termed), strict=True
            )
        ]
        return join_labels(quoted) + _ambiguous_tail(termed, ambiguous_candidates)
    if entity_terms:
        terms = [t.strip() for t in entity_terms if t and t.strip()]
        if terms:
            plural = len(terms) != 1
            joined = join_labels([f'"{t}"' for t in terms])
            if reason == "entity_not_resolved":
                return _not_resolved_phrase(terms, members_in_words=members_in_words)
            if reason == "role_not_resolved":
                places = _untold_places(entity_groups or [[t] for t in terms])
                place_list = join_labels(places)
                if len(places) != 1:
                    return (
                        f"Could not tell who is giving and who is receiving among {place_list}. "
                        f"{_NAME_A_DIRECTION}"
                    )
                return (
                    f"Could not tell whether {place_list} is giving or receiving. "
                    f"{_NAME_A_DIRECTION}"
                )
            if reason == "entity_role_not_admitted":
                if unlisted and all(term in unlisted for term in terms):
                    return _unlisted_phrase(terms, unlisted, variable_term)
                if variable_term:
                    return f'"{variable_term}" data is not reported for {joined}.'
                verb = "are" if plural else "is"
                return f"{joined} {verb} not the kind of entity this query's data is reported for."
    return NO_DATA_PHRASES.get(reason, GENERIC_NO_DATA)


def _not_resolved_phrase(terms: Sequence[str], *, members_in_words: bool) -> str:
    """A parsed-part caller is told to leave a whole set out of entities and use `open_roles`. An
    asker who typed the question is told what to ask in its place.
    """
    sets = {
        term: named
        for term in terms
        if (named := whole_set(term)) is not None and (members_in_words or not named.bare)
    }
    places = [term for term in terms if term not in sets]
    sentences = []
    if places:
        noun = "places" if len(places) != 1 else "a place"
        joined = join_labels([f'"{term}"' for term in places])
        sentences.append(
            f"Could not use {joined} as {noun} for this query. Try a different place name."
        )
    for term, named in sets.items():
        if members_in_words and named.role is not None:
            sentences.append(f'Could not read "{term}" as a list of places.')
        elif members_in_words and named.narrowed:
            sentences.append(
                f'Could not tell which places "{term}" asks for. Name the places, or a group '
                'such as "Africa" or "low income countries".'
            )
        elif members_in_words:
            sentences.append(
                f'Could not read "{term}" beside another place. Ask for it in a question of its '
                "own."
            )
        elif named.role is not None:
            sentences.append(
                f'"{term}" asks for every {named.role}. Leave it out of entities and add '
                f'"{named.role}" to open_roles.'
            )
        else:
            sentences.append(
                f'"{term}" asks for a whole set of places. Leave it out of entities and add '
                'the role it plays to open_roles, such as "donor" or "recipient".'
            )
    return " ".join(sentences)


def _closest_sectors_sentence(terms: Sequence[ResolvedQualifier]) -> list[str]:
    """None for a term that is a sector's label."""
    labels = [
        ref.label
        for term in terms
        for ref in term.named
        if ref.ref.startswith(_PURPOSE_CODE_PREFIX)
        and ref.label
        and [*map(fold_word, words_of(term.text))] != [*map(fold_word, words_of(ref.label))]
    ]
    if not labels:
        return []
    names = join_labels([f'"{label}"' for label in dict.fromkeys(labels)])
    return [f"The closest {'sector is' if len({*labels}) == 1 else 'sectors are'} {names}."]


def _held_by_sentences(unbound: Sequence[ResolvedQualifier]) -> list[str]:
    held: dict[str, list[str]] = {}
    for term in unbound:
        for dataset in term.held_by:
            held.setdefault(dataset.label or dataset.ref, []).append(term.text)
    sentences = []
    for label, texts in held.items():
        if len(texts) == len(unbound):
            what = "it" if len(texts) == 1 else "them"
        else:
            what = join_labels([f'"{text}"' for text in texts])
        sentences.append(f"{label} records {what}.")
    return sentences


def _untold_places(groups: Sequence[Sequence[str]]) -> list[str]:
    return [name for group in groups if (name := untold_place_name(group, quote_first=True))]


def untold_place_name(texts: Sequence[str], *, quote_first: bool) -> str | None:
    """One place named from its request texts: the first, then the others once each in parentheses.
    None when no text is left.
    """
    stripped = list(dict.fromkeys(t.strip() for t in texts if t and t.strip()))
    if not stripped:
        return None
    first = f'"{stripped[0]}"' if quote_first else stripped[0]
    others = ", ".join(f'"{t}"' for t in stripped[1:])
    return f"{first} ({others})" if others else first


# Matches the role text the parsed door posts.
_AXIS_WORDS: dict[RoleAxis, str] = {"origin": "from", "destination": "to"}

_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")


def _ordinal(n: int) -> str:
    if n <= len(_ORDINALS):
        return _ORDINALS[n - 1]
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _termed(
    entity_terms: Sequence[str] | None, roles: Sequence[RoleAxis | None] | None
) -> list[tuple[int, str, RoleAxis | None]]:
    terms = entity_terms or ()
    return [
        (i, term.strip(), role)
        for i, (term, role) in enumerate(zip(terms, roles or [None] * len(terms), strict=True))
        if term and term.strip()
    ]


def _ambiguous_wordings(
    termed: Sequence[tuple[int, str, RoleAxis | None]],
) -> list[tuple[str, str]]:
    """A repeated wording is told apart by its axis when every repeat has a distinct one, else by
    its order.
    """
    at: dict[str, list[int]] = {}
    for position, (_, term, _) in enumerate(termed):
        at.setdefault(term, []).append(position)
    wordings = [("", "")] * len(termed)
    for positions in at.values():
        if len(positions) == 1:
            continue
        axes = [axis for position in positions if (axis := termed[position][2]) is not None]
        if len(set(axes)) == len(positions):
            for position, axis in zip(positions, axes, strict=True):
                wordings[position] = ("", f" ({_AXIS_WORDS[axis]})")
        else:
            for n, position in enumerate(positions, start=1):
                wordings[position] = (f"the {_ordinal(n)} ", "")
    if wordings and wordings[0][0]:
        wordings[0] = (wordings[0][0].capitalize(), wordings[0][1])
    return wordings


def _ambiguous_tail(
    termed: Sequence[tuple[int, str, RoleAxis | None]], candidates: list[str] | None
) -> str:
    terms = [term for _, term, _ in termed]
    if len(set(terms)) != len(terms):
        verb = "each match"
    else:
        verb = "match" if len(terms) != 1 else "matches"
    named = [c.strip() for c in candidates or () if c and c.strip()]
    if named:
        candidate_list = join_labels([f'"{c}"' for c in named])
        return f" {verb} more than one entity: {candidate_list}."
    return f" {verb} more than one place or organisation. Add a detail that tells them apart, such as a country or a full name."


def _source_phrase(
    reason: NoDataReason, source_terms: list[str] | None, candidates: list[str] | None
) -> str:
    terms = [t.strip() for t in source_terms or () if t and t.strip()]
    if not terms:
        return NO_DATA_PHRASES[reason]
    plural = len(terms) != 1
    joined = join_labels([f'"{t}"' for t in terms])
    if reason == "source_not_resolved":
        noun = "data sources" if plural else "a data source"
        return f"Could not match {joined} to {noun}. {_NAME_A_SOURCE}"
    verb = "match" if plural else "matches"
    labels = [c.strip() for c in candidates or () if c and c.strip()]
    if labels:
        candidate_list = join_labels([f'"{c}"' for c in labels])
        return f"{joined} {verb} more than one source: {candidate_list}. Name one of them."
    return f"{joined} {verb} more than one source. Name one of them."


def _source_code_phrase(reason: NoDataReason, refusal: SourceCodeRefusal | None) -> str:
    """The phrase of a source-code refusal, which states its cause."""
    if refusal is None:
        return NO_DATA_PHRASES[reason]
    code = f'"{refusal.code}"'
    sources = join_labels([f'"{source.label}"' for source in refusal.sources])
    if reason == "source_code_ambiguous":
        among = f": {sources}" if sources else ""
        return f"{code} is a series code of more than one source{among}. Name one of them."
    if reason == "source_code_shares_variable":
        shared = join_labels([f'"{c}"' for c in refusal.shared_codes])
        return (
            f"The series code {code} shares its variable with "
            f"{shared or 'other codes of its source'}, so this search cannot serve it alone. "
            f"{_ASK_IN_WORDS}"
        )
    of = f" of {sources}" if sources else ""
    match refusal.cause:
        case "excluded":
            verdict = f"The series code {code} is a code{of}, which this query's sources leave out."
        case "not_served":
            verdict = (
                f"The series code {code} is a code{of}, but this search serves none of its series."
            )
        case "unanswerable":
            verdict = f"The series of the code {code}{of} cannot answer this query as asked."
        case "unit":
            return (
                f"The series code {code}{of} names its values {_code_unit_words(refusal)}, "
                "and this query asks for another unit. Ask without the unit, or ask for the "
                "indicator in words."
            )
        case _:
            held = f" The search holds the series codes{of}." if sources else ""
            verdict = f"No source this search reads holds the series code {code}.{held}"
    return f"{verdict} {_ASK_IN_WORDS}"


def _code_unit_words(refusal: SourceCodeRefusal) -> str:
    unit = refusal.unit
    if unit is None:
        return "in one unit"
    if isinstance(unit, NationalCurrency):
        return "in each place's own currency"
    currency = nominal_currency(unit)
    return f"in {currency_noun(currency, label=None) if currency else unit}"


def _scope_verdict(scope: ScopeSources) -> str:
    joined = join_labels(list(scope.labels))
    if scope.polarity == "include":
        return f"No series for this query comes from {joined}."
    return f"No series for this query comes from a source other than {joined}."


def scope_sentence(
    reason: NoDataReason,
    scope: ScopeSources | None,
    qualifier_terms: list[ResolvedQualifier] | None = None,
) -> str | None:
    """The closing sentence naming the sources that limited a no-data outcome, or None. A
    qualifier_not_bound outcome with no term already names them in its verdict.
    """
    if scope is None:
        return None
    if reason == "qualifier_not_bound" and not any(
        q.disposition in ("unbound", "no_vocabulary") for q in qualifier_terms or ()
    ):
        return None
    joined = join_labels(list(scope.labels))
    if scope.polarity == "include":
        return f"The search read only {joined}."
    return f"The search left out {joined}."


# An envelope includes one call to action, not two.
_REASONS_WITH_TRAILING_IMPERATIVE = frozenset(
    {
        "source_not_resolved",
        "source_ambiguous",
        "source_code_not_held",
        "source_code_ambiguous",
        "source_code_shares_variable",
        "entity_not_resolved",
        "entity_ambiguous",
        "entity_set_too_large",
        "variable_not_resolved",
        "role_not_resolved",
        "timed_out",
    }
)


def _text(text: str) -> SentenceToken:
    return SentenceToken(kind="text", text=text)


_NO_OBSERVATIONS_BARE_GUIDANCE = "Try a different place, time period, or indicator."


def _bare_no_data_text(phrase: str, reason: NoDataReason, scope: ScopeSources | None) -> str:
    if reason != "no_observations":
        return phrase
    if scope is not None and scope.polarity == "include":
        sources = "sources" if len(scope.labels) > 1 else "source"
        return (
            f"{phrase} Try leaving out the {sources}, or try a different place, time period, "
            "or indicator."
        )
    return f"{phrase} {_NO_OBSERVATIONS_BARE_GUIDANCE}"


def _bare_no_data_plan(
    phrase: str, reason: NoDataReason, scope: ScopeSources | None
) -> list[SentenceToken]:
    return [_text(_bare_no_data_text(phrase, reason, scope))]


def no_data_message(
    reason: NoDataReason,
    *,
    variable_term: str | None = None,
    entity_terms: list[str] | None = None,
    unlisted: Mapping[str, UnlistedPopulation] | None = None,
    entity_groups: Sequence[Sequence[str]] | None = None,
    role_axis: EntityRoleKey | None = None,
    ambiguous_candidates: list[str] | None = None,
    ambiguous_roles: Sequence[RoleAxis | None] | None = None,
    elected_stat_vars: list[GraphRef] | None = None,
    qualifier_terms: list[ResolvedQualifier] | None = None,
    without_headline: Sequence[str] = (),
    source_terms: list[str] | None = None,
    scope: ScopeSources | None = None,
    denominator: NoDataDenominator | None = None,
    held: str | None = None,
    source_code_refusal: SourceCodeRefusal | None = None,
    members_in_words: bool = False,
    source_unanswered: bool = False,
    role_sets: Sequence[str] = (),
) -> str:
    """The bare no-data sentence with every closing sentence, as `no_data_sentence_plan` renders it
    with no near match.
    """
    phrase = no_data_phrase(
        reason,
        variable_term=variable_term,
        entity_terms=entity_terms,
        unlisted=unlisted,
        entity_groups=entity_groups,
        role_axis=role_axis,
        ambiguous_candidates=ambiguous_candidates,
        ambiguous_roles=ambiguous_roles,
        elected_stat_vars=elected_stat_vars,
        qualifier_terms=qualifier_terms,
        without_headline=without_headline,
        source_terms=source_terms,
        scope=scope,
        source_code_refusal=source_code_refusal,
        members_in_words=members_in_words,
        source_unanswered=source_unanswered,
    )
    text = _bare_no_data_text(phrase, reason, scope)
    if denominator is not None:
        text += denominator_sentence(denominator)
    if held:
        text += f" {held}"
    if misdirected := misdirected_sentence(reason, entity_terms, role_axis):
        text += f" {misdirected}"
    if named_sets := role_sets_sentence(reason, role_sets):
        text += f" {named_sets}"
    closing = scope_sentence(reason, scope, qualifier_terms)
    return f"{text} {closing}" if closing else text


_MISDIRECTED_SIDES: Mapping[str, tuple[str, str]] = {
    "origin": ("providers", "receiving"),
    "destination": ("recipients", "providing"),
}


def misdirected_sentence(
    reason: NoDataReason, entity_terms: list[str] | None, side: EntityRoleKey | None = None
) -> str | None:
    """The sentence for populations directed to the side they cannot fill, else None.

    It gives no swap advice: "aid from developing countries to Africa" asks about aid those
    countries give, which no swap answers.
    """
    terms = [t.strip() for t in entity_terms or () if t and t.strip()]
    if reason != "role_incompatible" or not terms:
        return None
    joined = join_labels([f'"{t}"' for t in terms])
    one = len(terms) == 1
    named = _MISDIRECTED_SIDES.get(side) if side is not None else None
    if named is None:
        names, it = ("names", "it") if one else ("each name", "them")
        return (
            f"{joined} {names} one side of the flow only, and the question puts {it} on the other."
        )
    population, refused = named
    return (
        f"{joined} {'names' if one else 'name'} {population}, so {'it' if one else 'they'} "
        f"cannot be the {refused} side of this flow."
    )


_ROLE_SET_REASONS: frozenset[str] = frozenset(
    {
        "entity_not_resolved",
        "entity_role_not_admitted",
        "denominator_not_available",
        "variable_not_resolved",
    }
)
_SIDE_GROUPS: Mapping[RoleAxis, str] = {
    "origin": "DAC countries",
    "destination": "low income countries",
}


def role_sets_sentence(reason: NoDataReason, role_sets: Sequence[str]) -> str | None:
    """None for a refusal a set named by a role word does not cause, or with none."""
    if reason not in _ROLE_SET_REASONS:
        return None
    sentences = [
        f'Name the countries in place of "{text}", or a group such as "{_SIDE_GROUPS[axis]}".'
        for text in dict.fromkeys(role_sets)
        if (named := whole_set(text)) is not None
        and (axis := role_axis_for_text(named.role)) is not None
    ]
    return " ".join(sentences) or None


def other_party_sentence(
    ratio: OtherPartyRatio, *, places: Sequence[str], measure: str | None
) -> str:
    """What is available in place of a ratio over the total of `places`. `measure` excludes the
    ratio, and the total goes unsaid where it is None or not held.
    """
    other: RoleAxis = "origin" if ratio.base_axis == "destination" else "destination"
    holder, asker = axis_noun(ratio.base_axis), axis_noun(other)
    if ratio.per == "person":
        base = f"per head of the {holder}'s population"
    elif ratio.per == "area":
        base = f"per unit of the {holder}'s land area"
    else:
        total = lower_first_word(ratio.base_label) if ratio.base_label else "total"
        base = f"a share of the {holder}'s {total}"
    named = join_labels(list(places))
    if ratio.named_as_base_held:
        said = f"The data held is {base}, so it covers {named} as a {holder}, not as a {asker}."
    else:
        owner = f"{named}{possessive_suffix(named)}" if named else f"the {asker}'s"
        said = f"The data held is {base}, not {owner}."
    if ratio.total_held and measure:
        said += f' Each {asker}\'s total "{measure}" is held too.'
    return said


def unfiltered_sentence(ratio: UnfilteredRatio, *, parties: str, measure: str | None) -> str:
    """The ratios' measure is named, since figures per person of another measure may be held by the
    filter.
    """
    named = " or ".join(f'"{name}"' for name in ratio.measures)
    per = "per person" if ratio.per == "person" else "per unit of land area"
    figure = f"{named} figure {per}" if named else f"figure {per} of this measure"
    if ratio.dimensions:
        said = f"No {figure} is held by {join_labels(list(ratio.dimensions))}."
    else:
        quoted = join_labels([f'"{phrase}"' for phrase in ratio.phrases])
        said = f"No {figure} is held for {quoted}."
    if ratio.total_held and measure:
        said += f' Total "{measure}"{parties} is held.'
    return said


def denominator_sentence(denominator: NoDataDenominator) -> str:
    """The sentence, with its leading space, comparing the denominator asked and found, or empty."""
    asked = lower_first_word(denominator.asked.label) if denominator.asked else None
    found = lower_first_word(denominator.found.label) if denominator.found else None
    if asked and found:
        return (
            f" The question names {asked} as the base, and the closest series divides by {found}."
        )
    if asked:
        return f" The question names {asked} as the base, and the closest series states none."
    if found:
        return f" The closest series divides by {found}."
    return ""


def _denominator_plan(
    phrase: str,
    flagged_match: Spec,
    nearest_real: list[NearestRealSpec] | None,
    denominator: NoDataDenominator | None,
    *,
    elected: bool,
) -> list[SentenceToken]:
    """A flagged match that was not elected is the binder's guess, unchecked for data, so it is not
    described. `phrase` stays the first token, which the envelope reframes.
    """
    plan = [_text(phrase)]
    if denominator is not None and (said := denominator_sentence(denominator)):
        plan.append(_text(said))
    if elected and (lead := _near_match_lead_plan(_near_match_heading(flagged_match))):
        plan.extend([_text(" The closest series is "), *lead])
    if nearest_real and (
        level := _near_match_lead_plan(
            _near_match_heading(
                nearest_real[0], keep_how_properties=sibling_how_properties(nearest_real)
            )
        )
    ):
        plan.extend([_text(" Data exists for "), *level])
    return plan


def _join_separators(count: int) -> list[str]:
    if count < 2:
        return []
    if count == 2:
        return [" and "]
    return [", "] * (count - 2) + [", and "]


def _ambiguous_entity_plan(
    entity_terms: list[str] | None,
    *,
    ambiguous_candidates: list[str] | None,
    ambiguous_roles: Sequence[RoleAxis | None] | None,
) -> list[SentenceToken] | None:
    """The bare entity_ambiguous phrase with each wording as a slot token, or None.

    The tokens join to `no_data_phrase`'s text. A wording has no `entity_refs`, since it names no
    node, and its `entity_choice` is its group's position in `NoData.ambiguous_entities`.
    """
    termed = _termed(entity_terms, ambiguous_roles)
    if not termed:
        return None
    tokens: list[SentenceToken] = []
    lead = ""
    for (i, term, role), (before, after), separator in zip(
        termed, _ambiguous_wordings(termed), [*_join_separators(len(termed)), ""], strict=True
    ):
        tokens.append(_text(f'{lead}{before}"'))
        tokens.append(
            SentenceToken(
                kind="slot",
                text=term,
                axis=None if role == "origin" else "where",
                role=role,
                entity_choice=i,
            )
        )
        lead = f'"{after}{separator}'
    tokens.append(_text(lead + _ambiguous_tail(termed, ambiguous_candidates)))
    return tokens


def _compose_nearest_series(
    phrase: str, reason: NoDataReason, lead: list[SentenceToken], scope: ScopeSources | None
) -> list[SentenceToken]:
    if not lead:
        return _bare_no_data_plan(phrase, reason, scope)
    caution = (
        ""
        if reason in _REASONS_WITH_TRAILING_IMPERATIVE
        else " Check that it measures what you asked for."
    )
    plan = [_text(phrase), _text(" Data exists for "), *lead]
    if caution:
        plan.append(_text(caution))
    return plan


def _compose_matching_series(
    phrase: str, reason: NoDataReason, lead: list[SentenceToken], scope: ScopeSources | None
) -> list[SentenceToken]:
    if not lead:
        return _bare_no_data_plan(phrase, reason, scope)
    caution = (
        ""
        if reason in _REASONS_WITH_TRAILING_IMPERATIVE
        else " Check that it measures what you asked for."
    )
    plan = [_text(phrase), _text(" The matching series is "), *lead]
    if caution:
        plan.append(_text(caution))
    return plan


def _checked_match_plan(
    phrase: str,
    reason: NoDataReason,
    flagged_match: Spec,
    elected_stat_vars: list[GraphRef] | None,
    *,
    checked: bool,
    scope: ScopeSources | None,
) -> list[SentenceToken]:
    """The plan for a flagged match. A `checked` match is stated in claim form unless the reason
    quotes the variable, whose phrase stays first so the envelope can reframe it.
    """
    heading = _near_match_heading(flagged_match)
    if checked and composed_variable_outcome(reason) is None:
        claim = _claim_plan(heading)
        if claim:
            return claim
    lead = _near_match_lead_plan(heading)
    if _is_elected_variable(flagged_match, elected_stat_vars):
        return _compose_matching_series(phrase, reason, lead, scope)
    return _compose_nearest_series(phrase, reason, lead, scope)


def _near_match_heading(
    spec: Spec, *, keep_how_properties: frozenset[str] = frozenset()
) -> Heading:
    return heading_for(spec, keep_how_properties=keep_how_properties).heading


def _claim_plan(heading: Heading) -> list[SentenceToken]:
    claim = _text_tokens(heading_tokens(heading, claim=True))
    if not claim:
        return []
    subject = _text_tokens(heading_tokens(heading, claim=True, period=False))
    return [
        _text("No data for "),
        *subject,
        _text(f" {_IN_THE_INDICATORS_CHECKED}"),
        *claim[len(subject) :],
        _text("."),
    ]


def _is_elected_variable(flagged_match: Spec, elected_stat_vars: list[GraphRef] | None) -> bool:
    if not elected_stat_vars:
        return False
    flagged_stat_vars = {stat_var.ref.ref for stat_var in flagged_match.resolved.members}
    elected = {stat_var.ref for stat_var in elected_stat_vars}
    return bool(flagged_stat_vars) and flagged_stat_vars == elected


def no_data_sentence_plan(
    reason: NoDataReason,
    *,
    gate: NoDataGate | None = None,
    flagged_match: Spec | None = None,
    alternate_match: Spec | None = None,
    nearest_real: list[NearestRealSpec] | None = None,
    elected_stat_vars: list[GraphRef] | None = None,
    variable_term: str | None = None,
    entity_terms: list[str] | None = None,
    unlisted: Mapping[str, UnlistedPopulation] | None = None,
    entity_groups: Sequence[Sequence[str]] | None = None,
    role_axis: EntityRoleKey | None = None,
    ambiguous_candidates: list[str] | None = None,
    ambiguous_roles: Sequence[RoleAxis | None] | None = None,
    qualifier_terms: list[ResolvedQualifier] | None = None,
    without_headline: Sequence[str] = (),
    source_terms: list[str] | None = None,
    scope: ScopeSources | None = None,
    denominator: NoDataDenominator | None = None,
    held: str | None = None,
    departures: Sequence[Departure] = (),
    source_code_refusal: SourceCodeRefusal | None = None,
    members_in_words: bool = False,
    source_unanswered: bool = False,
    role_sets: Sequence[str] = (),
) -> list[SentenceToken]:
    """Build a no-data plan: a verdict, a near match's sentence when there is one, then departures.

    The first token is the complete no-data phrase, except in the bare entity_ambiguous form, so the
    envelope can replace a term-quoting phrase without parsing prose. `entity_terms` are omitted on
    the place-availability gate, which would name the place twice. There a `direction_discarded`
    departure leads in place of the checked heading, since "No data for Bangladesh's ..." would read
    as a gap in that place's data.
    """
    discarded = next((d for d in departures if d.code == "direction_discarded"), None)
    if gate == "no_member_has_data_at_place" and flagged_match is not None and discarded:
        plan = [_text(discarded.text), _text(" No data was found there.")]
        departures = [d for d in departures if d is not discarded]
    else:
        plan = _no_data_verdict_plan(
            reason,
            gate=gate,
            flagged_match=flagged_match,
            alternate_match=alternate_match,
            nearest_real=nearest_real,
            elected_stat_vars=elected_stat_vars,
            variable_term=variable_term,
            entity_terms=entity_terms,
            unlisted=unlisted,
            entity_groups=entity_groups,
            role_axis=role_axis,
            ambiguous_candidates=ambiguous_candidates,
            ambiguous_roles=ambiguous_roles,
            qualifier_terms=qualifier_terms,
            without_headline=without_headline,
            source_terms=source_terms,
            scope=scope,
            denominator=denominator,
            source_code_refusal=source_code_refusal,
            members_in_words=members_in_words,
            source_unanswered=source_unanswered,
        )
    for closing in (
        held,
        misdirected_sentence(reason, entity_terms, role_axis),
        role_sets_sentence(reason, role_sets),
        scope_sentence(reason, scope, qualifier_terms),
    ):
        if closing:
            plan.append(_text(f" {closing}" if plan else closing))
    plan.extend(departure_tokens([d.text for d in departures], after_text=bool(plan)))
    return plan


def _no_data_verdict_plan(
    reason: NoDataReason,
    *,
    gate: NoDataGate | None,
    flagged_match: Spec | None,
    alternate_match: Spec | None,
    nearest_real: list[NearestRealSpec] | None,
    elected_stat_vars: list[GraphRef] | None,
    variable_term: str | None,
    entity_terms: list[str] | None,
    unlisted: Mapping[str, UnlistedPopulation] | None,
    entity_groups: Sequence[Sequence[str]] | None,
    role_axis: EntityRoleKey | None,
    ambiguous_candidates: list[str] | None,
    ambiguous_roles: Sequence[RoleAxis | None] | None,
    qualifier_terms: list[ResolvedQualifier] | None,
    without_headline: Sequence[str],
    source_terms: list[str] | None,
    scope: ScopeSources | None,
    denominator: NoDataDenominator | None,
    source_code_refusal: SourceCodeRefusal | None,
    members_in_words: bool,
    source_unanswered: bool,
) -> list[SentenceToken]:
    if gate == "no_member_has_data_at_place" and flagged_match is not None:
        plan = _checked_match_plan(
            no_data_phrase(reason, variable_term=variable_term, role_axis=role_axis),
            reason,
            flagged_match,
            elected_stat_vars,
            checked=True,
            scope=scope,
        )
    elif gate == "only_alternate_has_data" and alternate_match is not None:
        # Name the elected concept in the verdict before the different-variable alternate.
        phrase = no_data_phrase(
            reason,
            variable_term=variable_term,
            entity_terms=entity_terms,
            entity_groups=entity_groups,
            role_axis=role_axis,
            elected_stat_vars=elected_stat_vars,
        )
        lead = _near_match_lead_plan(_near_match_heading(alternate_match))
        plan = _compose_nearest_series(phrase, reason, lead, scope)
    elif reason in ("role_incompatible", "qualifier_not_bound") and flagged_match is not None:
        plan = [
            _text(
                no_data_phrase(
                    reason,
                    variable_term=variable_term,
                    entity_terms=entity_terms,
                    entity_groups=entity_groups,
                    role_axis=role_axis,
                    qualifier_terms=qualifier_terms,
                    without_headline=without_headline,
                    scope=scope,
                )
            )
        ]
    elif reason == "denominator_not_available" and flagged_match is not None:
        plan = _denominator_plan(
            no_data_phrase(reason, variable_term=variable_term),
            flagged_match,
            nearest_real,
            denominator,
            elected=elected_stat_vars is not None,
        )
    elif flagged_match is not None:
        phrase = no_data_phrase(
            reason,
            variable_term=variable_term,
            entity_terms=entity_terms,
            entity_groups=entity_groups,
            role_axis=role_axis,
        )
        plan = _checked_match_plan(
            phrase,
            reason,
            flagged_match,
            elected_stat_vars,
            checked=_is_elected_variable(flagged_match, elected_stat_vars),
            scope=scope,
        )
    elif nearest_real:
        phrase = no_data_phrase(
            reason,
            variable_term=variable_term,
            entity_terms=entity_terms,
            entity_groups=entity_groups,
            role_axis=role_axis,
        )
        lead = _near_match_lead_plan(
            _near_match_heading(
                nearest_real[0], keep_how_properties=sibling_how_properties(nearest_real)
            )
        )
        plan = _compose_nearest_series(phrase, reason, lead, scope)
    elif reason == "entity_ambiguous" and (
        ambiguous_plan := _ambiguous_entity_plan(
            entity_terms,
            ambiguous_candidates=ambiguous_candidates,
            ambiguous_roles=ambiguous_roles,
        )
    ):
        plan = ambiguous_plan
    else:
        plan = _bare_no_data_plan(
            no_data_phrase(
                reason,
                variable_term=variable_term,
                entity_terms=entity_terms,
                unlisted=unlisted,
                entity_groups=entity_groups,
                role_axis=role_axis,
                ambiguous_candidates=ambiguous_candidates,
                ambiguous_roles=ambiguous_roles,
                elected_stat_vars=elected_stat_vars,
                qualifier_terms=qualifier_terms,
                without_headline=without_headline,
                source_terms=source_terms,
                scope=scope,
                source_code_refusal=source_code_refusal,
                members_in_words=members_in_words,
                source_unanswered=source_unanswered,
            ),
            reason,
            scope,
        )
    return plan


def _near_match_lead_plan(heading: Heading) -> list[SentenceToken]:
    lead = _text_tokens(heading_tokens(heading, claim=True))
    if lead and not lead[-1].text.endswith(SENTENCE_ENDS):
        lead.append(_text("."))
    return lead


def _text_tokens(tokens: Sequence[SentenceToken]) -> list[SentenceToken]:
    return [_text(token.text) for token in tokens if token.text]
