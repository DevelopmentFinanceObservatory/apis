"""Render no-data phrases and compose them with confirmed near-match sentences."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.models.doors.outcomes import (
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

# The next step a role_not_resolved refusal gives.
_NAME_A_DIRECTION = 'Put "from" or "to" before a name.'

# The next step a source_not_resolved refusal gives.
_NAME_A_SOURCE = "Try a publisher or dataset name, or leave the source out."

# The next step a source_code_not_held or source_code_shares_variable refusal gives.
_ASK_IN_WORDS = "Ask for the indicator in words."

# The start of the id of a CRS purpose code, a sector or a purpose within one.
_PURPOSE_CODE_PREFIX = "CRSPurposeCode"

# A no_observations verdict covers the indicators the search read, and says no more. A phrase
# naming only the indicator says "matching", since those may have data for other years or places.
_IN_THE_INDICATORS_CHECKED = "in the indicators checked"

# The source-code refusals, which `_source_code_phrase` words.
_SOURCE_CODE_REASONS = frozenset(
    {"source_code_not_held", "source_code_ambiguous", "source_code_shares_variable"}
)


@dataclass(frozen=True, slots=True)
class ScopeSources:
    """The sources a part's no-data outcome was read under, by label: those it names
    (`include`), else those it leaves out (`exclude`)."""

    polarity: Literal["include", "exclude"]
    labels: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OtherPartyRatio:
    """What is held for a ratio asked over one party's total where every reading divides by
    the total of the party on the other flow axis, `base_axis`: `per` is the kind of that
    total (`quantity.DenominatorKind`) and `base_label` its name where it is a named measure.
    The three flags say what has figures for the party the question names, in the years it
    asks: `ratio_held` the ratio for each member of the other party, `total_held` the measure
    undivided, and `named_as_base_held` the ratio with the named party on the base's side,
    where the question's words give it no direction."""

    base_axis: RoleAxis
    per: str
    base_label: str | None
    ratio_held: bool
    total_held: bool
    named_as_base_held: bool = False


@dataclass(frozen=True, slots=True)
class UnfilteredRatio:
    """What is held for a ratio asked over a filter no such ratio carries: `measures` names
    what the ratios measure ("ODA"), `per` is the kind of total they divide by, `dimensions` the plain names of the slots the filter reads on
    ("sector") where the ratios have no code for it, `phrases` the question's words for it, and `total_held` whether the measure undivided has figures under the filter,
    at the places and in the years asked."""

    measures: tuple[str, ...]
    per: str
    dimensions: tuple[str, ...]
    phrases: tuple[str, ...]
    total_held: bool


# Term-free wording by NoDataReason. Unknown codes use GENERIC_NO_DATA.
# no_data_phrase adds query terms for supported reasons.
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
    """The `timed_out` phrase of a part whose search a data source left incomplete."""
    search = f'the search for "{variable_term}"' if variable_term else "the search"
    return (
        f"A data source did not answer in time, so {search} is incomplete. "
        "Ask the same question again."
    )


# Variable-term templates for the five supported reasons. no_data_phrase
# formats {t}. Other reasons use their term-free phrase.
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


# Prefix/suffix forms for the five variable-term reasons. The envelope slot
# already names the variable, so these forms avoid repeating it.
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
    """Return the slot-framing phrase pair for a supported reason, or None."""
    return _COMPOSED_VARIABLE_TERM_PHRASES.get(reason)


# Enumerate at most three elected labels. Larger sets prefer the query term.
_MAX_NAMED_CONCEPTS = 3


def _no_observations_concept(
    elected_stat_vars: list[GraphRef] | None, *, variable_term: str | None
) -> str | None:
    """Return what a no_observations outcome names: the elected statistical variables' graph names, or
    the request's words in quotes, or None.

    Up to three elected statistical variables are named in full, their first words lowered. Above
    that cap, the request's words come first, then the first three names and the
    omitted count. A `StatVar` with no graph name (its label is its dcid) is left unnamed,
    since a name built from its dcid is no one's wording. The request's words stand in.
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
    """A whole population requested member by member (`"official donors"` with
    `members: true`) on a side no source lists exactly alongside the other populations
    requested the same way. An open side lists every party its source reports, so such a population
    refuses `entity_role_not_admitted`.

    `axis` is its side. Where no source lists it exactly, `left_out` is the classes of party,
    totals aside, that every source reports there and the population leaves out, sorted, and
    never empty: a population whose sources do not share any such class has no account here. Where
    some source lists it exactly, but none that also lists the request's other populations,
    `listed_alone` is true and `left_out` empty. Where the data found lists places and does not
    mark which of them are the population's, `unmarked` is true and `left_out` empty."""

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


# The words for the parties of each class a population leaves out, by its side's noun.
_LEFT_OUT_WORDS: Mapping[PartyClass, str] = {
    "official": "official {noun}s",
    "private": "private {noun}s",
    "residual": "residual {noun} entries",
}


def _unlisted_phrase(
    terms: Sequence[str], unlisted: Mapping[str, UnlistedPopulation], variable_term: str | None
) -> str:
    """The entity_role_not_admitted phrase for populations no source lists exactly
    (`UnlistedPopulation`): for each, the classes of party every source reports beside it, and
    the two ways to ask instead. Populations each listed alone are named together, as ones
    no source lists side by side. An unmarked one says only that the data found does not mark
    it, since other data may."""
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
    """Map a reason to its phrase, using query terms where supported.

    Unknown reasons use the generic phrase.

    ``variable_term`` and ``entity_terms`` contain extracted text, which may
    be normalised or translated. Strip terms and ignore blank entity entries.
    ``without_headline`` names the parties, such as a multilateral organisation, that alone
    keep "headline" from the answer: the OECD publishes no headline figure for them.
    Variable terms are quoted for variable_not_resolved,
    denominator_not_available, no_matching_slice, binding_mismatch, and
    role_incompatible. Entity terms are quoted and joined for
    entity_not_resolved, entity_ambiguous, entity_role_not_admitted, and
    role_not_resolved, which asks who among them is giving and who receiving.
    ``entity_groups`` groups the `role_not_resolved` terms by the place each names, and
    the phrase counts and names places from it, one place named by several texts as one
    (`_untold_places`). Without it each term is a place.
    ``ambiguous_candidates`` adds graph matches to
    entity_ambiguous, and a wording the terms repeat is told apart by its axis in
    ``ambiguous_roles``, parallel to ``entity_terms``, or by its order
    (`_ambiguous_wordings`). For entity_role_not_admitted, ``variable_term`` names
    the indicator whose data is unavailable for the entity. Where every term is a
    population asked member by member that no source lists exactly beside the others
    (``unlisted``), the phrase says why (`_unlisted_phrase`).

    ``members_in_words`` is whether the asker typed the question, which words the next step
    of an entity_not_resolved whole set (`_not_resolved_phrase`).

    ``source_unanswered`` is whether a timed_out part rests on a data source that did not
    answer, which the phrase says in place of the request's time limit.

    ``source_terms`` are quoted and joined for source_not_resolved and
    source_ambiguous, where ``ambiguous_candidates`` has the labels of the
    sources the wording matches. The source-code reasons are worded from
    ``source_code_refusal`` (`_source_code_phrase`).

    ``elected_stat_vars`` is used only for no_observations
    (`_no_observations_concept`). Up to three graph names take precedence, unquoted.
    Otherwise ``variable_term`` is quoted.

    For no_observations, ``role_axis`` names an open origin or destination axis (a role_incompatible
    refusal's side is read by `misdirected_sentence`). It combines with the concept term when both
    exist. Either alone is used by itself, and neither returns the term-free phrase.

    For qualifier_not_bound, any ``unbound`` terms take precedence and
    identify categories the search could not apply, each dataset that records one of them
    (`ResolvedQualifier.held_by`) named after (`_held_by_sentences`). Otherwise,
    ``no_vocabulary``
    terms name distinctions the data does not record and advise omitting them.
    With neither, a part read under a source ``scope`` uses `No series for this query comes from`
    and names the included or excluded sources (`_scope_verdict`).
    Empty terms and unsupported reasons use the term-free phrase. Embedded
    double quotes pass through unchanged.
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
    """The entity_not_resolved phrase: names the query could not use as places, then one
    sentence per text that names a whole set (`whole_set`). A caller posting a parsed part is
    told to leave the set out of entities and ask for the role in `open_roles`, and reads a
    set no quantifier opens ("countries") as a place name. An asker who typed the question
    (``members_in_words``) is told what to ask in its place, by `role_sets_sentence` for a set
    named by a role word."""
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
    """The sentence naming the sectors closest to `terms` (`ResolvedQualifier.named`): "malaria
    control" for "malaria", and "education" for "secondary" beside it. None for a term that is a
    sector's own label."""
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
    """One sentence per dataset that records an `unbound` term (`ResolvedQualifier.held_by`),
    in the order the terms name them: "ONE Data Climate Finance records it." A dataset
    recording only some of the terms names those it records."""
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
    """Each untold place as a role_not_resolved phrase names it, its first text quoted
    (`untold_place_name`). A group left with no text after stripping names no place."""
    return [name for group in groups if (name := untold_place_name(group, quote_first=True))]


def untold_place_name(texts: Sequence[str], *, quote_first: bool) -> str | None:
    """One place a `role_not_resolved` refusal names, from the request texts that name it in
    query order: its first text, then its further texts, each once, quoted in parentheses.
    The message quotes the first text as well, `"the union" ("European Union")`, and an
    option label leaves it bare, `the union ("European Union")`. ``None`` when no text is
    left after stripping."""
    stripped = list(dict.fromkeys(t.strip() for t in texts if t and t.strip()))
    if not stripped:
        return None
    first = f'"{stripped[0]}"' if quote_first else stripped[0]
    others = ", ".join(f'"{t}"' for t in stripped[1:])
    return f"{first} ({others})" if others else first


# The words a repeated entity_ambiguous wording's axis reads as, the role text the parsed
# door posts for it ("from", "to").
_AXIS_WORDS: dict[RoleAxis, str] = {"origin": "from", "destination": "to"}

_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")


def _ordinal(n: int) -> str:
    """`n` as an ordinal: a word up to eight, then digits ("9th", "12th")."""
    if n <= len(_ORDINALS):
        return _ORDINALS[n - 1]
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _termed(
    entity_terms: Sequence[str] | None, roles: Sequence[RoleAxis | None] | None
) -> list[tuple[int, str, RoleAxis | None]]:
    """Each entity_ambiguous wording left after stripping, with its position in
    `entity_terms` and its axis in `roles`, parallel to it (none when `roles` is)."""
    terms = entity_terms or ()
    return [
        (i, term.strip(), role)
        for i, (term, role) in enumerate(zip(terms, roles or [None] * len(terms), strict=True))
        if term and term.strip()
    ]


def _ambiguous_wordings(
    termed: Sequence[tuple[int, str, RoleAxis | None]],
) -> list[tuple[str, str]]:
    """The words before and after each quoted entity_ambiguous wording of `termed`. A
    wording written once has none. Each repeat of a wording written more than once reads
    its axis in parentheses if every repeat has a distinct axis (`"Congo" (from)`), else its
    order (`the second "Congo"`), capitalised when it opens the phrase."""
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
    """The entity_ambiguous phrase after its wordings: "each match" where a wording is
    written more than once, then the graph's candidates when there are any."""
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
    """The source_not_resolved or source_ambiguous phrase, quoting the wordings and,
    for an ambiguous one, the sources they match."""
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
    """The phrase of a source-code refusal, quoting the code and the sources or codes
    `refusal` names. A `source_code_not_held` phrase states its cause: no source this search
    reads has the code (`unknown`), the query's sources leave out its holders
    (`excluded`), none of the code's variables are served (`not_served`), its variables
    cannot answer the question (`unanswerable`), or the requested unit differs from the
    unit the code names (`unit`)."""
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
    """The words naming the unit a publisher code pins (`SourceCodeRefusal.unit`): "in US
    dollars" for a currency, `"in each place's own currency"` for the national currency."""
    unit = refusal.unit
    if unit is None:
        return "in one unit"
    if isinstance(unit, NationalCurrency):
        return "in each place's own currency"
    currency = nominal_currency(unit)
    return f"in {currency_noun(currency, label=None) if currency else unit}"


def _scope_verdict(scope: ScopeSources) -> str:
    """Explain that no matching reading comes from sources allowed by `scope`."""
    joined = join_labels(list(scope.labels))
    if scope.polarity == "include":
        return f"No series for this query comes from {joined}."
    return f"No series for this query comes from a source other than {joined}."


def scope_sentence(
    reason: NoDataReason,
    scope: ScopeSources | None,
    qualifier_terms: list[ResolvedQualifier] | None = None,
) -> str | None:
    """The sentence a no-data outcome read under `scope` closes on, naming the sources that
    limited it: "The search read only ..." or "The search left out ...". `None` without a
    scope, and for a qualifier_not_bound outcome naming no term, whose verdict already names
    the sources (`_scope_verdict`)."""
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


# Reasons whose no_data_phrase already closes on an imperative ("Try ...").
# _compose_nearest_series drops its trailing "Check that it measures..."
# clause for these: an envelope includes one call to action, not two.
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


# Add guidance only to a bare no_observations phrase, which lacks a "Try ..." instruction.
_NO_OBSERVATIONS_BARE_GUIDANCE = "Try a different place, time period, or indicator."


def _bare_no_data_text(phrase: str, reason: NoDataReason, scope: ScopeSources | None) -> str:
    """Return the bare no-data phrase, adding guidance only for no_observations. A part
    read under included sources is first advised to leave them out."""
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
    """The bare no-data sentence: `no_data_phrase` with every term given, plus the guidance
    a bare no_observations sentence adds, the denominators a denominator_not_available
    refusal compared (`denominator_sentence`), what is ``held`` in place of the ratio asked
    (`other_party_sentence`, `unfiltered_sentence`), the side a role_incompatible refusal's
    terms cannot be (`misdirected_sentence`), what to name in place of a typed role set
    (`role_sets_sentence`), and the sources a scoped part was read
    under (`scope_sentence`), as `no_data_sentence_plan` renders it when it names no near
    match."""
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


# What a whole population on each flow side names, and the side the request put it on.
_MISDIRECTED_SIDES: Mapping[str, tuple[str, str]] = {
    "origin": ("providers", "receiving"),
    "destination": ("recipients", "providing"),
}


def misdirected_sentence(
    reason: NoDataReason, entity_terms: list[str] | None, side: EntityRoleKey | None = None
) -> str | None:
    """The sentence a role_incompatible refusal closes on for the whole populations the
    request directs to the opposite side (`entity_terms`), all on `side`. Name the populations
    and the side they cannot fill, using wording that applies to any flow:
    '"developing countries" names recipients, so it cannot be the providing side of this
    flow.' It does not give any swap advice: "aid from
    developing countries to Africa" asks about aid the developing countries give, which no
    swap answers. Populations on both sides (`side` `None`) are named as one side each.
    `None` for any other reason, or with no term."""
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


# The refusals a set named by a role word can cause on a measure that lists no such parties.
_ROLE_SET_REASONS: frozenset[str] = frozenset(
    {
        "entity_not_resolved",
        "entity_role_not_admitted",
        "denominator_not_available",
        "variable_not_resolved",
    }
)
# A group whose members every measure can list, by the side a role word names.
_SIDE_GROUPS: Mapping[RoleAxis, str] = {
    "origin": "DAC countries",
    "destination": "low income countries",
}


def role_sets_sentence(reason: NoDataReason, role_sets: Sequence[str]) -> str | None:
    """The sentence a refusal closes on for the sets a typed question names by a role word
    (``role_sets``: "all donors", "all recipient countries"): name the countries, or a group
    the place names hold. `None` for a refusal such a set does not cause, or with none."""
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
    """What is held in place of a ratio over the total of `places`, the party the question
    names: "The data held is per head of the recipient's population, not Sweden's. Each
    provider's total "ODA" is held too." `measure` is the question's measure without its
    ratio, and the total goes unsaid where it is `None` or not held. A party the ratio is
    also held for as the base's own reads "so it covers South Korea as a recipient, not as a
    provider"."""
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
    """What is held in place of a ratio asked over a filter no such ratio carries: 'No "ODA"
    figure per person is held by sector. Total "health ODA" from Sweden is held.' The ratios'
    own measure is named, since figures per person of another measure may be held by sector.
    `parties` is the question's places with their directions, and the total goes unsaid where
    `measure` is `None` or it is not held."""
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
    """The sentence, with its leading space, naming the denominator a question named and
    the one the closest reading divides by: `" The question names GDP as the base, and the
    closest series divides by gross national income."` Empty when it names neither."""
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
    """A denominator_not_available refusal's plan: the phrase, the denominators compared
    (`denominator_sentence`), the flagged match described as `closest series` where it is an
    ``elected`` reading, and the first nearest_real level as data that exists. A flagged match
    that was not elected is the binder's nearest guess, not checked for data, so the plan does
    not describe it. ``phrase`` stays the first token, which the envelope reframes."""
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
    """The separators `join_labels` puts between `count` labels, in order."""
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
    """Return the bare entity_ambiguous phrase with each ambiguous wording as a slot token.

    The tokens join to `no_data_phrase`'s text, a repeated wording told apart by its axis
    or its order outside its token (`_ambiguous_wordings`). Each wording's token includes the flow
    axis the door gave it as `role` (`ambiguous_roles`, parallel to `entity_terms`, so two
    identical wordings keep their respective roles), and the place axis unless that role is origin,
    as an entity read-back does; it has no `entity_refs`, since the wording names no node.
    Its `entity_choice` is the wording's position in `entity_terms`, which is its group's
    in `NoData.ambiguous_entities`. Return `None` when no wording is left after stripping.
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
    """Name a reading with data after the phrase ("Data exists for Kenya's GDP,
    1960 to 2024."), or return the bare phrase when ``lead`` is empty.

    The match comes from Search ranking. Add a caution
    unless the phrase already gives the reader a "Try ..." instruction.
    """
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
    """Describe a flagged match for the elected variable with `The matching series is`."""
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
    """The plan for a flagged match. A ``checked`` match, the reading the gate tested, is
    stated in claim form (`_claim_plan`) unless the reason quotes the variable
    (`composed_variable_outcome`). Otherwise keep ``phrase`` first so the envelope can
    reframe it. Name a match with the elected variables as `matching series`.
    For other matches say that data exists for the reading.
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
    """The heading a near-match states (`heading_for`), as its sentence plan does."""
    return heading_for(spec, keep_how_properties=keep_how_properties).heading


def _claim_plan(heading: Heading) -> list[SentenceToken]:
    """The checked reading's heading in claim form, "No data for {heading} in the
    indicators checked.", as text tokens, or [] when the heading states nothing. The heading names the
    entity, measure, counterpart, and span that were checked, the span after "in the
    indicators checked" ("... in the indicators checked, 2020 to 2024."). Its byline is left out."""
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
    """Whether a flagged match and the elected request name identical statistical variables."""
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
    """Build a no-data plan: a verdict, a near-match's sentence when one is available,
    then the part's departures.

    ``gate`` identifies the failed quality gate. A near-match is named by its heading
    (`heading_for`) in claim form, as plain text, and its byline is left out.

    Apply these branches in order:
    - A place-availability gate with ``flagged_match`` states, in claim form, the
      heading of the reading that was checked: "No data for Gates Foundation's gross ODA
      disbursements to Nigeria in the indicators checked." (`_claim_plan`), naming the entity,
      measure, and counterpart.
    - ``only_alternate_has_data`` says that data exists for ``alternate_match``, after a
      verdict that names the elected reading.
    - ``role_incompatible`` or ``qualifier_not_bound`` with a flagged match
      returns the bare refusal to avoid contradicting it with the match.
    - ``denominator_not_available`` with a flagged match names the denominator asked and
      found (``denominator``), describes the flagged match as `closest series` where
      ``elected_stat_vars`` says a reading was elected, and the first ``nearest_real`` entry, its level reading, as data that exists
      (`_denominator_plan`).
    - Another flagged match whose statistical variables equal the elected set is a checked
      reading and takes the same claim form, unless the reason quotes the
      variable (`composed_variable_outcome`), whose phrase the envelope reframes.
      Other flagged matches and a ``nearest_real`` entry say that data exists for the reading.
    - With no match, return the bare phrase, then what is ``held`` in place of the ratio
      asked (`other_party_sentence`, `unfiltered_sentence`). The bare entity_ambiguous phrase
      marks each ambiguous wording as a slot token, so a client can hang the
      candidate menu on it.

    Every composed form starts with the no-data phrase. A match whose heading states
    nothing falls back to the bare phrase.

    The first token is the complete no-data phrase, except in the bare
    entity_ambiguous form, which splits the phrase around its slot tokens. A
    near-match lead-in, its plain-text sentence tokens, and its place-gap or
    nearest-match tail follow as later tokens. This lets the envelope
    composer replace a term-quoting phrase without parsing rendered prose.

    ``entity_terms`` are omitted for the place-availability gate to avoid
    naming the place twice.
    ``ambiguous_candidates`` and ``ambiguous_roles`` apply only to the bare
    entity-ambiguity form; ``ambiguous_roles`` has each wording's flow axis, parallel to
    ``entity_terms``.
    ``unlisted`` words the bare entity_role_not_admitted verdict for populations no source
    lists exactly (`no_data_phrase`).
    ``elected_stat_vars`` are added when the verdict would not repeat a
    variable already named by the match. ``qualifier_terms`` apply only to
    qualifier_not_bound, ``source_terms`` to the two source reasons, whose
    ``ambiguous_candidates`` are source labels, and ``source_code_refusal`` to the source-code
    reasons (`no_data_phrase`). ``members_in_words`` words the bare entity_not_resolved verdict for
    an asker who typed the question, whose sets named by a role word (``role_sets``) close the
    verdict on what to name instead (`role_sets_sentence`). A role_incompatible verdict naming ``entity_terms`` says what they
    name and the side they cannot be (`misdirected_sentence`), as its token, so a composed
    envelope keeps it. A part read under a source ``scope`` closes its verdict on the sources it was
    read under (`scope_sentence`). The part's ``departures`` follow as departure-segment tokens. On
    the place-availability gate, a ``direction_discarded`` departure leads in place of the checked
    heading and the verdict follows it ("You named Bangladesh as a recipient, but this measure has
    no recipients, so this checked Bangladesh itself. No data was found there."), since the
    heading's "No data for Bangladesh's ..." would read as a gap in that place's data.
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
    """The no-data plan before its departures and its scope sentence
    (`no_data_sentence_plan`)."""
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
        # Siblings keep the how properties that set them apart, as their plans do.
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
        # Include the elected concept when the bare verdict has no match to name.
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
    """The near-match's heading as plain text tokens, to follow a lead-in: claim form
    (`heading_tokens`), closed by a period unless it already ends a sentence."""
    lead = _text_tokens(heading_tokens(heading, claim=True))
    if lead and not lead[-1].text.endswith(SENTENCE_ENDS):
        lead.append(_text("."))
    return lead


def _text_tokens(tokens: Sequence[SentenceToken]) -> list[SentenceToken]:
    """The non-empty tokens' text as text tokens, without slot or entity metadata."""
    return [_text(token.text) for token in tokens if token.text]
