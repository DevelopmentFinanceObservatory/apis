from __future__ import annotations

import copy
import functools
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, fields, replace

from dfo_apis.search.binding.bind import stated_reading
from dfo_apis.search.binding.bind_repair import label_negated_in_text
from dfo_apis.search.binding.binders.election import holds_mentioned_values
from dfo_apis.search.binding.binders.house_policy import (
    POLICY_ORDER,
    Context,
    PolicyChoice,
    PolicyName,
    PolicyPool,
    ShapeFacts,
    apply_house_policies,
    chooses_on,
    context_of,
    differ_on_basis,
    shape_facts,
)
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import (
    shape_part_datasets,
    shape_vocabulary,
    vocabulary_datasets,
)
from dfo_apis.search.families.values.measure_families import shape_family
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.spec.scope import Entry
from dfo_apis.search.reading.frame import Frame
from dfo_apis.search.reading.matches.qualifier_lookup import (
    BREAKDOWN_CONNECTIVES,
    BREAKDOWN_FILLER_NOUNS,
    match_source,
    normalize,
    plural_forms,
    row_system,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    QualifierMatch,
    QualifierTie,
    TextReading,
    breakdown_spans,
    read_by_vocabulary,
)
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.render.phrases.labels import humanize_ref
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import _UNSET, _QueryQualifiers
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    for_shape,
    merge_lists,
)
from dfo_apis.search.resolve.readings.place_spans import outside_places, place_spans, provider_texts
from dfo_apis.search.retrieval.clients.graph import family_ref
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

_SHARED_FIELDS = frozenset(
    {
        # The part's clients, sinks and request-wide data, which both runs read alike.
        "graph",
        "resolver",
        "admission",
        "llm",
        "binder",
        "sdmx",
        "emit",
        "materialise_graph",
        "materialise_sdmx",
        "rate_cache",
        "population_memo",
        "place_options_pool",
        "role_class_walks",
        "coverage",
        "pre_resolved",
        "request_catalogue",
        "measure_words",
        "opposite_labels",
        # The door's detection, recall's result and the UN leg's reads, which have their
        # clients and running reads.
        "detected",
        "rcl",
        "un_leg",
        "un_pool",
        # A memo keyed by each shape's identity (`ResolveState.held_codes_of`).
        "shape_held_codes",
        # Reads started for an answer, which have their tasks.
        "related_read",
        "related_reads",
        "alternates_presence",
        "countries_listing",
        "alternates_listing",
        "alternate_walks",
        "alternate_judges",
        "countries_listings",
        # What a fork of the pass shares with the part (`state_records._SHARED_ON_FORK`).
        "binding_elsewhere",
        "pre_election",
        "alternate_settles_entry",
    }
)
"""The fields of `ResolveState` a snapshot (`_saved`) shares with the state it was taken
of."""


# The fields of `ResolveState` a snapshot copies whole: what the part has read and decided,
# which a run may change in place. Every field is one of these, a shared one or the
# timings (`test_two_ended_menu.test_every_state_field_is_copied_or_shared`).
_COPIED_FIELDS = frozenset(
    [
        "variable",
        "entities",
        "date_request",
        "detect_query",
        "role_query",
        "entity_roles",
        "member_entities",
        "dropped_qualifier_phrases",
        "operations",
        "open_axes",
        "query_text",
        "sources_alone",
        "settled_measure_unnamed",
        "unclaimed",
        "qualifiers",
        "pac",
        "deadline",
        "entity_surfaces",
        "entity_words",
        "party_alias_spans",
        "variable_index",
        "include_option_coverage",
        "stream_slot_options",
        "include_observations",
        "stream_observations",
        "unit_text",
        "unit_text_best_effort",
        "door",
        "pool",
        "frame",
        "scope_selection",
        "reading",
        "minted",
        "warnings",
        "departure_facts",
        "family_total_absent",
        "var_usage",
        "walked",
        "force_single_shape_path",
        "bound_unit_outcome",
        "unit_facet_filter",
        "unit_request",
        "code_unit",
        "cluster_currency",
        "bound_facet_axes",
        "unit_request_basis",
        "unit_elected_selections",
        "recall_only_place_dcids",
        "place_sets",
        "party_sets",
        "party_words_off",
        "whole_sets",
        "whole_named",
        "whole_listed",
        "whole_listed_parties",
        "whole_misdirected",
        "shape_t0",
        "shapes_found",
        "role_bearing_outranks",
        "quantity_requirement",
        "share_spans_variable",
        "denominator_reads",
        "denominator_read_failure",
        "denominator_kinds",
        "stated_form",
        "named_denominator",
        "declared_names",
        "named_measures",
        "measure_verdicts",
        "eligible_shapes",
        "ranked_shapes",
        "capped_shapes",
        "basis_siblings",
        "bind_menu_size",
        "interpretations",
        "declined",
        "query_qualifier_matches",
        "pinned_part_matches",
        "variable_spans_by_vocabulary",
        "variable_spans_in_every_system",
        "variable_matched_qualifier_phrases",
        "scope",
        "source_code",
        "code_pinned",
        "scope_removed_readings",
        "scope_settled",
        "pin_scope",
        "query_qualifier_ties",
        "query_qualifier_readings",
        "unread_price_basis",
        "default_reading",
        "admitted_ties",
        "elected_tie_phrases",
        "measure_query_matches",
        "measure_qualifier_conflict_phrases",
        "satisfied_measure_phrases",
        "applied_dropped_qualifier_phrases",
        "admitted_qualifiers",
        "menu_choices",
        "bind_result",
        "bind_decision",
        "shape_draft",
        "menu_availability",
        "elected_index",
        "bindings",
        "stray_requirements",
        "reply_drafts",
        "stray_drafts",
        "breakdown",
        "breakdown_shape",
        "measure_dropped_axes",
        "measure_elected_partition",
        "measure_family",
        "text_recognized_properties",
        "grouped_properties",
        "measure_elected_properties",
        "defaulted_properties",
        "slot_defaults",
        "query_qualifiers",
        "would_refuse",
        "word_verdicts",
        "stated_word_ratings",
        "coverage_judged",
        "requirements",
        "exclusions",
        "judgement",
        "pinned_entity_dcids",
        "place",
        "places_bound",
        "unsettled_place",
        "node_admissions",
        "default_presence",
        "query_place_roles",
        "elected_place_roles",
        "alternate_place_roles",
        "unbindable_alternates",
        "status_plan",
        "open_measure_axes",
        "offer_bases",
        "direction_rivals",
        "undirected",
        "breakdown_rivals",
        "breakdown_truncated",
        "inferred_facts",
        "reelection_siblings",
        "reelection_warning",
        "alternate_plans",
        "alternate_settles",
        "read_empty",
        "replayed_index",
        "alternates_presence_failure",
        "unevaluated_alternates",
        "taker_stat_vars",
        "sibling_candidates",
        "mat_result",
        "quantity_refusal",
        "elected_has_data",
        "elected_coverage",
        "elected_headline",
        "elected_plan",
        "unit_coverage",
        "unit_gate_plan",
        "slots",
        "source_refs",
        "answer_facets",
        "slot_options",
        "inapplicable_slots",
        "unresolved_slots",
        "shape_model",
        "stat_vars",
        "entity_objects",
        "identity_entities",
    ]
)


def _saved(state: ResolveState) -> dict[str, object]:
    """Each field of `state` but its timings (`ResolveState.timing`), for `_rewind`, so the
    state it is rewound to contains the snapshot values, however a run
    changed it in place, as a region record written on the part's scope selection
    (`place_assignment._with_region_residuals`) changes it. The fields in `_COPIED_FIELDS` are
    deep copies in which the objects of every other field stay shared, and every other field
    is shared, a list or dict among them a copy. An unset field is `_UNSET`."""
    values = {f.name: getattr(state, f.name, _UNSET) for f in fields(state) if f.name != "timing"}
    memo = {id(value): value for name, value in values.items() if name not in _COPIED_FIELDS}
    saved: dict[str, object] = {}
    for name, value in values.items():
        if name in _COPIED_FIELDS:
            saved[name] = value if value is _UNSET else copy.deepcopy(value, memo)
        elif isinstance(value, list | dict):
            saved[name] = copy.copy(value)
        else:
            saved[name] = value
    return saved


def _rewind(state: ResolveState, saved: Mapping[str, object]) -> None:
    """Set each field of `state` back to its value in `saved` (`_saved`)."""
    for name, value in saved.items():
        if value is _UNSET:
            if hasattr(state, name):
                delattr(state, name)
        else:
            setattr(state, name, value)


def _house_picks(state: ResolveState) -> dict[FiveTuple, ShapeDraft]:
    """Each recalled five-tuple a house default dataset answers
    (`CodeIndex.house_defaults`), in recall order, with its first recalled shape; none when
    the first recalled shape for the part's leading reading does not come from a house default
    dataset (`_house_shapes_without_election`)."""
    index = get_index()
    house = frozenset(index.house_defaults().values())

    def five_tuple(shape: ShapeDraft) -> FiveTuple | None:
        family = shape_family(shape)
        if family is None or house.isdisjoint(shape_part_datasets(shape, index)):
            return None
        return family.five_tuple

    if not state.shapes_found or five_tuple(state.shapes_found[0]) is None:
        return {}
    picks: dict[FiveTuple, ShapeDraft] = {}
    for shape in state.shapes_found:
        if (key := five_tuple(shape)) is not None:
            picks.setdefault(key, shape)
    return picks


def _family_ref(shape: ShapeDraft) -> str | None:
    """The index family `shape` is built from (`shape_family`), named as recall names a
    basis sibling's families (`clients.graph.family_ref`), None for a shape the index does
    not include."""
    family = shape_family(shape)
    return family_ref(family) if family is not None else None


def _filter_admitted_matches(
    matches: tuple[QualifierMatch, ...], declared: set[str] | frozenset[str]
) -> tuple[QualifierMatch, ...]:
    """Keep matches on declared constraint properties."""
    return tuple(m for m in matches if m.code_system in declared)


@dataclass(frozen=True, slots=True)
class _SourceReadings:
    """Each text source read once in every code system and in each vocabulary
    (`qualifier_match.read_by_vocabulary`): the variable, then the query text when given,
    then each dropped phrase. The region path owns the first `owned`. The raw-text path
    owns the dropped phrases' warnings."""

    texts: tuple[TextReading, ...]
    owned: int

    @property
    def variable(self) -> TextReading:
        return self.texts[0]


def _read_sources(
    variable: str,
    dropped_qualifier_phrases: Sequence[str] = (),
    *,
    query_text: str | None = None,
    places: Iterable[str] = (),
    providers: Collection[str] = (),
    vocabularies: Iterable[frozenset[str]],
    datasets: Mapping[frozenset[str], Collection[str]] | None = None,
) -> _SourceReadings:
    """Read ``variable``, optional ``query_text`` and each dropped phrase separately, so a
    match cannot span sources, each in every one of `vocabularies`, binding codes within
    the rows of its `datasets` entry (`qualifier_match.read_by_vocabulary`). The query's
    reading has no code naming only some of the words of one of `places`, the part's
    place names, or all of the words of one of `providers`, those it directs to the origin
    end (`place_spans.outside_places`)."""
    texts = [variable, *([query_text] if query_text else []), *dropped_qualifier_phrases]
    read = read_by_vocabulary(
        texts,
        get_index(),
        get_measure_index(),
        vocabularies=vocabularies,
        datasets=datasets,
    )
    if query_text:
        spans = place_spans(query_text, places, providers=providers)
        read = (read[0], outside_places(read[1], spans), *read[2:])
    return _SourceReadings(texts=read, owned=1 + bool(query_text))


def _part_sources(
    state: ResolveState, shapes: Iterable[ShapeDraft], *, query_text: str | None
) -> _SourceReadings:
    """The part's texts read in every code system and in each vocabulary of `shapes`,
    each binding codes within the rows of its shapes' datasets (`vocabulary_datasets`,
    `_read_sources`): its variable, the raw query `query_text` with the part's places and
    providers, and its dropped phrases."""
    scopes = vocabulary_datasets(shapes)
    return _read_sources(
        state.variable,
        state.dropped_qualifier_phrases,
        query_text=query_text,
        places=state.entity_texts,
        providers=provider_texts(state),
        vocabularies=scopes,
        datasets=scopes,
    )


def _in_vocabulary(code_system: str, vocabulary: frozenset[str]) -> bool:
    """Whether a sidecar match or tie row on `code_system` belongs to `vocabulary`: a code
    system's row when the vocabulary has the system, a measure value always, as
    `qualifier_match.read_by_vocabulary` reads measure values in every vocabulary."""
    return code_system in vocabulary or code_system not in get_index().declarations


def _sidecar_ties(qualifiers: Sequence[CodedQualifier]) -> list[QualifierTie]:
    """Each sidecar span naming two or more ``CodeRow`` values, as a tie."""
    ties: list[QualifierTie] = []
    for coded in qualifiers:
        for span in coded.spans:
            if len(span.rows) < 2 or not all(isinstance(row, CodeRow) for row in span.rows):
                continue
            candidate_norm = normalize(span.matched_text)
            ties.append(
                QualifierTie(
                    matched_text=span.matched_text,
                    rows=tuple(
                        QualifierMatch(
                            code_system=row_system(row),
                            code_dcid=row.dcid,
                            label=row.label,
                            source=match_source(row, candidate_norm),
                            matched_text=span.matched_text,
                        )
                        for row in span.rows
                    ),
                )
            )
    return ties


def _unlocated(match: QualifierMatch) -> QualifierMatch:
    """`match` without offsets, for a match read from text other than the variable."""
    return replace(match, start=None, end=None)


def _match_query_qualifiers(
    sources: _SourceReadings,
    *,
    qualifiers: Sequence[CodedQualifier] | None = None,
    vocabularies: Iterable[frozenset[str]],
) -> _QueryQualifiers:
    """Collect raw qualifier matches and ties per vocabulary, and the phrases owned by this
    region path, from `sources` read in each of `vocabularies`.

    Return matches and ties before shape admission. The owned phrases are those any
    vocabulary matches or ties in the variable and query text, and the typed sidecar's;
    dropped phrases are left out because the raw-text path already owns their warnings.

    Sidecar matches and tie rows join each vocabulary that declares their system
    (`_in_vocabulary`). Matches deduplicate by ``(code_system, code_dcid)`` and ties by
    their row sets. A sidecar phrase stays owned even when its match is a duplicate. Full
    qualifier spans are collected separately.
    """
    sidecar_matches = [match for coded in qualifiers or () for match in coded.matches]
    sidecar_ties = _sidecar_ties(qualifiers or ())
    phrases = {normalize(match.matched_text) for match in sidecar_matches}
    phrases |= {normalize(tie.matched_text) for tie in sidecar_ties}
    matches: dict[frozenset[str], tuple[QualifierMatch, ...]] = {}
    ties: dict[frozenset[str], tuple[QualifierTie, ...]] = {}
    for vocabulary in dict.fromkeys(vocabularies):
        readings = [text.by_vocabulary[vocabulary] for text in sources.texts]
        for reading in readings[: sources.owned]:
            phrases.update(normalize(match.matched_text) for match in reading.matches)
            phrases.update(normalize(tie.matched_text) for tie in reading.ties)

        # Only the variable's matches keep their offsets (`QualifierMatch.start`).
        read_matches = readings[0].matches + tuple(
            _unlocated(match) for reading in readings[1:] for match in reading.matches
        )
        seen_codes = {(m.code_system, m.code_dcid) for m in read_matches}
        joined_matches: list[QualifierMatch] = []
        for match in sidecar_matches:
            key = (match.code_system, match.code_dcid)
            if key in seen_codes or not _in_vocabulary(match.code_system, vocabulary):
                continue
            seen_codes.add(key)
            joined_matches.append(match)
        matches[vocabulary] = read_matches + tuple(joined_matches)

        read_ties = readings[0].ties + tuple(
            replace(tie, rows=tuple(_unlocated(row) for row in tie.rows))
            for reading in readings[1:]
            for tie in reading.ties
        )
        seen_row_sets = {
            frozenset((row.code_system, row.code_dcid) for row in tie.rows) for tie in read_ties
        }
        joined_ties: list[QualifierTie] = []
        for tie in sidecar_ties:
            rows = tuple(row for row in tie.rows if _in_vocabulary(row.code_system, vocabulary))
            key = frozenset((row.code_system, row.code_dcid) for row in rows)
            if not rows or key in seen_row_sets:
                continue
            seen_row_sets.add(key)
            joined_ties.append(QualifierTie(matched_text=tie.matched_text, rows=rows))
        ties[vocabulary] = read_ties + tuple(joined_ties)
    return _QueryQualifiers(matches=matches, ties=ties, phrases=frozenset(phrases))


def _admit_qualifier_matches(
    shapes: list[ShapeDraft],
    matches: Mapping[frozenset[str], tuple[QualifierMatch, ...]],
    also: tuple[QualifierMatch, ...] = (),
) -> tuple[QualifierMatch, ...]:
    """Keep each candidate shape's matches (`for_shape`), with `also`, on the constraint
    properties that shape declares, merged in shape order (`merge_lists`).

    Election vetting narrows them to the chosen shape. The caller supplies the shared raw
    matches so each variable's text is recognised once per vocabulary.
    """
    return merge_lists(
        _filter_admitted_matches((*for_shape(matches, shape), *also), shape_vocabulary(shape))
        for shape in shapes
    )


# The connectives that ask for a slot's values side by side where the kind of question a
# part asks is read: the breakdown connectives and "per" ("aid per sector"). A slot names
# no base, so "per capita" names none.
_ASKED_BREAKDOWN_CONNECTIVES = (*BREAKDOWN_CONNECTIVES, ("per",))


def _asked_breakdown_properties(
    state: ResolveState,
    properties: Iterable[str],
    *,
    query_text: str | None,
) -> frozenset[str]:
    """The constraint properties among `properties` the part asks for as a breakdown,
    which make it the kind of question their code systems declare
    (`_HousePolicyStep.breakdowns`): for each of its breakdown phrases
    (`_asked_breakdown_words`), the property whose name words (`_property_name_words`)
    cover more of the phrase's words than any other's, none on a tie. "ODA to Kenya by
    sector", "aid to Uganda by purpose", "aid per sector" and "ODA to Kenya by CRS
    purpose" name the CRS purpose codes, the last by "CRS" and "purpose" against the
    "CRS" alone of each other CRS property; "by CRS" names a dataset, every CRS property
    alike, so none. `query_text` is the raw query (`ResolveState.query_text`)."""
    names = {prop: _property_name_words(prop) for prop in properties}
    return frozenset(
        prop
        for words in _asked_breakdown_words(state, query_text=query_text)
        if (prop := _breakdown_property(words, names)) is not None
    )


def _breakdown_property(
    words: AbstractSet[str], names: Mapping[str, AbstractSet[str]]
) -> str | None:
    """The property of `names`, each property's name words (`_property_name_words`), whose
    name covers more of a breakdown phrase's content words `words` than any other's, None
    on a tie or where no name covers a word."""
    covered = {prop: sum(_has_word(word, name) for word in words) for prop, name in names.items()}
    most = max(covered.values(), default=0)
    named = [prop for prop, count in covered.items() if count == most]
    return named[0] if most and len(named) == 1 else None


def _asked_breakdown_words(state: ResolveState, *, query_text: str | None) -> list[frozenset[str]]:
    """The content words of each phrase in which the part asks for the values of a slot
    side by side (`_asked_breakdown_properties`).

    A breakdown span of the variable, a dropped phrase or the raw query `query_text` is one
    (`qualifier_match.breakdown_spans`), since extraction can leave "by sector" out of
    every field it fills, and so is the phrase of an operation over a category, "Which
    sectors got the most aid". A slot noun no breakdown connective governs ("Kenya's
    private sector", "all sectors combined") is none, and nor is a negated span ("not by
    sector").

    Spans follow the rule role breakdowns follow (`entry.extraction_prep._breakdown_under`): an
    each or every span ("for each sector") asks for the breakdown under any operation, and
    a "by", "across" or "per" span only where no operation of the part but a rank runs and
    not over "all" members, since a total over every sector meets "total aid to Uganda
    across all sectors". An operation over a category asks for it when it ranks, or when
    its phrase is an each or every phrase, so a sum over the sectors asks for their
    total. The words are read once for each set of texts, operations and place names a
    part reads them over (`_breakdown_words`), however many shapes ask."""
    return list(
        _breakdown_words(
            tuple(
                text
                for text in (state.variable, *state.dropped_qualifier_phrases, query_text)
                if text
            ),
            tuple((op.verb, op.over, op.phrase) for op in state.operations),
            tuple(state.entity_texts),
        )
    )


@functools.lru_cache(maxsize=1024)
def _breakdown_words(
    texts: tuple[str, ...],
    operations: tuple[tuple[str, str | None, str], ...],
    entities: tuple[str, ...],
) -> tuple[frozenset[str], ...]:
    """The words of `_asked_breakdown_words` over `texts`, the operations' verbs, axes and
    phrases (`operations`) and the place names `entities`."""
    ranks_only = all(verb == "rank" for verb, _over, _phrase in operations)
    phrases = [
        _content_words(phrase)
        for verb, over, phrase in operations
        if over == "category" and (verb == "rank" or _names_each(phrase))
    ]
    spans = [
        frozenset(span.words)
        for text in dict.fromkeys(texts)
        for span in breakdown_spans(text, stops=entities, connectives=_ASKED_BREAKDOWN_CONNECTIVES)
        if not label_negated_in_text(span.phrase, text)
        and (_names_each(span.phrase) or (ranks_only and "all" not in _folded_words(span.phrase)))
    ]
    return (*phrases, *spans)


def _property_name_words(prop: str) -> frozenset[str]:
    """The content words naming constraint property `prop` in a question: its declared
    plain name (`CodeIndex.slot_plain_names`, or its code system's `plain_name`) and its
    dcid's words, so "sector", "CRS" and "purpose" name ``crsPurpose``."""
    index = get_index()
    declaration = index.declarations.get(prop)
    plain = index.slot_plain_names.get(prop) or (declaration.plain_name if declaration else "")
    return _content_words(plain) | _content_words(humanize_ref(prop, None))


def _slot_properties(shape: ShapeDraft) -> frozenset[str]:
    """The constraint properties `shape`'s slots key by."""
    return frozenset(slot.property_dcid for slot in shape.slot_keys if slot.property_dcid)


def _content_words(text: str) -> frozenset[str]:
    """The casefolded words of `text` less function words and filler nouns."""
    return frozenset(
        folded
        for token in word_tokens(text)
        if (folded := token.text.casefold()) not in FUNCTION_WORDS
        and folded not in BREAKDOWN_FILLER_NOUNS
    )


def _names_each(phrase: str) -> bool:
    """Whether `phrase` contains "each" or "every"."""
    return not {"each", "every"}.isdisjoint(_folded_words(phrase))


def _folded_words(phrase: str) -> frozenset[str]:
    """The casefolded words of `phrase`."""
    return frozenset(token.text.casefold() for token in word_tokens(phrase))


def _has_word(word: str, words: AbstractSet[str]) -> bool:
    """Whether `word` is one of `words`, singular or plural, in the forms
    `qualifier_lookup.names_plain_name` reads a name in (`plural_forms`)."""
    return any(word in plural_forms(name) for name in words)


@dataclass(frozen=True, slots=True)
class _BasisMove:
    """The house policies elected the basis sibling at `sibling`, which joined their pool
    beside the menu shape at `source`, both pool indices of `_HousePolicyStep`. The step
    judged the sibling against `drafts`, the binder's drafts on the menu shape at `pick`
    (`election.holds_mentioned_values`), and the move checks it against them again."""

    source: int
    sibling: int
    pick: int
    drafts: tuple[SlotBindingDraft, ...]


_ShapeRead = tuple[tuple[QualifierMatch, ...], tuple[QualifierTie, ...], tuple[QualifierTie, ...]]
"""A shape's admitted qualifiers, ties and unheld ties (`_shape_qualifiers`)."""


_STEP_POLICIES: tuple[PolicyName, ...] = tuple(p for p in POLICY_ORDER if p != "default_dataset")
"""The policies `_HousePolicyStep` runs: every house policy but ``default_dataset``. The
bind never chooses a dataset; the step after the election alone moves a part to the
dataset the house rule names (`_house_dataset_step`)."""


@dataclass(frozen=True, slots=True)
class _Seat:
    """The shape the part's election answers on, S of the house step (`_house_dataset_step`):
    the shape, its index on the part's menu (`ResolveState.capped_shapes`), on the binder's
    menu or seated after it, and its admitted qualifiers, ties and unheld ties
    (`_shape_qualifiers`). A basis sibling seated after the menu and a menu shape read
    alike."""

    shape: ShapeDraft
    index: int
    read: _ShapeRead


@dataclass(kw_only=True)
class _HousePolicyStep:
    """A part's house-policy step (`BindRequest.apply_policies`): the house policies over a
    binder's pool (`house_policy.apply_house_policies`), the pool's first index the binder's
    pick, read against the part's menu, frame, each shape's admitted qualifiers and
    availability, and the code index's house default datasets, with the binder's ratings of
    the pool shapes, its report of the pool shapes that have what it recognised on its
    pick, and the part's measure-basis entries (`basis_entries`), which win over the basis
    convention. `calls` counts the binder's calls. Each shape's facts are read once, when
    a pool first contains it, and the context once per pool, however often the binder asks
    `chooses_on`.

    `shapes` is the binder's menu (`ResolveState.capped_shapes`), which
    `admitted_qualifiers` and `availability` cover, and `siblings` the basis siblings it
    does not read (`ResolveState.basis_siblings`), at the pool indices after the menu. A
    sibling joins the pool after the binder's shapes beside the first pool shape built from
    one of its families (`ShapeDraft.basis_of`), its source, which the binder reports as
    recording what it recognised for its pick (`holds`). It then has that itself when it
    has the pick's drafts (`drafts`) as a menu shape does
    (`election.holds_mentioned_values`), and `read_sibling` reads its qualifiers and
    availability. If either `holds` or `drafts` is omitted, no sibling enters the pool. A sibling
    takes its source's rating and election probability. The binder reads a choice of its
    menu alone: a sibling the policies elect stands as its source, and the step records the
    move (`basis_move`) for the engine to answer on the sibling
    (`_answer_on_basis_sibling`). The choice drops no sibling and states the facts and the
    policies that set aside menu shapes.

    A menu shape the binder left out of its pool joins it when it differs from the pick on
    a basis measure axis alone (`_basis_variants`), so the declared preference on that
    axis (`house_policy` `declared_basis`) decides between the two whatever the binder
    scored them. `named_values` are the measure values the part's words name
    (`qualifier_match.measure_values_named`), which that policy reads. The part's words and the query's unclaimed stretches (`ResolveState.unclaimed`) name
    values that the policy reads. This also counts measure words the extraction leaves
    outside the variable. `breakdowns` maps menu indices to, the slot properties the
    part asks for as a breakdown of that shape (`_asked_breakdown_properties`), which the
    context reads as code systems the part names, so "ODA to Kenya by sector" is a sector
    question as "education aid to Kenya" is. The step runs every policy but the dataset
    the house rule names (`_STEP_POLICIES`), which the step after the election decides
    for every part, a code-pinned one among them (`_house_dataset_step`)."""

    shapes: Sequence[ShapeDraft]
    frame: Frame
    admitted_qualifiers: Sequence[Sequence[QualifierMatch]]
    availability: Sequence[bool | None]
    code_index: CodeIndex
    basis_entries: Sequence[Entry] = ()
    undirected_axis: RoleAxis | None = None
    siblings: Sequence[ShapeDraft] = ()
    read_sibling: Callable[[ShapeDraft], tuple[_ShapeRead, bool | None]] | None = None
    named_values: frozenset[str] = frozenset()
    breakdowns: Sequence[frozenset[str]] = ()
    calls: int = 0
    basis_move: _BasisMove | None = None
    sibling_reads: dict[int, tuple[_ShapeRead, bool | None]] = field(
        default_factory=dict, init=False, repr=False
    )
    _facts: dict[int, ShapeFacts] = field(default_factory=dict, init=False, repr=False)
    _families: dict[int, str | None] = field(default_factory=dict, init=False, repr=False)
    _contexts: dict[frozenset[int], Context] = field(default_factory=dict, init=False, repr=False)

    def __call__(
        self,
        pool: PolicyPool,
        *,
        ratings: Mapping[int, float] | None = None,
        holds: Mapping[int, bool] | None = None,
        drafts: Sequence[SlotBindingDraft] | None = None,
    ) -> PolicyChoice:
        self.calls += 1
        self.basis_move = None
        pick = pool.measuring[0]
        drafted = drafts or ()
        kept = tuple(pool.measuring)
        joined: dict[int, int] = {}
        variants: tuple[int, ...] = ()
        if holds is not None and drafts is not None:
            joined = self._joining(kept, holds)
            variants = self._basis_variants(pool.measuring)
            holds = {
                **holds,
                **{
                    k: holds_mentioned_values(self.shapes[pick], self.shape(k), drafts)
                    for k in (*joined, *variants)
                },
            }

        def beside(values: Mapping[int, float] | None) -> Mapping[int, float] | None:
            if values is None:
                return None
            return {**values, **{k: values[i] for k, i in joined.items() if i in values}}

        measuring = (*kept, *variants, *joined)
        choice = apply_house_policies(
            self._facts_of(measuring),
            PolicyPool(measuring=measuring, election=beside(pool.election)),
            self._context(measuring),
            chosen=pick,
            ratings=beside(ratings),
            holds=holds,
            reported=range(self.menu),
            policies=_STEP_POLICIES,
        )
        survivor = choice.survivor
        if survivor in joined:
            self.basis_move = _BasisMove(
                source=joined[survivor], sibling=survivor, pick=pick, drafts=tuple(drafted)
            )
            survivor = joined[survivor]
        return PolicyChoice(
            survivor=survivor,
            fired=choice.fired,
            dropped=frozenset(i for i in choice.dropped if i < self.menu and i != survivor),
            facts=choice.facts,
        )

    @property
    def menu(self) -> int:
        """How many shapes the binder reads, the first pool index of a sibling."""
        return len(self.shapes)

    def shape(self, index: int) -> ShapeDraft:
        """The menu shape or sibling at pool index `index`."""
        return self.shapes[index] if index < self.menu else self.siblings[index - self.menu]

    def chooses_on(
        self, indices: Sequence[int], axis: str, *, policies: Sequence[PolicyName] | None = None
    ) -> bool:
        """Whether one of `policies` would choose on measure axis `axis` among the menu
        shapes at `indices` (`house_policy.chooses_on`). Not a call of the step."""
        return chooses_on(
            self._facts_of(indices),
            self._context(indices),
            axis,
            policies=_STEP_POLICIES if policies is None else policies,
        )

    def _joining(self, pool: Sequence[int], holds: Mapping[int, bool]) -> dict[int, int]:
        """Each sibling that joins `pool`, by pool index, with its source: the first pool
        shape built from one of its families, which it joins only when that shape represents
        (`holds`, which the pick, `pool`'s first index, does by definition, and a shape it
        leaves out does not). Reads each joining sibling once."""
        joined: dict[int, int] = {}
        for k, sibling in enumerate(self.siblings, start=self.menu):
            source = next((i for i in pool if self._family(i) in sibling.basis_of), None)
            if source is None or not (source == pool[0] or holds.get(source, False)):
                continue
            if k not in self.sibling_reads and self.read_sibling is not None:
                self.sibling_reads[k] = self.read_sibling(sibling)
            joined[k] = source
        return joined

    def _basis_variants(self, pool: Sequence[int]) -> tuple[int, ...]:
        """The menu shapes outside `pool` that differ from its first index, the pick, on a
        basis measure axis alone (`house_policy.differ_on_basis`), state its denominator
        and admit the qualifiers it admits."""
        pick = pool[0]
        facts = self._facts_of(range(self.menu))
        admitted = {(m.code_system, m.code_dcid) for m in self.qualifiers_of(pick)}
        denominator = stated_reading(self.shapes[pick]).denominator
        return tuple(
            k
            for k in range(self.menu)
            if k not in pool
            and differ_on_basis(facts[pick], facts[k]) is not None
            and stated_reading(self.shapes[k]).denominator == denominator
            and {(m.code_system, m.code_dcid) for m in self.qualifiers_of(k)} == admitted
        )

    def _family(self, index: int) -> str | None:
        if index not in self._families:
            self._families[index] = _family_ref(self.shapes[index])
        return self._families[index]

    def qualifiers_of(self, index: int) -> Sequence[QualifierMatch]:
        """The admitted qualifiers of the shape at `index`, none for a sibling not read."""
        if index < self.menu:
            return self.admitted_qualifiers[index] if self.admitted_qualifiers else ()
        read = self.sibling_reads.get(index)
        return read[0][0] if read is not None else ()

    def _available(self, index: int) -> bool | None:
        if not self.availability:
            return None
        if index < self.menu:
            return self.availability[index]
        read = self.sibling_reads.get(index)
        return read[1] if read is not None else None

    def _facts_of(self, indices: Sequence[int]) -> tuple[ShapeFacts, ...]:
        unread = [i for i in dict.fromkeys(indices) if i not in self._facts]
        if unread:
            shapes = [*self.shapes, *self.siblings]
            availability = [self._available(i) for i in range(len(shapes))]
            facts = shape_facts(shapes, availability, unread, code_index=self.code_index)
            self._facts.update((f.index, f) for f in facts)
        return tuple(self._facts[i] for i in indices)

    def wanted_dataset(
        self,
        seat: _Seat,
        beside: Sequence[str],
        *,
        breakdowns: Collection[str] = (),
        menu: Sequence[int] = (),
    ) -> str | None:
        """The dataset the house rule names for the part over `seat`, the shape its
        election answers on, and the binder's menu shapes at `menu` were the datasets
        `beside` to answer it too, with `breakdowns` the slot properties the part asks for
        as a breakdown of their shapes (`Context.wanted_dataset`), so a basis convention
        row, a breakdown of theirs or a code admitted on a menu shape applies as it would
        with their shapes in the pool. A seat after the binder's menu reads
        qualifiers (`_Seat.read`), as a menu seat does. Not a call of the step."""
        menu = [i for i in dict.fromkeys(menu) if i != seat.index]
        (own,) = shape_facts([seat.shape], [], [0], code_index=self.code_index)
        datasets = (*own.datasets, *(d for f in self._facts_of(menu) for d in f.datasets), *beside)
        asked = frozenset(breakdowns).union(
            *(self.breakdowns[i] for i in (seat.index, *menu) if i < len(self.breakdowns))
        )
        return context_of(
            self.frame,
            [seat.read[0], *(self.qualifiers_of(i) for i in menu)],
            range(len(menu) + 1),
            wanted_datasets=self.code_index.house_defaults(),
            case_systems=self.code_index.house_case_systems(),
            pool_datasets=tuple(dict.fromkeys(datasets)),
            basis_entries=self.basis_entries,
            undirected_axis=self.undirected_axis,
            named_values=self.named_values,
            breakdown_systems=asked,
        ).wanted_dataset

    def _context(self, pool: Sequence[int]) -> Context:
        """The context over `pool`, which reads the pool as a set."""
        key = frozenset(pool)
        if key not in self._contexts:
            self._contexts[key] = self._context_over(
                pool, tuple(dict.fromkeys(d for f in self._facts_of(pool) for d in f.datasets))
            )
        return self._contexts[key]

    def _context_over(self, pool: Sequence[int], datasets: Sequence[str]) -> Context:
        """The context over `pool`, answered from `datasets` (`house_policy.context_of`)."""
        return context_of(
            self.frame,
            [self.qualifiers_of(i) for i in range(max(pool) + 1)],
            pool,
            wanted_datasets=self.code_index.house_defaults(),
            case_systems=self.code_index.house_case_systems(),
            pool_datasets=datasets,
            basis_entries=self.basis_entries,
            undirected_axis=self.undirected_axis,
            named_values=self.named_values,
            breakdown_systems=frozenset().union(
                *(self.breakdowns[i] for i in pool if i < len(self.breakdowns))
            ),
        )
