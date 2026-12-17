from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import date
from typing import NamedTuple

from dfo_apis.search.binding.bind import CandidateMenu
from dfo_apis.search.binding.bind_repair import label_has_negated_occurrence
from dfo_apis.search.families.series.facts import read_constraints, read_five_tuple, read_name
from dfo_apis.search.families.shape import ShapeDraft, role_names_by_axis
from dfo_apis.search.families.values.bound_values import (
    five_tuple_member_facts,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import shape_vocabulary
from dfo_apis.search.families.values.measure_families import shape_five_tuple
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    held_family_exact,
    shape_constraint_values,
)
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.qualifier_lookup import (
    CONNECTIVES,
    UNION_CONNECTIVES,
    QualifierSpan,
    normalize,
    ranges_overlap,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    measure_value_names,
    token_occurrences,
)
from dfo_apis.search.reading.matches.quantity import PER_HEAD_RATE_BASE_RE, names_only_form
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.reading.words.time_bind import parse_time_text
from dfo_apis.search.render.phrases.labels import humanize_ref
from dfo_apis.search.resolve.election.rank_bind.house_shapes import (
    _binding_elsewhere,
    _counted_nouns,
    _holds_word,
    _label_words,
    _member_names,
    _series_words,
    _shape_measure_words,
)
from dfo_apis.search.resolve.election.rank_bind.qualifier_admission import (
    _SKIPPED_NEIGHBOURS,
    _TRANSPARENT_NEIGHBOUR_GAPS,
    _Combination,
    _conversational_words,
    _RangeReader,
    _Reading,
    _UnreadWords,
    _WordReader,
)
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import (
    _casefolded_words,
    _entity_spans,
)
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    Requirement,
    ValueRule,
    for_shape,
    unapplied_departure,
)
from dfo_apis.search.resolve.places.place_roles import placed_roles
from dfo_apis.search.resolve.readings.qualifier_readings import answer_reads_measure
from dfo_apis.search.retrieval.materialise.results import Materialised, NoDataDraft
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.five_tuples import fold_word
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow, MeasureIndex, MeasureValueRow
from dfo_data_tools.indexes.code_index.tokens import Token, tokenize, word_tokens
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text


def _code_span_reach(
    tokens: Sequence[Token], span: QualifierSpan
) -> tuple[int, int, QualifierSpan]:
    """The character range `span` reads in `tokens`: the span, widened over each run of
    adjacent words on either side that appear in the casefolded label or a synonym of every code row
    in the span. Function words and connectives do not widen it, so the
    reach stops at "and" or "excluding" and joins no span to its neighbour."""
    named = [
        _casefolded_words(" ".join((row.label, *row.synonyms)))
        for row in span.rows
        if isinstance(row, CodeRow)
    ]
    words = frozenset.intersection(*named) - FUNCTION_WORDS - CONNECTIVES if named else frozenset()

    def widens(position: int) -> bool:
        token = tokens[position]
        return token.kind == "word" and token.text.casefold() in words

    first = next(position for position, token in enumerate(tokens) if token.end > span.start)
    last = max(position for position, token in enumerate(tokens) if token.start < span.end)
    while first > 0 and widens(first - 1):
        first -= 1
    while last + 1 < len(tokens) and widens(last + 1):
        last += 1
    return tokens[first].start, tokens[last].end, span


def _unread_runs(
    variable: str,
    tokens: Sequence[Token],
    code_spans: Sequence[QualifierSpan],
    ranges: Sequence[_RangeReader],
    words: Sequence[_WordReader],
) -> _Reading:
    """The runs of the variable's words that no reader in `ranges` or `words` and no
    connective between two of `code_spans` covers, and no date phrase forms
    (`time_bind.parse_time_text`), with the code spans beside each (`_UnreadWords`), and
    each word's verdict (`_Reading`). A run is adjacent words with no separator between
    them. Its neighbours lie past the amount words, data words and flow verbs beside it,
    so "maternal" in "maternal data ODA" and "water" in "water spending ODA" lie beside
    "ODA".

    A code span reaches over adjacent words that occur in the label or a synonym of every
    code it names (`_code_span_reach`), so they are read and the span's neighbours
    lie past them. "multilateral" beside "imputed", DAC2a aid type 106 "imputed
    multilateral ODA", is read, and "grants" in "imputed multilateral grants" lies beside
    the span."""
    reach = [_code_span_reach(tokens, span) for span in code_spans]

    def code_span_at(position: int) -> QualifierSpan | None:
        if not 0 <= position < len(tokens):
            return None
        token = tokens[position]
        return next(
            (span for start, end, span in reach if start <= token.start and token.end <= end),
            None,
        )

    def reader_of(position: int) -> str | None:
        token = tokens[position]
        for name, read in ranges:
            if any(start <= token.start and token.end <= end for start, end in read):
                return name
        if code_span_at(position) is not None:
            return "code"
        word = token.text.casefold()
        for name, reads in words:
            if reads(word):
                return name
        if (
            word in CONNECTIVES
            and code_span_at(position - 1) is not None
            and code_span_at(position + 1) is not None
        ):
            return "connective"
        return None

    def joined(position: int, step: int) -> QualifierSpan | None:
        """The code span a union connective at `position` joins the run to, reading away
        from the run by `step`."""
        if not 0 <= position < len(tokens):
            return None
        if tokens[position].text.casefold() not in UNION_CONNECTIVES:
            return None
        return code_span_at(position + step)

    def neighbour(position: int, step: int) -> int:
        """The position of the first token from `position` by `step` that is not a skipped
        word outside a code span. "maternal" in "ODA for maternal care" lies beside
        "ODA", while "and" in "girls and health" stays the token beside "girls"."""
        skipped = _SKIPPED_NEIGHBOURS - (_TRANSPARENT_NEIGHBOUR_GAPS if step > 0 else frozenset())
        position += step
        while (
            0 <= position < len(tokens)
            and tokens[position].kind == "word"
            and code_span_at(position) is None
            and tokens[position].text.casefold() in skipped
        ):
            position += step
        return position

    verdicts: dict[int, str] = {}
    runs: list[tuple[int, int]] = []
    for position, token in enumerate(tokens):
        if token.kind != "word":
            continue
        if (reader := reader_of(position)) is not None:
            verdicts[position] = reader
            continue
        if runs and runs[-1][1] == position - 1:
            runs[-1] = (runs[-1][0], position)
        else:
            runs.append((position, position))

    current_year = date.today().year
    unread: list[_UnreadWords] = []
    for first, last in runs:
        dates, warning = parse_time_text(
            variable[tokens[first].start : tokens[last].end], current_year=current_year
        )
        read_as_date = bool(dates) and warning is None
        for position in range(first, last + 1):
            if tokens[position].kind == "word":
                verdicts[position] = "date" if read_as_date else "unread"
        if read_as_date:
            continue
        before, after = neighbour(first, -1), neighbour(last, 1)
        adjacent = tuple(span for span in (code_span_at(before), code_span_at(after)) if span)
        joined_spans = tuple(span for span in (joined(before, -1), joined(after, 1)) if span)
        unread.append(_UnreadWords(first, last, adjacent, joined_spans))
    return _Reading(unread, verdicts)


def _candidate_menus(state: ResolveState, shape: ShapeDraft) -> tuple[CandidateMenu, ...]:
    """The candidate menu of each phrase of the variable `shape`'s reading leaves partly
    unread, in query order. A menu lists what the bind model may read the phrase as.

    The phrase's unread words are a run beside a code span `_unread_runs` finds, read
    before any bind output exists by the spans of the shape's reading, the part's entity
    texts, the ranges naming a party the part binds (`ResolveState.party_alias_spans`), the words
    `_conversational_words` accepts for `shape`, a connective between two code spans and a
    date phrase. A code term read in every code system together that names a code another
    shape the part recalled binds (`ResolveState.shapes_found`, before a named dataset
    narrows them), one declaring the code's system whose family contains it
    (`ResolveState.held_codes_of`), is read too, and `shape` leaves its words to the
    coverage rule. A shape only opt-in tables publish binds nothing elsewhere when the part
    cannot answer from it (`_binding_elsewhere`): "culture" in "culture ODA" is purpose
    16066, which appears only in IATI rows, and with IATI left unasked a CRS shape keeps its
    menu for "culture". "imputed" in "imputed education aid" is DAC2a aid type 106, which
    the imputed multilateral shape binds. This excludes "imputed student
    cost" from the CRS menu. "multilateral" in "multilateral ODA", DAC1 aid type 2000, stays an
    unavailable term on a part naming the CRS. "ODA loans" is DAC2a aid type 218, and
    with no recalled shape matching it, "loans" retains its menu, which offers type of
    finance 420. "population", type of finance 4, binds on no shape and keeps its menu.
    Its candidates are `CodeIndex.candidate_codes` over the run's words, with
    the words of the code terms beside it as context and their codes as seeds, in the code
    systems `shape` declares, less the codes absent from its family
    (`ResolveState.held_codes_of`). The candidate test follows the index's bounded menu, so a
    shape whose family includes fewer codes is offered a subset of the same menu. A phrase has a menu
    only when one of its matching codes is a lexical hit, sharing a word of the run: no CRS
    purpose shares "maternal", so "maternal health" is read as it is with no menu. A code
    system keeps its candidates when it has one other than the seeds.

    The phrase spans its run and each code term beside it whose code system kept its
    candidates. "infant health" is "infant" beside "health", and its menu offers the hit
    12240, then 120 and the relatives of each. "contraceptive services ODA" leaves "ODA"
    outside the phrase "contraceptive services", whose menu leads with 13030, since the menu
    does not offer any flow type but ODA itself. "population policies and reproductive health" contains
    the phrase "population policies", which "and" joins to 130.

    A shape the query's places do not bind to (`placed_roles` refuses) has no menu. It
    refuses whatever the model binds on it, and a menu would lift it in the model's
    election: on `"how much do African countries spend on their own health care?"` the CRS
    flow shape, which takes "African countries" in no role, would offer "general
    government and civil society support" for "domestic general government health", and
    the model would elect it over the expenditure measure that answers.
    """
    if isinstance(placed_roles(state, shape).assignment, str):
        return ()
    index = get_index()
    variable = state.variable
    tokens = tokenize(variable)
    spans = for_shape(state.variable_spans_by_vocabulary, shape)
    code_spans = [span for span in spans if any(isinstance(row, CodeRow) for row in span.rows)]
    read = [(span.start, span.end) for span in spans]
    read += [
        occurrence for text in state.entity_texts for occurrence in token_occurrences(tokens, text)
    ]
    read += state.party_alias_spans
    others = [other for other in _binding_elsewhere(state) if other.shape_id != shape.shape_id]

    def bound_elsewhere(row: CodeRow) -> bool:
        return any(
            row.code_system in shape_vocabulary(other)
            and state.held_codes_of(other)(_code_match(row))
            for other in others
        )

    read += [
        (span.start, span.end)
        for span in state.variable_spans_in_every_system
        if any(isinstance(row, CodeRow) and bound_elsewhere(row) for row in span.rows)
    ]
    reading = _unread_runs(
        variable,
        tokens,
        code_spans,
        [("reading", read)],
        [("conversational", _conversational_words(state, index, shape))],
    )
    runs = [run for run in reading.runs if run.adjacent or run.joined]
    vocabulary = shape_vocabulary(shape)
    holds = state.held_codes_of(shape)
    menus: list[CandidateMenu] = []
    for run in runs:
        context = [
            word.text
            for span in run.adjacent
            for word in word_tokens(span.matched_text)
            if word.text.casefold() not in FUNCTION_WORDS
        ]
        seeds = tuple(
            dict.fromkeys(
                row.dcid for span in run.adjacent for row in span.rows if isinstance(row, CodeRow)
            )
        )
        menu = index.candidate_codes(
            (tokens[position].text for position in range(run.first, run.last + 1)),
            code_systems=vocabulary,
            context=context,
            seeds=seeds,
        )
        offered = [
            row
            for dcid in menu.codes
            if (row := index.code_by_dcid(dcid)) is not None and holds(_code_match(row))
        ]
        if not any(row.dcid in menu.hits for row in offered):
            continue
        systems = {row.code_system for row in offered if row.dcid not in seeds}
        inside = [
            span
            for span in run.adjacent
            if any(isinstance(row, CodeRow) and row.code_system in systems for row in span.rows)
        ]
        start = min([tokens[run.first].start, *(span.start for span in inside)])
        end = max([tokens[run.last].end, *(span.end for span in inside)])
        candidates = tuple(row for row in offered if row.code_system in systems)
        menus.append(
            CandidateMenu(
                text=variable[start:end],
                start=start,
                end=end,
                candidates=candidates,
                hits=tuple(row.dcid for row in candidates if row.dcid in menu.hits),
            )
        )
    return tuple(menus)


def _code_match(row: CodeRow, menu: CandidateMenu | None = None) -> QualifierMatch:
    """The code `row` as a match: located at `menu`'s phrase, which a model choice from that
    menu reads, or unlocated, for the code-candidate test. Its source is the code's label."""
    return QualifierMatch(
        code_system=row.code_system,
        code_dcid=row.dcid,
        label=row.label,
        source="label",
        matched_text=menu.text if menu is not None else row.label,
        start=menu.start if menu is not None else None,
        end=menu.end if menu is not None else None,
    )


def _menu_choices(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    *,
    terms: Sequence[QualifierMatch],
) -> tuple[QualifierMatch, ...]:
    """The codes `bindings` bind that the bind model chose from a candidate menu of `shape`
    (`_candidate_menus`) and that read its phrase, each as a match located at the phrase,
    in binding order.

    A code is chosen only on the code system its binding names and on exactly one of the
    menus. A code on two menus belongs to neither. Every menu code belongs to the family of a `shape` in the menu. A chosen code reads its phrase only when it is a lexical hit of the menu
    (`CandidateMenu.hits`) or a descendant of one. Vetting then forces it in place of the
    terms inside the phrase on its code system (`_force_qualifier_bindings`), and the part
    records the phrase with evidence ``"model"`` (`_model_records`). The terms' codes themselves,
    the ancestors of hits and the children of the terms' codes read nothing, so the terms
    force as they would with no menu, so 121 chosen for "infant health", whose menu's one
    hit is 12240, leaves "health" to bind 120.

    A chosen hit reads the phrase as the furthest of its ancestors among the menu's hits
    whose label or synonyms share every word of the phrase its share
    (`_broadest_reading`), because the phrase names no narrower kind than that ancestor.

    A choice refines the terms of `terms` inside its phrase on its code system. It reads
    the phrase only when, for each such term, its code is the term's code or lies under it,
    or its label or a synonym has every content word of the term (`_holds_every_word`).
    41081, "environmental education and training", chosen for
    "environment education" reads the phrase in place of 110, the code "education" names,
    though it lies under 410. 15180, "ending violence against women and girls", chosen for
    "girls education" reads nothing, because it lies outside 110 and has no "education",
    so "education" keeps 110 and "girls" stays unread.
    """
    menus = _candidate_menus(state, shape)
    if not menus:
        return ()
    index = get_index()
    chosen: list[QualifierMatch] = []
    for binding in bindings:
        if binding.kind not in ("value", "set") or binding.property_dcid is None:
            continue
        for dcid in binding.value_dcids:
            offering = [
                (menu, row) for menu in menus for row in menu.candidates if row.dcid == dcid
            ]
            if len(offering) != 1:
                continue
            menu, row = offering[0]
            if row.code_system != binding.property_dcid:
                continue
            if not any(dcid in index.descendants(hit) for hit in menu.hits):
                continue
            match = _code_match(_broadest_reading(row, menu, index), menu)
            if not all(
                match.code_dcid in index.descendants(term.code_dcid)
                or _holds_every_word(index, match.code_dcid, term.matched_text)
                for term in terms
                if _reads_in_place_of(match, term)
            ):
                continue
            if match not in chosen:
                chosen.append(match)
    return tuple(chosen)


def _holds_every_word(index: CodeIndex, dcid: str, text: str) -> bool:
    """Whether the label or a synonym of the code `dcid` has every content word of
    `text`, less `FUNCTION_WORDS`, compared as `CodeIndex.words_shared` compares them."""
    words = [word.text for word in word_tokens(text) if word.text.casefold() not in FUNCTION_WORDS]
    return bool(words) and all(index.words_shared(dcid, [word]) for word in words)


def _broadest_reading(row: CodeRow, menu: CandidateMenu, index: CodeIndex) -> CodeRow:
    """The code a choice of `row` from `menu` reads the phrase as: the furthest ancestor of
    `row` among the menu's hits whose label or synonyms share every word of the phrase that
    `row`'s share (`CodeIndex.words_shared`), else `row`. A code outside the hits, the
    model's refinement below one, is itself.

    Type of finance 420 (synonym "loan instrument") and its child 421 ("standard loan")
    share only "loans" with "education loans", so 421 chosen reads as 420. The phrase
    names no kind of loan.
    """
    if row.dcid not in menu.hits:
        return row
    words = [word.text for word in word_tokens(menu.text)]
    shared = index.words_shared(row.dcid, words)
    broadest = row
    for hit in menu.hits:
        if (
            hit != broadest.dcid
            and broadest.dcid in index.descendants(hit)
            and shared <= index.words_shared(hit, words)
            and (ancestor := index.code_by_dcid(hit)) is not None
        ):
            broadest = ancestor
    return broadest


def _unchosen_matches(
    matches: Sequence[QualifierMatch], chosen: Sequence[QualifierMatch]
) -> tuple[QualifierMatch, ...]:
    """`matches` less each term a code in `chosen` (`_menu_choices`) reads in place of
    (`_reads_in_place_of`)."""
    return tuple(
        match
        for match in matches
        if not any(_reads_in_place_of(choice, match) for choice in chosen)
    )


def _reads_in_place_of(choice: QualifierMatch, term: QualifierMatch) -> bool:
    """Whether the menu choice `choice` reads in place of `term`: a term on the choice's
    code system inside the choice's phrase."""
    return (
        term.code_system == choice.code_system
        and term.start is not None
        and term.end is not None
        and choice.start is not None
        and choice.end is not None
        and choice.start <= term.start
        and term.end <= choice.end
    )


def _chosen_spans(state: ResolveState, index: CodeIndex) -> list[QualifierSpan]:
    """Each phrase a menu choice reads (`ResolveState.menu_choices`) as a span naming the
    chosen code."""
    return [
        QualifierSpan(
            matched_text=choice.matched_text, start=choice.start, end=choice.end, rows=(row,)
        )
        for choice in state.menu_choices
        if choice.start is not None
        and choice.end is not None
        and (row := index.code_by_dcid(choice.code_dcid)) is not None
    ]


class _CoverageReading(NamedTuple):
    """The coverage rule's records (`_coverage_records`) and each word of the variable
    with its verdict, in query order (`_coverage_reading`)."""

    records: list[ResolvedQualifier]
    verdicts: tuple[tuple[str, str], ...]


def _uncarried_measure_words(
    state: ResolveState, tokens: Sequence[Token]
) -> dict[int, tuple[GraphRef, ...]]:
    """The matchable measure values each word of the variable, whose tokens are `tokens`,
    names that the answer over the elected shape and the final bindings does not include
    (`answer_reads_measure`), by token position. Only a shape the measure index describes,
    one whose answer includes a value of its population type axis (the financial flow, the
    financial obligation), has rival measure values to name, so on any other a word names
    none.

    A word names a value when every name of its reading contains it, folded as the code index
    folds words (`fold_word`): the label and each synonym of the value and of each alias of
    it (`MeasureIndex.reading_set`). No span of the variable may name the value. "mobilised"
    names `amountMobilised`, "amount mobilised", "amounts mobilised from the private sector"
    and "private finance mobilised", where "private" and "finance" name nothing, and
    "inflation" names no `RealValue`, which "real terms" names beside its alias "inflation
    adjusted". A function word names none, and neither does a word inside a span of the
    variable read in every code system together, which is that span's
    (`ResolveState.variable_spans_in_every_system`), nor a word of a name of a measure value
    the answer includes, matchable or not: "financial" on a shape whose population type is
    the financial flow names no financial obligation."""
    measure_index = get_measure_index()
    shape, bindings = state.shape_draft, state.bindings
    spans = state.variable_spans_in_every_system
    spanned = frozenset().union(
        *(
            measure_index.reading_set(row.dcid)
            for span in spans
            for row in span.rows
            if isinstance(row, MeasureValueRow)
        )
    )
    described = False
    carried: set[str] = set()
    named: dict[str, list[GraphRef]] = {}
    for value in measure_index.values:
        if value.same_reading_as is not None:
            continue
        names = [set(name) for name in measure_value_names(measure_index, value.dcid)]
        match = QualifierMatch(
            code_system=value.axis,
            code_dcid=value.dcid,
            label=value.label,
            source="label",
            matched_text=value.label,
        )
        if answer_reads_measure(shape, match, bindings):
            described |= value.axis == "populationType"
            carried.update(*names)
        elif value.matchable and value.dcid not in spanned:
            for word in set.intersection(*names):
                named.setdefault(word, []).append(GraphRef(ref=value.dcid, label=value.label))
    if not described:
        return {}
    return {
        position: tuple(values)
        for position, token in enumerate(tokens)
        if token.kind == "word"
        and token.text.casefold() not in FUNCTION_WORDS
        and not any(span.start <= token.start and token.end <= span.end for span in spans)
        and (word := fold_word(token.text)) not in carried
        and (values := named.get(word))
    }


def _run_measure_values(
    measure_values: Mapping[int, Sequence[GraphRef]], first: int, last: int
) -> list[GraphRef]:
    """The measure values the words at token positions `first`..`last` name
    (`_uncarried_measure_words`), once each, in query order."""
    values = {
        ref.ref: ref
        for position in range(first, last + 1)
        for ref in measure_values.get(position, ())
    }
    return list(values.values())


def _occurrences(tokens: Sequence[Token], texts: Iterable[str | None]) -> list[tuple[int, int]]:
    """The character range of each occurrence among `tokens` of each text of `texts`
    (`qualifier_match.token_occurrences`), skipping an empty or absent one."""
    return [occurrence for text in texts if text for occurrence in token_occurrences(tokens, text)]


def _resolved_name_words(state: ResolveState, index: CodeIndex) -> tuple[str, ...]:
    """The content words, less `FUNCTION_WORDS`, of each text naming an entity the part
    resolved (`ResolveState.place_sets`) and of the request's words for it, that no
    qualifier or measure vocabulary reads (`_vocabulary_reads`). The variable can name the
    entity by one of them ("Gates funding" beside "Bill & Melinda Gates Foundation"), which
    then reads as the entity without a rating for its fit with the measure. A word a
    vocabulary reads can state a separate restriction wherever it appears ("women" beside
    "UN Women", "malaria" beside the Global Fund, "climate" beside the Green Climate Fund),
    so it stays rated outside the entity's text."""
    texts = (*state.place_sets, *(state.entity_words.get(name, "") for name in state.place_sets))
    reads = _vocabulary_reads(index, get_measure_index())
    return tuple(
        dict.fromkeys(
            word.text
            for text in texts
            for word in word_tokens(text)
            if word.text.casefold() not in FUNCTION_WORDS and not reads(word.text)
        )
    )


def _vocabulary_reads(index: CodeIndex, measure_index: MeasureIndex) -> Callable[[str], bool]:
    """Whether a word is one a qualifier or measure vocabulary reads: a word of the label or
    a synonym of a code (`CodeIndex.names_word`), or of a matchable measure value's label,
    synonyms or short name, or of a measure partition label or noun, folded alike
    (`fold_word`)."""
    words = _measure_words(measure_index)
    return lambda word: index.names_word(word) or fold_word(word) in words


# The last measure index `_measure_words` read and its words, one entry, replaced when a
# request reads another release's index. `MeasureIndex` is a slotted dataclass, so
# `per_index`'s weak finaliser cannot key on it.
_MEASURE_WORDS: dict[str, tuple[MeasureIndex, frozenset[str]]] = {}


def _measure_words(measure_index: MeasureIndex) -> frozenset[str]:
    """The folded words of each matchable measure value's label, synonyms and short name,
    and of each partition label and noun of `measure_index`, built once per index."""
    cached = _MEASURE_WORDS.get("last")
    if cached is not None and cached[0] is measure_index:
        return cached[1]
    texts = [
        *(
            text
            for row in measure_index.values
            if row.matchable
            for text in (row.label, *row.synonyms, row.short_name)
            if text
        ),
        *(label.label for label in (*measure_index.partition_labels, *measure_index.nouns)),
    ]
    words = frozenset(fold_word(word.text) for text in texts for word in word_tokens(text))
    _MEASURE_WORDS["last"] = (measure_index, words)
    return words


class _FreeReaders(NamedTuple):
    """The readers of the variable's words on one shape that read no binding
    (`_free_readers`), each under the name its verdict gives the words it reads."""

    reading: _RangeReader
    entity: _RangeReader
    operation: _RangeReader
    unit: _RangeReader
    source_code: _RangeReader
    form: _RangeReader
    base: _RangeReader
    conversational: _WordReader
    count: _WordReader
    role: _WordReader


def _free_readers(
    state: ResolveState,
    shape: ShapeDraft,
    tokens: Sequence[Token],
    spans: Sequence[QualifierSpan],
    index: CodeIndex,
) -> _FreeReaders:
    """The readers of the variable's words, `tokens`, that read neither a binding nor the
    bind's reply, on `shape`: the spans `spans` of its reading, the part's entity
    texts, the spans of their door roles and the ranges naming a party the part binds
    (`ResolveState.party_alias_spans`), its operation phrases, its unit text, the
    publisher code it names, the form wording (`_form_ranges`), the question's words for the
    denominator the quantity read names, the words `_conversational_words` accepts for
    `shape`, on a shape measuring a count (`shape.measures_count`) the nouns for what it
    counts (`COUNT_WORDS`) and, on one counting persons (`shape.counts_persons`), the nouns
    for people (`PERSON_WORDS`), and a noun naming a role on an axis `shape` declares
    (`role_text.role_axis_for_text`). The coverage rule reads them after the bind
    (`_coverage_reading`), and the nomination of each menu shape's words before it
    (`_nominated_words`)."""
    named_base = state.named_denominator
    counted = _counted_nouns(shape)
    try:
        axes = frozenset(role_names_by_axis(shape))
    except ValueError:
        axes = frozenset()
    return _FreeReaders(
        reading=("reading", [(span.start, span.end) for span in spans]),
        entity=(
            "entity",
            [
                *_occurrences(
                    tokens,
                    [
                        *state.entity_texts,
                        *(role.span for roles in state.entity_roles.values() for role in roles),
                        *_resolved_name_words(state, index),
                    ],
                ),
                *state.party_alias_spans,
            ],
        ),
        operation=(
            "operation",
            _occurrences(tokens, (operation.phrase for operation in state.operations)),
        ),
        unit=("unit", _occurrences(tokens, [state.unit_text])),
        source_code=(
            "source_code",
            _occurrences(tokens, [state.source_code.code if state.source_code else None]),
        ),
        form=("form", _form_ranges(state.variable, tokens)),
        base=("base", _occurrences(tokens, [named_base.base_words if named_base else None])),
        conversational=("conversational", _conversational_words(state, index, shape)),
        count=(
            "count",
            lambda word: word in counted,
        ),
        role=("role", lambda word: role_axis_for_text(fold_word(word)) in axes),
    )


def _form_ranges(variable: str, tokens: Sequence[Token]) -> list[tuple[int, int]]:
    """The character ranges of the form wording in `variable`, whose tokens are `tokens`:
    each word that names only a form (`quantity.names_only_form`: "rate", "share",
    `"percent"`, "capita", "density"), and each numbered per-head base
    (`PER_HEAD_RATE_BASE_RE`: "per 100,000 people")."""
    ranges = [
        (token.start, token.end)
        for token in tokens
        if token.kind == "word"
        and token.text.casefold() not in FUNCTION_WORDS
        and names_only_form(token.text)
    ]
    ranges += [match.span() for match in PER_HEAD_RATE_BASE_RE.finditer(variable.lower())]
    return ranges


def _member_measure_words(state: ResolveState) -> frozenset[str] | None:
    """The words that name the elected shape's measure in the names of the members the read
    served (`_label_words`, `served_member_names`), so "refugees" is among the words of
    "Refugee population", and "GDP" in Brazil reads "Nominal gross domestic product", the
    one member of a family with no total reporting data there. A family's total answers before
    its breakdowns, so "refugee" in "refugee population" is left for the binder on a family
    containing both the total and a refugee member, and a catalogue family's total reads its name though
    recall found the refugee member alone. The words occur in the names of every served member,
    so they remain the same whichever member the answer shows. When a served member
    has no name, as a code index row recall did not return has none, or no read served
    any, they are the words in every named member (`_shape_measure_words`), the fewest
    any name of the family reads, so the named members alone clear no word. None when no
    member has a name."""
    shape = state.shape_draft
    if not _member_names(shape):
        return None
    served = served_member_names(state).values()
    if not served or None in served:
        return _shape_measure_words(shape)
    return frozenset.intersection(*(_label_words(name) for name in served if name is not None))


def served_member_names(state: ResolveState) -> dict[str, str | None]:
    """The name of each member the elected shape's read served (`ResolveState.mat_result`),
    None for a member with no name, by dcid in serving order: the members of a
    `Materialised` answer, and the recorded or representative member a `NoDataDraft` includes.
    Empty before the read, and for a result naming no member."""
    result = state.mat_result
    served = result.sv_dcids if isinstance(result, Materialised | NoDataDraft) else None
    if not served:
        return {}
    arcs = shape_population_arcs(state.shape_draft)
    return {dcid: read_name(arcs.get(dcid, {}), dcid) for dcid in served}


def value_requirements(
    state: ResolveState, recorded: Sequence[ResolvedQualifier]
) -> tuple[Requirement, ...]:
    """Each run of the variable's words that names, by its graph label
    (`ShapeDraft.value_labels`), a constraint value a member of a shape on the bind menu
    (`ResolveState.capped_shapes`) or of the elected shape contains (`shape_constraint_values`),
    as a requirement each
    final answer is judged against (`judge_value_requirements`). "female" in "female
    literacy rate" names Female, which a gender-by-literacy shape on the menu includes,
    whatever the bind model lists as unplaced. Its term is the ``no_vocabulary`` record a
    refusal names on an answer whose shape has no slot for the value
    (`requirements._value_term`), and it departs `measure_not_applied` under the request's
    words. A value whose label is part of the shape's measure wording (`_series_words`), and
    which every member of that shape's whole family contains (`_family_constraints`), names
    the shape's measure and restricts nothing: Skill Literacy, the one skill of the UN
    "Youth/adult literacy rate", names no value of "literacy rate", which a variable
    measuring the literate share answers. A value the family splits on restricts it even
    when the measure wording includes the label, as "In extreme poverty" on the ECLAC "Population
    living in extreme poverty and poverty", whose members also include In poverty, and so does
    a value of a shape whose whole family no source lists, since its recalled sample can
    show one value of a split.

    Words other reads claim name nothing here: the elected shape's reading, the terms
    in `recorded`, the part's entities and their spans (`_entity_spans`: "German" in
    "German aid" is the origin Germany), and every measure term the measure index reads. A value
    the code index knows (`CodeIndex.code_by_dcid`) is the code readers', so "health" is
    the reading of purpose 120 alone. A requirement keeps the code systems of the code
    terms its words overlap, read in every code system, for the judge. A value a negated or
    excluded occurrence names (`label_has_negated_occurrence`) is left to the exclusion
    readers. A value whose words lie strictly inside the words of another value of its
    property is no requirement (`_outside_wider_names`): "public or publicly guaranteed"
    names that value, and not also Publicly guaranteed.
    """
    index = get_index()
    variable = state.variable
    tokens = tokenize(variable)
    asked: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for menu_shape in (*state.capped_shapes, state.shape_draft):
        labels = menu_shape.value_labels or {}
        measured = _series_words(menu_shape)
        family: list[dict[str, str]] | None = None
        for prop, value in shape_constraint_values(menu_shape):
            label = labels.get(value)
            if label is None or index.code_by_dcid(value) is not None:
                continue
            if all(_holds_word(measured, word) for word in _casefolded_words(label)):
                if family is None:
                    family = _family_constraints(menu_shape)
                if family and all(member.get(prop) == value for member in family):
                    continue
            asked[label].add((prop, value))
    if not asked:
        return ()

    read = [
        (span.start, span.end)
        for span in for_shape(state.variable_spans_by_vocabulary, state.shape_draft)
    ]
    read += [
        occurrence
        for qualifier in recorded
        for occurrence in token_occurrences(tokens, qualifier.text)
    ]
    read += _entity_spans(state, tokens)
    code_spans: list[tuple[tuple[int, int], frozenset[str]]] = []
    for span in state.variable_spans_in_every_system:
        if all(isinstance(row, CodeRow) for row in span.rows):
            systems = frozenset(row.code_system for row in span.rows if isinstance(row, CodeRow))
            code_spans.append(((span.start, span.end), systems))
        else:
            read.append((span.start, span.end))

    named: dict[tuple[int, int], set[tuple[str, str]]] = defaultdict(set)
    for label, values in asked.items():
        occurrences = [
            occurrence
            for occurrence in token_occurrences(tokens, label)
            if not any(ranges_overlap(occurrence, other) for other in read)
        ]
        if occurrences and not label_has_negated_occurrence(label, variable):
            for occurrence in occurrences:
                named[occurrence] |= values
    named = _outside_wider_names(named)
    return tuple(
        Requirement(
            term=ResolvedQualifier(
                text=variable[start:end],
                named=[],
                slot=None,
                disposition="no_vocabulary",
                start=start,
                end=end,
            ),
            origin="value",
            rule=ValueRule(
                values=frozenset(values),
                code_systems=frozenset().union(
                    *(systems for span, systems in code_spans if ranges_overlap((start, end), span))
                ),
            ),
            departure=unapplied_departure(
                variable[start:end], asked=variable[start:end], property_dcid=None
            ),
        )
        for (start, end), values in sorted(named.items())
    )


def _outside_wider_names(
    named: Mapping[tuple[int, int], set[tuple[str, str]]],
) -> dict[tuple[int, int], set[tuple[str, str]]]:
    """`named` without each value whose run lies strictly inside the run of another value
    of the same property: the words of "public or publicly guaranteed" name that value
    alone, and the "publicly guaranteed" inside them name no second one. The run names a
    value of another property still. Runs that end empty are dropped."""

    def inside(run: tuple[int, int], wider: tuple[int, int]) -> bool:
        return run != wider and wider[0] <= run[0] and run[1] <= wider[1]

    kept: dict[tuple[int, int], set[tuple[str, str]]] = {}
    for run, values in named.items():
        wider_props = {
            prop
            for other, other_values in named.items()
            if inside(run, other)
            for prop, _value in other_values
        }
        own = {(prop, value) for prop, value in values if prop not in wider_props}
        if own:
            kept[run] = own
    return kept


def _family_constraints(shape: ShapeDraft) -> list[dict[str, str]] | None:
    """The constraints of every member of `shape`'s family, or `None` when no source lists
    them all. The sources: the shape's members when they are complete
    (`ShapeDraft.sv_arc_facts_complete`), the code index's rows of the family its part
    may answer from, or the full family the catalogue provides for the shape
    (`held_family_exact`), both read by `five_tuple_member_facts`, else the origin
    catalogue's UN tables,
    which have every admitted variable for a UN population type (`Catalogue.un_series_members`) with
    all its arcs, narrowed to the shape's five-tuple. A recalled sample is no source."""
    if shape.sv_arc_facts_complete:
        return [read_constraints(arcs) for arcs in (shape.sv_arc_facts or {}).values()]
    rows, index_sourced = five_tuple_member_facts(shape)
    if index_sourced or held_family_exact(shape):
        return [row.read_constraints() for row in rows.values()]
    catalogue = current_catalogue()
    five_tuple = shape_five_tuple(shape)
    members = [
        arcs
        for member in catalogue.un_series_members(shape.pop_type_dcid)
        if (variable := catalogue.un_variable(member)) is not None
        and read_five_tuple(arcs := variable.wire_arcs()) == five_tuple
    ]
    return [read_constraints(arcs) for arcs in members] or None


def _unnamed_bound_code_words(
    bindings: Sequence[SlotBindingDraft],
    named: AbstractSet[str],
    index: CodeIndex,
    value_labels: Mapping[str, str],
) -> Callable[[str], bool]:
    """Whether the label or a synonym of a code `bindings` bind as a value or a set has a
    casefolded word (`CodeIndex.words_shared`), counting only codes outside `named`. `named`
    has the codes a span of the query's reading or a menu choice names. A value the
    index has no row for reads by the words of its graph label (`value_labels`, else its
    dcid split into words, `_label_words`), so a bound `Female` reads "female".

    Those codes come from the bind model or a declared default, with no phrase of the
    query standing for them, so their names read the words the answer applies: flow type
    30, "private development finance", reads "private" in "private grants", and type of
    finance 420, synonym "loan instrument", reads "loans". A code a span names reads only
    its span, so 130 for "reproductive health" leaves "policy" in "education policy"
    unread, though its label contains "policy".
    """
    unnamed = [
        dcid
        for binding in bindings
        if binding.kind in ("value", "set")
        for dcid in binding.value_dcids
        if dcid not in named
    ]

    unindexed = frozenset().union(
        *(
            _label_words(humanize_ref(dcid, value_labels.get(dcid)))
            for dcid in unnamed
            if index.code_by_dcid(dcid) is None
        )
    )

    def applied(word: str) -> bool:
        return fold_word(word) in unindexed or any(
            index.words_shared(dcid, (word,)) for dcid in unnamed
        )

    return applied


def _unsupported_records(
    state: ResolveState,
    combination: _Combination,
    recorded: Sequence[ResolvedQualifier],
    *,
    gated: bool,
) -> list[ResolvedQualifier]:
    """Each exclusion or comparison phrase of the variable (`_Combination.unsupported`)
    that `recorded` has no record of, as a ``no_vocabulary`` record with evidence
    ``"unsupported"``. No binding expresses "excluding malaria control" or "versus
    education".

    `gated` selects the phrases the coverage mode decides (`_coverage_records`): every
    exclusion, and a comparison other than one of two codes of one system that do not
    nest. Without them a nested comparison answers its narrower code and a phrase naming
    one code answers it, while an exclusion still refuses on the excluded code's unbound
    record (`_combine_matches` binds the code before the connective). The rest refuse in
    every mode, since "compare aid to health and education" would otherwise bind the set
    {120, 110} as a union.
    """
    already = {normalize(record.text) for record in recorded}
    records: list[ResolvedQualifier] = []
    for connective, compares_two in combination.unsupported:
        if compares_two == gated:
            continue
        text = state.variable[connective.start : connective.end]
        if normalize(text) in already:
            continue
        already.add(normalize(text))
        records.append(
            ResolvedQualifier(
                text=text,
                named=[],
                slot=None,
                disposition="no_vocabulary",
                start=connective.start,
                end=connective.end,
                evidence="unsupported",
            )
        )
    return records


def _uncovered_record(
    text: str,
    start: int,
    end: int,
    spans: Sequence[QualifierSpan],
    measure_values: Sequence[GraphRef] = (),
) -> ResolvedQualifier:
    """The record of the uncovered words `text` at `start`..`end`: ``unbound``, naming the
    code rows of `spans` once each and the `measure_values` its words name
    (`_uncarried_measure_words`), or ``no_vocabulary`` when they name none."""
    named = {
        row.dcid: GraphRef(ref=row.dcid, label=row.label)
        for span in spans
        for row in span.rows
        if isinstance(row, CodeRow)
    }
    named.update((ref.ref, ref) for ref in measure_values)
    return ResolvedQualifier(
        text=text,
        named=list(named.values()),
        slot=None,
        disposition="unbound" if named else "no_vocabulary",
        start=start,
        end=end,
        evidence="uncovered",
    )
