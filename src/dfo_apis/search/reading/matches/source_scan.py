"""Identify the sources a raw-text request names and attach them to its measures.

The exclusion read's source requests give the words in any language; only the source dictionary
decides what an item names. A one-word key of at most five characters matches in capitals only, so
"who" and "un" name nothing. A table is a source wherever it stands; an unmarked organisation may be
a party. The scan reads the text with exclusions blanked, so every source it finds is asked for.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.models.request import (
    PARSED_MAX_PART_SOURCES,
    PARSED_MAX_SOURCE_MENTION_CHARS,
    SourceMention,
)
from dfo_apis.search.reading.matches.qualifier_match import read_by_vocabulary
from dfo_apis.search.reading.words.function_words import DATA_WORDS
from dfo_apis.search.scope.sources import (
    SourceCollection,
    SourceDictionary,
    SourceReference,
    match_source_words,
    normalise_source_text,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.entity_resolution.pack.pack import (
    is_organisation_name,
)

if TYPE_CHECKING:
    from dfo_apis.search.reading.matches.exclusion_admission import (
        ExcludedItem,
        LeftOut,
        SourceRequest,
    )

_ABBREVIATION_MAX_CHARS = 5
_COORDINATORS = frozenset({"and", "or", "nor"})
"""Words that join the measures of one clause."""

_NAME_TAIL_WORDS = frozenset(
    {"data", "dataset", "database", "estimates", "figures", "numbers", "series", "statistics"}
)


@dataclass(frozen=True, slots=True)
class _Word:
    start: int
    end: int
    text: str
    folded: str


@dataclass(frozen=True, slots=True)
class SourceHit:
    """A source the query names, with the measures it qualifies (`targets`).

    A left-out source sits at its stretch's blank. `contested` marks an included organisation the
    read does not mark as publisher, which may be a party. `edition` is None for the source as a
    whole.
    """

    start: int
    end: int
    text: str
    polarity: Literal["include", "exclude"]
    targets: tuple[int, ...]
    contested: bool = False
    phrase: tuple[int, int] | None = None
    edition: tuple[int, int] | None = None


def _words(text: str) -> list[_Word]:
    words: list[_Word] = []
    start: int | None = None
    for index, char in enumerate(f"{text} "):
        separator = char.isspace() or unicodedata.category(char).startswith("P")
        if separator and start is not None:
            piece = text[start:index]
            words.append(_Word(start, index, piece, piece.casefold()))
            start = None
        elif not separator and start is None:
            start = index
    return words


def _folded(text: str) -> tuple[str, ...]:
    return tuple(word.folded for word in _words(text))


def _written_in_capitals(word: str) -> bool:
    head = word
    for index, char in enumerate(word):
        if char.isdigit():
            head = word[:index]
            break
    letters = [char for char in head if char.isalpha()]
    return len(letters) >= 2 and all(char.isupper() for char in letters)


def written_as_source(words: str) -> bool:
    """A name of at most five characters matches only in capitals, so the French "un" names no
    source.
    """
    names = _words(words)
    if len(names) > 1 and names[0].folded == "the":
        names = names[1:]
    if len(names) == 1 and len(names[0].folded) <= _ABBREVIATION_MAX_CHARS:
        return _written_in_capitals(names[0].text)
    return True


_ENGLISH_LEADS = frozenset({"the", "a", "an", "from"})


def english_source_name(name: str) -> str:
    words = _words(name)
    while words and words[0].folded in _ENGLISH_LEADS:
        words = words[1:]
    while words and words[-1].folded in _NAME_TAIL_WORDS:
        words = words[:-1]
    return name[words[0].start : words[-1].end] if words else ""


def _key_matches(key: tuple[str, ...], words: Sequence[_Word]) -> bool:
    if tuple(word.folded for word in words) != key:
        return False
    if len(key) == 1 and len(key[0]) <= _ABBREVIATION_MAX_CHARS:
        return _written_in_capitals(words[0].text)
    return True


def _holds(container: Sequence[str], run: Sequence[str]) -> bool:
    width = len(run)
    return any(
        tuple(container[i : i + width]) == tuple(run) for i in range(len(container) - width + 1)
    )


def _occurrences(phrase: str, words: Sequence[_Word]) -> list[tuple[int, int]]:
    target = _folded(phrase)
    if not target:
        return []
    width = len(target)
    return [
        (words[i].start, words[i + width - 1].end)
        for i in range(len(words) - width + 1)
        if tuple(word.folded for word in words[i : i + width]) == target
    ]


def _entity_occurrences(
    entity_spans: Sequence[str], words: Sequence[_Word]
) -> dict[str, list[tuple[int, int]]]:
    """Occurrences inside a longer entity span belong to it."""
    found = {phrase: _occurrences(phrase, words) for phrase in entity_spans}
    every = [span for spans in found.values() for span in spans]
    return {
        phrase: [
            (s, e)
            for s, e in spans
            if not any(os <= s and e <= oe and oe - os > e - s for os, oe in every)
        ]
        for phrase, spans in found.items()
    }


def _names_a_table(dictionary: SourceDictionary, text: str) -> bool:
    """Tables publish numbers and are never a party to a flow."""
    named = match_source_words(dictionary, text)
    if isinstance(named, SourceCollection):
        return False
    return bool(named) and all(reference.kind != "source" for reference in named)


def _key_runs(
    words: Sequence[_Word], dictionary: SourceDictionary
) -> list[tuple[int, tuple[str, ...]]]:
    keys = dictionary.keys_by_first_word
    runs: list[tuple[int, tuple[str, ...]]] = []
    cursor = 0
    while cursor < len(words):
        key = next(
            (
                key
                for key in keys.get(words[cursor].folded, ())
                if _key_matches(key, words[cursor : cursor + len(key)])
            ),
            None,
        )
        if key is None:
            cursor += 1
            continue
        runs.append((cursor, key))
        cursor += len(key)
    return runs


def refs_named(dictionary: SourceDictionary, words: str) -> frozenset[str]:
    named = match_source_words(dictionary, words)
    members = named.members if isinstance(named, SourceCollection) else named
    return frozenset(reference.ref for reference in members)


def item_refs(dictionary: SourceDictionary, span: str, name: str) -> frozenset[str]:
    for text in (span, name):
        words = _words(text)
        refs = frozenset(
            ref
            for first, key in _key_runs(words, dictionary)
            for ref in refs_named(
                dictionary, text[words[first].start : words[first + len(key) - 1].end]
            )
        )
        if refs:
            return refs
    return frozenset()


def _item_occurrence(
    span: str, words: Sequence[_Word], phrase: tuple[int, int]
) -> tuple[int, int] | None:
    found = _occurrences(span, words)
    inside = [(s, e) for s, e in found if phrase[0] <= s and e <= phrase[1]]
    if inside:
        return inside[0]
    return found[0] if found else None


def _edition_span(
    edition: str, words: Sequence[_Word], phrase: tuple[int, int]
) -> tuple[int, int] | None:
    """None for the source as a whole. If the edition words are not in order, the whole phrase, so
    qualifiers inside it stay unapplied.
    """
    wanted = _folded(edition)
    if not wanted:
        return None
    inside = [word for word in words if phrase[0] <= word.start and word.end <= phrase[1]]
    found: list[_Word] = []
    for word in inside:
        if len(found) < len(wanted) and word.folded == wanted[len(found)]:
            found.append(word)
    if len(found) < len(wanted):
        return phrase
    return (found[0].start, found[-1].end)


def _whole_refs(dictionary: SourceDictionary, *texts: str) -> frozenset[str]:
    return frozenset().union(*(refs_named(dictionary, text) for text in texts if text))


def _item_keys(
    runs: Sequence[tuple[int, int]],
    at: tuple[int, int],
    within: tuple[int, int],
    item: ExcludedItem,
    *,
    query: str,
    dictionary: SourceDictionary,
    measures: Sequence[tuple[int, int]] = (),
) -> list[tuple[int, int, str]]:
    """The sources an item at `query`'s characters `at` names, with the words the dictionary
    resolves.

    A key must share characters with the item and name nothing the item or its English name does
    not. With no such key, the English name read whole names it, but only where the query writes it
    as a source, so the read's "who" names no WHO.
    """
    whole = _whole_refs(dictionary, query[at[0] : at[1]], item.text) | item_refs(
        dictionary, "", item.text
    )

    def past_the_phrase(start: int, end: int) -> bool:
        holds = start <= at[0] and at[1] <= end
        outside = [(start, at[0]), (at[1], end)]
        return holds and not any(
            s < e and ms < e and s < me for s, e in outside for ms, me in measures
        )

    keyed = [
        (start, end, query[start:end])
        for start, end in runs
        if start < at[1]
        and at[0] < end
        and (
            (
                within[0] <= start
                and end <= within[1]
                and (
                    (start <= at[0] and at[1] <= end)
                    or ((refs := refs_named(dictionary, query[start:end])) and refs <= whole)
                )
            )
            or past_the_phrase(start, end)
        )
    ]
    if keyed:
        return keyed
    named = item.kind == "source" or item.publisher
    if named and written_as_source(query[at[0] : at[1]]) and _whole_refs(dictionary, item.text):
        return [(at[0], at[1], item.text)]
    return []


def find_source_hits(
    query: str,
    *,
    dictionary: SourceDictionary,
    entity_spans: Sequence[str],
    measures: Sequence[str],
    index: CodeIndex,
    codes: Sequence[tuple[int, int]] | None = None,
    parties: AbstractSet[str] = frozenset(),
    requests: Sequence[SourceRequest] = (),
) -> list[SourceHit]:
    """The sources the read's `requests` name, in query order, with the measures each qualifies.

    A contested hit whose normalised words are among `parties` is a party, not a source. A request
    whose phrase the text does not write names nothing.
    """
    words = _words(query)
    codes = code_spans(query, index) if codes is None else codes
    entities = [
        span for spans in _entity_occurrences(entity_spans, words).values() for span in spans
    ]
    measure_words = [_folded(measure) for measure in measures]
    measure_spans = [next(iter(_occurrences(measure, words)), None) for measure in measures]
    measure_occurrences = [span for measure in measures for span in _occurrences(measure, words)]

    def read(
        start: int,
        end: int,
        text: str,
        item: ExcludedItem,
        phrase: tuple[int, int],
        edition: tuple[int, int] | None,
    ) -> SourceHit | None:
        key = _folded(query[start:end])
        overlapping = [(s, e) for s, e in entities if s < end and start < e]
        inner = [(s, e) for s, e in overlapping if start <= s and e <= end]
        named = [
            (s, e)
            for s, e in overlapping
            if s <= start and end <= e and phrase[0] <= s and e <= phrase[1]
        ]
        if any(span not in inner and span not in named for span in overlapping):
            return None
        if key in measure_words or _inside_longer(start, end, codes):
            return None
        contested = False
        if not _names_a_table(dictionary, text):
            contested = not item.publisher and is_organisation_name(text)
            if contested and normalise_source_text(text) in parties:
                return None
            in_measure = any(_holds(held, key) for held in measure_words)
            organisation_inside = any(is_organisation_name(query[s:e]) for s, e in inner)
            party = named or organisation_inside or in_measure
            if measures and party and not item.publisher and not contested:
                return None
        targets = _attach(key, start, end, measure_words, measure_spans)
        return SourceHit(
            start,
            end,
            text,
            "include",
            targets,
            contested=contested,
            phrase=phrase,
            edition=edition,
        )

    runs = [
        (words[first].start, words[first + len(key) - 1].end)
        for first, key in _key_runs(words, dictionary)
    ]
    hits: dict[tuple[int, int], SourceHit] = {}
    taken: set[tuple[int, int]] = set()
    for request in requests:
        phrase = next(
            (span for span in _occurrences(request.phrase, words) if span not in taken), None
        )
        if phrase is None:
            continue
        taken.add(phrase)
        edition = _edition_span(request.edition, words, phrase)
        for item in request.items:
            if item.kind == "other":
                continue
            at = _item_occurrence(item.span, words, phrase)
            if at is None:
                continue
            for start, end, text in _item_keys(
                runs,
                at,
                phrase,
                item,
                query=query,
                dictionary=dictionary,
                measures=measure_occurrences,
            ):
                if (start, end) not in hits and (
                    hit := read(start, end, text, item, phrase, edition)
                ) is not None:
                    hits[start, end] = hit
    return [hits[span] for span in sorted(hits)]


def code_spans(query: str, index: CodeIndex) -> list[tuple[int, int]]:
    """Pass the result as `codes` when scanning one query twice."""
    (reading,) = read_by_vocabulary([query], index, vocabularies=())
    return [(span.start, span.end) for span in reading.everywhere.spans]


def _inside_longer(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(s <= start and end <= e and e - s > end - start for s, e in spans)


def _attach(
    key: tuple[str, ...],
    start: int,
    end: int,
    measure_words: Sequence[tuple[str, ...]],
    spans: Sequence[tuple[int, int] | None],
) -> tuple[int, ...]:
    holding = tuple(position for position, held in enumerate(measure_words) if _holds(held, key))
    if holding:
        return holding
    located = [(position, span) for position, span in enumerate(spans) if span is not None]
    after = sorted((s, position) for position, (s, _) in located if s >= end)
    before = sorted((e, position) for position, (_, e) in located if e <= start)
    if after and after[0][0] - end <= 1:
        return (after[0][1],)
    if before:
        return (before[-1][1],)
    if after:
        return (after[0][1],)
    return tuple(range(len(spans)))


def _measure_positions(
    measures: Sequence[str], words: Sequence[_Word]
) -> list[tuple[int, int] | None]:
    """Spans never overlap: longer measures claim first."""
    spans: list[tuple[int, int] | None] = [None] * len(measures)
    for position in sorted(range(len(measures)), key=lambda p: -len(_folded(measures[p]))):
        spans[position] = next(
            (
                (start, end)
                for start, end in _occurrences(measures[position], words)
                if not any(s < end and start < e for s, e in filter(None, spans))
            ),
            None,
        )
    return spans


def _stretch_attach(
    key: tuple[str, ...],
    at: int,
    query: str,
    measures: Sequence[str],
) -> tuple[int, ...]:
    """The measures a stretch blanked at `at` qualifies.

    Those whose words contain it, else those of its clause: measures joined only by commas and
    coordinators share one, and ";" parts them. Before every measure, or with no clear clause, all.
    """
    words = _words(query)
    measure_words = [_folded(measure) for measure in measures]
    holding = tuple(position for position, held in enumerate(measure_words) if _holds(held, key))
    if holding:
        return holding
    every = tuple(range(len(measures)))
    spans = _measure_positions(measures, words)
    located = sorted((span, position) for position, span in enumerate(spans) if span is not None)
    if len(located) < len(measures):
        return every
    clauses: list[tuple[int, list[int]]] = []
    previous_end: int | None = None
    for (start, end), position in located:
        joined = previous_end is not None and ";" not in query[previous_end:start]
        if joined and all(
            word.folded in _COORDINATORS for word in words if previous_end <= word.start < start
        ):
            clauses[-1][1].append(position)
        else:
            clauses.append((start, [position]))
        previous_end = end if previous_end is None else max(end, previous_end)
    if len(clauses) < 2:
        return every
    held = [positions for start, positions in clauses if start <= at]
    return tuple(sorted(held[-1])) if held else every


@dataclass(frozen=True, slots=True)
class SourceScan:
    """What `scan_sources` reads in a query.

    `stretch_targets` is parallel to `source_stretches` and `hit_mentions` to `hits`.
    `dropped_sources` are exclusions over a measure's mention limits, and `unread` sources nothing
    read; the answer discloses both.
    """

    per_measure: list[tuple[SourceMention, ...]]
    source_stretches: frozenset[LeftOut] = frozenset()
    stretch_targets: tuple[tuple[int, ...], ...] = ()
    dropped_sources: tuple[tuple[LeftOut, tuple[int, ...]], ...] = ()
    hits: tuple[SourceHit, ...] = ()
    hit_mentions: tuple[Mapping[int, int], ...] = ()
    unread: tuple[str, ...] = ()


def unread_source_keys(
    query: str,
    *,
    dictionary: SourceDictionary,
    covered: Sequence[tuple[int, int]],
    entity_spans: Sequence[str],
    measures: Sequence[str],
    codes: Sequence[tuple[int, int]],
    left_out: Sequence[LeftOut] = (),
) -> tuple[str, ...]:
    """Dictionary keys the query writes that nothing read, which the answer discloses as not
    applied.

    A key inside an entity's words is part of the entity.
    """
    words = _words(query)
    spans = [
        *covered,
        *codes,
        *(
            span
            for text in (
                *measures,
                *(stretch.phrase for stretch in left_out),
                *(thing for stretch in left_out for thing in stretch.things),
            )
            for span in _occurrences(text, words)
        ),
    ]
    entities = [span for text in entity_spans for span in _occurrences(text, words)]

    def read(start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in spans) or any(
            s < end and start < e and not (start <= s and e <= end and e - s < end - start)
            for s, e in entities
        )

    unread = (
        query[words[first].start : words[first + len(key) - 1].end]
        for first, key in _key_runs(words, dictionary)
        if not read(words[first].start, words[first + len(key) - 1].end)
    )
    return tuple(dict.fromkeys(unread))


def _named_refs(
    named: SourceReference | tuple[SourceReference, ...] | SourceCollection | None,
) -> set[str]:
    match named:
        case SourceCollection(members=members):
            return {member.ref for member in members}
        case SourceReference(ref=ref):
            return {ref}
        case tuple() as references:
            return {reference.ref for reference in references}
        case _:
            return set()


def unread_posted_sources(
    query: str,
    *,
    dictionary: SourceDictionary,
    posted: Sequence[tuple[str, SourceReference | SourceCollection | None]],
    entity_spans: Sequence[str],
    measures: Sequence[str],
    index: CodeIndex,
) -> tuple[str, ...]:
    """For a parsed request: a source is read if a posted mention has its words or a ref it resolved
    to.
    """
    words = _words(query)
    read_refs = {ref for _, named in posted for ref in _named_refs(named)}
    unread = unread_source_keys(
        query,
        dictionary=dictionary,
        covered=[span for text, _ in posted for span in _occurrences(text, words)],
        entity_spans=entity_spans,
        measures=measures,
        codes=code_spans(query, index),
    )
    return tuple(
        text for text in unread if not _named_refs(match_source_words(dictionary, text)) & read_refs
    )


def scan_sources(
    query: str,
    *,
    dictionary: SourceDictionary,
    measures: Sequence[str],
    entity_spans: Sequence[str],
    index: CodeIndex,
    left_out: Sequence[LeftOut] = (),
    codes: Sequence[tuple[int, int]] | None = None,
    parties: AbstractSet[str] = frozenset(),
    requests: Sequence[SourceRequest] = (),
) -> SourceScan:
    """Find the sources in `query` and those its stretches leave out, and attach them to measures.

    A source every reference of which a stretch leaves out of a measure is never included for it. A
    requested source beats an excluded item written outside its stretch. A measure keeps at most
    `PARSED_MAX_PART_SOURCES` mentions, and what is dropped or unread is disclosed.
    """
    codes = code_spans(query, index) if codes is None else codes
    hits = find_source_hits(
        query,
        dictionary=dictionary,
        entity_spans=entity_spans,
        measures=measures,
        index=index,
        codes=codes,
        parties=parties,
        requests=requests,
    )
    found = [(hit.start, hit.end) for hit in hits]
    # A requested source outside every blank wins over an excluded item the read placed wrongly.
    # Counted by references, so "from the DAC" keeps an exclusion of one member.
    requested = {refs_named(dictionary, hit.text) for hit in hits}
    owners: dict[int, int] = {}
    written: dict[int, str] = {}
    left_out_refs: list[set[str]] = [set() for _ in measures]
    stretch_targets: list[tuple[int, ...]] = []
    query_words = _words(query)
    # Excluded items outside the blank are the source's words, so no entity's.
    excluded_words: list[SourceHit] = []
    for position, stretch in enumerate(left_out):
        if not stretch.at:
            # Unblanked: leave each source out where the query writes it.
            every = tuple(range(len(measures)))
            unplaced: set[int] = set()
            for source in stretch.sources:
                if not source.inside and frozenset(source.refs) in requested:
                    continue
                spans = _occurrences(source.span, query_words)
                at = spans[0][0] if spans else None
                attached_to = (
                    every
                    if at is None
                    else _stretch_attach(_folded(source.span), at, query, measures)
                )
                unplaced.update(attached_to)
                owners[len(hits)] = position
                written[len(hits)] = source.span
                hits.append(SourceHit(at or 0, (at or 0) + 1, source.text, "exclude", attached_to))
                for target in attached_to:
                    left_out_refs[target].update(source.refs)
            stretch_targets.append(tuple(sorted(unplaced)) if unplaced else every)
            continue
        targets: set[int] = set()
        for at in stretch.at:
            attached_to = _stretch_attach(_folded(stretch.shown), at, query, measures)
            targets.update(attached_to)
            for source in stretch.sources:
                if not source.inside and frozenset(source.refs) in requested:
                    continue
                if not source.inside:
                    excluded_words.extend(
                        SourceHit(start, end, source.text, "exclude", ())
                        for start, end in _occurrences(source.span, query_words)
                    )
                owners[len(hits)] = position
                written[len(hits)] = source.span
                hits.append(SourceHit(at, at + 1, source.text, "exclude", attached_to))
                for target in attached_to:
                    left_out_refs[target].update(source.refs)
        stretch_targets.append(tuple(sorted(targets)))
    order = sorted(range(len(hits)), key=lambda i: hits[i].start)
    attached: list[dict[tuple[str, str], SourceMention]] = [{} for _ in measures]
    read: list[SourceHit] = []
    covered: list[SourceHit] = []
    hit_mentions: list[dict[int, int]] = []
    dropped: dict[tuple[int, str], set[int]] = {}
    for i in order:
        hit = hits[i]
        if hit.polarity == "include" and any(left_out_refs):
            # Skip only when every reference is left out; a partly excluded collection stays,
            # narrowed.
            refs = refs_named(dictionary, hit.text)
            kept = tuple(
                target for target in hit.targets if not (refs and refs <= left_out_refs[target])
            )
            if not kept:
                # The words still name a source, so they cover entity spans.
                covered.append(hit)
                continue
            hit = replace(hit, targets=kept)
        disclosed = i in owners and left_out[owners[i]].sources_alone
        if len(hit.text) > PARSED_MAX_SOURCE_MENTION_CHARS:
            if disclosed:
                dropped.setdefault((owners[i], written[i]), set()).update(hit.targets)
            continue
        read.append(hit)
        key = (normalise_source_text(hit.text), hit.polarity)
        mentions: dict[int, int] = {}
        for position in hit.targets:
            bucket = attached[position]
            if key not in bucket and len(bucket) < PARSED_MAX_PART_SOURCES:
                bucket[key] = SourceMention(text=hit.text, polarity=hit.polarity)
            if key in bucket:
                mentions[position] = list(bucket).index(key)
            elif disclosed:
                dropped.setdefault((owners[i], written[i]), set()).add(position)
        hit_mentions.append(mentions)
    return SourceScan(
        per_measure=[tuple(bucket.values()) for bucket in attached],
        source_stretches=frozenset(stretch for stretch in left_out if stretch.sources_alone),
        dropped_sources=tuple(
            (
                replace(
                    left_out[owner],
                    phrase=words,
                    things=(words,),
                    shown=words,
                    sources=(),
                    sources_alone=False,
                ),
                tuple(sorted(measures_dropping)),
            )
            for (owner, words), measures_dropping in dropped.items()
        ),
        stretch_targets=tuple(stretch_targets),
        hits=tuple(read),
        hit_mentions=tuple(hit_mentions),
        unread=unread_source_keys(
            query,
            dictionary=dictionary,
            covered=[
                *found,
                *((hit.start, hit.end) for hit in excluded_words),
                *(
                    span
                    for stretch in left_out
                    for source in stretch.sources
                    for span in _occurrences(source.span, query_words)
                ),
            ],
            entity_spans=entity_spans,
            measures=measures,
            codes=codes,
            left_out=left_out,
        ),
    )


def covered_entities(
    query: str, *, entity_spans: Sequence[str], hits: Sequence[SourceHit]
) -> frozenset[str]:
    """An entity whose every occurrence overlaps a source hit, such as "Kenya" in "Kenya Census"."""
    occurrences = _entity_occurrences(entity_spans, _words(query))
    return frozenset(
        phrase
        for phrase, spans in occurrences.items()
        if spans and all(any(s < hit.end and hit.start < e for hit in hits) for s, e in spans)
    )


def hit_references(hit: SourceHit, *, dictionary: SourceDictionary) -> tuple[SourceReference, ...]:
    """Words naming several references count only if all are tables; with a publishing Source, none."""
    match match_source_words(dictionary, hit.text):
        case SourceCollection(members=members):
            return members
        case (reference,):
            return (reference,)
        case tuple() as references if all(r.kind != "source" for r in references):
            return references
        case _:
            return ()


def named_references(
    hits: Sequence[SourceHit], *, dictionary: SourceDictionary
) -> tuple[SourceReference, ...]:
    named: dict[str, SourceReference] = {}
    for hit in hits:
        if hit.polarity != "include":
            continue
        for reference in hit_references(hit, dictionary=dictionary):
            named.setdefault(reference.ref, reference)
    return tuple(named.values())


@dataclass(frozen=True, slots=True)
class SourcesAlone:
    """`table_words` is parallel to the measures."""

    references: tuple[SourceReference, ...]
    table_words: tuple[str, ...] = ()


def sources_alone(
    query: str,
    *,
    dictionary: SourceDictionary,
    entity_spans: Sequence[str],
    index: CodeIndex,
    left_out: Sequence[LeftOut] = (),
    codes: Sequence[tuple[int, int]] | None = None,
    measures: Sequence[str] = (),
    requests: Sequence[SourceRequest] = (),
    dropped_qualifiers: Sequence[str] = (),
    dated_or_operated: bool = False,
) -> SourcesAlone | None:
    """The sources `query` names when it names them and nothing else, else None.

    A date, operation, entity, qualifier or measure outside the request phrases asks for more, as
    does "CRS for Kenya". "Kenya" inside "Kenya census" is a word of the name. A left-out stretch
    gives None.
    """
    if left_out or dated_or_operated:
        return None
    hits = [
        hit
        for hit in find_source_hits(
            query,
            dictionary=dictionary,
            entity_spans=entity_spans,
            measures=(),
            index=index,
            codes=codes,
            requests=requests,
        )
        if hit_references(hit, dictionary=dictionary)
    ]
    references = named_references(hits, dictionary=dictionary)
    if not references:
        return None
    words = _words(query)
    phrases = [hit.phrase for hit in hits if hit.phrase is not None]

    def outside(spans: Sequence[tuple[int, int]]) -> bool:
        return any(not any(s <= start and end <= e for s, e in phrases) for start, end in spans)

    written = {text: _occurrences(text, words) for text in dropped_qualifiers}
    if (
        any(not spans or outside(spans) for spans in written.values())
        or any(outside(spans) for spans in _entity_occurrences(entity_spans, words).values())
        or any(outside(_occurrences(_without_data_words(m), words)) for m in measures)
    ):
        return None
    return SourcesAlone(
        references=references,
        table_words=_table_words(hits, query=query, measures=measures, dictionary=dictionary),
    )


def _without_data_words(measure: str) -> str:
    """A reader writes data words into the measure and leaves them out of the source's words."""
    return " ".join(word for word in measure.split() if word.casefold() not in DATA_WORDS)


def _table_words(
    hits: Sequence[SourceHit],
    *,
    query: str,
    measures: Sequence[str],
    dictionary: SourceDictionary,
) -> tuple[str, ...]:
    """The request's words for the tables each part covers. A publisher's name names no measure, so
    it is left out.
    """
    words = _words(query)
    measure_words = [_folded(measure) for measure in measures]
    occurrences = [_occurrences(measure, words) for measure in measures]
    spans = [next(iter(found), None) for found in occurrences]
    covered: list[list[str]] = [[] for _ in measures]
    for hit in hits:
        if not _names_a_table(dictionary, hit.text) or is_organisation_name(hit.text):
            continue
        overlapping = tuple(
            position
            for position, found in enumerate(occurrences)
            if any(s < hit.end and hit.start < e for s, e in found)
        )
        parts = overlapping or _attach(_folded(hit.text), hit.start, hit.end, measure_words, spans)
        for position in parts:
            covered[position].append(hit.text)
    return tuple(" ".join(texts) for texts in covered)
