"""Identify the sources named in a raw-text request and attach them to its measures.

The read (`exclusion_admission.ExclusionRead.requests`) gives each stretch of the query that names
a source or an organisation outside its exclusions: the stretch verbatim and its items,
each with the query's words, its English name, its kind and whether the wording names it as
the publisher of the numbers. It reads the query in any language, so the scan has no
word that decides whether a stretch asks for a source. Each request takes the first
occurrence of its phrase no earlier request took, and each item the occurrence of its words
inside it (`find_source_hits`).

The source dictionary decides what an item names. The scan reads the query's words as
`normalise_source_text` does: casefolded, with punctuation read as spaces. At each word it
takes the longest dictionary key that starts there and runs over whole words, then moves past
it (`_key_runs`). A one-word key of at most five characters is an abbreviation (IDS, CRS,
WHO, UN) and matches only where the query writes it in capitals, so "who" and "un" in
running text name nothing. A key that shares characters with an item and lies inside its
request phrase names the item where it has the item's words ("WHO data" for "WHO") or names
only what the item's words or English name name ("CRS" for "the CRS"). Otherwise the item's
English name, read whole, names it at the item's words ("Creditor Reporting System" for
"SNPC" in "données du SNPC").

The extraction's entities and measures and the code index then place each hit:

- A hit can keep its words if each overlapping entity occurrence lies inside the hit or
  contains it while staying inside the request phrase. The entity "Kenya" in
  "Kenya Census" is a word of the dataset's name, and "the
  Kenya Census" or "Kenya Census data" is the dataset. An entity that contains the hit outside
  the request phrase, or crosses its edge, takes the span: "Ireland Census" in "Northern
  Ireland census".
- A hit whose words are a whole measure is that measure: "adolescent birth rate", also a
  dataset's label. A hit inside a longer code label the query writes is that code's words:
  "UN" in "UN peacekeeping", a CRS channel.
- A hit that names a table (a provenance or Dataset: CRS, WEO, IDS, DAC2a, imputed
  multilateral sectors) is a source wherever it stands. A table gives and receives nothing.
- An organisation the read marks as the publisher is the source of the numbers. One the
  entity pack names that the read does not mark is contested (`SourceHit.contested`):
  "Ghana debt service to the World Bank", "World Bank GNI of Denmark". The scan reads it as
  a source, and the raw-text door also builds the part's reading with the organisation as
  an entity, which scans the query with the organisation among `parties`. Before the part's
  pass the data decide which readings of each organisation are possible, and where both are,
  the extraction decides: an organisation whose role it states reads as a party, any other
  hit as the source (`region.source_choice.read_organisations`). Beside a measure, treat
  an unmarked organisation absent from the pack as a party if it contains an
  organisation entity, if an entity contains it inside the request phrase, or if it lies
  inside a measure. For example, "European Union Eurostat" with the entity "European Union".

A hit read as a source is no entity. Drop an entity whose occurrences all overlap a source
hit ("OECD" in "OECD data on education aid") from the part's entities
(`SourceScan.source_entities`), so one span gets one reading. An entity whose words also
stand elsewhere as a party stays ("World Bank data on aid from the World Bank").

The scan reads the text with each stretch that asks to leave something out blanked
(`exclusion_admission.admit_exclusions`), so every source it finds there is asked for. The
sources a stretch leaves out are the items the exclusion read returned for it that the
dictionary resolves (`LeftOut.sources`): "excluding the CRS, Norway and DAC2a" leaves out
the CRS and DAC2a, and "without IMF credit", whose one item is IMF credit, leaves out no IMF.

An occurrence of an entity's words inside an occurrence of a longer entity's words belongs
to the longer entity: in "World Bank data on World Bank IDA disbursements" the entity
"World Bank" occurs once, as the source.

Each source qualifies measures whose words contain its words ("CRS education aid"), else
the measure whose words it directly precedes, else the nearest measure before it ("GDP
from the WEO"), else the nearest after it. A question with one measure gives it every
source, and a source no rule places qualifies every measure.

An organisation the entity pack names and the source dictionary does not ("Global Fund")
is no source. Where no entity covers it, `find_organisations` finds it for the raw-text
door to add as an entity, attached to measures by the same rule.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_PART_SOURCES,
    PARSED_MAX_SOURCE_MENTION_CHARS,
    SourceMention,
)
from dfo_apis.search.reading.matches.qualifier_match import read_by_vocabulary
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
    longest_name_words,
    written_as_stored,
)

if TYPE_CHECKING:
    from dfo_apis.search.reading.matches.exclusion_admission import (
        ExcludedItem,
        LeftOut,
        SourceRequest,
    )

_ABBREVIATION_MAX_CHARS = 5
"""The longest one-word key read as an abbreviation, which only capitals match."""

_COORDINATORS = frozenset({"and", "or", "nor"})
"""Words that join the measures of one clause, which a stretch's blank attaches to
(`_stretch_attach`)."""

_NAME_TAIL_WORDS = frozenset(
    {"data", "dataset", "database", "estimates", "figures", "numbers", "series", "statistics"}
)
"""The words after a source's English name the read may write, which name no source
(`english_source_name`)."""


@dataclass(frozen=True, slots=True)
class _Word:
    start: int
    end: int
    text: str
    folded: str


@dataclass(frozen=True, slots=True)
class SourceHit:
    """A source the query names: the text's characters `start` to `end`, its words for
    the source, whether it asks for the source's numbers or leaves them out, and the
    positions of the measures it qualifies (`targets`). A source a stretch leaves out sits at
    the stretch's blank. `contested` marks an included organisation the entity pack names
    that the read does not mark as the publisher, which may be a party instead, whether or
    not an entity of the same words covers it. `phrase` is the characters of the request
    phrase an included source came from (`ExclusionRead.requests`). `edition` marks the
    requested release, vintage or year within that phrase (`SourceRequest.edition`,
    `_edition_span`), or is `None` for the source as a whole."""

    start: int
    end: int
    text: str
    polarity: Literal["include", "exclude"]
    targets: tuple[int, ...]
    contested: bool = False
    phrase: tuple[int, int] | None = None
    edition: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class OrganisationMention:
    """An organisation named in the query outside known entity spans and source keys: the
    text's characters `start` to `end`, its words, and the positions of the measures it
    qualifies (`targets`)."""

    start: int
    end: int
    text: str
    targets: tuple[int, ...]


def _words(text: str) -> list[_Word]:
    """The words of `text` with their offsets, punctuation read as a space."""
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
    """Whether `word`'s letters before any digit are capitals, at least two of them, as in
    "IDS", "UN" and "DAC2a"."""
    head = word
    for index, char in enumerate(word):
        if char.isdigit():
            head = word[:index]
            break
    letters = [char for char in head if char.isalpha()]
    return len(letters) >= 2 and all(char.isupper() for char in letters)


def written_as_source(words: str) -> bool:
    """Whether `words`, a query's words for a source, are written as the scan matches its
    key: a name of one word of at most five characters, after any leading "the", only in
    capitals ("CRS", "UN"), so the French article "un" names no source."""
    names = _words(words)
    if len(names) > 1 and names[0].folded == "the":
        names = names[1:]
    if len(names) == 1 and len(names[0].folded) <= _ABBREVIATION_MAX_CHARS:
        return _written_in_capitals(names[0].text)
    return True


_ENGLISH_LEADS = frozenset({"the", "a", "an", "from"})


def english_source_name(name: str) -> str:
    """`name`, a source's English name, less the English articles and "from" before it and
    the words after it that name no source (`_NAME_TAIL_WORDS`): "the World Bank data" is "World Bank"."""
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
    """Whether the word run `run` occurs in `container` as whole words."""
    width = len(run)
    return any(
        tuple(container[i : i + width]) == tuple(run) for i in range(len(container) - width + 1)
    )


def _occurrences(phrase: str, words: Sequence[_Word]) -> list[tuple[int, int]]:
    """The character spans where `phrase`'s words occur as whole words in `words`."""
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
    """Find each occurrence of `entity_spans` in `words`. Assign occurrences contained
    within another entity's span to the longer entity."""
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
    """Whether `text` names only provenances and Datasets, which publish numbers and are
    never a party to a flow."""
    named = match_source_words(dictionary, text)
    if isinstance(named, SourceCollection):
        return False
    return bool(named) and all(reference.kind != "source" for reference in named)


def _key_runs(
    words: Sequence[_Word], dictionary: SourceDictionary
) -> list[tuple[int, tuple[str, ...]]]:
    """Each dictionary key `words` write, as the position of its first word and the key: at
    each word the longest key that starts there and runs over whole words, then past it."""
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
    """The references `words` resolve to in `dictionary`, a collection's members for one."""
    named = match_source_words(dictionary, words)
    members = named.members if isinstance(named, SourceCollection) else named
    return frozenset(reference.ref for reference in members)


def item_refs(dictionary: SourceDictionary, span: str, name: str) -> frozenset[str]:
    """The references an item of the read names: those of the dictionary keys its words
    write (`_key_runs`), else those of the keys its English name `name` writes."""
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
    """Where the text writes an item's words `span`: its first occurrence inside the request
    phrase's characters `phrase`, else its first anywhere, else `None`."""
    found = _occurrences(span, words)
    inside = [(s, e) for s, e in found if phrase[0] <= s and e <= phrase[1]]
    if inside:
        return inside[0]
    return found[0] if found else None


def _edition_span(
    edition: str, words: Sequence[_Word], phrase: tuple[int, int]
) -> tuple[int, int] | None:
    """The span between the first and last words of `edition` (`SourceRequest.edition`)
    found in order in `phrase`. For example, "latest vintage" matches "latest
    WEO vintage" in "the latest WEO vintage". Return `None` for the source as a whole.
    If the release words cannot be found in order, use the whole phrase so qualifiers
    inside it stay unapplied (`source_phrases`)."""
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
    """The references any of `texts`, each read whole, resolves to (`refs_named`)."""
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
    """The sources an item written at `query`'s characters `at` names, each as the
    characters it takes and the words the dictionary resolves. A key the text writes
    (`runs`, `_key_runs`) that shares characters with the item and lies `within` its request
    phrase names it where the key has the item's words ("WHO data" for "WHO") or names
    only what the item's words or English name, each read whole, or the keys its English
    name writes name ("CRS" for "the CRS", "ONE Imputed Multilateral Sectors" for "ONE
    Imputed Multilateral Sectors data"); "CRS" inside "Catholic Relief Services (CRS)",
    whose English name writes no key, names no such item. A key containing the item can
    extend past the phrase if its other words do not overlap an
    occurrence of a measure (`measures`): "ONE
    Imputed Multilateral Sectors" for the item "Imputed Multilateral Sectors", and not "OECD
    DAC" for "OECD" beside the measure "DAC ODA". With no such
    key, the item's English name read whole names the source at the item's characters
    ("Creditor Reporting System" for "SNPC"), where the item is a source or the read marks it
    as the publisher and the query writes its words as a source name can be written
    (`written_as_source`), so the read's "who" names no WHO. An organisation the read does
    not mark, whose words match no source key ("UNFPA" in "IATI spending by UNFPA"), stays
    the extraction's entity."""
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
    """The sources the read's `requests` name in `query`, in query order, read against the
    extraction's entities (`entity_spans`, the query's words for each), its `measures` and
    the code labels `index` reads in it, each with the measures it qualifies, as the module
    describes. Each asks for its source. A hit that would be contested and whose words,
    normalised (`normalise_source_text`), are among `parties` is read as a party and is no
    source: the raw-text door's reading of a contested organisation as a party.

    Each request takes the first occurrence of its phrase that no earlier request took, and
    each of its source and organisation items the occurrence of its words inside it, else
    its first anywhere (`_item_occurrence`). A request whose phrase the text does not write,
    as one inside a blanked stretch, names nothing, wherever else the text writes its
    items' words."""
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
    """The character spans of the code labels `index` reads in `query`. A caller scanning one
    query twice reads them once and passes them on as `codes`."""
    (reading,) = read_by_vocabulary([query], index, vocabularies=())
    return [(span.start, span.end) for span in reading.everywhere.spans]


def _inside_longer(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    """Whether the characters `start` to `end` lie inside one of `spans` longer than they are."""
    return any(s <= start and end <= e and e - s > end - start for s, e in spans)


def find_organisations(
    query: str,
    *,
    dictionary: SourceDictionary,
    entity_spans: Sequence[str],
    measures: Sequence[str],
    index: CodeIndex,
    codes: Sequence[tuple[int, int]] | None = None,
    requests: Sequence[SourceRequest] = (),
) -> list[OrganisationMention]:
    """The organisations `query` names that are no source and no entity, in query order,
    each with the measures it qualifies (`_attach`).

    At each word the longest run of whole words the entity pack stores as an organisation's
    name or alias (`dfo_data_tools.indexes.entity_resolution.pack.pack.organisations_named`) is one, where the query
    writes it as a name (`_names_an_organisation`). The scan then moves past it. A run
    overlapping an entity's words is no organisation, and the scan moves past the whole
    run: "Black Sea Trade and Development Bank" yields nothing where "Black Sea" is an
    entity's. A run overlapping only sources the read's `requests` name
    (`find_source_hits`) is no organisation either. The longest shorter run at the same word
    that ends before the first of those sources is one in its place: "Gates Foundation" in
    "Gates Foundation World Bank grants" where the pack stores a name running into the
    requested World Bank. With no such run the scan resumes at the first word after those
    sources, since the words before a requested source qualify it: "World Bank IDA" yields
    "IDA" where the read requests the World Bank, and nothing where "IDA" or "World Bank
    IDA" is an entity's. A run is passed over where it lies inside a longer
    code label or is a whole measure: "Global Fund" in "Global Fund disbursements to Kenya"
    is one, "World Bank" in "Ghana debt service to the World Bank" is one where the read
    requests no World Bank and a source where it does."""
    words = _words(query)
    codes = code_spans(query, index) if codes is None else codes
    sources = [
        (hit.start, hit.end)
        for hit in find_source_hits(
            query,
            dictionary=dictionary,
            entity_spans=entity_spans,
            measures=measures,
            index=index,
            codes=codes,
            requests=requests,
        )
    ]
    entities = [
        span for spans in _entity_occurrences(entity_spans, words).values() for span in spans
    ]
    measure_words = [_folded(measure) for measure in measures]
    measure_spans = [next(iter(_occurrences(measure, words)), None) for measure in measures]
    longest = longest_name_words()

    found: list[OrganisationMention] = []
    cursor = 0
    while cursor < len(words):
        width = next(
            (
                width
                for width in range(min(longest, len(words) - cursor), 0, -1)
                if _names_an_organisation(query, words[cursor : cursor + width])
            ),
            0,
        )
        if not width:
            cursor += 1
            continue
        run = words[cursor : cursor + width]
        start, end = run[0].start, run[-1].end
        if any(s < end and start < e for s, e in entities):
            cursor += width
            continue
        overlapped = [(s, e) for s, e in sources if s < end and start < e]
        if overlapped:
            first = min(s for s, _ in overlapped)
            width = next(
                (
                    shorter
                    for shorter in range(width - 1, 0, -1)
                    if words[cursor + shorter - 1].end <= first
                    and _names_an_organisation(query, words[cursor : cursor + shorter])
                ),
                0,
            )
            if not width:
                cursor = next(
                    (
                        i
                        for i in range(cursor + 1, len(words))
                        if words[i].start >= max(e for _, e in overlapped)
                    ),
                    len(words),
                )
                continue
            run = words[cursor : cursor + width]
            start, end = run[0].start, run[-1].end
        cursor += width
        key = tuple(word.folded for word in run)
        if _inside_longer(start, end, codes) or key in measure_words:
            continue
        targets = _attach(key, start, end, measure_words, measure_spans)
        found.append(OrganisationMention(start, end, query[start:end], targets))
    return found


def _names_an_organisation(query: str, run: Sequence[_Word]) -> bool:
    """Whether the words `run` of `query` are an organisation's name in the entity pack,
    written as a name. A one-word name of at most five characters is an acronym and must be
    written in capitals ("WHO", "IFC") or, capital first, as a word of a name the pack
    stores for it ("Gavi", "AfDB", "IsDB"; `dfo_data_tools.indexes.entity_resolution.pack.pack.written_as_stored`).
    Any other run must start and end with a capital ("Global Fund", "International Finance
    Corporation"), so a generic phrase listed as an alias, as "international
    finance" or "multilateral fund", names nothing. A name written in lower case reaches
    the part only as an entity the extraction returns. The scan adds what no entity
    covers."""
    first, last = run[0].text, run[-1].text
    if len(run) == 1 and len(first) <= _ABBREVIATION_MAX_CHARS:
        stored = first[:1].isupper() and written_as_stored(first)
        if not (stored or _written_in_capitals(first)):
            return False
    elif not (first[:1].isupper() and last[:1].isupper()):
        return False
    return is_organisation_name(query[run[0].start : run[-1].end])


def _attach(
    key: tuple[str, ...],
    start: int,
    end: int,
    measure_words: Sequence[tuple[str, ...]],
    spans: Sequence[tuple[int, int] | None],
) -> tuple[int, ...]:
    """The positions of the measures a source written as `key` at the query's characters
    `start` to `end` qualifies, given each measure's words and its span in the query
    (`None` where the query does not write it)."""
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
    """Each measure's span in the query, `None` where the query does not write it. Spans do
    not overlap: a longer measure takes its first occurrence first, and each shorter one the
    first occurrence left to right that no taken span covers, so in "health ODA to Kenya and
    ODA to Uganda" "health ODA" takes the first and "ODA" the second."""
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
    """The positions of the measures a stretch written as `key`, blanked at character `at`
    in `query`, qualifies: those whose words contain it, else every measure but where the
    blank lies in one clause of the query's measures (`_measure_positions`). Measures the
    query writes joined only by commas and coordinators ("ODA and OOF") share a clause, which
    runs from the first of them to the next clause's first measure. A `";"` between two
    measures parts them, a blank or one the query wrote: "aid to Kenya and education aid to Kenya, not from the OECD" leaves
    the OECD out of education aid alone, "ODA and OOF to Kenya excluding debt relief" judges
    both, and "ODA excluding debt relief and OOF to Kenya" judges ODA alone. A stretch before
    every measure, or in a query with one clause or a measure it does not write, qualifies
    every measure."""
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
    """What `scan_sources` reads in a query: each measure's source mentions
    (`per_measure`, parallel to the measures), the entity spans a source took
    (`source_entities`, a subset of the spans passed in), which are no entity, the
    stretches that leave out sources and nothing else (`source_stretches`), which their
    mentions apply, and every hit it read (`hits`), in query order. A span counts as a source
    when it occurs outside longer entity spans and all such occurrences overlap source hits.
    `stretch_targets` runs parallel to the stretches: the positions of the
    measures each qualifies, read from the clause each of its blanks lies in
    (`_stretch_attach`), every measure for a stretch with no blank. `dropped_sources` lists
    excluded sources from source-only stretches that exceeded a measure's mention length or count limits, as a
    stretch of the words the query writes for it (`ExcludedSource.span`), with the
    positions of the measures that dropped it, so the answer discloses that source and not
    the stretch's other sources, which apply. `hit_mentions` runs parallel to `hits`: for
    each measure a hit's mention qualifies, by its position, the position of that mention in
    the measure's `per_measure`, which hits of one wording and polarity share. A measure
    whose mentions were full when the hit came contains none of it. `unread` has the words of
    each source the text names that nothing read (`unread_source_keys`), in text order, which
    the answer discloses as not applied."""

    per_measure: list[tuple[SourceMention, ...]]
    source_entities: frozenset[str]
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
    """The words of each dictionary key `query` writes (`_key_runs`) that nothing read: it
    shares characters with none of `covered` (the characters of the sources the scan found
    and of the excluded items it read), no measure, no stretch's phrase or items
    (`left_out`) and no code label (`codes`), and no occurrence of an entity's words
    (`entity_spans`, which have the organisations the door added) other than one lying
    inside it, which is a word of the source's name. They come in text order without
    repeats. These name a source the read asked for nowhere: "Kenya census 2019" read with no
    request identifies the Kenya census, the entity "Kenya" a word of its name, and the answer
    says it did not apply it. "CRS" in an entity "Catholic Relief Services (CRS)" is the
    entity's, and "Ireland census" in "Northern Ireland census" the entity "Northern
    Ireland"'s."""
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
    """The refs `named` names, a collection's members each."""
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
    """The words of each source `query` writes that a parsed request read from it does not
    read (`unread_source_keys`), for a request whose sources come posted with their words and
    what each resolved to (`posted`) rather than from a scan. A source is read where the
    query writes a posted mention's words, or where its words name a ref a posted mention
    resolved to, as "SNPC" in "données du SNPC" posted as "CRS"."""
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
    """The sources `find_source_hits` finds in `query`, the text with each of the `left_out`
    stretches blanked, and those each stretch leaves out (`LeftOut.sources`), attached to the
    measures they qualify, and the entity spans they cover. Each blank of a stretch attaches
    it and its sources to the measures of the clause it lies in (`_stretch_attach`), so a
    stretch written after two measures qualifies both. A stretch with no blank, one the query
    does not write as read, leaves each source out of the measures of the clause where the
    query first writes the source's words, else of every measure, and when it leaves out
    sources alone they apply it as for a blanked one, so it is not disclosed. A measure keeps one mention per
    wording and polarity, at most `PARSED_MAX_PART_SOURCES`. Treat an entity span as a
    source when it occurs outside longer entity spans and every such occurrence overlaps
    a source hit. A stretch that
    leaves out sources alone is applied by them
    (`SourceScan.source_stretches`), and a source a full measure dropped from it is
    disclosed independently (`SourceScan.dropped_sources`). A stretch leaving out more is
    disclosed whole. A source whose every reference a stretch leaves out of a measure is
    never included for that measure, wherever else the query writes it: "World Bank data on
    debt to Kenya excluding IDS" keeps the World Bank and leaves IDS out. A source the
    `requests` name is asked for, so an excluded item the query writes outside its
    stretch's phrase (`ExcludedSource.inside` unset) leaves out no source whose hit names
    the same references: a read placing the CRS among the items of "excluding loans" in "CRS
    data on ODA to Kenya excluding loans" keeps the CRS. Exclusions apply within a
    collection: "aid to Kenya from the DAC excluding the CRS" leaves
    the CRS out. `parties` are
    organisation words read as parties, and `requests` the read's source requests
    (`find_source_hits`). A source the text names that nothing reads is unread
    (`SourceScan.unread`, `unread_source_keys`)."""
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
    # A source a request names outside every blank is asked for: an excluded item the query
    # writes outside its stretch's phrase yields to a hit naming what it names, as one the
    # read placed there wrongly. Each hit counts by its references, so a collection asked
    # for ("from the DAC") keeps an exclusion of one member ("excluding the CRS").
    requested = {refs_named(dictionary, hit.text) for hit in hits}
    owners: dict[int, int] = {}
    # The words the query writes for each excluded source's hit, which a disclosure quotes.
    written: dict[int, str] = {}
    # The references each measure's stretches leave out, which no hit of the scan includes.
    left_out_refs: list[set[str]] = [set() for _ in measures]
    stretch_targets: list[tuple[int, ...]] = []
    query_words = _words(query)
    # The words the query writes for each excluded item outside its stretch's blank, which
    # are that source's and so no entity's.
    excluded_words: list[SourceHit] = []
    for position, stretch in enumerate(left_out):
        if not stretch.at:
            # Unblanked: each source leaves out where the query writes it.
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
    # The spans of the includes the exclusions dropped whole, which no measure reads.
    covered: list[SourceHit] = []
    hit_mentions: list[dict[int, int]] = []
    # Excluded sources from source-only stretches that exceed a measure's mention length
    # or count limit, keyed by stretch and query wording, with the measures that dropped them.
    dropped: dict[tuple[int, str], set[int]] = {}
    for i in order:
        hit = hits[i]
        if hit.polarity == "include" and any(left_out_refs):
            # A source whose every reference a stretch leaves out of a measure is never
            # included for it; a collection with one member left out stays, narrowed by it.
            refs = refs_named(dictionary, hit.text)
            kept = tuple(
                target for target in hit.targets if not (refs and refs <= left_out_refs[target])
            )
            if not kept:
                # Its words still name a source, so they cover the entity spans they lie on.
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
        source_entities=covered_entities(
            query, entity_spans=entity_spans, hits=(*read, *covered, *excluded_words)
        ),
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
    """The `entity_spans` that occur in `query` and whose every occurrence shares characters
    with one of `hits`. An occurrence inside a longer entity span belongs to that span and
    does not count."""
    occurrences = _entity_occurrences(entity_spans, _words(query))
    return frozenset(
        phrase
        for phrase, spans in occurrences.items()
        if spans and all(any(s < hit.end and hit.start < e for hit in hits) for s, e in spans)
    )


def hit_references(hit: SourceHit, *, dictionary: SourceDictionary) -> tuple[SourceReference, ...]:
    """The references the words of `hit` name: the one they resolve to
    (`match_source_words`), each member of the collection they name, or each of several
    unrelated references when every one is a provenance or Dataset, as where they name a
    table (`_names_a_table`). "ONE conversion tables" names both the DAC and the IMF
    conversion tables. Words naming several references, one of them a publishing Source,
    name none."""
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
    """The references the included `hits` name (`hit_references`), in query order without
    repeats."""
    named: dict[str, SourceReference] = {}
    for hit in hits:
        if hit.polarity != "include":
            continue
        for reference in hit_references(hit, dictionary=dictionary):
            named.setdefault(reference.ref, reference)
    return tuple(named.values())


@dataclass(frozen=True, slots=True)
class SourcesAlone:
    """What a text that names sources and nothing else names (`sources_alone`): the
    references (`references`), in text order without repeats, and, parallel to the
    measures it was read against, the text's words for the tables each measure's part
    covers (`table_words`, `_table_words`)."""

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
    """The sources `query` names when it names them and nothing else, else `None`.

    `query` is read with no measure (`find_source_hits` with `measures=()`), and the
    extraction must ask for nothing beyond the request phrases (`SourceHit.phrase`) of the
    hits that name a reference (`hit_references`), which the read gives as the words that
    only say where the numbers come from: no date or operation (`dated_or_operated`), and no
    entity (`entity_spans`), dropped qualifier (`dropped_qualifiers`) or measure
    (`measures`) whose words the text writes outside every request phrase. A dropped
    qualifier the text does not write, which the extraction copies verbatim, asks for more
    too; an entity named in words the text does not write, or a measure, as "population"
    read from "Kenya census", does not. A place outside the phrases
    fails, since a listing answers no place: "CRS for Kenya" asks for data at Kenya. A place
    inside one is a word of the source's name: "Kenya" in "Kenya census". Ignore words absent
    from the extraction's fields: "show me the Kenya census" lists. A text with a
    stretch it leaves out (`left_out`) names none. "Kenya census" and "World Bank data" name
    a source alone; "Kenya census households", "Kenya census 2019", "Kenya census by
    county" and "World Bank data excluding IDA" ask for more. Each part's
    `SourcesAlone.table_words` reads the hits it covers (`_table_words`)."""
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
        or any(outside(_occurrences(measure, words)) for measure in measures)
    ):
        return None
    return SourcesAlone(
        references=references,
        table_words=_table_words(hits, query=query, measures=measures, dictionary=dictionary),
    )


def _table_words(
    hits: Sequence[SourceHit],
    *,
    query: str,
    measures: Sequence[str],
    dictionary: SourceDictionary,
) -> tuple[str, ...]:
    """For each of `measures`, the words of the `hits` its part covers that name a table, a
    provenance or Dataset (`_names_a_table`) whose name the entity pack does not list as an
    organisation, joined in text order. These are the request's words for what the part
    may measure: "Kenya census" names the Kenya Census, and "adolescent birth rate" the
    WHO's Adolescent Birth Rate table, while a publisher's name names no measure, whether
    it is a publishing Source ("World Bank") or a provenance named for its organisation
    ("UNHCR"). A part covers each hit its measure's words overlap in `query`, and each other
    hit `_attach` gives it: every part where `query` writes no measure, as where an
    extraction writes "Kenya census" as "population"."""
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


def source_phrases(phrases: Sequence[str], *, query: str, hits: Sequence[SourceHit]) -> set[str]:
    """Return qualifiers from `phrases` applied by an included source. An occurrence in
    `query` must lie inside the request phrase
    (`SourceHit.phrase`) of one of the included `hits`, which the read gives as the words
    that only say where the numbers come from: "from the CRS", "données du SNPC", "as
    reported to the DAC". A phrase asking for more than the source, as "commitments from the
    CRS", lies inside no request phrase, and the source applies none of it; nor does it apply
    a phrase overlapping the requested release (`SourceHit.edition`),
    so "from the April 2025 World Economic Outlook" and "April" alone stay unapplied where
    the answer has one WEO release. A hit lies in the
    phrase the part it qualifies dropped, so a source another part names applies nothing
    here, and a source the query leaves out applies nothing."""
    words = _words(query)
    spans = [
        (hit.phrase, hit.edition)
        for hit in hits
        if hit.polarity == "include" and hit.phrase is not None
    ]
    return {
        phrase
        for phrase in phrases
        for start, end in _occurrences(phrase, words)
        if any(
            s <= start
            and end <= e
            and (edition is None or not (start < edition[1] and edition[0] < end))
            for (s, e), edition in spans
        )
    }
