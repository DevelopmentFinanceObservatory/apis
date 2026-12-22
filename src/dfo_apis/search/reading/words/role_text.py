"""Map role words to flow axes and check them against query wording.

The door supplies each axis. This module checks it against query text (`contradicts`).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Literal, get_args

from dfo_apis.search.models.doors.request import ParsedPart
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.platform.vocabulary.roles import (
    ROLE_PREPOSITIONS,
    ROLE_TEXT_AXES,
    FlowFamily,
    RoleAxis,
    role_axis_for_text,
)

# Warning for parsed role_text values absent from the lexicon.
ROLE_TEXT_NOT_RECOGNISED = "role_text_not_recognised"


_DONOR_PREPS: frozenset[str] = frozenset({"from"})
_RECIPIENT_PREPS: frozenset[str] = frozenset({"to"})
assert _DONOR_PREPS | _RECIPIENT_PREPS == ROLE_PREPOSITIONS
_TOKEN_RE = re.compile(r"[a-z][a-z'\-]*[a-z]|[a-z]")

# `dfo_data_tools.platform.vocabulary.roles` has the caller lexicon of role words, so render code can read it
# without loading the engine. test_role_text.py checks it against _ROLE_AXES.
ROLE_TEXT_TO_AXIS = ROLE_TEXT_AXES


# The parties a place can be in a flow or a debt. Each is a word of the lexicon above. A
# source or creditor is the origin, a recipient or debtor the destination.
Party = Literal["source", "recipient", "creditor", "debtor"]
# "lender" and "borrower" name the debt parties too.
_PARTY_WORDS: dict[str, Party] = {party: party for party in get_args(Party)} | {
    "lender": "creditor",
    "borrower": "debtor",
}
# The parties of a debt, whose repayments run the other way (`contradicts`).
_DEBT_PARTIES: frozenset[Party] = frozenset({"creditor", "debtor"})


def party_for_text(role_text: str | None) -> Party | None:
    """The party a role text names, or None. A party word ("creditor", "lender") names one.
    Other synonyms such as `"donor"` and prepositions such as "to" name none."""
    if role_text is None:
        return None
    return _PARTY_WORDS.get(role_text.casefold())


# Canonical echo terms round-trip through the caller lexicon.
# The assertion below catches any mapping change that breaks that contract.
_AXIS_TO_ROLE_TEXT: dict[RoleAxis, str] = {"origin": "from", "destination": "to"}

assert all(role_axis_for_text(word) == axis for axis, word in _AXIS_TO_ROLE_TEXT.items()), (
    "every _AXIS_TO_ROLE_TEXT synonym must resolve back to its own axis through "
    "ROLE_TEXT_TO_AXIS; see role_text_for_axis, whose restated direction "
    "depends on it"
)


def role_text_for_axis(axis: RoleAxis) -> str:
    """Return the canonical role text for a bound axis."""
    return _AXIS_TO_ROLE_TEXT[axis]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


_OPPOSITE_PREPS: dict[RoleAxis, frozenset[str]] = {
    # Opposite-axis prepositions contradict the claimed direction.
    "origin": _RECIPIENT_PREPS,
    "destination": _DONOR_PREPS,
}


_SAME_AXIS_PREPS: dict[RoleAxis, frozenset[str]] = {
    # Same-axis prepositions support the claimed direction.
    "origin": _DONOR_PREPS,
    "destination": _RECIPIENT_PREPS,
}


def span_starts(query_tokens: Sequence[str], span_tokens: Sequence[str]) -> list[int]:
    """Return each token index where ``span_tokens`` occurs as whole words. An empty span
    occurs nowhere."""
    span_len = len(span_tokens)
    if not span_len:
        return []
    target = tuple(span_tokens)
    return [
        i
        for i in range(len(query_tokens) - span_len + 1)
        if tuple(query_tokens[i : i + span_len]) == target
    ]


def contradicts(query: str, *, span: str, axis: RoleAxis, party: Party | None) -> bool:
    """Check whether query wording contradicts a door-supplied axis for ``span``.

    Only the token before each exact occurrence counts. A supporting ``from``
    or ``to`` occurrence clears all contradictions. Otherwise any opposite
    preposition fires. Unmatched spans and spans at position 0 return false.

    The check uses the door's verbatim span to avoid name collisions and checks
    every occurrence. For ``aid to South Sudan from Sudan``, the inner
    ``Sudan`` is preceded by ``to`` but the standalone occurrence is supported
    by ``from``. The direction corpus covers 40 cases and 88 entity labels.

    A creditor or a debtor (``party``) draws no contradiction, since repayments run
    opposite to the debt and either preposition can name either party (``owed to
    China``, ``repays to China``, ``repayments from Zambia``).
    """
    span_tokens = _tokenize(span)
    query_tokens = _tokenize(query)
    preceding = [query_tokens[i - 1] for i in span_starts(query_tokens, span_tokens) if i > 0]
    return _preceding_contradicts(preceding, axis=axis, party=party)


def _preceding_contradicts(
    preceding: Sequence[str], *, axis: RoleAxis, party: Party | None
) -> bool:
    """Whether the words straight before a place's occurrences contradict `axis`: a
    supporting ``from`` or ``to`` clears every contradiction, else an opposite one fires.
    A debt party draws none (`contradicts`)."""
    if party in _DEBT_PARTIES:
        return False
    if any(word in _SAME_AXIS_PREPS[axis] for word in preceding):
        return False
    return any(word in _OPPOSITE_PREPS[axis] for word in preceding)


# The party a measure of each flow family places on each axis, read off the family's
# declaration (`dfo_data_tools.platform.vocabulary.roles.ROLE_WORDING`): a debt's origin is
# its creditor and its destination its debtor, aid's are its source and recipient.
_DEBT_AXES: Mapping[RoleAxis, Party] = {"origin": "creditor", "destination": "debtor"}
_FAMILY_PARTIES: Mapping[FlowFamily, Mapping[RoleAxis, Party]] = {
    "aid": {"origin": "source", "destination": "recipient"},
    "debt_service": _DEBT_AXES,
    "debt_stock": _DEBT_AXES,
    "debt_lending": _DEBT_AXES,
}
assert set(_FAMILY_PARTIES) == set(get_args(FlowFamily.__value__)), "a flow family has no parties"


def axis_parties(family: FlowFamily | None, axis: RoleAxis) -> frozenset[Party]:
    """The parties a measure of flow `family` allows on `axis`: a debt's creditor on the
    origin and debtor on the destination, aid's source and recipient. Empty where the
    family is unknown, so no party is known and the wording contradicts none."""
    if family is None:
        return frozenset()
    return frozenset({_FAMILY_PARTIES[family][axis]})


def role_contradicted(
    role: DoorRole, *, query: str, parties: AbstractSet[Party] | None = None
) -> bool:
    """Whether the query's wording contradicts a door-supplied `role`: the words before the
    occurrences the door tied it to (`DoorRole.preceding`), else every occurrence of its
    span in `query` (`contradicts`). The pipeline's veto and the layer-2 cache signal both
    read it.

    A role whose door named no party is read against `parties`, those the answer's flow
    family allows on its axis (`axis_parties`), where given: the wording contradicts it only when
    it contradicts every one of them, and none where the measure allows none. "debt owed to
    China" reads China, posted as the origin with no party, against a debt's creditor, whom
    "to" can name, so it vetoes nothing."""
    candidates = (role.party,) if role.party is not None or parties is None else tuple(parties)
    if not candidates:
        return False
    if role.preceding is None:
        return all(
            contradicts(query, span=role.span, axis=role.axis, party=party) for party in candidates
        )
    return all(
        _preceding_contradicts(role.preceding, axis=role.axis, party=party) for party in candidates
    )


def _occurrence_neighbours(query: str, span: str) -> list[tuple[str | None, str | None]]:
    """The word straight before each whole-word occurrence of `span` in `query`, past an
    article "the", and the word straight after it, each `None` at the query's edge."""
    query_tokens = _tokenize(query)
    span_tokens = _tokenize(span)
    neighbours: list[tuple[str | None, str | None]] = []
    for start in span_starts(query_tokens, span_tokens):
        before = start - 1
        if before >= 0 and query_tokens[before] == "the":
            before -= 1
        after = start + len(span_tokens)
        neighbours.append(
            (
                query_tokens[before] if before >= 0 else None,
                query_tokens[after] if after < len(query_tokens) else None,
            )
        )
    return neighbours


# Prepositions that place a party in a flow without naming its side ("for Kenya", "in
# Kenya", "received by Malawi"). Beside the role words they state the place's direction.
# "of" reads the direction off the measure and is not one.
_PLACING_PREPOSITIONS: frozenset[str] = frozenset(
    {
        "for", "in", "by", "at", "on", "into", "within", "across", "between", "among",
        "towards", "toward", "via", "through", "with", "against",
    }
)  # fmt: skip


def states_direction(query: str, *, span: str) -> bool:
    """Whether `query` states the direction of the place it writes as `span`: a role word
    (`role_axis_for_text`: "from", "to") or a preposition placing a party
    (`_PLACING_PREPOSITIONS`: "for", "in", "by") stands straight before an occurrence of
    its words, past an article, or a role noun straight after one (`"DAC donors"`, "G20
    creditors"). A place the query writes with none of these ("Ghana debt service", "IDA
    concessional flows", "Norway's aid", "debtors of China"), or does not write at all
    ("Norwegian aid" read as Norway), takes its direction from the measure. The word need
    not name the side the place is on: "from Kenya" states the debtor of a repayment."""
    return any(
        (
            before is not None
            and (before in _PLACING_PREPOSITIONS or role_axis_for_text(before) is not None)
        )
        or (after is not None and _noun_axis(after) is not None)
        for before, after in _occurrence_neighbours(query, span)
    )


def parsed_role_query(part: ParsedPart) -> str:
    """The query the parsed door checks `part`'s role text against: its variable text and
    each entity's text, space-separated so direction cues stay local."""
    return " ".join([part.variable_text, *(entity.text for entity in part.entities or ())])


def parsed_directions_contradicted(part: ParsedPart) -> bool:
    """Whether the parsed door would find one of `part`'s stated directions contradicted
    by its wording (`contradicts` over `parsed_role_query`), which refuses
    ``role_not_resolved``."""
    query = parsed_role_query(part)
    for entity in part.entities or ():
        axis = role_axis_for_text(entity.role_text)
        if axis is not None and contradicts(
            query, span=entity.text, axis=axis, party=party_for_text(entity.role_text)
        ):
            return True
    return False


# Words that ask for every member of what follows them: `"all donors"`, "every provider".
_EVERY_WORDS: frozenset[str] = frozenset({"all", "every", "each"})
# The every-member words that ask for one value per member, a breakdown along the axis:
# "each recipient". "all recipients" is also met by the total over them.
_BREAKDOWN_WORDS: frozenset[str] = frozenset({"every", "each"})
# Nouns that name the places on either side of a flow without naming the side: "all
# countries". The preposition that governs them names it.
_PLACE_NOUNS: frozenset[str] = frozenset({"country", "countries"})
# The axis each role preposition names.
_ROLE_PREP_AXES: dict[str, RoleAxis] = {
    prep: ROLE_TEXT_TO_AXIS[prep] for prep in _DONOR_PREPS | _RECIPIENT_PREPS
}


def fold_word(word: str) -> str:
    """`word` casefolded with its accents stripped, the form the party nouns of the other
    languages the parser serves are kept in (`_FOREIGN_PARTY_NOUNS`): "Gläubiger" reads
    "glaubiger", "beneficiário" "beneficiario"."""
    decomposed = unicodedata.normalize("NFKD", word.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


# The party nouns of the languages the parser serves besides English, singular and plural,
# by the side they name: a giver, lender or creditor on the origin, a receiver, borrower or
# debtor on the destination. Kept folded (`fold_word`).
_FOREIGN_PARTY_NOUNS: Mapping[str, RoleAxis] = {
    fold_word(noun): axis
    for axis, nouns in (
        (
            "origin",
            (
                # Spanish
                "donante", "donantes", "donador", "donadores", "proveedor", "proveedores",
                "acreedor", "acreedores", "prestamista", "prestamistas",
                # French
                "donateur", "donateurs", "donneur", "donneurs", "bailleur", "bailleurs",
                "fournisseur", "fournisseurs", "créancier", "créanciers", "prêteur",
                "prêteurs",
                # Portuguese
                "doador", "doadores", "financiador", "financiadores", "provedor",
                "provedores", "credor", "credores",
                # German
                "Geber", "Geberland", "Geberländer", "Geldgeber", "Spender", "Gläubiger",
                "Kreditgeber",
                # Swahili
                "mfadhili", "wafadhili", "mkopeshaji", "wakopeshaji", "mdai", "wadai",
            ),
        ),
        (
            "destination",
            (
                # Spanish
                "receptor", "receptores", "beneficiario", "beneficiarios", "destinatario",
                "destinatarios", "deudor", "deudores", "prestatario", "prestatarios",
                # French
                "bénéficiaire", "bénéficiaires", "destinataire", "destinataires",
                "récipiendaire", "récipiendaires", "débiteur", "débiteurs", "emprunteur",
                "emprunteurs",
                # Portuguese
                "beneficiário", "beneficiários", "recetor", "recetores", "destinatário",
                "destinatários", "devedor", "devedores", "mutuário", "mutuários",
                # German
                "Empfänger", "Empfängerland", "Empfängerländer", "Nehmerland",
                "Nehmerländer", "Schuldner", "Kreditnehmer",
                # Swahili
                "mpokeaji", "wapokeaji", "mdaiwa", "wadaiwa", "mkopaji", "wakopaji",
            ),
        ),
    )
    for noun in nouns
}  # fmt: skip


def _noun_axis(token: str) -> RoleAxis | None:
    """The axis a role noun names, singular or plural (`"donor"`, "beneficiaries"), in
    English or another language the parser serves ("donantes", "Geber",
    `_FOREIGN_PARTY_NOUNS`). A preposition names none here, since it governs the phrase and
    is no noun of it."""
    if token in _ROLE_PREP_AXES:
        return None
    return (
        role_axis_for_text(token)
        or role_axis_for_text(_singular(token))
        or _FOREIGN_PARTY_NOUNS.get(fold_word(token))
    )


def _singular(token: str) -> str:
    """The singular of a plural noun ("beneficiaries", `"donors"`); other tokens lose only a
    final "s"."""
    return token[:-3] + "y" if token.endswith("ies") else token.removesuffix("s")


def _governing_axes(query_tokens: list[str], phrase_tokens: list[str]) -> set[RoleAxis]:
    """The axes the role prepositions directly before each occurrence of the phrase name."""
    return {
        axis
        for start in span_starts(query_tokens, phrase_tokens)
        if start > 0 and (axis := _ROLE_PREP_AXES.get(query_tokens[start - 1])) is not None
    }


def _after_role_prep(tokens: list[str]) -> list[str]:
    """`tokens` past a leading role preposition ("to all recipients" -> "all recipients")."""
    return tokens[1:] if tokens and tokens[0] in _ROLE_PREP_AXES else tokens


def every_member_breakdown(phrase: str) -> bool:
    """Whether an every-member ``phrase`` (`every_member_axis`) asks for one value per
    member of its axis: ``each recipient`` and ``to every provider`` do, while ``all
    recipients`` is also met by the total over them."""
    rest = _after_role_prep(_tokenize(phrase))
    return bool(rest) and rest[0] in _BREAKDOWN_WORDS


def every_member_axis(phrase: str, *, query: str) -> RoleAxis | None:
    """The flow axis whose every member ``phrase`` asks for, or None.

    The phrase is an optional ``from`` or ``to``, then ``all``, ``every`` or ``each``, an
    optional ``the``, and nouns that each name a role (``all donors``, ``every provider``,
    ``to all creditors``) or a place on either side (``all countries``, ``all donor
    countries``). A role noun names the axis, so ``to all creditors`` asks for every
    origin. Place nouns alone take the axis of the preposition that governs them: the one in
    the phrase, or the one immediately before it in ``query``, which must name a single
    axis. Any other word, two role nouns on opposite axes, or no axis gives None, so ``in
    all sectors`` and ``all bilateral donors`` ask for no role.
    """
    tokens = _tokenize(phrase)
    prep_axis = _ROLE_PREP_AXES.get(tokens[0]) if tokens else None
    rest = _after_role_prep(tokens)
    if not rest or rest[0] not in _EVERY_WORDS:
        return None
    named = _nouns_axes(rest[1:])
    if named is None:
        return None
    if not named:
        named = {prep_axis} if prep_axis is not None else _governing_axes(_tokenize(query), tokens)
    return next(iter(named)) if len(named) == 1 else None


def _nouns_axes(tokens: list[str]) -> set[RoleAxis] | None:
    """The axes the nouns of `tokens`, past an optional ``the``, name: empty for place
    nouns alone (``countries``), None for no noun or any word that names neither a role nor
    a place."""
    nouns = tokens[1:] if tokens[:1] == ["the"] else tokens
    if not nouns:
        return None
    named: set[RoleAxis] = set()
    for token in nouns:
        if token in _PLACE_NOUNS:
            continue
        axis = _noun_axis(token)
        if axis is None:
            return None
        named.add(axis)
    return named


def party_nouns_axis(tokens: list[str]) -> RoleAxis | None:
    """The one flow axis the nouns of `tokens` name (`_nouns_axes`), or None: ``donors``
    and ``donor countries`` name origin, ``recipients`` destination. Place nouns alone
    (``countries``), any other word, or role nouns on both axes name none."""
    named = _nouns_axes(tokens)
    return next(iter(named)) if named is not None and len(named) == 1 else None


# Role words that name a side of a flow, or something other than a party ("which sources
# cover debt", "emissions target"), so alone they name no set of places.
_NO_PARTY_WORDS: frozenset[str] = frozenset({"origin", "destination", "source", "target"})


@dataclass(frozen=True, slots=True)
class RoleSet:
    """A set of places a question names by a role word: the `word` in the singular ("donor"
    in "donors' GDP") and the flow `axis` it names. `side` marks a word of `_NO_PARTY_WORDS`
    ("by country of destination"), which names the side and no set of places."""

    word: str
    axis: RoleAxis
    side: bool = False


def role_sets(text: str) -> tuple[RoleSet, ...]:
    """The sets of places ``text`` names by a role word, in order, one per axis.

    A party noun names a set where it is plural, ends the text or has a place noun after it:
    ``donors give``, ``each donor``, ``all donor countries``. Before any other word a
    singular one is part of a name or a compound, so ``Creditor Reporting System`` and
    ``donor funds`` name none.
    """
    words = [token.text.casefold().removesuffix("'s") for token in word_tokens(text)]
    found: dict[RoleAxis, RoleSet] = {}
    for word, after in zip(words, [*words[1:], None], strict=True):
        axis = _noun_axis(word)
        if axis is None or _singular(word) in _NO_PARTY_WORDS:
            continue
        if after is None or after in _PLACE_NOUNS or _singular(word) != word:
            found.setdefault(axis, RoleSet(word=_singular(word), axis=axis))
    return tuple(found.values())


def named_sides(text: str) -> tuple[RoleSet, ...]:
    """The flow sides ``text`` names by a word that names no party (`_NO_PARTY_WORDS`:
    ``by country of destination``), one per axis."""
    words = [_singular(token.text.casefold().removesuffix("'s")) for token in word_tokens(text)]
    found = {
        axis: RoleSet(word=word, axis=axis, side=True)
        for word in words
        if word in _NO_PARTY_WORDS and (axis := _noun_axis(word)) is not None
    }
    return tuple(found.values())


def names_flow_parties(words: Iterable[str]) -> bool:
    """Whether `words`, a breakdown phrase's content words, are all role nouns or place
    nouns (`_nouns_axes`): `"donor"`, `"donors"`, "recipient countries", "countries". A
    breakdown over them asks one value per party on a side of the flow."""
    return _nouns_axes(sorted(words)) is not None


# Connectives that ask for one value per member of the role nouns after them: `"by donor"`,
# "across recipients". "for" asks it only before "each" or "every" (`"for each donor"`).
_BREAKDOWN_CONNECTIVES: frozenset[str] = frozenset({"by", "across"})


def breakdown_axis(phrase: str, *, query: str) -> RoleAxis | None:
    """The flow axis whose members ``phrase`` asks one value each for, or None.

    The phrase is ``by`` or ``across`` and role nouns (``by donor``, ``across the
    recipients``, ``by creditor``), or an every-member phrase that asks for the breakdown
    (`every_member_axis`, `every_member_breakdown`: ``each donor``, ``from every
    provider``), after an optional ``by``, ``across`` or ``for`` (``for each donor``). Place
    nouns alone after ``by`` or ``across`` name no side (``by country``), and ``all``
    phrases ask for no breakdown, since the total over the members meets them.
    """
    tokens = _tokenize(phrase)
    if (
        tokens
        and tokens[0] in _BREAKDOWN_CONNECTIVES
        and not _BREAKDOWN_WORDS.intersection(tokens[1:2])
    ):
        named = _nouns_axes(tokens[1:])
        return next(iter(named)) if named is not None and len(named) == 1 else None
    return every_member_breakdown_axis(phrase, query=query)


def every_member_breakdown_axis(phrase: str, *, query: str) -> RoleAxis | None:
    """The flow axis whose members an each or every ``phrase`` asks one value each for, or
    None: the every-member half of `breakdown_axis` (``each donor``, ``for each donor``, ``by
    every recipient``), which asks for the breakdown regardless of the operation. ``by``
    or ``across`` and role nouns alone (``by donor``) give None."""
    tokens = _tokenize(phrase)
    if tokens and (tokens[0] in _BREAKDOWN_CONNECTIVES or tokens[0] == "for"):
        tokens = tokens[1:]
    rest = " ".join(tokens)
    return every_member_axis(rest, query=query) if every_member_breakdown(rest) else None


@dataclass(frozen=True, slots=True)
class DoorRole:
    """One occurrence of a door-supplied flow axis and its verbatim text span.

    The span is preserved in the part's role query. A name can occur on both axes, so each
    occurrence has its entry. ``stated`` is whether the request's words give
    the place its direction. A parsed part's role text always does. ``members`` is
    whether the occurrence asks for the members of the set the name names
    (`ParsedEntity.members`), on its end alone (`asks_members`). ``party`` is the place's
    party when the door names one (`party_for_text`), which `contradicts` reads.
    ``preceding`` is the word straight before each occurrence of the place the role is tied
    to, which `role_contradicted` reads in place of the role query, so another measure's
    wording of the same place does not veto it. None reads every occurrence in the role
    query, as the parsed door's part-local query does.
    """

    axis: RoleAxis
    span: str
    stated: bool = True
    members: bool = False
    party: Party | None = None
    # The evidence a role is checked against, so two mentions alike in every reading
    # compare equal whatever occurrences each is tied to.
    preceding: tuple[str, ...] | None = field(default=None, compare=False)


def asks_members(roles: Sequence[DoorRole], axis: RoleAxis | None, *, asked: bool) -> bool:
    """Whether a name whose directed occurrences are `roles` asks for its set's members on
    the `axis` end, where `asked` is whether any occurrence of the name asks for them
    (`ResolveState.member_entities`).

    An occurrence that asks for the members asks on its end, so one name can read a
    place as its members on one end and whole on the other. A name no directed occurrence
    asks the members of, whose ask came with no end, asks them on every end it has.
    """
    if not any(role.members for role in roles):
        return asked
    return any(role.members and role.axis == axis for role in roles)


# A word of the direction veto: letters and digits, joined across a hyphen or apostrophe,
# so a place inside a longer name ("Guinea" in "Guinea-Bissau") is no occurrence of it.
_VETO_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019-][^\W_]+)*")

_POSSESSIVE_RE = re.compile(r"(.+)['\u2019]s")


def _veto_words(text: str) -> list[str]:
    """The casefolded words of `text` the direction veto reads (`_VETO_WORD_RE`), a
    possessive split from its place ("Kenya's" as "kenya", "s"), so the place is an
    occurrence and the cue "Kenya's" or "'s" a run written with it."""
    tokens: list[str] = []
    for word in _VETO_WORD_RE.findall(text.casefold()):
        if possessive := _POSSESSIVE_RE.fullmatch(word):
            tokens += [possessive.group(1), "s"]
        else:
            tokens.append(word)
    return tokens


def uncued_veto_words(places: Sequence[str | None], *, query: str) -> list[tuple[str, ...]]:
    """For each of `places`, the words of a place with a role, None for one with none, the
    word straight before each of its occurrences in `query`, which the direction veto
    reads (`role_contradicted`). A reader that posts no cue, as the parser service does,
    ties each role to every occurrence of its place."""
    return _tied_veto_words(
        [_veto_words(place or "") for place in places],
        directed=[place is not None for place in places],
        cued=[set() for _ in places],
        words=_veto_words(query),
    )


def _tied_veto_words(
    places: Sequence[Sequence[str]],
    *,
    directed: Sequence[bool],
    cued: Sequence[set[int]],
    words: Sequence[str],
) -> list[tuple[str, ...]]:
    """For each place's words in `places`, the word of `words` straight before each
    occurrence its role is tied to: the starts its cue is written with (`cued`), else every
    occurrence no other role is tied to, else every occurrence. A place not `directed` has
    no role, so its entry is empty."""
    cued_by_any_role = set().union(*cued)
    preceding: list[tuple[str, ...]] = []
    for place, has_role, tied in zip(places, directed, cued, strict=True):
        if not has_role:
            preceding.append(())
            continue
        if not tied:
            starts = set(span_starts(words, place))
            tied = (starts - cued_by_any_role) or starts
        preceding.append(tuple(words[start - 1] for start in sorted(tied) if start > 0))
    return preceding
