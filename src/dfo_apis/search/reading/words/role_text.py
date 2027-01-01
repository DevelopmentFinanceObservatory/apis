"""Map door-supplied role words to flow axes and check them against the query's wording."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Literal, get_args

from dfo_apis.search.models.request import ParsedPart
from dfo_data_tools.platform.vocabulary.roles import (
    ROLE_PREPOSITIONS,
    ROLE_TEXT_AXES,
    FlowFamily,
    RoleAxis,
    role_axis_for_text,
)

ROLE_TEXT_NOT_RECOGNISED = "role_text_not_recognised"


_DONOR_PREPS: frozenset[str] = frozenset({"from"})
_RECIPIENT_PREPS: frozenset[str] = frozenset({"to"})
assert _DONOR_PREPS | _RECIPIENT_PREPS == ROLE_PREPOSITIONS
_TOKEN_RE = re.compile(r"[a-z][a-z'\-]*[a-z]|[a-z]")

# The lexicon lives in the vocabulary module so render code need not load the engine; a test checks
# it against `_ROLE_AXES`.
ROLE_TEXT_TO_AXIS = ROLE_TEXT_AXES


Party = Literal["source", "recipient", "creditor", "debtor"]
_PARTY_WORDS: dict[str, Party] = {party: party for party in get_args(Party)} | {
    "lender": "creditor",
    "borrower": "debtor",
}
# Debt repayments run the other way.
_DEBT_PARTIES: frozenset[Party] = frozenset({"creditor", "debtor"})


def party_for_text(role_text: str | None) -> Party | None:
    """Only a party word names a party; synonyms such as "donor" name none."""
    if role_text is None:
        return None
    return _PARTY_WORDS.get(role_text.casefold())


# Echo terms must round-trip through the caller lexicon, asserted below.
_AXIS_TO_ROLE_TEXT: dict[RoleAxis, str] = {"origin": "from", "destination": "to"}

assert all(role_axis_for_text(word) == axis for axis, word in _AXIS_TO_ROLE_TEXT.items()), (
    "every _AXIS_TO_ROLE_TEXT synonym must resolve back to its own axis through "
    "ROLE_TEXT_TO_AXIS; see role_text_for_axis, whose restated direction "
    "depends on it"
)


def role_text_for_axis(axis: RoleAxis) -> str:
    return _AXIS_TO_ROLE_TEXT[axis]


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


_OPPOSITE_PREPS: dict[RoleAxis, frozenset[str]] = {
    "origin": _RECIPIENT_PREPS,
    "destination": _DONOR_PREPS,
}


_SAME_AXIS_PREPS: dict[RoleAxis, frozenset[str]] = {
    "origin": _DONOR_PREPS,
    "destination": _RECIPIENT_PREPS,
}


def span_starts(query_tokens: Sequence[str], span_tokens: Sequence[str]) -> list[int]:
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
    """Whether the word before a span's occurrences contradicts the supplied `axis`.

    Any supporting "from" or "to" occurrence clears all contradictions. A debt party draws none,
    since either preposition can name either party.
    """
    span_tokens = _tokenize(span)
    query_tokens = _tokenize(query)
    preceding = [query_tokens[i - 1] for i in span_starts(query_tokens, span_tokens) if i > 0]
    return _preceding_contradicts(preceding, axis=axis, party=party)


def _preceding_contradicts(
    preceding: Sequence[str], *, axis: RoleAxis, party: Party | None
) -> bool:
    if party in _DEBT_PARTIES:
        return False
    if any(word in _SAME_AXIS_PREPS[axis] for word in preceding):
        return False
    return any(word in _OPPOSITE_PREPS[axis] for word in preceding)


_DEBT_AXES: Mapping[RoleAxis, Party] = {"origin": "creditor", "destination": "debtor"}
_FAMILY_PARTIES: Mapping[FlowFamily, Mapping[RoleAxis, Party]] = {
    "aid": {"origin": "source", "destination": "recipient"},
    "debt_service": _DEBT_AXES,
    "debt_stock": _DEBT_AXES,
    "debt_lending": _DEBT_AXES,
}
assert set(_FAMILY_PARTIES) == set(get_args(FlowFamily.__value__)), "a flow family has no parties"


def axis_parties(family: FlowFamily | None, axis: RoleAxis) -> frozenset[Party]:
    """Empty where the family is unknown, so the wording contradicts no party."""
    if family is None:
        return frozenset()
    return frozenset({_FAMILY_PARTIES[family][axis]})


def role_contradicted(
    role: DoorRole, *, query: str, parties: AbstractSet[Party] | None = None
) -> bool:
    """Whether the query's wording contradicts a door-supplied role.

    A role with no party is judged against every one of `parties`, so "debt owed to China" does not
    veto a creditor.
    """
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


# "of" is left out: it takes the direction from the measure.
_PLACING_PREPOSITIONS: frozenset[str] = frozenset(
    {
        "for", "in", "by", "at", "on", "into", "within", "across", "between", "among",
        "towards", "toward", "via", "through", "with", "against",
    }
)  # fmt: skip


def states_direction(query: str, *, span: str) -> bool:
    """Whether the query states the place's direction, by a role word, placing preposition or role
    noun.

    The word need not name the right side: "from Kenya" can state a repayment's debtor.
    """
    return any(
        (
            before is not None
            and (before in _PLACING_PREPOSITIONS or role_axis_for_text(before) is not None)
        )
        or (after is not None and _noun_axis(after) is not None)
        for before, after in _occurrence_neighbours(query, span)
    )


def parsed_role_query(part: ParsedPart) -> str:
    """Space-separated, so direction cues stay local."""
    return " ".join([part.variable_text, *(entity.text for entity in part.entities or ())])


def parsed_directions_contradicted(part: ParsedPart) -> bool:
    query = parsed_role_query(part)
    for entity in part.entities or ():
        axis = role_axis_for_text(entity.role_text)
        if axis is not None and contradicts(
            query, span=entity.text, axis=axis, party=party_for_text(entity.role_text)
        ):
            return True
    return False


_EVERY_WORDS: frozenset[str] = frozenset({"all", "every", "each"})
# "all recipients" is also met by the total; "each" asks a value per member.
_BREAKDOWN_WORDS: frozenset[str] = frozenset({"every", "each"})
_PLACE_NOUNS: frozenset[str] = frozenset({"country", "countries"})
_ROLE_PREP_AXES: dict[str, RoleAxis] = {
    prep: ROLE_TEXT_TO_AXIS[prep] for prep in _DONOR_PREPS | _RECIPIENT_PREPS
}


def fold_word(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


# Kept folded (`fold_word`).
_FOREIGN_PARTY_NOUNS: Mapping[str, RoleAxis] = {
    fold_word(noun): axis
    for axis, nouns in (
        (
            "origin",
            (
                "donante", "donantes", "donador", "donadores", "proveedor", "proveedores",
                "acreedor", "acreedores", "prestamista", "prestamistas",
                "donateur", "donateurs", "donneur", "donneurs", "bailleur", "bailleurs",
                "fournisseur", "fournisseurs", "créancier", "créanciers", "prêteur",
                "prêteurs",
                "doador", "doadores", "financiador", "financiadores", "provedor",
                "provedores", "credor", "credores",
                "Geber", "Geberland", "Geberländer", "Geldgeber", "Spender", "Gläubiger",
                "Kreditgeber",
                "mfadhili", "wafadhili", "mkopeshaji", "wakopeshaji", "mdai", "wadai",
            ),
        ),
        (
            "destination",
            (
                "receptor", "receptores", "beneficiario", "beneficiarios", "destinatario",
                "destinatarios", "deudor", "deudores", "prestatario", "prestatarios",
                "bénéficiaire", "bénéficiaires", "destinataire", "destinataires",
                "récipiendaire", "récipiendaires", "débiteur", "débiteurs", "emprunteur",
                "emprunteurs",
                "beneficiário", "beneficiários", "recetor", "recetores", "destinatário",
                "destinatários", "devedor", "devedores", "mutuário", "mutuários",
                "Empfänger", "Empfängerland", "Empfängerländer", "Nehmerland",
                "Nehmerländer", "Schuldner", "Kreditnehmer",
                "mpokeaji", "wapokeaji", "mdaiwa", "wadaiwa", "mkopaji", "wakopaji",
            ),
        ),
    )
    for noun in nouns
}  # fmt: skip


def _noun_axis(token: str) -> RoleAxis | None:
    """Prepositions name no axis here."""
    if token in _ROLE_PREP_AXES:
        return None
    return (
        role_axis_for_text(token)
        or role_axis_for_text(_singular(token))
        or _FOREIGN_PARTY_NOUNS.get(fold_word(token))
    )


def _singular(token: str) -> str:
    return token[:-3] + "y" if token.endswith("ies") else token.removesuffix("s")


def _governing_axes(query_tokens: list[str], phrase_tokens: list[str]) -> set[RoleAxis]:
    return {
        axis
        for start in span_starts(query_tokens, phrase_tokens)
        if start > 0 and (axis := _ROLE_PREP_AXES.get(query_tokens[start - 1])) is not None
    }


def _after_role_prep(tokens: list[str]) -> list[str]:
    return tokens[1:] if tokens and tokens[0] in _ROLE_PREP_AXES else tokens


def every_member_breakdown(phrase: str) -> bool:
    rest = _after_role_prep(_tokenize(phrase))
    return bool(rest) and rest[0] in _BREAKDOWN_WORDS


def every_member_axis(phrase: str, *, query: str) -> RoleAxis | None:
    """The flow axis whose every member `phrase` asks for, or None.

    An optional "from" or "to", then "all", "every" or "each" and role or place nouns. Place nouns
    take the preposition's axis. Any other word or conflicting axes give None.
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
    """Empty for place nouns alone; None for no noun or any other word."""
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
    named = _nouns_axes(tokens)
    return next(iter(named)) if named is not None and len(named) == 1 else None


def names_flow_parties(words: Iterable[str]) -> bool:
    return _nouns_axes(sorted(words)) is not None


# "for" asks it only before "each" or "every".
_BREAKDOWN_CONNECTIVES: frozenset[str] = frozenset({"by", "across"})


def breakdown_axis(phrase: str, *, query: str) -> RoleAxis | None:
    """The flow axis whose members `phrase` asks a value each for, or None.

    "by" or "across" with place nouns alone names no side, and "all" is met by the total.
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
    tokens = _tokenize(phrase)
    if tokens and (tokens[0] in _BREAKDOWN_CONNECTIVES or tokens[0] == "for"):
        tokens = tokens[1:]
    rest = " ".join(tokens)
    return every_member_axis(rest, query=query) if every_member_breakdown(rest) else None


@dataclass(frozen=True, slots=True)
class DoorRole:
    """One occurrence of a door-supplied flow axis and its verbatim span.

    `preceding` is the words before the occurrences this role is tied to, read in place of the role
    query so another measure's wording does not veto it. None reads every occurrence.
    """

    axis: RoleAxis
    span: str
    stated: bool = True
    members: bool = False
    party: Party | None = None
    # Left out of equality, so two mentions alike in every reading compare equal.
    preceding: tuple[str, ...] | None = field(default=None, compare=False)


def asks_members(roles: Sequence[DoorRole], axis: RoleAxis | None, *, asked: bool) -> bool:
    """Each occurrence asks on its end, so a name can be members on one end and whole on the other.
    An ask with no end applies to every end.
    """
    if not any(role.members for role in roles):
        return asked
    return any(role.members and role.axis == axis for role in roles)


# Joined across hyphens and apostrophes, so "Guinea" is no occurrence inside "Guinea-Bissau".
_VETO_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019-][^\W_]+)*")

_POSSESSIVE_RE = re.compile(r"(.+)['\u2019]s")


def _veto_words(text: str) -> list[str]:
    """Possessives are split from their place."""
    tokens: list[str] = []
    for word in _VETO_WORD_RE.findall(text.casefold()):
        if possessive := _POSSESSIVE_RE.fullmatch(word):
            tokens += [possessive.group(1), "s"]
        else:
            tokens.append(word)
    return tokens


def uncued_veto_words(places: Sequence[str | None], *, query: str) -> list[tuple[str, ...]]:
    """For a reader that posts no cue, so each role is tied to every occurrence of its place."""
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
    """A role is tied to its cued occurrences, else those no other role claims, else all."""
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
