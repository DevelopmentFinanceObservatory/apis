"""Lay out a `HeadingPlan` as sentence tokens, the one builder of heading and byline tokens.

Connectives, separators and punctuation are tokens, and empty slots keep empty tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from dfo_apis.search.models.parts.departure import METHOD_REF, SOURCE_REF, UNIT_REF
from dfo_apis.search.models.terms.grammar import SentenceToken
from dfo_apis.search.render.facts.words import content_words
from dfo_apis.search.render.heading import (
    LATEST_YEAR_LABEL,
    Byline,
    Heading,
    HeadingPlan,
    HowValue,
    RolePhrase,
)
from dfo_apis.search.render.phrases.labels import (
    entity_token,
    slot_token,
    text_token,
    token_states,
)
from dfo_apis.search.render.phrases.what import lower_first_word

_BYLINE_SEPARATOR = " · "

SENTENCE_ENDS = (".", "!", "?")


def plan_tokens(plan: HeadingPlan) -> list[SentenceToken]:
    heading = heading_tokens(plan.heading)
    return [
        *heading,
        *byline_tokens(plan.byline, after_heading=any(token.text for token in heading)),
    ]


PieceKind = Literal["lead", "modifier", "noun", "extra", "unit", "role", "how", "subject", "period"]


@dataclass(frozen=True, slots=True)
class HeadingPiece:
    """One phrase of a heading's tokens: the connective before it, then its token. The lead piece
    ends with the space before the noun phrase.
    """

    kind: PieceKind
    tokens: tuple[SentenceToken, ...]
    phrase: RolePhrase | None = None


def plan_words(plan: HeadingPlan) -> frozenset[str]:
    """The content words of the rendered heading and byline, as the reader sees them. A departure's
    asked words are checked against them.
    """
    return content_words(sentence_from_plan(plan_tokens(plan)))


def heading_pieces(heading: Heading) -> list[HeadingPiece]:
    return _pieces(heading, period=True, capitalise=True)


def _pieces(heading: Heading, *, period: bool, capitalise: bool) -> list[HeadingPiece]:
    tokens, marks = _layout(heading, period=period)
    if capitalise:
        capitalize_first_token(tokens)
    ends = [start for _kind, start, _phrase in marks[1:]] + [len(tokens)]
    pieces = [
        HeadingPiece(kind=kind, tokens=tuple(tokens[start:end]), phrase=phrase)
        for (kind, start, phrase), end in zip(marks, ends, strict=True)
    ]
    if pieces and pieces[0].kind == "lead":
        _move_space_into_lead(pieces)
    return pieces


def _move_space_into_lead(pieces: list[HeadingPiece]) -> None:
    """Move the space after the possessive suffix into the lead, so a lead stated once before
    several noun phrases keeps it. A silent modifier can come first.
    """
    for index, piece in enumerate(pieces[1:], start=1):
        position = next((i for i, token in enumerate(piece.tokens) if token.text), None)
        if position is None:
            continue
        if piece.tokens[position].text == " ":
            pieces[0] = replace(pieces[0], tokens=(*pieces[0].tokens, piece.tokens[position]))
            remaining = piece.tokens[:position] + piece.tokens[position + 1 :]
            pieces[index] = replace(piece, tokens=remaining)
        return


def heading_tokens(
    heading: Heading, *, period: bool = True, claim: bool = False
) -> list[SentenceToken]:
    """The heading's tokens in possessive order. `claim` gives the form that follows a lead-in: no
    period and a lowered opening.
    """
    if claim:
        return lowered_opening(_pieces(heading, period=period, capitalise=False))
    tokens, _marks = _layout(heading, period=period)
    capitalize_first_token(tokens)
    last_text = next((token.text for token in reversed(tokens) if token.text), "")
    if last_text and not last_text.endswith(SENTENCE_ENDS):
        tokens.append(text_token("."))
    return tokens


type _Mark = tuple[PieceKind, int, RolePhrase | None]


def _layout(heading: Heading, *, period: bool) -> tuple[list[SentenceToken], list[_Mark]]:
    tokens: list[SentenceToken] = []
    marks: list[_Mark] = []

    def mark(kind: PieceKind, phrase: RolePhrase | None = None) -> None:
        marks.append((kind, len(tokens), phrase))

    if heading.lead is not None:
        mark("lead", heading.lead)
        tokens.append(_role_token(heading.lead))
        tokens.append(text_token(possessive_suffix(heading.lead.text)))
    for value in heading.modifiers:
        mark("modifier")
        _append_body_token(tokens, _how_token(value))
    noun = heading.noun
    mark("noun")
    _append_body_token(
        tokens, slot_token(noun.text, axis="what", slot=noun.slot, states=noun.states)
    )
    if heading.lead is not None:
        _lower_first_noun_word(tokens)
    for extra in heading.extras:
        mark("extra")
        _append_body_token(tokens, slot_token(extra, axis="what", slot=None))
    if heading.unit:
        mark("unit")
        _append_body_token(tokens, _heading_unit_token(heading))

    for role in heading.roles:
        mark("role", role)
        _append_connective(tokens, f" {role.preposition} ")
        tokens.append(_role_token(role))
    for value in heading.how:
        mark("how")
        if value.text:
            tokens.append(text_token(value.connective))
        tokens.append(_how_token(value))

    subject = heading.subject
    if subject is not None:
        mark("subject", subject)
        if subject.preposition is not None:
            _append_connective(tokens, f" {subject.preposition} ")
            tokens.append(_role_token(subject))
        else:
            _append_body_token(tokens, _role_token(subject))

    if period and heading.period is not None:
        mark("period")
        _append_connective(tokens, " " if heading.period.kind == "in" else ", ")
        tokens.append(slot_token(heading.period.text, axis="when", slot=heading.when_slot))
    elif period and heading.when_slot is not None:
        mark("period")
        tokens.append(slot_token("", axis="when", slot=heading.when_slot))
    return tokens, marks


def _heading_unit_token(heading: Heading) -> SentenceToken:
    text = heading.unit or ""
    if not heading.unit_states:
        return slot_token(text, axis="unit", slot=None)
    return SentenceToken(
        kind="slot",
        text=text,
        axis="unit",
        binding_ref=UNIT_REF,
        states=token_states(text, UNIT_REF, heading.unit_states),
    )


def byline_tokens(byline: Byline, *, after_heading: bool) -> list[SentenceToken]:
    """The byline's tokens. An empty source token stays in place."""
    items: list[SentenceToken] = []
    if byline.latest:
        items.append(text_token(LATEST_YEAR_LABEL))
    if byline.unit_text:
        items.append(
            SentenceToken(
                kind="slot",
                text=byline.unit_text,
                axis="unit",
                binding_ref=UNIT_REF,
                states=token_states(byline.unit_text, UNIT_REF, byline.unit_states),
            )
        )
    source = byline.source
    source_token = (
        slot_token(source.text, axis="source", slot=source.slot, states=(SOURCE_REF,))
        if source is not None
        else None
    )
    if source_token is not None and source_token.text:
        items.append(source_token)
    if byline.method:
        items.append(
            SentenceToken(
                kind="slot",
                text=byline.method,
                axis="method",
                binding_ref=METHOD_REF,
                states=[METHOD_REF],
            )
        )
    tokens: list[SentenceToken] = []
    for i, item in enumerate(items):
        if i or after_heading:
            tokens.append(text_token(_BYLINE_SEPARATOR if i else " "))
        capitalised = [item]
        capitalize_first_token(capitalised)
        tokens.extend(capitalised)
    if source_token is not None and not source_token.text:
        tokens.append(source_token)
    if items and not items[-1].text.endswith(SENTENCE_ENDS):
        tokens.append(text_token("."))
    return [token.model_copy(update={"segment": "byline"}) for token in tokens]


def sentence_from_plan(tokens: list[SentenceToken]) -> str:
    return "".join(tok.text for tok in tokens)


def _role_token(phrase: RolePhrase) -> SentenceToken:
    if phrase.axis is None:
        return slot_token(phrase.text, axis="where", slot=phrase.slot)
    return entity_token(
        phrase.text, role=phrase.axis, entity_dcids=phrase.entity_dcids, where_slot=phrase.slot
    )


def _how_token(value: HowValue) -> SentenceToken:
    if value.slot is not None:
        return slot_token(value.text, axis="how", slot=value.slot)
    return SentenceToken(kind="slot", text=value.text, axis="how", property_dcid=value.property)


def possessive_suffix(name: str) -> str:
    return "'" if name.endswith("s") else "'s"


def _lower_first_noun_word(tokens: list[SentenceToken]) -> None:
    for i, tok in enumerate(tokens[2:], start=2):
        if tok.kind == "slot" and tok.text:
            tokens[i] = tok.model_copy(update={"text": lower_first_word(tok.text)})
            return


# Pieces that open on a name or a period, whose case is kept.
_ENTITY_PIECES = frozenset({"lead", "role", "subject", "period"})


def lowered_opening(pieces: Sequence[HeadingPiece]) -> list[SentenceToken]:
    tokens = piece_tokens(pieces)
    first = next((piece for piece in pieces if any(t.text for t in piece.tokens)), None)
    if first is None or first.kind in _ENTITY_PIECES:
        return tokens
    i = next(i for i, token in enumerate(tokens) if token.text)
    tokens[i] = tokens[i].model_copy(update={"text": lower_first_word(tokens[i].text)})
    return tokens


def piece_tokens(pieces: Sequence[HeadingPiece]) -> list[SentenceToken]:
    return [token for piece in pieces for token in piece.tokens]


def _append_body_token(tokens: list[SentenceToken], token: SentenceToken) -> None:
    if token.text and any(tok.text for tok in tokens):
        tokens.append(text_token(" "))
    tokens.append(token)


def _append_connective(tokens: list[SentenceToken], text: str) -> None:
    tokens.append(text_token(text if any(tok.text for tok in tokens) else text.lstrip(" ,")))


def capitalize_first_token(tokens: list[SentenceToken]) -> None:
    for i, tok in enumerate(tokens):
        if not tok.text:
            continue
        for j, ch in enumerate(tok.text):
            if ch.isalnum():
                if ch.isalpha():
                    tokens[i] = tok.model_copy(
                        update={"text": tok.text[:j] + ch.upper() + tok.text[j + 1 :]}
                    )
                break
        return
