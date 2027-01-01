"""Compose the envelope's sentence plan from the response parts, with no I/O.

Definite parts join their headings into one sentence, else each part has its sentence. Anything two
parts state alike is stated once with no part index. A part folded into an earlier part's Spec
states that part's heading and byline, but its assumptions, built from its request, can differ.
Tokens get their part index once, at the end.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Part,
    UnsupportedPart,
)
from dfo_apis.search.models.terms.grammar import (
    SentenceToken,
)
from dfo_apis.search.models.terms.vocab import (
    SentenceSegment,
)
from dfo_apis.search.render.heading import Byline, HeadingPlan, heading_for
from dfo_apis.search.render.join import Owned, capitalised, join_headings, join_phrases, owned
from dfo_apis.search.render.parts.assumptions import clause_tokens
from dfo_apis.search.render.parts.no_data import composed_variable_outcome
from dfo_apis.search.render.phrases.labels import text_token
from dfo_apis.search.render.phrases.what import lower_first_word
from dfo_apis.search.render.tokens import (
    SENTENCE_ENDS,
    byline_tokens,
    capitalize_first_token,
    heading_tokens,
    plan_tokens,
    sentence_from_plan,
)


def compose_envelope_sentence(parts: Sequence[Part]) -> tuple[str, list[SentenceToken]] | None:
    """The envelope sentence and plan, or None when no part has a sentence.

    A lone part that is not definite is mirrored verbatim. Token indices refer to the original
    `parts`, including gaps left by folded parts.
    """
    contributing = [(index, part) for index, part in enumerate(parts) if not _is_folded(part)]
    if not contributing or not any(_has_own_sentence(part) for _, part in contributing):
        return None
    if len(contributing) == 1 and not isinstance(contributing[0][1], DefinitePart):
        index, part = contributing[0]
        composed = owned(index, _own_plan(part))
    else:
        plans = {
            index: heading_for(part.spec)
            for index, part in contributing
            if isinstance(part, DefinitePart)
        }
        groups = _fold_groups(parts, contributing)
        composed = _unowned_by_folds(
            _compose_general(contributing, plans, groups),
            frozenset(index for index, group in groups.items() if len(group) > 1),
        )
    plan = [
        token.model_copy(update={"part_index": owner})
        for owner, token in [*_opener(parts), *composed]
    ]
    return sentence_from_plan(plan), plan


def part_sentence_plan(
    heading: Sequence[SentenceToken], departures: Sequence[str], assumptions: Sequence[str]
) -> list[SentenceToken]:
    """A definite part's sentence: heading and byline, then departures, then the assumptions clause."""
    chunks = _stated_once([_departure_sentence(text, 0) for text in departures])
    clause = _clause([(0, text) for text in dict.fromkeys(assumptions)])
    composed = _joined_sentences([*chunks, *([clause] if clause else [])], before=owned(0, heading))
    return _tokens(composed)


def _opener(parts: Sequence[Part]) -> list[Owned]:
    """ "Answered N of M parts." when statuses differ and at least one part is definite, else
    nothing.
    """
    answered = sum(isinstance(part, DefinitePart) for part in parts)
    if len({part.status for part in parts}) < 2 or not answered:
        return []
    opener = f"Answered {answered} of {len(parts)} parts."
    return owned(
        None,
        [
            SentenceToken(kind="text", text=opener, segment="coverage"),
            SentenceToken(kind="text", text=" ", segment="coverage"),
        ],
    )


def _is_folded(part: Part) -> bool:
    return any(warning.code == "binding_folded" for warning in part.warnings)


def _has_own_sentence(part: Part) -> bool:
    if isinstance(part, DefinitePart):
        return part.spec.resolved.sentence_plan is not None
    return part.sentence_plan is not None


def _fold_groups(
    parts: Sequence[Part], contributing: list[tuple[int, Part]]
) -> dict[int, list[tuple[int, Part]]]:
    """Each contributing part by index, with itself first and then the later parts folded into it. A
    separate part can have the same spec_id and takes no folds.
    """
    groups = {index: [(index, part)] for index, part in contributing}
    folded_into: dict[str, int] = {}
    for index, part in contributing:
        if isinstance(part, DefinitePart) and not part.separate:
            folded_into.setdefault(part.spec.spec_id, index)
    for index, part in enumerate(parts):
        if (
            isinstance(part, DefinitePart)
            and _is_folded(part)
            and (first := folded_into.get(part.spec.spec_id)) is not None
            and first < index
        ):
            groups[first].append((index, part))
    return groups


def _assumption_items(parts: Sequence[tuple[int, Part]]) -> list[tuple[int | None, str]]:
    holders: dict[str, set[int]] = {}
    for index, part in parts:
        for item in part.assumptions:
            holders.setdefault(item.text, set()).add(index)
    return [
        (next(iter(owners)) if len(owners) == 1 else None, text) for text, owners in holders.items()
    ]


def _unowned_by_folds(composed: list[Owned], folded_into: frozenset[int]) -> list[Owned]:
    return [
        (None, token) if owner in folded_into and token.segment not in _TRAILING else (owner, token)
        for owner, token in composed
    ]


def _compose_general(
    contributing: list[tuple[int, Part]],
    plans: Mapping[int, HeadingPlan],
    groups: Mapping[int, list[tuple[int, Part]]],
) -> list[Owned]:
    if len(plans) == len(contributing):
        joined = _compose_joined(contributing, plans, groups)
        if joined is not None:
            return joined
    return _compose_per_part(contributing, plans, groups)


def _compose_joined(
    contributing: list[tuple[int, Part]],
    plans: Mapping[int, HeadingPlan],
    groups: Mapping[int, list[tuple[int, Part]]],
) -> list[Owned] | None:
    """One joined sentence for the definite parts, or None when the bylines differ, since one byline
    could not say which part each item is for.

    Bylines agree when their tokens are equal, refs included: units that read alike can state
    different refs.
    """
    headings = {index: heading_tokens(plans[index].heading) for index, _part in contributing}
    after_heading = {
        index: any(token.text for token in tokens) for index, tokens in headings.items()
    }
    bylines = {
        index: byline_tokens(plans[index].byline, after_heading=after_heading[index])
        for index in headings
    }
    first_index = contributing[0][0]
    shown = [token for token in bylines[first_index] if token.text]
    if any([token for token in tokens if token.text] != shown for tokens in bylines.values()):
        return None

    composed = join_headings([(index, plans[index].heading) for index, _part in contributing])
    if composed is None:
        composed = _joined_sentences(
            _stated_once([owned(index, tokens) for index, tokens in headings.items()])
        )
    composed.extend(owned(None, shown))
    placeholders = {
        index: [token for token in tokens if not token.text] for index, tokens in bylines.items()
    }
    if len({_placeholder_key(plans[index].byline) for index in bylines}) == 1:
        composed.extend(owned(None, placeholders[first_index]))
    else:
        composed.extend(
            (index, token) for index, tokens in placeholders.items() for token in tokens
        )
    departures = _stated_once(
        [_departure_sentence(text, index) for index, part in contributing for text in _texts(part)]
    )
    clause = _clause(
        _assumption_items([member for index, _part in contributing for member in groups[index]])
    )
    return _joined_sentences([*departures, *([clause] if clause else [])], before=composed)


def _placeholder_key(byline: Byline) -> Hashable:
    source = byline.source
    if source is None or source.text:
        return ()
    return (source.slot.key.as_ref() if source.slot else None,)


def _compose_per_part(
    contributing: list[tuple[int, Part]],
    plans: Mapping[int, HeadingPlan],
    groups: Mapping[int, list[tuple[int, Part]]],
) -> list[Owned]:
    """One sentence per part in part order, each followed by its departures and clause."""
    refusals = _shared_refusals(contributing)
    chunks: list[list[Owned]] = []
    for index, part in contributing:
        if isinstance(part, DefinitePart):
            sentence = owned(index, plan_tokens(plans[index]))
            texts = _texts(part)
            clause = _clause(_assumption_items(groups[index]))
        else:
            tokens = _unresolved_sentence(part)
            sentence = refusals.get(
                index,
                owned(index, [token for token in tokens if token.segment not in _TRAILING]),
            )
            texts = [
                token.text for token in tokens if token.segment == "departure" and token.text != " "
            ]
            clause = owned(index, _own_clause(tokens))
        if sentence:
            chunks.append(sentence)
        chunks.extend(_departure_sentence(text, index) for text in texts)
        if clause:
            chunks.append(clause)
    return _joined_sentences(_statements_stated_once(chunks))


def _statements_stated_once(chunks: list[list[Owned]]) -> list[list[Owned]]:
    """State each repeated sentence once. A sentence with a different clause is kept, so each clause
    follows its part's sentence. A departure after another part's sentence is kept, so the reader
    sees which part each limit belongs to.
    """
    statements: list[_Statement] = []
    for chunk in chunks:
        if _is_trailing(chunk) and statements:
            statements[-1].add(chunk)
        else:
            statements.append(_Statement(chunk))
    kept: list[_Statement] = []
    for statement in statements:
        earlier = next((seen for seen in kept if seen.repeated_by(statement)), None)
        if earlier is None:
            kept.append(statement)
        else:
            earlier.absorb(statement)
    return [chunk for statement in kept for chunk in statement.chunks()]


class _Statement:
    """A statement opened by a departure or clause has no sentence."""

    def __init__(self, chunk: list[Owned]) -> None:
        self.sentence: list[Owned] = []
        self.departures: list[list[Owned]] = []
        self.clauses: list[list[Owned]] = []
        if _is_trailing(chunk):
            self.add(chunk)
        else:
            self.sentence = chunk

    def add(self, chunk: list[Owned]) -> None:
        run = self.clauses if chunk[0][1].segment == "assumption" else self.departures
        earlier = next((i for i, seen in enumerate(run) if _same_text(seen, chunk)), None)
        if earlier is None:
            run.append(chunk)
        else:
            run[earlier] = owned(None, _tokens(chunk))

    def repeated_by(self, other: _Statement) -> bool:
        return (
            bool(self.sentence)
            and _same_text(self.sentence, other.sentence)
            and len(self.clauses) == len(other.clauses)
            and all(_same_text(a, b) for a, b in zip(self.clauses, other.clauses, strict=True))
        )

    def absorb(self, other: _Statement) -> None:
        self.sentence = owned(None, _tokens(self.sentence))
        self.clauses = [owned(None, _tokens(clause)) for clause in self.clauses]
        for departure in other.departures:
            self.add(departure)

    def chunks(self) -> list[list[Owned]]:
        return [*([self.sentence] if self.sentence else []), *self.departures, *self.clauses]


def _shared_refusals(contributing: list[tuple[int, Part]]) -> dict[int, list[Owned]]:
    """The sentence of each no-data part whose refusal shares its frame with another, keyed by part
    index: the first names every variable. A part whose plan continues past its refusal keeps its
    sentence.
    """
    framed: dict[tuple[str, str], list[tuple[int, NoDataPart]]] = {}
    for index, part in contributing:
        if not isinstance(part, NoDataPart) or not part.variable_text:
            continue
        frame = composed_variable_outcome(part.no_data.reason)
        rest = [t for t in (part.sentence_plan or [])[1:] if t.segment not in _TRAILING]
        if frame is not None and not rest:
            framed.setdefault(frame, []).append((index, part))
    sentences: dict[int, list[Owned]] = {}
    for (prefix, suffix), group in framed.items():
        if len(group) < 2:
            continue
        slots = [[(index, _variable_slot(part))] for index, part in group]
        tokens: list[Owned] = [(None, text_token(prefix))] if prefix else []
        tokens.extend([*join_phrases(slots), (None, text_token(suffix))])
        (first, _), *others = group
        sentences[first] = capitalised(tokens)
        sentences.update((index, []) for index, _part in others)
    return sentences


def _unresolved_sentence(part: Part) -> list[SentenceToken]:
    """The sentence a part that is not definite contributes beside other parts."""
    plan = _own_plan(part)
    variable_text = part.variable_text or ""
    if isinstance(part, CandidatesPart):
        if not variable_text or not plan:
            return plan
        first, *rest = plan
        count = first.model_copy(update={"text": f" has {lower_first_word(first.text)}"})
        tokens = [_variable_slot(part), count, *rest]
        capitalize_first_token(tokens)
        return tokens
    if isinstance(part, NoDataPart):
        frame = composed_variable_outcome(part.no_data.reason) if variable_text else None
        if frame is None:
            return plan
        prefix, suffix = frame
        tokens = [text_token(prefix)] if prefix else []
        tokens.extend([_variable_slot(part), text_token(suffix), *plan[1:]])
        capitalize_first_token(tokens)
        return tokens
    assert isinstance(part, UnsupportedPart), f"unexpected unresolved part status: {part!r}"
    text = part.unsupported.detail.strip()
    if not text.endswith(SENTENCE_ENDS):
        text += "."
    if not variable_text:
        return [text_token(text)]
    tokens = [_variable_slot(part), text_token(" " + lower_first_word(text))]
    capitalize_first_token(tokens)
    return tokens


def _variable_slot(part: Part) -> SentenceToken:
    return SentenceToken(kind="slot", axis="what", text=part.variable_text or "")


def _own_plan(part: Part) -> list[SentenceToken]:
    return [token.model_copy(update={"part_index": None}) for token in part.sentence_plan or []]


def _departure_sentence(text: str, index: int) -> list[Owned]:
    return [(index, SentenceToken(kind="text", text=text, segment="departure"))]


def _clause(items: list[tuple[int | None, str]]) -> list[Owned]:
    """The assumptions clause. Its lead, separators and period belong to the owner every item
    shares, else to none.
    """
    owners = {owner for owner, _text in items}
    frame = owners.pop() if len(owners) == 1 else None
    item_owners = iter(owner for owner, _text in items)
    tokens = clause_tokens([text for _owner, text in items], after_text=False)
    # The clause alternates lead or separator and item, so each odd token is an item.
    return [
        (next(item_owners) if position % 2 else frame, token)
        for position, token in enumerate(tokens)
    ]


def _own_clause(tokens: list[SentenceToken]) -> list[SentenceToken]:
    clause = [token for token in tokens if token.segment == "assumption"]
    return clause[1:] if clause and clause[0].text == " " else clause


def _stated_once(chunks: list[list[Owned]]) -> list[list[Owned]]:
    kept: list[list[Owned]] = []
    for chunk in chunks:
        earlier = next((i for i, seen in enumerate(kept) if _same_text(seen, chunk)), None)
        if earlier is None:
            kept.append(chunk)
        else:
            kept[earlier] = owned(None, _tokens(chunk))
    return kept


def _joined_sentences(
    chunks: list[list[Owned]], *, before: list[Owned] | None = None
) -> list[Owned]:
    composed = list(before or [])
    for chunk in chunks:
        if _is_trailing(chunk):
            if any(token.text for _owner, token in composed):
                owner, token = chunk[0]
                composed.append((owner, token.model_copy(update={"text": " "})))
        elif composed:
            composed.append((None, text_token(" ")))
        composed.extend(chunk)
    return composed


_TRAILING: frozenset[SentenceSegment] = frozenset({"departure", "assumption"})


def _is_trailing(chunk: list[Owned]) -> bool:
    return chunk[0][1].segment in _TRAILING


def _same_text(a: list[Owned], b: list[Owned]) -> bool:
    return _tokens(a) == _tokens(b)


def _tokens(chunk: list[Owned]) -> list[SentenceToken]:
    return [token for _owner, token in chunk]


def _texts(part: Part) -> list[str]:
    return [departure.text for departure in part.departures]
