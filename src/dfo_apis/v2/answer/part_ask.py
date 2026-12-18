"""The measure words of a route 4 part that also states phrases in its members:
`member_text`, and `NotAskable` for a v1 re-ask that a route 4 body cannot state.

A part's `qualifiers`, `breakdowns` and `purpose_codes` each read as a phrase acting on its
measure (`parsed_fields.read_qualifiers`): a qualifier as written, a breakdown as
"by <breakdown>", a purpose code as "purpose code <number>". The engine also reads the
measure's words, so a phrase written both in `text` and in a member would be read twice.
`member_text` cuts each such phrase from the text and leaves the member to state it. The
member is the one that warns `query_qualifier_dropped` when the answer leaves it unapplied.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dfo_apis.search.reading.words.word_runs import folded_words, run_starts
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from search.engine.entry.parsed_fields import PURPOSE_PHRASE

_TRIMMED = " ,;:"
"""The characters a cut leaves at the edges of the text, trimmed with it."""


class NotAskable(ValueError):
    """A v1 re-ask that a route 4 body cannot state without dropping a pin."""


@dataclass(frozen=True, slots=True)
class MemberText:
    """A part's measure words less the member phrases it also writes, and the members that
    state those phrases."""

    text: str
    qualifiers: tuple[str, ...]
    breakdowns: tuple[str, ...]
    purpose_codes: tuple[str, ...]


def member_text(
    text: str,
    *,
    qualifiers: Sequence[str],
    breakdowns: Sequence[str],
    purpose_codes: Sequence[str],
) -> MemberText:
    """`text` less every phrase a member states, cut where `text` writes it as whole words
    compared casefolded (`word_runs.run_starts`), so the engine reads each phrase once.

    A phrase whose cut would leave `text` with no word stays in the text and leaves its
    member: the text is then that phrase alone, and it is the part's measure.
    """
    kept: dict[str, list[str]] = {"qualifiers": [], "breakdowns": [], "purpose_codes": []}
    phrases = [
        *(("qualifiers", value, value) for value in qualifiers),
        *(("breakdowns", value, f"by {value}") for value in breakdowns),
        *(("purpose_codes", value, f"{PURPOSE_PHRASE} {value}") for value in purpose_codes),
    ]
    for member, value, phrase in phrases:
        cut = _cut(text, phrase)
        if cut is None:
            continue
        text = cut
        kept[member].append(value)
    return MemberText(
        text,
        tuple(kept["qualifiers"]),
        tuple(kept["breakdowns"]),
        tuple(kept["purpose_codes"]),
    )


def _cut(text: str, phrase: str) -> str | None:
    """`text` less each whole-word run of `phrase`, or `None` where the cut would not leave
    a word."""
    tokens = word_tokens(text)
    run = folded_words(phrase)
    pieces: list[str] = []
    at, after = 0, 0
    for start in run_starts([token.text.casefold() for token in tokens], run):
        if start < after:
            continue
        pieces.append(text[at : tokens[start].start])
        after = start + len(run)
        at = tokens[after - 1].end
    if not pieces:
        return text
    pieces.append(text[at:])
    cut = " ".join("".join(pieces).split()).strip(_TRIMMED)
    return cut if folded_words(cut) else None
