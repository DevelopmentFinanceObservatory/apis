"""State a parsed part in the members of a route 4 part, whose only measure member is its
text: `stated_part`.

A `ParsedPart` may post phrases acting on its measure, breakdowns, purpose codes, and the
form of its measure, which a v2 part has no member for. Each goes where the parsed door
reads it back:

- A breakdown over a flow role ("by donor") opens that role (`open_roles`).
- A qualifier an operation states ("top 5 donors") is that operation, a step.
- Any other qualifier goes before the measure, as `parsed_fields.scope_text` writes it, and
  any other breakdown after it ("population by sex").
- A purpose code follows as "purpose code 15110", which reads as that code.
- A form the measure does not state follows it ("debt per capita").

The text is kept only where it reads as the part does: the same stated scope, the same codes
and measure values, and the same form and base (`_check_reading`). The bind reads a phrase
in the text among the measure's words, so an answer that leaves one unapplied has no
`query_qualifier_dropped` warning for it.

A phrase or a place the part leaves out has no text form: the parsed door reads an exclusion
from `ParsedPart.qualifiers` and `ParsedEntity.excluded` alone (`parsed_fields.parsed_exclusions`).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dfo_apis.search.models.doors.request import (
    PARSED_MAX_PART_OPERATIONS,
    Operation,
    ParsedPart,
    ParsedQuantity,
)
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier
from dfo_apis.search.reading.matches.qualifier_match import read_qualifiers as read_codes
from dfo_apis.search.reading.matches.quantity import (
    measure_text_base,
    quantity_requirement,
    with_stated_form,
)
from dfo_apis.search.reading.matches.stated_scope import part_scope_intakes
from dfo_apis.search.reading.words.word_runs import writes_words
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.entry.operations import read_operations
from search.engine.entry.parsed_fields import PURPOSE_PHRASE, read_qualifiers, scope_text

MAX_TEXT_CHARS = 200
"""The longest `text` a route 4 part may carry (`AnswerPartRequest.text`)."""


class NotAskable(ValueError):
    """A v1 re-ask that a route 4 body cannot state without dropping a pin."""


@dataclass(frozen=True, slots=True)
class StatedPart:
    """What a v2 part states of a `ParsedPart`'s measure: its `text`, the flow axes its
    breakdowns open beside its posted `open_roles`, and its `operations`, posted and read
    from its qualifiers."""

    text: str
    open_axes: tuple[RoleAxis, ...]
    operations: tuple[Operation, ...]


def stated_part(part: ParsedPart, text: str) -> StatedPart:
    """`part` as a v2 part states it, `text` being its measure's words.

    Raises:
        NotAskable: no text reads as `part` does, or it leaves out a phrase or a place.
    """
    if any(entity.excluded for entity in part.entities or ()):
        raise NotAskable("a v2 part has no member for a place left out")
    if not (part.qualifiers or part.breakdowns or part.purpose_codes):
        return StatedPart(_with_form(text, part.quantity), (), tuple(part.operations))
    (read,) = read_operations([part], [[]], query="", read=False, today_year=current_year())
    operations = (*part.operations, *(op for op in read.operations if op.verb != "share_of"))
    if len(operations) > PARSED_MAX_PART_OPERATIONS:
        raise NotAskable(f"a v2 part holds at most {PARSED_MAX_PART_OPERATIONS} steps")
    reading = read_qualifiers(
        part,
        query="",
        index=get_index(),
        measure_index=get_measure_index(),
        consumed=read.consumed,
    )
    if reading.negated:
        raise NotAskable("a v2 part has no member for a phrase left out")
    elsewhere = {*read.consumed, *reading.axis_phrases}
    before = [
        phrase
        for phrase in part.qualifiers
        if phrase not in elsewhere and not writes_words(text, phrase)
    ]
    after = [
        phrase
        for phrase in (f"by {breakdown}" for breakdown in part.breakdowns)
        if phrase not in elsewhere
    ]
    codes = [f"{PURPOSE_PHRASE} {code}" for code in dict.fromkeys(part.purpose_codes)]
    stated = _with_form(" ".join([*before, text, *after, *codes]), part.quantity)
    if len(stated) > MAX_TEXT_CHARS:
        raise NotAskable(f"a v2 part's text holds at most {MAX_TEXT_CHARS} characters")
    _check_reading(part, stated, measure=text, phrases=[*before, *after], coded=[*reading.coded])
    return StatedPart(stated, tuple(sorted(reading.open_axes)), operations)


def _with_form(text: str, quantity: ParsedQuantity | None) -> str:
    """`text` with the words of the form and base `quantity` posts, where it does not state
    them.

    Raises:
        NotAskable: no words state them: `text` names another form or base, the base is no
            declared measure, which is the only base the parsed door reads from text
            (`quantity.measure_text_base`), or a share or rate has no base.
    """
    if quantity is None or _states_form(text, quantity):
        return text
    if not quantity_requirement([text]).named and (words := _form_words(quantity)) is not None:
        stated = f"{text} {words}"
        if quantity_requirement([stated]).named == {quantity.form} and _states_form(
            stated, quantity
        ):
            return stated
    raise NotAskable(f"the words {text!r} do not state the form the part asks for")


def _states_form(text: str, quantity: ParsedQuantity) -> bool:
    """Whether `text` names a form and the base `quantity` posts. A form a wording pattern
    names outranks a posted one (`quantity.with_stated_form`)."""
    if not quantity_requirement([text]).named:
        return False
    if quantity.base is None:
        return True
    words = measure_text_base(text, ()).base_words
    return words is not None and words.casefold() == quantity.base.casefold()


def _form_words(quantity: ParsedQuantity) -> str | None:
    """The words after a measure that state `quantity`, or `None` where none do."""
    match quantity.form:
        case "per_person":
            return "per capita"
        case "per_area":
            return "per unit area"
        case "per_head_base" if quantity.scale is not None:
            return f"per {quantity.scale} people"
        case "share" if quantity.base is not None:
            return f"as a share of {quantity.base}"
        case "rate" if quantity.base is not None:
            return f"to {quantity.base} ratio"
    return None


def _check_reading(
    part: ParsedPart,
    stated: str,
    *,
    measure: str,
    phrases: Sequence[str],
    coded: Sequence[CodedQualifier],
) -> None:
    """Refuse `stated`, a text joining `part`'s `measure` and `phrases`, where the joined
    words read otherwise than the part does: another stated scope, a code or measure value
    that only the join names or hides, or another form or base.

    Raises:
        NotAskable: the text reads otherwise.
    """
    if _scope(stated) != _scope(scope_text(part)):
        raise NotAskable(f"the words {stated!r} state another scope")
    codes = {match.code_dcid for qualifier in coded for match in qualifier.matches}
    if _codes([stated]) != _codes([measure, *phrases]) | codes:
        raise NotAskable(f"the words {stated!r} name other codes")
    form = None if part.quantity is None else part.quantity.form
    posted = with_stated_form(quantity_requirement([measure, *(q.phrase for q in coded)]), form)
    if quantity_requirement([stated]).named != posted.named:
        raise NotAskable(f"the words {stated!r} name another form")
    if part.quantity is None and _base(stated) != _base(measure):
        raise NotAskable(f"the words {stated!r} name another base")


def _scope(text: str) -> tuple[frozenset[str], bool, bool]:
    """The scope options `text` states, whether it asks for the total, and whether it sums
    the providers it names."""
    (intake,) = part_scope_intakes(message=None, part_texts=[text])
    options = frozenset(entry.option_id for entry in intake.entries)
    return options, intake.total, intake.sums_providers


def _codes(texts: Sequence[str]) -> frozenset[str]:
    """The codes and measure values `texts` name, each text read alone, with the rows of
    each ambiguous name (`qualifier_match.read_qualifiers`)."""
    dcids: set[str] = set()
    for text in texts:
        matches, ties = read_codes(text, get_index(), get_measure_index())
        dcids.update(match.code_dcid for match in matches)
        dcids.update(row.code_dcid for tie in ties for row in tie.rows)
    return frozenset(dcids)


def _base(text: str) -> str | None:
    words = measure_text_base(text, ()).base_words
    return None if words is None else words.casefold()
