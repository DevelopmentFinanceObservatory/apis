"""Rate, in one small LLM call per pass, whether the selected reading covers each measure word
the coverage readers leave unread.

The call sees the variable phrase, the elected shape's reading as the bind menu states it
(`bind.stated_reading`) with the values the final bindings restrict it to and the values
its measure's definition fixes, and the numbered words. It answers, per word number,
whether the reading covers what the word names (`StatedWordsOutput`): the total population
does not state "refugee", total revenue does not state "tax", and a completion rate bound to
Sex=Female states "girls". Its schema is fixed whatever the menu and the word count, so a
recorded answer is keyed by the prompt text alone, and bind's schema never includes the
rating. `GeminiBinder.rate_words_stated` makes the call.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from dfo_apis.search.binding.bind import stated_reading
from dfo_apis.search.render.phrases.labels import _humanize_ref
from dfo_apis.search.runtime.clients.llm import for_stage, generate_structured_async
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_data_tools.indexes.code_index.model.scope_conventions import grouping_of
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.labels import without_property_suffix

if TYPE_CHECKING:
    from dfo_apis.search.families.shape import ShapeDraft
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft


class StatedWord(BaseModel):
    """Whether the series states what one numbered word names."""

    index: int = Field(description="The number of the word in the WORDS list.")
    stated: bool = Field(
        description=(
            "False when the word narrows the request to a part of what the series counts "
            "that the series does not single out; true when the series states what the "
            "word names."
        )
    )


class StatedWordsOutput(BaseModel):
    """One answer per numbered word."""

    words: list[StatedWord] = Field(description="One entry for each word of the WORDS list.")


# The question and its reading of "states". A calibration run swaps this text to choose the
# wording on labelled pairs.
STATED_WORDS_SYSTEM_PROMPT: str = """\
A user asked for the quantity the variable phrase names, and the series below was chosen to
answer it. Each numbered word is a word of the variable phrase. For each word, say whether
the series states what the word names.

stated is true when the series measures what the word names, under any wording: the same
word, a synonym, an abbreviation, another spelling or word form, or a value the series is
restricted to. It is also true when the word names the series' form (a rate, a share, a
count, an index, an average), names the people or things the series is defined over though
its label leaves them implicit, or only describes, restates or links what the series
measures.

stated is false when the word names something narrower than, or different from, what the
series counts: a kind, a group, a party, a cause or a purpose the series does not single out,
so the series counts more than the word names, or something else.

Answer each word once, by its number in the WORDS list.
"""

WORDS_HEADER = "WORDS (words of the variable phrase):"

# Limit the prompt to the first names of a reading with several results.
# A family without a total can serve thousands of members.
SERVED_SERIES_SHOWN = 10


def build_stated_words_prompt(
    variable: str,
    shape: ShapeDraft,
    words: Sequence[str],
    *,
    bindings: Sequence[SlotBindingDraft],
    served: Sequence[str] = (),
) -> str:
    """The user prompt: the variable phrase, the shape's reading as named by the bind menu (`bind.stated_reading`), the values `bindings` restrict it to
    (`_restricted_values`), those its measure's definition fixes (`implied_values`), and
    the `served` names when they differ from the shape's label
    (`serves_beyond_label`, `served_series`), then the numbered WORDS list."""
    stated = stated_reading(shape)
    lines = [
        f"Variable phrase: {variable}",
        "",
        "SERIES:",
        f"  label: {stated.label}",
        f"  family: {stated.family}",
        "  five_tuple: populationType={}, measuredProperty={}, statType={}".format(
            stated.population_type or "(none)",
            stated.measured_property or "(none)",
            stated.stat_type or "(none)",
        ),
    ]
    if stated.qualifier or stated.denominator:
        lines.append(
            f"    measurementQualifier={stated.qualifier or '(none)'}, "
            f"measurementDenominator={stated.denominator or '(none)'}"
        )
    # A bare "restricted to" can make the model mistake explicit breakdowns for the
    # whole definition and treat a word naming the defined population as narrower.
    if restricted := _restricted_values(shape, bindings):
        lines.append(f"  restricted to, on its breakdowns: {restricted}")
    # The headline omits values the definition fixes. Include them so the model can
    # tell that a word naming one of those values applies to the reading.
    if implied := implied_values(shape, bindings):
        lines.append(f"  fixed by the measure's definition: {implied}")
    # The bind label describes the selected reading. When the answer serves several
    # readings, a word only describes the full answer if it applies to all of them.
    if serves_beyond_label(shape, served):
        lines.append(f"  the answer serves {served_series(served)}")
    lines.extend(["", WORDS_HEADER])
    lines.extend(f"  {number}: {word}" for number, word in enumerate(words))
    lines.append("")
    return "\n".join(lines)


def serves_beyond_label(shape: ShapeDraft, served: Sequence[str]) -> bool:
    """Whether the `served` names differ from the
    label the bind menu states `shape` by (`bind.stated_reading`): several names, or one
    name other than the label. The bind rated each word on the label alone, so Gemini's
    prompt and Jev's questions include the served names (`served_series`) when they
    differ. Jev also rerates the words from the first pass in that case (`JevBinder.restated`)."""
    return bool(served) and tuple(served) != (stated_reading(shape).label,)


def served_series(served: Sequence[str]) -> str:
    """Format the names of the served readings for the prompt: `"the series 'Total population'"`
    for one, else `"each of these series: "` and the names, each quoted, joined by "; ", the
    first `SERVED_SERIES_SHOWN` with a count of the rest. Jev's stated-word questions quote
    the same words (`jev_menu.describe`)."""
    if len(served) == 1:
        return f"the series '{served[0]}'"
    shown = "; ".join(f"'{name}'" for name in served[:SERVED_SERIES_SHOWN])
    if (rest := len(served) - SERVED_SERIES_SHOWN) > 0:
        shown += f"; and {rest} more"
    return f"each of these series: {shown}"


def _restricted_values(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> str:
    """Each slot `bindings` restrict to values (`restricting`), as ``Property=Value``, a
    set's values joined by "or": `"Sex=Female; Age=15 to 24 years"`. A value reads by
    `bound_value_label`, and a slot by its slot key's label. Empty when no binding
    restricts a slot."""
    return _property_values(shape, restricting(bindings).items())


def implied_values(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> str:
    """Format the values that the index says `shape`'s measure implies
    (`CodeIndex.implied_values_of`), as in `_restricted_values`. Skip properties
    `bindings` restrict to a value or open with `requested_all`, as when
    "GDP by economic sector" serves each sector. Empty for a measure that declares none. Jev's stated-word questions quote the same values
    (`jev_menu.describe`)."""
    implied = get_index().implied_values_of(shape.pop_type_dcid, shape.meas_prop_dcid)
    overridden = restricting(bindings).keys() | {
        binding.property_dcid for binding in bindings if binding.evidence == "requested_all"
    }
    return _property_values(
        shape, ((prop, (value,)) for prop, value in implied.items() if prop not in overridden)
    )


def _property_values(shape: ShapeDraft, values: Iterable[tuple[str, Sequence[str]]]) -> str:
    """Each property of `values` with its values, as ``Property=Value``, a property's values
    joined by "or". A value reads by `bound_value_label`, and a property by its slot key's
    label on `shape`."""
    slot_labels = {key.property_dcid: key.label for key in shape.slot_keys}
    return "; ".join(
        f"{_humanize_ref(prop, slot_labels.get(prop))}=" + bound_values_label(shape, prop, dcids)
        for prop, dcids in values
    )


def restricting(bindings: Sequence[SlotBindingDraft]) -> dict[str, tuple[str, ...]]:
    """The values each value or set binding of `bindings` restricts its slot to, by property
    dcid. Source bindings only choose the data source. Skip bindings without a
    property or value."""
    return {
        prop: tuple(binding.value_dcids)
        for binding in bindings
        if binding.kind in ("value", "set")
        and binding.axis != "source"
        and (prop := binding.property_dcid) is not None
        and binding.value_dcids
    }


def bound_values_label(shape: ShapeDraft, prop: str, dcids: Sequence[str]) -> str:
    """Values `dcids` of `shape`'s slot `prop` as a prompt names them: the label of the
    declared grouping they are (`scope_conventions.grouping_of`, "health incl. population
    and reproductive health (CRS 120 + 130)"), since the grouping is what the part asked
    for, else each value's label (`bound_value_label`) joined by "or"."""
    if len(dcids) > 1 and (grouping := grouping_of(prop, dcids)) is not None:
        return grouping.label
    return " or ".join(bound_value_label(shape, prop, dcid) for dcid in dcids)


def bound_value_label(shape: ShapeDraft, prop: str, dcid: str) -> str:
    """Value `dcid` of `shape`'s slot `prop` as a prompt names it: its code row's label,
    else its graph label (`ShapeDraft.value_labels`) less the trailing name of its property
    (`without_property_suffix`), else its dcid split into words."""
    if (row := get_index().code_by_dcid(dcid)) is not None:
        return row.label
    labels = shape.value_labels or {}
    return without_property_suffix(_humanize_ref(dcid, labels.get(dcid)), labels.get(prop))


def word_ratings(output: StatedWordsOutput, words: Sequence[str]) -> dict[str, float]:
    """The rating of each of `words` `output` answers: 1.0 for stated, 0.0 for not. An
    answer whose index names no word is left out, and so is a word answered both ways, so
    a word with no clear answer stays unrated."""
    answered: dict[int, float | None] = {}
    for answer in output.words:
        if 0 <= answer.index < len(words):
            rating = 1.0 if answer.stated else 0.0
            answered[answer.index] = (
                rating if answered.get(answer.index, rating) == rating else None
            )
    return {words[index]: rating for index, rating in answered.items() if rating is not None}


async def read_stated_words(
    variable: str,
    shape: ShapeDraft,
    words: Sequence[str],
    *,
    bindings: Sequence[SlotBindingDraft],
    served: Sequence[str] = (),
    llm: SupportsLLM,
) -> tuple[dict[str, float], dict | None]:
    """Return ratings for how well the reading covers each word and the call's usage.
    The reading uses `shape`, restricted by `bindings`, and includes the `served` names
    when they differ from the shape's label (`serves_beyond_label`). The call runs with minimal
    thinking. A call that fails or whose output fails validation raises `LLMInfraError`,
    which the caller reads as no rating. The prompt has only the variable phrase, the
    shape's graph-sourced reading and the phrase's words."""
    sampled = await generate_structured_async(
        for_stage(llm, "stated_words"),
        prompt=build_stated_words_prompt(variable, shape, words, bindings=bindings, served=served),
        system=STATED_WORDS_SYSTEM_PROMPT,
        schema=StatedWordsOutput,
    )
    return word_ratings(sampled.answer, words), sampled.usage
