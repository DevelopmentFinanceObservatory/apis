"""Rate in one small LLM call whether the selected reading states each unread measure word.

The schema is fixed, so a recorded answer is keyed by the prompt text alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from dfo_apis.search.binding.bind import stated_reading
from dfo_apis.search.render.phrases.labels import humanize_ref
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


# A calibration run swaps this text to choose the wording.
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
    # A bare "restricted to" can read as the whole definition, making a word naming the defined
    # population look narrower.
    if restricted := _restricted_values(shape, bindings):
        lines.append(f"  restricted to, on its breakdowns: {restricted}")
    # The headline omits values the definition fixes, and a word may name one.
    if implied := implied_values(shape, bindings):
        lines.append(f"  fixed by the measure's definition: {implied}")
    # With several readings served, a word describes the answer only if it applies to all.
    if serves_beyond_label(shape, served):
        lines.append(f"  the answer serves {served_series(served)}")
    lines.extend(["", WORDS_HEADER])
    lines.extend(f"  {number}: {word}" for number, word in enumerate(words))
    lines.append("")
    return "\n".join(lines)


def serves_beyond_label(shape: ShapeDraft, served: Sequence[str]) -> bool:
    """Whether the served names differ from the shape's label, which is all the bind rated."""
    return bool(served) and tuple(served) != (stated_reading(shape).label,)


def served_series(served: Sequence[str]) -> str:
    """Jev's stated-word questions quote the same words."""
    if len(served) == 1:
        return f"the series '{served[0]}'"
    shown = "; ".join(f"'{name}'" for name in served[:SERVED_SERIES_SHOWN])
    if (rest := len(served) - SERVED_SERIES_SHOWN) > 0:
        shown += f"; and {rest} more"
    return f"each of these series: {shown}"


def _restricted_values(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> str:
    return _property_values(shape, restricting(bindings).items())


def implied_values(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> str:
    """The values the measure implies, less properties `bindings` restrict or open with
    `requested_all`.
    """
    implied = get_index().implied_values_of(shape.pop_type_dcid, shape.meas_prop_dcid)
    overridden = restricting(bindings).keys() | {
        binding.property_dcid for binding in bindings if binding.evidence == "requested_all"
    }
    return _property_values(
        shape, ((prop, (value,)) for prop, value in implied.items() if prop not in overridden)
    )


def _property_values(shape: ShapeDraft, values: Iterable[tuple[str, Sequence[str]]]) -> str:
    slot_labels = {key.property_dcid: key.label for key in shape.slot_keys}
    return "; ".join(
        f"{humanize_ref(prop, slot_labels.get(prop))}=" + bound_values_label(shape, prop, dcids)
        for prop, dcids in values
    )


def restricting(bindings: Sequence[SlotBindingDraft]) -> dict[str, tuple[str, ...]]:
    """Source bindings only choose the data source, so they restrict nothing."""
    return {
        prop: tuple(binding.value_dcids)
        for binding in bindings
        if binding.kind in ("value", "set")
        and binding.axis != "source"
        and (prop := binding.property_dcid) is not None
        and binding.value_dcids
    }


def bound_values_label(shape: ShapeDraft, prop: str, dcids: Sequence[str]) -> str:
    """A declared grouping's label, since that is what the part asked for, else the values' labels."""
    if len(dcids) > 1 and (grouping := grouping_of(prop, dcids)) is not None:
        return grouping.label
    return " or ".join(bound_value_label(shape, prop, dcid) for dcid in dcids)


def bound_value_label(shape: ShapeDraft, prop: str, dcid: str) -> str:
    if (row := get_index().code_by_dcid(dcid)) is not None:
        return row.label
    labels = shape.value_labels or {}
    return without_property_suffix(humanize_ref(dcid, labels.get(dcid)), labels.get(prop))


def word_ratings(output: StatedWordsOutput, words: Sequence[str]) -> dict[str, float]:
    """A word answered both ways, or not at all, stays unrated."""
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
    """Ratings per word and usage. Raises `LLMInfraError`, which the caller reads as no rating."""
    sampled = await generate_structured_async(
        for_stage(llm, "stated_words"),
        prompt=build_stated_words_prompt(variable, shape, words, bindings=bindings, served=served),
        system=STATED_WORDS_SYSTEM_PROMPT,
        schema=StatedWordsOutput,
    )
    return word_ratings(sampled.answer, words), sampled.usage
