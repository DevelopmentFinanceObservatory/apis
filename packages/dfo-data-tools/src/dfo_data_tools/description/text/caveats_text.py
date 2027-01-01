"""The sentence each caveat reads as, one template per kind.

Every noun comes from data: labels served with the caveat, the version's grain and the role wording
of the step's parameters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.description.text.steps_text import (
    PartyNouns,
    StepLeftOut,
    counted,
    left_out_of,
    series_text,
)
from dfo_data_tools.description.words.vocabulary import Vocabulary
from dfo_data_tools.platform.vocabulary.roles import FlowFamily

NAMED: Final = 3
"""How many series, entities or periods a sentence names before counting the rest."""

REPORTERS_SUMMED_TEXT: Final = (
    "This figure adds amounts that several reporting organisations each report in their own "
    "accounts, so money one passes to another can be counted twice."
)


def reporters_combined_text(count: int) -> str:
    return (
        f"This frame sets figures from {count} reporting organisations side by side; their "
        "accounts overlap, so do not add them together."
    )


def caveat_text(
    caveat: Mapping[str, Any],
    *,
    steps: Sequence[Step],
    vocabulary: Vocabulary,
    grain: str | None,
    family: FlowFamily | None,
    parties: PartyNouns | None = None,
) -> str:
    """The sentence of a served caveat, whose references must be labelled."""
    kind = caveat["kind"]
    if kind == "reporters_summed":
        return REPORTERS_SUMMED_TEXT
    if kind == "reporters_combined":
        return reporters_combined_text(caveat["count"])
    if kind == "change_left_out":
        return _change_left_out(caveat["periods"], caveat.get("reason"), grain)
    series = [ref["label"] for ref in caveat.get("series", [])]
    entities = [ref["label"] for ref in caveat.get("entities", [])]
    periods = _periods(caveat.get("periods", []), grain)
    count = caveat.get("count")
    if kind in ("estimated", "provisional"):
        values = "Values" if count is None else counted(count, "value", "values")
        verb = "is" if count == 1 else "are"
        scope = _of(series) + _for(entities, "entities") + periods
        return f"{values}{scope} {verb} {kind}."
    if kind == "break_in_series":
        affecting = "" if count is None else f", affecting {counted(count, 'value', 'values')}"
        return f"A break in series{_of(series)}{_for(entities, 'entities')}{periods}{affecting}."
    if (step_id := caveat.get("step")) is not None:
        return _left_out(
            step_id,
            series,
            entities,
            count,
            periods,
            steps=steps,
            vocabulary=vocabulary,
            grain=grain,
            family=family,
            parties=parties,
        )
    scope = _for(series, "series") + periods
    if entities:
        total = _total(entities, count)
        verb = "has" if total == 1 else "have"
        return _capitalised(f"{_parties(entities, total, 'entities')} {verb} no data{scope}.")
    if count is not None:
        return f"{counted(count, 'value', 'values')} missing{scope}."
    return f"No data{scope}."


def _change_left_out(periods: Sequence[str], reason: str | None, grain: str | None) -> str:
    """Why a stat card leaves its change out, matching its `change_left_out` warning."""
    if reason == "basis_unobserved":
        verb = "has" if len(periods) == 1 else "have"
        return f"The change is left out: {series_text(periods)} {verb} no value."
    if reason == "change_undefined":
        if len(periods) == 2:
            return (
                f"The change from {periods[0]} to {periods[1]} is left out: it cannot be "
                "computed from their values."
            )
        return f"The change over {periods[0]} is left out: it cannot be computed from its value."
    return f"The change is left out{_periods(periods, grain)}."


def _left_out(
    step_id: str,
    series: Sequence[str],
    entities: Sequence[str],
    count: int | None,
    periods: str,
    *,
    steps: Sequence[Step],
    vocabulary: Vocabulary,
    grain: str | None,
    family: FlowFamily | None,
    parties: PartyNouns | None,
) -> str:
    """What the step left out. Its reasons follow only when their counts add up to the caveat's."""
    step = left_out_of(steps, step_id, vocabulary, grain=grain, family=family, parties=parties)
    operation = step.operation if step is not None else f"step {step_id}"
    reasons = step.reasons if step is not None else []
    pooled = _pooled_left_out(step, operation, periods)
    total = _total(entities, count) or sum(reason_count for reason_count, _ in reasons)
    named = _named(series, "series") if series else ""
    if not total:
        if pooled:
            return pooled
        return _capitalised(f"{named or 'Data'} left out of {operation}{periods}.")
    if step is None:
        noun = "entity" if total == 1 else "entities"
    else:
        noun = step.singular if total == 1 else step.plural
    subject = _parties(entities, total, noun)
    if named:
        subject = f"{named} for {subject}"
    if sum(reason_count for reason_count, _ in reasons) != total:
        why = ""
    elif len(reasons) == 1:
        why = f" {reasons[0][1]}"
    else:
        why = ": " + series_text([f"{reason_count} {phrase}" for reason_count, phrase in reasons])
    entity_sentence = _capitalised(f"{subject} left out of {operation}{periods}{why}.")
    return f"{entity_sentence} {pooled}" if pooled else entity_sentence


def _pooled_left_out(step: StepLeftOut | None, operation: str, periods: str) -> str:
    """The pooled-role parties `step` left out, and what a ranking knows of the members of those
    totals. Empty when none.
    """
    if step is None or not step.pooled:
        return ""
    verb = "was" if [count for count, _ in step.pooled] == [1] else "were"
    texts = [text for _, text in step.pooled]
    sentences = [_capitalised(f"{series_text(texts)} {verb} left out of {operation}{periods}.")]
    if step.unranked is not None:
        unranked_count, unranked = step.unranked
        is_ranked = "is" if unranked_count == 1 else "are"
        sentences.append(
            f"Those totals include {unranked} that {is_ranked} not ranked, so their amounts "
            "appear in no figure here."
        )
    unknown = []
    if step.undeclared_totals:
        has = "has" if step.undeclared_totals == 1 else "have"
        unknown.append(f"{step.undeclared_totals} {has} members that are not known")
    if step.unchecked_totals:
        was = "was" if step.unchecked_totals == 1 else "were"
        unknown.append(f"{step.unchecked_totals} {was} not checked against the ranking")
    if unknown:
        sentences.append(
            f"Of those totals, {' and '.join(unknown)}, so some of their amounts may appear in "
            "no figure here."
        )
    return " ".join(sentences)


def _total(entities: Sequence[str], count: int | None) -> int:
    return max(count or 0, len(entities))


def _parties(entities: Sequence[str], total: int, noun: str) -> str:
    if entities and total == len(entities) and total <= NAMED:
        return series_text(entities)
    parties = f"{total} {noun}"
    if not entities:
        return parties
    return f"{parties}, among them {series_text(entities[:NAMED])},"


def _of(series: Sequence[str]) -> str:
    return f" of {_named(series, 'series')}" if series else ""


def _for(labels: Sequence[str], noun: str) -> str:
    return f" for {_named(labels, noun)}" if labels else ""


def _periods(periods: Sequence[str], grain: str | None) -> str:
    noun = f"{grain or 'period'}s"
    return f" in {_named(periods, noun)}" if periods else ""


def _named(labels: Sequence[str], noun: str) -> str:
    """`NAMED` labels, then how many more. A single extra label is named."""
    if len(labels) <= NAMED + 1:
        return series_text(labels)
    return series_text([*labels[:NAMED], f"{len(labels) - NAMED} more {noun}"])


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]
