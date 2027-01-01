"""Compare candidate sentence plans and write the candidates part's sentence."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from dfo_apis.search.models.parts.assumption import (
    Assumption,
)
from dfo_apis.search.models.parts.departure import (
    Departure,
)
from dfo_apis.search.models.spec.coverage import (
    coverage_is_empty,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingValue,
    SentenceToken,
    Slot,
)
from dfo_apis.search.models.terms.vocab import (
    SentenceSegment,
)
from dfo_apis.search.render.heading import (
    LATEST_YEAR_LABEL,
    HeadingPlan,
    heading_for,
    sibling_how_properties,
    value_signature,
)
from dfo_apis.search.render.parts.assumptions import clause_tokens
from dfo_apis.search.render.parts.departures import departure_tokens
from dfo_apis.search.render.phrases.window import Period, format_resolved_date
from dfo_apis.search.render.tokens import capitalize_first_token, heading_tokens

# Funder tokens use `role="origin"` rather than an axis.
_CANDIDATE_BUCKET_NOUNS: dict[str, str] = {
    "what": "indicator",
    "where": "place",
    "funder": "funder",
    "when": "time period",
    "source": "data source",
}
_TEXT_BUCKET_ORDER: tuple[str, ...] = ("what", "where", "funder", "when", "source")

# Silence equals silence, and differs from any bound or declared value.
_HOW_AXIS_SILENT = None

# Equal breadth markers read the same. A different count is a difference.
_HOW_AXIS_VARIES_PREFIX = "__varies__:"


def _candidate_bucket(token: SentenceToken) -> str | None:
    if token.role == "origin":
        return "funder"
    if token.axis in _CANDIDATE_BUCKET_NOUNS:
        return token.axis
    return None


def _how_axis_property_dcids(specs: Sequence[Spec]) -> set[str]:
    dcids: set[str] = set()
    for spec in specs:
        for slot in spec.resolved.slots:
            if slot.key.axis == "how" and slot.key.property is not None:
                dcids.add(slot.key.property.ref)
        for fact in spec.resolved.open_axis_facts or ():
            dcids.add(fact.property)
    return dcids


def _how_axis_slot(spec: Spec, prop_dcid: str) -> Slot | None:
    return next(
        (
            slot
            for slot in spec.resolved.slots
            if slot.key.axis == "how"
            and slot.key.property is not None
            and slot.key.property.ref == prop_dcid
        ),
        None,
    )


def _how_axis_signature(spec: Spec, prop_dcid: str) -> frozenset[str] | None:
    slot = _how_axis_slot(spec, prop_dcid)
    if slot is not None:
        binding = slot.binding
        if isinstance(binding, BindingValue):
            return frozenset({value_signature(binding.value)})
        if isinstance(binding, BindingSet):
            return frozenset(value_signature(v) for v in binding.values)
        # The query left it open, so fall through to what the served members agree on.
    fact = next((f for f in (spec.resolved.open_axis_facts or ()) if f.property == prop_dcid), None)
    if fact is None:
        return _HOW_AXIS_SILENT
    if fact.varies:
        return frozenset({f"{_HOW_AXIS_VARIES_PREFIX}{fact.distinct_count}"})
    if fact.value is not None:
        return frozenset({fact.value.ref})
    return _HOW_AXIS_SILENT


def _how_axis_noun(
    specs: Sequence[Spec], prop_dcid: str, axis_declarations: Mapping[str, str]
) -> str | None:
    for spec in specs:
        slot = _how_axis_slot(spec, prop_dcid)
        if slot is not None:
            return slot.key.label
    return axis_declarations.get(prop_dcid)


def _differing_how_property_nouns(
    specs: Sequence[Spec], axis_declarations: Mapping[str, str]
) -> list[str]:
    """Nouns for differing how properties. Every differing property's tokens are marked, even one
    with no noun.
    """
    order_index = {dcid: i for i, dcid in enumerate(axis_declarations)}
    differing_props: list[str] = []
    for prop_dcid in _how_axis_property_dcids(specs):
        signatures = {_how_axis_signature(spec, prop_dcid) for spec in specs}
        if len(signatures) > 1:
            differing_props.append(prop_dcid)
    differing_props.sort(key=lambda dcid: (order_index.get(dcid, len(order_index)), dcid))

    for spec in specs:
        plan = spec.resolved.sentence_plan
        if not plan:
            continue
        for i, token in enumerate(plan):
            if token.axis == "how" and token.text and token.property_dcid in differing_props:
                plan[i] = token.model_copy(update={"distinguishes": True})

    return [
        noun
        for prop_dcid in differing_props
        if (noun := _how_axis_noun(specs, prop_dcid, axis_declarations)) is not None
    ]


def candidate_differences(
    specs: Sequence[Spec],
    *,
    axis_declarations: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Mark candidate differences in each Spec's sentence plan, in place, and return their header
    nouns in display order.
    """
    declarations = axis_declarations or {}
    plans = [spec.resolved.sentence_plan or [] for spec in specs]

    bucket_texts_by_plan: list[dict[str, list[str]]] = []
    for plan in plans:
        bucket_texts: dict[str, list[str]] = defaultdict(list)
        for token in plan:
            bucket = _candidate_bucket(token)
            if bucket is not None and token.text:
                bucket_texts[bucket].append(token.text.casefold())
        bucket_texts_by_plan.append(bucket_texts)

    signatures: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for bucket_texts in bucket_texts_by_plan:
        for bucket in _TEXT_BUCKET_ORDER:
            signatures[bucket].add(tuple(bucket_texts.get(bucket, [])))
    text_differing = frozenset(
        bucket for bucket in _TEXT_BUCKET_ORDER if len(signatures[bucket]) > 1
    )

    if text_differing:
        bucket_sets_by_plan = [
            {bucket: set(texts) for bucket, texts in bucket_texts.items()}
            for bucket_texts in bucket_texts_by_plan
        ]
        for i, plan in enumerate(plans):
            for j, token in enumerate(plan):
                bucket = _candidate_bucket(token)
                if bucket not in text_differing or not token.text:
                    continue
                text = token.text.casefold()
                if any(
                    text not in bucket_sets_by_plan[k].get(bucket, set())
                    for k in range(len(plans))
                    if k != i
                ):
                    plan[j] = token.model_copy(update={"distinguishes": True})

    how_nouns = _differing_how_property_nouns(specs, declarations)

    nouns: list[str] = []
    if "what" in text_differing:
        nouns.append(_CANDIDATE_BUCKET_NOUNS["what"])
    nouns.extend(how_nouns)
    nouns.extend(
        _CANDIDATE_BUCKET_NOUNS[bucket]
        for bucket in ("where", "funder", "when", "source")
        if bucket in text_differing
    )
    return tuple(nouns)


def all_candidates_empty(specs: Sequence[Spec]) -> bool:
    """Whether every candidate has zero observations, False for an empty set."""
    if not specs:
        return False
    return all(coverage_is_empty(spec.resolved.coverage) for spec in specs)


def candidates_sentence_plan(
    specs: Sequence[Spec],
    *,
    truncated: bool = False,
    total: int | None = None,
    departures: Sequence[Departure] = (),
    assumptions: Sequence[Assumption] = (),
) -> list[SentenceToken]:
    """The candidates part's sentence.

    Readings keep the how properties their siblings differ on. Every token is a text token, since
    its slot belongs to that reading's Spec.
    """
    tokens = [SentenceToken(kind="text", text=readings_text(len(specs), truncated, total))]
    if all_candidates_empty(specs):
        tokens.append(SentenceToken(kind="text", text=f" {ALL_CANDIDATES_EMPTY_TEXT}"))
    keep = sibling_how_properties(specs)
    plans = [heading_for(spec, keep_how_properties=keep) for spec in specs]
    readings = [_reading_tokens(plan) for plan in plans]
    telling = _telling_names(specs, readings)
    for plan, reading, name in zip(plans, readings, telling, strict=True):
        if name is not None:
            reading = _reading_tokens(plan, telling=name)
        tokens.append(SentenceToken(kind="text", text=" "))
        tokens.extend(reading)
    tokens.extend(departure_tokens([d.text for d in departures], after_text=True))
    tokens.extend(clause_tokens([item.text for item in assumptions], after_text=True))
    return tokens


def _telling_names(
    specs: Sequence[Spec], readings: Sequence[Sequence[SentenceToken]]
) -> list[str | None]:
    """For each reading that reads the same as another, the graph name that sets it apart, else
    None.
    """
    alike: dict[str, list[int]] = defaultdict(list)
    for position, reading in enumerate(readings):
        alike["".join(token.text for token in reading)].append(position)
    names: list[str | None] = [None] * len(specs)
    for group in alike.values():
        if len(group) < 2:
            continue
        for labels in zip(
            *(_identifying_names(specs[position]) for position in group), strict=True
        ):
            if all(labels) and len(set(labels)) == len(labels):
                for position, label in zip(group, labels, strict=True):
                    names[position] = label
                break
    return names


def _identifying_names(spec: Spec) -> tuple[str | None, ...]:
    """The graph names identifying a reading's measure, in the order they are tried."""
    shape = spec.resolved.shape
    refs = (
        shape.population_type,
        shape.measured_property,
        shape.stat_type,
        shape.measurement_qualifier,
        shape.measurement_denominator,
    )
    members = spec.resolved.sentence_facts.members
    stat_vars = [name for member in members if (name := _graph_name(member.ref, member.label))]
    return (
        *(_graph_name(ref.ref, ref.label) if ref is not None else None for ref in refs),
        ", ".join(stat_vars) if stat_vars and len(stat_vars) == len(members) else None,
    )


def _graph_name(dcid: str, label: str | None) -> str | None:
    """A label equal to its dcid is no name."""
    return label if label and label != dcid else None


def readings_text(shown: int, truncated: bool, total: int | None) -> str:
    noun = "reading" if shown == 1 else "readings"
    if not truncated:
        return f"{shown} {noun}."
    verb = "is" if shown == 1 else "are"
    first = "first" if shown == 1 else f"first {shown}"
    if total is not None and total > shown:
        return f"{total} readings; the {first} {verb} shown."
    return f"More than {shown} {noun}; the {first} {verb} shown."


ALL_CANDIDATES_EMPTY_TEXT = "None of them has data."
_BYLINE_SEPARATOR = " · "


def _reading_tokens(plan: HeadingPlan, *, telling: str | None = None) -> list[SentenceToken]:
    byline = plan.byline
    period = plan.heading.period
    items = [
        *([byline.source.text] if byline.source is not None and byline.source.text else []),
        *([_span_text(period)] if period is not None else []),
        *([LATEST_YEAR_LABEL] if byline.latest else []),
        *([byline.unit_text] if byline.unit_text else []),
        *([telling] if telling else []),
    ]
    tokens = [
        _reading_text(token.text, "heading")
        for token in heading_tokens(plan.heading, period=False)
        if token.text
    ]
    for i, item in enumerate(items):
        tokens.append(_reading_text(_BYLINE_SEPARATOR if i else " ", "byline"))
        item_tokens = [_reading_text(item, "byline")]
        capitalize_first_token(item_tokens)
        tokens.extend(item_tokens)
    if items:
        tokens.append(_reading_text(".", "byline"))
    return tokens


def _span_text(period: Period) -> str:
    return format_resolved_date(period.end or "") if period.kind == "in" else period.text


def _reading_text(text: str, segment: SentenceSegment) -> SentenceToken:
    return SentenceToken(kind="text", text=text, segment=segment)
