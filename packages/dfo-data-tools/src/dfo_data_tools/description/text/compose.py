"""Compose a description from a record's facts and evidence and a vocabulary's words.

Pure functions returning the kit's `description.schema.json` shape. A description over `MAX_GAPS` is
returned whole and logged, and the mint refuses it.
"""

from __future__ import annotations

import datetime
import logging
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Any, cast

from dfo_descriptions import description_schema
from dfo_frame_grammar import FACET_IDENTITY_COLUMNS, REPORTING_ORGANISATION_COLUMN, STAT_VAR_COLUMN
from pydantic import MISSING

from dfo_data_tools.description.records.card_facts import CardFacts, UnitWords
from dfo_data_tools.description.records.facts import (
    CaveatFact,
    DescriptionRecord,
    SelectionFacts,
    Span,
)
from dfo_data_tools.description.records.steps import (
    MAX_CARD_STEPS,
    MAX_SERVED_STEPS,
    ComposedUnit,
    Step,
    Unit,
    VariableSide,
    VersionRef,
)
from dfo_data_tools.description.records.stored import clipped
from dfo_data_tools.description.text import blocks
from dfo_data_tools.description.text.blocks import Wire, Words
from dfo_data_tools.description.text.citation import cite, join_names, join_sources
from dfo_data_tools.description.text.lead_text import ComputedLead, lead_sentence
from dfo_data_tools.description.text.steps_text import describe_steps, name_computed, stored_chain
from dfo_data_tools.description.words.party_lists import party_list
from dfo_data_tools.description.words.vocabulary import Vocabulary
from dfo_data_tools.indexes.code_index.views.labels import (
    HOW_CONNECTIVES,
    connective_for_phrase,
    how_value_text,
    role_class_text,
)
from dfo_data_tools.platform.vocabulary.roles import PLACE_NOUN, axis_for_role

logger = logging.getLogger(__name__)

MAX_GAPS: int = description_schema()["properties"]["gaps"]["maxItems"]
"""The schema's cap on `gaps`."""

OVER_CAP_WARNED: set[tuple[str, str]] = set()
"""Versions already warned of for exceeding `MAX_GAPS`, so each warns once per process."""

_OVER_CAP_WARNED_MAX = 4096
"""Past this many the set starts again empty."""

_OVER_CAP_LOCK = Lock()

SELECT_OP = "select"
SELECT_POLICY = "card_selection"
_RETRIEVE = "retrieve"
_JOIN = "join"
_QUOTIENT = "quotient"
_QUOTIENT_SIDES = ("numerator", "denominator")
_CONVERT = "convert"
_COUNTS_NOTHING = frozenset({_RETRIEVE, "sum_variables"})
"""These steps state no `kept`, since they count nothing."""

_NON_ENTITY_COLUMNS = frozenset(
    {STAT_VAR_COLUMN, REPORTING_ORGANISATION_COLUMN, *FACET_IDENTITY_COLUMNS}
)
CHANGE_OP = "change"
CHANGE_POLICY = "change_between_basis_periods"
SOURCE_STEP_OP = "source_step"
SOURCE_STEP_POLICY = "source_pipeline_as_recorded"


def describe_version(
    record: DescriptionRecord,
    vocabulary: Vocabulary,
    *,
    inputs: Sequence[DescriptionRecord] = (),
    marked: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, Any]:
    """The description of a dataset version (`spec_`) or a computed version (`ops_`).

    `inputs` are the available records of a computed version's inputs. `marked` is the stored
    `incomplete_after`, `None` when the version stores none.
    """
    words = Words.for_record(record, vocabulary, inputs=inputs)
    if record.computed is not None:
        describes = {
            "kind": "computed_version",
            "id": record.id,
            "content_version": record.content_version,
        }
        served = blocks.computed_sources(
            blocks.version_credits(record, inputs), record.computed.inputs, words
        )
        sources, credited = served.entries, served.cited
        about, freshness = _computed_blocks(record, words)
    else:
        credited = None
        describes = {
            "kind": "dataset_version",
            "id": record.id,
            "content_version": record.content_version,
        }
        about, sources, freshness = _dataset_blocks(record, words)
    title, composed = _version_title(record, words)
    numbered = _numbered(record)
    steps = _served_steps(record, words, numbered)
    description: dict[str, Any] = {
        "describes": describes,
        "title": title,
        "about": about,
        "sources": sources,
        "freshness": {**freshness, **blocks.partial_periods(marked, record, words)},
        "steps": steps,
        "caveats": _caveats(record, words, numbered),
        "cite": cite(
            record,
            words,
            title=title,
            composed=composed,
            retrieved=record.evidence.prepared,
            sources=credited,
        ),
        "gaps": words.gaps,
        "built_from": _built_from(record, vocabulary),
    }
    _log_over_cap(description, record=record, once=True)
    return description


def describe_card(
    record: DescriptionRecord,
    selection: SelectionFacts,
    vocabulary: Vocabulary,
    *,
    component_id: str,
    revision: int,
    retrieved: datetime.date | None,
    frame: VersionRef | None = None,
    steps: Sequence[Step] | None = None,
    caveats: Sequence[CaveatFact] = (),
    warnings: Sequence[Wire] = (),
    inputs: Sequence[DescriptionRecord] = (),
    marked: Sequence[Mapping[str, object]] | None = None,
    card: CardFacts | None = None,
    stated: SelectionFacts | None = None,
) -> dict[str, Any]:
    """The description of a card revision drawn from `record`'s version.

    `lead` is `null` with no gap when there is no figure to state, and `null` with a gap when the
    figure cannot be worded. `frame` marks a live render. `warnings` are those the record does not
    state. `card` is set for a `/v2` card, and `stated` is the selection in the drawing's units,
    which the `lead` reads.

    Raises:
        ValueError: `steps` and the selection are more than `MAX_CARD_STEPS`.
    """
    if 1 + len(steps or ()) > MAX_CARD_STEPS:
        raise ValueError(f"a card serves at most {MAX_CARD_STEPS} steps after its version's")
    words = Words.for_record(record, vocabulary, inputs=inputs, v2=card is not None)
    if card is not None:
        words.parties = blocks.party_nouns([record, *inputs], vocabulary)
        words.counts = blocks.party_counts([record, *inputs], vocabulary)
    version_title, composed = _version_title(record, words)
    title = clipped(f"{version_title}, {_window(selection.window)}")
    selected = _selection_step(record, selection, label=version_title)
    numbered = _numbered(
        record,
        card=_with_drawn_combined(record, [selected, *(steps or [])], selection=selection),
    )
    said = None if card is None else blocks.drawn_unit(selection, words, card.units)
    served = _served_steps(record, words, numbered, card=card, unit=said)
    card_measure = _card_measure(record, words)
    about = {
        **card_measure,
        "drawn": blocks.drawn(record, selection, words),
        "unit": blocks.drawn_unit(selection, words) if card is None else said,
    }
    if codes := blocks.source_codes(record, selection.series, vocabulary):
        about["source_codes"] = codes
    drawn_sources = blocks.drawn_sources(record, selection, words, inputs=inputs)
    measure = card_measure.get("measure")
    description: dict[str, Any] = {
        "describes": {"kind": "card_revision", "component_id": component_id, "revision": revision},
        "title": title,
        "lead": lead_sentence(
            measure=measure["label"]
            if measure is not None and "about.measure.label" not in words.gaps
            else None,
            selection=stated or selection,
            words=words,
            computed=_computed_lead(record, inputs, words),
        ),
        "about": about,
        "sources": drawn_sources.entries,
        "freshness": {
            **blocks.drawn_freshness(selection, words),
            **blocks.partial_periods(marked, record, words),
        },
        "steps": served,
        "caveats": _caveats(
            record,
            words,
            numbered,
            card=caveats,
            selection=selection,
            opening=_opening(warnings, card),
            facts=card,
        ),
        "cite": {
            "component_id": component_id,
            "revision": revision,
            **cite(
                record,
                words,
                title=version_title,
                composed=composed,
                retrieved=retrieved,
                sources=drawn_sources.cited if record.computed is not None else None,
                steps=numbered.card,
            ),
        },
        "gaps": words.gaps,
        "built_from": _built_from(record, vocabulary),
    }
    _log_over_cap(description, record=record)
    return _rendered(description, frame)


def describe_source_card(
    record: DescriptionRecord,
    vocabulary: Vocabulary,
    *,
    sources: Sequence[str],
    component_id: str,
    revision: int,
    retrieved: datetime.date | None,
    frame: VersionRef | None = None,
    marked: Sequence[Mapping[str, object]] | None = None,
) -> dict[str, Any]:
    """The description of a source card revision, from its sources' documents.

    `steps` and `caveats` are empty.
    """
    words = Words.for_record(record, vocabulary)
    evidence = blocks.recorded_sources(record, sources)
    named = clipped(join_sources([blocks.source_name(source, words) for source in evidence]))
    description: dict[str, Any] = {
        "describes": {"kind": "card_revision", "component_id": component_id, "revision": revision},
        "title": named,
        "about": {"name": named},
        "sources": blocks.card_sources(record, evidence, words),
        "freshness": {
            **blocks.source_downloads(evidence, words).served(words),
            **blocks.partial_periods(marked, record, words),
        },
        "steps": [],
        "caveats": [],
        "cite": {
            "component_id": component_id,
            "revision": revision,
            **cite(
                record, words, title=named, composed=False, retrieved=retrieved, sources=evidence
            ),
        },
        "gaps": words.gaps,
        "built_from": _built_from(record, vocabulary),
    }
    _log_over_cap(description, record=record)
    return _rendered(description, frame)


def change_step(*, derivation: str, basis: Sequence[str]) -> Step:
    return Step(
        id=CHANGE_OP,
        op=CHANGE_OP,
        input=SELECT_OP,
        policy=CHANGE_POLICY,
        params={"derivation": derivation, "basis": list(basis)},
    )


def _log_over_cap(
    description: Mapping[str, Any], *, record: DescriptionRecord, once: bool = False
) -> None:
    """With `once`, a version already warned of logs at DEBUG."""
    gaps = cast("Sequence[str]", description["gaps"])
    if len(gaps) <= MAX_GAPS:
        return
    level = logging.WARNING
    if once:
        version = (record.id, str(record.content_version))
        with _OVER_CAP_LOCK:
            if version in OVER_CAP_WARNED:
                level = logging.DEBUG
            else:
                if len(OVER_CAP_WARNED) >= _OVER_CAP_WARNED_MAX:
                    OVER_CAP_WARNED.clear()
                OVER_CAP_WARNED.add(version)
    label_gaps = sum(gap.endswith(".label") for gap in gaps)
    logger.log(
        level,
        "Description of %s over version %s content_version %s holds %d gaps (%d label paths), "
        "over the kit's %d",
        description["describes"],
        record.id,
        record.content_version,
        len(gaps),
        label_gaps,
        MAX_GAPS,
        extra={
            "description_gaps": len(gaps),
            "description_label_gaps": label_gaps,
            "gaps_cap": MAX_GAPS,
        },
    )


def _rendered(description: dict[str, Any], frame: VersionRef | None) -> dict[str, Any]:
    if frame is not None:
        description["rendering"] = "live"
        description["frame"] = {"id": frame.id, "content_version": frame.content_version}
    return description


def _dataset_blocks(record: DescriptionRecord, words: Words) -> tuple[Wire, list[Wire], Wire]:
    variables = record.variables
    assert variables is not None, "a dataset version's record holds its variables"
    about = {
        "measure": blocks.measure(
            variables,
            words,
            named=blocks.defined_measure(
                variables, words.vocabulary, sources=blocks.held_sources(record)
            ),
        ),
        "fixed": blocks.fixed_values(variables, words),
        "varies": blocks.open_dimensions(record, variables, words),
        "variables": blocks.variable_counts(variables, words),
        "series": words.known(record.series.series, "about.series"),
        "period": blocks.period(record.series, words),
        "unit": blocks.series_unit(record.series, words),
    }
    if codes := blocks.version_source_codes(record, words.vocabulary):
        about["source_codes"] = codes
    return (
        about,
        blocks.dataset_sources(record, words),
        blocks.dataset_freshness(record, words),
    )


def _card_measure(record: DescriptionRecord, words: Words) -> Wire:
    """The version's measure, whatever subset the card draws, and the other values it fixes. A
    computed version's card includes neither.
    """
    variables = record.variables
    if variables is None:
        return {}
    named = blocks.defined_measure(variables, words.vocabulary, sources=blocks.held_sources(record))
    return {
        "measure": blocks.measure(variables, words, named=named),
        "fixed": blocks.fixed_values(variables, words, named=blocks.named_by_measure(named)),
    }


def _computed_lead(
    record: DescriptionRecord, inputs: Sequence[DescriptionRecord], words: Words
) -> ComputedLead | None:
    """What a computed version's card leads with, `None` for a dataset version's card."""
    if record.computed is None:
        return None
    steps = record.steps
    chain = stored_chain(steps, inputs={one.id for one in inputs}) if steps else None
    if steps is None or chain is None:
        return ComputedLead(subject=None, cut=False, filtered_on=frozenset())
    retrieved = steps[0].input
    assert isinstance(retrieved, VersionRef), "a stored chain starts with a retrieve of a version"
    held = next(
        (
            one
            for one in inputs
            if (one.id, one.content_version) == (retrieved.id, retrieved.content_version)
        ),
        None,
    )
    if held is None or held.variables is None:
        return ComputedLead(subject=None, cut=chain.cut, filtered_on=chain.filtered_on)
    held_words = Words.for_record(held, words.vocabulary)
    named = blocks.defined_measure(
        held.variables, words.vocabulary, sources=blocks.held_sources(held)
    )
    measure = blocks.measure(held.variables, held_words, named=named)
    ok = measure is not None and "about.measure.label" not in held_words.gaps
    return ComputedLead(
        subject=measure["label"] if ok and measure else None,
        cut=chain.cut,
        filtered_on=chain.filtered_on,
    )


def _computed_blocks(record: DescriptionRecord, words: Words) -> tuple[Wire, Wire]:
    computed = record.computed
    assert computed is not None, "a computed version's record holds what it was computed from"
    about: Wire = {
        "name": words.known(_computed_name(record, words), "about.name"),
        "series": words.known(record.series.series, "about.series"),
        "period": blocks.period(record.series, words),
        "unit": _computed_unit(record, words),
    }
    inputs = [
        words.input_ref(version, f"freshness.inputs.{n}")
        for n, version in enumerate(computed.inputs)
    ]
    freshness = {
        "computed": record.evidence.prepared.isoformat(),
        "inputs": inputs,
        **blocks.latest(record.series, words),
        **blocks.status(record.series.status, words),
    }
    return about, freshness


def _computed_name(record: DescriptionRecord, words: Words) -> str | None:
    if not record.steps:
        return None
    name = name_computed(record.steps, words.vocabulary, families=words.families)
    return _capitalised(name) if name is not None else None


def _computed_unit(record: DescriptionRecord, words: Words) -> Wire | None:
    """The frame's one unit. Only the last step produces the frame, so a unit it states that differs
    leaves a gap.
    """
    steps = record.steps or []
    stated = steps[-1].unit if steps else MISSING
    held = record.series.by_source_unit
    if (
        stated is not MISSING
        and held is not None
        and {_unit_identity(count.unit) for count in held} != {_unit_identity(stated)}
    ):
        words.gap("about.unit")
        return None
    return blocks.series_unit(record.series, words)


def _unit_identity(unit: Unit | VariableSide) -> object:
    if unit is None:
        return None
    if isinstance(unit, ComposedUnit):
        return (_unit_identity(unit.numerator), _unit_identity(unit.denominator))
    return tuple(sorted(unit.model_dump(exclude={"label", "at_mint"}).items()))


def version_title(record: DescriptionRecord, vocabulary: Vocabulary) -> str | None:
    """The version's title in today's words, else the one composed at mint."""
    title, composed = _version_title(record, Words.for_record(record, vocabulary))
    return title if composed else record.evidence.title


def _version_title(record: DescriptionRecord, words: Words) -> tuple[str, bool]:
    """The title and whether today's words composed it. The mint title stands with a gap."""
    composed = (
        _computed_name(record, words)
        if record.computed is not None
        else _dataset_title(record, words)
    )
    if composed is not None:
        return clipped(composed), True
    words.gap("title")
    return record.evidence.title or record.id, False


def _dataset_title(record: DescriptionRecord, words: Words) -> str | None:
    """The measure, then each code the definition fixes or narrows to, worded as Search words a
    heading.
    """
    variables = record.variables
    if variables is None:
        return None
    vocabulary = words.vocabulary
    measure = blocks.defined_measure(variables, vocabulary, sources=blocks.held_sources(record))
    if measure is not None:
        lead, stated = measure.amount or measure.label, measure.stated
    elif variables.variable is not None and (named := words.name(variables.variable)):
        lead, stated = named, frozenset[str]()
    else:
        return None
    wording = vocabulary.roles(variables.family)
    codes = [
        (fixed.property, [fixed.value]) for fixed in variables.fixed if fixed.property not in stated
    ] + [
        (dimension.property, dimension.narrowed_to)
        for dimension in variables.dimensions or []
        if dimension.narrowed_to
    ]
    modifiers: list[str] = []
    phrases = [lead]
    for prop, refs in codes:
        axis = axis_for_role(prop)
        if axis is not None or prop == blocks.PLACE_PROPERTY:
            noun = PLACE_NOUN if axis is None else wording.noun(axis)
            listed = party_list(
                refs,
                name=words.name,
                noun=noun,
                axis=axis,
                index=vocabulary.index,
                datasets=blocks.held_sources(record),
            )
            if listed is None:
                return None
            phrases.append(f"{noun.preposition} {listed.text}")
            continue
        labels = [label for code in refs if (label := words.name(code)) is not None]
        if len(labels) < len(refs):
            return None
        if measure is None and all(_says(lead, label) for label in labels):
            continue
        named = join_names(labels)
        if HOW_CONNECTIVES.get(prop) == "":
            modifiers.append(named)
        else:
            text = role_class_text(
                join_names(
                    [
                        how_value_text(
                            code,
                            label,
                            prop=prop,
                            property_label=vocabulary.label(prop),
                            index=vocabulary.index,
                        )
                        for code, label in zip(refs, labels, strict=True)
                    ]
                ),
                prop,
                wording,
            )
            phrases.append(f"{connective_for_phrase(prop, text, wording)}{text}".strip())
    over = "" if measure is None or measure.over is None else f", {measure.over}"
    return _capitalised(" ".join([*modifiers, *phrases]) + over)


def _says(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text, re.IGNORECASE) is not None


def _selection_step(record: DescriptionRecord, selection: SelectionFacts, *, label: str) -> Step:
    coordinates: dict[str, set[str]] = {}
    for series in selection.series:
        for coordinate in series.coordinates:
            if coordinate.value is not None:
                coordinates.setdefault(coordinate.column, set()).add(coordinate.value)
    return Step(
        id=SELECT_OP,
        op=SELECT_OP,
        input=VersionRef(id=record.id, content_version=record.content_version, label=label),
        policy=SELECT_POLICY,
        params={
            "coordinates": {column: sorted(values) for column, values in coordinates.items()},
            "window": {"start": selection.window.start, "end": selection.window.end},
        },
        kept={"series": len(selection.series)},
    )


@dataclass(frozen=True, slots=True)
class _Numbered:
    version: list[Step]
    card: list[Step]
    version_ids: Mapping[str, str]
    card_ids: Mapping[str, str]


def _numbered(record: DescriptionRecord, *, card: Sequence[Step] = ()) -> _Numbered:
    """The version's steps then the card's, numbered `s1`, `s2`; source pipeline steps are `p1`,
    `p2`.

    The version's steps keep the same ids in its description and in each card's. Beside a card's
    steps they state no `reporters_combined`, which sits on the last step served.
    """
    own = record.known_steps
    if card:
        own = [
            step.model_copy(update={"reporters_combined": MISSING})
            if step.reporters_combined is not MISSING
            else step
            for step in own
        ]
    version, version_ids = _renumbered(own, first=1)
    card_steps, card_ids = _renumbered(card, first=len(version) + 1)
    return _Numbered(version=version, card=card_steps, version_ids=version_ids, card_ids=card_ids)


def _renumbered(steps: Sequence[Step], *, first: int) -> tuple[list[Step], dict[str, str]]:
    ids: dict[str, str] = {}
    renumbered = []
    for n, step in enumerate(steps, start=first):
        update: dict[str, Any] = {"id": f"s{n}"}
        if isinstance(step.input, str):
            update["input"] = ids[step.input]
        if step.inputs is not MISSING:
            update["inputs"] = {
                role: ids[named] if isinstance(named, str) else named
                for role, named in step.inputs.items()
            }
        renumbered.append(step.model_copy(update=update))
        ids[step.id] = update["id"]
    return renumbered, ids


def _served_steps(
    record: DescriptionRecord,
    words: Words,
    numbered: _Numbered,
    *,
    card: CardFacts | None = None,
    unit: Wire | None = None,
) -> list[dict[str, Any]] | None:
    """Each step as served, with its sentence, `None` when none are available.

    Source pipeline steps that would push a card past `MAX_SERVED_STEPS` are all left out, with a
    gap, in the version's description and every card's.
    """
    pipeline = _source_steps(record)
    if len(pipeline) + len(numbered.version) + MAX_CARD_STEPS > MAX_SERVED_STEPS:
        pipeline = []
        words.gap("steps.source_pipeline")
    elif any(source.pipeline_steps is None for source in record.evidence.sources):
        words.gap("steps.source_pipeline")
    steps = [*pipeline, *numbered.version, *numbered.card]
    if record.steps is None and steps:
        words.gap("steps.version")
    described = describe_steps(
        steps if steps or record.steps is not None else None,
        words.vocabulary,
        grain=record.series.grain,
        family=words.family,
        evidence=words.evidence,
        parties=words.parties,
        counts=words.counts,
        units={}
        if card is None or unit is None or record.computed is None
        else _unit_through(numbered.version, unit, said=next(iter(card.units), None)),
        zero_years=() if card is None else {numbered.version_ids[each] for each in card.zero_years},
        families=words.families,
    )
    for gap in described.gaps:
        words.gap(gap)
    if card is not None and record.computed is not None:
        _uncounted([*numbered.version, *numbered.card], words)
    return described.served


def _unit_through(steps: Sequence[Step], unit: Wire, *, said: UnitWords | None) -> dict[str, Wire]:
    """The card's unit words for each step its figures came through.

    Two measures can share a unit ref and differ by name, so the words follow one-input steps and
    both sides of a quotient, and stop at a conversion or any other step of several inputs.
    """
    composed = "numerator" in unit
    if said is None or not steps or (composed and not said.ratio and said.sides is None):
        return {}
    by_id = {step.id: step for step in steps}
    units: dict[str, Wire] = {}
    apart: set[str] = set()
    ends: list[tuple[object, Wire]] = [(steps[-1].id, unit)]
    while ends:
        at, named = ends.pop()
        chain: list[str] = []
        while isinstance(at, str) and _is_in(by_id[at], named, ratio=said.ratio):
            step = by_id[at]
            if step.op == _JOIN:
                chain = []
                break
            chain.append(at)
            if step.op == _QUOTIENT and isinstance(step.unit, ComposedUnit):
                assert step.inputs is not MISSING
                ends += [(step.inputs.get(side), named[side]) for side in _QUOTIENT_SIDES]
                break
            at = None if step.op == _CONVERT else step.input
        for each in chain:
            if units.setdefault(each, named) != named:
                apart.add(each)
    return {step_id: named for step_id, named in units.items() if step_id not in apart}


def _is_in(step: Step, named: Wire, *, ratio: bool) -> bool:
    """A ratio's unit must be the numerator's on both sides."""
    unit = step.unit
    if unit is MISSING or unit is None:
        return False
    if isinstance(unit, ComposedUnit):
        sides = [unit.numerator] if ratio else [unit.numerator, unit.denominator]
        return "numerator" in named and all(
            _unit_identity(side) == _wire_identity(named[name])
            for name, side in zip(_QUOTIENT_SIDES, sides, strict=False)
        )
    return "numerator" not in named and _unit_identity(unit) == _wire_identity(named)


def _wire_identity(unit: Wire) -> object:
    return tuple(sorted(item for item in unit.items() if item[0] not in ("label", "at_mint")))


def _uncounted(steps: Sequence[Step], words: Words) -> None:
    """Name what `steps` do not know as gaps."""
    by_id = {step.id: step for step in steps}
    for step in steps:
        if step.op in _COUNTS_NOTHING or step.kept is not MISSING:
            continue
        for name in ("kept", "left_out", "unit"):
            if getattr(step, name) is MISSING:
                words.gap(f"steps.{step.id}.{name}")
        for read in [step.input] if step.inputs is MISSING else step.inputs.values():
            if isinstance(read, str) and by_id[read].op == _RETRIEVE:
                words.gap(f"steps.{read}.summed")


def _source_steps(record: DescriptionRecord) -> list[Step]:
    recorded = [
        (source.ref, step)
        for source in record.evidence.sources
        for step in source.pipeline_steps or []
    ]
    return [
        Step(
            id=f"p{n}",
            op=SOURCE_STEP_OP,
            policy=SOURCE_STEP_POLICY,
            params={"source": ref, "title": step.title, "description": step.description},
        )
        for n, (ref, step) in enumerate(recorded, start=1)
    ]


def _opening(warnings: Sequence[Wire], facts: CardFacts | None) -> list[Wire]:
    """The caveats no fact of the record gives, unit faults first."""
    if facts is None:
        return list(warnings)
    opening = [dict(fault) for fault in facts.unit_faults]
    for each in warnings:
        kind = each["kind"]
        stated = facts.warnings.get(kind)
        if stated is None:
            opening.append({**each, "severity": facts.severity(kind)})
        elif stated not in opening:
            opening.append(dict(stated))
    return opening


def _caveats(
    record: DescriptionRecord,
    words: Words,
    numbered: _Numbered,
    *,
    card: Sequence[CaveatFact] = (),
    selection: SelectionFacts | None = None,
    opening: Sequence[Wire] = (),
    facts: CardFacts | None = None,
) -> list[Wire]:
    """`opening`, the card's selection caveats, then the version's, narrowed to what a card draws."""
    if record.caveats is None:
        words.gap("caveats")
    version = record.caveats or []
    codes = (facts.caveat_codes if facts is not None else ()) or [None] * len(version)
    coded = list(zip(version, codes, strict=True))
    if selection is not None:
        drawn: dict[str, set[str]] = {}
        for series in selection.series:
            for coordinate in series.coordinates:
                if coordinate.value is not None:
                    drawn.setdefault(coordinate.column, set()).add(coordinate.value)
        variables = drawn.get(STAT_VAR_COLUMN, set())
        entities = {
            value
            for column, values in drawn.items()
            if column not in _NON_ENTITY_COLUMNS
            for value in values
        }
        roles = record.series.entities_by_role or []
        whole = bool(roles) and all(
            len(drawn.get(role.role, ())) == role.entities for role in roles
        )
        coded = [
            (narrowed, code)
            for fact, code in coded
            if (
                narrowed := _drawn_caveat(
                    fact,
                    variables=variables,
                    entities=entities,
                    whole=whole,
                    reporters=selection.reporting_organisations,
                )
            )
            is not None
        ]
    return blocks.caveats(
        [
            *_targeted(card, numbered.card_ids),
            *_targeted([fact for fact, _ in coded], numbered.version_ids),
        ],
        words,
        steps=[*numbered.version, *numbered.card],
        grain=record.series.grain,
        opening=opening,
        card=facts,
        codes=[*[None] * len(card), *(code for _, code in coded)],
    )


def _targeted(facts: Sequence[CaveatFact], ids: Mapping[str, str]) -> list[CaveatFact]:
    return [
        fact if fact.step is None else fact.model_copy(update={"step": ids[fact.step]})
        for fact in facts
    ]


def _drawn_caveat(
    fact: CaveatFact,
    *,
    variables: Collection[str],
    entities: Collection[str],
    whole: bool,
    reporters: int | None,
) -> CaveatFact | None:
    """A version caveat as it applies to a card, `None` when it draws none of what it names.

    `count` is dropped, being version-wide. A `whole` card keeps a coverage gap's entities and
    count, since those places have no data for any card to draw. `reporters_combined` counts the
    reporters drawn, is left out under two, and keeps the version's count when `reporters` is
    `None`.
    """
    if fact.kind == "reporters_combined":
        if fact.count is None:
            return fact
        count = _drawn_combined(fact.count, reporters=reporters)
        return None if count is None else fact.model_copy(update={"count": count})
    series = [ref for ref in fact.series if ref in variables]
    if whole and fact.kind == "coverage_gap" and fact.entities:
        return None if fact.series and not series else fact
    named = [ref for ref in fact.entities if ref in entities]
    if (fact.series and not series) or (fact.entities and not named):
        return None
    return fact.model_copy(update={"series": series, "entities": named, "count": None})


def _drawn_combined(count: int, *, reporters: int | None) -> int | None:
    if reporters is None:
        return count
    return reporters if reporters >= 2 else None


def _with_drawn_combined(
    record: DescriptionRecord, card: Sequence[Step], *, selection: SelectionFacts
) -> list[Step]:
    """The card's steps, the last stating the drawn `reporters_combined` count, since the kit allows
    that member on the last served step alone.
    """
    stated = next(
        (
            step.reporters_combined
            for step in record.known_steps
            if step.reporters_combined is not MISSING
        ),
        None,
    )
    count = (
        None
        if stated is None
        else _drawn_combined(stated, reporters=selection.reporting_organisations)
    )
    if count is None or not card:
        return list(card)
    return [*card[:-1], card[-1].model_copy(update={"reporters_combined": count})]


def _built_from(record: DescriptionRecord, vocabulary: Vocabulary) -> Wire:
    return {"facts_schema": record.schema_version, "vocabulary": vocabulary.revision}


def _window(window: Span) -> str:
    if window.start == window.end:
        return window.start
    return f"{window.start} to {window.end}"


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]
