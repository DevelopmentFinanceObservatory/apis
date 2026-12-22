"""Show no figure from a dataset whose current stored version is withdrawn.

A finished answer looks its datasets up in the set of withdrawn ones (`WithdrawnReader`) after
every cache, so an answer computed or stored before a takedown follows it. `withhold` decides once per
Spec, by its own `spec_id`, and gives each withheld one a Spec without the facts read from the
data (`withheld_fields.FIELDS` rules on every field). The sentence renderers then run on those Specs as they run on any
other, so a sentence can state only what the Spec still holds. The part keeps its status,
says why in `resolved.observations.omitted`, and has the `Warning` of the same code:

- `observations_withdrawn` for a dataset in the set.
- `withdrawal_check_failed` for every dataset, when no set can be had. The answer goes out
  without figures, since it cannot tell which of them are withdrawn.

What an answer says of the question stays: the definition, the names it bound, the options it
offers beside the answer and the count of readings.

`/api` answers pass through `withholding`, streamed and buffered alike. `/v2` calls `withhold`
on the resolution it projects.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Final, Protocol

from dfo_apis.search.models.doors.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Part,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.parts.departure import Departure
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_WITHDRAWN,
    WITHDRAWAL_CHECK_FAILED,
)
from dfo_apis.search.models.spec.observations import SpecObservations, omitted_observations
from dfo_apis.search.models.spec.resolved_facts import MembersNotStated
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.grammar import (
    BindingUnbound,
    BindingValue,
    SentenceToken,
    Slot,
    SlotValue,
)
from dfo_apis.search.models.terms.statvar import SentenceFacts
from dfo_apis.search.models.terms.vocab import ObservationsOmissionReason
from dfo_apis.search.render.heading import (
    declared_axis_names,
    named_window,
    sibling_how_properties,
)
from dfo_apis.search.render.parts.candidates import candidate_differences, candidates_sentence_plan
from dfo_apis.search.render.parts.departures import departure_tokens
from dfo_apis.search.render.parts.envelope import compose_envelope_sentence
from dfo_apis.search.render.tokens import sentence_from_plan
from search.engine.assemble import with_sentence
from search.engine.envelope import iter_response_specs
from search.engine.events import (
    DoneEvent,
    EntityOptionsEvent,
    Event,
    FacetOptionsEvent,
    ObservationsEvent,
    PlaceOptionsEvent,
    ResponseEvent,
    SentenceEvent,
    SlotOptionsEvent,
)
from search.engine.region.sentence_events import response_sentence_events
from search.engine.withheld_fields import kept_departures, states_data, without_data

_MESSAGES: Final[Mapping[ObservationsOmissionReason, str]] = {
    OBSERVATIONS_WITHDRAWN: (
        "The published figures of this dataset are withdrawn, so the answer shows none of them."
    ),
    WITHDRAWAL_CHECK_FAILED: (
        "We could not check whether this data has been withdrawn, so its figures are left out. "
        "Try again in a minute."
    ),
}


class WithdrawnReader(Protocol):
    """The set of withdrawn datasets (`stores.database.withdrawn_datasets.WithdrawnDatasets`)."""

    def begin(self) -> None: ...

    async def current(self) -> frozenset[str] | None: ...


@dataclass(frozen=True, slots=True)
class Withheld[T: (Part, ResolveResponse)]:
    """An answer or part as it may be shown: `shown`, the reason of every Spec it shows
    without figures, by `spec_id`, and the index of every part that answers with one."""

    shown: T
    reasons: Mapping[str, ObservationsOmissionReason]
    parts: frozenset[int]


def _reason(spec_id: str, withdrawn: frozenset[str] | None) -> ObservationsOmissionReason | None:
    if withdrawn is None:
        return WITHDRAWAL_CHECK_FAILED
    return OBSERVATIONS_WITHDRAWN if spec_id in withdrawn else None


def withheld_observations(reason: ObservationsOmissionReason) -> SpecObservations:
    """The preview of a Spec shown without figures."""
    return omitted_observations(reason, _MESSAGES[reason])


def _asked_slots(spec: Spec) -> list[Slot]:
    """The slots of `spec` with the years the request named (`named_window`), and with none when
    it named none: the slot is bound to the years the data served."""
    asked = named_window(spec)
    binding = (
        BindingUnbound()
        if asked is None
        else BindingValue(value=SlotValue(value_kind="time_window", time_window=asked))
    )
    return [
        slot.model_copy(update={"binding": binding})
        if slot.key.axis == "when" and slot.binding.kind != "unbound"
        else slot
        for slot in spec.resolved.slots
    ]


def _renderable(spec: Spec) -> Spec:
    """`spec` with the facts the renderer reads, empty where it was rebuilt without them, so
    that an answer is worded more plainly instead of failing."""
    try:
        _ = spec.resolved.sentence_facts
    except MembersNotStated:
        empty = SentenceFacts(members=[], constraint_properties=[])
        return spec.model_copy(update={"resolved": spec.resolved.stating_sentence_facts(empty)})
    return spec


def _shown_spec[S: Spec](spec: S, withdrawn: frozenset[str] | None) -> S:
    """`spec` as it may be shown, its equivalent readings each by their own id. A Spec that
    changes loses its sentence until the caller renders one."""
    resolved = spec.resolved
    twins = resolved.equivalent_readings
    if twins:
        twins = [
            shown if shown is twin else with_sentence(_renderable(shown))
            for twin in twins
            for shown in (_shown_spec(twin, withdrawn),)
        ]
    if (reason := _reason(spec.spec_id, withdrawn)) is not None:
        resolved = without_data(
            resolved,
            slots=_asked_slots(spec),
            observations=withheld_observations(reason),
            equivalent_readings=twins,
            rendered_sentence=None,
            sentence_plan=None,
        )
    elif twins and any(
        new is not old for new, old in zip(twins, resolved.equivalent_readings or (), strict=True)
    ):
        resolved = resolved.model_copy(update={"equivalent_readings": twins})
    return spec if resolved is spec.resolved else spec.model_copy(update={"resolved": resolved})


def _kept_warnings(
    warnings: Sequence[Warning],
    reasons: Mapping[str, ObservationsOmissionReason],
    clean: Sequence[Warning] = (),
) -> list[Warning]:
    """`warnings` of an answer or part showing the Specs of `reasons` without figures, less
    those that state data. One stays that names another Spec, or that a part with its figures
    states too, among the warnings `clean`."""
    stated = {(warning.code, warning.message) for warning in clean}
    return [
        warning
        for warning in warnings
        if not states_data(warning.code)
        or (warning.spec_id is not None and warning.spec_id not in reasons)
        or (warning.spec_id is None and (warning.code, warning.message) in stated)
    ]


def _answering_specs(part: Part) -> list[Spec]:
    """The Specs `part` states in its own sentence, in the order it shows them."""
    if isinstance(part, DefinitePart):
        return [part.spec]
    if isinstance(part, CandidatesPart):
        return part.candidates.specs
    if isinstance(part, NoDataPart):
        near = part.no_data
        matches = [near.flagged_match, near.alternate_match, *(near.nearest_real or ())]
        return [spec for spec in matches if spec is not None]
    return []


def _candidates(
    part: CandidatesPart, withdrawn: frozenset[str] | None, departures: Sequence[Departure]
) -> dict[str, object]:
    """The fields of a candidates part whose readings are shown as `withdrawn` allows."""
    specs = [_renderable(_shown_spec(spec, withdrawn)) for spec in part.candidates.specs]
    keep = sibling_how_properties(specs)
    specs = [with_sentence(spec, keep_how_properties=keep) for spec in specs]
    candidate_differences(specs, axis_declarations=declared_axis_names())
    plan = candidates_sentence_plan(
        specs,
        truncated=part.candidates.truncated,
        departures=departures,
        assumptions=part.assumptions,
    )
    return {
        "candidates": without_data(part.candidates, specs=specs),
        "sentence_plan": plan,
        "rendered_sentence": sentence_from_plan(plan),
    }


def _no_data(
    part: NoDataPart, withdrawn: frozenset[str] | None, departures: Sequence[Departure]
) -> dict[str, object]:
    """The fields of a refusal whose near matches are shown as `withdrawn` allows. Its
    sentence is the refusal's own message, which names no match, or the heading of its sentence
    when it was stored without one."""
    near = part.no_data
    nearest = [_renderable(_shown_spec(spec, withdrawn)) for spec in near.nearest_real or ()]
    keep = sibling_how_properties(nearest)

    def match(spec: Spec | None) -> Spec | None:
        return with_sentence(_renderable(_shown_spec(spec, withdrawn))) if spec else None

    heading = "".join(t.text for t in part.sentence_plan or () if t.segment == "heading")
    plan = [
        SentenceToken(kind="text", text=near.message or heading),
        *departure_tokens([departure.text for departure in departures], after_text=True),
    ]
    return {
        "no_data": without_data(
            near,
            flagged_match=match(near.flagged_match),
            alternate_match=match(near.alternate_match),
            nearest_real=[with_sentence(spec, keep_how_properties=keep) for spec in nearest]
            if near.nearest_real is not None
            else None,
        ),
        "sentence_plan": plan,
        "rendered_sentence": sentence_from_plan(plan),
    }


def _omission_warning(reason: ObservationsOmissionReason, spec_id: str) -> Warning:
    """The warning of a part whose figures are left out for `reason`."""
    message = _MESSAGES[reason]
    if reason == OBSERVATIONS_WITHDRAWN:
        return Warning(
            code=OBSERVATIONS_WITHDRAWN, severity="warn", message=message, spec_id=spec_id
        )
    return Warning(code=WITHDRAWAL_CHECK_FAILED, severity="warn", message=message, spec_id=spec_id)


def withhold_part(part: Part, withdrawn: frozenset[str] | None) -> Withheld[Part]:
    """`part` as it may be shown while the datasets `withdrawn` are withdrawn, or every
    dataset when it is None. A part that names none of them passes unchanged."""
    reasons = {
        spec.spec_id: reason
        for spec in iter_response_specs([part])
        if (reason := _reason(spec.spec_id, withdrawn)) is not None
    }
    if not reasons:
        if withdrawn is None and isinstance(part, NoDataPart):
            return _unchecked_refusal(part)
        return Withheld(part, reasons, frozenset())
    warned = [_omission_warning(reason, spec_id) for spec_id, reason in reasons.items()]
    if not any(spec.spec_id in reasons for spec in _answering_specs(part)):
        # Another reading of the answer is withheld, and the answer keeps its figures.
        assert isinstance(part, DefinitePart), "only a definite part's twins stand beside it"
        shown = part.model_copy(
            update={
                "spec": _shown_spec(part.spec, withdrawn),
                "warnings": [*part.warnings, *warned],
            }
        )
        return Withheld(shown, reasons, frozenset())
    warnings = [*_kept_warnings(part.warnings, reasons), *warned]
    departures = kept_departures(part.departures)
    given: dict[str, object] = {}
    if isinstance(part, DefinitePart):
        given = {"spec": with_sentence(_renderable(_shown_spec(part.spec, withdrawn)))}
    elif isinstance(part, CandidatesPart):
        given = _candidates(part, withdrawn, departures)
    elif isinstance(part, NoDataPart):
        given = _no_data(part, withdrawn, departures)
    return Withheld(without_data(part, warnings=warnings, **given), reasons, frozenset({0}))


def _unchecked_refusal(part: NoDataPart) -> Withheld[Part]:
    """`part`, which names no dataset to check, without the years and counts of the data it says
    it did not find, such as "The data covers only 1980 to 2025"."""
    departures = kept_departures(part.departures)
    warnings = _kept_warnings(part.warnings, {})
    if (len(departures), len(warnings)) == (len(part.departures), len(part.warnings)):
        return Withheld(part, {}, frozenset())
    shown = without_data(part, warnings=warnings, **_no_data(part, None, departures))
    return Withheld(shown, {}, frozenset({0}))


def withhold(
    response: ResolveResponse, withdrawn: frozenset[str] | None
) -> Withheld[ResolveResponse]:
    """`response` as it may be shown while the datasets `withdrawn` are withdrawn, or every
    dataset when it is None. A response that names none of them passes unchanged."""
    if not isinstance(response, Resolution):
        return Withheld(response, {}, frozenset())
    outcomes = [withhold_part(part, withdrawn) for part in response.parts]
    reasons = {
        spec_id: reason for outcome in outcomes for spec_id, reason in outcome.reasons.items()
    }
    if all(outcome.shown is part for outcome, part in zip(outcomes, response.parts, strict=True)):
        return Withheld(response, reasons, frozenset())
    parts = [
        outcome.shown.model_copy(update={"spec": _renderable(outcome.shown.spec)})
        if isinstance(outcome.shown, DefinitePart)
        else outcome.shown
        for outcome in outcomes
    ]
    sentence, plan = compose_envelope_sentence(parts) or (None, None)
    withheld = frozenset(index for index, outcome in enumerate(outcomes) if outcome.parts)
    warnings = _kept_warnings(
        response.diagnostics.warnings, reasons, _clean_warnings(parts, withheld)
    )
    shown = without_data(
        response,
        parts=parts,
        rendered_sentence=sentence,
        sentence_plan=plan,
        diagnostics=without_data(response.diagnostics, warnings=warnings),
    )
    return Withheld(shown, reasons, withheld)


def _clean_warnings(parts: Sequence[Part], withheld: frozenset[int]) -> list[Warning]:
    """The warnings of the `parts` that state their figures."""
    return [
        warning
        for index, part in enumerate(parts)
        if index not in withheld
        for warning in part.warnings
    ]


def _trailing(event: Event, answer: Withheld[ResolveResponse]) -> Event:
    """An event sent after the `response` event of `answer`, without the figures it withholds."""
    if isinstance(event, ObservationsEvent):
        reason = answer.reasons.get(event.spec_id)
        return (
            event
            if reason is None
            else without_data(event, observations=withheld_observations(reason))
        )
    if isinstance(
        event, SlotOptionsEvent | EntityOptionsEvent | PlaceOptionsEvent | FacetOptionsEvent
    ):
        return without_data(event) if event.spec_id in answer.reasons else event
    if isinstance(event, DoneEvent):
        shown = answer.shown
        clean = _clean_warnings(shown.parts, answer.parts) if isinstance(shown, Resolution) else ()
        return without_data(
            event,
            warnings=_kept_warnings(event.warnings, answer.reasons, clean),
            late_departures=[
                without_data(late) if late.part_index in answer.parts else late
                for late in event.late_departures
            ],
        )
    return event


async def withholding(
    events: AsyncGenerator[Event], datasets: WithdrawnReader
) -> AsyncGenerator[Event]:
    """Pass `events` on without the figures of withdrawn datasets.

    The set is read, when it is due, while the engine runs, and looked up once, at the
    `response` event. The events after it follow the same decision. A `sentence` event states
    its part's sentence ahead of the response, so sentence events wait for the next event and
    are built again from a response that changed."""
    datasets.begin()
    held: list[SentenceEvent] = []
    answer: Withheld[ResolveResponse] | None = None
    changed = False
    async with aclosing(events) as stream:
        async for event in stream:
            if isinstance(event, SentenceEvent):
                held.append(event)
                continue
            if isinstance(event, ResponseEvent):
                answer = withhold(event.response, await datasets.current())
                changed = answer.shown is not event.response
                if changed:
                    held = response_sentence_events(answer.shown) if held else []
                    event = event.model_copy(update={"response": answer.shown})
            elif answer is not None and changed:
                event = _trailing(event, answer)
            for sentence in held:
                yield sentence
            held = []
            yield event
    for sentence in held:
        yield sentence


__all__ = [
    "WithdrawnReader",
    "Withheld",
    "withheld_observations",
    "withhold",
    "withhold_part",
    "withholding",
]
