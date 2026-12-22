"""Show no figure from a dataset whose current stored version is withdrawn.

A finished answer looks its datasets up in the set of withdrawn ones (`WithdrawnReader`) after
every cache, so an answer computed or stored before a takedown follows it. `withhold` decides once per
Spec, by its own `spec_id`, and gives each withheld one a Spec without the facts read from the
data (`_without_figures`). The sentence renderers then run on those Specs as they run on any
other, so a sentence can state only what the Spec still holds. The part keeps its status,
says why in `resolved.observations.omitted`, and has the `Warning` of the same code:

- `observations_withdrawn` for a dataset in the set.
- `withdrawal_check_failed` for every dataset, when no set can be had. The answer goes out
  without figures, since it cannot tell which of them are withdrawn.

What an answer says of the question stays: the definition, the names it bound, the options it
offers beside the answer and the count of readings. `DEPARTURES` says which departures stay.

`/api` answers pass through `withholding`, streamed and buffered alike. `/v2` calls `withhold`
on the resolution it projects.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Final, Protocol, cast

from dfo_apis.search.models.doors.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Part,
    PartSource,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.parts.departure import Departure
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    CURRENCY_UNMAPPED_OMITTED,
    DATE_COVERAGE_PARTIAL,
    DEFLATOR_MISSING_OMITTED,
    DEFLATOR_PROJECTED,
    OBSERVATIONS_WITHDRAWN,
    ROLE_SCOPE_DEFAULTED,
    WHOLE_TOTAL_AVAILABLE,
    WITHDRAWAL_CHECK_FAILED,
)
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.spec.observations import SpecObservations, omitted_observations
from dfo_apis.search.models.spec.resolved_facts import DownloadFacts, MembersNotStated
from dfo_apis.search.models.spec.spec import NearestRealSpec, ResolvedSpec, Spec
from dfo_apis.search.models.terms.grammar import SentenceToken
from dfo_apis.search.models.terms.statvar import SentenceFacts
from dfo_apis.search.models.terms.vocab import (
    WITHHELD_REASONS,
    DepartureCode,
    ObservationsOmissionReason,
)
from dfo_apis.search.render.heading import declared_axis_names, sibling_how_properties
from dfo_apis.search.render.parts.candidates import candidate_differences, candidates_sentence_plan
from dfo_apis.search.render.parts.departures import departure_tokens
from dfo_apis.search.render.parts.envelope import compose_envelope_sentence
from dfo_apis.search.render.tokens import sentence_from_plan
from search.engine.assemble import with_sentence
from search.engine.envelope import iter_response_specs
from search.engine.events import (
    DoneEvent,
    Event,
    FacetOptionsEvent,
    ObservationsEvent,
    ResponseEvent,
    SentenceEvent,
)
from search.engine.region.sentence_events import response_sentence_events

_WORLD: Final = "Earth"
"""The one member of a worldwide total's scope."""

DEPARTURES: Final[Mapping[DepartureCode, bool]] = {
    "closest_match": True,
    "measure_not_applied": True,
    # Names the codes the figures add.
    "codes_summed": False,
    "operation_not_applied": True,
    "breakdown_not_applied": True,
    # Count the members without values, name the years served, or say what the values are.
    "entity_unavailable": False,
    "member_unavailable": False,
    "year_unavailable": False,
    "modelled_values": False,
    "group_read_as_members": False,
    "whole_total_read": True,
    "whole_total_unpublished": True,
    # Counts the private donors left out.
    "official_donors_read": False,
    "direction_discarded": True,
    "organisation_read_as_source": True,
    "direction_inferred": True,
    "organisation_read_as_party": True,
    "core_contribution_read": True,
    # States the last year of the dataset it did not answer from.
    "dataset_defaulted": False,
    "scope_limited": True,
}
"""Whether a part shown without figures keeps a departure of each code: one that says how the
question was read stays, and one that states a count, a year or the kind of value goes."""

_DATA_WARNINGS: Final = frozenset(
    {
        CURRENCY_UNMAPPED_OMITTED,
        DATE_COVERAGE_PARTIAL,
        DEFLATOR_MISSING_OMITTED,
        DEFLATOR_PROJECTED,
        ROLE_SCOPE_DEFAULTED,
        WHOLE_TOTAL_AVAILABLE,
    }
)
"""The warnings that count or date the data an answer serves, beside every `observations_` one."""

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


def _without_figures(resolved: ResolvedSpec, reason: ObservationsOmissionReason) -> ResolvedSpec:
    """`resolved` without what the data gave it: values, counts of rows, series and parties,
    and years."""
    scope = resolved.scope
    conversion = resolved.unit_conversion
    licence = resolved.download.licence if resolved.download is not None else None
    return resolved.model_copy(
        update={
            "observations": withheld_observations(reason),
            "headline": None,
            # The licence is the source's, whatever the data holds.
            "download": DownloadFacts(rows_exact=False, licence=licence) if licence else None,
            "years_with_data": None,
            "coverage": CoverageBare(has_data=resolved.coverage.has_data),
            # `member_count` counts the members with data, and the wire requires it: a floor of
            # 0 states none. `served_count` follows from the definition and stays.
            "stat_vars": resolved.stat_vars.model_copy(
                update={"data_date_range": None, "member_count": 0, "member_count_exact": False}
            ),
            # A worldwide total says so. Every other scope lists the members holding data.
            "scope": scope
            if scope is not None and [member.ref for member in scope.members] == [_WORLD]
            else None,
            "role_axis_facts": [
                fact.model_copy(
                    update={
                        "member_count": None,
                        "residual_count": None,
                        "members_available": False,
                    }
                )
                for fact in resolved.role_axis_facts
            ]
            if resolved.role_axis_facts is not None
            else None,
            # A value every member shares words the measure ("female"). The rest are counts.
            "open_axis_facts": [fact for fact in resolved.open_axis_facts if not fact.varies]
            if resolved.open_axis_facts is not None
            else None,
            "alternative_measures": [
                measure.model_copy(update={"served_rows": None, "served_rows_exact": None})
                for measure in resolved.alternative_measures
            ]
            if resolved.alternative_measures is not None
            else None,
            # Each currency states the served years it converts.
            "unit_conversion": conversion.model_copy(update={"currencies": []})
            if conversion is not None
            else None,
        }
    )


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
    if resolved.equivalent_readings:
        twins = [
            shown if shown is twin else with_sentence(_renderable(shown))
            for twin in resolved.equivalent_readings
            for shown in (_shown_spec(twin, withdrawn),)
        ]
        resolved = resolved.model_copy(update={"equivalent_readings": twins})
    if (reason := _reason(spec.spec_id, withdrawn)) is not None:
        resolved = _without_figures(resolved, reason)
    return spec if resolved is spec.resolved else spec.model_copy(update={"resolved": resolved})


def _states_data(warning: Warning) -> bool:
    """Whether `warning` states a count, a year or the outcome of a read of the data."""
    if warning.code in WITHHELD_REASONS:
        return False
    return warning.code in _DATA_WARNINGS or warning.code.startswith("observations_")


def _kept_warnings(
    warnings: Sequence[Warning], reasons: Mapping[str, ObservationsOmissionReason]
) -> list[Warning]:
    """`warnings` of an answer or part showing the Specs of `reasons` without figures, less
    those that state data and name no other Spec."""
    return [
        warning
        for warning in warnings
        if not _states_data(warning)
        or (warning.spec_id is not None and warning.spec_id not in reasons)
    ]


def _kept_departures(departures: Sequence[Departure]) -> list[Departure]:
    return [departure for departure in departures if DEPARTURES[departure.code]]


def _kept_sources(sources: Sequence[PartSource]) -> list[PartSource]:
    """The rows a client switches the source by, without the years and series they count."""
    return [row.model_copy(update={"years": None, "series": None}) for row in sources]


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
        "candidates": part.candidates.model_copy(update={"specs": specs}),
        "sentence_plan": plan,
        "rendered_sentence": sentence_from_plan(plan),
    }


def _no_data(
    part: NoDataPart, withdrawn: frozenset[str] | None, departures: Sequence[Departure]
) -> dict[str, object]:
    """The fields of a refusal whose near matches are shown as `withdrawn` allows. Its
    sentence is the refusal's own message, which names no match."""
    near = part.no_data
    nearest = [_renderable(_shown_spec(spec, withdrawn)) for spec in near.nearest_real or ()]
    keep = sibling_how_properties(nearest)

    def match(spec: Spec | None) -> Spec | None:
        return with_sentence(_renderable(_shown_spec(spec, withdrawn))) if spec else None

    plan = [
        SentenceToken(kind="text", text=near.message or ""),
        *departure_tokens([departure.text for departure in departures], after_text=True),
    ]
    return {
        "no_data": near.model_copy(
            update={
                "flagged_match": match(near.flagged_match),
                "alternate_match": match(near.alternate_match),
                "nearest_real": cast(
                    "list[NearestRealSpec]",
                    [with_sentence(spec, keep_how_properties=keep) for spec in nearest],
                )
                if near.nearest_real is not None
                else None,
            }
        ),
        "sources": _kept_sources(part.sources),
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
        return Withheld(part, reasons, frozenset())
    answers = any(spec.spec_id in reasons for spec in _answering_specs(part))
    departures = _kept_departures(part.departures) if answers else part.departures
    warnings = _kept_warnings(part.warnings, reasons) if answers else list(part.warnings)
    update: dict[str, object] = {
        "departures": departures,
        "warnings": [
            *warnings,
            *(_omission_warning(reason, spec_id) for spec_id, reason in reasons.items()),
        ],
    }
    if isinstance(part, DefinitePart):
        shown = _shown_spec(part.spec, withdrawn)
        update["spec"] = with_sentence(_renderable(shown)) if answers else shown
        if answers:
            update["sources"] = _kept_sources(part.sources)
    elif isinstance(part, CandidatesPart):
        update |= _candidates(part, withdrawn, departures)
    elif isinstance(part, NoDataPart):
        update |= _no_data(part, withdrawn, departures)
    return Withheld(
        part.model_copy(update=update),
        reasons,
        frozenset({0}) if answers else frozenset(),
    )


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
    if not reasons:
        return Withheld(response, reasons, frozenset())
    parts = [
        outcome.shown.model_copy(update={"spec": _renderable(outcome.shown.spec)})
        if isinstance(outcome.shown, DefinitePart)
        else outcome.shown
        for outcome in outcomes
    ]
    sentence, plan = compose_envelope_sentence(parts) or (None, None)
    diagnostics = response.diagnostics
    shown = response.model_copy(
        update={
            "parts": parts,
            "rendered_sentence": sentence,
            "sentence_plan": plan,
            "diagnostics": diagnostics.model_copy(
                update={"warnings": _kept_warnings(diagnostics.warnings, reasons)}
            ),
        }
    )
    return Withheld(
        shown, reasons, frozenset(index for index, outcome in enumerate(outcomes) if outcome.parts)
    )


def _trailing(event: Event, answer: Withheld[ResolveResponse]) -> Event:
    """An event sent after the `response` event of `answer`, without the figures it withholds.
    The options beside the answer pass unchanged."""
    if isinstance(event, ObservationsEvent) and (reason := answer.reasons.get(event.spec_id)):
        return event.model_copy(
            update={"observations": withheld_observations(reason), "headline": None}
        )
    if isinstance(event, FacetOptionsEvent) and event.sources is not None:
        return event.model_copy(
            update={
                "sources": [
                    entry.model_copy(update={"sources": _kept_sources(entry.sources)})
                    if entry.part_index in answer.parts
                    else entry
                    for entry in event.sources
                ]
            }
        )
    if isinstance(event, DoneEvent):
        return event.model_copy(
            update={
                "warnings": _kept_warnings(event.warnings, answer.reasons),
                "late_departures": [
                    late.model_copy(update={"departures": _kept_departures(late.departures)})
                    if late.part_index in answer.parts
                    else late
                    for late in event.late_departures
                ],
            }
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
    async with aclosing(events) as stream:
        async for event in stream:
            if isinstance(event, SentenceEvent):
                held.append(event)
                continue
            if isinstance(event, ResponseEvent):
                answer = withhold(event.response, await datasets.current())
                if answer.reasons:
                    held = response_sentence_events(answer.shown) if held else []
                    event = event.model_copy(update={"response": answer.shown})
            elif answer is not None and answer.reasons:
                event = _trailing(event, answer)
            for sentence in held:
                yield sentence
            held = []
            yield event
    for sentence in held:
        yield sentence


__all__ = [
    "DEPARTURES",
    "WithdrawnReader",
    "Withheld",
    "withheld_observations",
    "withhold",
    "withhold_part",
    "withholding",
]
