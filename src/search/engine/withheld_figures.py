"""Show no figure from a dataset whose current stored version is withdrawn.

A finished answer looks its datasets up in the set of withdrawn ones (`WithdrawnReader`) after
every cache, so an answer computed or stored before a takedown follows it. `withhold` decides once per
Spec, by its id and the names of its content (`dataset_content`), since a takedown of the dataset one surface
issues holds for the other too, and gives each withheld one a Spec without the facts read from the
data (`withheld_fields.FIELDS` rules on every field). The sentence renderers then run on those Specs as they run on any
other, so a sentence can state only what the Spec still holds. The part keeps its status,
says why in `resolved.observations.omitted`, and has the `Warning` of the same code:

- `observations_withdrawn` for a dataset in the set.
- `withdrawal_check_failed` for every dataset, when no set can be had. The answer goes out
  without figures, since it cannot tell which of them are withdrawn. A dataset whose content cannot
  be told has it too, while any dataset is withdrawn.

A dataset outside the set can still preview a wrong source row that an operator named
(`admin withhold-rows`), since the row is in every dataset over its place and year. Its build is
refused, so a Spec whose preview has such a row (`withheld_previews.shows_one`) is shown without
figures too, with `observations_withdrawn`. Every other Spec that can have such a row
(`withheld_previews.could_show_one`) keeps its figures only by a preview that lost no read. One with
no preview, such as a candidate or a near match, or whose preview never comes or lost a read, has
`withdrawal_check_failed`. A preview that a limit cut short or left out lost no read. `_reason`
decides this for each Spec of a response. A stream sends a preview after the answer, so
`withholding` keeps the answer back until the preview is read, and one decision holds for both.

A part that keeps its figures can name another dataset beside them: a source with its years, a
measure with its rows, a component with its periods. Those of a withdrawn dataset go from every
part and every later event, and the name stays (`withheld_fields.without_others`). An option
stays too, without the rows and years of the withdrawn dataset a pick of it reads
(`withheld_options.Picks`).

What an answer says of the question stays: the definition, the names it bound and the count of
readings.

A part whose rebuilding fails goes out as one that states its definition alone (`_bare_part`),
and the failure is logged at ERROR, so a fault here costs a part its words and not the request.

`/api` answers pass through `withholding`, streamed and buffered alike. `/v2` calls `withhold`
on the resolution it projects. The two options routes, which list the options of a dataset with no
answer beside them, call `withhold_options`.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Final, Protocol

from dfo_apis.search.models.outcomes import CandidateSet, NoData
from dfo_apis.search.models.parts.departure import Departure
from dfo_apis.search.models.parts.envelope import Diagnostics, Warning
from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_WITHDRAWN,
    WITHDRAWAL_CHECK_FAILED,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Part,
    Resolution,
    ResolveResponse,
    UnsupportedPart,
)
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.spec.observations import SpecObservations, omitted_observations
from dfo_apis.search.models.spec.options import SlotOption
from dfo_apis.search.models.spec.resolved_facts import MembersNotStated
from dfo_apis.search.models.spec.spec import ResolvedSpec, Spec
from dfo_apis.search.models.spec.spec_id import unrecorded_spec_id
from dfo_apis.search.models.spec.trace import ResolutionTrace
from dfo_apis.search.models.terms.grammar import (
    BindingUnbound,
    BindingValue,
    SentenceToken,
    Slot,
    SlotValue,
)
from dfo_apis.search.models.terms.statvar import ResolvedStatVars, SentenceFacts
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
from dfo_data_tools.platform.runtime.request_deadline import deadline_ended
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
from search.engine.withheld_fields import (
    kept_departures,
    log_failure,
    states_data,
    without_data,
    without_others,
)
from search.engine.withheld_options import MENU_EVENTS, Content, OptionAxis, Picks, states_figures
from search.engine.withheld_previews import (
    could_show_one,
    read_failed,
    shows_one,
)

if TYPE_CHECKING:
    # Search loads no database module when its own stores are off.
    from dfo_apis.stores.database.withheld_rows import WithheldRows

_MESSAGES: Final[Mapping[ObservationsOmissionReason, str]] = {
    OBSERVATIONS_WITHDRAWN: (
        "The published figures of this dataset are withdrawn, so the answer shows none of them."
    ),
    WITHDRAWAL_CHECK_FAILED: (
        "We could not check whether this data has been withdrawn, so its figures are left out. "
        "Ask for this data on its own with a preview, or try again in a minute."
    ),
}

_FAULT: Final = "The figures of this answer are left out because of a fault on our side."
"""What a part says that could not be rebuilt."""

_OPTIONS_FAULT: Final = (
    "Some options beside this answer are shown without their rows and years because of a fault on "
    "our side."
)
"""What a part says whose options' datasets could not be told."""

_LIST_WITHDRAWN: Final = (
    "The published figures of this dataset are withdrawn, so this list shows none of them."
)
_LIST_UNCHECKED: Final = (
    "We could not check whether this data has been withdrawn, so this list shows none of its "
    "figures. Try again in a minute."
)
_LIST_FAULT: Final = (
    "Some options are shown without their rows and years because of a fault on our side."
)
"""The three texts of a list of options, which has no answer beside it."""


type Reasons = Mapping[str, ObservationsOmissionReason]

type Rows = frozenset[WithheldRows]
type Previews = Mapping[str, SpecObservations | None]
"""The previews read for the Specs of an answer that do not embed one, by `spec_id`, `None` for one
that was due on a stream and never came."""

_NO_ROWS: Final[Rows] = frozenset()
_NO_PREVIEWS: Final[Previews] = {}


class WithdrawnReader(Protocol):
    """The set of withdrawn datasets (`stores.database.withdrawn_datasets.WithdrawnDatasets`), and
    the withdrawn source rows read with it, which `rows` gives after `current`."""

    def begin(self) -> None: ...

    async def current(self) -> frozenset[str] | None: ...

    def rows(self) -> frozenset[WithheldRows]: ...


@dataclass(frozen=True, slots=True)
class Withheld[T: (Part, ResolveResponse)]:
    """An answer or part as it may be shown: `shown`, the reason of every Spec it shows
    without figures, by `spec_id`, the index of every part that answers with one, and the
    datasets its options read when picked."""

    shown: T
    reasons: Mapping[str, ObservationsOmissionReason]
    parts: frozenset[int]
    picks: Picks = field(default_factory=Picks)


def _reason(
    spec: Spec,
    withdrawn: frozenset[str] | None,
    picks: Picks,
    rows: Rows,
    previews: Previews,
) -> ObservationsOmissionReason | None:
    """Why `spec` is shown without figures, and None where it keeps them. With no row named,
    neither its preview nor its variables are read."""
    if withdrawn is None:
        return WITHDRAWAL_CHECK_FAILED
    preview = spec.resolved.observations
    if preview is None:
        preview = previews.get(spec.spec_id)
    if shows_one(preview, rows):
        return OBSERVATIONS_WITHDRAWN
    unchecked = could_show_one(spec.resolved, rows) and (preview is None or read_failed(preview))
    if withdrawn:
        names = picks.names_of(spec)
        if not withdrawn.isdisjoint({spec.spec_id, *names}):
            return OBSERVATIONS_WITHDRAWN
        unchecked = unchecked or not names
    return WITHDRAWAL_CHECK_FAILED if unchecked else None


def _reasons(
    part: Part,
    withdrawn: frozenset[str] | None,
    picks: Picks,
    rows: Rows,
    previews: Previews,
) -> Reasons:
    """The reason of each Spec of `part` shown without figures, by its id."""
    return {
        spec.spec_id: reason
        for spec in iter_response_specs([part])
        if (reason := _reason(spec, withdrawn, picks, rows, previews)) is not None
    }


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


def renderable(spec: Spec) -> Spec:
    """`spec` with the facts the renderer reads, empty where it was rebuilt without them, so
    that an answer is worded more plainly instead of failing."""
    try:
        _ = spec.resolved.sentence_facts
    except MembersNotStated:
        empty = SentenceFacts(members=[], constraint_properties=[])
        return spec.model_copy(update={"resolved": spec.resolved.stating_sentence_facts(empty)})
    return spec


def _shown_spec[S: Spec](spec: S, reasons: Reasons) -> S:
    """`spec` as it may be shown for `reasons`, its equivalent readings each by their own. A Spec that
    changes loses its sentence until the caller renders one."""
    resolved = spec.resolved
    twins = resolved.equivalent_readings
    if twins:
        twins = [
            shown if shown is twin else with_sentence(renderable(shown))
            for twin in twins
            for shown in (_shown_spec(twin, reasons),)
        ]
    if (reason := reasons.get(spec.spec_id)) is not None:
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


def _beside_twins(part: Part, reasons: Reasons) -> dict[str, object]:
    """The fields of `part`, whose answering Specs keep their figures, that hold a Spec with a
    withheld equivalent reading."""
    if isinstance(part, DefinitePart):
        return {"spec": _shown_spec(part.spec, reasons)}
    if isinstance(part, CandidatesPart):
        specs = [_shown_spec(spec, reasons) for spec in part.candidates.specs]
        return {"candidates": part.candidates.model_copy(update={"specs": specs})}
    if isinstance(part, NoDataPart):
        near = part.no_data
        flagged, alternate = (
            spec and _shown_spec(spec, reasons)
            for spec in (near.flagged_match, near.alternate_match)
        )
        nearest = near.nearest_real and [_shown_spec(s, reasons) for s in near.nearest_real]
        update = {"flagged_match": flagged, "alternate_match": alternate, "nearest_real": nearest}
        return {"no_data": near.model_copy(update=update)}
    return {}


def _candidates(
    part: CandidatesPart, reasons: Reasons, departures: Sequence[Departure]
) -> dict[str, object]:
    """The fields of a candidates part whose readings are shown as `reasons` allow."""
    specs = [renderable(_shown_spec(spec, reasons)) for spec in part.candidates.specs]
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
    part: NoDataPart, reasons: Reasons, departures: Sequence[Departure]
) -> dict[str, object]:
    """The fields of a refusal whose near matches are shown as `reasons` allow. Its
    sentence is the refusal's own message, which names no match, or the heading of its sentence
    when it was stored without one."""
    near = part.no_data
    nearest = [renderable(_shown_spec(spec, reasons)) for spec in near.nearest_real or ()]
    keep = sibling_how_properties(nearest)

    def match(spec: Spec | None) -> Spec | None:
        return with_sentence(renderable(_shown_spec(spec, reasons))) if spec else None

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


def _omission_warning(
    reason: ObservationsOmissionReason, spec_id: str | None, message: str | None = None
) -> Warning:
    """The warning of a part whose figures are left out for `reason`, in the reason's words or
    those of `message`."""
    message = message or _MESSAGES[reason]
    if reason == OBSERVATIONS_WITHDRAWN:
        return Warning(
            code=OBSERVATIONS_WITHDRAWN, severity="warn", message=message, spec_id=spec_id
        )
    return Warning(code=WITHDRAWAL_CHECK_FAILED, severity="warn", message=message, spec_id=spec_id)


def _bare_message(reason: ObservationsOmissionReason) -> str:
    """Why a bare part has no figures of a dataset: its withdrawal, or else the fault."""
    return _MESSAGES[reason] if reason == OBSERVATIONS_WITHDRAWN else _FAULT


def _bare_spec(spec: Spec, reason: ObservationsOmissionReason) -> Spec:
    """The id, the definition and the shape of `spec`, built without its other facts."""
    message = _bare_message(reason)
    return Spec(
        spec_id=spec.spec_id,
        definition=spec.definition,
        resolved=ResolvedSpec(
            shape=spec.resolved.shape,
            slots=[],
            stat_vars=ResolvedStatVars(member_count=0, member_count_exact=False),
            entities=[],
            coverage=CoverageBare(has_data=spec.resolved.coverage.has_data),
            trace=ResolutionTrace(resolved_entities=[], resolved_sources=[], slot_filters=[]),
            observations=omitted_observations(reason, message),
            rendered_sentence=message,
            sentence_plan=[SentenceToken(kind="text", text=message)],
        ),
    )


def _bare_part(
    part: Part,
    withdrawn: frozenset[str] | None,
    picks: Picks,
    rows: Rows,
    previews: Previews,
) -> Withheld[Part]:
    """`part` with its status, its question and the definitions it answers with, and nothing
    else. A Spec outside `withdrawn` loses its figures too, with the code of one that was not
    checked and the words of a fault (`_FAULT`)."""
    reasons = {
        spec.spec_id: _reason(spec, withdrawn, picks, rows, previews) or WITHDRAWAL_CHECK_FAILED
        for spec in iter_response_specs([part])
    }

    def bare(spec: Spec) -> Spec:
        return _bare_spec(spec, reasons[spec.spec_id])

    question = part.variable_text
    warnings = [
        _omission_warning(reason, spec.spec_id, _bare_message(reason))
        for spec in _answering_specs(part)
        for reason in (reasons[spec.spec_id],)
    ]
    plan = [SentenceToken(kind="text", text=_FAULT)]
    shown: Part
    if isinstance(part, DefinitePart):
        shown = DefinitePart(
            status="definite", variable_text=question, warnings=warnings, spec=bare(part.spec)
        )
    elif isinstance(part, CandidatesPart):
        held = part.candidates
        shown = CandidatesPart(
            status="candidates",
            variable_text=question,
            warnings=warnings,
            rendered_sentence=_FAULT,
            sentence_plan=plan,
            candidates=CandidateSet(
                ordering=held.ordering,
                max_candidates=held.max_candidates,
                specs=[bare(spec) for spec in held.specs],
                truncated=held.truncated,
            ),
        )
    elif isinstance(part, NoDataPart):
        near = part.no_data
        shown = NoDataPart(
            status="no_data",
            variable_text=question,
            # A refusal can name no dataset, and says why it is bare all the same.
            warnings=warnings or [_omission_warning(WITHDRAWAL_CHECK_FAILED, None, _FAULT)],
            rendered_sentence=_FAULT,
            sentence_plan=plan,
            no_data=NoData(
                reason=near.reason,
                gate=near.gate,
                message=_FAULT,
                elected_count=None if near.elected_count is None else 0,
                flagged_match=near.flagged_match and bare(near.flagged_match),
                alternate_match=near.alternate_match and bare(near.alternate_match),
            ),
        )
    else:
        shown = UnsupportedPart(
            status="unsupported", variable_text=question, unsupported=part.unsupported
        )
    return Withheld(shown, reasons, frozenset({0}))


def withhold_part(
    part: Part,
    withdrawn: frozenset[str] | None,
    picks: Picks | None = None,
    *,
    rows: Rows = _NO_ROWS,
    previews: Previews = _NO_PREVIEWS,
) -> Withheld[Part]:
    """`part` as it may be shown while the datasets `withdrawn` and the source rows `rows` are
    withdrawn, or every dataset when `withdrawn` is None. A part that names none of them passes unchanged, and one that
    cannot be rebuilt goes out bare. `picks` keeps the ids of its options' datasets for the
    events after the answer."""
    if picks is None:
        with Picks() as picks:
            return withhold_part(part, withdrawn, picks, rows=rows, previews=previews)
    try:
        held = _withhold_part(part, withdrawn, picks, rows, previews)
    except Exception as exc:
        log_failure(exc, "bare_part")
        return _bare_part(part, withdrawn, picks, rows, previews)
    if not picks.faulted([spec.spec_id for spec in iter_response_specs([part])]):
        return held
    warnings = [*held.shown.warnings, _options_fault()]
    return replace(held, shown=held.shown.model_copy(update={"warnings": warnings}))


def _options_fault(message: str = _OPTIONS_FAULT) -> Warning:
    """The warning that names no dataset, since the part's own figures are not left out."""
    return _omission_warning(WITHDRAWAL_CHECK_FAILED, None, message)


def _without_total_years(part: Part, withdrawn: frozenset[str] | None, picks: Picks) -> Part:
    """`part` with no year of another dataset in the text of a departure, and `part` itself when
    it states none that is withdrawn."""
    ids = [spec.spec_id for spec in _answering_specs(part)]
    departures = picks.departures(part.departures, ids, withdrawn)
    if departures == part.departures:
        return part
    texts = _new_texts([part], [departures])
    return part.model_copy(update={"departures": departures, **_reworded(part, texts)})


def _new_texts(parts: Sequence[Part], departures: Sequence[Sequence[Departure]]) -> dict[str, str]:
    """The text each departure of `parts` has in `departures`, by the text it had."""
    return {
        old.text: new.text
        for part, shown in zip(parts, departures, strict=True)
        for old, new in zip(part.departures, shown, strict=False)
        if old.text != new.text
    }


def _reworded(stated: Part | Resolution, texts: Mapping[str, str]) -> dict[str, object]:
    """The sentence fields of `stated` with each departure's text as `texts` has it."""
    if not stated.sentence_plan or not texts:
        return {}
    plan = [
        token.model_copy(update={"text": texts[token.text]})
        if token.segment == "departure" and token.text in texts
        else token
        for token in stated.sentence_plan
    ]
    return {"sentence_plan": plan, "rendered_sentence": sentence_from_plan(plan)}


def _withhold_part(
    part: Part,
    withdrawn: frozenset[str] | None,
    picks: Picks,
    rows: Rows,
    previews: Previews,
) -> Withheld[Part]:
    part = _without_total_years(without_others(part, withdrawn, picks), withdrawn, picks)
    reasons = _reasons(part, withdrawn, picks, rows, previews)
    if not reasons:
        if withdrawn is None and isinstance(part, NoDataPart):
            return _unchecked_refusal(part)
        return Withheld(part, reasons, frozenset())
    warned = [_omission_warning(reason, spec_id) for spec_id, reason in reasons.items()]
    if not any(spec.spec_id in reasons for spec in _answering_specs(part)):
        # Equivalent readings alone are withheld, and the answer keeps its figures.
        shown = part.model_copy(
            update={"warnings": [*part.warnings, *warned], **_beside_twins(part, reasons)}
        )
        return Withheld(shown, reasons, frozenset())
    warnings = [*_kept_warnings(part.warnings, reasons), *warned]
    departures = kept_departures(part.departures)
    given: dict[str, object] = {}
    if isinstance(part, DefinitePart):
        given = {"spec": with_sentence(renderable(_shown_spec(part.spec, reasons)))}
    elif isinstance(part, CandidatesPart):
        given = _candidates(part, reasons, departures)
    elif isinstance(part, NoDataPart):
        given = _no_data(part, reasons, departures)
    return Withheld(without_data(part, warnings=warnings, **given), reasons, frozenset({0}))


def _unchecked_refusal(part: NoDataPart) -> Withheld[Part]:
    """`part`, which names no dataset to check, without the years and counts of the data it says
    it did not find, such as "The data covers only 1980 to 2025"."""
    departures = kept_departures(part.departures)
    warnings = _kept_warnings(part.warnings, {})
    if (len(departures), len(warnings)) == (len(part.departures), len(part.warnings)):
        return Withheld(part, {}, frozenset())
    shown = without_data(part, warnings=warnings, **_no_data(part, {}, departures))
    return Withheld(shown, {}, frozenset({0}))


def withhold(
    response: ResolveResponse,
    withdrawn: frozenset[str] | None,
    picks: Picks | None = None,
    *,
    rows: Rows = _NO_ROWS,
    previews: Previews = _NO_PREVIEWS,
) -> Withheld[ResolveResponse]:
    """`response` as it may be shown while the datasets `withdrawn` and the source rows `rows` are
    withdrawn, or every dataset when `withdrawn` is None. A response that names none of them passes unchanged. `picks` is as
    `withhold_part` has it. `previews` has those that `response` does not embed."""
    if picks is None:
        with Picks() as picks:
            return withhold(response, withdrawn, picks, rows=rows, previews=previews)
    if not isinstance(response, Resolution):
        return Withheld(response, {}, frozenset())
    if rows:
        # A Spec can answer one part and be a candidate of another, which embeds no preview. A
        # stream has the preview by its id, and so does this.
        embedded = {
            spec.spec_id: spec.resolved.observations
            for spec in iter_response_specs(response.parts)
            if spec.resolved.observations is not None
        }
        previews = {**embedded, **previews}
    outcomes = [
        withhold_part(part, withdrawn, picks, rows=rows, previews=previews)
        for part in response.parts
    ]
    reasons = {
        spec_id: reason for outcome in outcomes for spec_id, reason in outcome.reasons.items()
    }
    if all(outcome.shown is part for outcome, part in zip(outcomes, response.parts, strict=True)):
        return Withheld(response, reasons, frozenset(), picks)
    withheld = frozenset(index for index, outcome in enumerate(outcomes) if outcome.parts)
    parts = [outcome.shown for outcome in outcomes]
    if not reasons and not withheld:
        # What changed is beside the parts' own figures, and of that the sentence states the
        # departures alone.
        texts = _new_texts(response.parts, [part.departures for part in parts])
        shown = response.model_copy(update={"parts": parts, **_reworded(response, texts)})
        return Withheld(shown, reasons, withheld, picks)
    try:
        shown = _answer(response, parts, reasons, withheld)
    except Exception as exc:
        log_failure(exc, "bare_answer")
        shown = _bare_answer(response, parts)
    return Withheld(shown, reasons, withheld, picks)


def _bare_answer(response: Resolution, parts: list[Part]) -> Resolution:
    """The answer of `parts` with the request's echo, their sentences one after another and no
    warning of its own."""
    plan = [
        token.model_copy(update={"part_index": index})
        for index, part in enumerate(parts)
        for token in [
            *((part.spec.resolved if isinstance(part, DefinitePart) else part).sentence_plan or ()),
            SentenceToken(kind="text", text=" "),
        ]
    ][:-1]
    held = response.diagnostics
    return Resolution(
        query_echo=response.query_echo,
        diagnostics=Diagnostics(
            engine_build=held.engine_build,
            trace_id=held.trace_id,
            timing_ms=held.timing_ms,
            timed_out=held.timed_out,
            warnings=[],
        ),
        parts=parts,
        rendered_sentence=sentence_from_plan(plan),
        sentence_plan=plan,
    )


def _answer(
    response: Resolution,
    parts: list[Part],
    reasons: Mapping[str, ObservationsOmissionReason],
    withheld: frozenset[int],
) -> Resolution:
    """`response` answering with `parts`, of which `withheld` state no figure."""
    parts = [
        part.model_copy(update={"spec": renderable(part.spec)})
        if isinstance(part, DefinitePart)
        else part
        for part in parts
    ]
    sentence, plan = compose_envelope_sentence(parts) or (None, None)
    warnings = _kept_warnings(
        response.diagnostics.warnings, reasons, _clean_warnings(parts, withheld)
    )
    return without_data(
        response,
        parts=parts,
        rendered_sentence=sentence,
        sentence_plan=plan,
        diagnostics=without_data(response.diagnostics, warnings=warnings),
    )


def _clean_warnings(parts: Sequence[Part], withheld: frozenset[int]) -> list[Warning]:
    """The warnings of the `parts` that state their figures."""
    return [
        warning
        for index, part in enumerate(parts)
        if index not in withheld
        for warning in part.warnings
    ]


@dataclass(frozen=True, slots=True)
class WithheldOptions:
    """The options of one axis of a dataset as they may be shown. `own` says whether the
    dataset's own figures are left out, and `warnings` why any are."""

    options: list[SlotOption]
    own: bool = False
    warnings: list[Warning] = field(default_factory=list)


def withhold_options(
    options: Sequence[SlotOption],
    axis: OptionAxis | None,
    *,
    content: Content,
    withdrawn: frozenset[str] | None,
    dataset_id: str | None = None,
) -> WithheldOptions:
    """The `options` of `axis` of a dataset, listed without an answer, as an answer with that
    dataset shows them. A `content` that cannot be looked up leaves every figure out as a fault does.

    An option whose pick reads a dataset of `withdrawn` has no row count and no years, and so
    has every option while the dataset itself is withdrawn or `withdrawn` is None. The dataset
    is withdrawn under `dataset_id`, the id it was asked for by, or under any id with the same
    content (`dataset_content`). A caller that lists the dataset's own figures, and no options, gives no `axis`. Options
    that state no figure pass unchanged, with no warning."""
    if withdrawn == frozenset() or (axis is not None and not any(map(states_figures, options))):
        return WithheldOptions(list(options))

    with Picks() as picks:
        bare = picks.shown_options(options, axis or ("slot", ""), "", None)
        names: frozenset[str] = frozenset()
        try:
            names = content.names()
        except Exception as exc:
            log_failure(exc, "options_without_figures", options=len(options))
        spec_id = dataset_id or (unrecorded_spec_id(content.identity) if names else None)
        reason = (
            WITHDRAWAL_CHECK_FAILED
            if withdrawn is None
            else OBSERVATIONS_WITHDRAWN
            if not withdrawn.isdisjoint({dataset_id, *names} - {None})
            else None
        )
        if reason is not None:
            message = _LIST_WITHDRAWN if reason == OBSERVATIONS_WITHDRAWN else _LIST_UNCHECKED
            return WithheldOptions(bare, True, [_omission_warning(reason, spec_id, message)])
        fault = _options_fault(_LIST_FAULT)
        if not names or spec_id is None:
            return WithheldOptions(bare, True, [fault])
        if axis is None:
            return WithheldOptions(list(options))
        picks.learn(spec_id, content)
        shown = picks.shown_options(options, axis, spec_id, withdrawn)
        return WithheldOptions(shown, False, [fault] if picks.faulted() else [])


def _sentences(response: ResolveResponse) -> list[SentenceEvent]:
    """The sentence events of `response`, and none when they cannot be built."""
    try:
        return response_sentence_events(response)
    except Exception as exc:
        log_failure(exc, "no_sentence_events")
        return []


def _trailing(
    event: Event,
    answer: Withheld[ResolveResponse],
    withdrawn: frozenset[str] | None,
    rows: Rows,
) -> Event | None:
    """`event`, sent after the `response` event of `answer`, without the figures it withholds,
    or None when it cannot be rebuilt. The `done` event then goes without its warnings and late
    departures, since a stream ends with it."""
    try:
        return _trailing_event(event, answer, withdrawn, rows)
    except Exception as exc:
        if not isinstance(event, DoneEvent):
            log_failure(exc, "no_event")
            return None
        log_failure(exc, "bare_done")
        return DoneEvent(
            elapsed_ms=event.elapsed_ms,
            timed_out=event.timed_out,
            degraded_leg=event.degraded_leg,
            trace_id=event.trace_id,
            telemetry=event.telemetry,
        )


def _trailing_event(
    event: Event,
    answer: Withheld[ResolveResponse],
    withdrawn: frozenset[str] | None,
    rows: Rows,
) -> Event:
    event = without_others(event, withdrawn)
    if isinstance(event, ObservationsEvent) and shows_one(event.observations, rows):
        return without_data(event, observations=withheld_observations(OBSERVATIONS_WITHDRAWN))
    if withdrawn != frozenset():
        if isinstance(event, MENU_EVENTS):
            event = answer.picks.shown_menu(event, event.spec_id, withdrawn)
        elif isinstance(event, DoneEvent):
            event = _with_options_beside(event, answer, withdrawn)
    if not answer.reasons and not answer.parts:
        return event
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


def _with_options_beside(
    event: DoneEvent, answer: Withheld[ResolveResponse], withdrawn: frozenset[str] | None
) -> DoneEvent:
    """`event` with no year of a withdrawn total in its late departures, and with the warning of
    a fault in the options sent since the answer, which could not state it."""
    late = [
        held
        if departures == held.departures
        else held.model_copy(update={"departures": departures})
        for held in event.late_departures
        for departures in (answer.picks.departures(held.departures, [held.spec_id], withdrawn),)
    ]
    warnings = event.warnings
    parts = answer.shown.parts if isinstance(answer.shown, Resolution) else []
    if answer.picks.faulted() and not any(_options_fault() in part.warnings for part in parts):
        warnings = [*warnings, _options_fault()]
    return event.model_copy(update={"late_departures": late, "warnings": warnings})


async def off_the_loop[T](withhold: Callable[[], T], withdrawn: frozenset[str] | None) -> T:
    """What `withhold` leaves of an answer while the datasets `withdrawn` are withdrawn, run in a
    thread unless none is. Each option of a menu takes a millisecond or two to look up, and an
    answer can hold a hundred."""
    if withdrawn == frozenset():
        return withhold()
    return await asyncio.to_thread(withhold)


def _previews_due(response: ResolveResponse, rows: Rows) -> set[str]:
    """The `spec_id` of each definite answer of `response` whose preview is still to come and can
    have one of `rows`."""
    if not rows or not isinstance(response, Resolution):
        return set()
    return {
        part.spec.spec_id
        for part in response.parts
        if isinstance(part, DefinitePart)
        and part.spec.resolved.observations is None
        and could_show_one(part.spec.resolved, rows)
    }


async def _until_previews(
    stream: AsyncGenerator[Event], due: set[str]
) -> tuple[list[Event], Previews, BaseException | None]:
    """The events of `stream` up to the last preview of the Specs `due`, those previews, and the
    error or the hard deadline that ended the wait, `None` where neither did. It stops at `done`,
    which can come without a preview. A cancellation that the request's deadline did not make
    (`deadline_ended`) is of a client that went away, and is raised at once."""
    later: list[Event] = []
    previews: dict[str, SpecObservations | None] = dict.fromkeys(due)
    while None in previews.values():
        try:
            event = await anext(stream, None)
        except asyncio.CancelledError as cut:
            if not deadline_ended():
                raise
            return later, previews, cut
        except Exception as failed:
            return later, previews, failed
        if event is None:
            break
        later.append(event)
        if isinstance(event, ObservationsEvent):
            previews[event.spec_id] = event.observations
        elif isinstance(event, DoneEvent):
            break
    return later, previews, None


async def withholding(
    events: AsyncGenerator[Event], datasets: WithdrawnReader, *, previews_asked: bool
) -> AsyncGenerator[Event]:
    """Pass `events` on without the figures of withdrawn datasets.

    The set is read, when it is due, while the engine runs, and looked up once, at the
    `response` event. The events after it follow the same decision. A `sentence` event states
    its part's sentence ahead of the response, so sentence events wait for the next event and
    are built again from a response that changed.

    While an operator has named wrong source rows, a response whose preview can have one waits for
    that preview, and the events in between with it, since the counts, the years and the sentence
    it states are of the same rows. No other response waits, and none does where the request asked
    for no preview (`previews_asked`). A Spec that can have such a row and whose preview does not
    come is shown without figures. An error in that wait, or the cancellation by the hard deadline,
    is raised once the response and those events are sent."""
    datasets.begin()
    held: list[SentenceEvent] = []
    answer: Withheld[ResolveResponse] | None = None
    withdrawn: frozenset[str] | None = None
    rows = _NO_ROWS
    with Picks() as picks:
        async with aclosing(events) as stream:
            async for event in stream:
                if isinstance(event, SentenceEvent):
                    held.append(event)
                    continue
                later: Sequence[Event] = ()
                failed: BaseException | None = None
                if isinstance(event, ResponseEvent):
                    withdrawn, rows = await datasets.current(), datasets.rows()
                    due = _previews_due(event.response, rows) if previews_asked else set()
                    later, previews, failed = await _until_previews(stream, due)
                    answer = await off_the_loop(
                        partial(
                            withhold, event.response, withdrawn, picks, rows=rows, previews=previews
                        ),
                        withdrawn,
                    )
                    if answer.shown is not event.response:
                        held = _sentences(answer.shown) if held else []
                        event = event.model_copy(update={"response": answer.shown})
                elif answer is not None:
                    later, event = [event], None
                for sentence in held:
                    yield sentence
                held = []
                if event is not None:
                    yield event
                for each in later:
                    assert answer is not None
                    shown = await off_the_loop(
                        partial(_trailing, each, answer, withdrawn, rows), withdrawn
                    )
                    if shown is not None:
                        yield shown
                if failed is not None:
                    raise failed
    for sentence in held:
        yield sentence


__all__ = [
    "Content",
    "OptionAxis",
    "Rows",
    "WithdrawnReader",
    "Withheld",
    "WithheldOptions",
    "log_failure",
    "off_the_loop",
    "states_figures",
    "withheld_observations",
    "withhold",
    "withhold_options",
    "withhold_part",
    "withholding",
]
