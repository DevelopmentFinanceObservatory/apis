"""A part's provider reading elected before its read (`reading.elect_reading`) states the scope
decided over the identity the answer phase mints after it.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import logging
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.families.identity_edit import TableRead
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.request import (
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    Resolution,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
)
from dfo_apis.search.retrieval.units.conversion import ConversionPeriod
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.state import ScopeState
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_data_tools.indexes.code_index.model.composites import destination_population
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_INCLUSIVE
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views import members
from search.engine.region import (
    definition_read,
    phase_answer,
    phase_place_materialise,
    pipeline,
    reading,
    scope_decision,
)
from search.engine.region.place_context import empty_place_context
from search.engine.region.reading import ElectionFacts, ReadingDecision, elect_reading
from search.engine.region.scope_decision import (
    READ_WINDOW_NOT_COVERED,
    ProviderChoice,
    ScopeDecision,
    build_part_scope,
)
from tests.apis.search.support._builders import slow_related_reads
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.test_aid_dataset_bind_e2e import ScriptedLLM
from tests.apis.search.test_dac2a_destination_populations import (
    AGENCY,
    BILATERAL,
    COMPOSITE_AHEAD,
    COMPOSITE_BEHIND,
    DAC2A,
    DEVELOPING,
    ETH,
    FRA,
    FRANCE,
    HELD,
    SCENARIOS,
    TOTAL_YEARS,
    base_identity,
    definite_part,
    ended_state,
    fake_sdmx,
    fresh_request,
    graph_with_parties,
    patched_coverage,
    ragged,
    trailing,
    withheld_readings,
    years_short,
)
from tests.apis.search.test_whole_total_bind_e2e import VARIABLE

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
)


@pytest.fixture
def _coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    patched_coverage(monkeypatch, HELD)


@dataclasses.dataclass(frozen=True)
class _Decided:
    spec_id: str
    identity: BaseIdentity
    facts: ScopeFacts
    decision: ScopeDecision


def _elect_and_decide(
    request: ResolveRequest, sdmx: FakeSdmxClient, monkeypatch: pytest.MonkeyPatch
) -> tuple[list[ReadingDecision | None], list[_Decided]]:
    elected: list[ReadingDecision | None] = []
    decided: list[_Decided] = []
    task, checked = phase_place_materialise._materialise_task, reading._checked

    def electing_task(state: Any) -> Any:
        unsettled = state.unsettled_place
        assert unsettled is None or unsettled.decided, "the fixture settles its place first"
        elected.append(
            elect_reading(
                state.shape_draft,
                list(state.bindings),
                state.place,
                date_request=state.date_request,
                selection=copy.deepcopy(state.scope_selection),
                facts=ElectionFacts(
                    identity_version="spec1",
                    coverage=state.coverage,
                    operations=state.operations,
                    excluded=state.excluded_sources,
                ),
            )
        )
        return task(state)

    def recording_check(
        applied: ScopeDecision,
        identity: BaseIdentity,
        elected: ReadingDecision,
        *,
        selection: ScopeState,
        facts: ScopeFacts,
    ) -> ScopeDecision:
        spec_id = applied.spec_id
        decision = scope_decision.decide_scope(
            spec_id, identity, selection=copy.deepcopy(selection), facts=facts
        )
        decided.append(_Decided(spec_id, identity, facts, decision))
        return checked(applied, identity, elected, selection=selection, facts=facts)

    monkeypatch.setattr(phase_place_materialise, "_materialise_task", electing_task)
    monkeypatch.setattr(reading, "_checked", recording_check)
    offline_resolve(request, graph=graph_with_parties(), llm=ScriptedLLM(VARIABLE), sdmx=sdmx)
    return elected, decided


def _stated(decision: ScopeDecision) -> dict[str, Any]:
    return {
        "scope": None if decision.scope is None else decision.scope.model_dump(mode="json"),
        "composite": decision.composite,
        "warnings": [warning.model_dump(mode="json") for warning in decision.warnings],
    }


def _assert_elected_scope_is_decided(
    elected: list[ReadingDecision | None], decided: list[_Decided]
) -> ReadingDecision:
    (reading,) = elected
    (answer,) = decided
    assert reading is not None
    applied = build_part_scope(
        answer.identity, reading.choice, spec_id=answer.spec_id, facts=answer.facts
    )
    assert _stated(applied) == _stated(answer.decision)
    return reading


def _composite(decision: ScopeDecision) -> str | None:
    if not decision.composite:
        return None
    assert decision.scope is not None
    pin = (decision.scope.compiled.identity.facets or {}).get("provenance")
    return pin.ref if isinstance(pin, IdentityBindingValue) else None


_TO_AGENCY = lambda: fresh_request(  # noqa: E731
    [FRANCE, ("to", "European Commission")],
    message="official development assistance from France to the European Commission",
    open_role=None,
)


@pytest.mark.parametrize(
    ("request_of", "source", "population"),
    [
        pytest.param(SCENARIOS["H1"], BILATERAL, True, id="H1"),
        pytest.param(SCENARIOS["H2"], DAC2A_INCLUSIVE, True, id="H2"),
        pytest.param(SCENARIOS["H5"], None, False, id="H5"),
        pytest.param(SCENARIOS["H6"], BILATERAL, True, id="H6"),
        pytest.param(_TO_AGENCY, None, False, id="agency"),
    ],
)
def test_the_reading_elected_before_the_read_states_the_scope_decided_after_it(
    request_of: Any, source: str | None, population: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    elected, decided = _elect_and_decide(request_of(), fake_sdmx(), monkeypatch)

    reading = _assert_elected_scope_is_decided(elected, decided)
    (answer,) = decided
    assert _composite(answer.decision) == source
    assert (reading.table is not None) == (source is not None)
    assert bool(reading.table and reading.table.populations) == population
    if request_of is _TO_AGENCY:
        assert answer.identity.entities.get("destination") == [AGENCY]


@pytest.mark.parametrize(
    ("years", "source"),
    [
        pytest.param(COMPOSITE_BEHIND, None, id="composite-behind"),
        pytest.param(COMPOSITE_AHEAD, BILATERAL, id="composite-ahead"),
    ],
)
def test_a_reading_elected_over_the_read_window_states_the_settled_range_s_scope(
    years: dict[tuple[str, str, str], tuple[int, ...]],
    source: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdmx = ragged(monkeypatch, years)

    elected, decided = _elect_and_decide(trailing("H1"), sdmx, monkeypatch)

    _assert_elected_scope_is_decided(elected, decided)
    (answer,) = decided
    settled = answer.identity.requested_window
    assert settled.kind == "range"
    assert (settled.start_year, settled.end_year) == (2017, 2021)
    assert _composite(answer.decision) == source


def _pin(part: DefinitePart) -> str | None:
    pin = (part.spec.definition.identity.facets or {}).get("provenance")
    return pin.ref if isinstance(pin, IdentityBindingValue) else None


def _faults(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.ERROR and record.name == reading.__name__
    ]


_WINDOW_GAP = {
    key: TOTAL_YEARS if key[2] == ETH else (TOTAL_YEARS[0] - 1, *TOTAL_YEARS) for key in HELD
}


def _unwithheld(monkeypatch: pytest.MonkeyPatch) -> None:
    """Withholding nothing diverges the pre-read identity from the minted one
    (`reading._pre_read_identity`).
    """
    elect = reading.elect_reading

    def unwithheld(*args: Any, **kwargs: Any) -> ReadingDecision | None:
        elected = elect(*args, **kwargs)
        if elected is None:
            return None
        return dataclasses.replace(
            elected, choice=dataclasses.replace(elected.choice, withheld=None)
        )

    monkeypatch.setattr(reading, "elect_reading", unwithheld)


def _degraded(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[str]:
    noted: list[str] = []
    monkeypatch.setattr(module, "note_degraded_read", noted.append)
    return noted


@pytest.mark.parametrize(
    ("scenario", "withheld", "stated", "faulted"),
    [
        pytest.param(
            "H6", True, [{"why": READ_WINDOW_NOT_COVERED}], False, id="option-not-covered"
        ),
        pytest.param("H6", False, [], True, id="withheld-nothing"),
        pytest.param("H1", True, [], False, id="provider-axis"),
    ],
)
def test_a_reading_the_read_window_withholds_and_the_settled_range_allows_says_so(
    scenario: str,
    withheld: bool,
    stated: list[dict[str, str]],
    faulted: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sdmx = ragged(monkeypatch, _WINDOW_GAP)
    if not withheld:
        _unwithheld(monkeypatch)
    degraded = _degraded(monkeypatch, reading)

    with caplog.at_level(logging.WARNING, logger=reading.__name__):
        part = definite_part(
            offline_resolve(
                trailing(scenario),
                graph=graph_with_parties(),
                llm=ScriptedLLM(VARIABLE),
                sdmx=sdmx,
            )
        )

    window = part.spec.definition.identity.requested_window
    assert (window.kind, window.start_year, window.end_year) == ("range", 2017, 2021)
    assert _pin(part) is None
    assert [params for _spec_id, params in withheld_readings(part)] == stated
    assert bool(_faults(caplog)) is faulted
    assert degraded == (["reading election"] if faulted else [])


@pytest.mark.parametrize(
    "step",
    [
        pytest.param("_elected_dataset", id="electing-the-dataset"),
        pytest.param("_pre_read_identity", id="building-the-document"),
    ],
)
def test_an_election_that_raises_building_its_document_reads_total_oda_saying_so(
    step: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def raising(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("index fault")

    monkeypatch.setattr(reading, step, raising)
    degraded = _degraded(monkeypatch, scope_decision)

    with caplog.at_level(logging.ERROR, logger=scope_decision.logger.name):
        part = definite_part(
            offline_resolve(
                SCENARIOS["H1"](),
                graph=graph_with_parties(),
                llm=ScriptedLLM(VARIABLE),
                sdmx=fake_sdmx(),
            )
        )

    assert _pin(part) is None
    assert [params for _spec_id, params in withheld_readings(part)] == [{"why": "scope_undecided"}]
    assert any(
        record.exc_info is not None and record.exc_info[0] is RuntimeError
        for record in caplog.records
    )
    assert "scope decision" in degraded


def test_a_composite_elected_without_its_read_within_reads_as_the_table(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """`ReadingDecision.table` None means the whole table was read, so the answer must never be
    minted as the composite.
    """
    elect = reading.elect_reading

    def unread(*args: Any, **kwargs: Any) -> ReadingDecision | None:
        elected = elect(*args, **kwargs)
        assert elected is not None and elected.table is not None
        return dataclasses.replace(elected, table=None, totals={})

    monkeypatch.setattr(reading, "elect_reading", unread)
    degraded = _degraded(monkeypatch, reading)

    with caplog.at_level(logging.ERROR, logger=reading.__name__):
        part = definite_part(
            offline_resolve(
                SCENARIOS["H1"](),
                graph=graph_with_parties(),
                llm=ScriptedLLM(VARIABLE),
                sdmx=fake_sdmx(),
            )
        )

    assert _pin(part) is None
    assert part.spec.resolved.scope_choices is None
    assert [params for _spec_id, params in withheld_readings(part)] == [{"why": "scope_undecided"}]
    assert _faults(caplog)
    assert degraded == ["reading election"]


def _decided_as_the_table(monkeypatch: pytest.MonkeyPatch, *, spec_id: str | None) -> None:
    decide = phase_answer._decide_answer_scope

    def as_table(*args: Any) -> Any:
        scope = decide(*args)
        assert scope.decision is not None
        decision = dataclasses.replace(
            scope.decision,
            spec_id=scope.answer.spec_id if spec_id is None else spec_id,
            composite=False,
            scope=None,
        )
        return dataclasses.replace(scope, decision=decision, minted=None)

    monkeypatch.setattr(phase_answer, "_decide_answer_scope", as_table)


@pytest.mark.parametrize(
    ("within", "decided_for"),
    [
        pytest.param(True, "other", id="read-within"),
        pytest.param(True, None, id="read-within-as-table"),
        pytest.param(False, "other", id="table-read"),
    ],
)
def test_a_finished_answer_decided_again_chooses_no_composite(
    within: bool,
    decided_for: str | None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    if not within:
        monkeypatch.setattr(reading, "elect_reading", lambda *args, **kwargs: None)
    _decided_as_the_table(monkeypatch, spec_id=decided_for)
    degraded = _degraded(monkeypatch, scope_decision)
    decided_again: list[str] = []
    decide_spec_scope = scope_decision.decide_spec_scope

    def deciding(spec: Any, **kwargs: Any) -> Any:
        decided_again.append(spec.spec_id)
        return decide_spec_scope(spec, **kwargs)

    monkeypatch.setattr(scope_decision, "decide_spec_scope", deciding)
    related, release = slow_related_reads(monkeypatch)
    awaited: list[Any] = []
    with_related = phase_answer.with_related

    async def awaiting(spec: Any, read: Any) -> Any:
        awaited.append(read)
        release.set()
        return await with_related(spec, read)

    monkeypatch.setattr(phase_answer, "with_related", awaiting)

    with caplog.at_level(logging.ERROR, logger=scope_decision.logger.name):
        response = offline_resolve(
            SCENARIOS["H1"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    if within:
        assert isinstance(part, NoDataPart), part
        assert part.no_data.reason == "facet_not_available"
    else:
        assert isinstance(part, DefinitePart), part
        assert _pin(part) is None
        assert part.spec.resolved.scope_choices is None
        assert [params for _spec_id, params in withheld_readings(part)] == [
            {"why": "scope_undecided"}
        ]
    assert decided_again == ([] if within else [part.spec.spec_id])
    *replaced, read = related
    assert all(earlier.task.cancelled() for earlier in replaced)
    assert awaited == ([] if within else [read])
    assert read.task.cancelled() is within
    logged = [r.levelno for r in caplog.records if r.name == scope_decision.logger.name]
    assert logged == [logging.ERROR]
    assert degraded == ["scope decision"]


def test_a_finished_answer_that_fails_closed_raises_and_judges_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Grounding departs and the composite mint rewords warnings before the check, so a refusal
    there must roll them back (`ResolveState.mark_answer`).
    """

    async def refused(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(phase_answer, "finished_scope", refused)
    held: dict[str, tuple[Any, ...]] = {}

    def holding(state: Any) -> tuple[Any, ...]:
        return (tuple(state.warnings), dict(state.departure_facts), state.judgement)

    ground = phase_answer._ground_elected_answer

    async def grounding(state: Any) -> Any:
        held["grounding"] = holding(state)
        return await ground(state)

    monkeypatch.setattr(phase_answer, "_ground_elected_answer", grounding)
    assemble = phase_answer._assemble_definite_answer

    async def assembling(state: Any, *args: Any) -> Any:
        held["assembly"] = holding(state)
        return await assemble(state, *args)

    monkeypatch.setattr(phase_answer, "_assemble_definite_answer", assembling)
    closed: list[Any] = []
    close = phase_answer.failed_closed

    def closing(state: Any, *args: Any, **kwargs: Any) -> Any:
        held["check"] = holding(state)
        result = close(state, *args, **kwargs)
        closed.append((result, state.judgement))
        return result

    monkeypatch.setattr(phase_answer, "failed_closed", closing)

    offline_resolve(
        trailing("H1"), graph=graph_with_parties(), llm=ScriptedLLM(VARIABLE), sdmx=fake_sdmx()
    )

    ((result, judgement),) = closed
    warnings, facts, before = held["grounding"]
    assert (result.status, result.no_data_reason) == ("no_data", "facet_not_available")
    assert [w.code for w in held["assembly"][0]] == [
        *(w.code for w in warnings),
        "date_coverage_partial",
    ]
    checked, _facts, judged = held["check"]
    assert [w for w in checked if w.code == "role_scope_defaulted"] != [
        w for w in warnings if w.code == "role_scope_defaulted"
    ]
    assert judged is not None
    assert result.warnings == warnings
    assert result.departure_facts == facts
    assert judgement is before


def test_a_finished_answer_is_judged_by_the_reading_its_own_rows_were_read_under(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On the candidates path the reading is the survivor's, not the elected shape's."""
    captured: list[tuple[Any, Any]] = []
    composite_preview = pipeline._with_composite_preview

    async def capture(result: Any, state: Any) -> Any:
        captured.append((result, state))
        return await composite_preview(result, state)

    monkeypatch.setattr(pipeline, "_with_composite_preview", capture)
    readings: list[Any] = []
    finished = phase_answer.finished_scope

    async def judged(*args: Any, reading: Any, **kwargs: Any) -> Any:
        readings.append(reading)
        return await finished(*args, reading=reading, **kwargs)

    monkeypatch.setattr(phase_answer, "finished_scope", judged)
    offline_resolve(
        SCENARIOS["H1"](), graph=graph_with_parties(), llm=ScriptedLLM(VARIABLE), sdmx=fake_sdmx()
    )
    monkeypatch.setattr(phase_answer, "finished_scope", finished)
    ((result, state),) = captured
    (answer_reading,) = readings
    assert answer_reading is not None and answer_reading.table is not None
    state.reading = None
    degraded = _degraded(monkeypatch, scope_decision)

    decision = asyncio.run(
        phase_answer.finished_scope(
            state, result.spec, decision=None, minted=None, reading=answer_reading
        )
    )

    assert decision is None
    assert degraded == ["scope decision"]


def test_a_definite_answer_carries_the_scope_decision_it_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[Any] = []
    scope_choices = pipeline._with_scope_choices

    def capture(result: Any) -> Any:
        captured.append(result)
        return scope_choices(result)

    monkeypatch.setattr(pipeline, "_with_scope_choices", capture)
    response = offline_resolve(
        SCENARIOS["H1"](), graph=graph_with_parties(), llm=ScriptedLLM(VARIABLE), sdmx=fake_sdmx()
    )

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    (result,) = captured
    decision = result.scope_decision
    assert decision is not None and decision.composite
    assert decision.spec_id == part.spec.spec_id
    assert part.spec.resolved.scope_choices == decision.scope
    with pytest.raises(TypeError):
        scope_choices(dataclasses.replace(result, scope_decision=None))


def _narrowed(start: int, end: int) -> Any:
    def over_period(
        state: Any, mat_result: Any, filtered: Any, admission: Any, *, settled: Any
    ) -> Any:
        period = ConversionPeriod(
            served=(TOTAL_YEARS[0], TOTAL_YEARS[-1]),
            years=(start, end),
            limited_by="exchange_rates",
        )
        mat_result, filtered, _shown = phase_answer._narrowed_to_period(
            state, mat_result, admission, period, requested=None
        )
        return mat_result, filtered

    return over_period


@pytest.mark.parametrize(
    ("years", "source", "withheld"),
    [
        pytest.param(dict.fromkeys(HELD, TOTAL_YEARS), BILATERAL, [], id="composite-every-year"),
        pytest.param(
            COMPOSITE_BEHIND,
            None,
            [{"why": READ_WINDOW_NOT_COVERED}],
            id="composite-behind",
        ),
    ],
)
def test_a_latest_request_narrowed_to_a_range_keeps_the_reading_it_read(
    years: dict[tuple[str, str, str], tuple[int, ...]],
    source: str | None,
    withheld: list[dict[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sdmx = ragged(monkeypatch, years)
    monkeypatch.setattr(phase_answer, "_over_conversion_period", _narrowed(2018, 2020))
    (parsed,) = SCENARIOS["H6"]().input.parts
    request = SCENARIOS["H6"]().model_copy(deep=True)
    request.input.parts[0] = parsed.model_copy(update={"time_text": "latest"})

    with caplog.at_level(logging.WARNING, logger=reading.__name__):
        part = definite_part(
            offline_resolve(
                request, graph=graph_with_parties(), llm=ScriptedLLM(VARIABLE), sdmx=sdmx
            )
        )

    window = part.spec.definition.identity.requested_window
    assert (window.kind, window.start_year, window.end_year) == ("range", 2018, 2020)
    assert _pin(part) == source
    assert [params for _spec_id, params in withheld_readings(part)] == withheld
    assert _faults(caplog) == []


def test_a_place_set_settling_on_its_members_reads_with_their_election(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    population = destination_population(get_index(), DAC2A)
    document = base_identity(DAC2A).model_dump(mode="json", exclude_none=True)
    document.pop("facets")
    document.pop("open_roles")
    document["entities"] = {**document["entities"], "destination": [population.total]}
    table = TableRead(
        identity=BaseIdentity.model_validate(document), populations={"destination": population}
    )
    choice = ProviderChoice(
        states_scope=True,
        bilateral=BILATERAL,
        withheld=None,
        selection=ScopeState(),
        provider=None,
    )
    node, members = empty_place_context(), empty_place_context()
    elected = {id(node): None, id(members): ReadingDecision(choice=choice, table=table)}
    read_within: list[Any] = []

    def settle(_place: Any, read: Any) -> Any:
        read(node, None)
        return members, read(members, None)

    def materialise(*_args: Any, within: Any, **_kwargs: Any) -> Any:
        read_within.append(within)
        return within

    monkeypatch.setattr(phase_place_materialise, "settle_sets", settle)
    monkeypatch.setattr(reading, "elect_reading", lambda *a, **k: elected[id(a[2])])
    monkeypatch.setattr(phase_place_materialise, "run_materialise", materialise)
    shape = ShapeDraft(
        shape_id="shape",
        label="shape",
        pop_type_dcid="",
        meas_prop_dcid="",
        stat_type_dcid="",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
    )
    state = SimpleNamespace(
        identity_version="spec1",
        shape_draft=shape,
        bindings=(),
        default_presence=None,
        unsettled_place=None,
        place=node,
        graph=None,
        sdmx=None,
        date_request=None,
        deadline=None,
        coverage=None,
        include_observations=False,
        scope_selection=ScopeState(),
        operations=(),
        excluded_sources=frozenset(),
        unit_request=None,
        unit_facet_filter=None,
        code_unit=None,
    )

    async def read() -> Any:
        return await phase_place_materialise._materialise_task(state)

    settled = asyncio.run(read())

    assert settled.place is members
    assert settled.reading is elected[id(members)]
    assert read_within == [None, {"destination": frozenset(population.members)}]
    assert settled.outcome == read_within[-1]


@pytest.mark.parametrize(
    ("elections", "identities"),
    [
        pytest.param(1, 1, id="read-once"),
        pytest.param(2, 1, id="read-twice"),
        pytest.param(2, 2, id="read-twice-under-two-identities"),
    ],
)
def test_a_composite_that_refuses_its_table_read_answers_facet_not_available(
    elections: int,
    identities: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def refusing(*_args: object, **_kwargs: object) -> object:
        raise EngineInputError("refused", code="requested_option_unavailable", status=422)

    monkeypatch.setattr(reading, "composite_table_identity", refusing)
    if identities > 1:
        minted = iter(range(elections))
        monkeypatch.setattr(reading, "identity_spec_id", lambda _identity: f"spec_{next(minted)}")
    elect = reading.elect_reading

    def electing(*args: Any, **kwargs: Any) -> Any:
        for _ in range(elections - 1):
            elect(*args, **kwargs)
        return elect(*args, **kwargs)

    monkeypatch.setattr(reading, "elect_reading", electing)
    degraded = _degraded(monkeypatch, reading)

    with caplog.at_level(logging.ERROR, logger=reading.__name__):
        response = offline_resolve(
            SCENARIOS["H1"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "facet_not_available"
    assert [r.levelno for r in caplog.records if r.name == reading.__name__] == [logging.ERROR]
    assert degraded == ["reading election"]


@pytest.mark.parametrize(
    ("code", "raises"),
    [
        pytest.param("request_invalid", False, id="reversed-window"),
        pytest.param("requested_option_unavailable", True, id="other-refusal"),
    ],
)
def test_a_reversed_window_elects_no_reading(
    code: str, raises: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refusing(*_args: object, **_kwargs: object) -> object:
        raise EngineInputError("refused", code=code)

    monkeypatch.setattr(reading, "elect_reading", refusing)

    def elect() -> ReadingDecision | None:
        return reading.elect_at_read(
            cast(Any, None),
            (),
            empty_place_context(),
            date_request=None,
            selection=ScopeState(),
            facts=ElectionFacts(
                identity_version="spec1",
                coverage=cast(Any, None),
                operations=(),
                excluded=frozenset(),
            ),
        )

    if raises:
        with pytest.raises(EngineInputError):
            elect()
    else:
        assert elect() is None


_AID_TYPE_206 = SlotBindingDraft(
    axis="what", property_dcid="dac2aAidType", kind="value", value_dcids=["DAC2aAidType206"]
)


def test_a_composite_that_cannot_be_minted_answers_no_data_not_the_table(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def raising(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("mint failed")

    monkeypatch.setattr(definition_read, "composite_mint", raising)

    with caplog.at_level(logging.ERROR, logger=reading.__name__):
        response = offline_resolve(
            SCENARIOS["H1"](),
            graph=graph_with_parties(),
            llm=ScriptedLLM(VARIABLE),
            sdmx=fake_sdmx(),
        )

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "facet_not_available"
    assert _faults(caplog)


def test_a_carve_out_flagging_a_reading_that_reads_total_oda_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    years_short(monkeypatch)
    carve_outs = phase_answer._assemble_carve_outs

    async def unavailable(state: Any, mat_result: Any, *args: Any, **kwargs: Any) -> Any:
        unheld = dataclasses.replace(mat_result, available_at_place=False)
        return await carve_outs(state, unheld, *args, **kwargs)

    async def no_suggestion(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(phase_answer, "_assemble_carve_outs", unavailable)
    monkeypatch.setattr(phase_answer, "_nearest_real_for", no_suggestion)

    response = offline_resolve(
        SCENARIOS["H6"](), graph=graph_with_parties(), llm=ScriptedLLM(VARIABLE), sdmx=fake_sdmx()
    )

    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "no_observations"
    flagged = part.no_data.flagged_match
    assert flagged is not None and not isinstance(flagged, list)
    withheld = [
        (w.spec_id, w.params) for w in part.warnings if w.code == "bilateral_reading_unavailable"
    ]
    assert withheld == [(flagged.spec_id, {"why": "option_not_covered"})]


def test_a_part_whose_dataset_fixes_the_aid_type_elects_the_bilateral_composite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`provider.counted_source` reads the invariant aid type 206 before the read, as
    `canonical_identity` binds it after.
    """
    state = ended_state(monkeypatch, "H1")
    elected_invariants = members.elected_invariants

    def fixing_206(index: Any, query: Any) -> dict[str, str]:
        if query.source == DAC2A:
            return {"dac2aAidType": _AID_TYPE_206.value_dcids[0]}
        return elected_invariants(index, query)

    monkeypatch.setattr(members, "elected_invariants", fixing_206)
    bindings = [
        binding.model_copy(update={"kind": "unbound", "value_dcids": []})
        if binding.property_dcid == "dac2aAidType"
        else binding
        for binding in state.bindings
    ]
    assert not any(b.property_dcid == "dac2aAidType" and b.value_dcids for b in bindings)

    elected = elect_reading(
        dataclasses.replace(state.shape_draft, named_dataset=DAC2A),
        bindings,
        state.place,
        date_request=state.date_request,
        selection=ScopeState(),
        facts=ElectionFacts(
            identity_version="spec1",
            coverage=state.coverage,
            operations=state.operations,
            excluded=state.excluded_sources,
        ),
    )

    assert elected is not None and elected.table is not None
    assert elected.choice.bilateral == BILATERAL


def test_the_elections_of_one_part_s_reads_share_one_set_of_scope_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = ended_state(monkeypatch, "H1")
    read: list[ScopeFacts] = []
    choose = reading.choose_provider

    def choosing(identity: Any, selection: Any, facts: ScopeFacts) -> Any:
        read.append(facts)
        return choose(identity, selection, facts)

    monkeypatch.setattr(reading, "choose_provider", choosing)
    facts = ElectionFacts(
        identity_version="spec1",
        coverage=state.coverage,
        operations=state.operations,
        excluded=state.excluded_sources,
    )
    node, members = state.place, dataclasses.replace(state.place)

    for bindings in (list(state.bindings), list(state.bindings)):
        reads = reading.ElectedReads(
            state.shape_draft,
            bindings,
            date_request=state.date_request,
            selection=ScopeState(),
            facts=facts,
            read=lambda *_args: "read",
        )
        assert [reads(place, None) for place in (node, members)] == ["read", "read"]
        assert reads.settled(members) is not None

    assert len(read) == 4
    assert all(facts is read[0] for facts in read)


@pytest.mark.parametrize(
    ("roles", "listed"),
    [
        pytest.param(
            [(FRA, "origin")],
            [(DEVELOPING, "destination"), (FRA, "origin")],
            id="resubmit-order",
        ),
        pytest.param(
            [(ETH, "observationAbout"), (FRA, "origin")],
            [(ETH, "observationAbout"), (DEVELOPING, "destination"), (FRA, "origin")],
            id="subject-first",
        ),
        pytest.param(
            [(FRA, "origin"), (ETH, "observationAbout")],
            [(DEVELOPING, "destination"), (FRA, "origin"), (ETH, "observationAbout")],
            id="subject-last",
        ),
        pytest.param(
            [(ETH, "observationAbout")],
            [(ETH, "observationAbout"), (DEVELOPING, "destination")],
            id="no-flow-role",
        ),
    ],
)
def test_the_roles_a_read_lists_keep_every_context_role_and_add_its_totals(
    roles: list[tuple[str, Any]], listed: list[tuple[str, str]]
) -> None:
    elected = ReadingDecision(
        choice=cast(Any, None),
        table=cast(Any, SimpleNamespace()),
        totals={"destination": (DEVELOPING,)},
    )

    assert reading.roles_read(roles, elected) == listed
