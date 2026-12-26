"""A conversion that omits rows settles the window's opt-in again (`facets.plan_answer`), and
every door takes the settled request back, so the identity states the opt-in of the answer
it serves: a fresh request (`phase_answer._install_filtered_answer`), a resubmit
(`promote_ground._convert_narrowed_answer`) and each candidate
(`candidate_grounding._prepare_candidate_context`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.models.request import ResubmitIdentityPayload
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
from dfo_apis.search.retrieval.units.conversion import ConversionPeriod
from search.engine.region import candidate_grounding, phase_answer, promote_ground
from search.engine.region.candidate_grounding import _CandidateConversion
from search.engine.region.candidates import _Candidate
from search.engine.region.convertibility import UnitCoverage
from search.engine.region.facets import FilteredAnswer
from search.engine.region.promote_state import _PromoteState
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.test_currency_unmapped_omitted_gate import fresh_state

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_HELD = frozenset({"partial"})
_OPTED_IN = DateRequest(
    window=TimeWindow(start_year=2020, end_year=2025, include=["partial"]),
    latest=False,
    reads_held=_HELD,
)
# The converted answer's plan holds no partial run, so its window settles none.
_SETTLED = DateRequest(
    window=TimeWindow(start_year=2020, end_year=2025), latest=False, reads_held=_HELD
)


def _mat() -> Materialised:
    return Materialised(sv_dcids=["sv"], has_data=True, coverage=CoverageBare(has_data=True))


def _answer(date_request: DateRequest, plan: ReadPlan | None = None) -> FilteredAnswer:
    return FilteredAnswer(CoverageBare(has_data=True), None, plan, date_request)


def _promoted() -> _PromoteState:
    return _PromoteState(
        identity_version="spec1",
        inp=cast(ResubmitIdentityPayload, None),
        graph=cast(Any, None),
        sdmx=cast(Any, None),
        deadline=None,
        include_option_coverage=False,
        stream_slot_options=False,
        include_observations=False,
        stream_observations=False,
        materialise_graph=cast(Any, object()),
        materialise_sdmx=cast(Any, object()),
        coverage=empty_coverage_snapshot(),
    )


def test_a_fresh_request_states_the_converted_answers_request() -> None:
    state = fresh_state()
    state.date_request = _OPTED_IN

    phase_answer._install_filtered_answer(state, _mat(), _answer(_SETTLED))

    assert state.date_request == _SETTLED


def test_a_resubmit_states_the_converted_answers_request(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _promoted()
    state.date_request = _OPTED_IN
    state.narrowed_coverage = CoverageBare(has_data=True)
    state.narrowed_plan = cast(ReadPlan, object())
    converted = _answer(_SETTLED, plan=cast(ReadPlan, object()))
    monkeypatch.setattr(
        promote_ground, "convertible_answer", lambda *_a, **_k: (converted, UnitCoverage())
    )

    promote_ground._convert_narrowed_answer(state, _mat())

    assert state.date_request == _SETTLED
    assert state.narrowed_plan is converted.plan


@pytest.mark.parametrize(
    ("stored", "narrowed"),
    [
        ({}, True),
        ({"minted_as": object()}, False),
        ({"composite": SimpleNamespace(identity_version=2)}, False),
        ({"composite": SimpleNamespace(identity_version="spec1")}, True),
        ({"composite": SimpleNamespace(identity_version="spec1"), "stored": True}, False),
    ],
    ids=[
        "question",
        "stored",
        "stored-composite",
        "posted-spec1-composite",
        "stored-spec1-composite",
    ],
)
def test_a_rate_gap_narrows_the_answer_unless_a_stored_definition_names_its_years(
    monkeypatch: pytest.MonkeyPatch, stored: dict[str, Any], narrowed: bool
) -> None:
    """The id of a stored definition names every year of its window, so its description is
    refused at the conversion, as its build is, and never becomes another dataset's. A
    composite is minted as itself. A posted one of version 1 narrows, as `/api` answers it."""
    state = _promoted()
    state.inp = cast(
        ResubmitIdentityPayload,
        SimpleNamespace(**{"minted_as": None, "composite": None, "stored": False} | stored),
    )
    monkeypatch.setattr(promote_ground, "_converted_by", lambda _state: object())
    monkeypatch.setattr(promote_ground, "current_conversion_catalogue", lambda: None)
    monkeypatch.setattr(promote_ground, "survivor_declared_roles", lambda _mat: ())
    period = ConversionPeriod(served=(2020, 2024), years=(2020, 2023), limited_by="deflators")
    monkeypatch.setattr(promote_ground, "unit_request_period", lambda *_a, **_k: period)
    monkeypatch.setattr(promote_ground, "deflator_omission_departure", lambda *_a, **_k: None)
    answer = _mat()
    monkeypatch.setattr(promote_ground, "_narrowed_to_period", lambda *_a: answer)
    mat = _mat()

    assert (promote_ground._over_conversion_period(state, mat) is answer) is narrowed


@pytest.mark.parametrize(
    ("limited_by", "composite_years", "preview_years", "narrowed"),
    [
        pytest.param("deflators", [2018, 2020], None, True, id="composite-inside"),
        pytest.param("deflators", [2018, 2024], None, False, id="composite-after"),
        pytest.param("deflators", [2015, 2020], None, False, id="composite-before"),
        pytest.param("exchange_rates", [2015, 2020], None, False, id="composite-before-unrated"),
        pytest.param("exchange_rates", [2018, 2024], None, False, id="composite-after-unrated"),
        pytest.param("deflators", None, {2018, 2020}, True, id="component-inside"),
        pytest.param("deflators", None, {2018, 2024}, False, id="component-after"),
        pytest.param("exchange_rates", None, {2018, 2024}, True, id="component-unrated"),
    ],
)
def test_an_answer_narrows_only_to_a_period_holding_every_year_its_composite_serves(
    monkeypatch, limited_by, composite_years, preview_years, narrowed
):
    """The composite's identity keeps the posted window, so each year it serves must lie in the
    period. A missing deflator leaves out single rows, so it cuts no previewed year of a
    component either."""
    state = _promoted()
    if composite_years is not None:
        state.composite = cast(Any, SimpleNamespace(years=composite_years))
    state.preview_years = frozenset(preview_years) if preview_years is not None else None
    period = ConversionPeriod(served=(2015, 2024), years=(2017, 2021), limited_by=limited_by)

    assert promote_ground._outlived_by_composite(state, period) is not narrowed


def test_each_candidate_states_its_converted_answers_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = fresh_state()
    state.date_request = _OPTED_IN
    state.bound_unit_outcome = cast(Any, object())
    monkeypatch.setattr(
        candidate_grounding,
        "_candidate_conversions",
        lambda _state, candidates, *_rest: [
            _CandidateConversion(_answer(_SETTLED), UnitCoverage(), None) for _ in candidates
        ],
    )
    monkeypatch.setattr(candidate_grounding, "fetch_scope_members", lambda *_a, **_k: ({}, {}))
    monkeypatch.setattr(
        candidate_grounding, "_candidate_observation_entities", lambda _cand: ({}, None)
    )
    candidate = _Candidate(
        cast(Any, None), [], _mat(), cast(Any, None), None, _OPTED_IN, reading=None
    )

    prep = candidate_grounding._prepare_candidate_context(state, [candidate])

    assert [cand.date_request for cand in prep.candidates] == [_SETTLED]
