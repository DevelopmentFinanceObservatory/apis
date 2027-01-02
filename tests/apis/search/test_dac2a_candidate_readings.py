"""A fresh candidate set whose DAC2a readings settle on population composites reads each once and
mints its Spec as the composite, as a resubmit does. India has total ODA on both sides, so it is
offered as donor and as recipient.
"""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.request import (
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    NoDataPart,
    Resolution,
)
from dfo_apis.search.models.spec.scope import (
    Entry,
)
from dfo_apis.search.models.spec.spec import (
    NearestRealSpec,
    Relaxation,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import bound_conversion_catalogue
from dfo_apis.search.scope.axes.provider_options import Withheld
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, scoped_reads
from dfo_data_tools.indexes.code_index.model.composites import destination_population
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata
from search.engine.events import ResponseEvent
from search.engine.region import (
    candidate_collapse,
    candidate_grounding,
    definition_read,
    phase_place_materialise,
    pipeline,
    reading,
)
from search.engine.region.grounding import carrier_flag_warnings
from search.engine.region.result import (
    RegionResult,
)
from search.engine.region.scope_decision import _withheld_warning
from search.engine.region.state import ResolveState
from tests.apis.search.scope._axes import carried
from tests.apis.search.support._builders import raise_answer_warnings, slow_related_reads
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    patch_coverage,
)
from tests.apis.search.support._harness import offline_events, offline_resolve
from tests.apis.search.test_aid_dataset_bind_e2e import ScriptedLLM
from tests.apis.search.test_dac2a_destination_populations import (
    AGENCY,
    BILATERAL,
    NAMES,
    YEARS,
    base_identity,
    conversion_doubles,
    counted,
    definition_request,
    fake_sdmx,
    fresh_request,
    in_unit,
    offer_the_bilateral_composite,
    patched_coverage,
    resolve_resubmit,
    shared_fields,
    table_reads,
)
from tests.apis.search.test_dac2a_destination_populations import HELD as _FRANCE_HELD
from tests.apis.search.test_whole_total_bind_e2e import (
    ALL_RECIPIENTS,
    DAC2A,
    DAC2A_ATTRIBUTED,
    DAC2A_MEMBER,
    ETH,
    FRA,
    IND,
    OFFICIAL,
    VARIABLE,
    whole_total_graph,
)

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
)


_DEVELOPING = "DACDevelopingCountries"
# India's receipts from France and official donors, and its ODA to Ethiopia, an agency and the
# bilateral total.
_HELD = {
    (DAC2A_MEMBER, FRA, IND): 100,
    (DAC2A_MEMBER, OFFICIAL, IND): 300,
    (DAC2A_MEMBER, IND, ETH): 40,
    (DAC2A_MEMBER, IND, AGENCY): 20,
    (DAC2A_MEMBER, IND, _DEVELOPING): 45,
    (DAC2A_ATTRIBUTED, IND, ETH): 3,
}


_ROLE_NAMES = dict.fromkeys((DAC2A_MEMBER, DAC2A_ATTRIBUTED), NAMES)
_FACETS = {"dac2a": FacetMetadata(provenance_id=DAC2A, unit="USD")}


def _rows(held: dict[tuple[str, str, str], int]) -> list[tuple[str, str, str, str, list[int]]]:
    return [(sv, "dac2a", donor, recipient, list(YEARS)) for (sv, donor, recipient) in held]


def patch_india_coverage(
    monkeypatch: pytest.MonkeyPatch, held: dict[tuple[str, str, str], int] = _HELD
) -> None:
    patch_coverage(monkeypatch, _rows(held), role_names=_ROLE_NAMES, facet_metadata=_FACETS)


def read_the_answer_against(
    monkeypatch: pytest.MonkeyPatch, held: dict[tuple[str, str, str], int]
) -> None:
    """The answer's read sees `held` alone, as a table the snapshot disagrees with would."""
    snapshot = FakeCoverageService(
        build_coverage_index(_rows(held), role_names=_ROLE_NAMES, facet_metadata=_FACETS)
    ).snapshot()
    run = phase_place_materialise.run_materialise

    def reading_held(*args: Any, **kwargs: Any) -> Any:
        return run(*args, **{**kwargs, "coverage": snapshot})

    monkeypatch.setattr(phase_place_materialise, "run_materialise", reading_held)


@pytest.fixture
def _coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_india_coverage(monkeypatch)


def india_request(
    *,
    open_role: str | None = None,
    carried_entries: tuple[Entry, ...] = (),
    observations: bool = False,
) -> ResolveRequest:
    request = fresh_request(
        [(None, "India")], message="official development assistance in India", open_role=open_role
    )
    return request.model_copy(
        update={
            "input": request.input.model_copy(
                update={"carried_entries": list(carried_entries) or None}
            ),
            "response_options": ResolveOptions(include_observations=True) if observations else None,
        }
    )


def india_clients(held: dict[tuple[str, str, str], int] = _HELD) -> dict[str, Any]:
    graph = whole_total_graph(variable=VARIABLE, members=(DAC2A_MEMBER, DAC2A_ATTRIBUTED))
    population = destination_population(get_index(), DAC2A)
    for dcid in (*population.members, population.total, AGENCY, ALL_RECIPIENTS):
        graph._nodes.setdefault(dcid, {"label": dcid, "type": "Organization"})
    return {"graph": graph, "llm": ScriptedLLM(VARIABLE), "sdmx": fake_sdmx(held)}


def _india(request: ResolveRequest, held: dict[tuple[str, str, str], int] = _HELD) -> Any:
    response = offline_resolve(request, **india_clients(held))
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    return part


def _candidates(request: ResolveRequest | None = None) -> CandidatesPart:
    part = _india(india_request() if request is None else request)
    assert isinstance(part, CandidatesPart), part
    return part


def _source(identity: BaseIdentity) -> str | None:
    pin = (identity.facets or {}).get("provenance")
    return None if pin is None else pin.ref


def _own(part: Any, spec: Any) -> dict[str, Any]:
    return shared_fields(
        SimpleNamespace(
            spec=spec,
            warnings=[warning for warning in part.warnings if warning.spec_id == spec.spec_id],
            departures=[],
        )
    )


@pytest.mark.parametrize(
    ("entries", "source"),
    [
        pytest.param((), BILATERAL, id="no-entry"),
        # The conversation settled total ODA, contributions included, so each reading keeps it.
        pytest.param((carried("provider:contributions"),), None, id="carried-total"),
    ],
)
def test_each_dac2a_candidate_is_read_within_its_population_and_minted_as_its_composite(
    entries: tuple[Entry, ...], source: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[str] = []
    build = candidate_grounding.build_spec

    def recorded(**kwargs: Any) -> Any:
        spec = build(**kwargs)
        built.append(spec.spec_id)
        return spec

    monkeypatch.setattr(candidate_grounding, "build_spec", recorded)
    reads = table_reads(monkeypatch)

    part = _candidates(india_request(carried_entries=entries))

    assert counted(reads) == [("answer", False), ("candidate", False)]
    specs = part.candidates.specs
    assert [_source(spec.definition.identity) for spec in specs] == [source, source]
    assert all(spec.spec_id in built for spec in specs)
    for spec in specs:
        again = resolve_resubmit(spec.definition.identity, held=_HELD)
        assert _own(again, again.spec) == _own(part, spec)


@pytest.mark.parametrize(
    ("time_text", "unit_text", "window"),
    [
        pytest.param("2019-2021", "constant 2021 US dollars", (2019, 2021), id="range"),
        pytest.param("latest", "euros", (2021, 2021), id="latest"),
    ],
)
def test_each_candidate_converts_the_years_its_resubmit_does(
    time_text: str, unit_text: str, window: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """No donor has a deflator in 2020, and euros have no rate that year."""
    years = set(range(2015, 2025)) - {2020}
    patch_coverage(
        monkeypatch,
        _rows(_HELD),
        role_names=_ROLE_NAMES,
        facet_metadata={"dac2a": FacetMetadata(provenance_id=DAC2A, unit="CurrencyUSD")},
    )
    clients = {**india_clients(), "sdmx": fake_sdmx(_HELD, unit="CurrencyUSD")}
    catalogue, reading = conversion_doubles(
        clients["graph"],
        rate_years={"USD": years | {2020}, "EUR": years},
        deflator_years=dict.fromkeys((FRA, OFFICIAL, IND), years),
    )
    asked = in_unit(india_request(), unit_text)
    (part,) = asked.input.parts
    part.time_text = time_text

    def answered(request: ResolveRequest) -> Any:
        response = offline_resolve(request, **clients, **reading)
        assert isinstance(response, Resolution), response
        return response.parts[0]

    with bound_conversion_catalogue(catalogue):
        candidates = answered(asked)
        assert isinstance(candidates, CandidatesPart), candidates
        specs = candidates.candidates.specs
        again = [answered(definition_request(spec.definition.identity)) for spec in specs]

    assert len(specs) == 2
    for spec, posted in zip(specs, again, strict=True):
        shown = spec.resolved.download.window
        assert (shown.start_year, shown.end_year) == window
        assert spec.resolved.download == posted.spec.resolved.download
        assert spec.spec_id == posted.spec.spec_id


@pytest.mark.parametrize(
    ("entries", "within"),
    [
        pytest.param((), True, id="population-composite"),
        # The conversation settled total ODA, so the donor reading reads the plain table.
        pytest.param((carried("provider:contributions"),), False, id="plain-table"),
    ],
)
def test_a_set_whose_elected_reading_s_read_holds_no_row_answers_no_data(
    entries: tuple[Entry, ...], within: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """India's ODA goes to an agency alone, so the elected donor reading's read returns no row, and
    the recipient reading is not offered in its place, since a reading without data offers only
    rule 1's stand-ins and the riders. The coverage and the read are made to disagree. The
    nearest-real search's reads are not counted.
    """
    held = {key: value for key, value in _HELD.items() if key[1] != IND or key[2] == AGENCY}
    patch_india_coverage(monkeypatch, held)
    offer_the_bilateral_composite(monkeypatch)
    read_the_answer_against(
        monkeypatch, {key: value for key, value in held.items() if key[1] != IND}
    )
    reads = table_reads(monkeypatch)

    part = _india(india_request(open_role="recipient", carried_entries=entries), held)

    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "no_observations"
    readings = [read for read in counted(reads) if read[0] != "nearest-real"]
    assert readings == [("answer", within)]


def refuse_the_recipient_reading_s_mint(monkeypatch: pytest.MonkeyPatch) -> None:
    """The recipient reading is dropped (`ground_candidates`), leaving the donor reading."""
    mint = definition_read.composite_mint

    def refusing(identity: BaseIdentity, **kwargs: Any) -> Any:
        if identity.entities.get("destination") == [IND]:
            raise RuntimeError("mint failed")
        return mint(identity, **kwargs)

    monkeypatch.setattr(definition_read, "composite_mint", refusing)


def test_a_set_whose_elected_reading_cannot_be_minted_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The elected reading's rows have no label to stand under, so the part fails closed and the
    recipient reading does not answer in its place.
    """
    mint = definition_read.composite_mint

    def refusing(identity: BaseIdentity, **kwargs: Any) -> Any:
        if identity.entities.get("destination") != [IND]:
            raise RuntimeError("mint failed")
        return mint(identity, **kwargs)

    monkeypatch.setattr(definition_read, "composite_mint", refusing)
    closed: list[Any] = []
    close = candidate_collapse.failed_closed

    def closing(state: Any, mark: Any, *, candidate: Any = None, refusal: Any = None) -> Any:
        closed.append(candidate)
        return close(state, mark, candidate=candidate, refusal=refusal)

    monkeypatch.setattr(candidate_collapse, "failed_closed", closing)

    part = _india(india_request(open_role="recipient"))

    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "facet_not_available"
    (candidate,) = closed
    assert candidate.reading is not None and candidate.reading.table is not None


def test_a_set_left_with_one_composite_reading_answers_it_as_its_resubmit_does(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The recipient reading's composite cannot be minted, so the donor reading answers definite, as
    a resubmit of its composite does.
    """
    refuse_the_recipient_reading_s_mint(monkeypatch)
    reads = table_reads(monkeypatch)
    survivors: list[Any] = []
    finished = candidate_collapse.finished_scope

    async def judged(*args: Any, reading: Any, **kwargs: Any) -> Any:
        decision = await finished(*args, reading=reading, **kwargs)
        survivors.append((reading, decision))
        return decision

    monkeypatch.setattr(candidate_collapse, "finished_scope", judged)
    results: list[Any] = []
    assemble = candidate_collapse._assemble_definite

    async def assembled(*args: Any, **kwargs: Any) -> Any:
        result = await assemble(*args, **kwargs)
        results.append(result.scope_decision)
        return result

    monkeypatch.setattr(candidate_collapse, "_assemble_definite", assembled)

    with caplog.at_level(logging.ERROR, logger=reading.__name__):
        part = _india(india_request(open_role="recipient"))

    assert isinstance(part, DefinitePart), part
    # The finished answer is judged by the survivor's reading, read within the population.
    ((survivor, decision),) = survivors
    assert survivor is not None and survivor.table is not None
    assert results == [decision]
    assert decision is not None and decision.spec_id == part.spec.spec_id
    assert counted(reads) == [("answer", True), ("candidate", False)]
    assert [r.levelno for r in caplog.records if r.name == reading.__name__] == [logging.ERROR]
    assert _source(part.spec.definition.identity) == BILATERAL
    again = resolve_resubmit(part.spec.definition.identity, held=_HELD)
    assert again.spec.spec_id == part.spec.spec_id
    assert shared_fields(again) == shared_fields(part)
    choices = part.spec.resolved.scope_choices
    assert choices is not None
    assert choices.compiled.spec_id == part.spec.spec_id
    (component,) = choices.compiled.components or ()
    population = destination_population(get_index(), DAC2A)
    assert component.identity.entities["destination"] == list(population.members)


def test_a_reading_dropped_unminted_raises_no_warning_of_its_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refuse_the_recipient_reading_s_mint(monkeypatch)
    observed = candidate_grounding._candidate_observation_entities

    def warning_of(cand: Any) -> Any:
        entities, _warning = observed(cand)
        role = "recipient" if cand.place.roles.obs_destination_dcid == IND else "donor"
        return entities, Warning(code=f"observed_{role}", severity="info", message=role)

    monkeypatch.setattr(candidate_grounding, "_candidate_observation_entities", warning_of)
    flags = candidate_grounding._CarrierFlags(True, True, True)
    monkeypatch.setattr(
        candidate_grounding,
        "_carrier_flags",
        lambda _cand, *, elected: (
            candidate_grounding._CarrierFlags(False, False, False) if elected else flags
        ),
    )

    part = _india(india_request(open_role="recipient"))

    assert isinstance(part, DefinitePart), part
    codes = [warning.code for warning in part.warnings]
    assert "observed_donor" in codes
    assert "observed_recipient" not in codes
    flagged = carrier_flag_warnings(
        role_declaration_unverified=True, open_origin_defaulted=True, membership_unverified=True
    )
    stated = {(warning.code, str(warning.params)) for warning in part.warnings}
    assert stated.isdisjoint((warning.code, str(warning.params)) for warning in flagged)


def test_a_survivor_no_scope_states_fails_closed_launching_no_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A survivor read within the population but minted as the table is stated by no scope, so it
    fails closed before anything of it launches.
    """
    refuse_the_recipient_reading_s_mint(monkeypatch)
    decide = candidate_grounding.decide_read_scope

    def as_the_table(*args: Any, **kwargs: Any) -> Any:
        scoped = decide(*args, **kwargs)
        if scoped.decision is None:
            return scoped
        return dataclasses.replace(scoped, minted=None)

    monkeypatch.setattr(candidate_grounding, "decide_read_scope", as_the_table)
    launched: list[str] = []

    def recording(name: str, launch: Any) -> Any:
        def recorded(*args: Any, **kwargs: Any) -> Any:
            launched.append(name)
            return launch(*args, **kwargs)

        return recorded

    related, _release = slow_related_reads(monkeypatch)
    for name in (
        "start_answer_related_read",
        "note_denominator_unverified",
        "_unit_omitted_warning",
        "related_read_for",
        "_attach_candidate_slot_options",
        "CompositePreview",
    ):
        monkeypatch.setattr(
            candidate_collapse, name, recording(name, getattr(candidate_collapse, name))
        )
    monkeypatch.setattr(
        candidate_collapse.PreviewReader,
        "observations",
        recording("observations", candidate_collapse.PreviewReader.observations),
    )
    assembled: list[tuple[Any, RegionResult]] = []
    assemble = candidate_collapse._assemble_definite

    async def capture(
        state: Any, specs: list[Any], grounded: Any, rate_cache: Any, **kwargs: Any
    ) -> RegionResult:
        result = await assemble(state, specs, grounded, rate_cache, **kwargs)
        assembled.append((grounded[specs[0].spec_id].candidate, result))
        return result

    monkeypatch.setattr(candidate_collapse, "_assemble_definite", capture)
    decorated: list[tuple[str, str | None]] = []
    departures = pipeline.with_requirement_departures

    def decorating(result: RegionResult, *args: Any) -> RegionResult:
        decorated.append((result.status, result.no_data_reason))
        return departures(result, *args)

    monkeypatch.setattr(pipeline, "with_requirement_departures", decorating)

    events = offline_events(
        india_request(open_role="recipient", observations=True),
        **india_clients(),
    )

    (response,) = [event.response for event in events if isinstance(event, ResponseEvent)]
    assert isinstance(response, Resolution), response
    (part,) = response.parts
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "facet_not_available"
    ((survivor, result),) = assembled
    assert survivor.reading is not None and survivor.reading.table is not None
    assert result.refused_answer == (survivor.shape, tuple(survivor.bindings), survivor.uncovered)
    # Only the elected shape's related read started, before grounding, and it was cancelled.
    assert launched == ["start_answer_related_read"]
    assert [read.task.cancelled() for read in related] == [True]
    assert decorated == [("no_data", "facet_not_available")]


def test_a_survivor_that_fails_closed_raises_and_judges_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The part keeps only what it had raised and judged before the candidates were grounded
    (`ResolveState.mark_answer`).
    """
    refuse_the_recipient_reading_s_mint(monkeypatch)

    async def refused(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(candidate_collapse, "finished_scope", refused)
    settle = candidate_collapse.settle_answer

    def raising(state: Any, *args: Any, **kwargs: Any) -> Any:
        raise_answer_warnings(state)
        return settle(state, *args, **kwargs)

    monkeypatch.setattr(candidate_collapse, "settle_answer", raising)
    held: dict[str, tuple[Any, ...]] = {}

    def holding(state: Any) -> tuple[Any, ...]:
        return (tuple(state.warnings), dict(state.departure_facts), state.judgement)

    ground = candidate_collapse.ground_candidates

    def grounding(state: Any, candidates: Any) -> Any:
        held["grounding"] = holding(state)
        return ground(state, candidates)

    monkeypatch.setattr(candidate_collapse, "ground_candidates", grounding)
    assemble = candidate_collapse._assemble_definite

    async def assembling(state: Any, *args: Any, **kwargs: Any) -> Any:
        held["assembly"] = holding(state)
        return await assemble(state, *args, **kwargs)

    monkeypatch.setattr(candidate_collapse, "_assemble_definite", assembling)
    closed: list[Any] = []
    close = candidate_collapse.failed_closed

    def closing(state: Any, *args: Any, **kwargs: Any) -> Any:
        held["check"] = holding(state)
        result = close(state, *args, **kwargs)
        closed.append((result, state.judgement))
        return result

    monkeypatch.setattr(candidate_collapse, "failed_closed", closing)

    offline_events(
        india_request(open_role="recipient", observations=True),
        **india_clients(),
    )

    ((result, judgement),) = closed
    warnings, facts, before = held["grounding"]
    assert (result.status, result.no_data_reason) == ("no_data", "facet_not_available")
    # Grounding restated the scope warning before the survivor's assembly started.
    scoped = [w for w in warnings if w.code == "role_scope_defaulted"]
    assert scoped
    assert [w for w in held["assembly"][0] if w.code == "role_scope_defaulted"] != scoped
    _checked, raised, judged = held["check"]
    assert set(raised) - set(facts)
    assert judged is not None
    assert result.warnings == warnings
    assert result.departure_facts == facts
    assert judgement is before


def test_a_survivor_stated_as_no_composite_reads_as_its_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check's decision compiles no composite, so nothing reads the survivor per component."""
    refuse_the_recipient_reading_s_mint(monkeypatch)
    finished = candidate_collapse.finished_scope

    async def as_no_composite(*args: Any, **kwargs: Any) -> Any:
        decision = await finished(*args, **kwargs)
        assert decision is not None and decision.composite
        return dataclasses.replace(decision, composite=False, scope=None)

    monkeypatch.setattr(candidate_collapse, "finished_scope", as_no_composite)
    results: list[RegionResult] = []
    assemble = candidate_collapse._assemble_definite

    async def assembling(*args: Any, **kwargs: Any) -> Any:
        result = await assemble(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(candidate_collapse, "_assemble_definite", assembling)

    offline_events(
        india_request(open_role="recipient", observations=True),
        **india_clients(),
    )

    (result,) = results
    assert result.status == "definite"
    assert not isinstance(result.pending_preview, candidate_collapse.CompositePreview)
    assert result.specs[0].resolved.observations is not None


def test_each_candidate_is_minted_under_the_request_s_catalogue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scopes: list[frozenset[str] | None] = []
    mint = definition_read.composite_mint

    def recording(identity: BaseIdentity, **kwargs: Any) -> Any:
        scopes.append(current_catalogue().scope)
        return mint(identity, **kwargs)

    monkeypatch.setattr(definition_read, "composite_mint", recording)
    decide = candidate_grounding.decide_read_scope

    def narrowed(*args: Any, **kwargs: Any) -> Any:
        with scoped_reads(frozenset({DAC2A})):
            return decide(*args, **kwargs)

    monkeypatch.setattr(candidate_grounding, "decide_read_scope", narrowed)
    states: list[ResolveState] = []
    assemble = candidate_collapse._assemble_candidate_set

    async def capture(state: Any, specs: list[Any], grounded: Any, truncated: bool) -> Any:
        states.append(state)
        return await assemble(state, specs, grounded, truncated)

    monkeypatch.setattr(candidate_collapse, "_assemble_candidate_set", capture)

    _candidates()

    (state,) = states
    assert state.request_catalogue is not None
    assert scopes == [state.request_catalogue.scope] * 2


def test_a_candidate_repeating_an_earlier_one_mints_no_composite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    minted: list[str] = []
    mint = definition_read.composite_mint

    def recording(identity: BaseIdentity, **kwargs: Any) -> Any:
        minted.append(identity_spec_id(identity))
        return mint(identity, **kwargs)

    monkeypatch.setattr(definition_read, "composite_mint", recording)
    ground = candidate_collapse.ground_candidates

    def repeated(state: Any, candidates: list[Any]) -> Any:
        return ground(state, [*candidates, candidates[-1]])

    monkeypatch.setattr(candidate_collapse, "ground_candidates", repeated)

    part = _candidates()

    assert len(part.candidates.specs) == 2
    assert len(minted) == len(set(minted)) == 2


def test_a_refusal_showing_a_composite_candidate_carries_its_mint_on_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[Any, Any, list[Any]]] = []
    assemble = candidate_collapse._assemble_candidate_set

    async def capture(state: Any, specs: list[Any], grounded: Any, truncated: bool) -> Any:
        seen.append((state, grounded, specs))
        return await assemble(state, specs, grounded, truncated)

    monkeypatch.setattr(candidate_collapse, "_assemble_candidate_set", capture)
    _candidates()
    ((state, grounded, specs),) = seen
    before = state.minted
    spec = specs[0]
    minted = grounded[spec.spec_id].minted
    assert minted is not None

    matched = candidate_collapse._shown(state, grounded, spec)

    assert state.minted is before
    assert matched == (minted,)
    assert state.minted_as(spec, matched) is minted


def test_a_refusal_offering_a_composite_alternate_carries_its_mint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The alternate's whole-total warnings must read the identity its rows were read for."""
    seen: list[tuple[Any, Any, list[Any]]] = []
    assemble = candidate_collapse._assemble_candidate_set

    async def capture(state: Any, specs: list[Any], grounded: Any, truncated: bool) -> Any:
        seen.append((state, grounded, specs))
        return await assemble(state, specs, grounded, truncated)

    monkeypatch.setattr(candidate_collapse, "_assemble_candidate_set", capture)
    _candidates()
    ((state, grounded, specs),) = seen
    minted = grounded[specs[0].spec_id].minted
    assert minted is not None
    # The donor and recipient readings stand in for no elected shape and break no family down.
    assert {grounded[spec.spec_id].candidate.basis for spec in specs}.isdisjoint(
        {"structural", "breakdown"}
    )
    refusals: list[dict[str, Any]] = []
    no_data = ResolveState.no_data

    def recorded(self: ResolveState, reason: Any, **kwargs: Any) -> RegionResult:
        refusals.append(kwargs)
        return no_data(self, reason, **kwargs)

    monkeypatch.setattr(ResolveState, "no_data", recorded)
    # The elected shape has no data and no stand-in answers for it.
    state.elected_has_data = False

    refused = candidate_collapse._handle_sparse_survivors(state, list(specs), grounded, None)

    assert isinstance(refused, RegionResult)
    assert refused.alternate_match is specs[0]
    (kwargs,) = refusals
    assert kwargs.get("matched") == (minted,)


def test_each_candidate_carries_its_own_withheld_reading_warning() -> None:
    specs = [SimpleNamespace(spec_id=spec_id) for spec_id in ("spec_a", "spec_b")]
    grounded = {
        spec.spec_id: SimpleNamespace(
            decision=SimpleNamespace(
                warnings=(_withheld_warning(spec.spec_id, Withheld(why="option_not_covered")),)
            )
        )
        for spec in specs
    }

    found = candidate_collapse._decision_warnings((), cast(Any, grounded), cast(Any, specs))

    assert [(w.spec_id, w.message) for w in found] == [
        ("spec_a", found[0].message),
        ("spec_b", found[0].message),
    ]


def test_a_refusal_s_composite_readings_leave_the_pipeline_as_minted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each reading was elected at its read, so none is read again."""
    patched_coverage(monkeypatch, _FRANCE_HELD)
    composite = resolve_resubmit(base_identity(BILATERAL)).spec
    near = NearestRealSpec.model_validate(
        {
            **composite.model_dump(),
            "relaxation": Relaxation(
                axis="what", property_dcid="measurementDenominator", dropped_value_dcids=["x"]
            ),
        }
    )
    refused = RegionResult(
        variable_text=VARIABLE,
        status="no_data",
        specs=(),
        no_data_reason="no_observations",
        warnings=(),
        timing_by_step={},
        flagged_match=(composite,),
        nearest_real=(near,),
    )

    stated = pipeline._with_scope_choices(refused)

    assert stated is refused
