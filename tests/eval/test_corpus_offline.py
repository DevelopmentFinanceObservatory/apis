"""Every corpus case resolves offline without raising and serves what its question pins.

Nothing is scored, and a refusal passes. Definite parts and candidates must pass
`pinned_part_violations`, and the closest-match rule fires on exactly `CLOSEST_MATCH_FIRES`.

`scripts/harvest_llm_fixtures.py` prunes the LLM bank to the keys this run reaches, so the module
must have no skip or deselecting marker.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import pytest

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.models.parts.departure import (
    Departure,
)
from dfo_apis.search.models.request import (
    ResolveOptions,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    Resolution,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.reading.matches.quantity import (
    NamedDenominator,
    QuantityRequirement,
    check_denominator,
    serves_every_form,
)
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine import assemble
from search.engine.region import pipeline
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState
from search.eval.cases import Case, load_cases
from search.eval.runner import build_request
from search.eval.v2_requests import described_identity
from tests.apis.search.support._described import describe_request
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    build_materialise_double,
    graph_with_conversion_tables,
    offline_resolve,
)

_CASES = load_cases()
_GRAPH = graph_with_conversion_tables()
"""Conversion tables let a constant-price case complete to their base year."""

CLOSEST_MATCH_FIRES: frozenset[str] = frozenset()
"""None: std-02 binds `activitySource=GrossDomesticProduction` from "GDP", so its members agree on
the source.
"""

type Pass = tuple[ResolveState, RegionResult]


@pytest.mark.parametrize("case", _CASES, ids=[case.id for case in _CASES])
def test_corpus_case_resolves_offline(case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    closest_matches = _record_closest_matches(monkeypatch)
    resolved = _resolve(case, monkeypatch)
    assert bool(closest_matches) == (case.id in CLOSEST_MATCH_FIRES), closest_matches
    if resolved is None:
        return
    response, passes = resolved
    violations = pinned_part_violations(
        response, passes, posted_identity=case.door == "dataset_resubmit"
    )
    assert not violations, "\n".join(violations)


def _break_form(part: DefinitePart, state: ResolveState) -> DefinitePart:
    state.quantity_requirement = QuantityRequirement(named=frozenset({"per_area"}))
    return part


def _break_denominator(part: DefinitePart, state: ResolveState) -> DefinitePart:
    state.named_denominator = NamedDenominator(
        GraphRef(ref="Amount_EconomicActivity_GrossNationalIncome", label="GNI"),
        base_words="GNI",
    )
    return part


def _break_pinned_code(part: DefinitePart, state: ResolveState) -> DefinitePart:
    dropped = Departure(
        code="measure_not_applied",
        binding_ref="how:transferType",
        asked="personal transfers",
        text="The answer does not apply personal transfers.",
    )
    return part.model_copy(update={"departures": [*part.departures, dropped]})


@pytest.mark.parametrize(
    ("breach", "violation"),
    [
        (_break_form, "does not honour every form of ['per_area']"),
        (_break_denominator, "the question names Amount_EconomicActivity_GrossNationalIncome"),
        (_break_pinned_code, "departs pinned code 'personal transfers' on how:transferType"),
    ],
    ids=["form", "denominator", "pinned_code"],
)
def test_the_invariant_fails_a_definite_part_that_breaks_a_pinned_part(
    breach: Callable[[DefinitePart, ResolveState], DefinitePart],
    violation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (case,) = [case for case in _CASES if case.id == "remittances-pct-gdp-nigeria"]
    resolved = _resolve(case, monkeypatch)
    assert resolved is not None
    response, passes = resolved
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    assert pinned_part_violations(response, passes) == []
    (state,) = [state for state, result in passes if result.status == "definite"]

    broken = response.model_copy(update={"parts": [breach(part, state)]})

    (message,) = pinned_part_violations(broken, passes)
    assert violation in message


def test_the_invariant_fails_a_candidate_that_breaks_a_pinned_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (case,) = [case for case in _CASES if case.id == "sdg-06"]
    resolved = _resolve(case, monkeypatch)
    assert resolved is not None
    response, passes = resolved
    (part,) = response.parts
    assert isinstance(part, CandidatesPart)
    assert pinned_part_violations(response, passes) == []
    (state,) = [state for state, result in passes if result.status == "candidates"]

    state.quantity_requirement = QuantityRequirement(named=frozenset({"per_area"}))

    messages = pinned_part_violations(response, passes)
    assert len(messages) == len(part.candidates.specs)
    assert all("does not honour every form of ['per_area']" in m for m in messages)


def _resolve(case: Case, monkeypatch: pytest.MonkeyPatch) -> tuple[Resolution, list[Pass]] | None:
    posted = build_request(case)
    stored = described_identity(posted)
    request = (
        ResolveRequest.model_validate(posted)
        if stored is None
        else describe_request(stored, ResolveOptions.model_validate(posted["response_options"]))
    )
    materialise_graph, materialise_sdmx, _requests = build_materialise_double({})
    passes = _record_passes(monkeypatch)
    try:
        response = offline_resolve(
            request,
            graph=_GRAPH,
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=RateTableCache(),
        )
    except EngineInputError:
        return None
    return (response, passes) if isinstance(response, Resolution) else None


def _record_closest_matches(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    flagged: list[str] = []
    reading_rule = assemble.spec_closest_match_fact
    readings_rule = assemble.substituted_readings_fact

    def _reading(spec: Spec, *, variable_text: str, measure_noun: str) -> DepartureFact | None:
        fact = reading_rule(spec, variable_text=variable_text, measure_noun=measure_noun)
        if fact is not None:
            flagged.append(variable_text)
        return fact

    def _readings(
        *, variable_text: str, readings: Iterable[tuple[Spec, str]]
    ) -> DepartureFact | None:
        fact = readings_rule(variable_text=variable_text, readings=readings)
        if fact is not None:
            flagged.append(variable_text)
        return fact

    monkeypatch.setattr(assemble, "spec_closest_match_fact", _reading)
    monkeypatch.setattr(assemble, "substituted_readings_fact", _readings)
    return flagged


def _record_passes(monkeypatch: pytest.MonkeyPatch) -> list[Pass]:
    passes: list[Pass] = []
    run_phases = pipeline._run_phases

    async def _recording(state: ResolveState, **kwargs) -> RegionResult:
        result = await run_phases(state, **kwargs)
        passes.append((state, result))
        return result

    monkeypatch.setattr(pipeline, "_run_phases", _recording)
    return passes


def pinned_part_violations(
    response: Resolution, passes: list[Pass], *, posted_identity: bool = False
) -> list[str]:
    """One message per definite part or candidate that does not serve a pinned part.

    A part of a `posted_identity` request that no pass produced names no form or denominator, so
    only its departures are read. A text-door Spec no pass produced is reported.
    """
    messages: list[str] = []
    for index, part in enumerate(response.parts):
        if isinstance(part, DefinitePart):
            spec = part.spec
            held = {
                slot.key.property.ref
                for slot in spec.resolved.slots
                if slot.key.property is not None
            }
            messages.extend(
                f"part {index}: departs pinned code {departure.asked!r} on {departure.binding_ref}"
                for departure in part.departures
                if departure.code == "measure_not_applied"
                and (departure.binding_ref or "").removeprefix("how:") in held
            )
            messages.extend(_quantity_violations(index, spec, "definite", passes, posted_identity))
        elif isinstance(part, CandidatesPart):
            for spec in part.candidates.specs:
                messages.extend(
                    _quantity_violations(index, spec, "candidates", passes, posted_identity)
                )
    return messages


def _quantity_violations(
    index: int, spec: Spec, status: str, passes: list[Pass], posted_identity: bool
) -> list[str]:
    messages: list[str] = []
    produced = [
        state
        for state, result in passes
        if result.status == status and spec.spec_id in {s.spec_id for s in result.specs}
    ]
    if not produced and not posted_identity:
        messages.append(f"part {index}: no region pass produced {spec.spec_id}")
    for state in produced:
        shape = _elected_shape(state, spec)
        if shape is None:
            messages.append(f"part {index}: no shape of its pass reads as {spec.spec_id}")
            continue
        requirement = state.quantity_requirement
        if not serves_every_form(requirement, shape, state.denominator_kinds):
            messages.append(
                f"part {index}: {shape.shape_id} does not honour every form of "
                f"{sorted(requirement.named)}"
            )
        named = state.named_denominator
        if named is not None and check_denominator(shape, named) == "refused":
            asked = named.ref.ref if named.ref is not None else "none of these"
            messages.append(
                f"part {index}: {shape.shape_id} divides by {shape.meas_denom_dcid}, "
                f"the question names {asked}"
            )
    return messages


def _elected_shape(state: ResolveState, spec: Spec) -> ShapeDraft | None:
    shape = spec.resolved.shape

    def dcid(ref: GraphRef | None) -> str:
        return ref.ref if ref is not None else ""

    wanted = (
        dcid(shape.population_type),
        dcid(shape.measured_property),
        dcid(shape.stat_type),
        dcid(shape.measurement_qualifier),
        dcid(shape.measurement_denominator),
        shape.measurement_denominator_unresolved,
    )
    for draft in (state.shape_draft, *state.capped_shapes, *state.eligible_shapes):
        if draft is not None and wanted == (
            draft.pop_type_dcid,
            draft.meas_prop_dcid,
            draft.stat_type_dcid,
            draft.meas_qual_dcid or "",
            draft.meas_denom_dcid or "",
            draft.meas_denom_unresolved,
        ):
            return draft
    return None
