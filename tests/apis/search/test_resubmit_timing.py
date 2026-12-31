"""Resubmit timing includes each phase that ran, including phases that return
no_data. Tests assert timing fields and use an increasing fake clock for
phase-by-phase checks; wall-clock magnitudes remain unpinned.
"""

from __future__ import annotations

import itertools

import pytest

from dfo_apis.search.models.request import RawTextInput, ResolveOptions, ResolveRequest
from dfo_apis.search.models.terms.identity import BaseIdentity
from search.engine.region import (
    definition_bindings,
    definition_edits,
    definition_finalize,
    definition_ground,
    definition_materialise,
    definition_phases,
    definition_places,
    definition_reread,
    definition_shape,
    definition_survivors,
    definition_validate,
    phase_timing,
)
from search.engine.region.definition_phases import _DEFINITION_PHASES
from search.engine.region.definition_read import (
    resolve_definition,
)
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.state import EngineOptions
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._base_identity import GDP_SHAPE, make_identity, subject_entity
from tests.apis.search.support._builders import unbound_slot as _unbound_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader, offline_resolve, walk_options
from tests.apis.search.test_resubmit_regressions import (
    SOURCE_BOUND_OUT_OF_WINDOW_OBS,
    WINDOW_REQUESTED,
    standard_window_inp,
)
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_GDP_SV_DCID = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
_ENTITY_DCID = "country/IND"


def _standard_promote_input() -> DefinitionPayload:
    entities = [subject_entity(_ENTITY_DCID)]
    return DefinitionPayload(
        identity=make_identity(
            GDP_SHAPE,
            # activitySource is this SV's only shape-declared what/how slot
            # key; required present (unbound is fine).
            [_unbound_slot("how", "activitySource", "activity source")],
            entities=entities,
        ),
    )


def _assert_nonneg_int(value: object) -> None:
    assert isinstance(value, int) and not isinstance(value, bool)
    assert value >= 0


# The option on is the control: it shows the input has a menu the probe would read.
_COVERAGE_PROBES = pytest.mark.parametrize(
    ("include", "probes"), [pytest.param(False, 0, id="off"), pytest.param(True, 1, id="on")]
)


def _uncounted_menu_identity() -> BaseIdentity:
    """The identity `fertility rate in Kenya` mints. The offline answer serves no rows, so its
    gender menu stays uncounted and only a coverage probe can count it."""
    part = offline_resolve(
        ResolveRequest(input=RawTextInput(query="fertility rate in Kenya")), sdmx=FakeSdmxClient()
    ).parts[0]
    assert part.status == "definite"
    return part.spec.definition.identity


def _assert_coverage_probes(graph: FakeMintGraphReader, sdmx: FakeSdmxClient, probes: int) -> None:
    """`graph`, the materialise graph, got `probes` option-coverage reads: with no observations
    requested, nothing else reads facets from it. `sdmx` got no request."""
    assert graph.calls["observation_facets_batch_many"] == probes
    assert sdmx.series_calls == sdmx.availability_calls == sdmx.subject_observations_calls == []


# Every module holding a promote-path phase that stamps its own
# state.timing entry (region/definition_phases.py's own module docstring
# names each phase's home module). now_ms is patched in all of them so a
# single strictly increasing tick counter reads as every phase's own
# deterministic elapsed time, regardless of which module now owns the phase.
_PROMOTE_PHASE_MODULES = (
    definition_validate,
    definition_reread,
    definition_edits,
    definition_survivors,
    definition_shape,
    definition_places,
    definition_bindings,
    definition_materialise,
    definition_ground,
    definition_finalize,
    phase_timing,
)


def _patch_promote_now_ms(monkeypatch, tick: itertools.count) -> None:
    """Use one increasing fake clock across the promote-phase modules."""
    for module in _PROMOTE_PHASE_MODULES:
        monkeypatch.setattr(module, "now_ms", lambda: next(tick))


# ---------------------------------------------------------------------------
# Standard-promote resubmit
# ---------------------------------------------------------------------------


def test_standard_promote_resubmit_with_coverage_populates_materialise_answer_options():
    region = resolve_definition(
        identity_version="spec1",
        inp=_standard_promote_input(),
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(FakeGraph(), EngineOptions(include_option_coverage=True)),
    )
    assert region.status == "definite"
    by_step = region.timing_by_step
    for key in ("materialise", "answer", "options"):
        assert key in by_step, f"expected {key!r} in timing_by_step, got {by_step!r}"
        _assert_nonneg_int(by_step[key])


@_COVERAGE_PROBES
def test_standard_promote_resubmit_probes_option_coverage_only_when_asked(
    include: bool, probes: int
):
    graph, sdmx = member_walk_reader(), FakeSdmxClient()
    region = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=_uncounted_menu_identity()),
        graph=FakeGraph(),
        sdmx=sdmx,
        coverage=empty_coverage_snapshot(),
        options=EngineOptions(include_option_coverage=include, materialise_graph=graph),
    )
    assert region.status == "definite"
    _assert_coverage_probes(graph, sdmx, probes)
    by_step = region.timing_by_step
    for key in ("materialise", "answer", "options"):
        assert key in by_step
        _assert_nonneg_int(by_step[key])


def test_standard_promote_resubmit_times_every_phase(monkeypatch):
    """Every phase records a nonzero timing entry under the increasing fake clock."""
    tick = itertools.count(1_000)
    _patch_promote_now_ms(monkeypatch, tick)

    region = resolve_definition(
        identity_version="spec1",
        inp=_standard_promote_input(),
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(FakeGraph(), EngineOptions(include_option_coverage=False)),
    )
    assert region.status == "definite"
    by_step = region.timing_by_step
    for key in (
        "validate",
        "walk",
        "reread_arcs",
        "detect_edits",
        "resolve_survivors",
        "shape",
        "where_places",
        "bind",
        "materialise",
        "ground_related",
        "ground_units",
        "ground_facets",
        "ground_convert",
        "answer",
        "ground_gates",
        "finalize_preview",
        "options",
        "finalize_related",
        "finalize_wholes",
    ):
        assert key in by_step, f"expected {key!r} in timing_by_step, got {by_step!r}"
        assert by_step[key] >= 1, f"{key!r} should read a nonzero tick, got {by_step[key]!r}"


def test_standard_promote_resubmit_books_its_whole_wall_time(monkeypatch):
    """Each phase's time its own steps leave out is booked under `phase_<name>`, so the
    steps sum to the pass's wall time, grounding and finalisation included."""
    # Every step's clock read moves the clock on; the pass's own reads do not, so the
    # pass's wall time is the ticks its phases took.
    clock = [1_000]

    def tick() -> int:
        clock[0] += 1
        return clock[0]

    for module in _PROMOTE_PHASE_MODULES:
        monkeypatch.setattr(module, "now_ms", tick)
    monkeypatch.setattr(definition_phases, "now_ms", lambda: clock[0])

    region = resolve_definition(
        identity_version="spec1",
        inp=_standard_promote_input(),
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(FakeGraph(), EngineOptions(include_option_coverage=False)),
    )

    assert region.status == "definite"
    by_step = region.timing_by_step
    phases = {f"phase_{phase.__name__.removeprefix('_phase_')}" for phase in _DEFINITION_PHASES}
    assert phases <= set(by_step)
    assert by_step["phase_ground_build"] >= 1 and by_step["phase_finalize"] >= 1
    assert sum(by_step.values()) == clock[0] - 1_000


def test_standard_promote_early_no_data_exit_times_ran_phases(monkeypatch):
    """An identity electing no member preserves timings through the phase that returns
    no_data."""
    tick = itertools.count(1_000)
    _patch_promote_now_ms(monkeypatch, tick)

    entities = [subject_entity(_ENTITY_DCID)]
    inp = DefinitionPayload(
        identity=make_identity(
            {**GDP_SHAPE, "population_type": "NoSuchActivity"}, entities=entities
        ),
    )

    region = resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(FakeGraph()),
    )
    assert region.status == "no_data"
    assert region.no_data_reason == "no_matching_slice"
    by_step = region.timing_by_step
    for key in ("validate", "walk", "reread_arcs"):
        assert key in by_step, f"expected {key!r} in timing_by_step, got {by_step!r}"
        assert by_step[key] >= 1, f"{key!r} should read a nonzero tick, got {by_step[key]!r}"


def test_window_no_observations_answer_times_every_ran_phase(monkeypatch):
    """A requested window holding no observation answers `no_observations` in
    `_phase_ground_build`, before a Spec is grounded. Every phase that ran reaches the
    returned RegionResult, as on the definite path, and the answer step, which did not run,
    is absent.
    """
    tick = itertools.count(1_000)
    _patch_promote_now_ms(monkeypatch, tick)

    inp = standard_window_inp(requested_window=WINDOW_REQUESTED)
    region = resolve_definition(
        identity_version="spec1",
        inp=inp,
        graph=FakeGraph(obs=SOURCE_BOUND_OUT_OF_WINDOW_OBS),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(
            FakeGraph(obs=SOURCE_BOUND_OUT_OF_WINDOW_OBS),
            EngineOptions(include_observations=False),
        ),
    )
    assert region.status == "no_data"
    assert region.no_data_reason == "no_observations"
    by_step = region.timing_by_step
    for key in (
        "validate",
        "walk",
        "reread_arcs",
        "detect_edits",
        "resolve_survivors",
        "shape",
        "where_places",
        "bind",
        "materialise",
    ):
        assert key in by_step, f"expected {key!r} in timing_by_step, got {by_step!r}"
        assert by_step[key] >= 1, f"{key!r} should read a nonzero tick, got {by_step[key]!r}"
    assert "answer" not in by_step


# ---------------------------------------------------------------------------
# raw_text buffered: the options bucket for the inline coverage pass
# ---------------------------------------------------------------------------


def test_raw_text_buffered_with_coverage_populates_options_bucket():
    req = ResolveRequest(
        input=RawTextInput(query="fertility rate in Kenya"),
        response_options=ResolveOptions(include_option_coverage=True),
    )
    part = offline_resolve(req, sdmx=FakeSdmxClient()).parts[0]
    assert part.status == "definite"
    timing = part.timing_ms
    assert timing is not None
    assert timing.by_step is not None
    assert "options" in timing.by_step
    _assert_nonneg_int(timing.by_step["options"])
    # The named steps stay populated too -- "options" is additive, not a replacement.
    for key in ("recall", "shape", "bind", "materialise", "answer"):
        assert key in timing.by_step


@_COVERAGE_PROBES
def test_raw_text_buffered_probes_option_coverage_only_when_asked(include: bool, probes: int):
    graph, sdmx = member_walk_reader(), FakeSdmxClient()
    req = ResolveRequest(
        input=RawTextInput(query="fertility rate in Kenya"),
        response_options=ResolveOptions(include_option_coverage=include),
    )
    part = offline_resolve(req, sdmx=sdmx, materialise_graph=graph).parts[0]
    assert part.status == "definite"
    _assert_coverage_probes(graph, sdmx, probes)
    timing = part.timing_ms
    assert timing is not None
    by_step = timing.by_step or {}
    if "options" in by_step:
        _assert_nonneg_int(by_step["options"])
