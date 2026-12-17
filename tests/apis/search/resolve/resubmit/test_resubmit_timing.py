"""Resubmit timing includes each phase that ran, including phases that return
no_data. Tests assert timing fields and use an increasing fake clock for
phase-by-phase checks; wall-clock magnitudes remain unpinned.
"""

from __future__ import annotations

import itertools

import pytest

from dfo_apis.search.models.doors.request import (
    RawTextInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityPayload,
)
from dfo_apis.search.resolve.grounding.state_records import EngineOptions
from dfo_apis.search.resolve.records import (
    phase_timing,
)
from dfo_apis.search.resolve.resubmit import (
    finalize as promote_finalize,
)
from dfo_apis.search.resolve.resubmit import (
    ground as promote_ground,
)
from dfo_apis.search.resolve.resubmit import (
    materialise as promote_materialise,
)
from dfo_apis.search.resolve.resubmit import (
    promote as resubmit_promote,
)
from dfo_apis.search.resolve.resubmit.flow import (
    resolve_spec_resubmit,
)
from dfo_apis.search.resolve.resubmit.promote import _PROMOTE_PHASES
from dfo_apis.search.resolve.resubmit.steps import (
    bindings as promote_bindings,
)
from dfo_apis.search.resolve.resubmit.steps import (
    edits as promote_edits,
)
from dfo_apis.search.resolve.resubmit.steps import (
    places as promote_places,
)
from dfo_apis.search.resolve.resubmit.steps import (
    reread as promote_reread,
)
from dfo_apis.search.resolve.resubmit.steps import (
    shape as promote_shape,
)
from dfo_apis.search.resolve.resubmit.steps import (
    survivors as promote_survivors,
)
from dfo_apis.search.resolve.resubmit.steps import (
    validate as promote_validate,
)
from tests.apis.search.resolve.parts.test_resubmit_regressions import (
    SOURCE_BOUND_OUT_OF_WINDOW_OBS,
    WINDOW_REQUESTED,
    standard_window_inp,
)
from tests.apis.search.support._base_identity import GDP_SHAPE, make_identity, subject_entity
from tests.apis.search.support._builders import unbound_slot as _unbound_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve, walk_options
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


def _standard_promote_input() -> ResubmitIdentityPayload:
    entities = [subject_entity(_ENTITY_DCID)]
    return ResubmitIdentityPayload(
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


# Every module holding a promote-path phase that stamps its own
# state.timing entry (region/resubmit_promote.py's own module docstring
# names each phase's home module). now_ms is patched in all of them so a
# single strictly increasing tick counter reads as every phase's own
# deterministic elapsed time, regardless of which module now owns the phase.
_PROMOTE_PHASE_MODULES = (
    promote_validate,
    promote_reread,
    promote_edits,
    promote_survivors,
    promote_shape,
    promote_places,
    promote_bindings,
    promote_materialise,
    promote_ground,
    promote_finalize,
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
    region = resolve_spec_resubmit(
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


def test_standard_promote_resubmit_without_coverage_still_times_materialise_answer():
    region = resolve_spec_resubmit(
        inp=_standard_promote_input(),
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(FakeGraph(), EngineOptions(include_option_coverage=False)),
    )
    assert region.status == "definite"
    by_step = region.timing_by_step
    for key in ("materialise", "answer"):
        assert key in by_step
        _assert_nonneg_int(by_step[key])
    if "options" in by_step:
        assert by_step["options"] < 50, "no probe ran; options bucket should stay near-zero"


def test_standard_promote_resubmit_times_every_phase(monkeypatch):
    """Every phase records a nonzero timing entry under the increasing fake clock."""
    tick = itertools.count(1_000)
    _patch_promote_now_ms(monkeypatch, tick)

    region = resolve_spec_resubmit(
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
        "finalize_relaunch",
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
    monkeypatch.setattr(resubmit_promote, "now_ms", lambda: clock[0])

    region = resolve_spec_resubmit(
        inp=_standard_promote_input(),
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(FakeGraph(), EngineOptions(include_option_coverage=False)),
    )

    assert region.status == "definite"
    by_step = region.timing_by_step
    phases = {f"phase_{phase.__name__.removeprefix('_phase_')}" for phase in _PROMOTE_PHASES}
    assert phases <= set(by_step)
    assert by_step["phase_ground_build"] >= 1 and by_step["phase_finalize"] >= 1
    assert sum(by_step.values()) == clock[0] - 1_000


def test_standard_promote_early_no_data_exit_times_ran_phases(monkeypatch):
    """An identity electing no member preserves timings through the phase that returns
    no_data."""
    tick = itertools.count(1_000)
    _patch_promote_now_ms(monkeypatch, tick)

    entities = [subject_entity(_ENTITY_DCID)]
    inp = ResubmitIdentityPayload(
        identity=make_identity(
            {**GDP_SHAPE, "population_type": "NoSuchActivity"}, entities=entities
        ),
    )

    region = resolve_spec_resubmit(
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
    region = resolve_spec_resubmit(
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


def test_raw_text_buffered_without_coverage_options_bucket_absent_or_zero():
    req = ResolveRequest(input=RawTextInput(query="fertility rate in Kenya"))
    part = offline_resolve(req, sdmx=FakeSdmxClient()).parts[0]
    assert part.status == "definite"
    timing = part.timing_ms
    assert timing is not None
    by_step = timing.by_step or {}
    if "options" in by_step:
        assert by_step["options"] < 50, "no probe ran; options bucket should stay near-zero"
