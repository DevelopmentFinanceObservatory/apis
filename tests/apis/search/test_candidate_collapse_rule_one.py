"""Status rule 1 in the candidate collapse: what answers when the elected shape has no data.

Each test builds the grounded state `assemble_candidates` settles, beside an elected
shape with no data whose StatVar the equivalent-series registry pairs with the UN
electricity series, and reads which specs reach definite assembly."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import cast

import pytest

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.vocab import CandidateBasis
from dfo_apis.search.retrieval.materialise.results import Materialised, NoDataDraft
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_data_tools.indexes.code_index.model.declarations import DAC1
from search.engine.region import candidate_collapse, result
from search.engine.region.candidate_admission import _AlternatesAdmission
from search.engine.region.candidate_grounding import _GroundedCandidate, _GroundedCandidates
from search.engine.region.candidates import _Candidate
from search.engine.region.convertibility import UnitCoverage
from search.engine.region.place_context import PlaceContext
from search.engine.region.scope_decision import ScopeDecision
from search.engine.region.state import ResolveState
from tests.apis.search.support._assemble_fixtures import make_spec, standard_shape_draft
from tests.apis.search.test_candidate_grounding_thread import no_elected_state

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


ELECTED_SV = "worldBank/EG_ELC_ACCS_ZS"
TWIN_SV = "undata/sdg/EG_ACS_ELEC"
_STAND_IN_SV = "Test_Stand_In"


def _shape(shape_id: str) -> ShapeDraft:
    return dataclasses.replace(standard_shape_draft(), shape_id=shape_id, label=shape_id)


def _entry(
    spec: Spec, sv: str, shape: ShapeDraft, basis: CandidateBasis | None
) -> _GroundedCandidate:
    """A kept candidate reading StatVar `sv` on `shape`, offered on `basis`."""
    mat = Materialised(sv_dcids=[sv], has_data=True, coverage=CoverageBare(has_data=True))
    return _GroundedCandidate(
        spec=spec,
        candidate=_Candidate(
            shape=shape,
            bindings=[],
            mat=mat,
            place=cast(PlaceContext, None),
            walked=None,
            date_request=None,
            basis=basis,
            reading=None,
        ),
        is_elected=False,
        plan=None,
        served_members=(),
        confirmed_facets=(),
        obs_entities={},
        probe_entities={},
        probe_slot_options=None,
        role_axis_facts=(),
        measure_partition=None,
        measure_siblings=(),
        open_axis_facts=(),
        bulk_scope=None,
        scope_members=None,
        elected={},
        unit_refusals={},
        unit_coverage=UnitCoverage(),
        unit_gate_reason=None,
        decision=ScopeDecision(
            spec_id=spec.spec_id, facts=cast(ScopeFacts, None), scope=None, composite=False
        ),
        minted=None,
    )


def grounded_candidates(
    *rows: tuple[Spec, str, ShapeDraft, CandidateBasis | None],
) -> _GroundedCandidates:
    """Grounded candidates from (spec, StatVar, shape, basis) rows, in order."""
    return _GroundedCandidates(
        entries={row[0].spec_id: _entry(*row) for row in rows}, answer_t0=0, failed=None
    )


def settle(
    monkeypatch: pytest.MonkeyPatch, state: ResolveState, grounded: _GroundedCandidates
) -> tuple[list[Spec], ResolveState]:
    """The specs `assemble_candidates` hands definite assembly for `grounded`."""
    monkeypatch.setattr(candidate_collapse, "ground_candidates", lambda _state, _c: grounded)

    async def _definite(_state, specs, _grounded, _rate_cache, **_kwargs):
        return specs

    monkeypatch.setattr(candidate_collapse, "_assemble_definite", _definite)
    specs = asyncio.run(
        candidate_collapse.assemble_candidates(state, _AlternatesAdmission(), rate_cache=None)
    )
    return cast(list[Spec], specs), state


def _no_data_state() -> ResolveState:
    state = no_elected_state()
    state.shape_draft = _shape("elected")
    state.mat_result = NoDataDraft(reason="no_observations", sv_dcids=[ELECTED_SV])
    return state


def test_a_twin_that_misses_the_named_quantity_is_not_served(monkeypatch) -> None:
    """ "External debt to GDP, Kenya": the elected debt-to-GNI shape has no data, and its
    registry twin has data but misses the named base, as the elected shape does. The quantity
    filter drops the twin before the twin diversion, so the stand-in that serves the base
    answers, with no twin among its equivalent readings."""
    twin_shape, stand_in_shape = _shape("twin"), _shape("stand_in")
    twin = make_spec(TWIN_SV, "twin", "country/KEN")
    stand_in = make_spec(_STAND_IN_SV, "stand_in", "country/KEN")
    state = _no_data_state()
    state.quantity_refusal = state.mat_result
    monkeypatch.setattr(
        candidate_collapse, "serves_leg_quantity", lambda _state, shape: shape is stand_in_shape
    )

    specs, state = settle(
        monkeypatch,
        state,
        grounded_candidates(
            (twin, TWIN_SV, twin_shape, "twin"),
            (stand_in, _STAND_IN_SV, stand_in_shape, "structural"),
        ),
    )

    assert [spec.spec_id for spec in specs] == [stand_in.spec_id]
    assert specs[0].resolved.equivalent_readings is None
    assert [warning.code for warning in state.warnings] == ["elected_shape_no_data"]


def test_an_unconfirmed_twin_is_no_stand_in(monkeypatch) -> None:
    """A registry twin flagged without data at the place is not diverted
    (`_apply_twin_diversion`) and keeps its `twin` basis. Rule 1 installs only the
    structural sibling, so it answers alone with the sibling warning, and the twin is not a
    second stand-in."""
    twin_shape, stand_in_shape = _shape("twin"), _shape("stand_in")
    twin = make_spec(TWIN_SV, "twin", "country/KEN")
    twin = twin.model_copy(
        update={"resolved": twin.resolved.model_copy(update={"available_at_place": False})}
    )
    stand_in = make_spec(_STAND_IN_SV, "stand_in", "country/KEN")

    specs, state = settle(
        monkeypatch,
        _no_data_state(),
        grounded_candidates(
            (twin, TWIN_SV, twin_shape, "twin"),
            (stand_in, _STAND_IN_SV, stand_in_shape, "structural"),
        ),
    )

    assert [spec.spec_id for spec in specs] == [stand_in.spec_id]
    assert [warning.code for warning in state.warnings] == ["elected_shape_no_data"]


@pytest.mark.parametrize(
    ("left_out", "codes"),
    [(True, ["elected_shape_no_data"]), (False, [])],
    ids=["left-out", "lone"],
)
def test_a_lone_breakdown_beside_one_left_out_warns(monkeypatch, left_out, codes) -> None:
    """The breakdown answers for the elected one, which has no data. Where another breakdown
    with data fell in no dataset family, the answer warns that it stands in."""
    breakdown = make_spec(_STAND_IN_SV, "breakdown", "country/KEN")
    grounded = grounded_candidates((breakdown, _STAND_IN_SV, _shape("breakdown"), "breakdown"))

    specs, state = settle(
        monkeypatch, _no_data_state(), dataclasses.replace(grounded, left_out=left_out)
    )

    assert [spec.spec_id for spec in specs] == [breakdown.spec_id]
    assert [warning.code for warning in state.warnings] == codes


@pytest.mark.parametrize(
    ("givers_alone", "place", "basis", "answers"),
    [
        ("donor", None, "elected", ["dac1"]),
        ("donor", None, "twin", ["dac1"]),
        ("donor", None, "nominated", ["ids", "dac1"]),
        ("donor", None, None, ["ids", "dac1"]),
        (None, None, "twin", ["ids", "dac1"]),
        ("creditor", None, "twin", ["ids", "dac1"]),
        ("donor", "Kenya", "twin", ["ids", "dac1"]),
    ],
)
@pytest.mark.usefixtures("subjects_declared")
def test_the_reading_about_donors_answers_for_every_donor_alone(
    monkeypatch, givers_alone, place, basis, answers
) -> None:
    """ "GNI of every donor" matches DAC1's series, whose places are the donors, and another
    source's, whose places are not. The first answers alone, as a definite answer, where it reads
    the elected measure. One nominated for another measure answers beside the other. A part that
    asks for no givers, for creditors, or for a named place keeps both."""
    named = [] if place is None else None
    rows = [
        (make_spec(name, name, "country/KEN", identity_entities=named), name, _shape(name), offered)
        for name, offered in (("ids", None), ("dac1", None if basis == "elected" else basis))
    ]
    monkeypatch.setattr(
        result,
        "served_datasets",
        lambda spec: frozenset({DAC1 if spec.spec_id == rows[1][0].spec_id else "other"}),
    )
    state = _no_data_state()
    state.elected_has_data = True
    state.givers_alone = givers_alone

    async def both(_state, specs, *_args):
        return specs

    monkeypatch.setattr(candidate_collapse, "_assemble_candidate_set", both)
    monkeypatch.setattr(candidate_collapse, "start_answer_related_read", lambda *_: None)
    monkeypatch.setattr(candidate_collapse, "restate_scope_warning", lambda *_: None)
    grounded = grounded_candidates(*rows)
    dac1 = rows[1][0].spec_id
    entries = {
        **grounded.entries,
        dac1: dataclasses.replace(grounded.entries[dac1], is_elected=basis == "elected"),
    }
    specs, _ = settle(monkeypatch, state, dataclasses.replace(grounded, entries=entries))
    kept = [name for spec, name, *_ in rows if spec.spec_id in {s.spec_id for s in specs}]
    assert kept == answers
