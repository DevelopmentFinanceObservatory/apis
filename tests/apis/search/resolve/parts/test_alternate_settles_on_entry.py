"""An alternate settles on the part as it stood on entry to the election
(`ResolveState.pre_election`), so its settling is the same before the elected reading is
installed and after the part is read (`alternate_plans._alternate_settled`)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.resolve.answer import phase_answer
from dfo_apis.search.resolve.answer.candidates import alternate_plans
from dfo_apis.search.resolve.election import phase_election
from dfo_apis.search.resolve.election.rank_bind import phase as rank_bind_phase
from dfo_apis.search.resolve.election.vetted_reply import SettledShape
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.parts import pipeline_phases
from dfo_apis.search.resolve.places.place_assignment import PlacedRoles
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from tests.apis.search.service.entry import test_region_residuals_e2e as residuals
from tests.apis.search.service.entry.test_aid_dataset_bind_e2e import (
    CRS_MEMBER,
    IMPUTED_MEMBER,
    ScriptedLLM,
)
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.data_tools.indexes.code_index.aid_identity import CRS_PROVENANCE, IMPUTED_PROVENANCE
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_YEARS = [2019, 2020, 2021]


def _fresh_settles(state: ResolveState) -> dict[int, SettledShape]:
    """Each menu alternate's settling at this point of the run, read past the pass's memo
    and leaving it as it was: every capped shape but the elected one and the direction
    rivals, whose places are the elected shape's (`ResolveState.direction_rivals`)."""
    memo, entry = state.alternate_settles, state.alternate_settles_entry
    state.alternate_settles, state.alternate_settles_entry = {}, None
    try:
        return {
            index: alternate_plans._alternate_settled(state, index)
            for index in range(len(state.capped_shapes))
            if index != state.elected_index and index not in state.direction_rivals
        }
    finally:
        state.alternate_settles, state.alternate_settles_entry = memo, entry


def test_an_alternate_settles_alike_before_the_install_and_after_the_read(
    monkeypatch: pytest.MonkeyPatch,
):
    """France's education aid to Africa elects the CRS member, with the imputed member
    nominated beside it, and enters the election with no region record, as a part whose
    places no earlier phase assigned does. The elected install writes Africa's record. The
    imputed alternate's settling assigns Africa too, so it settles a region record of its
    own both before the install and after the read; settled on the live part, the elected
    shape's record would hide its own after the install."""
    patch_coverage(
        monkeypatch,
        [
            (member, dataset, residuals.FRA, recipient, _YEARS)
            for member, dataset in ((CRS_MEMBER, "crs"), (IMPUTED_MEMBER, "imputed"))
            for recipient in residuals.AFRICA_MEMBERS
        ],
        role_names=dict.fromkeys(
            (CRS_MEMBER, IMPUTED_MEMBER),
            RoleNames(donor="financingProvider", recipient="financingRecipient"),
        ),
        facet_metadata={
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
            "imputed": FacetMetadata(provenance_id=IMPUTED_PROVENANCE, unit="USD"),
        },
    )
    before: dict[int, SettledShape] = {}
    after: dict[int, SettledShape] = {}
    install = phase_election._install

    def recording_install(state: ResolveState, settled: SettledShape) -> Any:
        before.update(_fresh_settles(state))
        return install(state, settled)

    bind, outcome = rank_bind_phase._phase_bind, phase_answer._phase_outcome

    async def bind_leaving_no_region_record(state: ResolveState) -> Any:
        result = await bind(state)
        state.scope_selection.records.pop("region", None)
        return result

    async def recording_outcome(state: ResolveState) -> Any:
        after.update(_fresh_settles(state))
        return await outcome(state)

    wrapped = {bind: bind_leaving_no_region_record, outcome: recording_outcome}
    monkeypatch.setattr(phase_election, "_install", recording_install)
    monkeypatch.setattr(
        pipeline_phases,
        "_PHASES",
        tuple(wrapped.get(phase, phase) for phase in pipeline_phases._PHASES),
    )

    offline_resolve(
        residuals.parsed(
            {
                "variable": residuals.SECTOR_VARIABLE,
                "entities": [residuals.FROM_FRANCE, {"role": "to", "text": "Africa"}],
                "time": "2021",
            }
        ),
        graph=_africa_graph(),
        llm=ScriptedLLM(residuals.SECTOR_VARIABLE, also_plausible=[1]),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    assert list(before) == list(after) == [1]
    assert before[1].repair is not None and before[1].repair.region_record is not None
    assert after[1] == before[1]


def _africa_graph() -> FakeGraph:
    """The Africa graph of the region tests, its search finding the CRS member, then the
    imputed member."""
    graph = residuals.africa_graph(residuals.SECTOR_VARIABLE, CRS_MEMBER)
    imputed = residuals.whole_total_graph(
        variable=residuals.SECTOR_VARIABLE, members=(IMPUTED_MEMBER,)
    )
    graph._nodes[IMPUTED_MEMBER] = imputed._nodes[IMPUTED_MEMBER]
    graph._detect[residuals.SECTOR_VARIABLE] = {
        "svs": [CRS_MEMBER, IMPUTED_MEMBER],
        "cosine_scores": [0.9, 0.85],
    }
    return graph


def test_an_alternate_settles_on_the_places_the_status_rule_reads(
    monkeypatch: pytest.MonkeyPatch,
):
    """Once the part assigns its alternates' places with the elected shape's axis and
    settled direction (`ResolveState.alternate_place_roles`), an alternate settles on that
    assignment, the one its status reads data on, and not on one the part as it stood on
    entry to the election makes: a debt total's recipient stays the recipient of a
    by-creditor alternate. The region record is still the entry part's."""
    status_roles, entry_roles, record = object(), object(), object()
    monkeypatch.setattr(
        alternate_plans,
        "placed_roles",
        lambda _snapshot, _shape: PlacedRoles(entry_roles, record),  # ty: ignore[invalid-argument-type]
    )
    state = SimpleNamespace(
        direction_rivals={}, pre_election=object(), alternate_place_roles={1: status_roles}
    )

    placed = alternate_plans._alternate_binder(cast(ResolveState, state), 1)(object())

    assert placed.assignment is status_roles
    assert placed.region_record is record
