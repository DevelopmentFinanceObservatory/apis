from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from search.engine.region import phase_election, phase_place_materialise
from search.engine.region import pipeline as pipeline_module
from search.engine.region.phase_election import SettledShape
from search.engine.region.place_roles import PlacedRoles
from search.engine.region.state import ResolveState
from tests.apis.search import test_region_residuals_e2e as residuals
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.test_aid_dataset_bind_e2e import CRS_MEMBER, IMPUTED_MEMBER, ScriptedLLM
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
    memo, entry = state.alternate_settles, state.alternate_settles_entry
    state.alternate_settles, state.alternate_settles_entry = {}, None
    try:
        return {
            index: phase_place_materialise._alternate_settled(state, index)
            for index in range(len(state.capped_shapes))
            if index != state.elected_index and index not in state.direction_rivals
        }
    finally:
        state.alternate_settles, state.alternate_settles_entry = memo, entry


def test_an_alternate_settles_alike_before_the_install_and_after_the_read(
    monkeypatch: pytest.MonkeyPatch,
):
    """The imputed alternate settles a separate region record before and after the install; settled
    on the live part, the elected shape's record would hide it after.
    """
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

    bind, outcome = pipeline_module._phase_bind, pipeline_module._phase_outcome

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
        pipeline_module,
        "_PHASES",
        tuple(wrapped.get(phase, phase) for phase in pipeline_module._PHASES),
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
    status_roles, entry_roles, record = object(), object(), object()
    monkeypatch.setattr(
        phase_place_materialise,
        "placed_roles",
        lambda _snapshot, _shape: PlacedRoles(entry_roles, record),  # ty: ignore[invalid-argument-type]
    )
    state = SimpleNamespace(
        direction_rivals={}, pre_election=object(), alternate_place_roles={1: status_roles}
    )

    placed = phase_place_materialise._alternate_binder(cast(ResolveState, state), 1)(object())

    assert placed.assignment is status_roles
    assert placed.region_record is record
