"""`rate_cache` reaches `_build_observations` through the standard promote
path. Both a supplied cache and `None` preserve the definite result.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from dfo_apis.search.models.doors.request import ResubmitIdentityPayload
from dfo_apis.search.resolve.grounding.observations import dispatch as preview_dispatch
from dfo_apis.search.resolve.grounding.state_records import EngineOptions
from dfo_apis.search.resolve.resubmit.flow import resolve_spec_resubmit
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from tests.apis.search.support._base_identity import GDP_SHAPE, make_identity, subject_entity
from tests.apis.search.support._builders import unbound_slot as _unbound_slot
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    materialise_double_from_obs,
    walk_options,
    with_member_arcs,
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
_GDP_ENTITY_DCID = "country/IND"

_GDP_OBS = {
    f"{_GDP_SV_DCID}|{_GDP_ENTITY_DCID}": [
        {
            "earliestDate": "2020",
            "latestDate": "2020",
            "obsCount": 1,
            "provenanceId": "dc/base/WorldBank",
            "observations": [{"date": "2020", "value": 1.0}],
        }
    ],
}


def _run(*, rate_cache: RateTableCache | None):
    entities = [subject_entity(_GDP_ENTITY_DCID)]
    inp = ResubmitIdentityPayload(
        identity=make_identity(
            GDP_SHAPE,
            [_unbound_slot("how", "activitySource", "activity source")],
            entities=entities,
        ),
    )
    materialise_graph, materialise_sdmx = materialise_double_from_obs(_GDP_OBS)
    return resolve_spec_resubmit(
        inp=inp,
        graph=FakeGraph(obs=_GDP_OBS),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(
            FakeGraph(obs=_GDP_OBS),
            EngineOptions(
                include_observations=True,
                materialise_graph=with_member_arcs(materialise_graph, FakeGraph(obs=_GDP_OBS)),
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
            ),
        ),
    )


def test_rate_cache_reaches_build_observations():
    """rate_cache passed to resolve_spec_resubmit lands on the _PromoteState
    _resolve_standard_promote builds, and reaches _build_observations through
    _phase_finalize's include_observations fetch site the same way
    materialise_graph and materialise_sdmx do."""
    sentinel = RateTableCache()
    captured: list[object] = []
    real_build_observations = preview_dispatch._build_observations

    def _spy(*args, **kwargs):
        captured.append(kwargs.get("rate_cache"))
        return real_build_observations(*args, **kwargs)

    with patch.object(preview_dispatch, "_build_observations", _spy):
        result = _run(rate_cache=sentinel)

    assert result.status == "definite", f"expected definite, got {result.status!r}"
    assert captured, "expected the include_observations fetch to call _build_observations"
    assert all(c is sentinel for c in captured)


def test_standard_promote_with_no_rate_cache_still_serves():
    """None reaches _build_observations as None, and the promote path serves
    the same definite answer."""
    captured: list[object] = []
    real_build_observations = preview_dispatch._build_observations

    def _spy(*args, **kwargs):
        captured.append(kwargs.get("rate_cache"))
        return real_build_observations(*args, **kwargs)

    with patch.object(preview_dispatch, "_build_observations", _spy):
        result = _run(rate_cache=None)

    assert result.status == "definite", f"expected definite, got {result.status!r}"
    assert captured, "expected the include_observations fetch to call _build_observations"
    assert all(c is None for c in captured)
