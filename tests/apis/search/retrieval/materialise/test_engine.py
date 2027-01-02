from __future__ import annotations

import pytest

from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.retrieval.materialise.results import Materialised
from tests.apis.search.support._harness import make_request, offline_resolve

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_standard_empty_materialised_returns_no_data(monkeypatch):
    def _fake_materialise(*_args, **_kwargs):
        return Materialised(sv_dcids=[], has_data=False, coverage=CoverageBare(has_data=False))

    monkeypatch.setattr("search.engine.region.materialise_step.materialise", _fake_materialise)
    result = offline_resolve(make_request("fertility rate in Kenya"))
    assert result.status == "no_data"
    part = result.parts[0]
    assert part.status == "no_data"
    assert part.no_data.reason == "no_observations"
