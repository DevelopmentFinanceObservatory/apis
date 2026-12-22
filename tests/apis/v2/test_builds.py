"""`dfo_apis.v2.builds.admit`: the refusals of a build before it runs."""

from __future__ import annotations

import pytest

from dfo_apis.datasets.doors.worker.v2_jobs import ANONYMOUS_ROWS
from dfo_apis.datasets.serving.operations.jobs import DERIVE_INPUTS_MAX
from dfo_apis.v2.builds import admit
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.contract import input_bounds
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate


def test_an_anonymous_background_build_is_refused_with_the_builds_scope_challenge():
    with pytest.raises(ProblemError, match="unauthenticated") as refused:
        admit(
            Estimate(rows=1, requests=1),
            caller=V2Caller(Tier.ANONYMOUS, "ip:" + "c" * 32),
            priority="background",
        )
    assert refused.value.headers == {
        "WWW-Authenticate": 'Bearer realm="dfo", error="insufficient_scope", scope="builds"'
    }


def test_an_anonymous_build_over_the_rows_cap_is_refused_with_the_builds_scope_challenge():
    with pytest.raises(ProblemError, match="unauthenticated") as refused:
        admit(
            Estimate(rows=ANONYMOUS_ROWS + 1, requests=1),
            caller=V2Caller(Tier.ANONYMOUS, "ip:" + "c" * 32),
            priority="foreground",
        )
    assert refused.value.headers == {
        "WWW-Authenticate": 'Bearer realm="dfo", error="insufficient_scope", scope="builds"'
    }


def test_the_queue_limit_is_sized_by_the_contracts_bound_on_inputs():
    assert input_bounds()["derive_inputs"] == DERIVE_INPUTS_MAX
