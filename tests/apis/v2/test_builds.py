"""`dfo_apis.v2.builds.admit`: the refusals of a build before it runs."""

from __future__ import annotations

import re

import pytest

from dfo_apis.datasets.doors.worker.v2_jobs import ANONYMOUS_REQUESTS, ANONYMOUS_ROWS
from dfo_apis.datasets.serving.builds.price_basis import DERIVE_DEPTH
from dfo_apis.datasets.serving.operations.jobs import (
    CALLER_QUEUED_MAX,
    CALLER_QUEUED_TOTAL_MAX,
    DERIVE_INPUTS_MAX,
    DERIVE_STEPS_MAX,
)
from dfo_apis.v2.builds import admit
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.contract import document, input_bounds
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


_GUEST = V2Caller(Tier.ANONYMOUS, "ip:" + "c" * 32)


def test_the_contract_states_the_anonymous_build_limits_and_admits_a_build_at_both():
    stated = document()["x-limits"]["anonymous"]["largest_build"]
    assert stated == {"rows": ANONYMOUS_ROWS, "source_requests": ANONYMOUS_REQUESTS}
    at_both = Estimate(rows=ANONYMOUS_ROWS, requests=ANONYMOUS_REQUESTS)
    assert admit(at_both, caller=_GUEST, priority="foreground") is None


@pytest.mark.parametrize(
    ("rows", "requests", "params"),
    [
        pytest.param(300_001, 150, {"rows_estimated": 300_001, "cap": 300_000}, id="rows"),
        pytest.param(300_000, 151, {"requests_estimated": 151, "requests_cap": 150}, id="requests"),
        pytest.param(
            300_001,
            151,
            {
                "rows_estimated": 300_001,
                "cap": 300_000,
                "requests_estimated": 151,
                "requests_cap": 150,
            },
            id="both",
        ),
    ],
)
def test_an_anonymous_build_over_a_cap_is_refused_naming_it_with_the_builds_scope_challenge(
    rows, requests, params
):
    with pytest.raises(ProblemError, match="unauthenticated") as refused:
        admit(Estimate(rows=rows, requests=requests), caller=_GUEST, priority="foreground")
    assert refused.value.params == params
    signed_in = V2Caller(Tier.SIGNED_IN, "user:" + "c" * 32)
    assert (
        admit(Estimate(rows=rows, requests=requests), caller=signed_in, priority="foreground")
        is None
    )
    assert refused.value.headers == {
        "WWW-Authenticate": 'Bearer realm="dfo", error="insufficient_scope", scope="builds"'
    }


def test_the_queue_limit_is_sized_by_the_contracts_bound_on_inputs():
    assert input_bounds()["derive_inputs"] == DERIVE_INPUTS_MAX
    assert input_bounds()["derive_steps"] == DERIVE_STEPS_MAX


def test_the_prices_of_a_calculation_are_read_as_deep_as_the_contract_lets_one_be():
    assert input_bounds()["derive_depth"] == DERIVE_DEPTH


def test_the_contract_states_both_limits_on_a_callers_queued_jobs():
    limits = document()["paths"]["/v2/datasets/{id}/versions"]["post"]["x-job-limits"]
    [stated] = re.findall(r"A caller may have [^.]*", limits)
    assert re.findall(r"\d+", stated) == [str(CALLER_QUEUED_MAX), str(CALLER_QUEUED_TOTAL_MAX)]
