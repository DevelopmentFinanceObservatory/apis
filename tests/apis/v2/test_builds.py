"""`dfo_apis.v2.builds`: the refusals of a build before it runs (`admit`), and the `build` limits a
request's job takes (`_job_for`)."""

from __future__ import annotations

import re
from datetime import date
from types import SimpleNamespace

import pytest

from dfo_apis.contract import document, largest_build
from dfo_apis.datasets.execution.v2_jobs import (
    ANONYMOUS_REQUESTS,
    ANONYMOUS_ROWS,
    CEILING_REQUESTS,
    CEILING_ROWS,
    TreeEstimate,
)
from dfo_apis.datasets.serving.operations.jobs import (
    CALLER_QUEUED_MAX,
    CALLER_QUEUED_TOTAL_MAX,
    CallerQueueFull,
)
from dfo_apis.v2 import builds
from dfo_apis.v2.builds import admit
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.ledger import BUILD_CLASS, CountExhausted, Window
from dfo_apis.v2.limits.minute import MinuteBuckets, RateLimited, minute_limit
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


@pytest.mark.parametrize("tier", [Tier.SIGNED_IN, Tier.FIRST_PARTY])
def test_the_largest_build_of_every_other_tier_is_the_ceiling_a_build_is_held_to(tier):
    """`ceiling_problem` takes no tier, so the contract states one ceiling for both."""
    assert largest_build(tier.value) == (CEILING_ROWS, CEILING_REQUESTS)


def test_an_anonymous_build_at_both_limits_is_admitted():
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


def test_the_contract_states_both_limits_on_a_callers_queued_jobs():
    limits = document()["paths"]["/v2/datasets/{id}/versions"]["post"]["x-job-limits"]
    [stated] = re.findall(r"A caller may have [^.]*", limits)
    assert re.findall(r"\d+", stated) == [str(CALLER_QUEUED_MAX), str(CALLER_QUEUED_TOTAL_MAX)]


_ACCOUNT = V2Caller(Tier.SIGNED_IN, "user:" + "c" * 32)


class _DailyBuilds:
    """A ledger holding one caller's daily count of builds."""

    def __init__(self, *, full: bool = False) -> None:
        self.count = 0
        self.full = full

    def take(self, caller, amount, *, metered_class):
        assert metered_class == BUILD_CLASS
        if self.full:
            raise CountExhausted(
                metered_class=metered_class, window=Window(limit=1, used=1, reset_seconds=60)
            )
        self.count += amount
        return date(2000, 1, 1)

    def give_back(self, caller, amount, *, day, metered_class):
        self.count -= amount


@pytest.mark.parametrize(
    ("live", "written", "daily_full", "tokens", "code", "started"),
    [
        pytest.param(None, True, False, 1, None, 1, id="inserted"),
        pytest.param(None, False, False, 1, None, 0, id="joined-at-the-insert"),
        pytest.param(
            None, CallerQueueFull(queued=4, limit=4), False, 1, "rate_limited", 0, id="queue-full"
        ),
        pytest.param(None, True, True, 1, "allowance_exhausted", 0, id="daily-limit"),
        pytest.param(None, True, False, 0, "rate_limited", 0, id="minute-limit"),
        pytest.param("live", True, False, 0, None, 0, id="joined-at-the-minute-limit"),
    ],
)
def test_only_a_request_that_inserts_a_job_uses_the_build_limits(
    monkeypatch, live, written, daily_full, tokens, code, started
):
    monkeypatch.setattr(builds, "_input_needs", lambda *_: ())
    monkeypatch.setattr(builds, "_dispatched", lambda _runtime, job, *, written: job)
    buckets, daily = MinuteBuckets(clock=lambda: 0), _DailyBuilds(full=daily_full)
    for _ in range(minute_limit(_ACCOUNT, BUILD_CLASS) - tokens):
        buckets.take(_ACCOUNT, BUILD_CLASS)

    def create_or_join(**_):
        if isinstance(written, Exception):
            raise written
        return SimpleNamespace(state="pending"), written

    runtime = SimpleNamespace(
        settings=SimpleNamespace(sync_budget_rows=1, sync_budget_requests=1, single_holder_bytes=1),
        definition_deps=lambda: SimpleNamespace(
            spec_reader=SimpleNamespace(read_definition=lambda _id: None)
        ),
        job_store=SimpleNamespace(
            join_live=lambda **_: live and (live, False), create_or_join=create_or_join
        ),
        build_rule="r",
        admission=Admission(
            caller_of=lambda _: _ACCOUNT,
            address_of=lambda _: _ACCOUNT,
            buckets=buckets,
            ledger=lambda: daily,
        ),
    )

    def request():
        return builds._job_for(
            runtime,
            dataset_id="ds_" + "0" * 32,
            mode="latest",
            cost=TreeEstimate(Estimate(rows=1, requests=1)),
            caller=_ACCOUNT,
            priority="background",
            wait_deadline=None,
            wait_declined=False,
        )

    if code is None:
        request()
    else:
        with pytest.raises(ProblemError) as refused:
            request()
        assert refused.value.code == code
    assert daily.count == started
    for _ in range(tokens - started):
        buckets.take(_ACCOUNT, BUILD_CLASS)
    with pytest.raises(RateLimited):
        buckets.check(_ACCOUNT, BUILD_CLASS)
