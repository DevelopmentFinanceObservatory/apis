"""A graph read past its deadline must never turn missing evidence into cached answers."""

import asyncio
from unittest.mock import MagicMock, patch

from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_apis.search.runtime.errors import GraphDeadlineFailure
from search.engine.region.phase_rank_bind import _read_denominators

# Whole answers compare equal only when each has its related measures, and a read past its
# deadline is dropped with no flag. A loaded runner can spend over the default second on it.
_RELATED_DEADLINE_S = 30.0


def test_a_lost_optional_denominator_read_is_kept_without_its_traceback():
    state = MagicMock()
    state.quantity_requirement.named = False
    failure = GraphDeadlineFailure("the graph read exceeded its deadline")
    with patch("search.engine.region.phase_rank_bind.read_denominators", side_effect=failure):
        asyncio.run(_read_denominators(state, []))
    assert state.denominator_read_failure is failure
    # A traceback would refer to the frame that holds the state.
    assert failure.__traceback__ is None


def test_a_read_its_budget_cuts_preserves_the_answer_and_bypasses_both_cache_layers(
    search_settings,
):
    from dfo_apis.search.runtime.response_cache import ResponseCache
    from tests.apis.search.test_response_cache_e2e import _buffered

    search_settings(related_measures_timeout_s=_RELATED_DEADLINE_S)

    async def capped(result, graph, *, deadline):
        with fail_open_reads("withheld re-read", budget_s=0):
            raise GraphDeadlineFailure("the graph read exceeded its deadline")
        return result

    clean, _ = _buffered(None)
    cache = ResponseCache()
    with patch("search.engine.region.pipeline.with_withheld_warning", side_effect=capped) as read:
        for _ in range(2):
            answer, done = _buffered(cache)
            assert answer == clean
            assert not done.degraded_leg and not done.timed_out
            assert not done.warnings
    assert read.await_count == 2
    assert cache.stats().entries == 0


def test_required_cut_before_fanout_is_retryable():
    from dfo_apis.search.runtime.errors import served_problem

    problem = served_problem(GraphDeadlineFailure("the graph read exceeded its deadline"))
    assert problem.status == 503
    assert problem.retryable
    assert problem.code == "service_unavailable"
