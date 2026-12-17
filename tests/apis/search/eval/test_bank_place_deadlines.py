"""A recovered alternate or late response must not make a recording usable."""

from concurrent.futures import Future
from time import monotonic
from unittest.mock import patch

import httpx
import pytest

from dfo_apis.search.eval.run.bank import CASE_SECONDS, READ_SECONDS, Bank, BankError, data_reads
from dfo_apis.search.resolve.parts import pipeline_phases
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.materialise.reads import default_presence, place_scope
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from tests.data_tools.materialise._scope_availability import ScopeAvailability


@pytest.mark.parametrize("target", ["listing", "node"])
def test_failed_consulted_read_stays_fatal_when_search_recovers(tmp_path, target):
    bank = Bank(tmp_path / "scopes.gz", recording=True)
    availability = ScopeAvailability(data=[("A", "a")])
    with (
        patch.object(httpx.HTTPTransport, "handle_request", return_value=httpx.Response(404)),
        data_reads(bank),
        GraphClient(
            base_url="https://graph.invalid", generation=FakeGeneration(token="test")
        ) as client,
    ):

        def read():
            default_presence.read_default_presence(
                graph=client, availability=availability, stat_vars=["A"], consulted=["A"]
            )

        with pytest.raises(BankError, match="incomplete place"):
            if target == "listing":
                with patch.object(
                    availability, "availability_values", side_effect=GraphReadError("bad")
                ):
                    read()
            else:
                read()
    with pytest.raises(BankError, match="incomplete place"):
        bank.save()


def test_mixed_check_uses_absolute_deadline_while_probe_is_queued(tmp_path):
    bank = Bank(tmp_path / "scopes.gz", recording=True)
    queued = Future()
    bound = monotonic() + 10

    def blocked(*, timeout):
        assert timeout <= 10
        raise TimeoutError

    with (
        data_reads(bank),
        GraphClient(base_url="https://graph.invalid") as client,
        patch.object(place_scope.check_pool, "submit", return_value=queued),
        patch.object(queued, "result", side_effect=blocked),
        patch.object(place_scope, "graph_places", return_value=frozenset({"a"})),
        pytest.raises(BankError, match="incomplete place node check"),
    ):
        default_presence.check_lists(
            {"A": ["a"], "B": ["b"]},
            consulted=["A"],
            tolerant=True,
            graph=client,
            key=place_scope.ChecksKey("stamp", "test"),
            deadline=bound,
        )
    assert queued.cancelled()


def test_trickling_capture_cannot_cross_the_request_deadline(tmp_path):
    bank = Bank(tmp_path / "reads.gz", recording=True)
    now = [0]

    class Slow(httpx.SyncByteStream):
        def __iter__(self):
            yield b"start"
            now[0] = 11
            yield b"late"
            pytest.fail("read continued after its deadline")

    response = httpx.Response(200, stream=Slow())
    with (
        request_deadline(10),
        patch("dfo_apis.search.eval.run.bank.time.monotonic", side_effect=lambda: now[0]),
        pytest.raises(BankError, match="capture deadline"),
    ):
        bank.upstream(httpx.Request("GET", "https://graph.invalid"), lambda: response)
    assert response.is_closed
    with pytest.raises(BankError, match="capture deadline"):
        bank.save()


def test_watchdog_fires_before_optional_pass_cutoffs():
    assert READ_SECONDS - pipeline_phases._UN_PASS_RESERVE_S > CASE_SECONDS
