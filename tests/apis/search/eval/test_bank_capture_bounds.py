"""Recording stops on a refusal or a caller deadline, including work on the settle pool."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

import httpx
import pytest

from dfo_apis.search.eval.run.bank import Bank, BankError, data_reads
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.materialise.reads import default_presence
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from tests.data_tools.materialise._scope_availability import ScopeAvailability


@pytest.mark.parametrize(("path", "read"), [("/data", False), ("/v2/observation", True)])
def test_broken_refusal_cannot_be_retried(tmp_path, path, read):
    bank = Bank(tmp_path / "reads.gz", recording=True)
    attempted = Event()

    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            attempted.set()
            raise httpx.ReadError("closed")
            yield  # pragma: no cover

    denied = httpx.Response(403, headers={"content-type": "text/html"}, stream=Broken())
    fetch = Mock(side_effect=[denied, httpx.Response(200)])
    with pytest.raises(BankError, match="HTTP 403"):
        bank.upstream(httpx.Request("GET", "https://graph.invalid" + path), fetch)
    assert attempted.is_set() is read
    assert denied.is_closed
    assert fetch.call_count == 1
    with pytest.raises(BankError):
        bank.save()


def test_detached_listing_uses_its_own_settle_deadline(tmp_path):
    bank = Bank(tmp_path / "reads.gz", recording=True)
    availability = ScopeAvailability(data=[])
    observed = []

    def listing(**kwargs):
        observed.append((bounded_deadline(None), kwargs["deadline"]))
        raise TimeoutError

    with (
        data_reads(bank),
        patch.object(availability, "availability_values", side_effect=listing),
        GraphClient(
            base_url="https://graph.invalid", generation=FakeGeneration(token="test")
        ) as client,
        request_deadline(monotonic() + 300),
        pytest.raises(BankError, match="incomplete place listing"),
    ):
        default_presence.read_default_presence(
            graph=client, availability=availability, stat_vars=["A"], consulted=[]
        )
    assert len(observed) == 1
    actual, expected = observed[0]
    assert actual == expected
    assert actual is not None and actual <= monotonic() + default_presence.SETTLE_DEADLINE_SECONDS


def test_duplicate_read_wait_has_its_own_deadline(tmp_path):
    bank = Bank(tmp_path / "reads.gz", recording=True)
    request = httpx.Request("GET", "https://graph.invalid")
    entered = Event()
    release = Event()

    def blocking():
        entered.set()
        assert release.wait(5)
        return httpx.Response(200)

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(bank.upstream, request, blocking)
        try:
            assert entered.wait(5)
            with (
                request_deadline(monotonic() + 0.05),
                pytest.raises(BankError, match="capture deadline"),
            ):
                bank.upstream(request, lambda: pytest.fail("duplicate fetch"))
        finally:
            release.set()
        assert first.result().status_code == 200
    with pytest.raises(BankError, match="capture deadline"):
        bank.save()
