"""Only a completed live read can enter the bank."""

from unittest.mock import Mock, patch

import httpx
import pytest

from dfo_apis.search.eval.run.bank import Bank, BankError


def test_repeated_server_error_is_fatal(tmp_path):
    bank = Bank(tmp_path / "reads", recording=True)
    fetch = Mock(side_effect=lambda: httpx.Response(500))
    with (
        patch("dfo_apis.search.eval.run.bank.time.sleep"),
        pytest.raises(BankError, match="HTTP 500"),
    ):
        bank.upstream(httpx.Request("GET", "https://graph.test"), fetch)
    assert fetch.call_count == 3
    with pytest.raises(BankError):
        bank.save()


def test_only_success_is_remembered(tmp_path):
    bank = Bank(tmp_path / "reads", recording=True)
    fetch = Mock(
        side_effect=[
            httpx.Response(500),
            httpx.ReadTimeout("timeout"),
            httpx.Response(200, content=b"ok"),
        ]
    )
    request = httpx.Request("GET", "https://graph.test")
    with patch("dfo_apis.search.eval.run.bank.time.sleep"):
        assert bank.upstream(request, fetch).read() == b"ok"
        assert bank.upstream(request, fetch).read() == b"ok"
    assert fetch.call_count == 3
    bank.save()
