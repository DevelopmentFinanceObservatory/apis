"""Live smoke test for `GraphClient.currency_units`. Needs `SEARCH_GRAPH_BASE`, and
`SEARCH_GRAPH_TOKEN` behind a WAF.
"""

from __future__ import annotations

import os

import pytest

from dfo_data_tools.datacommons.graph.client import GraphClient

_GRAPH_BASE = os.environ.get("SEARCH_GRAPH_BASE")

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not _GRAPH_BASE, reason="set SEARCH_GRAPH_BASE to run the currency_units live test"
    ),
]


def test_currency_units_dev_returns_a_large_verified_roster():
    client = GraphClient(
        base_url=f"{_GRAPH_BASE}/core/api", token=os.environ.get("SEARCH_GRAPH_TOKEN")
    )
    try:
        result = client.currency_units()
    finally:
        client.close()

    print(f"currency_units() returned {len(result)} currency units")
    assert len(result) >= 270
    assert result.get("CurrencyUSD") == "USD"
    assert all(len(code) == 3 and code.isalpha() and code.isupper() for code in result.values()), (
        "every ISO code must be three upper-case letters"
    )
