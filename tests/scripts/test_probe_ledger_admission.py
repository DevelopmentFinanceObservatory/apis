"""The ledger probe records every mint, including one whose request raises something other than
an `httpx.HTTPError`, and reports the Studio mint as the Studio one."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import httpx
import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def test_a_mint_that_raises_is_recorded_and_the_summary_names_the_studio_mint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The script imports its sibling `bench_datasets` as a top-level module.
    monkeypatch.syspath_prepend(str(_SCRIPTS))
    monkeypatch.delitem(sys.modules, "bench_datasets", raising=False)
    m = importlib.import_module("scripts.probe_ledger_admission")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers.get("x-dfo-caller"):
            return httpx.Response(200, json={"trace": {"served_from": "materialise"}})
        raise ValueError("not an httpx error")

    client = httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handler))

    report = m.run_probe(client, principal="secret", seed=1, studio_delay=0)

    summary = report["summary"]
    assert isinstance(summary, dict)
    assert summary["studio"]["caller"] == "studio"
    assert summary["studio"]["status"] == 200
    assert len(report["mints"]) == 7
    assert all(mint["status"] is None for mint in report["mints"] if mint["caller"] == "outside")
