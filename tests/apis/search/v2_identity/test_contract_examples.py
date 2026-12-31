"""The contract's answer examples, and the mock world R01's datasets they reach, are what the
offline `/v2` app serves (`scripts/contract_examples.py`), and every action they hold answers a
documented status with a valid body on that app."""

from __future__ import annotations

import pytest

from scripts import contract_examples


def test_the_examples_are_the_answers_the_offline_app_serves(
    monkeypatch: pytest.MonkeyPatch, search_settings
):
    # `main` sets the flag this process already runs with; the patch restores the environment.
    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    monkeypatch.setenv("SEARCH_RELATED_MEASURES_TIMEOUT_S", "30")
    search_settings(related_measures_timeout_s=30.0)
    assert contract_examples.main(["--check"]) == 0
