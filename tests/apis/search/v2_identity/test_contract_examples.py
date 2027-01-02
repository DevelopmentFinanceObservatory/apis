from __future__ import annotations

import pytest

from scripts import contract_examples


def test_the_examples_are_the_answers_the_offline_app_serves(
    monkeypatch: pytest.MonkeyPatch, search_settings
):
    # `main` sets the flag this process already runs with; the patch restores the environment.
    monkeypatch.setenv("SEARCH_RELATED_MEASURES_TIMEOUT_S", "30")
    search_settings(related_measures_timeout_s=30.0)
    assert contract_examples.main(["--check"]) == 0
