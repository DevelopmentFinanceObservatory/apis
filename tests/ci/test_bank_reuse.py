"""An external approval change invalidates a tree-only success record."""

import re

import pytest

from tests.ci.test_passed_tree import _JOBS, _LOOKUP, passed_tree


def test_ci_replays_only_a_bank_recorded_on_v2():
    """A bank of `/api` answers has settings of its own, and a v2 replay refuses it."""
    steps = [
        step
        for job in _JOBS.values()
        for step in job.get("steps", [])
        if "SEARCH_BANK" in str(step)
    ]
    settings = set(re.findall(r"vars\.(SEARCH_BANK\w*)", str(steps)))

    assert settings == {"SEARCH_BANK_V2_URL", "SEARCH_BANK_V2_SHA256"}
    assert [
        "--api-version 2" in step["run"] for step in steps if "bank_cli replay" in step["run"]
    ] == [True]


def test_external_bank_forces_test_shards(monkeypatch):
    assert _JOBS[_LOOKUP]["env"]["SEARCH_BANK_SHA256"] == "${{ vars.SEARCH_BANK_V2_SHA256 }}"
    for key in ("REPO", "REPO_ID", "BRANCH", "RUN_ATTEMPT"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("SEARCH_BANK_SHA256", "a" * 64)
    monkeypatch.setattr(passed_tree, "_head_tree", lambda: "tree")
    output = []
    monkeypatch.setattr(passed_tree, "_emit", output.append)
    monkeypatch.setattr(passed_tree, "_gh", lambda *args: pytest.fail("unexpected tree lookup"))
    assert passed_tree.lookup() == 0
    assert output == ["tree=tree", "passed=false"]
