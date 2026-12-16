"""An external approval change invalidates a tree-only success record."""

import pytest

from tests.ci.test_passed_tree import _JOBS, _LOOKUP, passed_tree


def test_external_bank_forces_test_shards(monkeypatch):
    assert _JOBS[_LOOKUP]["env"]["SEARCH_BANK_SHA256"] == "${{ vars.SEARCH_BANK_SHA256 }}"
    for key in ("REPO", "REPO_ID", "DEFAULT_BRANCH", "RUN_ATTEMPT"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("SEARCH_BANK_SHA256", "a" * 64)
    monkeypatch.setattr(passed_tree, "_head_tree", lambda: "tree")
    output = []
    monkeypatch.setattr(passed_tree, "_emit", output.append)
    monkeypatch.setattr(passed_tree, "_gh", lambda *args: pytest.fail("unexpected tree lookup"))
    assert passed_tree.lookup() == 0
    assert output == ["tree=tree", "passed=false"]
