"""`run_record.eval_commit`: the commit of the eval code that scores a run."""

from __future__ import annotations

import subprocess

import pytest

from search.eval import run_record
from search.eval.run_record import eval_commit

_SHA = "0123456789abcdef0123456789abcdef01234567"


def test_ci_names_github_sha(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_SHA", _SHA.upper())
    monkeypatch.setattr(run_record, "_git", lambda *_: pytest.fail("CI reads no checkout"))

    assert eval_commit() == _SHA


def test_ci_without_a_sha_is_unknown(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.delenv("GITHUB_SHA", raising=False)

    assert eval_commit() == "unknown"


@pytest.mark.parametrize(
    ("status", "expected"),
    [("", _SHA), (" M src/search/eval/sync.py\n", f"{_SHA}+dirty")],
    ids=["clean", "dirty"],
)
def test_a_checkout_names_its_head(monkeypatch: pytest.MonkeyPatch, status, expected):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    answers = {"rev-parse": f"{_SHA}\n", "status": status}
    monkeypatch.setattr(run_record, "_git", lambda command, *_: answers[command])

    assert eval_commit() == expected


@pytest.mark.parametrize(
    "error", [FileNotFoundError("git"), subprocess.CalledProcessError(128, "git")]
)
def test_no_checkout_is_unknown(monkeypatch: pytest.MonkeyPatch, error):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    def fail(*_: str) -> str:
        raise error

    monkeypatch.setattr(run_record, "_git", fail)

    assert eval_commit() == "unknown"


def test_this_checkout_names_a_commit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    assert eval_commit().removesuffix("+dirty") != "unknown"
