"""`scripts/eval_compare_runs.py` over run records written to a temporary directory."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from dfo_evals.records import CaseResult, CheckResult, FaultClass, Run, write_run

import scripts.eval_compare_runs as m
from search.eval.run_record import (
    CATALOGUE_KEY,
    EVAL_COMMIT_KEY,
    GRAPH_RELEASE_KEY,
    SKIP_CACHE_KEY,
    record_manifest,
)
from search.eval.sampling import NIGHTLY_SAMPLING, SAMPLING_KEY

_STARTED = datetime(2026, 12, 9, 4, 17, tzinfo=UTC)
_NIGHTLY_ENV = {
    "url": "http://app",
    SAMPLING_KEY: NIGHTLY_SAMPLING,
    SKIP_CACHE_KEY: "true",
    GRAPH_RELEASE_KEY: "r-1",
    CATALOGUE_KEY: "c-1",
    EVAL_COMMIT_KEY: "a" * 40,
}


def _result(
    case_id: str,
    *,
    answer: str = "pass",
    entities: str | None = None,
    stability: str = "n/a",
    digest: str = "sha256:x",
    fault: FaultClass | None = None,
) -> CaseResult:
    checks = [CheckResult(name="answer", verdict=answer)]
    if entities is not None:
        checks.append(CheckResult(name="entities", verdict=entities))
    checks.append(CheckResult(name="stability", verdict=stability))
    return CaseResult(
        case_id=case_id,
        trial=1,
        input_digest=digest,
        checks=tuple(checks),
        fault=fault,
        duration_s=1.0,
        cost_usd=None,
    )


def _write(
    root: Path,
    run_id: str,
    results: list[CaseResult],
    *,
    revision: str = "abc",
    environment: dict[str, str] | None = None,
    digest: str = "sha256:corpus",
) -> str:
    manifest = record_manifest(
        run_id=run_id,
        started_at=_STARTED,
        finished_at=_STARTED,
        revision=revision,
        environment=_NIGHTLY_ENV if environment is None else environment,
        dataset_digest=digest,
    )
    return str(write_run(root=root, run=Run(manifest=manifest, results=tuple(results))))


def test_an_aa_pair_reports_flips_and_moves(tmp_path, capsys):
    a = _write(
        tmp_path,
        "a",
        [
            _result("steady", entities="pass"),
            _result("flips", answer="fail", entities="fail"),
            _result("wobbles"),
            _result("only-a"),
            _result("new-input"),
            _result("lost", fault=FaultClass.INFRA),
        ],
    )
    b = _write(
        tmp_path,
        "b",
        [
            _result("steady", entities="n/a"),
            _result("flips", entities="pass"),
            _result("wobbles", answer="fail", stability="fail"),
            _result("only-b"),
            _result("new-input", digest="sha256:y"),
            _result("lost", answer="fail"),
        ],
    )

    assert m.main([a, b]) == 0

    out = capsys.readouterr().out
    assert "4 paired cases; 1 only in A; 1 only in B; 1 with a changed input" in out
    lines = out.splitlines()
    table = lines.index("check            flipped / paired   rate")
    # The headline check first; `lost` has an infra fault in A, so it pairs on no check.
    assert lines[table + 1].split() == ["answer", "2", "/", "3", "66.7%"]
    assert lines[table + 2].split() == ["entities", "1", "/", "2", "50.0%"]
    assert "stability" not in lines[table + 3]
    assert "  flips: fail -> pass" in out
    assert "  wobbles: pass -> fail" in out
    assert "  pass -> unstable: 1" in out
    assert "  wobbles: pass -> unstable" in out
    assert "  lost: infra -> fail" in out


@pytest.mark.parametrize(
    ("b_kwargs", "args", "reason"),
    [
        ({"revision": "def"}, [], "revisions differ"),
        ({"revision": "unknown"}, [], "revisions differ or are unknown"),
        (
            {"environment": {**_NIGHTLY_ENV, GRAPH_RELEASE_KEY: "r-2"}},
            ["--allow-revision-change"],
            "graph releases differ",
        ),
        (
            {"environment": {k: v for k, v in _NIGHTLY_ENV.items() if k != GRAPH_RELEASE_KEY}},
            [],
            "graph releases differ or are missing",
        ),
        (
            {"environment": {**_NIGHTLY_ENV, CATALOGUE_KEY: "c-2"}},
            ["--allow-revision-change"],
            "origin catalogues differ",
        ),
        (
            {"environment": {k: v for k, v in _NIGHTLY_ENV.items() if k != CATALOGUE_KEY}},
            [],
            "origin catalogues differ or are missing",
        ),
        ({"environment": {**_NIGHTLY_ENV, SKIP_CACHE_KEY: "false"}}, [], "caches differently"),
        ({"environment": {"url": "http://app", "samples": "1"}}, [], "nightly's policy"),
        ({"digest": "sha256:other"}, [], "dataset digests differ"),
        (
            {"environment": {**_NIGHTLY_ENV, "extensions_cut": "2"}},
            [],
            "judged 2 cases on their first round past the extension cutoff",
        ),
        (
            {"environment": {**_NIGHTLY_ENV, "tier": "core"}, "digest": "sha256:core"},
            ["--allow-corpus-change"],
            "run A is a full run and run B a core run",
        ),
        ({"environment": {**_NIGHTLY_ENV, EVAL_COMMIT_KEY: "b" * 40}}, [], "eval commits differ"),
        ({"environment": {**_NIGHTLY_ENV, EVAL_COMMIT_KEY: "unknown"}}, [], "or are unknown"),
        (
            {"environment": {**_NIGHTLY_ENV, EVAL_COMMIT_KEY: "a" * 40 + "+dirty"}},
            [],
            "eval commits differ",
        ),
        (
            {"environment": {k: v for k, v in _NIGHTLY_ENV.items() if k != EVAL_COMMIT_KEY}},
            [],
            "eval commits differ",
        ),
    ],
)
def test_a_pair_that_is_not_noise_is_refused(tmp_path, capsys, b_kwargs, args, reason):
    a = _write(tmp_path, "a", [_result("c")])
    b = _write(tmp_path, "b", [_result("c")], **b_kwargs)

    assert m.main([a, b, *args]) == 2

    captured = capsys.readouterr()
    assert reason in captured.err
    assert captured.out == ""


@pytest.mark.parametrize(
    ("b_kwargs", "args"),
    [
        ({"revision": "def"}, ["--allow-revision-change"]),
        ({"revision": "unknown"}, ["--allow-revision-change"]),
        ({"digest": "sha256:other"}, ["--allow-corpus-change"]),
        ({"environment": {**_NIGHTLY_ENV, EVAL_COMMIT_KEY: "b" * 40}}, ["--allow-eval-change"]),
        ({"environment": {**_NIGHTLY_ENV, EVAL_COMMIT_KEY: "unknown"}}, ["--allow-eval-change"]),
    ],
)
def test_the_flags_allow_a_changed_revision_or_corpus(tmp_path, b_kwargs, args):
    a = _write(tmp_path, "a", [_result("c")])
    b = _write(tmp_path, "b", [_result("c")], **b_kwargs)

    assert m.main([a, b, *args]) == 0
