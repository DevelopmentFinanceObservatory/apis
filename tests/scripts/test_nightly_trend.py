"""Trend comparisons over single-trial apis-search nightly records."""

from datetime import UTC, datetime

import pytest
from dfo_evals.records import CaseResult, CheckResult, FaultClass, Run, RunManifest, Verdict
from dfo_evals.summary import TrialOutcome

from scripts.nightly_trend import History, case_outcome, known_failures, report, run_paths
from search.eval.cases import CHECK_NAMES, cases_in_tier, load_case_files
from search.eval.corpus_dataset import corpus_dataset, corpus_digest

PASS = TrialOutcome.PASS
FAIL = TrialOutcome.FAIL
EXCLUDED = TrialOutcome.EXCLUDED


def baseline() -> History:
    return History(
        digest="one",
        schedule="daily",
        runs={f"nightly-{day:02d}": {str(i): PASS for i in range(50)} for day in range(1, 16)},
    )


def test_two_percentage_point_drop_is_allowed_but_more_is_flagged():
    history = baseline()
    today = history.runs["nightly-15"]
    today["0"] = FAIL
    assert not report(history)[1]
    today["1"] = FAIL
    summary, regression = report(history)
    assert regression
    assert "96.00%" in summary
    assert "100.00%" in summary


def test_streak_uses_the_preceding_fourteen_for_reliability():
    history = baseline()
    for day in (13, 14, 15):
        history.runs[f"nightly-{day}"]["0"] = FAIL
    summary, regression = report(history)
    assert regression
    assert "Three consecutive failures" in summary
    assert "| `0` | 78.57% | 14 | fail |" in summary
    history.runs["nightly-01"]["0"] = FAIL
    assert not report(history)[1]


def test_infra_does_not_count_as_a_pass_or_failure_and_interrupts_a_streak():
    history = baseline()
    history.runs["nightly-13"]["0"] = FAIL
    history.runs["nightly-14"]["0"] = EXCLUDED
    history.runs["nightly-15"]["0"] = FAIL
    summary, regression = report(history)
    assert not regression
    assert "| `0` | 84.62% | 13 | fail |" in summary


@pytest.mark.parametrize(("digest", "schedule"), [("two", "daily"), ("one", "weekly")])
def test_changed_digest_or_schedule_restarts_history_without_caching_details(digest, schedule):
    history = baseline()
    now = datetime.now(UTC)
    run = Run(
        manifest=RunManifest(
            suite="apis-search",
            run_id="nightly-16",
            started_at=now,
            finished_at=now,
            revision="dev",
            environment={},
            dataset_digest=digest,
            headline_check="answer",
        ),
        results=(
            CaseResult(
                case_id="known",
                trial=1,
                input_digest="secret",
                duration_s=1,
                cost_usd=None,
                checks=(
                    CheckResult(name="answer", verdict=Verdict.PASS),
                    CheckResult(name="task_outcome", verdict=Verdict.FAIL, detail="secret"),
                ),
            ),
            CaseResult(
                case_id="missing",
                trial=1,
                input_digest="secret",
                duration_s=1,
                cost_usd=None,
                fault=FaultClass.INFRA,
                checks=(),
            ),
        ),
    )
    history.append(run, schedule=schedule)
    assert history.runs == {"nightly-16": {"known": PASS, "missing": EXCLUDED}}
    assert "secret" not in history.model_dump_json()
    assert "pending" in report(history)[0]


def _run_of(tier: str, digest: str) -> Run:
    now = datetime.now(UTC)
    return Run(
        manifest=RunManifest(
            suite="apis-search",
            run_id=f"nightly-{tier}-16",
            started_at=now,
            finished_at=now,
            revision="dev",
            environment={"tier": tier},
            dataset_digest=digest,
            headline_check="answer",
        ),
        results=(
            CaseResult(
                case_id="known",
                trial=1,
                input_digest="d",
                duration_s=1,
                cost_usd=None,
                checks=(CheckResult(name="answer", verdict=Verdict.PASS),),
            ),
        ),
    )


@pytest.mark.parametrize("tier", ["core", "full"])
def test_known_failures_are_counted_against_the_corpus_of_the_run_s_tier(tier):
    files = load_case_files()
    digest = corpus_digest(
        corpus_dataset(cases_in_tier(files, tier), implemented_checks=CHECK_NAMES)
    )
    other = "full" if tier == "core" else "core"

    assert known_failures(_run_of(tier, digest)).startswith("Known checks failing today")
    assert "unavailable" in known_failures(_run_of(other, digest))


def test_a_tier_s_trend_reads_only_that_tier_s_runs(tmp_path):
    names = ["nightly-20261201T0417Z", "nightly-core-20261216T0417Z", "nightly-full-20261220T0417Z"]
    paths = [tmp_path / name for name in names]

    assert run_paths(paths, schedule="core") == [paths[1]]
    assert run_paths(paths, schedule="full") == [paths[2]]
    assert run_paths(paths, schedule="local") == paths


@pytest.mark.parametrize(
    ("answer", "stability", "detail", "outcome"),
    [
        ("fail", "fail", "answer passed 2 of 3 samples; unstable: entities, answer", PASS),
        # Every sample failed `answer`; only another check varied.
        ("fail", "fail", "answer passed 0 of 3 samples; unstable: warnings", FAIL),
        ("fail", "pass", "answer passed 0 of 3 samples", FAIL),
        # The first sample's `answer` was unverifiable, so nothing reads as unstable.
        ("fail", "pass", "answer passed 2 of 3 samples", PASS),
        ("fail", "fail", "answer passed 2 of 3 samples; unstable: measure", PASS),
        ("fail", "n/a", None, FAIL),
        ("pass", "fail", "answer passed 2 of 3 samples; unstable: answer", PASS),
    ],
)
def test_an_answer_that_passed_on_a_later_sample_is_no_failure(answer, stability, detail, outcome):
    result = CaseResult(
        case_id="ken",
        trial=1,
        input_digest="sha256:x",
        checks=(
            CheckResult(name="answer", verdict=answer),
            CheckResult(name="stability", verdict=stability, detail=detail),
        ),
        fault=None,
        duration_s=1.0,
        cost_usd=None,
    )
    assert case_outcome(result) is outcome


def test_a_night_that_recovered_does_not_stop_a_later_streak():
    history = baseline()
    history.runs["nightly-12"]["0"] = PASS  # Failed first, passed on a later sample.
    for day in (13, 14, 15):
        history.runs[f"nightly-{day}"]["0"] = FAIL
    assert "Three consecutive failures" in report(history)[0]
