"""Read scheduled apis-search records from a single schedule.

Run `python -m scripts.nightly_trend ROOT` on a local copy of the scheduled
nightly records under ROOT/apis-search. CI supplies only today's record and
carries forward the last 14 sets of verdicts, one history per tier, with the
tier as its `--schedule`. Locally, `--schedule core` or `--schedule full` reads
only that tier's runs (`nightly-<tier>-*`); any other label reads every
`nightly-*` run, which mixes the tiers. Raw records stay private.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import get_args

from dfo_evals.records import CaseResult, Run, Verdict, iter_runs, read_run
from dfo_evals.summary import TrialOutcome, trial_outcome
from pydantic import BaseModel

from search.eval.cases import (
    CHECK_NAMES,
    CORE_TIER,
    FULL_TIER,
    Tier,
    cases_in_tier,
    load_case_files,
)
from search.eval.corpus_dataset import SUITE, corpus_dataset, corpus_digest
from search.eval.degradation import ModalAnswer, degradation_summary
from search.eval.stability_text import STABILITY_CHECK, recorded_answer_passes

ANSWER = "answer"
WINDOW = 14
MAX_DROP = Fraction(2, 100)
type Scores = dict[str, TrialOutcome]


class History(BaseModel):
    """Consecutive nights on one corpus and schedule, keyed by UTC nightly id."""

    digest: str
    schedule: str
    runs: dict[str, Scores]

    def append(self, run: Run, *, schedule: str) -> None:
        manifest = run.manifest
        if manifest.suite != SUITE or manifest.headline_check != ANSWER:
            raise ValueError("Expected an apis-search run scored by answer")
        if not run.results or any(result.trial != 1 for result in run.results):
            raise ValueError("Expected one trial per case")
        if self.digest != manifest.dataset_digest or self.schedule != schedule:
            self.digest = manifest.dataset_digest
            self.schedule = schedule
            self.runs.clear()
        # The answer verdict already omits only the checks marked as known
        # failures. A different failure on the same case still counts.
        scores = {result.case_id: case_outcome(result) for result in run.results}
        if self.runs and scores.keys() != next(iter(self.runs.values())).keys():
            raise ValueError("Case set changed without a change of corpus digest")
        self.runs[manifest.run_id] = scores
        self.runs = {key: self.runs[key] for key in sorted(self.runs)[-WINDOW - 1 :]}


def case_outcome(result: CaseResult) -> TrialOutcome:
    """The case's ``answer`` as the nightly judged it: the first sample's, or a pass when it
    failed there and passed on a later sample, since only a failure on every sample counts."""
    outcome = trial_outcome(result=result, headline_check=ANSWER)
    if outcome is TrialOutcome.FAIL and any(
        check.name == STABILITY_CHECK and recorded_answer_passes(check.detail)
        for check in result.checks
    ):
        return TrialOutcome.PASS
    return outcome


def pass_rate(scores: list[TrialOutcome]) -> Fraction | None:
    scored = len(scores) - scores.count(TrialOutcome.EXCLUDED)
    return Fraction(scores.count(TrialOutcome.PASS), scored) if scored else None


def percent(rate: Fraction | None) -> str:
    return f"{float(rate):.2%}" if rate is not None else "unscored"


def run_paths(paths: Iterable[Path], *, schedule: str) -> list[Path]:
    """The nightly runs a trend over ``schedule`` reads, in ``paths``'s order: a tier's own
    runs when ``schedule`` names a tier, else every nightly run."""
    prefix = f"nightly-{schedule}-" if schedule in get_args(Tier.__value__) else "nightly-"
    return [path for path in paths if path.name.startswith(prefix)]


def known_failures(run: Run) -> str:
    """Count failed checks marked known in the corpus that produced this run."""
    files = load_case_files()
    tier: Tier = CORE_TIER if run.manifest.environment.get("tier") == CORE_TIER else FULL_TIER
    dataset = corpus_dataset(cases_in_tier(files, tier), implemented_checks=CHECK_NAMES)
    if corpus_digest(dataset) != run.manifest.dataset_digest:
        return "Known check counts unavailable for this checkout's corpus."
    known = {
        case.id: case.known_failure.checks
        for cases in files.values()
        for case in cases
        if case.known_failure
    }
    failures = [
        f"`{result.case_id}/{check.name}`"
        for result in run.results
        for check in result.checks
        if check.name in known.get(result.case_id, ()) and check.verdict is Verdict.FAIL
    ]
    return f"Known checks failing today (excluded) — {len(failures)}. " + ", ".join(failures)


def report(history: History) -> tuple[str, bool]:
    """Compare today to the prior 14 nights. Show case rates through today."""
    runs = list(history.runs.values())
    today = runs[-1]
    rate = pass_rate(list(today.values()))
    previous = [pass_rate(list(run.values())) for run in runs[:-1]]
    baseline = [value for value in previous if value is not None]
    lines = [
        "## Nightly answer trend",
        "",
        f"Pass rate {percent(rate)}. Unscored cases {list(today.values()).count(TrialOutcome.EXCLUDED)}.",
    ]
    regression = False
    if len(baseline) == WINDOW and rate is not None:
        reference = median(baseline)
        regression = rate < reference - MAX_DROP
        lines.append(f"Prior 14-run median {percent(reference)}. Allowed drop 2 percentage points.")
        if regression:
            lines.append("**Pass rate below threshold.**")
    else:
        lines.append(f"Pass rate comparison pending. {len(baseline)}/14 prior runs scored.")

    rows = []
    streaks = []
    for case in sorted(today):
        outcomes = [run[case] for run in runs]
        recent = outcomes[-WINDOW:]
        scored = len(recent) - recent.count(TrialOutcome.EXCLUDED)
        rows.append(f"| `{case}` | {percent(pass_rate(recent))} | {scored} | {today[case]} |")
        if (
            len(outcomes) == WINDOW + 1
            and outcomes[:-1].count(TrialOutcome.PASS) >= 12
            and outcomes[-3:] == [TrialOutcome.FAIL] * 3
        ):
            streaks.append(f"`{case}`")
    if streaks:
        lines.append("**Three consecutive failures after ≥12/14 passes** — " + ", ".join(streaks))
    lines.extend(
        [
            "",
            f"<details><summary>Case rates over the latest {min(len(runs), WINDOW)} runs</summary>",
            "",
            "| Case | Pass rate | Scored | Latest |",
            "| --- | ---: | ---: | --- |",
            *rows,
            "",
            "</details>",
        ]
    )
    return "\n".join(lines), regression or bool(streaks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--schedule", default="local")
    parser.add_argument("--alert", action="store_true")
    args = parser.parse_args()
    history = History(digest="", schedule=args.schedule, runs={})
    if args.history and args.history.exists():
        history = History.model_validate_json(args.history.read_bytes())
    paths = run_paths(iter_runs(root=args.root, suite=SUITE), schedule=args.schedule)
    if not paths:
        parser.error("No complete nightly records")
    degradation = []
    for path in paths[-WINDOW - 1 :]:
        latest = read_run(path)
        if history.digest != latest.manifest.dataset_digest:
            degradation.clear()
        history.append(latest, schedule=args.schedule)
        # Older private records have no response tags. Never count them as healthy.
        tags = [tag for result in latest.results for tag in result.tags if tag in ModalAnswer]
        if len(tags) == len(latest.results):
            degradation.append(f"- `{latest.manifest.run_id}` {degradation_summary(tags)}")
    summary, regression = report(history)
    print(summary)
    print()
    for line in degradation:
        print(line)
    print(known_failures(latest))
    if args.history:
        history.runs = dict(list(history.runs.items())[-WINDOW:])
        args.history.write_text(history.model_dump_json(), encoding="utf-8")
    if regression and args.alert:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
