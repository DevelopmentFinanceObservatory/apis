"""The terminal summary of a one-sided run, and the paired PR comment."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from search.eval.summary import (
    COMMENT_CAP,
    Delta,
    ReportError,
    _truncate,
    main,
    mcnemar_p,
    merge_reports,
    paired_delta,
    paired_markdown,
    pr_comment_markdown,
    single_markdown,
    single_text,
)


def _entry(verdict: str, *head: str, unstable: bool = False) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "head": [{"verdict": v, "detail": f"{v} detail", "infra": False} for v in head],
        "unstable": unstable,
        "fixed": False,
    }


def test_an_unreached_head_sample_reads_as_clean_and_renders_its_own_letter():
    """Every unreached head sample already fails ``disposition``, so a check unreached on
    every sample stays off the list; one unreached beside failures shows as ``~``."""
    checks = {
        "disposition": _entry("new_case_failure", "fail", "fail", "fail"),
        "measure": _entry("pass", "unreached", "unreached", "unreached"),
        "provenance": _entry("pass", "unreached", "fail", "fail", unstable=True),
    }
    case = {"file": "external", "query": "q", "checks": checks, "infra_errors": {}, "samples": {}}

    lines = single_text({"cases": {"c-1": case}, "exit_code": 1}).splitlines()

    rows = [line.split()[:5] for line in lines if line.startswith("  ") and "samples" not in line]
    assert rows == [
        ["FAIL", "disposition", "F", "F", "F"],
        ["unstable", "provenance", "~", "F", "F"],
    ]


def test_a_failed_sample_leads_the_detail_over_an_unreached_one():
    checks = {"measure": _entry("new_case_failure", "unreached", "fail", "fail")}
    case = {"file": "external", "query": "q", "checks": checks, "infra_errors": {}, "samples": {}}
    report = {"cases": {"c-1": case}, "exit_code": 1, "shard": None, "url": "u", "samples": 3}

    rows = [line for line in single_markdown(report).splitlines() if line.startswith("| `c-1`")]

    assert rows == ["| `c-1` | measure | ~ F F | fail detail |"]


# --- the PR comment -------------------------------------------------------------------

HEAD_SHA = "a" * 40
BASE_SHA = "b" * 40
RUN_URL = "https://github.com/o/r/actions/runs/1"


def _results(*verdicts: str) -> list[dict[str, Any]]:
    return [{"verdict": v, "detail": f"{v} detail", "infra": False} for v in verdicts]


def _check(verdict: str, **rounds: Sequence[str]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "verdict": verdict,
        "blocks": False,
        "unstable": False,
        "fixed": False,
        "degraded": False,
    }
    for round_, verdicts in rounds.items():
        entry[round_] = _results(*verdicts)
    return entry


def _case(
    movement: str,
    checks: dict[str, Any] | None = None,
    *,
    rate_pair: tuple[bool, bool] | None = None,
    issue: int | None = None,
    query: str = "aid to Afghanistan",
) -> dict[str, Any]:
    checks = checks or {"answer": _check("pass", head=["pass"], base_probe=["pass"])}
    samples = {
        round_: [{"trace_id": f"t-{round_}-{i}"} for i in range(len(entry[round_]))]
        for entry in checks.values()
        for round_ in ("head", "confirm_head", "base", "confirm_base", "base_probe")
        if round_ in entry
    }
    return {
        "file": "f",
        "query": query,
        "new_case": movement == "new",
        "known_failure": [],
        "known_failure_issue": issue,
        "movement": movement,
        "rate_pair": None if rate_pair is None else {"head": rate_pair[0], "base": rate_pair[1]},
        "samples": samples,
        "infra_errors": {},
        "checks": checks,
    }


def _report(cases: dict[str, Any], *, exit_code: int = 0, **extra: Any) -> dict[str, Any]:
    case_set = extra.pop(
        "case_set", {"deleted": [], "newly_ineligible": {}, "newly_known_failure": {}}
    )
    return {
        "mode": "paired",
        "samples": 3,
        "shard": "1",
        "head_url": "http://head",
        "base_url": "http://base",
        "base_ref": BASE_SHA,
        "head_sha": HEAD_SHA,
        "timeouts": 0,
        "base_corpus": {"loaded": True, "error": None},
        "exit_code": exit_code,
        "case_set": case_set,
        "cases": cases,
        **extra,
    }


def _regressed() -> dict[str, Any]:
    measure = _check(
        "regression",
        head=["fail", "fail", "fail"],
        confirm_head=["fail"],
        base=["pass", "pass", "pass"],
        confirm_base=["pass"],
    )
    return _case("regressed", {"measure": measure}, rate_pair=(False, True))


def _improved() -> dict[str, Any]:
    answer = _check(
        "pass",
        head=["pass", "pass", "pass"],
        confirm_head=["pass"],
        base_probe=["fail", "fail", "fail"],
        confirm_base=["fail"],
    )
    return _case("improved", {"answer": answer}, rate_pair=(True, False))


def _comment(report: dict[str, Any] | None, reasons: dict[int, str] | None = None) -> str:
    return pr_comment_markdown(report, run_url=RUN_URL, shards=4, reasons=reasons or {})


def test_merge_takes_the_worst_exit_code_and_unions_cases_and_case_set():
    one = _report(
        {"c-1": _case("unchanged")},
        exit_code=3,
        timeouts=2,
        case_set={
            "deleted": ["x"],
            "newly_ineligible": {"i-1": ["r"]},
            "newly_known_failure": {},
            "left_core": ["m-2"],
        },
    )
    two = _report(
        {"c-2": _case("regressed")},
        exit_code=1,
        timeouts=1,
        case_set={
            "deleted": ["a"],
            "newly_ineligible": {},
            "newly_known_failure": {"k": ["m"]},
            "left_core": ["m-1"],
        },
    )
    three = _report({"c-3": _case("unchanged")}, exit_code=0)

    merged = merge_reports([one, two, three])

    assert merged["exit_code"] == 1
    assert merge_reports([three, one])["exit_code"] == 3
    assert set(merged["cases"]) == {"c-1", "c-2", "c-3"}
    assert merged["timeouts"] == 3
    assert merged["shard"] is None
    assert merged["case_set"] == {
        "deleted": ["a", "x"],
        "newly_ineligible": {"i-1": ["r"]},
        "newly_known_failure": {"k": ["m"]},
        "left_core": ["m-1", "m-2"],
    }


def test_merge_refuses_a_case_in_two_shards():
    with pytest.raises(ReportError, match="c-1"):
        merge_reports([_report({"c-1": _case("unchanged")}), _report({"c-1": _case("new")})])


def test_merge_refuses_shards_against_different_bases():
    with pytest.raises(ReportError, match="different base refs"):
        merge_reports([_report({}), _report({}, base_ref="c" * 40)])


def test_paired_delta_matches_the_hand_computed_interval():
    """b=14, c=17, n=611: delta = 3/611, SE = sqrt(31 - 9/611)/611."""
    cases = {f"b{i}": _case("unchanged", rate_pair=(False, True)) for i in range(14)}
    cases |= {f"c{i}": _case("unchanged", rate_pair=(True, False)) for i in range(17)}
    cases |= {f"p{i}": _case("unchanged", rate_pair=(True, True)) for i in range(580)}
    cases["null"] = _case("new")

    delta = paired_delta(_report(cases))

    se = math.sqrt(31 - 9 / 611) / 611
    assert (delta.b, delta.c, delta.n) == (14, 17, 611)
    assert delta.delta == pytest.approx(0.00491, abs=1e-5)
    assert delta.low == pytest.approx(3 / 611 - 1.96 * se)
    assert delta.high == pytest.approx(3 / 611 + 1.96 * se)
    assert round(delta.low * 100, 1) == -1.3
    assert round(delta.high * 100, 1) == 2.3
    assert not delta.measurable


def test_paired_delta_with_no_comparable_case_is_zero():
    delta = paired_delta(_report({"c-1": _case("new")}))

    assert delta == Delta(
        b=0, c=0, n=0, both=0, delta=0.0, low=0.0, high=0.0, p=1.0, measurable=False
    )


def test_a_one_sided_shift_does_not_span_zero():
    cases = {f"c{i}": _case("unchanged", rate_pair=(True, False)) for i in range(20)}
    cases |= {f"p{i}": _case("unchanged", rate_pair=(True, True)) for i in range(80)}

    delta = paired_delta(_report(cases))

    assert delta.low > 0
    assert delta.measurable


def test_regressed_comment_leads_with_the_marker_and_lists_the_case():
    report = _report(
        {"dq-1": _regressed(), "dq-2": _improved(), "dq-3": _case("unchanged")}, exit_code=1
    )

    text = _comment(report)
    lines = text.splitlines()

    assert lines[0] == f"<!-- eval-gate-report head={HEAD_SHA} -->"
    assert lines[1] == "## Search eval: ⚠️ 1 regression · 1 improved"
    assert "Commit `aaaaaaa` vs `dev` @ `bbbbbbb` · 2 comparable cases" in text
    assert "| `dq-1` | aid to Afghanistan | measure | P P P · P | F F F · F | `t-head-0` |" in lines
    assert "- `dq-2` (aid to Afghanistan): base F F F · F, PR P P P · P" in lines
    assert "does not block the merge" in text
    assert "`eval-gate-1` to `eval-gate-4`" in text


def test_improved_only_comment():
    text = _comment(_report({"dq-2": _improved()}))

    assert text.splitlines()[1] == "## Search eval: ✅ 1 improved"
    assert "### Improved (1)" in text
    assert "### Regressions" not in text


@pytest.mark.parametrize(("tier", "noted"), [("core", True), (None, False)])
def test_a_core_run_says_the_nightly_covers_the_rest(tier, noted):
    text = _comment(_report({"dq-2": _improved()}, tier=tier))

    assert ("This run covers the core cases;" in text) is noted
    assert ("`run-eval-full`" in text) is noted


def test_a_core_run_counts_the_cases_it_ran_because_the_pr_changed_them():
    cases = {
        "core-new": {**_case("new"), "tier": "core"},
        "full-new": {**_case("new"), "tier": "full"},
        "full-new-2": {**_case("new"), "tier": "full"},
        "full-old": {**_case("unchanged"), "tier": "full"},
        "full-dropped": {
            **_case("unchanged"),
            "tier": "full",
            "dropped_known_failure": ["entities"],
        },
    }
    text = _comment(_report(cases, tier="core"))

    assert (
        "covers the core cases, plus 3 cases outside it that this PR adds, changes or makes eligible;"
        in text
    )


def test_no_change_comment_says_so_and_reports_the_interval():
    cases = {f"p{i}": _case("unchanged", rate_pair=(True, True)) for i in range(10)}
    cases["u"] = _case(
        "unstable",
        {"answer": _check("unstable", head=["pass", "fail", "pass"], base_probe=["pass"])},
    )

    text = _comment(_report(cases))

    assert text.splitlines()[1] == "## Search eval: ✅ No measurable change"
    assert "Change: +0.0 pp (95% CI +0.0 to +0.0, p = 1.000): no measurable overall change." in text
    assert "| Unstable | 1 |" in text
    assert "<details><summary>Unstable (1)</summary>" in text
    assert "- `u` answer PR P F P, base P" in text


def test_head_crash_outranks_every_finding():
    report = _report({"dq-1": _regressed()}, exit_code=1)

    text = _comment(report, reasons={2: "head_crash", 3: "infra"})

    assert text.splitlines()[1] == "## Search eval: ❌ This PR's app failed to start or crashed"
    assert "shard 2: this PR's app failed to start or crashed; shard 3:" in text
    assert "`dq-1`" in text


def test_a_missing_shard_reads_as_not_judged():
    text = _comment(_report({"dq-2": _improved()}), reasons={4: "crash"})

    assert (
        text.splitlines()[1]
        == "## Search eval: ❔ Not judged in 1 of 4 shards · 1 improved in the rest"
    )
    assert "shard 4: the run crashed" in text


def test_no_report_at_all_still_renders_with_an_unknown_head():
    text = _comment(None, reasons={1: "infra", 2: "crash"})

    assert text.splitlines()[0] == "<!-- eval-gate-report head=unknown -->"
    assert "No shard wrote a report" in text
    assert "does not block the merge" in text


def test_new_known_failures_name_their_issue_and_not_judged_counts_timeouts():
    cases = {
        "k-1": _case("unchanged", issue=1201),
        "nj": _case(
            "not_judged",
            {"answer": _check("infra", head=["fail"])},
        ),
    }
    report = _report(
        cases,
        exit_code=3,
        timeouts=2,
        case_set={
            "deleted": ["gone"],
            "newly_ineligible": {},
            "newly_known_failure": {"k-1": ["measure"]},
        },
    )

    text = _comment(report)

    assert "- `k-1` measure (#1201): the eval stops scoring these" in text
    assert "<summary>Not judged (1), 2 timeouts in the run</summary>" in text
    assert "- `gone` deleted" in text


def test_cases_moved_out_of_core_are_listed_in_the_comment_and_the_shard_summary():
    report = _report(
        {"held": _case("unchanged", rate_pair=(True, True))},
        case_set={
            "deleted": [],
            "newly_ineligible": {},
            "newly_known_failure": {},
            "left_core": ["demoted"],
        },
    )

    assert (
        "- `demoted` moved out of the core tier, so PRs run it only when they change it"
        in _comment(report)
    )
    shard = paired_markdown(report)
    assert "### Moved out of the core tier (1)" in shard
    assert "- `demoted`" in shard


def test_an_oversized_comment_folds_then_truncates_under_the_cap():
    long_query = "q" * 250
    cases = {f"r{i:04}": _regressed() | {"query": long_query} for i in range(400)}
    cases |= {f"u{i:04}": _case("unstable") for i in range(2000)}

    text = _comment(_report(cases, exit_code=1))

    assert len(text) <= COMMENT_CAP
    assert text.startswith(f"<!-- eval-gate-report head={HEAD_SHA} -->\n")
    assert "Cut here to fit GitHub's limit" in text
    assert text.count("<details>") == text.count("</details>")
    assert text.rstrip().endswith("`eval-gate-1` to `eval-gate-4`.")


def test_a_comment_over_the_cap_only_by_its_folds_drops_their_bodies():
    cases = {f"u{i:04}": _case("unstable") for i in range(3000)}

    text = _comment(_report(cases))

    assert len(text) <= COMMENT_CAP
    assert "Unstable (3000): listed in the shard reports." in text
    assert "Cut here" not in text


def _write_shard(root: Path, k: int, *, report: Any = None, reason: str | None = None) -> None:
    shard = root / f"eval-gate-{k}"
    shard.mkdir()
    if report is not None:
        text = report if isinstance(report, str) else json.dumps(report)
        (shard / "report.json").write_text(text)
    if reason is not None:
        (shard / "reason").write_text(reason + "\n")


def _cli(root: Path, out: Path, shards: int = 3) -> int:
    return main(
        ["pr-comment", str(root), "--shards", str(shards), "--out", str(out), "--run-url", RUN_URL]
    )


def test_cli_joins_shards_and_reads_a_missing_one_as_not_judged(tmp_path: Path):
    _write_shard(tmp_path, 1, report=_report({"dq-1": _regressed()}, exit_code=1))
    _write_shard(tmp_path, 2, report=_report({"dq-2": _improved()}))
    # Shard 3's directory never arrived.
    out = tmp_path / "comment.md"

    assert _cli(tmp_path, out) == 0

    text = out.read_text()
    assert text.splitlines()[0] == f"<!-- eval-gate-report head={HEAD_SHA} -->"
    assert text.splitlines()[1] == (
        "## Search eval: ❔ Not judged in 1 of 3 shards · 1 regression · 1 improved in the rest"
    )
    assert "shard 3: the run crashed" in text
    assert "`dq-1`" in text
    assert "`dq-2`" in text


def test_cli_renders_a_clean_run(tmp_path: Path):
    for k in (1, 2):
        _write_shard(
            tmp_path, k, report=_report({f"c-{k}": _case("unchanged", rate_pair=(True, True))})
        )
    out = tmp_path / "comment.md"

    assert _cli(tmp_path, out, shards=2) == 0
    assert out.read_text().splitlines()[1] == "## Search eval: ✅ No measurable change"


@pytest.mark.parametrize(
    "second",
    [
        "{not json",
        _report({"c-1": _case("unchanged")}),
        _report({"c-2": _case("unchanged")}, base_ref="c" * 40),
    ],
    ids=["bad-json", "duplicate-id", "base-mismatch"],
)
def test_cli_exits_2_on_malformed_input(tmp_path: Path, second: Any):
    _write_shard(tmp_path, 1, report=_report({"c-1": _case("unchanged")}))
    _write_shard(tmp_path, 2, report=second)
    out = tmp_path / "comment.md"

    assert _cli(tmp_path, out, shards=2) == 2
    assert not out.exists()


# --- measurable change, probe failures, the head commit ---------------------------------


def _shift(*, base_only: int, head_only: int, both: int = 40) -> dict[str, Any]:
    """Cases with the given discordant pairs and ``both`` concordant passes."""
    cases = {f"b{i}": _case("unchanged", rate_pair=(False, True)) for i in range(base_only)}
    cases |= {f"c{i}": _case("unchanged", rate_pair=(True, False)) for i in range(head_only)}
    cases |= {f"p{i}": _case("unchanged", rate_pair=(True, True)) for i in range(both)}
    return cases


@pytest.mark.parametrize(
    ("b", "c", "p"),
    [(0, 0, 1.0), (3, 3, 1.0), (0, 5, 0.0625), (0, 6, 0.03125), (1, 9, 0.021484375)],
)
def test_mcnemar_p_is_the_exact_two_sided_binomial_tail(b, c, p):
    assert mcnemar_p(b, c) == pytest.approx(p)
    assert mcnemar_p(c, b) == pytest.approx(p)


def test_a_measurable_drop_with_no_named_case_heads_the_comment():
    text = _comment(_report(_shift(base_only=8, head_only=0)))

    assert text.splitlines()[1] == "## Search eval: ⚠️ pass rate down 16.7 pp"
    assert "p = 0.008): this PR passes fewer cases." in text


def test_a_measurable_rise_with_no_named_case_heads_the_comment():
    text = _comment(_report(_shift(base_only=0, head_only=8)))

    assert text.splitlines()[1] == "## Search eval: ✅ pass rate up 16.7 pp"
    assert "this PR passes more cases." in text


def test_named_cases_carry_the_measurable_direction():
    cases = _shift(base_only=8, head_only=0) | {"dq-1": _regressed()}

    text = _comment(_report(cases, exit_code=1))

    assert text.splitlines()[1] == "## Search eval: ⚠️ 1 regression · pass rate down 18.4 pp"


def test_an_interval_clear_of_zero_but_no_significant_p_is_no_measurable_change():
    """Five discordant cases one way: the Wald interval is a point clear of 0, but the exact
    test gives p = 0.0625, so headline and rate line both say no measurable change."""
    cases = _shift(base_only=0, head_only=5, both=0)

    delta = paired_delta(_report(cases))
    text = _comment(_report(cases))

    assert delta.low > 0
    assert not delta.measurable
    assert text.splitlines()[1] == "## Search eval: ✅ No measurable change"
    assert "p = 0.062): no measurable overall change." in text


def test_probe_failures_beyond_a_tenth_of_held_cases_leave_the_rate_not_judged():
    cases = _shift(base_only=0, head_only=0, both=10) | {"dq-1": _regressed()}

    text = _comment(_report(cases, exit_code=1, probe_failures=2))
    within = _comment(_report(cases, exit_code=1, probe_failures=1))

    assert text.splitlines()[1] == "## Search eval: ❔ Not judged · 1 regression"
    assert "2 base probes failed on infrastructure." in text
    assert "failed on infrastructure for 2 of the 11 cases base also holds" in text
    assert within.splitlines()[1] == "## Search eval: ⚠️ 1 regression"
    assert "1 base probe failed on infrastructure." in within


def test_held_cases_with_no_comparable_pair_are_not_judged():
    text = _comment(_report({"c-1": _case("unchanged"), "n-1": _case("new")}))

    assert text.splitlines()[1] == "## Search eval: ❔ Not judged"
    assert "No case of the 1 base also holds has a comparable first sample" in text


def test_new_cases_alone_say_how_many_pass_and_fail():
    failing = _case("new_failing", {"answer": _check("new_case_failure", head=["fail"])})
    failing["new_case"] = True
    cases = {"n-1": _case("new"), "n-2": _case("new"), "n-3": failing}

    text = _comment(_report(cases, exit_code=1))

    assert text.splitlines()[1] == "## Search eval: \u2139\ufe0f Only new cases: 2 pass, 1 fail"
    assert "not judged" not in text.splitlines()[1]


def test_an_unloaded_base_corpus_is_not_judged():
    report = _report({"n-1": _case("new")}, base_corpus={"loaded": False, "error": "boom"})

    text = _comment(report)

    assert text.splitlines()[1] == "## Search eval: ❔ Not judged"
    assert (
        "The base corpus doesn't load under this PR's case model, so every case counts as "
        "new and the overall rate is not judged (boom)." in text
    )


def test_merge_sums_probe_failures():
    one = _report({"c-1": _case("unchanged")}, probe_failures=2)
    two = _report({"c-2": _case("unchanged")})

    assert merge_reports([one, two])["probe_failures"] == 2


def test_cli_head_sha_replaces_the_reports_merge_commit(tmp_path: Path):
    head = "c" * 40
    _write_shard(tmp_path, 1, report=_report(_shift(base_only=0, head_only=0, both=2)))
    out = tmp_path / "comment.md"

    code = main(
        [
            "pr-comment",
            str(tmp_path),
            "--shards=1",
            f"--out={out}",
            f"--run-url={RUN_URL}",
            f"--head-sha={head}",
        ]
    )

    assert code == 0
    text = out.read_text()
    assert text.splitlines()[0] == f"<!-- eval-gate-report head={head} -->"
    assert "Commit `ccccccc` vs `dev`" in text
    assert HEAD_SHA not in text


def test_structural_failures_are_listed_as_this_prs_own_model_mismatches():
    entry = _check("structural_failure", head=["fail", "fail", "fail"], base_probe=["n/a"])

    text = _comment(
        _report(
            {"s-1": _case("structural", {"structural": entry}, rate_pair=(True, True))}, exit_code=1
        )
    )

    assert text.splitlines()[1].startswith("## Search eval: ⚠️ 1 structural failure")
    assert (
        "### Structural failures (responses that don't match this PR's own response models) (1)"
        in text
    )
    assert "- `s-1`: PR F F F · " in text
    assert "base probe shares" not in text


def test_the_shard_summary_leaves_out_the_probe_round():
    case = _case("unchanged", rate_pair=(True, True))
    case["samples"] = {
        "base_probe": [{"trace_id": "t-p", "degraded": True}],
        "base": [{"trace_id": "t-b", "degraded": True}],
    }
    case["infra_errors"] = {"base_probe": "HTTP 503", "base": "HTTP 503"}
    case["checks"] = {"answer": _check("infra", head=["pass"])}

    text = paired_markdown(_report({"c-1": case}, exit_code=3))

    assert "`c-1` base sample 0 (trace t-b)" in text
    assert "t-p" not in text
    assert "base_probe" not in text


@pytest.mark.parametrize("limit", range(150, 400, 7))
def test_truncate_stays_within_its_limit_when_it_closes_a_details_block(limit: int):
    text = "<details><summary>x</summary>\n\n" + "".join(f"- item {i}\n" for i in range(100))

    cut = _truncate(text, limit)

    assert len(cut) <= limit
    assert cut.count("<details>") == cut.count("</details>")


# --- second review round --------------------------------------------------------------


def test_a_probe_problem_suppresses_the_rate_direction():
    """A significant drop with more than a tenth of the probes lost: the rate is not
    judged, so neither the headline nor the rate line reports a direction."""
    cases = _shift(base_only=10, head_only=0, both=30)

    text = _comment(_report(cases, probe_failures=10))

    assert text.splitlines()[1] == "## Search eval: ❔ Not judged"
    assert "pass rate down" not in text
    assert "this PR passes fewer cases" not in text
    assert "p = 0.002): the overall rate is not judged." in text
    assert "failed on infrastructure for 10 of the 40 cases base also holds" in text


def test_a_regressed_case_still_lists_its_structural_failure():
    case = _regressed()
    case["checks"]["structural"] = _check("structural_failure", head=["fail", "fail", "fail"])

    text = _comment(_report({"dq-1": case}, exit_code=1))

    assert text.splitlines()[1] == "## Search eval: ⚠️ 1 regression · 1 structural failure"
    assert "### Regressions (1)" in text
    assert (
        "### Structural failures (responses that don't match this PR's own response models) (1)"
        in text
    )
    assert "- `dq-1`: PR F F F · fail detail" in text


def test_secondary_checks_are_listed_whatever_the_movement():
    """A regressed case's fixed known failure and unjudged check still show."""
    case = _regressed()
    case["checks"]["entities"] = _check("known_failure", head=["pass"]) | {"fixed": True}
    case["checks"]["provenance"] = _check("infra", head=["pass"])
    case["known_failure_issue"] = 9

    text = _comment(_report({"dq-1": case}, exit_code=1))

    assert "- `dq-1` entities (#9): remove `entities` from the case's `known_failure`" in text
    assert "<summary>Not judged (1), 0 timeouts in the run</summary>" in text
    assert "- `dq-1` provenance:" in text


def test_an_improvement_lost_to_infrastructure_is_listed_as_not_judged():
    case = _case("not_judged", rate_pair=(True, False)) | {"improvement_lost": True}
    cases = _shift(base_only=0, head_only=0, both=5) | {"lost": case}

    text = _comment(_report(cases))

    assert "- `lost`: improvement check lost to infrastructure" in text


def test_an_infra_shard_counts_the_cases_it_left_unjudged(tmp_path: Path):
    unjudged = _case("not_judged", {"answer": _check("infra", head=["pass"])})
    _write_shard(tmp_path, 1, report=_report(_shift(base_only=0, head_only=0, both=3)))
    _write_shard(tmp_path, 2, report=_report({"nj": unjudged}, exit_code=3), reason="infra")
    _write_shard(tmp_path, 3, reason="infra")
    out = tmp_path / "comment.md"

    assert _cli(tmp_path, out) == 0

    text = out.read_text()
    infra = (
        "some cases could not be judged (a timeout, a failed graph read, or a base-side failure)"
    )
    assert f"shard 2: {infra}, 1 case not judged" in text
    assert "shard 3: the shard judged no case)." in text
    assert "base app failed" not in text


# --- third review round ---------------------------------------------------------------


def test_a_shard_that_could_not_judge_leaves_the_rate_unjudged():
    """The reporting shard shows a measurable rise; with shard 2 lost the rate is not judged,
    and only named case counts carry "in the rest"."""
    cases = _shift(base_only=0, head_only=8) | {"dq-1": _regressed()}

    text = pr_comment_markdown(
        _report(cases, exit_code=1), run_url=RUN_URL, shards=2, reasons={2: "crash"}
    )

    assert (
        text.splitlines()[1]
        == "## Search eval: ❔ Not judged in 1 of 2 shards · 1 regression in the rest"
    )
    assert "pass rate up" not in text
    assert "this PR passes more cases" not in text
    assert "): the overall rate is not judged." in text
    assert "Shard 2 could not judge, so the overall rate is not judged." in text


def test_a_lost_improvement_with_an_unjudged_check_is_listed_once():
    case = _case(
        "not_judged", {"answer": _check("infra", head=["pass", "pass"])}, rate_pair=(True, False)
    ) | {"improvement_lost": True}

    text = _comment(_report(_shift(base_only=0, head_only=0, both=5) | {"lost": case}))

    assert "<summary>Not judged (1), 0 timeouts in the run</summary>" in text
    assert "improvement check lost to infrastructure" not in text
    assert text.count("- `lost`") == 1


def test_an_empty_selection_says_no_cases_ran():
    text = _comment(_report({}))

    assert text.splitlines()[1] == "## Search eval: \u2139\ufe0f No cases ran"
    assert "Only new cases" not in text


def test_held_cases_with_no_comparable_pair_give_the_reason_once():
    text = _comment(_report({"c-1": _case("unchanged"), "n-1": _case("new")}))

    assert text.count("so the overall rate is not judged") == 1
    assert "there is no overall `answer` rate" not in text


def test_a_table_compares_base_with_this_pr_on_the_comparable_cases():
    text = _comment(_report(_shift(base_only=8, head_only=0)))

    assert "| `answer`, first sample | Base `dev` @ `bbbbbbb` | This PR `aaaaaaa` |" in text
    lines = text.splitlines()
    passing = next(line for line in lines if line.startswith("| Cases passing |"))
    only = next(line for line in lines if line.startswith("| Passing on this side only |"))
    assert only == "| Passing on this side only | 8 | 0 |"
    # Both sides share the cases that pass on both, so base leads by exactly b - c.
    base, head = (cell.split(" of ")[0] for cell in passing.strip("|").split("|")[1:3])
    assert int(base) - int(head) == 8


def test_the_findings_table_lists_every_kind_with_zero_counts():
    text = _comment(_report({"regressed": _regressed(), "improved": _improved()}, exit_code=1))

    assert "| Finding | Count | What it means |" in text
    assert "| ⚠️ Regressed | 1 | Passes on base, fails on every PR sample" in text
    assert "| ✅ Improved | 1 | Fails on base, passes on every PR sample" in text
    assert "| ⚠️ Structural failures | 0 |" in text
    assert "| Not judged | 0 |" in text
    # The table sits above the sections it counts.
    assert text.index("| Finding |") < text.index("### Regressions (1)")


def test_a_fixed_known_failure_is_called_good_news_with_its_follow_up():
    case = _regressed()
    case["checks"]["entities"] = _check("known_failure", head=["pass"]) | {"fixed": True}
    case["known_failure_issue"] = 9

    text = _comment(_report({"dq-1": case}, exit_code=1))

    assert "### Fixed known failures (1)" in text
    assert "Good news: these checks were listed as known failures" in text
    assert "| ✅ Fixed known failures | 1 |" in text
    assert "Known failures now passing" not in text


def test_no_comparable_case_leaves_out_the_comparison_table():
    case = _case("new", {}, rate_pair=None) | {"new_case": True}

    text = _comment(_report({"n-1": case}))

    assert "| `answer`, first sample |" not in text


def test_a_new_case_failing_several_checks_counts_once_everywhere():
    failing = _check("new_case_failure", head=["fail", "fail", "fail"])
    new = _case("new_failing", {"answer": failing, "entities": failing})
    new["new_case"] = True
    cases = {"n-1": new, "held": _case("unchanged", rate_pair=(True, True))}

    text = _comment(_report(cases))

    assert text.splitlines()[1] == "## Search eval: ⚠️ 1 new case failing"
    assert "| ⚠️ New cases failing | 1 |" in text
    assert "### New cases failing (1)" in text
    assert "- `n-1` answer, entities: PR F F F" in text


def test_the_ignored_checks_row_counts_cases():
    report = _report(
        {"held": _case("unchanged", rate_pair=(True, True))},
        case_set={
            "deleted": [],
            "newly_ineligible": {},
            "newly_known_failure": {"k-1": ["measure", "entities"]},
        },
    )

    text = _comment(report)

    assert "| ⚠️ Cases with newly ignored checks | 1 |" in text
    assert "### Cases with checks newly marked as known failures (1)" in text
    assert "- `k-1` measure, entities" in text


def test_a_shard_that_could_not_judge_drops_the_comparison_table_and_qualifies_the_counts():
    cases = {"p": _case("unchanged", rate_pair=(True, True))}

    for reason in ("infra", "head_crash"):
        text = _comment(_report(cases), reasons={2: reason})

        assert "| `answer`, first sample |" not in text
        assert "Counts cover only the shards that reported." in text


def test_a_complete_run_has_the_table_and_no_qualifier():
    text = _comment(_report(_shift(base_only=1, head_only=1)))

    assert "| `answer`, first sample |" in text
    assert "Counts cover only the shards that reported." not in text


def test_a_v2_report_names_its_version_and_the_cases_neither_side_could_verify():
    unverifiable = _check("unverifiable_both", head=["unverifiable"], base=["unverifiable"])
    cases = {"case-u": _case("unchanged", {"measure": unverifiable})}
    report = _report(cases, api_version=2)
    comment = _comment(report)
    assert "of API v2" in comment.splitlines()[1]
    assert "| Unverifiable on both sides | 1 |" in comment
    assert "`case-u` measure" in comment
    summary = paired_markdown(report)
    assert "of API v2" in summary.splitlines()[0]
    assert "Cases unverifiable on both sides (1)" in summary and "`case-u` measure" in summary
