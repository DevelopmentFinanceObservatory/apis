"""Render the eval driver's JSON report as a Markdown summary or terminal text.

``paired_markdown`` lists the findings to review first (regressions, failing new or changed
cases, structural failures), then the checks it could not judge (infrastructure failures,
and base-inconclusive checks, where a base pass was degraded), then the checks base passed
on a wrong answer, then what the change did to the case set against base. The gate is
advisory: a finding is for the reviewer to weigh and blocks no merge. ``single_text``
prints, case by case, every check that did not pass on every sample. ``single_markdown``
is its Markdown form for a job summary. All three read the
report ``scripts/eval_paired.py`` writes. Both Markdown forms name the report's shard, and
say so when the selection has no eligible case.

``pr_comment_markdown`` is the sticky PR comment: every shard's report joined by
``merge_reports``, a headline, the paired ``answer`` rate change from ``paired_delta``, and
the cases that moved. ``python -m search.eval.summary pr-comment <dir>`` writes it from the
downloaded shard artefacts.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from search.eval.gate import CONTENT_CHECKS, NOT_JUDGED, Outcome

logger = logging.getLogger(__name__)

# A list longer than this folds into a <details> block.
_FOLD_AFTER = 15
# Table cells keep this many characters of a check's detail.
_CELL_CHARS = 300

_LETTER = {"pass": "P", "fail": "F", "unverifiable": "U", "unreached": "~", "n/a": "-"}
# Head verdicts the gate reads as a pass: an unreached check's sample already fails
# `disposition`.
_CLEAN = frozenset({"pass", "unreached", "n/a"})
_FAILED = frozenset({"new_case_failure", "structural_failure"})
_PROBE = "base_probe"

type Report = Mapping[str, Any]


def paired_markdown(report: Report) -> str:
    """The gate summary: result, findings to review, infrastructure, case-set changes."""
    cases: Mapping[str, Any] = report["cases"]
    checks = list(_checks(cases))
    blocking = [(c, n, e) for c, n, e in checks if e["blocks"]]
    infra = [(c, n, e) for c, n, e in checks if e["verdict"] == Outcome.INFRA]
    inconclusive = [(c, n) for c, n, e in checks if e["verdict"] == Outcome.BASE_INCONCLUSIVE]
    tally = Counter(e["verdict"] for _, _, e in checks)

    lines = [
        "## Search eval gate" + _version_suffix(report) + _shard_suffix(report),
        "",
        _result_line(
            report["exit_code"], blocking, infra, inconclusive, subject=_version_suffix(report)
        ),
        "",
    ]
    lines.append(
        f"Head {report['head_url']} against base `{report['base_ref']}` at "
        f"{report['base_url']}: {len(cases)} cases, {report['samples']} samples each."
    )
    lines += _no_cases(cases)
    if not report["base_corpus"]["loaded"]:
        lines.append(
            "The base corpus does not load under the head case model, so every case is new "
            f"({report['base_corpus']['error']})."
        )
    lines += ["", "Verdicts: " + ", ".join(f"{v} {n}" for v, n in sorted(tally.items())), ""]

    if blocking:
        lines += ["### Findings to review", "", "| Case | Check | Verdict | Detail |"]
        lines.append("| --- | --- | --- | --- |")
        lines += [f"| `{c}` | {n} | {e['verdict']} | {_cell(_detail(e))} |" for c, n, e in blocking]
        lines.append("")
    if infra:
        lines += _section(
            "Infrastructure failures",
            [f"`{c}` {n}: {_detail(e) or _infra_error(cases[c])}" for c, n, e in infra],
        )
    lines += _section(
        "Base inconclusive",
        [f"`{c}` {n}: a base pass was degraded" for c, n in inconclusive],
    )
    lines += _section("Cases unverifiable on both sides", _unverifiable_both(cases))
    lines += _section(
        "Wrong answers at base",
        [
            f"`{c}` {n}: head {_detail(e)}; base {_base_content_detail(cases[c])}"
            for c, n, e in checks
            if e["verdict"] == Outcome.WRONG_ANSWER_AT_BASE
        ],
    )

    changes = report["case_set"]
    lines += _section("Deleted cases", [f"`{c}`" for c in changes["deleted"]])
    lines += _section(
        "Newly ineligible cases",
        [f"`{c}`: {'; '.join(r)}" for c, r in changes["newly_ineligible"].items()],
    )
    lines += _section(
        "New known failures",
        [f"`{c}`: {', '.join(checks)}" for c, checks in changes["newly_known_failure"].items()],
    )
    lines += _section(
        "Moved out of the core tier",
        [f"`{c}`" for c in changes.get("left_core", [])],
        note="PRs run these cases only when they change them; the nightly runs them every night.",
    )
    lines += _section("Fixed known failures", [f"`{c}` {n}" for c, n, e in checks if e["fixed"]])
    lines += _section(
        "Unstable checks",
        [
            f"`{c}` {n} ({e['verdict']}): {_letters(e, 'head')}"
            for c, n, e in checks
            if e["unstable"] or e["verdict"] == "unstable"
        ],
    )
    lines += _section("Degraded samples", list(_degraded(cases)))
    return "\n".join(lines).rstrip() + "\n"


def single_text(report: Report) -> str:
    """Every case with a check that did not pass on every sample, for a terminal.

    Each check line shows its label, name, one letter per sample (P pass, F fail, U
    unverifiable, ~ unreached, - n/a, . not run on that sample) and each distinct detail.
    FAIL marks a check that passed on no sample and is not a known failure of its case.
    """
    cases: Mapping[str, Any] = report["cases"]
    out: list[str] = []
    shown = unmarked = 0
    for case_id, case in cases.items():
        rows = [(n, e) for n, e in case["checks"].items() if _not_clean(e)]
        if not rows and not case["infra_errors"]:
            continue
        shown += 1
        unmarked += any(e["verdict"] in _FAILED for _, e in rows)
        out.append(f"{case_id} ({case['file']}) {case['query']}")
        for name, entry in rows:
            details = _distinct_details(entry["head"])
            label = _single_label(entry)
            first = details[0] if details else ""
            out.append(f"  {label:<9} {name:<16} {_letters(entry, 'head')}  {first}".rstrip())
            out += [f"{'':<28}{detail}" for detail in details[1:]]
        for error in case["infra_errors"].values():
            out.append(f"  INFRA     {error}")
        out.append(f"  samples   {_samples_line(case['samples'].get('head', []))}")
        out.append("")
    out.append(
        f"{len(cases)} cases run, {shown} with a check that did not always pass, "
        f"{unmarked} with an unmarked failure. Exit {report['exit_code']}."
    )
    return "\n".join(out)


def single_markdown(report: Report) -> str:
    """The one-sided run as Markdown: unmarked failures, then counts."""
    cases: Mapping[str, Any] = report["cases"]
    checks = list(_checks(cases))
    failing = [(c, n, e) for c, n, e in checks if e["verdict"] in _FAILED]
    infra = [(c, n, e) for c, n, e in checks if e["verdict"] == "infra"]
    known = sum(1 for _, _, e in checks if e["verdict"] == "known_failure")
    lines = [
        "## Search eval" + _version_suffix(report) + _shard_suffix(report),
        "",
        f"{report['url']}: {len(cases)} cases, {report['samples']} samples each. "
        f"{len(failing)} unmarked failing checks, {known} known failures, "
        f"{len(infra)} infrastructure failures.",
        *_no_cases(cases),
        "",
    ]
    if failing:
        lines += ["### Unmarked failures", "", "| Case | Check | Samples | Detail |"]
        lines.append("| --- | --- | --- | --- |")
        lines += [
            f"| `{c}` | {n} | {_letters(e, 'head')} | {_cell(_detail(e))} |" for c, n, e in failing
        ]
        lines.append("")
    if infra:
        lines += _section(
            "Infrastructure failures",
            [f"`{c}` {n}: {_detail(e) or _infra_error(cases[c])}" for c, n, e in infra],
        )
    lines += _section("Degraded samples", list(_degraded(cases)))
    return "\n".join(lines).rstrip() + "\n"


def _version_suffix(report: Report) -> str:
    """The API version the run scored, where the report states one."""
    version = report.get("api_version")
    return f" of API v{version}" if version else ""


def _unverifiable_both(cases: Mapping[str, Any]) -> list[str]:
    """One item per case with a check neither side could verify, naming the checks."""
    return [
        f"`{c}` {', '.join(n for n, _ in found)}: {_cell(_detail(found[0][1]))}"
        for c, case in cases.items()
        if (found := _checks_with(case, {Outcome.UNVERIFIABLE_BOTH}))
    ]


def _shard_suffix(report: Report) -> str:
    return f" (shard {report['shard']})" if report["shard"] else ""


def _tier_note(report: Report) -> list[str]:
    """The comment's line naming the case set when the run kept to one tier."""
    if report.get("tier") != "core":
        return []
    # A case in a report written before cases had a tier counts as core, so not as changed.
    changed = sum(
        1
        for case in report["cases"].values()
        if (case.get("new_case") or case.get("dropped_known_failure"))
        and case.get("tier", "core") != "core"
    )
    extra = (
        f", plus {_count(changed, 'case')} outside it that this PR adds, changes or makes eligible"
        if changed
        else ""
    )
    return [
        f"This run covers the core cases{extra}; the nightly runs every case. "
        "Add the `run-eval-full` label to run every case on this PR.",
        "",
    ]


def _no_cases(cases: Mapping[str, Any]) -> list[str]:
    return [] if cases else ["No eligible case falls in this selection, so none ran."]


def _checks(cases: Mapping[str, Any]) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    for case_id, case in cases.items():
        for name, entry in case["checks"].items():
            yield case_id, name, entry


def _result_line(
    code: int, blocking: Sequence, infra: Sequence, inconclusive: Sequence, *, subject: str
) -> str:
    """The summary's first line: findings to review (exit 1), not judged (exit 3) or clean
    (exit 0), each naming the ``subject`` the run scored. Exit 0 and 1 block no merge. Exit 3 fails the `Eval gate` check."""
    if code == 1:
        return f"**To review:** {_count(len(blocking), 'finding')}{subject} (exit 1)."
    if code == 3:
        why = []
        if infra or not inconclusive:
            why.append(f"{_count(len(infra), 'check')} hit infrastructure failures")
        if inconclusive:
            why.append(f"{_count(len(inconclusive), 'check')} had a degraded base pass")
        return f"**Not judged:** {'; '.join(why)}{subject} (exit 3)."
    return f"**Passed:** nothing to review{subject} (exit 0)."


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _section(title: str, items: list[str], *, note: str = "") -> list[str]:
    """A ``###`` list of ``items``, folded when long, with an optional lead ``note``."""
    if not items:
        return []
    bullets = [f"- {item}" for item in items]
    if len(items) > _FOLD_AFTER:
        summary = f"<details><summary>{len(items)} entries</summary>"
        bullets = [summary, "", *bullets, "", "</details>"]
    lead = [note, ""] if note else []
    return [f"### {title} ({len(items)})", "", *lead, *bullets, ""]


def _rounds(entry: Mapping[str, Any]) -> Iterator[Mapping[str, Any] | None]:
    for round_ in ("head", "confirm_head", "base", "confirm_base"):
        yield from entry.get(round_, ())


def _detail(entry: Mapping[str, Any]) -> str:
    """The entry's detail when the driver wrote one, as for ``answer``, otherwise the
    first detail of a sample that did not pass, head samples first, a failed or unverifiable
    sample before an unreached or n/a one."""
    if detail := entry.get("detail"):
        return detail
    seen = [r for r in _rounds(entry) if r and r["verdict"] != "pass" and r["detail"]]
    seen.sort(key=lambda r: r["verdict"] in _CLEAN)
    return seen[0]["detail"] if seen else ""


def _base_content_detail(case: Mapping[str, Any]) -> str:
    """The first base-side failure of a content check (``search.eval.gate.CONTENT_CHECKS``),
    named by its check: ``measure: parts[0]: shape population_type: ...``."""
    for name in sorted(CONTENT_CHECKS & case["checks"].keys()):
        entry = case["checks"][name]
        for round_ in ("base", "confirm_base"):
            for result in entry.get(round_, ()):
                if result and result["verdict"] == "fail":
                    return f"{name}: {result['detail']}"
    return ""


def _distinct_details(results: Iterable[Mapping[str, Any] | None]) -> list[str]:
    seen = (r["detail"] for r in results if r and r["verdict"] not in _CLEAN)
    return list(dict.fromkeys(d for d in seen if d))


def _letters(entry: Mapping[str, Any], round_: str) -> str:
    return " ".join(_LETTER[r["verdict"]] if r else "." for r in entry.get(round_, ()))


def _not_clean(entry: Mapping[str, Any]) -> bool:
    return entry["verdict"] == "infra" or any(
        r and r["verdict"] not in _CLEAN for r in entry["head"]
    )


def _single_label(entry: Mapping[str, Any]) -> str:
    match entry["verdict"]:
        case "new_case_failure" | "structural_failure":
            return "FAIL"
        case "known_failure":
            return "fixed" if entry["fixed"] else "known"
        case "infra":
            return "INFRA"
    return "unstable" if entry["unstable"] else "partial"


def _samples_line(samples: Sequence[Mapping[str, Any]]) -> str:
    parts = []
    for index, sample in enumerate(samples):
        if sample.get("infra"):
            parts.append(f"#{index} infra")
            continue
        flags = [f for f in ("degraded", "request_rejected") if sample[f]]
        modal = " modal" if sample["modal"] else ""
        flag_text = f" {','.join(flags)}" if flags else ""
        parts.append(f"#{index} {sample['status']} {sample['trace_id']}{modal}{flag_text}")
    return "; ".join(parts)


def _degraded(cases: Mapping[str, Any]) -> Iterator[str]:
    """Each degraded sample, the ``base_probe`` round aside: the base round repeats it."""
    for case_id, case in cases.items():
        for round_, samples in case["samples"].items():
            if round_ == _PROBE:
                continue
            for index, sample in enumerate(samples):
                if sample.get("degraded"):
                    yield f"`{case_id}` {round_} sample {index} (trace {sample['trace_id']})"


def _infra_error(case: Mapping[str, Any]) -> str:
    """Each round's infrastructure error, the ``base_probe`` round aside."""
    return "; ".join(f"{r}: {e}" for r, e in case["infra_errors"].items() if r != _PROBE)


def _cell(text: str) -> str:
    flat = " ".join(text.split()).replace("|", "\\|")
    return flat if len(flat) <= _CELL_CHARS else flat[: _CELL_CHARS - 1] + "…"


# ---------------------------------------------------------------------------------------
# The PR comment
# ---------------------------------------------------------------------------------------

MARKER_PREFIX = "<!-- eval-gate-report"
# GitHub rejects comment bodies over 65,536 characters; this leaves room to spare.
COMMENT_CAP = 60_000
# Two-sided 95% normal quantile for the paired-difference interval.
_Z_95 = 1.96
# The exact McNemar test's significance level: below it the rate change is measurable.
_ALPHA = 0.05
# Base probes failing on infrastructure for more than this share of cases present in base
# leave the overall rate unjudged.
_PROBE_FAILURE_SHARE = 0.10
# p-values below this show as ``p < 0.001``.
_P_FLOOR = 0.001
_SHORT_SHA = 7
_FULL_SHA = re.compile(r"[0-9a-f]{40}")
_UNKNOWN_SHA = "unknown"
_MINUS = "\u2212"
_INFO = "\u2139\ufe0f"  # the information emoji, escaped for ruff's RUF001

# A shard's ``reason`` file: why it could not judge.
HEAD_CRASH, INFRA, CRASH = "head_crash", "infra", "crash"
_REASONS = frozenset({HEAD_CRASH, INFRA, CRASH})
_REASON_TEXT = {
    HEAD_CRASH: "this PR's app failed to start or crashed",
    INFRA: "some cases could not be judged (a timeout, a failed graph read, or a base-side failure)",
    CRASH: "the run crashed",
}
_EXIT_RANK = {1: 2, 3: 1, 0: 0}  # worst first: a regression, then not judged, then clean
_REGRESSION_OUTCOMES = frozenset({Outcome.REGRESSION, Outcome.UNVERIFIABLE_AT_BASE})
_HEAD_ROUNDS = ("head", "confirm_head")
_ANSWER = "answer"
_STRUCTURAL = "structural"


class ReportError(ValueError):
    """Shard reports that cannot be read or joined into one."""


@dataclass(frozen=True)
class Delta:
    """The paired change in ``answer`` pass rate, head's first sample against the base probe.

    ``b`` cases pass only on base, ``c`` only on head and ``both`` on both, out of ``n``
    comparable cases.
    ``delta``, ``low`` and ``high`` are fractions; ``low``-``high`` is the 95% interval.
    ``p`` is the exact two-sided McNemar p-value on ``b`` and ``c``. The change is
    ``measurable`` when there is a discordant case and ``p`` is below 0.05.
    """

    b: int
    c: int
    n: int
    both: int
    delta: float
    low: float
    high: float
    p: float
    measurable: bool


def merge_reports(reports: Sequence[Report]) -> dict[str, Any]:
    """Join shard reports into one: every case, the worst exit code, every case-set change.

    The header (head and base URLs, ``head_sha``, samples) comes from the first report;
    ``timeouts`` and ``probe_failures`` are summed and ``shard`` is None.

    Raises:
        ReportError: no reports, a case id in two shards, or shards with different
            ``base_ref``.
    """
    if not reports:
        raise ReportError("no shard reports to merge")
    base_refs = {r["base_ref"] for r in reports}
    if len(base_refs) > 1:
        raise ReportError(f"shards compared against different base refs: {sorted(base_refs)}")
    codes = [r["exit_code"] for r in reports]
    if unknown := set(codes) - _EXIT_RANK.keys():
        raise ReportError(f"unexpected exit codes: {sorted(unknown)}")

    cases: dict[str, Any] = {}
    for report in reports:
        if dupes := cases.keys() & report["cases"].keys():
            raise ReportError(f"case ids in more than one shard: {sorted(dupes)}")
        cases.update(report["cases"])

    deleted: set[str] = set()
    ineligible: dict[str, Any] = {}
    known: dict[str, Any] = {}
    left_core: set[str] = set()
    for report in reports:
        changes = report["case_set"]
        deleted.update(changes["deleted"])
        ineligible.update(changes["newly_ineligible"])
        known.update(changes["newly_known_failure"])
        left_core.update(changes.get("left_core", []))

    corpora = [r["base_corpus"] for r in reports]
    return {
        **reports[0],
        "shard": None,
        "exit_code": max(codes, key=_EXIT_RANK.__getitem__),
        "timeouts": sum(r.get("timeouts", 0) for r in reports),
        "probe_failures": sum(r.get("probe_failures", 0) for r in reports),
        "base_corpus": {
            "loaded": all(c["loaded"] for c in corpora),
            "error": next((c["error"] for c in corpora if c["error"]), None),
        },
        "case_set": {
            "deleted": sorted(deleted),
            "newly_ineligible": ineligible,
            "newly_known_failure": known,
            "left_core": sorted(left_core),
        },
        "cases": cases,
    }


def paired_delta(report: Report) -> Delta:
    """The paired ``answer`` rate change over every case with a non-null ``rate_pair``.

    delta = (c - b) / n and SE = sqrt(b + c - (c - b)^2 / n) / n, the standard error of a
    paired difference in proportions. Whether the change is measurable follows the exact
    McNemar test (``mcnemar_p``), not the interval, which is unreliable on few discordant
    cases. With no comparable case every figure is 0 and p is 1.
    """
    pairs = [p for case in report["cases"].values() if (p := case.get("rate_pair"))]
    b = sum(1 for p in pairs if p["base"] and not p["head"])
    c = sum(1 for p in pairs if p["head"] and not p["base"])
    n = len(pairs)
    if n == 0:
        return Delta(b=0, c=0, n=0, both=0, delta=0.0, low=0.0, high=0.0, p=1.0, measurable=False)
    delta = (c - b) / n
    # max() guards a rounding dip below 0 when every comparable case is discordant one way.
    se = math.sqrt(max(b + c - (c - b) ** 2 / n, 0.0)) / n
    low, high = delta - _Z_95 * se, delta + _Z_95 * se
    p = mcnemar_p(b, c)
    return Delta(
        b=b,
        c=c,
        n=n,
        both=sum(1 for p in pairs if p["base"] and p["head"]),
        delta=delta,
        low=low,
        high=high,
        p=p,
        measurable=b + c > 0 and p < _ALPHA,
    )


def mcnemar_p(b: int, c: int) -> float:
    """The exact two-sided McNemar p-value: min(1, 2·P(X ≤ min(b, c))), X ~ Binomial(b + c,
    1/2). 1 when there is no discordant pair.

    Raises:
        ValueError: a negative count.
    """
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be non-negative, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    # Integer arithmetic until the one division, so a large n does not underflow 0.5**n.
    return min(1.0, 2 * tail / 2**n)


def pr_comment_markdown(
    report: Report | None,
    *,
    run_url: str,
    shards: int,
    reasons: Mapping[int, str],
    base_name: str = "dev",
    head_sha: str | None = None,
    shard_not_judged: Mapping[int, int] | None = None,
) -> str:
    """The sticky PR comment, capped at ``COMMENT_CAP`` characters.

    Args:
        report: The merged report (``merge_reports``), or None when no shard wrote one.
        run_url: The workflow run, linked from the header.
        shards: How many shards ran, for the artefact list in the footer.
        reasons: Shard number to ``head_crash``, ``infra`` or ``crash``, for every shard
            that could not judge, including those that wrote no report.
        base_name: The base branch's name, shown beside its commit.
        head_sha: The PR's head commit, shown in place of the report's ``head_sha``, which
            on a pull request is the merge commit the eval checked out.
        shard_not_judged: Shard number to its not-judged case count, for the shards in
            ``reasons`` that wrote a report.

    Returns:
        Markdown whose first line is the ``<!-- eval-gate-report head=... -->`` marker.
    """
    footer = _footer(shards)
    delta = paired_delta(report) if report is not None else None
    view = _View(
        report=report,
        run_url=run_url,
        shards=shards,
        reasons=reasons,
        shard_not_judged=shard_not_judged or {},
        base_name=base_name,
        head_sha=head_sha or (report.get("head_sha") if report else None) or _UNKNOWN_SHA,
        delta=delta,
        rate_problem=_rate_problem(report, delta, reasons) if report is not None and delta else "",
    )
    text = _render(view, fold=False)
    if len(text) + len(footer) <= COMMENT_CAP:
        return text + footer
    text = _render(view, fold=True)
    if len(text) + len(footer) <= COMMENT_CAP:
        return text + footer
    return _truncate(text, COMMENT_CAP - len(footer)) + footer


@dataclass(frozen=True)
class _View:
    """What the comment renders from: the CLI's arguments resolved, the rate change, and
    why the overall rate is not judged ("" when it is)."""

    report: Report | None
    run_url: str
    shards: int
    reasons: Mapping[int, str]
    shard_not_judged: Mapping[int, int]
    base_name: str
    head_sha: str
    delta: Delta | None
    rate_problem: str


def _render(view: _View, *, fold: bool) -> str:
    """Everything above the footer. ``fold`` drops the bodies of the collapsed lists."""
    report = view.report
    lines = [f"{MARKER_PREFIX} head={view.head_sha} -->"]
    lines += [f"## Search eval{_version_suffix(report or {})}: {_headline(view)}", ""]
    lines += _shard_problems(view.reasons, view.shard_not_judged)
    if report is None or view.delta is None:
        lines += [
            f"No shard wrote a report, so nothing was compared. [Workflow run]({view.run_url})."
        ]
        return "\n".join(lines) + "\n"

    cases: Mapping[str, Any] = report["cases"]
    by_movement = _by_movement(cases)
    delta = view.delta
    base_label = f"`{view.base_name}` @ `{_short(report['base_ref'])}`"
    head_label = f"`{_short(view.head_sha)}`"
    lines += [
        f"Commit {head_label} vs {base_label} · {_count(delta.n, 'comparable case')} · "
        f"[workflow run]({view.run_url})",
        "",
        *_tier_note(report),
        # A rate that is not judged does not get any table. The sentence below says why.
        *(() if view.rate_problem else _rate_table(delta, base=base_label, head=head_label)),
        _rate_line(
            delta,
            problem=view.rate_problem,
            probe_failures=report.get("probe_failures", 0),
        ),
        "",
    ]
    # With nothing comparable the rate line already gives the reason.
    if view.rate_problem and delta.n:
        lines += [view.rate_problem, ""]

    # The lists below read each check, not the case's movement, so a case that moved for
    # one check still shows its other findings.
    every = [(c, n, e) for c, case in cases.items() for n, e in case["checks"].items()]
    newly_known = [
        f"`{c}` {', '.join(checks)} ({_issue(cases.get(c))}): the eval stops scoring these"
        for c, checks in report["case_set"]["newly_known_failure"].items()
    ]
    # One item per case, as the headline counts them, naming each failing check.
    new_failing = [
        f"`{c}` {', '.join(n for n, _ in failing)}: PR {_side(failing[0][1], _HEAD_ROUNDS)} · "
        f"{_cell(_detail(failing[0][1]))}"
        for c, case in cases.items()
        if (failing := _checks_with(case, {Outcome.NEW_CASE_FAILURE}))
    ]
    structural = [
        f"`{c}`: PR {_side(e, _HEAD_ROUNDS)} · {_cell(_detail(e))}"
        for c, n, e in every
        if n == _STRUCTURAL and e["verdict"] == Outcome.STRUCTURAL_FAILURE
    ]
    improved = [f"`{c}` {_improved(cases[c])}" for c in by_movement["improved"]]
    fixed = [
        f"`{c}` {n} ({_issue(cases[c])}): remove `{n}` from the case's `known_failure`"
        for c, n, e in every
        if e["fixed"]
    ]
    not_judged = [
        f"`{c}` {n}: {_not_judged_detail(cases[c], n, e)}"
        for c, n, e in every
        if e["verdict"] in NOT_JUDGED
    ]
    not_judged += [
        f"`{c}`: improvement check lost to infrastructure"
        for c, case in cases.items()
        if case.get("improvement_lost") and not _checks_with(case, NOT_JUDGED)
    ]
    unverifiable = _unverifiable_both(cases)
    lines += _findings_table(
        (
            ("⚠️ Regressed", len(by_movement["regressed"]), _MEANING["regressed"]),
            ("⚠️ New cases failing", len(new_failing), _MEANING["new_failing"]),
            ("⚠️ Structural failures", len(structural), _MEANING["structural"]),
            ("⚠️ Cases with newly ignored checks", len(newly_known), _MEANING["newly_known"]),
            ("✅ Improved", len(improved), _MEANING["improved"]),
            ("✅ Fixed known failures", len(fixed), _MEANING["fixed"]),
            ("Unstable", len(by_movement["unstable"]), _MEANING["unstable"]),
            ("Not judged", len(not_judged), _MEANING["not_judged"]),
            *(
                [("Unverifiable on both sides", len(unverifiable), _MEANING["unverifiable_both"])]
                if report.get("api_version") == 2
                else []
            ),
        )
    )
    lines += _regressions(cases, by_movement["regressed"])
    if view.reasons:
        lines += ["Counts cover only the shards that reported.", ""]
    lines += _section("Cases with checks newly marked as known failures", newly_known)
    lines += _section("New cases failing", new_failing)
    lines += _section(
        "Structural failures (responses that don't match this PR's own response models)",
        structural,
    )
    lines += _section("Improved", improved)
    lines += _section(
        "Fixed known failures",
        fixed,
        note=(
            "Good news: these checks were listed as known failures and now pass on every "
            "sample. Remove them from the case's `known_failure` so the eval scores them "
            "again and catches a later regression."
        ),
    )
    timeouts = report.get("timeouts", 0)
    lines += _fold(
        "Unstable", [_unstable(c, cases[c]) for c in by_movement["unstable"]], bodies=not fold
    )
    lines += _fold(
        "Not judged",
        not_judged,
        note=f", {_count(timeouts, 'timeout')} in the run",
        bodies=not fold,
    )
    lines += _fold("Unverifiable on both sides", unverifiable, bodies=not fold)
    changes = report["case_set"]
    lines += _fold(
        "Corpus changes",
        [f"`{c}` deleted" for c in changes["deleted"]]
        + [
            f"`{c}` no longer eligible: {'; '.join(r)}"
            for c, r in changes["newly_ineligible"].items()
        ]
        + [
            f"`{c}` moved out of the core tier, so PRs run it only when they change it"
            for c in changes.get("left_core", [])
        ],
        bodies=not fold,
    )
    return "\n".join(lines).rstrip() + "\n"


def _headline(view: _View) -> str:
    """The first match of: head crash, no report, shards not judged, overall rate not
    judged, only new cases, named findings or a measurable rate change, improvements, no
    change. Not judged keeps the named findings it has."""
    report, reasons, delta = view.report, view.reasons, view.delta
    if HEAD_CRASH in reasons.values():
        return "❌ This PR's app failed to start or crashed"
    if report is None or delta is None:
        return "❔ Not judged"
    alarm, findings = _findings(report, delta, rate_judged=not view.rate_problem)
    if reasons:
        rest = f" · {' · '.join(findings)} in the rest" if findings else ""
        return f"❔ Not judged in {len(reasons)} of {view.shards} shards{rest}"
    if view.rate_problem:
        return "❔ Not judged" + "".join(f" · {f}" for f in findings)
    if not report["cases"]:
        return f"{_INFO} No cases ran"
    if not _held(report):
        return _only_new(report)
    if findings:
        return ("⚠️ " if alarm else "✅ ") + " · ".join(findings)
    return "✅ No measurable change"


def _findings(report: Report, delta: Delta, *, rate_judged: bool) -> tuple[bool, list[str]]:
    """The headline's counts: regressions and new failures by movement, structural failures
    by check, a measurable rate change when the rate is judged, improvements. True when
    any of them calls for a look."""
    cases = report["cases"].values()
    moved = Counter(case["movement"] for case in cases)
    new_failing = moved["new_failing"]
    structural = sum(1 for case in cases if _structural_failure(case))
    named = [
        _count(moved["regressed"], "regression") if moved["regressed"] else "",
        f"{new_failing} new case{'' if new_failing == 1 else 's'} failing" if new_failing else "",
        _count(structural, "structural failure") if structural else "",
    ]
    named = [c for c in named if c]
    measurable = rate_judged and delta.measurable
    rate = []
    if measurable:
        direction = "up" if delta.delta > 0 else "down"
        rate = [f"pass rate {direction} {abs(delta.delta) * 100:.1f} pp"]
    improved = [f"{moved['improved']} improved"] if moved["improved"] else []
    alarm = bool(named) or (measurable and delta.delta < 0)
    return alarm, named + rate + improved


def _structural_failure(case: Mapping[str, Any]) -> bool:
    """Whether the case's ``structural`` check failed."""
    entry = case["checks"].get(_STRUCTURAL)
    return entry is not None and entry["verdict"] == Outcome.STRUCTURAL_FAILURE


def _held(report: Report) -> int:
    """How many cases base also contains: those that are not new."""
    return sum(1 for case in report["cases"].values() if not case.get("new_case"))


def _only_new(report: Report) -> str:
    """The headline of a run whose every case is new: how many pass and fail."""
    moved = Counter(case["movement"] for case in report["cases"].values())
    failing = moved["new_failing"]
    unjudged = moved["not_judged"]
    passing = sum(moved.values()) - failing - unjudged
    tail = f" · {unjudged} not judged" if unjudged else ""
    return f"{_INFO} Only new cases: {passing} pass, {failing} fail{tail}"


def _rate_problem(report: Report, delta: Delta, reasons: Mapping[int, str]) -> str:
    """Why the overall rate is not judged, or "": a shard could not judge, the base corpus
    does not load, cases base contains but none comparable, or base probes failing on
    infrastructure for more than a tenth of those cases."""
    if reasons:
        shards = sorted(reasons)
        named = (
            f"Shard {shards[0]}"
            if len(shards) == 1
            else f"Shards {', '.join(map(str, shards[:-1]))} and {shards[-1]}"
        )
        return f"{named} could not judge, so the overall rate is not judged."
    corpus = report["base_corpus"]
    if not corpus["loaded"]:
        return (
            "The base corpus doesn't load under this PR's case model, so every case counts "
            f"as new and the overall rate is not judged ({corpus['error']})."
        )
    held = _held(report)
    if not held:
        return ""
    if delta.n == 0:
        return (
            f"No case of the {held} base also holds has a comparable first sample on both "
            "sides, so the overall rate is not judged."
        )
    failures = report.get("probe_failures", 0)
    if failures > _PROBE_FAILURE_SHARE * held:
        return (
            f"The base probe failed on infrastructure for {failures} of the {held} cases base "
            "also holds, so the overall rate is not judged."
        )
    return ""


def _shard_problems(reasons: Mapping[int, str], not_judged: Mapping[int, int]) -> list[str]:
    """The paragraph naming each shard that could not judge and why, with the count of
    cases it left unjudged when it wrote a report."""
    if not reasons:
        return []
    parts = []
    for k, reason in sorted(reasons.items()):
        if k in not_judged:
            text = f"{_REASON_TEXT[reason]}, {_count(not_judged[k], 'case')} not judged"
        elif reason == INFRA:
            text = "the shard judged no case"
        else:
            text = _REASON_TEXT[reason]
        parts.append(f"shard {k}: {text}")
    return [
        f"Some shards could not judge this PR ({'; '.join(parts)}). The lists below cover "
        "only what the shards reported.",
        "",
    ]


def _rate_line(delta: Delta, *, problem: str, probe_failures: int) -> str:
    """The change in ``answer`` pass rate shown in the table above it, with its interval,
    p-value and verdict, and the count of failed base probes. The wording follows
    ``delta.measurable``, or says the rate is not judged when there is a ``problem``, which
    stands in for the rate when no case is comparable."""
    tail = (
        f" {_count(probe_failures, 'base probe')} failed on infrastructure."
        if probe_failures
        else ""
    )
    if delta.n == 0:
        return (
            problem
            or "No case has a comparable first sample on both sides, so there is no overall "
            "`answer` rate."
        ) + tail
    if problem:
        verdict = "the overall rate is not judged"
    elif not delta.measurable:
        verdict = "no measurable overall change"
    else:
        verdict = "this PR passes more cases" if delta.delta > 0 else "this PR passes fewer cases"
    return (
        f"Change: {_pp(delta.delta)} pp "
        # A rate difference cannot leave [-100, +100] pp, though a small-n interval can.
        f"(95% CI {_pp(max(delta.low, -1.0))} to {_pp(min(delta.high, 1.0))}, "
        f"{_p_text(delta.p)}): {verdict}." + tail
    )


# What each row of the findings table means, in the reviewer's terms.
_MEANING = {
    "regressed": "Passes on base, fails on every PR sample, and a repeat agrees",
    "new_failing": "A case this PR adds, changes or makes eligible fails",
    "structural": "A response doesn't match this PR's own response models",
    "newly_known": "This PR marks some of their checks as known failures, which the eval "
    "stops scoring",
    "improved": "Fails on base, passes on every PR sample, and a repeat agrees",
    "fixed": "A check listed as a known failure now passes: remove it from the list",
    "unstable": "Results differ between samples, so no direction is claimed",
    "unverifiable_both": "The eval could not verify a check on base or on this PR, so it says "
    "nothing about the change",
    "not_judged": "Lost to a timeout, a failed graph read or a base-side failure",
}


def _rate_table(delta: Delta, *, base: str, head: str) -> list[str]:
    """Base against this PR on ``answer``, first sample on each side, over the comparable
    cases. Nothing when no case is comparable."""
    if delta.n == 0:
        return []
    base_pass, head_pass = delta.both + delta.b, delta.both + delta.c
    return [
        f"| `answer`, first sample | Base {base} | This PR {head} |",
        "| --- | ---: | ---: |",
        f"| Cases passing | {_of(base_pass, delta.n)} | {_of(head_pass, delta.n)} |",
        f"| Passing on this side only | {delta.b} | {delta.c} |",
        "",
    ]


def _of(part: int, whole: int) -> str:
    """``497 of 611 (81.3%)``."""
    return f"{part} of {whole} ({part / whole * 100:.1f}%)"


def _findings_table(rows: Sequence[tuple[str, int, str]]) -> list[str]:
    """Every kind of finding with its count and what it means, zero counts included, so
    the reviewer sees what the eval looked for."""
    return [
        "| Finding | Count | What it means |",
        "| --- | ---: | --- |",
        *(f"| {label} | {count} | {meaning} |" for label, count, meaning in rows),
        "",
    ]


def _p_text(p: float) -> str:
    """``p = 0.031``, or ``p < 0.001`` below that."""
    return "p < 0.001" if p < _P_FLOOR else f"p = {p:.3f}"


def _regressions(cases: Mapping[str, Any], ids: Sequence[str]) -> list[str]:
    """The regressions table: one row per regressed check, base and PR letters, a trace."""
    rows = [
        f"| `{c}` | {_cell(cases[c]['query'])} | {n}{_base_note(e)} | "
        f"{_base_side(e)} | {_side(e, _HEAD_ROUNDS)} | {_trace(cases[c], n)} |"
        for c in ids
        for n, e in _checks_with(cases[c], _REGRESSION_OUTCOMES)
    ]
    if not rows:
        return []
    return [
        f"### Regressions ({len(ids)})",
        "",
        "| Case | Question | Check | Base | PR | Trace |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
    ]


def _fold(title: str, items: list[str], *, bodies: bool, note: str = "") -> list[str]:
    """A collapsed list titled ``Title (count)note``. Without ``bodies`` only that shows."""
    if not items:
        return []
    heading = f"{title} ({len(items)}){note}"
    if not bodies:
        return [f"{heading}: listed in the shard reports.", ""]
    bullets = [f"- {item}" for item in items]
    return [
        f"<details><summary>{heading}</summary>",
        "",
        *bullets,
        "",
        "</details>",
        "",
    ]


def _truncate(text: str, limit: int) -> str:
    """Whole lines of ``text`` within ``limit`` characters, a pointer to the artefacts, and
    any ``<details>`` the cut left open closed."""
    note = "\n_Cut here to fit GitHub's limit. The full lists are in the shard reports._\n"
    closing = "\n</details>\n"
    budget = limit - len(note) - len(closing)
    kept: list[str] = []
    used = 0
    for line in text.splitlines(keepends=True):
        if used + len(line) > budget:
            break
        kept.append(line)
        used += len(line)
    body = "".join(kept)
    if body.count("<details>") > body.count("</details>"):
        body += closing
    return body + note


def _footer(shards: int) -> str:
    """The closing note: the eval is advisory, how to re-run it, where the reports are."""
    artifacts = "`eval-gate-1`" if shards == 1 else f"`eval-gate-1` to `eval-gate-{shards}`"
    return (
        "\n---\n"
        "This eval does not block the merge. The reviewer decides whether the regressions "
        "are acceptable. To run it again on a new commit, add the `run-eval` label. "
        f"Shard reports: artifacts {artifacts}.\n"
    )


def _by_movement(cases: Mapping[str, Any]) -> dict[str, list[str]]:
    """Case ids grouped by ``movement``, in report order.

    Raises:
        ReportError: a movement this module does not know.
    """
    # Keep in sync with eval_paired.Movement.
    grouped: dict[str, list[str]] = {
        m: []
        for m in (
            "regressed",
            "structural",
            "new_failing",
            "not_judged",
            "improved",
            "fixed",
            "unstable",
            "new",
            "unchanged",
        )
    }
    for case_id, case in cases.items():
        movement = case["movement"]
        if movement not in grouped:
            raise ReportError(f"case {case_id} has an unknown movement {movement!r}")
        grouped[movement].append(case_id)
    return grouped


def _checks_with(
    case: Mapping[str, Any], outcomes: AbstractSet[Outcome]
) -> list[tuple[str, Mapping[str, Any]]]:
    """The case's checks whose verdict is in ``outcomes``, with their entries."""
    return [(n, e) for n, e in case["checks"].items() if e["verdict"] in outcomes]


def _side(entry: Mapping[str, Any], rounds: Sequence[str]) -> str:
    """One letter per sample, rounds joined by `·`: ``F F F · F``."""
    return " · ".join(_letters(entry, r) for r in rounds if entry.get(r)) or "-"


def _base_side(entry: Mapping[str, Any]) -> str:
    """Base letters: the judged ``base`` round, or the probe when it did not run, then the
    confirm round."""
    first = "base" if entry.get("base") else "base_probe"
    return _side(entry, (first, "confirm_base"))


def _base_note(entry: Mapping[str, Any]) -> str:
    """A marker for a regression that is base being unverifiable."""
    return " (base unverifiable)" if entry["verdict"] == Outcome.UNVERIFIABLE_AT_BASE else ""


def _trace(case: Mapping[str, Any], check: str) -> str:
    """The trace id of the first head-side sample that did not pass ``check``."""
    entry = case["checks"][check]
    for round_ in _HEAD_ROUNDS:
        samples = case["samples"].get(round_, ())
        for result, sample in zip(entry.get(round_, ()), samples, strict=False):
            if result and result["verdict"] != "pass" and (trace := sample.get("trace_id")):
                return f"`{trace}`"
    return "-"


def _improved(case: Mapping[str, Any]) -> str:
    """An improved case's question and ``answer`` letters on both sides."""
    entry = case["checks"].get(_ANSWER)
    sides = f": base {_base_side(entry)}, PR {_side(entry, _HEAD_ROUNDS)}" if entry else ""
    return f"({_cell(case['query'])}){sides}"


def _unstable(case_id: str, case: Mapping[str, Any]) -> str:
    """An unstable case's unstable checks, or its unconfirmed ``answer``, both sides."""
    rows = [
        (n, e)
        for n, e in case["checks"].items()
        if e["unstable"] or e["verdict"] == Outcome.UNSTABLE
    ]
    if not rows and (answer := case["checks"].get(_ANSWER)):
        # An improvement the extension did not confirm.
        rows = [(_ANSWER, answer)]
    parts = [f"{n} PR {_side(e, _HEAD_ROUNDS)}, base {_base_side(e)}" for n, e in rows]
    return f"`{case_id}` " + "; ".join(parts)


def _not_judged_detail(case: Mapping[str, Any], check: str, entry: Mapping[str, Any]) -> str:
    """Why one check was not judged."""
    if entry["verdict"] == Outcome.BASE_INCONCLUSIVE:
        return "a base pass was degraded"
    return _cell(_detail(entry) or _infra_error(case) or "infrastructure failure")


def _issue(case: Mapping[str, Any] | None) -> str:
    """The known failure's issue as ``#N``, or a none is linked."""
    issue = case.get("known_failure_issue") if case else None
    return f"#{issue}" if issue else "no issue linked"


def _pp(fraction: float) -> str:
    """Percentage points with a sign and a typographic minus: ``+0.5``, ``\u22121.3``."""
    return f"{fraction * 100:+.1f}".replace("-", _MINUS)


def _short(ref: str) -> str:
    """A full SHA cut to seven characters. Any other ref as it is."""
    return ref[:_SHORT_SHA] if _FULL_SHA.fullmatch(ref) else ref


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def read_shards(directory: Path, shards: int) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    """Each shard's report by shard number, and the reason of every shard that could not
    judge.

    A shard dir ``eval-gate-<K>`` without ``report.json`` counts as ``crash`` unless its
    ``reason`` names another cause. An unrecognised reason means ``crash``.

    Raises:
        ReportError: a ``report.json`` that is not valid JSON or not a report object.
    """
    reports: dict[int, dict[str, Any]] = {}
    reasons: dict[int, str] = {}
    for k in range(1, shards + 1):
        shard_dir = directory / f"eval-gate-{k}"
        report_path = shard_dir / "report.json"
        reason_path = shard_dir / "reason"
        if report_path.is_file():
            reports[k] = _load_report(report_path)
        if reason_path.is_file():
            reason = reason_path.read_text().strip()
            if reason not in _REASONS:
                logger.warning("shard %d: unknown reason %r, read as %s", k, reason, CRASH)
                reason = CRASH
            reasons[k] = reason
        elif not report_path.is_file():
            logger.warning("shard %d wrote no report and no reason", k)
            reasons[k] = CRASH
    return reports, reasons


def _load_report(path: Path) -> dict[str, Any]:
    """One shard's report, checked for the fields the comment reads.

    Raises:
        ReportError: unreadable JSON or a report missing a field.
    """
    try:
        report = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ReportError(f"{path}: cannot read the report: {exc}") from exc
    if not isinstance(report, dict) or not isinstance(report.get("cases"), dict):
        raise ReportError(f"{path}: not a paired report (no `cases` object)")
    missing = {"base_ref", "exit_code", "case_set", "base_corpus"} - report.keys()
    if missing:
        raise ReportError(f"{path}: the report lacks {sorted(missing)}")
    for case_id, case in report["cases"].items():
        if "movement" not in case:
            raise ReportError(f"{path}: case {case_id} has no `movement`")
    return report


def _pr_comment(args: argparse.Namespace) -> int:
    """Write the comment from the shard dirs; 0 when written, 2 on malformed input."""
    if args.shards < 1:
        logger.error("--shards must be at least 1, got %d", args.shards)
        return 2
    try:
        reports, reasons = read_shards(args.dir, args.shards)
        merged = merge_reports(list(reports.values())) if reports else None
        not_judged = {
            k: sum(1 for c in reports[k]["cases"].values() if c["movement"] == "not_judged")
            for k in reasons
            if k in reports
        }
        body = pr_comment_markdown(
            merged,
            run_url=args.run_url,
            shards=args.shards,
            reasons=reasons,
            base_name=args.base_name,
            head_sha=args.head_sha,
            shard_not_judged=not_judged,
        )
    except ReportError as exc:
        logger.error("%s", exc)
        return 2
    args.out.write_text(body)
    logger.info("wrote %s (%d characters)", args.out, len(body))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``pr-comment`` writes the PR comment from the shard artefacts.

    Returns 0 when the comment was written, 2 on malformed input.
    """
    parser = argparse.ArgumentParser(prog="python -m search.eval.summary")
    commands = parser.add_subparsers(dest="command", required=True)
    pr = commands.add_parser("pr-comment", help="write the PR comment from shard reports")
    pr.add_argument("dir", type=Path, help="directory holding eval-gate-<K>/ shard dirs")
    pr.add_argument("--shards", type=int, required=True, help="how many shards ran")
    pr.add_argument("--out", type=Path, required=True, help="where to write the Markdown")
    pr.add_argument("--run-url", required=True, help="the workflow run's URL")
    pr.add_argument("--base-name", default="dev", help="the base branch's name")
    pr.add_argument(
        "--head-sha",
        help="the PR's head commit, shown in place of the report's merge commit",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return _pr_comment(args)


if __name__ == "__main__":
    raise SystemExit(main())
