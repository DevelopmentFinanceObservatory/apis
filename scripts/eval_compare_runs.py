"""Compare two nightly run records case by case: an A/A measure of the eval's own noise.

``python scripts/eval_compare_runs.py RUN_A RUN_B`` reads two ``apis-search`` run records,
each a local run directory or a ``gs://<bucket>/apis-search/<run id>/`` prefix
(``search.eval.record_upload`` writes them there), and pairs their cases by case id and
input digest on trial 1, each case's first sample. Two nightlies of one deployed revision
over one graph release and origin catalogue are an A/A pair: whatever differs between them is noise.

It prints, per check and for the headline check (``answer``), how many paired cases the
check flipped between pass and fail out of those both runs scored, the flip rate, and the
cases that flipped. n/a counts as a pass; unverifiable and unreached verdicts, and a trial
with an infra fault or a task that raised, are left out of a check's pairs. It also lists
the cases whose status moved, where a case's status is ``pass`` or ``fail`` on its first
sample, or ``unstable`` when its ``stability`` check failed, such as pass -> unstable.

It refuses, exiting 2 with the reason, when the records are not of the nightly's sampling
policy or either cut cases' extra samples at the extension cutoff (``extensions_cut``),
when they ran different tiers (``tier``, full when a record names none, since a core run
takes a subset of the full run's cases), when they bypassed the app's caches differently,
when the graph releases or origin catalogues the manifests name differ or are missing, when
the revisions differ or either is ``unknown`` (flips across a deploy are not noise) unless
``--allow-revision-change`` is passed, when the eval commits (the eval code that scored each run)
differ, are unknown or carry uncommitted changes unless ``--allow-eval-change`` is passed,
since a new check moves verdicts with the app and corpus unchanged, and when the dataset
digests differ unless ``--allow-corpus-change`` is passed. A run record holds no per-case
expectation, so two runs of different corpora pair cases whose expectations may have
changed. It exits 0 otherwise, whatever the flip rate.

Reading a ``gs://`` record needs Google credentials that can read the eval runs bucket.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from dfo_evals.records import (
    MANIFEST_FILE,
    RESULTS_FILE,
    CaseResult,
    FaultClass,
    Run,
    Verdict,
    read_run,
    task_raised,
)

from search.eval.cases import FULL_TIER
from search.eval.corpus_dataset import SUITE
from search.eval.run_record import (
    CATALOGUE_KEY,
    DIRTY_SUFFIX,
    EVAL_COMMIT_KEY,
    EXTENSIONS_CUT_KEY,
    GRAPH_RELEASE_KEY,
    SKIP_CACHE_KEY,
    UNKNOWN_COMMIT,
    UNKNOWN_REVISION,
)
from search.eval.sampling import NIGHTLY_SAMPLING, SAMPLING_KEY
from search.eval.stability_text import STABILITY_CHECK

# The manifest key naming the nightly's tier (``search.eval.sync``).
TIER_KEY: Final = "tier"

_GS_PREFIX: Final = "gs://"
_FIRST_TRIAL: Final = 1
_EXIT_REFUSED: Final = 2
_PASSING: Final = frozenset({Verdict.PASS, Verdict.NOT_APPLICABLE})
_FLIPPABLE: Final = frozenset({Verdict.PASS, Verdict.NOT_APPLICABLE, Verdict.FAIL})


class RefusedError(Exception):
    """The two records are no pair this script compares; the message says why."""


@dataclass(frozen=True)
class CheckFlips:
    """One check's flips between two runs.

    Attributes:
        check: The check's name.
        paired: Paired cases both runs scored pass, n/a or fail on the check.
        flipped: Each case that flipped, with its verdict in run A and run B.
    """

    check: str
    paired: int
    flipped: tuple[tuple[str, Verdict, Verdict], ...]

    @property
    def rate(self) -> float:
        """The share of paired cases that flipped, 0 with no pairs."""
        return len(self.flipped) / self.paired if self.paired else 0.0


@dataclass(frozen=True)
class Comparison:
    """What two runs' trial 1 results say about the eval's noise.

    Attributes:
        paired: Cases both runs hold with the same input digest.
        only_a: Cases only run A holds.
        only_b: Cases only run B holds.
        input_changed: Cases both hold with different input digests, left unpaired.
        checks: Flips per check, the headline check first.
        moves: Each paired case whose status moved, with its status in A and B.
    """

    paired: int
    only_a: tuple[str, ...]
    only_b: tuple[str, ...]
    input_changed: tuple[str, ...]
    checks: tuple[CheckFlips, ...]
    moves: tuple[tuple[str, str, str], ...]


def read_record(location: str) -> Run:
    """Read the run record at a local run directory or a ``gs://`` prefix.

    Raises:
        FileNotFoundError: The location holds no manifest or results.
        RecordSchemaError: The record does not validate.
    """
    if not location.startswith(_GS_PREFIX):
        return read_run(Path(location))
    bucket_name, _, prefix = location.removeprefix(_GS_PREFIX).partition("/")
    from google.cloud import storage

    bucket = storage.Client().bucket(bucket_name)
    with tempfile.TemporaryDirectory() as scratch:
        for name in (MANIFEST_FILE, RESULTS_FILE):
            blob = bucket.blob(f"{prefix.rstrip('/')}/{name}")
            if not blob.exists():
                raise FileNotFoundError(f"{location} has no {name}")
            blob.download_to_filename(str(Path(scratch) / name))
        return read_run(Path(scratch))


def check_comparable(
    a: Run,
    b: Run,
    *,
    allow_revision_change: bool,
    allow_corpus_change: bool,
    allow_eval_change: bool = False,
) -> None:
    """Raise unless ``a`` and ``b`` are two nightly records this script may compare.

    Raises:
        RefusedError: See the module docstring for each reason.
    """
    for name, run in (("A", a), ("B", b)):
        if run.manifest.suite != SUITE:
            raise RefusedError(f"run {name} is of suite {run.manifest.suite!r}, not {SUITE!r}")
        sampling = run.manifest.environment.get(SAMPLING_KEY)
        if sampling != NIGHTLY_SAMPLING:
            raise RefusedError(
                f"run {name} ({run.manifest.run_id}) was sampled as {sampling!r}, not by the "
                f"nightly's policy ({NIGHTLY_SAMPLING!r}), so its trial 1 is no first sample"
            )
        cut = run.manifest.environment.get(EXTENSIONS_CUT_KEY, "0")
        if cut != "0":
            raise RefusedError(
                f"run {name} ({run.manifest.run_id}) judged {cut} cases on their first round "
                "past the extension cutoff, so its unstable and failing cases are not the "
                "sampling policy's"
            )
    tier_a = a.manifest.environment.get(TIER_KEY, FULL_TIER)
    tier_b = b.manifest.environment.get(TIER_KEY, FULL_TIER)
    if tier_a != tier_b:
        raise RefusedError(
            f"run A is a {tier_a} run and run B a {tier_b} run, so they took different cases; "
            "compare two runs of one tier"
        )
    cache_a = a.manifest.environment.get(SKIP_CACHE_KEY)
    cache_b = b.manifest.environment.get(SKIP_CACHE_KEY)
    if cache_a is None or cache_a != cache_b:
        raise RefusedError(
            f"the runs read the app's caches differently or say nothing of it "
            f"(skip_cache A {cache_a!r}, B {cache_b!r})"
        )
    for key, name in ((GRAPH_RELEASE_KEY, "graph release"), (CATALOGUE_KEY, "origin catalogue")):
        id_a, id_b = a.manifest.environment.get(key), b.manifest.environment.get(key)
        if id_a is None or id_a != id_b:
            raise RefusedError(
                f"the {name}s differ or are missing (A {id_a!r}, B {id_b!r}); "
                f"the checks read the {name}, so flips across a change of it are not noise"
            )
    revisions = (a.manifest.revision, b.manifest.revision)
    if not allow_revision_change and (
        UNKNOWN_REVISION in revisions or revisions[0] != revisions[1]
    ):
        raise RefusedError(
            f"the revisions differ or are unknown (A {revisions[0]!r}, B {revisions[1]!r}); "
            "flips across a deploy are not noise. Pass --allow-revision-change to compare anyway"
        )
    commits = (
        a.manifest.environment.get(EVAL_COMMIT_KEY),
        b.manifest.environment.get(EVAL_COMMIT_KEY),
    )
    if not allow_eval_change and (
        not all(_known_commit(c) for c in commits) or commits[0] != commits[1]
    ):
        raise RefusedError(
            f"the eval commits differ or are unknown (A {commits[0]!r}, B {commits[1]!r}); a "
            "change to the checks moves verdicts with the app and the corpus unchanged. Pass "
            "--allow-eval-change to compare anyway"
        )
    if not allow_corpus_change and a.manifest.dataset_digest != b.manifest.dataset_digest:
        raise RefusedError(
            "the dataset digests differ, so the corpus changed between the runs and paired "
            "cases may expect different answers. Pass --allow-corpus-change to compare anyway"
        )


def _known_commit(commit: str | None) -> bool:
    """Whether a manifest's eval commit names the code that scored its run."""
    return commit is not None and commit != UNKNOWN_COMMIT and not commit.endswith(DIRTY_SUFFIX)


def compare(a: Run, b: Run) -> Comparison:
    """Pair two runs' trial 1 results and count each check's flips and each case's move."""
    first_a, first_b = _first_trials(a), _first_trials(b)
    both = sorted(first_a.keys() & first_b.keys())
    input_changed = tuple(c for c in both if first_a[c].input_digest != first_b[c].input_digest)
    pairs = [(first_a[c], first_b[c]) for c in both if c not in input_changed]
    headline = a.manifest.headline_check
    names = {check.name for ra, rb in pairs for check in (*ra.checks, *rb.checks)}
    names.discard(STABILITY_CHECK)
    ordered = sorted(names, key=lambda name: (name != headline, name))
    moves = tuple(
        (ra.case_id, status_a, status_b)
        for ra, rb in pairs
        if (status_a := case_status(ra, headline)) != (status_b := case_status(rb, headline))
    )
    return Comparison(
        paired=len(pairs),
        only_a=tuple(sorted(first_a.keys() - first_b.keys())),
        only_b=tuple(sorted(first_b.keys() - first_a.keys())),
        input_changed=input_changed,
        checks=tuple(_flips(name, pairs) for name in ordered),
        moves=moves,
    )


def case_status(result: CaseResult, headline: str | None) -> str:
    """A trial's status: ``infra``, ``unstable`` (its ``stability`` check failed), ``pass``
    or ``fail`` on the headline check, else the headline verdict as it is."""
    if result.fault is FaultClass.INFRA or task_raised(result):
        return "infra"
    verdicts = {check.name: check.verdict for check in result.checks}
    if verdicts.get(STABILITY_CHECK) is Verdict.FAIL:
        return "unstable"
    verdict = verdicts.get(headline) if headline is not None else None
    if verdict is None:
        return "unscored"
    if verdict in _PASSING:
        return "pass"
    return str(verdict.value)


def _first_trials(run: Run) -> dict[str, CaseResult]:
    return {r.case_id: r for r in run.results if r.trial == _FIRST_TRIAL}


def _flips(check: str, pairs: Iterable[tuple[CaseResult, CaseResult]]) -> CheckFlips:
    paired, flipped = 0, []
    for ra, rb in pairs:
        va, vb = _scored(ra, check), _scored(rb, check)
        if va is None or vb is None:
            continue
        paired += 1
        if (va in _PASSING) != (vb in _PASSING):
            flipped.append((ra.case_id, va, vb))
    return CheckFlips(check=check, paired=paired, flipped=tuple(flipped))


def _scored(result: CaseResult, check: str) -> Verdict | None:
    """The trial's pass, n/a or fail verdict on ``check``, or None when it has none."""
    if result.fault is FaultClass.INFRA or task_raised(result):
        return None
    verdict = next((c.verdict for c in result.checks if c.name == check), None)
    return verdict if verdict in _FLIPPABLE else None


def render(comparison: Comparison, *, a: Run, b: Run) -> str:
    """The comparison as plain text."""
    lines = [
        f"A: {a.manifest.run_id} (revision {a.manifest.revision})",
        f"B: {b.manifest.run_id} (revision {b.manifest.revision})",
        f"{comparison.paired} paired cases; {len(comparison.only_a)} only in A; "
        f"{len(comparison.only_b)} only in B; {len(comparison.input_changed)} with a "
        "changed input, unpaired.",
        "",
        "check            flipped / paired   rate",
    ]
    lines += [
        f"{f.check:<16} {len(f.flipped):>7} / {f.paired:<6}  {f.rate:6.1%}"
        for f in comparison.checks
    ]
    for f in comparison.checks:
        if f.flipped:
            lines += ["", f"{f.check} flips:"]
            lines += [f"  {case}: {va.value} -> {vb.value}" for case, va, vb in f.flipped]
    if comparison.moves:
        counts = Counter((sa, sb) for _, sa, sb in comparison.moves)
        lines += ["", "Status moves:"]
        lines += [f"  {sa} -> {sb}: {n}" for (sa, sb), n in sorted(counts.items())]
        lines += [f"  {case}: {sa} -> {sb}" for case, sa, sb in comparison.moves]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Compare the two records the arguments name and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_a", help="run A: a run directory or gs://<bucket>/apis-search/<id>/")
    parser.add_argument("run_b", help="run B, as run A")
    parser.add_argument(
        "--allow-revision-change",
        action="store_true",
        help="compare runs of different or unknown revisions",
    )
    parser.add_argument(
        "--allow-eval-change",
        action="store_true",
        help="compare runs scored by different, unknown or uncommitted eval code",
    )
    parser.add_argument(
        "--allow-corpus-change",
        action="store_true",
        help="compare runs whose dataset digests differ",
    )
    args = parser.parse_args(argv)
    a, b = read_record(args.run_a), read_record(args.run_b)
    try:
        check_comparable(
            a,
            b,
            allow_revision_change=args.allow_revision_change,
            allow_corpus_change=args.allow_corpus_change,
            allow_eval_change=args.allow_eval_change,
        )
    except RefusedError as exc:
        sys.stderr.write(f"eval_compare_runs: refused: {exc}\n")
        return _EXIT_REFUSED
    sys.stdout.write(render(compare(a, b), a=a, b=b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
