"""The ``dfo-evals`` run record of an ``apis-search`` run, shared by single mode and the nightly.

A run evaluates the corpus dataset (``search.eval.corpus_dataset``) with a task that returns
one scored sample per case as a ``ScoredAnswer``: single mode's modal sample, the nightly's
first sample. Its record has one trial per case, tagged with the case file and its case tags
(``case_tags``), scored by the ``answer`` check, and including the trace id the sample's
response contains. A sample that failed on infrastructure, or whose ``answer`` is not a
definite failure and lost a read of the graph or coverage (``evaluator.answer_is_infra``),
records an infra fault, which the results page leaves out of its scores.

The nightly samples a case again when its first sample fails or does not reach a check, or
passes a known failure (``search.eval.sampling``), and a ``dfo-evals`` run has the same
number of trials for every case, so its later samples are not trials. The first sample's
trial has the ``stability`` check instead, which says how its samples agreed. The nightly's
manifest environment names its sampling policy (``sampling.SAMPLING_KEY``), whether its
posts skipped the app's caches (``SKIP_CACHE_KEY``), the graph release and origin catalogue
its checks read (``GRAPH_RELEASE_KEY``, ``CATALOGUE_KEY``) and the eval code's commit (``EVAL_COMMIT_KEY``), which
``scripts/eval_compare_runs.py`` checks before it pairs two runs.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from dfo_evals.records import FaultClass, Run, RunManifest, SafeName
from dfo_evals.report import AnyReportCase, AnyReportCaseFailure, run_from_report
from pydantic import TypeAdapter, ValidationError
from pydantic_evals.reporting import EvaluationReport

from search.eval.cases import Case, ExpectedKind, StatusKey
from search.eval.checks import ANSWER
from search.eval.corpus_dataset import SUITE, CorpusCase
from search.eval.degradation import ModalAnswer
from search.eval.evaluator import ScoredAnswer

GRAPH_RELEASE_KEY: Final = "graph_release"
"""The manifest environment key naming the id of the graph release the checks read."""

CATALOGUE_KEY: Final = "origin_catalogue"
"""The manifest environment key naming the build id of the origin catalogue the checks read."""

SKIP_CACHE_KEY: Final = "skip_cache"
"""The manifest environment key saying whether every post set ``response_options.skip_cache``."""

EXTENSIONS_CUT_KEY: Final = "extensions_cut"
"""The manifest environment key counting the cases that earned more samples after the
nightly's extension cutoff and were judged on their first round."""

EVAL_COMMIT_KEY: Final = "eval_commit"
"""The manifest environment key naming the commit of the eval code that scored the run
(``eval_commit``). The app's revision and the corpus digest stay put when only a check
changes, so this is what tells two runs scored by different rules apart."""

UNKNOWN_COMMIT: Final = "unknown"
UNKNOWN_REVISION: Final = "unknown"
"""The revision a run records when the app names none it can use."""
DIRTY_SUFFIX: Final = "+dirty"
"""Appended to ``eval_commit`` when tracked files differ from that commit, so no run reads as
scored by a commit whose code it did not run."""

_COMMIT = re.compile(r"[0-9a-f]{40}")
_REPO_ROOT = Path(__file__).resolve().parents[3]
_GIT_TIMEOUT_S: Final = 10.0

# A run id identifies the run record's directory, so it follows dfo-evals' safe-name rule.
_RUN_ID: TypeAdapter[str] = TypeAdapter(SafeName)


def parse_run_id(value: str) -> str:
    """Check a ``--run-id`` is a name a run record's directory can take, as arguments parse.

    Raises:
        argparse.ArgumentTypeError: The value does not match ``dfo-evals``' safe-name rule.
    """
    try:
        return _RUN_ID.validate_python(value)
    except ValidationError as exc:
        raise argparse.ArgumentTypeError(
            f"run id {value!r} must start with a letter or digit and hold only letters, "
            "digits, '.', '_' and '-'"
        ) from exc


def eval_commit() -> str:
    """The commit of the eval code running now: ``GITHUB_SHA`` in GitHub Actions, else the
    checkout's ``HEAD``, with ``DIRTY_SUFFIX`` when a tracked file differs from it, else
    ``unknown`` when neither names a commit."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        sha = os.environ.get("GITHUB_SHA", "").strip().lower()
        return sha if _COMMIT.fullmatch(sha) else UNKNOWN_COMMIT
    try:
        sha = _git("rev-parse", "HEAD").strip().lower()
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_COMMIT
    if not _COMMIT.fullmatch(sha):
        return UNKNOWN_COMMIT
    return sha + DIRTY_SUFFIX if dirty else sha


def _git(*args: str) -> str:
    """Run git in the repository this module belongs to and return its output.

    Raises:
        OSError: git is not installed.
        subprocess.SubprocessError: git failed or timed out.
    """
    return subprocess.run(
        ["git", "-C", str(_REPO_ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=_GIT_TIMEOUT_S,
    ).stdout


def record_manifest(
    *,
    run_id: str,
    started_at: datetime,
    finished_at: datetime,
    revision: str,
    environment: dict[str, str],
    dataset_digest: str,
) -> RunManifest:
    """Return the manifest of an ``apis-search`` run, scored by ``answer``.

    Args:
        run_id: The run's id, unique within the suite.
        started_at: When the run started, timezone-aware.
        finished_at: When the run finished, timezone-aware.
        revision: The revision of the app the run evaluated.
        environment: Settings the run depended on, such as the app URL and sample count.
        dataset_digest: ``corpus_digest`` of the cases the run evaluated.
    """
    return RunManifest(
        suite=SUITE,
        run_id=run_id,
        started_at=started_at,
        finished_at=finished_at,
        revision=revision,
        environment=environment,
        dataset_digest=dataset_digest,
        headline_check=ANSWER,
    )


def run_record(
    report: EvaluationReport[Any, ScoredAnswer, CorpusCase],
    *,
    manifest: RunManifest,
    modal_answers: Mapping[str, ModalAnswer] | None = None,
) -> Run:
    """Return the run record of a report of one scored sample per case, one trial per case.

    Args:
        report: The report of the corpus dataset evaluated with ``SearchChecks``.
        manifest: The run's manifest (``record_manifest``).
        modal_answers: Nightly response groups keyed by case id.
    """

    def tags(case: AnyReportCase | AnyReportCaseFailure) -> tuple[str, ...]:
        base = _case_tags(case)
        if modal_answers is None:
            return base
        return (*base, modal_answers[case.name])

    return run_from_report(
        report=report,
        manifest=manifest,
        tags_of=tags,
        fault_of=_infra_fault,
        trace_of=_trace_id,
    )


# What an accepted answer kind or status says about whether the question has an answer.
_ANSWERABILITY: dict[ExpectedKind | StatusKey, str] = {
    "catalogue": "answer",
    "definite": "answer",
    "mixed": "answer",
    "candidates": "candidates",
    "no_data": "no_data",
    "unsupported": "decline",
    "declined": "decline",
    "problem": "decline",
}


def answerability(case: Case) -> tuple[str, ...]:
    """The answerability kinds a case accepts, in ``answer``, ``candidates``, ``no_data``,
    ``decline`` order: each accepted status of the case or its parts, and each accepted
    kind other than ``resolution`` (which the statuses speak for)."""
    expect = case.expect
    accepted: set[ExpectedKind | StatusKey] = set(expect.kinds - {"resolution"})
    for keyed in [expect, *(expect.parts or [])]:
        accepted.update(keyed.accepted_statuses)
    kinds = {_ANSWERABILITY[key] for key in accepted}
    return tuple(k for k in ("answer", "candidates", "no_data", "decline") if k in kinds)


def case_tags(corpus_case: CorpusCase) -> tuple[str, ...]:
    """A case's run record tags: its case file, then ``axis:value`` for each of its tags,
    its ``intent`` and the ``answerability`` its accepted answers imply.

    The case file (``corpus/dac.yaml``) stays the first tag, where earlier records have it.
    """
    case = corpus_case.case
    tags = [corpus_case.source]
    for axis, value in case.tags.items():
        values = value if isinstance(value, list) else [value]
        tags.extend(f"{axis}:{v}" for v in values)
    if case.intent is not None:
        tags.append(f"intent:{case.intent}")
    tags.extend(f"answerability:{kind}" for kind in answerability(case))
    return tuple(dict.fromkeys(tags))


def _case_tags(case: AnyReportCase | AnyReportCaseFailure) -> tuple[str, ...]:
    if not isinstance(case.metadata, CorpusCase):
        raise TypeError(f"case {case.name!r} has no corpus metadata")
    return case_tags(case.metadata)


def _infra_fault(case: AnyReportCase | AnyReportCaseFailure) -> FaultClass | None:
    """Return an infra fault for a case whose scored sample is infra, else no fault."""
    output = getattr(case, "output", None)
    return FaultClass.INFRA if isinstance(output, ScoredAnswer) and output.infra else None


def _trace_id(case: AnyReportCase | AnyReportCaseFailure) -> str | None:
    """Return the trace id the scored sample's response includes."""
    output = getattr(case, "output", None)
    return output.trace_id if isinstance(output, ScoredAnswer) else None
