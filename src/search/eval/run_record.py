"""The `dfo-evals` run record of an `apis-search` run."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from dfo_evals.records import FaultClass, Run, RunManifest, SafeName
from dfo_evals.report import AnyReportCase, AnyReportCaseFailure, run_from_report
from pydantic import TypeAdapter, ValidationError
from pydantic_evals.reporting import EvaluationReport

from search.eval.cases import Case, ExpectedKind, StatusKey
from search.eval.checks import ANSWER
from search.eval.corpus_dataset import SUITE, CorpusCase
from search.eval.degradation import ModalAnswer
from search.eval.evaluator import ScoredAnswer

_RUN_ID: TypeAdapter[str] = TypeAdapter(SafeName)


def parse_run_id(value: str) -> str:
    try:
        return _RUN_ID.validate_python(value)
    except ValidationError as exc:
        raise argparse.ArgumentTypeError(
            f"run id {value!r} must start with a letter or digit and hold only letters, "
            "digits, '.', '_' and '-'"
        ) from exc


def record_manifest(
    *,
    run_id: str,
    started_at: datetime,
    finished_at: datetime,
    revision: str,
    environment: dict[str, str],
    dataset_digest: str,
) -> RunManifest:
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
    expect = case.expect
    accepted: set[ExpectedKind | StatusKey] = set(expect.kinds - {"resolution"})
    for keyed in [expect, *(expect.parts or [])]:
        accepted.update(keyed.accepted_statuses)
    kinds = {_ANSWERABILITY[key] for key in accepted}
    return tuple(k for k in ("answer", "candidates", "no_data", "decline") if k in kinds)


def case_tags(corpus_case: CorpusCase) -> tuple[str, ...]:
    """The case file stays the first tag, where earlier records have it."""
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
    output = getattr(case, "output", None)
    return FaultClass.INFRA if isinstance(output, ScoredAnswer) and output.infra else None


def _trace_id(case: AnyReportCase | AnyReportCaseFailure) -> str | None:
    output = getattr(case, "output", None)
    return output.trace_id if isinstance(output, ScoredAnswer) else None
