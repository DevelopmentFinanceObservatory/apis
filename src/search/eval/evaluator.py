"""The check registry as one Pydantic Evals evaluator. Each task scores its samples, as adaptive
sampling needs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from dfo_evals.checks import verdict
from dfo_evals.records import Verdict as RecordVerdict
from pydantic_evals.evaluators import EvaluationReason, Evaluator, EvaluatorContext

from search.eval.checks import ANSWER
from search.eval.checks.base import Result, Verdict
from search.eval.corpus_dataset import CaseInputs, CorpusCase


@dataclass(frozen=True)
class ScoredAnswer:
    """`infra` means the sample measures the environment rather than Search."""

    results: Mapping[str, Result]
    infra: bool
    trace_id: str | None


def answer_is_infra(results: Mapping[str, Result], *, run_failed: bool) -> bool:
    """A definite `answer` failure is a finding whatever else could not be read, as the gate's exit
    code treats it.
    """
    answer = results[ANSWER]
    return run_failed or (answer.infra and answer.verdict is not Verdict.FAIL)


def check_label(result: Result) -> EvaluationReason:
    return verdict(RecordVerdict(result.verdict.value), result.detail or None)


@dataclass
class SearchChecks(Evaluator[CaseInputs, ScoredAnswer, CorpusCase]):
    def get_default_evaluation_name(self) -> str:
        return ANSWER

    def evaluate(
        self, ctx: EvaluatorContext[CaseInputs, ScoredAnswer, CorpusCase]
    ) -> dict[str, EvaluationReason]:
        """Raises:
        ValueError: the results lack the `answer` check.
        """
        if ANSWER not in ctx.output.results:
            raise ValueError(f"case {ctx.name!r}: the scored sample has no {ANSWER!r} result")
        return {name: check_label(result) for name, result in ctx.output.results.items()}
