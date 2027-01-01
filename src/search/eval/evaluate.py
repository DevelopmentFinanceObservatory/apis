"""Evaluate the corpus dataset, stopping at the first crash, which is a fault in the driver and not
a verdict.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic_evals import Dataset
from pydantic_evals.reporting import EvaluationReport


async def evaluate_or_raise[InputsT, OutputT, MetadataT](
    dataset: Dataset[InputsT, OutputT, MetadataT],
    task: Callable[[InputsT], Awaitable[OutputT]],
    *,
    name: str,
    max_concurrency: int,
) -> EvaluationReport[InputsT, OutputT, MetadataT]:
    """Raises:
    Exception: the first exception a task raised.
    RuntimeError: an evaluator raised.
    """
    first: list[BaseException] = []
    evaluation: asyncio.Future[Any] | None = None

    async def guarded(inputs: InputsT) -> OutputT:
        try:
            return await task(inputs)
        except Exception as exc:
            if not first:
                first.append(exc)
                if evaluation is not None:
                    evaluation.cancel()
            raise

    evaluation = asyncio.ensure_future(
        dataset.evaluate(guarded, name=name, max_concurrency=max_concurrency, progress=False)
    )
    try:
        report = await evaluation
    except asyncio.CancelledError:
        if first:
            raise first[0] from None
        raise
    if first:
        raise first[0]
    if report.failures:
        messages = [f"{failure.name}: {failure.error_message}" for failure in report.failures]
        raise RuntimeError(f"{len(messages)} case(s) failed outside their task: {messages}")
    evaluator_failures = [
        (case.name, failure) for case in report.cases for failure in case.evaluator_failures
    ]
    if evaluator_failures:
        for case_name, failure in evaluator_failures:
            print(
                f"evaluator crashed on case {case_name}:\n{failure.error_stacktrace}",
                file=sys.stderr,
            )
        messages = [
            f"{case_name}: {failure.error_message}" for case_name, failure in evaluator_failures
        ]
        raise RuntimeError(f"the evaluator crashed on {len(messages)} case(s): {messages}")
    return report
