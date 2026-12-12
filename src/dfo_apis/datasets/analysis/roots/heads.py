from __future__ import annotations

from collections.abc import Mapping

from dfo_apis.datasets.analysis.runner.requests import AnalysisPending
from dfo_apis.datasets.serving.heads.heads import JudgedHead, judge_head, served_spec, settle_head
from dfo_apis.datasets.serving.operations.submit import (
    OPERATION_SUBMIT_RETRY_AFTER_MS,
    OperationSubmitted,
)
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.refusals.refresh import RefreshRebuildFailed
from dfo_apis.stores.specs.reader import StoredDefinition

__all__ = [
    "settle_heads",
]


def _settled(
    served: StoredDefinition,
    *,
    deps: DefinitionDeps,
    trace_id: str | None,
    unusable: str | None = None,
    inline: bool = True,
    judged: JudgedHead | None = None,
) -> str:
    """The dataset version a newest root of `served` reads once its head is settled
    (`doors.definition.settle_head`, given `unusable`, `inline` and `judged`).

    Raises:
        AnalysisPending: The rebuild runs past the inline budget, or is not run inline,
            naming its operation.
        RefreshRebuildFailed: The rebuild failed and will not be retried.
    """
    try:
        return settle_head(
            stored=served,
            deps=deps,
            trace_id=trace_id,
            unusable=unusable,
            inline=inline,
            judged=judged,
        )
    except OperationSubmitted as submitted:
        operation = submitted.operation
        if operation.state == "failed":
            raise RefreshRebuildFailed(
                operation_id=operation.id,
                refusal_code=operation.refusal_code,
                refusal=operation.refusal,
            ) from None
        raise _pending(operation.id) from None


def settle_heads(
    heads: Mapping[str, str],
    *,
    deps: DefinitionDeps,
    trace_id: str | None,
    unusable: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The dataset version each newest dataset `heads` names reads, each head settled in turn
    (`_settled`), for a request keyed by a source given `settled` (`HeadsUnsettled`). `heads`
    maps each served id to an id a root posted it under. The posted id is resolved again here,
    and each version is filed under the served id that resolution names, the definition it
    settled, so a registry change since keying files no version under a definition it was
    not read from, and two posted ids that now name one definition settle it once. `unusable`
    maps a served id to the digest of a stored frame of its head's version a read found missing
    or corrupt, so that head rebuilds (`HeadFrameUnreadable`).

    Every head is judged first, a kept head's frame renewed when aged and nothing rebuilt
    (`doors.definition.judge_head`). The first `analysis_settle_inline_rebuilds` heads that
    need a rebuild then rebuild inline, and every other one submits its rebuild as an
    operation before they start, so one request's settle does a bounded share of inline work
    while its operations run. At 0 every rebuild is submitted. Every head is settled before a
    pending one answers, so one pending answer names every rebuild the request waits on.

    Raises:
        AnalysisPending: A rebuild runs past the inline budget or past the inline rebuilds,
            every such rebuild named.
        RefreshRebuildFailed: A rebuild failed and will not be retried.
        As `served_spec` and `settle_head`.
    """
    settled: dict[str, str] = {}
    pending: list[AnalysisPending] = []
    # Two posted ids a registry change has moved to one served definition settle it once.
    distinct: dict[str, StoredDefinition] = {}
    for posted in heads.values():
        stored = served_spec(spec_id=posted, deps=deps, trace_id=trace_id)
        distinct.setdefault(stored.spec_id, stored)
    served = list(distinct.values())
    judged = [
        judge_head(
            stored=stored,
            deps=deps,
            trace_id=trace_id,
            unusable=(unusable or {}).get(stored.spec_id),
        )
        for stored in served
    ]
    kept = [index for index, head in enumerate(judged) if head.version is not None]
    cold = [index for index, head in enumerate(judged) if head.version is None]
    inline = cold[: deps.settings.analysis_settle_inline_rebuilds]
    for index in [*kept, *cold[len(inline) :], *inline]:
        stored = served[index]
        try:
            settled[stored.spec_id] = _settled(
                stored,
                deps=deps,
                trace_id=trace_id,
                unusable=(unusable or {}).get(stored.spec_id),
                inline=index in inline,
                judged=judged[index],
            )
        except AnalysisPending as waiting:
            pending.append(waiting)
    if pending:
        raise AnalysisPending(
            operations=list(
                dict.fromkeys(operation for waiting in pending for operation in waiting.operations)
            ),
            retry_after_s=max(waiting.retry_after_s for waiting in pending),
        )
    return settled


def _pending(operation_id: str) -> AnalysisPending:
    return AnalysisPending(
        operations=(operation_id,), retry_after_s=OPERATION_SUBMIT_RETRY_AFTER_MS / 1000
    )
