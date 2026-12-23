"""Mirror the case files to Langfuse, and run the nightly against a deployed app.

``python -m search.eval.sync`` keeps one Langfuse dataset per case file, ``search-<stem>``,
whose metadata names the file. It writes one item per case, keyed by case id, through
``dfo_evals.langfuse_sink.upsert_items``, which writes only missing or changed items. The item's input is the case's request as its case file authors it, keyed by
its case id (``corpus_dataset.CaseInputs``), and its expected output is the case's
``expect`` with families expanded. It archives every active item whose case is gone,
including the items of a deleted case file. A plain sync opens no graph release. It exits
3 when Langfuse or the network fails the project check, and 2 on keys Langfuse refuses or
any other error.

``python -m search.eval.sync --nightly URL`` loads the app's schema and the served graph
release, syncs the datasets, then runs every eligible case on the app at URL as the corpus
dataset (``search.eval.corpus_dataset``): one post per case, or ``repeat`` posts for a case
that sets it. ``--tier core`` runs only the core cases. The sync and the push still read
every case, since the sync archives an item whose case it is not given. Every post sets
``response_options.skip_cache``, so the app answers each case as a first-time query, past
its answer caches; an app that refuses it, because the identity
the nightly calls it as is not in its ``SEARCH_SKIP_CACHE_SERVICE_ACCOUNTS``, crashes the
run (exit 2). ``--no-skip-cache`` leaves the option out, and the manifest records
``skip_cache`` false: the nightly workflow passes it off ``dev``, where it runs as the eval
reader, which the app does not allow to skip its caches. It scores each case's first
sample with the gate's checks and the derived ``answer`` check. A case whose first round
earns more samples (``search.eval.sampling``: a check outside its ``known_failure`` failed
or went unreached, or a known failure passed) takes more, up to 3 in all, unless it would
start them past the extension cutoff (``NIGHTLY_EXTENSION_CUTOFF_S``), and the gate judges
each check on every sample, so a check that passed on one sample is unstable rather than failing. Every sample is scored with every
check, so ``answer`` reads the same checks on each, and a later sample lost to
infrastructure is left out, with a line in the summary. Unlike the
gate, which fails ``task_outcome`` and marks every other check n/a, it scores a case with a
first-round post that failed on infrastructure on the error body ``{"task_error": ...}``
with every check, so checks such as ``disposition`` fail too, even when the case's other
posts answered. It lists every check that did not pass on any sample and is outside its
case's ``known_failure``, the unstable cases with how many samples ``answer`` passed
on, and the known failures that passed on every sample, which are no failure. It exits 0
when no check failed on every sample, 1 when one did, and 3 when the app's schema does not
load, when the served graph release does not open, or when a post or a
check's read failed on infrastructure and nothing else failed. A post that failed on
infrastructure is a known failure on a case whose `known_failure.checks` lists
``task_outcome``, as in the gate, for the exit code; in the record and in Langfuse its
``answer`` still fails through the other checks. Any crash exits 2, an unset
``GRAPH_RELEASE_URI`` or ``LANGFUSE_PROJECT_ID`` among them.

The nightly's results become a ``dfo-evals`` run record (``search.eval.run_record``): one
trial per eligible case of the run's tier, its first sample, scored by ``answer`` and tagged
with its case file, with the ``stability`` check saying how its samples agreed. Its id is
``nightly-<tier>-<UTC start time>``. The manifest's environment names the tier, the
sampling policy, the graph release's id, the cache bypass, the eval code's commit
(``GITHUB_SHA`` in CI, else the checkout's ``HEAD``), which
``scripts/eval_compare_runs.py`` reads to pair two nightlies as an A/A measure, and the
LLM tokens the responses reported (``run_usage``). With
``--records DIR`` the record is written under ``DIR/apis-search/<run id>/``. It is then
pushed to Langfuse as one experiment in each case file's dataset, all under one run name,
with each case's response body as its output (``dfo_evals.langfuse_sink.push_run``). Each
check scores 1 on a pass and 0 on a failure, and has no score when it is unverifiable, n/a
or unreached.

Langfuse is at fault when it does not show a push in full before its timeout, or answers
with a transport error, a 5xx or a 429. At the project check or during the sync, the
nightly then runs and records without syncing or pushing; during the push, the record is
already written. Either way it exits 1 when the checks gave 1, else 3, and the summary says
the push did not complete. Any other Langfuse error during the sync or the push, such as a
404 from an endpoint Langfuse removed, exits 2 once the record and summary are written;
keys Langfuse refuses, or keys of another project, exit 2 before anything runs. No record
or summary is written when the schema or the release fails (exit 3), or when a case's task
or the evaluator raises (exit 2, with the traceback). The experiments are named
``apis-search`` with the run's name, in place of the per-file ``nightly`` experiments of
earlier runs. The record's revision is the commit the app's ``x-dfo-commit`` header names,
or ``unknown``.

Requires ``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY`` and ``LANGFUSE_PROJECT_ID``, the
project the keys must name (``dfo_evals.langfuse_sink.connect``), and reads
``LANGFUSE_BASE_URL`` (or ``LANGFUSE_HOST``; default ``https://cloud.langfuse.com``). A
``dataset_resubmit`` case's request reads the
code index of the served graph release, and the checks read that release, so the nightly
reads ``GRAPH_RELEASE_URI`` and opens that release once, with Google credentials for a
``gs://`` URI. It also reads the graph settings and ``ORIGIN_CATALOGUE_URI`` the checks
score against.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import functools
import os
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, get_args

import httpx
from dfo_evals.langfuse_sink import (
    DatasetItemRef,
    DatasetItemSpec,
    PushIncompleteError,
    PushTimeoutError,
    UnknownCaseError,
    connect,
    push_run,
    upsert_items,
)
from dfo_evals.records import Run, RunManifest, write_run
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import GoogleAuthError
from langfuse.api import DatasetStatus
from langfuse.api.core.api_error import ApiError
from pydantic_evals.reporting import EvaluationReport

from dfo_data_tools.indexes.binding.release import bound_release, release_uri
from dfo_data_tools.platform.web.app import COMMIT_HEADER
from dfo_data_tools.release.serving.service import Release, get_release_service
from search.eval.apis_auth import apis_auth
from search.eval.cases import (
    CHECK_NAMES,
    DEFAULT_CORPUS_DIR,
    FULL_TIER,
    Case,
    Tier,
    cases_in_tier,
    expectation_hash,
    load_case_files,
)
from search.eval.checks import (
    ANSWER,
    CHECKS,
    Result,
    ScoreContext,
    Verdict,
    WireSchema,
    score_with_answer,
)
from search.eval.corpus_dataset import (
    SUITE,
    CaseInputs,
    CorpusCase,
    case_inputs,
    corpus_dataset,
    corpus_digest,
)
from search.eval.dataset import item_id_for_case
from search.eval.degradation import ModalAnswer, degradation_summary
from search.eval.evaluate import evaluate_or_raise
from search.eval.evaluator import ScoredAnswer, SearchChecks, answer_is_infra
from search.eval.gate import Judgement, Observation, Outcome, exit_code, judge
from search.eval.run_record import (
    CATALOGUE_KEY,
    EVAL_COMMIT_KEY,
    EXTENSIONS_CUT_KEY,
    GRAPH_RELEASE_KEY,
    SKIP_CACHE_KEY,
    UNKNOWN_REVISION,
    eval_commit,
    parse_run_id,
    record_manifest,
    run_record,
)
from search.eval.runner import (
    EVAL_HEADERS,
    SCHEMA_PATH,
    CaseRun,
    Sample,
    build_request,
    members_door_reader,
    run_cases,
)
from search.eval.sampling import (
    NIGHTLY_MAX_SAMPLES,
    NIGHTLY_SAMPLING,
    SAMPLING_KEY,
    stability_result,
    unstable_checks,
    wants_more_samples,
)
from search.eval.stability_text import STABILITY_CHECK
from search.eval.summary import issue_label

if TYPE_CHECKING:
    from langfuse import Langfuse

DATASET_PREFIX = "search-"
_SOURCE_KEY = "source"
_NIGHTLY_CONCURRENCY = 8
# Seconds after this module was imported, at the start of the nightly's process, past which
# no case starts its extra samples. The job's timeout is 60 minutes, and a timed-out job
# loses its summary, record, push and fingerprint. An extension started in the last
# moments before the cutoff can take about 5 minutes (its samples post together, each up
# to three 90-second attempts), the Langfuse push up to 6, and the job's setup a few before
# this process starts. The cutoff gates extensions only: a first round that overruns
# without any extra samples still times out. A case cut off is judged on its first round.
NIGHTLY_EXTENSION_CUTOFF_S: Final = 35 * 60
_PROCESS_STARTED: Final = time.monotonic()
_SCHEMA_TIMEOUT_S = 30.0
# Each case is one trial, its first sample, so the record lists trial 1 of every case.
_TRIAL: Final = 1
# The pointer of the app's refusal of response_options.skip_cache.
_SKIP_CACHE_POINTER: Final = "/response_options/skip_cache"
# Langfuse reads a comma in an experiment name as a list of names, so the sink refuses a
# revision containing one.
_REVISION_SEPARATOR: Final = ","
_PROJECT_ID_ENV: Final = "LANGFUSE_PROJECT_ID"
_DEFAULT_LANGFUSE_BASE_URL: Final = "https://cloud.langfuse.com"
_EXIT_FAILURE: Final = 1
_EXIT_INFRA: Final = 3

# Langfuse answers at or above this status when it, not the request, is at fault.
_SERVER_ERROR: Final = 500
# How much of an API error's body the summary and annotations quote.
_DESCRIBED_BODY_CHARS: Final = 200
# Langfuse answers this when it limits a client's rate, which a later run clears.
_TOO_MANY_REQUESTS: Final = 429

# What opening the served release raises when no release is published, or when its bucket or
# the credentials it needs cannot answer. `ReleaseUriMissingError` is a setup error and exits 2.
_RELEASE_INFRA_ERRORS = (OSError, GoogleAPIError, GoogleAuthError)


def dataset_name(stem: str) -> str:
    """The Langfuse dataset that mirrors ``corpus/<stem>.yaml``."""
    return f"{DATASET_PREFIX}{stem}"


def _source(stem: str) -> str:
    """The case file's path under the repository root."""
    return f"corpus/{stem}.yaml"


def case_item(case: Case, stem: str) -> DatasetItemSpec:
    """The dataset item for ``case``: its authored request keyed by its id, and its
    expectation.

    The input is ``case_inputs(case)`` as JSON, so its ``input_digest`` is the one a run
    record of the corpus dataset stores for the case.
    """
    return DatasetItemSpec(
        item_id=item_id_for_case(case, dataset_name(stem)),
        input=case_inputs(case).model_dump(mode="json"),
        expected_output=case.expect.model_dump(
            mode="json", exclude_unset=True, context={"expand": True}
        ),
        metadata={
            "id": case.id,
            "file": stem,
            "door": case.door,
            "slice": case.slice,
            "activation": case.activation,
            "tags": case.tags,
            "why": case.why,
            "known_failure": case.known_failure.model_dump(mode="json")
            if case.known_failure
            else None,
            "expectation_hash": expectation_hash(case),
        },
    )


@dataclass(frozen=True)
class Synced:
    """The item ids a sync wrote and archived, per dataset it touched."""

    written: dict[str, list[str]]
    archived: dict[str, list[str]]


def sync(by_file: Mapping[str, Sequence[Case]], *, langfuse: Langfuse) -> Synced:
    """Write every case to its file's dataset and archive the items whose case is gone.

    Each dataset is created or updated with metadata naming its case file, then its items
    go through ``upsert_items``, which writes only those absent from Langfuse or different
    there. A dataset whose metadata names a case file missing from ``by_file`` has
    every active item archived.
    """
    written: dict[str, list[str]] = {}
    archived: dict[str, list[str]] = {}
    for stem, cases in by_file.items():
        name = dataset_name(stem)
        langfuse.create_dataset(
            name=name,
            description=f"Search eval cases from {_source(stem)}",
            metadata={_SOURCE_KEY: _source(stem)},
        )
        items = [case_item(case, stem) for case in cases]
        written[name] = upsert_items(client=langfuse, dataset=name, items=items)
        archived[name] = _archive_absent(langfuse, name, {item.item_id for item in items})
    for name in _case_file_datasets(langfuse):
        if name not in archived:
            archived[name] = _archive_absent(langfuse, name, set())
    return Synced(written=written, archived=archived)


def _case_file_datasets(langfuse: Langfuse) -> list[str]:
    """Every dataset ``sync`` created, recognised by the case file its metadata names."""
    names, page = [], 1
    while True:
        listed = langfuse.api.datasets.list(page=page, limit=100)
        for dataset in listed.data:
            metadata = dataset.metadata if isinstance(dataset.metadata, dict) else {}
            if str(metadata.get(_SOURCE_KEY, "")).startswith("corpus/"):
                names.append(dataset.name)
        if page >= listed.meta.total_pages:
            return names
        page += 1


def _archive_absent(langfuse: Langfuse, name: str, kept: set[str]) -> list[str]:
    """Archive every active item of dataset ``name`` outside ``kept``. Return their ids."""
    archived = []
    for item in langfuse.get_dataset(name).items:
        if item.id not in kept and item.status == DatasetStatus.ACTIVE:
            langfuse.create_dataset_item(
                dataset_name=name, id=item.id, status=DatasetStatus.ARCHIVED
            )
            archived.append(item.id)
    return archived


_UNJUDGED_CHECKS: Final = frozenset({"agreement"})
"""Checks the nightly does not judge: its ``ScoreContext`` sets no ``run_agreement``, so
``agreement`` is n/a on every sample and would read as a fixed known failure."""


def _known(case: Case) -> frozenset[str]:
    """The checks the case marks as known failures."""
    return frozenset(case.known_failure.checks) if case.known_failure else frozenset()


@dataclass
class NightlyCase:
    """One eligible case's runs and check results. Both stay None when its task raised.

    ``run`` is the first round: one post, or ``repeat`` posts for a case that sets it.
    ``results`` are every check's results on its first sample, the case's trial 1, or on the
    error body when the round failed on infrastructure. ``extra`` lists every later sample
    that completed, the first round's and the extension's, with every check's results.
    ``extension_error`` is the extension's infrastructure error: its
    lost samples are left out of the verdicts, which the samples that completed decide.
    ``extension_cut`` marks a case that earned more samples after the nightly's extension
    deadline (``NIGHTLY_EXTENSION_CUTOFF_S``) and is judged on its first round alone.
    """

    case: Case
    file: str
    run: CaseRun | None = None
    results: dict[str, Result] | None = None
    extra: list[tuple[Sample, dict[str, Result]]] = field(default_factory=list)
    extension_error: str | None = None
    extension_cut: bool = False

    @property
    def first(self) -> Sample | None:
        """The first sample, or None when the first round failed on infrastructure."""
        if self.run is None or self.run.infra_error is not None or not self.run.samples:
            return None
        return self.run.samples[0]

    def modal_answer(self) -> ModalAnswer:
        """Group each case once by its scored sample, the first, after its retries."""
        first = self.first
        if first is None or not 200 <= first.status < 300:
            return ModalAnswer.UNANSWERED
        return ModalAnswer.DEGRADED if first.degraded else ModalAnswer.HEALTHY

    def judgements(self) -> dict[str, Judgement]:
        """Each check judged as the gate judges a new case's head samples: the first sample,
        then every extra sample that reached the check's reads."""
        known = _known(self.case)
        first = self.first
        judgements = {}
        judged = (c for c in CHECK_NAMES if c in CHECKS and c not in _UNJUDGED_CHECKS)
        for check in [*judged, ANSWER]:
            result = (self.results or {}).get(check)
            if first is None:
                infra = "run"
            elif result is None or result.infra:
                infra = "read"
            else:
                infra = None
            head = [
                Observation(
                    verdict=result.verdict if result is not None else Verdict.UNVERIFIABLE,
                    infra=infra,
                    request_rejected=first is not None and first.request_rejected,
                    degraded=first is not None and first.degraded,
                )
            ]
            # An extra sample's lost read is no evidence either way.
            head += [
                Observation(
                    verdict=extra.verdict,
                    request_rejected=sample.request_rejected,
                    degraded=sample.degraded,
                )
                for sample, results in self.extra
                if (extra := results.get(check)) is not None and not extra.infra
            ]
            judgements[check] = judge(
                check=check,
                head=head,
                known_failure=check in known,
                known_task_failure="task_outcome" in known,
                new_case=True,
            )
        return judgements

    def samples_reaching(self, check: str) -> int:
        """How many samples ``check`` read: the first, then each extra one whose read of
        it did not fail on infrastructure, as ``judgements`` counts them."""
        if self.first is None:
            return 0
        return 1 + sum(
            1
            for _, results in self.extra
            if (result := results.get(check)) is not None and not result.infra
        )

    def answer_passes(self) -> list[bool]:
        """Whether ``answer`` passed, per sample whose read of it did not fail on
        infrastructure, the first sample's included."""
        scored = [self.results or {}, *(results for _, results in self.extra)]
        return [
            r.verdict in (Verdict.PASS, Verdict.NA)
            for results in scored
            if (r := results.get(ANSWER)) is not None and not r.infra
        ]

    def stability(self) -> Result:
        """The ``stability`` check over every sample (``sampling.stability_result``)."""
        return stability_result(
            self.judgements(), known=_known(self.case), answer_passes=self.answer_passes()
        )

    def trace_id(self) -> str | None:
        """The trace id the first sample's response includes, or None."""
        first = self.first
        diagnostics = first.body.get("diagnostics") if first is not None else None
        trace_id = diagnostics.get("trace_id") if isinstance(diagnostics, dict) else None
        return trace_id if isinstance(trace_id, str) else None


@dataclass(frozen=True)
class NightlyRun:
    """The nightly's judged cases and what its run record and push read.

    Attributes:
        states: Every eligible case with its run and results, in corpus order.
        report: The Pydantic Evals report of the corpus dataset.
        dataset_digest: ``corpus_digest`` of the cases run.
        outputs: Each case's response body, or its task error, by case id and trial.
        catalogue: The build id of the origin catalogue the checks read, None when unbound.
    """

    states: list[NightlyCase]
    report: EvaluationReport[CaseInputs, ScoredAnswer, CorpusCase]
    dataset_digest: str
    outputs: dict[tuple[str, int], dict[str, Any]]
    catalogue: str | None = None


def run_usage(states: Sequence[NightlyCase]) -> dict[str, int]:
    """The run's posts and the LLM tokens its responses reported, summed over every sample.

    Every sample counts once: the first round's and each later one (``NightlyCase.extra``).
    Each count in a response's ``diagnostics.llm_usage`` is summed under its key, with
    ``posts`` counting the posts of every sample that returned an answer, retries included.
    Both are lower bounds on what the run cost: a sample lost to infrastructure does not
    keep a count of its posts, a retried post's earlier responses are not kept, and the service
    leaves its thinking tokens out of ``llm_usage``.
    """
    usage: dict[str, int] = {"posts": 0}
    for state in states:
        samples = list(state.run.samples) if state.run is not None else []
        samples += [
            sample for sample, _ in state.extra if not any(sample is seen for seen in samples)
        ]
        for sample in samples:
            usage["posts"] += sample.attempts
            diagnostics = sample.body.get("diagnostics")
            counts = diagnostics.get("llm_usage") if isinstance(diagnostics, dict) else None
            for key, value in counts.items() if isinstance(counts, dict) else ():
                if isinstance(value, int) and not isinstance(value, bool):
                    usage[key] = usage.get(key, 0) + value
    return usage


def nightly(
    by_file: Mapping[str, Sequence[Case]],
    *,
    url: str,
    ctx: ScoreContext,
    skip_cache: bool = True,
    extension_deadline: float | None = None,
) -> NightlyRun:
    """Run every eligible case of ``by_file`` on ``url`` as the corpus dataset.

    Each case's task posts it once, or ``repeat`` times for a case that sets it, with at most
    ``_NIGHTLY_CONCURRENCY`` posts in flight across the run, and with ``skip_cache`` every
    post sets ``response_options.skip_cache``. It scores the first sample with every check and
    ``answer``, or, when a post failed on infrastructure, the error body
    ``{"task_error": ...}`` with every check. A case whose first round earns more samples
    (``sampling.wants_more_samples``) takes them up to ``NIGHTLY_MAX_SAMPLES``, and is judged
    on all of them, unless it would start them past ``extension_deadline``: then it takes
    none, is marked ``extension_cut``, and is judged on its first round. The task returns
    the first sample's results with the ``stability`` check as a ``ScoredAnswer``, which
    ``SearchChecks`` labels.

    Args:
        by_file: Cases keyed by case file stem, as ``load_case_files`` returns them.
        url: The app's base URL.
        ctx: What the checks read beside the response.
        skip_cache: Whether every post sets ``response_options.skip_cache``.
        extension_deadline: The ``time.monotonic()`` reading past which no case starts its
            extra samples. None means ``NIGHTLY_EXTENSION_CUTOFF_S`` after this process
            started.

    Returns:
        The judged cases, the report, the dataset digest and each case's output.

    Raises:
        SkipCacheRefusedError: The app refused ``response_options.skip_cache``.
        Exception: The first exception a case's task raised, a fault in the nightly; the
            other cases are cancelled (``evaluate.evaluate_or_raise``).
        RuntimeError: The evaluator raised.
    """
    deadline = (
        _PROCESS_STARTED + NIGHTLY_EXTENSION_CUTOFF_S
        if extension_deadline is None
        else extension_deadline
    )
    dataset = corpus_dataset(by_file, implemented_checks=CHECKS)
    dataset.add_evaluator(SearchChecks())
    by_id = {case.id: (case, stem) for stem, cases in by_file.items() for case in cases}
    states: dict[str, NightlyCase] = {}
    outputs: dict[tuple[str, int], dict[str, Any]] = {}

    async def evaluate() -> EvaluationReport[CaseInputs, ScoredAnswer, CorpusCase]:
        """Evaluate the dataset with one bound on posts in flight and one scoring pool
        across every case, stopping at the first case that raises."""
        gate = asyncio.Semaphore(_NIGHTLY_CONCURRENCY)
        loop = asyncio.get_running_loop()
        scorers = ThreadPoolExecutor(max_workers=_NIGHTLY_CONCURRENCY)

        async def scored(case: Case, body: Mapping[str, Any]) -> dict[str, Result]:
            """Score one body on a scoring thread. The checks read the graph under the bound
            catalogue and release, so the thread runs in a copy of this context."""
            context = contextvars.copy_context()
            return await loop.run_in_executor(
                scorers,
                functools.partial(context.run, score_with_answer, case, body, ctx),
            )

        async def task(inputs: CaseInputs) -> ScoredAnswer:
            """Post one case, score its first sample, and sample it again when that earns
            more."""
            case, stem = by_id[inputs.case_id]
            state = states[case.id] = NightlyCase(case, stem)
            state.run = await _posted(
                case, url=url, samples=1, gate=gate, honour_repeat=True, skip_cache=skip_cache
            )
            first = state.first
            body = first.body if first is not None else {"task_error": state.run.infra_error}
            outputs[(case.id, _TRIAL)] = body
            state.results = await scored(case, body)
            if first is not None:
                for sample in state.run.samples[1:]:
                    state.extra.append((sample, await scored(case, sample.body)))
                more = NIGHTLY_MAX_SAMPLES - len(state.run.samples)
                if more > 0 and wants_more_samples(state.judgements(), known=_known(case)):
                    if time.monotonic() >= deadline:
                        state.extension_cut = True
                        return _scored_answer(state, first)
                    extension = await _posted(
                        case,
                        url=url,
                        samples=more,
                        gate=gate,
                        honour_repeat=False,
                        skip_cache=skip_cache,
                    )
                    state.extension_error = extension.infra_error
                    for sample in extension.samples:
                        state.extra.append((sample, await scored(case, sample.body)))
            return _scored_answer(state, first)

        with scorers:
            return await evaluate_or_raise(
                dataset, task, name=SUITE, max_concurrency=_NIGHTLY_CONCURRENCY
            )

    # A case that cannot build its request raises here, before any post.
    for eval_case in dataset.cases:
        build_request(by_id[eval_case.inputs.case_id][0], skip_cache=skip_cache)
    report = asyncio.run(evaluate())
    return NightlyRun(
        states=[states[eval_case.inputs.case_id] for eval_case in dataset.cases],
        report=report,
        dataset_digest=corpus_digest(dataset),
        outputs=outputs,
    )


def _scored_answer(state: NightlyCase, first: Sample | None) -> ScoredAnswer:
    """A judged case's task output: its first sample's results with the ``stability``
    check."""
    results = state.results or {}
    return ScoredAnswer(
        results={**results, STABILITY_CHECK: state.stability()},
        infra=answer_is_infra(results, run_failed=first is None),
        trace_id=state.trace_id(),
    )


class SkipCacheRefusedError(RuntimeError):
    """The app refused ``response_options.skip_cache``: the identity the nightly calls it as
    is not in its ``SEARCH_SKIP_CACHE_SERVICE_ACCOUNTS``. The nightly crashes (exit 2), since
    every case would otherwise fail on the refusal."""


async def _posted(
    case: Case,
    *,
    url: str,
    samples: int,
    gate: asyncio.Semaphore,
    honour_repeat: bool,
    skip_cache: bool,
) -> CaseRun:
    """Post ``case`` ``samples`` times, sharing ``gate``, and with ``skip_cache`` as given.

    Raises:
        SkipCacheRefusedError: A sample is the app refusing ``skip_cache``.
    """
    runs = await run_cases(
        [case],
        url=url,
        samples=samples,
        concurrency=1,
        gate=gate,
        honour_repeat=honour_repeat,
        skip_cache=skip_cache,
    )
    run = runs[case.id]
    if any(_refuses_skip_cache(sample) for sample in run.samples):
        raise SkipCacheRefusedError(
            f"{url} refused response_options.skip_cache on case {case.id!r}: list the "
            "identity the nightly calls it as in the service's "
            "SEARCH_SKIP_CACHE_SERVICE_ACCOUNTS"
        )
    return run


def _refuses_skip_cache(sample: Sample) -> bool:
    """Whether ``sample`` is the app's refusal of ``response_options.skip_cache``."""
    return sample.request_rejected and sample.body.get("pointer") == _SKIP_CACHE_POINTER


def push_nightly(
    run: Run,
    *,
    by_file: Mapping[str, Sequence[Case]],
    outputs: Mapping[tuple[str, int], object],
    client: Langfuse,
) -> str:
    """Push the nightly's run record to Langfuse, each case under the item ``sync`` keeps.

    Args:
        run: The nightly's run record.
        by_file: The cases the run and the sync read, keyed by case file stem.
        outputs: Each case's response body by case id and trial.
        client: A Langfuse client for the project (``dfo_evals.langfuse_sink.connect``).

    Returns:
        The experiment run name, shared by every case file's experiment.

    Raises:
        UnknownCaseError: The run has a case not listed in any case file.
    """
    refs = {
        case.id: DatasetItemRef(
            dataset=dataset_name(stem), item_id=item_id_for_case(case, dataset_name(stem))
        )
        for stem, cases in by_file.items()
        for case in cases
    }

    def item_of(case_id: str) -> DatasetItemRef:
        """The dataset item that mirrors ``case_id``."""
        if case_id not in refs:
            raise UnknownCaseError(f"case {case_id!r} is in no case file")
        return refs[case_id]

    return push_run(client=client, run=run, item_of=item_of, outputs=outputs)


def nightly_markdown(
    states: Sequence[NightlyCase],
    *,
    manifest: RunManifest,
    experiment: str | None,
    record: Path | None,
    push_error: str | None = None,
) -> str:
    """The nightly summary: what the run read, unmarked failures and infrastructure losses
    check by check, the unstable cases with how often ``answer`` passed, the known failures
    that passed on every sample, then where the run went and the tokens it used.

    Args:
        states: The nightly's judged cases.
        manifest: The run record's manifest, whose revision, eval commit, ``skip_cache``
            and graph release head the summary, and whose ``tier`` the counts name (full
            when it names none).
        experiment: The Langfuse experiment run name, or None when the push did not
            complete.
        record: The run record's directory, or None when none was written.
        push_error: Why the push did not complete, or None.
    """
    tier = manifest.environment.get("tier", FULL_TIER)
    failures, infra, unstable, lost, fixed, cut = [], [], [], [], [], []
    for state in states:
        where = f"`{state.case.id}` ({state.file})"
        judgements = state.judgements()
        if checks := unstable_checks(judgements, known=_known(state.case)):
            passes = state.answer_passes()
            unstable.append(
                f"- {where}: `answer` passed {sum(passes)} of {len(passes)} samples; "
                f"unstable: {', '.join(f'`{c}`' for c in checks)}"
            )
        if state.extension_cut:
            cut.append(f"- {where}: judged on its first round")
        if state.extension_error is not None:
            lost.append(
                f"- {where} extra samples: {state.extension_error} (judged on the samples "
                "that completed)"
            )
        for check, judgement in judgements.items():
            if judgement.fixed:
                marker = state.case.known_failure
                issue = issue_label(marker.issue if marker is not None else None)
                n = state.samples_reaching(check)
                # A fixed case takes NIGHTLY_MAX_SAMPLES samples unless it was cut at the
                # extension deadline, so fewer readings mean it was cut or some were lost.
                # The fix stays unconfirmed either way.
                if state.extension_cut:
                    advice = "not resampled past the extension cutoff, not yet confirmed"
                elif n < NIGHTLY_MAX_SAMPLES:
                    advice = f"only {n} samples read it, not yet confirmed"
                else:
                    advice = f"remove `{check}` from the case's `known_failure`"
                fixed.append(
                    f"- {where} `{check}` ({issue}): passed on {n} of {n} samples; {advice}"
                )
            if judgement.outcome == Outcome.INFRA:
                error = state.run.infra_error if state.run is not None else "the task raised"
                infra.append(f"- {where} `{check}`: {error or 'a check read failed'}")
            elif judgement.blocks:
                result = (state.results or {}).get(check)
                detail = result.detail if result is not None and result.detail else "no pass"
                trace = state.trace_id()
                failures.append(
                    f"- {where} `{check}`: {detail}" + (f" (trace `{trace}`)" if trace else "")
                )
    lines = [
        "## Nightly Search eval",
        "",
        *_run_header(manifest),
        "",
        f"{len(states)} eligible cases ({tier} run); {len(failures)} unmarked failing checks; "
        f"{len(infra)} checks lost to infrastructure; {len(unstable)} unstable cases; "
        f"{len(fixed)} fixed known failures"
        + (f"; {len(cut)} cases not resampled." if cut else "."),
        degradation_summary(state.modal_answer() for state in states),
        "",
        f"Sampling: {NIGHTLY_SAMPLING}. A failure counts only when it failed on every "
        "sample; a check that passed on some is unstable.",
    ]
    sections = (
        ("Unmarked failures", failures),
        ("Unstable", unstable),
        ("Infrastructure", infra + lost),
        ("Fixed known failures", fixed),
        ("Not resampled: past the extension cutoff", cut),
    )
    for title, entries in sections:
        if entries:
            lines += ["", f"### {title}", "", *entries]
    if experiment is not None:
        langfuse = f"- Langfuse experiment: `{experiment}`"
    else:
        langfuse = (
            f"- Langfuse: the push did not complete ({push_error or 'no push'}); Langfuse has "
            "no experiment, or a partial one, for this night"
        )
        if record is not None:
            langfuse += ", and the run record holds it in full"
    record_line = (
        f"- Run record: `{record.parent.name}/{record.name}/`, written on the runner; on "
        "`dev` the next step uploads it to the eval runs bucket, its only kept copy"
        if record is not None
        else "- Run record: not written"
    )
    usage = run_usage(states)
    tokens = ", ".join(f"{key} {value:,}" for key, value in usage.items() if key != "posts")
    usage_line = (
        f"- Usage, lower bounds: {usage['posts']:,} posts, retries included, from samples "
        f"that answered; tokens the responses reported: {tokens or 'none'}"
    )
    lines += ["", "### Run", "", langfuse, record_line, usage_line]
    return "\n".join(lines) + "\n"


def _run_header(manifest: RunManifest) -> list[str]:
    """What the run read, from its manifest: the app's revision, the eval code's commit,
    whether every post skipped the app's caches, the graph release and the origin catalogue."""
    env = manifest.environment

    def value(key: str) -> str:
        return f"`{env[key]}`" if key in env else "not recorded"

    return [
        f"- App revision: `{manifest.revision}`",
        f"- Eval commit: {value(EVAL_COMMIT_KEY)}",
        f"- `skip_cache`: {value(SKIP_CACHE_KEY)}",
        f"- Graph release: {value(GRAPH_RELEASE_KEY)}",
        f"- Origin catalogue: {value(CATALOGUE_KEY)}",
    ]


def nightly_exit_code(states: Sequence[NightlyCase]) -> int:
    """1 on an unmarked failure, else 3 on infrastructure, else 0 (``gate.exit_code``)."""
    return exit_code(j.outcome for s in states for j in s.judgements().values())


def _project_id() -> str:
    """The Langfuse project the sync and the nightly write to, from ``LANGFUSE_PROJECT_ID``.

    Raises:
        RuntimeError: The variable is unset or empty.
    """
    project_id = os.environ.get(_PROJECT_ID_ENV, "")
    if not project_id:
        raise RuntimeError(f"{_PROJECT_ID_ENV} is unset, so the keys' project cannot be checked")
    return project_id


def _connect(project_id: str) -> Langfuse:
    """A Langfuse client for ``project_id``, from the environment's keys and base URL.

    The client sends on a separate tracer provider, so ``LANGFUSE_SAMPLE_RATE`` does not
    thin what it writes, and ``connect`` refuses keys of another project and
    ``LANGFUSE_TRACING_ENABLED=false``.

    Raises:
        _InfraError: Langfuse did not answer the project check: the network failed, or it
            answered 5xx or 429. Keys it refuses, or keys of another project, raise as they
            are.
    """
    try:
        return connect(
            public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
            secret_key=os.environ.get("LANGFUSE_SECRET_KEY", ""),
            base_url=os.environ.get("LANGFUSE_BASE_URL")
            or os.environ.get("LANGFUSE_HOST")
            or _DEFAULT_LANGFUSE_BASE_URL,
            project_id=project_id,
        )
    except (httpx.HTTPError, ApiError) as exc:
        if not _langfuse_at_fault(exc):
            raise
        raise _InfraError(f"Langfuse did not answer: {_describe(exc)}") from exc


def _describe(exc: BaseException) -> str:
    """A short, one-line account of an error, for the summary and annotations: an API error
    as its status and the start of its body, without the response headers it prints."""
    if isinstance(exc, ApiError):
        return f"ApiError {exc.status_code}: {repr(exc.body)[:_DESCRIBED_BODY_CHARS]}"
    return " ".join(f"{type(exc).__name__}: {exc}".split())


def _command_text(text: str) -> str:
    """Escape text for a GitHub Actions workflow command, which ends at a newline."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _langfuse_at_fault(exc: BaseException) -> bool:
    """Whether ``exc`` is Langfuse or the network failing, which a later run clears: a push
    Langfuse did not show in full, a transport error, a 5xx, a 429, or an API error with no
    status. Any other API error, such as a 404 from an endpoint Langfuse removed, is a fault
    in the request that every run would repeat."""
    if isinstance(exc, PushIncompleteError | PushTimeoutError | httpx.HTTPError):
        return True
    if isinstance(exc, ApiError):
        status = exc.status_code
        return status is None or status >= _SERVER_ERROR or status == _TOO_MANY_REQUESTS
    return False


class _InfraError(Exception):
    """A read the run needs before any case failed on infrastructure. ``main`` exits 3."""


def _schema(url: str) -> tuple[Any, str]:
    """The search schema the app at ``url`` serves, and the commit its response names.

    The commit is ``unknown`` when the ``x-dfo-commit`` header is absent or empty, or when
    it has a comma, which a pushed run's revision cannot contain.
    """
    try:
        response = httpx.get(
            f"{url.rstrip('/')}{SCHEMA_PATH}",
            timeout=_SCHEMA_TIMEOUT_S,
            headers=EVAL_HEADERS,
            auth=apis_auth(),
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise _InfraError(f"{type(exc).__name__}: {exc}") from exc
    revision = response.headers.get(COMMIT_HEADER, "").strip()
    if not revision or _REVISION_SEPARATOR in revision:
        revision = UNKNOWN_REVISION
    return response.json(), revision


def _open_release() -> Release:
    """The release the process-wide release service serves, opened from ``GRAPH_RELEASE_URI``
    on the first call."""
    try:
        return get_release_service().snapshot()
    except _RELEASE_INFRA_ERRORS as exc:
        raise _InfraError(
            f"the graph release at {release_uri()} did not open: {type(exc).__name__}: {exc}"
        ) from exc


def _sync(by_file: Mapping[str, Sequence[Case]], langfuse: Langfuse) -> None:
    """``sync``, printing how many items it wrote and which it archived."""
    synced = sync(by_file, langfuse=langfuse)
    for name, ids in synced.archived.items():
        wrote = len(synced.written.get(name, []))
        print(
            f"{name}: wrote {wrote}, archived {len(ids)}" + (f" ({', '.join(ids)})" if ids else "")
        )


def _run_nightly(
    by_file: Mapping[str, Sequence[Case]],
    url: str,
    schema: Mapping[str, Any],
    release: Release,
    *,
    skip_cache: bool = True,
) -> NightlyRun:
    """``nightly`` under the served origin catalogue and ``release``, with live clients."""
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
    from search.eval.live_clients import score_clients

    # The graph client reads under a bound origin catalogue and graph release. The tasks, the
    # requests they build and the scoring threads inherit both bindings.
    catalogue = get_catalogue_service().snapshot()
    with score_clients() as clients, bound_catalogue(catalogue), bound_release(release):
        ctx = ScoreContext(
            schema=WireSchema.from_document(schema),
            graph=clients.graph,
            sdmx=clients.sdmx,
            coverage=clients.coverage,
            members=members_door_reader(url),
        )
        run = nightly(by_file, url=url, ctx=ctx, skip_cache=skip_cache)
    return replace(run, catalogue=catalogue.build_id)


def main(argv: Sequence[str] | None = None) -> int:
    """Sync the case files, or run the nightly, and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--nightly", metavar="URL", help="run the nightly on URL")
    parser.add_argument("--summary", type=Path, help="write the nightly Markdown summary here")
    parser.add_argument(
        "--records",
        type=Path,
        help="write the nightly's run record under this root, as <root>/apis-search/<run id>/",
    )
    parser.add_argument(
        "--run-id",
        type=parse_run_id,
        help="the nightly run record's id (default: nightly-<tier>-<UTC start time>)",
    )
    parser.add_argument(
        "--tier",
        choices=get_args(Tier.__value__),
        default=FULL_TIER,
        help="the cases the nightly runs: core, or every eligible case (default: full)",
    )
    parser.add_argument(
        "--no-skip-cache",
        dest="skip_cache",
        action="store_false",
        help="let the nightly's posts read the app's caches, for an app that serves the eval "
        "profile or refuses skip_cache to the caller, such as one on localhost or the dev "
        "service called as the eval reader",
    )
    args = parser.parse_args(argv)
    if (
        args.records or args.run_id or args.tier != FULL_TIER or not args.skip_cache
    ) and not args.nightly:
        parser.error("--records, --run-id, --tier and --no-skip-cache are the nightly's")
    # A crash must not read as an unmarked failure (1) or infrastructure (3), which the
    # nightly workflow can report and pass, so every unexpected error exits 2.
    try:
        return _main(args)
    except Exception:
        traceback.print_exc()
        return 2


def _main(args: argparse.Namespace) -> int:
    """Run the sync, or the nightly, that ``args`` select; return the exit code."""
    by_file = load_case_files(args.corpus_dir)
    if args.nightly:
        return _main_nightly(args, by_file)
    try:
        langfuse = _connect(_project_id())
    except _InfraError as exc:
        print(f"eval infrastructure error: {exc}", file=sys.stderr)
        return _EXIT_INFRA
    try:
        _sync(by_file, langfuse)
    finally:
        langfuse.shutdown()
    return 0


def _main_nightly(args: argparse.Namespace, by_file: Mapping[str, Sequence[Case]]) -> int:
    """Sync, run the nightly, record and push it, and write its summary.

    One Langfuse client, checked against ``LANGFUSE_PROJECT_ID`` before anything is read or
    written, syncs the datasets and pushes the run, so keys of another project write nothing.
    When Langfuse or the network fails that check, the nightly still runs and writes its
    record, skipping the sync and the push, which the summary reports as lost to
    infrastructure.

    Returns:
        The nightly's exit code: 3 when Langfuse, the schema or the release does not answer,
        unless the checks found an unmarked failure (1).
    """
    project_id = _project_id()
    try:
        langfuse: Langfuse | None = _connect(project_id)
        unreachable = None
    except _InfraError as exc:
        print(f"eval infrastructure error: {exc}", file=sys.stderr)
        langfuse = None
        unreachable = (
            f"Langfuse did not answer at the start, so nothing was synced or pushed ({exc})"
        )
    try:
        return _nightly_with(args, by_file, langfuse, unreachable=unreachable)
    finally:
        if langfuse is not None:
            langfuse.shutdown()


def _nightly_with(
    args: argparse.Namespace,
    by_file: Mapping[str, Sequence[Case]],
    langfuse: Langfuse | None,
    *,
    unreachable: str | None,
) -> int:
    """``_main_nightly``'s body. With no client, ``unreachable`` says why, and the run
    skips the sync and the push."""
    started_at = datetime.now(UTC)
    try:
        # The app's schema loads first, so an outage of the app reads as one.
        schema, revision = _schema(args.nightly)
        release = _open_release()
        sync_crash: Exception | None = None
        if langfuse is not None:
            try:
                _sync(by_file, langfuse)
            except Exception as exc:
                # The run goes on without Langfuse either way, so its record and summary are
                # written. A sync error Langfuse is not at fault for is raised after them.
                langfuse = None
                if _langfuse_at_fault(exc):
                    print(
                        f"eval infrastructure error: the dataset sync failed: {_describe(exc)}",
                        file=sys.stderr,
                    )
                    unreachable = f"Langfuse failed during the dataset sync, so the run was not pushed ({_describe(exc)})"
                else:
                    sync_crash = exc
                    unreachable = (
                        f"the dataset sync failed, so the run was not pushed ({_describe(exc)})"
                    )
        # Only the tier's cases run. The sync and the push read every case.
        run = _run_nightly(
            cases_in_tier(by_file, args.tier),
            args.nightly,
            schema,
            release,
            skip_cache=args.skip_cache,
        )
    except _InfraError as exc:
        print(f"eval infrastructure error: {exc}", file=sys.stderr)
        return _EXIT_INFRA

    usage = {f"usage_{key}": str(value) for key, value in run_usage(run.states).items()}
    manifest = record_manifest(
        run_id=args.run_id or started_at.strftime(f"nightly-{args.tier}-%Y%m%dT%H%M%SZ"),
        started_at=started_at,
        finished_at=datetime.now(UTC),
        revision=revision,
        environment={
            "url": args.nightly,
            "tier": args.tier,
            SAMPLING_KEY: NIGHTLY_SAMPLING,
            SKIP_CACHE_KEY: str(args.skip_cache).lower(),
            GRAPH_RELEASE_KEY: release.release_id,
            **({CATALOGUE_KEY: run.catalogue} if run.catalogue else {}),
            EVAL_COMMIT_KEY: eval_commit(),
            EXTENSIONS_CUT_KEY: str(sum(state.extension_cut for state in run.states)),
            **usage,
        },
        dataset_digest=run.dataset_digest,
    )
    record = run_record(
        run.report,
        manifest=manifest,
        modal_answers={state.case.id: state.modal_answer() for state in run.states},
    )
    path = write_run(root=args.records, run=record) if args.records else None
    code = nightly_exit_code(run.states)

    # The summary is written whatever the push does, so a push that fails after a full run
    # keeps the run's findings. Langfuse or the network failing (``_langfuse_at_fault``) is
    # infrastructure, which an unmarked failure outranks. Any other push error is a crash,
    # raised once the summary is written.
    experiment, push_error, crash = None, None, sync_crash
    if langfuse is None:
        push_error = unreachable
        if crash is None:
            code = _EXIT_FAILURE if code == _EXIT_FAILURE else _EXIT_INFRA
    else:
        try:
            experiment = push_nightly(record, by_file=by_file, outputs=run.outputs, client=langfuse)
        except Exception as exc:
            push_error = _describe(exc)
            if _langfuse_at_fault(exc):
                code = _EXIT_FAILURE if code == _EXIT_FAILURE else _EXIT_INFRA
            else:
                crash = exc

    markdown = nightly_markdown(
        run.states, manifest=manifest, experiment=experiment, record=path, push_error=push_error
    )
    print(markdown)
    if args.summary:
        args.summary.write_text(markdown, encoding="utf-8")
    if push_error is not None and os.environ.get("GITHUB_ACTIONS") == "true":
        # The nightly's usual exit 1 would hide a failed push, so it gets its annotation.
        print(
            f"::warning::{_command_text(f'The nightly Langfuse push did not complete: {push_error}')}"
        )
    if crash is not None:
        raise crash
    return code


if __name__ == "__main__":
    sys.exit(main())
