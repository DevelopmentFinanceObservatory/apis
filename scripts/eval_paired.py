#!/usr/bin/env python3
"""Score the eval cases on running Search apps: the paired gate, or one side alone.

Paired mode (``--head-url``, ``--base-url``, ``--base-ref``) loads the cases at head and
the base corpus from ``git show <base-ref>:corpus/...``, runs every eligible case on the
head app, and scores every sample. Beside the head round it runs the base probe: one base
sample of every case that is not new, scored with the head case. Both rounds share one
bound of ``--concurrency`` posts. The regression rules (``search.eval.gate``) never read
the probe. A case whose verdict needs base takes the probe, extended to ``--samples``, as
its base round, then one interleaved confirm round, a head sample and then a base sample,
for each candidate regression.

The probe measures improvement. Head's first sample and the first probe sample on
``answer`` give each case's ``rate_pair``, from which the PR comment
(``search.eval.summary``) computes the paired change in pass rate. A case is an
improvement candidate when every head sample passes ``answer`` and the first probe sample
is a plain failure of it: answered, neither degraded nor refused as a malformed request.
Both sides then extend to ``--samples``, and the case is improved only when every head
sample still passes, every base sample still fails plainly, and the confirm round agrees.
Each case's ``movement`` (``case_movement``) names what the change did to it.

The eval is advisory: the reviewer decides whether a regression is acceptable. The run
writes a JSON report and a Markdown summary and exits 0 when no verdict is a regression
outcome (``search.eval.gate.BLOCKING``), 1 when one is, and 3 when a base run or a
check's graph or coverage read failed on infrastructure, or when a base pass a regression
would rest on was degraded (``base_inconclusive``). A setup error, such as an unreadable
head corpus or an unknown base ref, or any crash exits 2.

A head sample that fails on infrastructure (a 502, 503 or 504, a timeout, a transport
error) is retried twice, except the app's own request timeout (a 504 whose problem body
has code ``timeout``), which a retry would only repeat. A sample still failing fails
``task_outcome`` and ``answer`` and is n/a on every other check. A query the change makes
time out therefore goes to base, and it is a regression when base answers and the confirm
round agrees. On a case whose ``known_failure.checks`` holds ``task_outcome`` it is a known
failure.

A base sample that answers in the expected status on the wrong series or places, failing
``measure``, ``entities`` or ``provenance``, gives a head that stops answering it nothing
to regress from on ``disposition`` and ``answer``: those verdicts read
``wrong_answer_at_base``, which is no regression and which the summary lists.

Head sampling is adaptive. Each case runs once at head. A case takes the rest of its
``--samples`` and is judged on all of them when a check outside its
``known_failure.checks`` did not pass or passed only because no sample reached it, or when
a known failure passed, which is reported fixed only if it passes on every sample. A head
sample that reaches the check and passes decides a pass, so for every check scored on each
sample the verdict is the one a run of every sample gives. A check unreached on the first
sample is not settled, since a later sample may reach it and fail.
``materialisation`` is scored on the modal sample of the samples taken. A case that stops
after one sample scores it on that sample, where a run of every sample scores it on the
modal sample of all of them, so its verdict can differ when the other samples agree on
another answer. A case that stops after one sample is not reported unstable. A case that sets
``repeat`` takes at least that many samples in every round (``runner.run_cases``), and its
``agreement`` check fails on each of them unless all give one answer.

Beside the per-check verdicts, each case is judged on the derived ``answer`` check
(``search.eval.checks.base.answer_result``): per sample, a failure when any check outside
the case's known failures fails on that sample. A head that answers differently wrongly on
each sample then fails ``answer`` on every sample, though each check passes on one.

Single mode (``--single-url``) runs one app and prints every check that did not pass on
every sample, case by case, with each response's trace id. It exits 1 when a check outside
its case's ``known_failure`` passed on no sample, else 3 on a failed graph or coverage
read, else 0. A sample that fails on infrastructure fails ``task_outcome``, as at head in
paired mode.

Single mode runs the eligible cases as the corpus dataset through Pydantic Evals: each case's
task samples and judges it as above, and returns its modal sample's scores, which
``search.eval.evaluator.SearchChecks`` labels. With ``--records DIR`` it writes a
``dfo-evals`` run record under ``DIR/apis-search/<run id>/``: one trial per case, its modal
sample with every check's verdict, scored by ``answer`` and tagged with its case file. A
case whose modal sample failed on infrastructure, or whose ``answer`` is not a definite
failure and lost a read of the graph or coverage, records an infra fault, which the
results page leaves out of its scores. A definite ``answer`` failure stays a finding.
The record's id, revision and directory are fixed before any case runs, and the record is
written after the report, summary and responses. Every request is built before the first
post. The first case whose task raises cancels the others, and the run exits 2 with that
exception's traceback. An evaluator that raises does not cancel the others: once every case
has run, the run prints each evaluator failure's traceback and exits 2. Either way no
report, summary or record is written.

The record and the report can disagree on a case's ``answer``: the report passes a check
that passes on any sample, while the record holds the modal sample alone, which can fail
it. A case can therefore pass in the report and exit 0 while failing ``answer`` in the
record. The report marks such a case unstable.

``--shard K/N`` (1 <= K <= N) runs the cases whose id hashes to K - 1 modulo N (the sha256
of the id, so a case stays in its shard across runs and machines), intersected with ``--case`` and
``--file``. The same rule picks the base corpus cases the case-set diff compares, so the N
shards together report every deleted, newly ineligible or newly known failure case
exactly once. The eval gate workflow runs N shards on parallel jobs, each against its own
head and base apps, and combines their exit codes: 1 if any shard exits 1, else 3 if any
exits 3, else 0. A shard that holds no case exits 0 and its summary says so.

``--tier core`` runs the cases whose ``tier`` is ``core``, the set the eval gate runs on
every pull request, plus every case the change adds, changes or makes eligible
(``_changed_ids``) whatever its tier, so a new case's failure still shows on the pull
request; the Sunday full run of the nightly runs every eligible case. When the base corpus does not load every
case counts as new, so the run keeps to the core cases. The case-set diff ignores the tier: it lists every selected case
deleted, made ineligible or given a new known failure, compares each head case with the
base case of the same id, and under a tier also lists the cases moved out of the core
tier (``left_core``).

Scoring reads the graph, SDMX and the graph release's coverage view
(``search.eval.live_clients``), so the environment needs the same graph settings and
``GRAPH_RELEASE_URI`` as the apps, and in paired mode ``BASE_GRAPH_RELEASE_URI``, the release
base's answers are scored under. Under ``--test-accounts``, which says that every target is a test
app, it reads a dataset's members and asks every question as the test accounts of
``tests/service_accounts.py`` (``search.eval.local_proof``). A deployed app takes the token of ``search.eval.apis_auth`` instead, from an account with the ``records`` and
``publish`` grants. For a deployed service behind ``gcloud run services proxy``, set
``DFO_APIS_AUDIENCE`` to the service's own URL, and an ``http`` target on this machine gets that
token too. A target that answers 401 or 403 stops the run with exit code 2. ``RECORDS_PRINCIPAL`` and ``DATASETS_FIRST_PARTY_PRINCIPAL`` are the shared secrets of a
base build that reads them, sent beside those tokens.
``just eval-paired`` and ``just eval-run`` wrap the two modes.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import functools
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import httpx
from dfo_evals.records import write_run
from pydantic_evals.reporting import EvaluationReport

from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release, current_release
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.release.serving.service import ReleaseService, get_release_service
from search.eval.apis_auth import apis_auth, auth_error
from search.eval.cases import (
    CHECK_NAMES,
    DEFAULT_CORPUS_DIR,
    Case,
    CorpusError,
    expectation_hash,
    ineligibility,
    load_case_files,
)
from search.eval.checks import (
    ANSWER,
    CHECKS,
    MODAL_ONLY_CHECKS,
    Result,
    ScoreContext,
    Verdict,
    WireSchema,
    answer_result,
    score_with_answer,
)
from search.eval.corpus_dataset import SUITE, CaseInputs, CorpusCase, corpus_dataset, corpus_digest
from search.eval.evaluate import evaluate_or_raise
from search.eval.evaluator import ScoredAnswer, SearchChecks, answer_is_infra
from search.eval.gate import (
    CONTENT_CHECKS,
    NOT_JUDGED,
    WRONG_ANSWER_CHECKS,
    Judgement,
    Observation,
    Outcome,
    exit_code,
    is_new_case,
    judge,
)
from search.eval.live_clients import score_clients
from search.eval.local_proof import local_proof
from search.eval.run_record import parse_run_id, record_manifest, run_record
from search.eval.runner import (
    EVAL_HEADERS,
    CaseRun,
    Sample,
    build_request,
    extend_run,
    fetch_schema,
    modal_sample,
    native_release_mismatch,
    run_cases,
)
from search.eval.summary import paired_markdown, single_markdown, single_text

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
    from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage
    from search.eval.graph import GraphClient

type Side = Literal["head", "base"]
type Round = Literal["head", "base_probe", "base", "confirm_head", "confirm_base"]
type Movement = Literal[
    "regressed",
    "structural",
    "new_failing",
    "not_judged",
    "improved",
    "fixed",
    "unstable",
    "new",
    "unchanged",
]

ROUNDS: tuple[Round, ...] = ("head", "base_probe", "base", "confirm_head", "confirm_base")
BASE_ROUNDS: frozenset[Round] = frozenset({"base_probe", "base", "confirm_base"})
CORE_TIER = "core"
API_VERSION: Final = 2
# What the runner records for a 504, from the app or the gateway.
_TIMEOUT_ERROR = "HTTP 504"

# Above the engine's 45-second request deadline.
_TIMEOUT_S = 90.0


@dataclass(frozen=True)
class Reads:
    """Base answers are scored under `base_release`, or `release` when it is None."""

    catalogue: Catalogue
    release: ReleaseService
    base_release: ReleaseService | None = None
    graph: GraphClient | None = None
    sdmx: EngineSdmxClient | None = None
    coverage: ServedCoverage | None = None
    head_parser_observer: str | None = None
    base_parser_observer: str | None = None
    test_accounts: bool = False

    def context(self, schema: Mapping[str, Any], side: Side, *, url: str) -> ScoreContext:
        return ScoreContext(
            schema=WireSchema.from_openapi(schema),
            graph=self.graph,
            sdmx=self.sdmx,
            coverage=self.coverage,
            catalogue=self.catalogue,
            side=side,
            guide_index_complete=True,
            parser_observer=self.head_parser_observer
            if side == "head"
            else self.base_parser_observer,
            source_url=url,
            records_headers=grant_proof(
                "records", secret_env="RECORDS_PRINCIPAL", test_accounts=self.test_accounts
            ),
            first_party_headers=grant_proof(
                "publish",
                secret_env="DATASETS_FIRST_PARTY_PRINCIPAL",
                test_accounts=self.test_accounts,
            ),
        )


def grant_proof(grant: str, *, secret_env: str, test_accounts: bool) -> dict[str, str]:
    secret = os.environ.get(secret_env)
    return {
        **(local_proof(grant) if test_accounts else {}),
        **({"x-dfo-principal": secret} if secret else {}),
    }


def _runner_options(ctx: ScoreContext) -> dict[str, Any]:
    return {"observer_url": ctx.parser_observer, "headers": ctx.first_party_headers}


@dataclass(frozen=True)
class SampleScore:
    sample: Sample | None
    results: dict[str, Result]
    modal: bool

    @property
    def infra(self) -> bool:
        return self.sample is None

    def observation(
        self, check: str, side: Side, *, part_count: int | None = None
    ) -> Observation | None:
        result = self.results.get(check)
        if result is None:
            return None
        content = {}
        wrong_answer_check = side == "base" and check in WRONG_ANSWER_CHECKS
        if wrong_answer_check:
            content = {
                name: o
                for name in CONTENT_CHECKS
                if (o := self.observation(name, side)) is not None
            }
        return Observation(
            verdict=result.verdict,
            infra="run" if self.infra and side == "base" else ("read" if result.infra else None),
            request_rejected=self.sample is not None and self.sample.request_rejected,
            degraded=self.sample is not None and self.sample.degraded,
            run_failed=self.infra and side == "head",
            parts=result.parts,
            part_count=part_count if wrong_answer_check else None,
            content=content,
        )


@dataclass
class CaseState:
    case: Case
    file: str
    new_case: bool
    dropped_known: frozenset[str] = frozenset()
    rounds: dict[Round, list[SampleScore]] = field(default_factory=dict)
    infra_errors: dict[Round, str] = field(default_factory=dict)
    judgements: dict[str, Judgement] = field(default_factory=dict)
    first_head: SampleScore | None = None
    improvement: bool | None = None
    improvement_lost: bool = False

    def observations(self, round_: Round, check: str) -> list[Observation] | None:
        if round_ not in self.rounds:
            return None
        side: Side = "base" if round_ in BASE_ROUNDS else "head"
        scores = self.rounds[round_]
        expected = self.case.expect.parts
        part_count = len(expected) if expected is not None else None
        return [
            o
            for s in scores
            if (o := s.observation(check, side, part_count=part_count)) is not None
        ]

    @property
    def known(self) -> frozenset[str]:
        return known_checks(self.case)

    def judge(self) -> None:
        known = self.known
        for check in [*_checks(), ANSWER]:
            confirm = None
            confirm_head = self.observations("confirm_head", check)
            confirm_base = self.observations("confirm_base", check)
            if confirm_head and confirm_base:
                confirm = (confirm_head[0], confirm_base[0])
            self.judgements[check] = judge(
                check=check,
                head=self.observations("head", check) or [],
                base=self.observations("base", check),
                confirm=confirm,
                known_failure=check in known,
                known_task_failure="task_outcome" in known,
                new_case=self.new_case or check in self.dropped_known,
            )

    def waiting_for(self, outcome: Outcome) -> bool:
        return any(j.outcome == outcome for j in self.judgements.values())

    def wants_more_samples(self) -> bool:
        settled = {Outcome.PASS, Outcome.KNOWN_FAILURE, *NOT_JUDGED}
        return any(
            judgement.fixed
            if check in self.known
            else judgement.outcome not in settled or not judgement.reached
            for check, judgement in self.judgements.items()
        )


@dataclass(frozen=True)
class Shard:
    """A sha256 digest, unlike `hash`, puts a case in the same shard in every process."""

    index: int
    count: int

    def holds(self, case_id: str) -> bool:
        digest = hashlib.sha256(case_id.encode()).hexdigest()
        return int(digest, 16) % self.count == self.index - 1

    def __str__(self) -> str:
        return f"{self.index}/{self.count}"


def parse_shard(spec: str) -> Shard:
    """`K/N`, with `1 <= K <= N`."""
    index, _, count = spec.partition("/")
    try:
        shard = Shard(int(index), int(count))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{spec!r} is not K/N") from None
    if not 1 <= shard.index <= shard.count:
        raise argparse.ArgumentTypeError(f"{spec!r} needs 1 <= K <= N")
    return shard


@dataclass(frozen=True)
class Selection:
    case_ids: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    shard: Shard | None = None
    tier: str | None = None

    def pick(self, by_file: Mapping[str, list[Case]]) -> dict[str, list[Case]]:
        known_ids = {case.id for cases in by_file.values() for case in cases}
        unknown = [c for c in self.case_ids if c not in known_ids]
        unknown += [f"file {f}" for f in self.files if f not in by_file]
        if unknown:
            raise SetupError(f"not in the corpus: {', '.join(unknown)}")
        return self.filter(by_file)

    def filter(
        self, by_file: Mapping[str, list[Case]], *, by_tier: bool = True
    ) -> dict[str, list[Case]]:
        return {
            stem: [
                case
                for case in cases
                if self.holds(case.id)
                and (not by_tier or self.tier is None or case.tier == self.tier)
            ]
            for stem, cases in by_file.items()
            if not self.files or stem in self.files
        }

    def holds(self, case_id: str) -> bool:
        if self.case_ids and case_id not in self.case_ids:
            return False
        return self.shard is None or self.shard.holds(case_id)


class SetupError(Exception):
    """The run cannot start."""


async def _guide_proof(url: str, *, expected_release: str, client: httpx.AsyncClient) -> str:
    """Require proof that the replay has loaded its whole guide index."""
    try:
        response = await client.get(f"{url.rstrip('/')}/internal/eval/guide-index")
        response.raise_for_status()
        body = response.json()
        if body.get("release") != expected_release:
            raise ValueError("served release missing or differs from the evaluator release")
        digest = body.get("digest")
        if body.get("complete") is not True or not isinstance(digest, str):
            raise ValueError("missing complete index or digest")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid digest")
        return digest
    except (httpx.HTTPError, ValueError, AttributeError) as exc:
        raise SetupError(f"guide index proof unavailable: {exc}") from exc


async def _check_guide_proof(
    url: str, expected: str, *, expected_release: str, client: httpx.AsyncClient
) -> None:
    if await _guide_proof(url, expected_release=expected_release, client=client) != expected:
        raise SetupError("guide index changed during evaluation")


def _checks() -> list[str]:
    return [name for name in CHECK_NAMES if name in CHECKS]


def known_checks(case: Case) -> frozenset[str]:
    return frozenset(case.known_failure.checks) if case.known_failure else frozenset()


def load_base_corpus(
    ref: str, corpus_dir: Path = DEFAULT_CORPUS_DIR
) -> tuple[dict[str, list[Case]] | None, str]:
    """Returns None with the reason when the corpus at `ref` does not load.

    Raises:
        SetupError: git cannot read `ref`.
    """
    try:
        listed = _git(corpus_dir, "ls-tree", "-r", "--name-only", ref, "--", ".")
    except subprocess.CalledProcessError as exc:
        raise SetupError(f"cannot list {corpus_dir} at {ref}: {exc.stderr.strip()}") from exc
    names = [
        name
        for name in listed.splitlines()
        if name.endswith(".yaml") and Path(name).parent.as_posix() in {".", "families"}
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            target = Path(tmp) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_git(corpus_dir, "show", f"{ref}:./{name}"), encoding="utf-8")
        try:
            return load_case_files(Path(tmp)), ""
        except CorpusError as exc:
            return None, f"{len(exc.errors)} error(s); first: {exc.errors[0]}"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def _check_sample_release(sample: Sample) -> None:
    if native_release_mismatch(sample, current_release().release_id):
        raise SetupError("native answer release is missing or differs from the evaluator release")


def score_run(case: Case, run: CaseRun, ctx: ScoreContext) -> list[SampleScore]:
    """Checks in `MODAL_ONLY_CHECKS` run on the modal sample alone. An infrastructure failure adds
    one failed sample, and the completed ones still vote for their modal sample.
    """
    for sample in run.samples:
        _check_sample_release(sample)
    ctx = ctx.for_case()
    modal = run.modal
    if run.samples:
        index, agreeing = modal_sample(run.samples)
        modal = modal or run.samples[index]
        ctx = replace(ctx, run_agreement=(agreeing, len(run.samples)))
    scores = [
        SampleScore(
            sample=sample,
            results=score_with_answer(
                case,
                sample.body,
                replace(ctx, parser_calls=sample.parser_calls),
                skip=() if sample is modal else MODAL_ONLY_CHECKS,
            ),
            modal=sample is modal,
        )
        for sample in run.samples
    ]
    if run.infra_error is not None:
        error = {"task_error": run.infra_error}
        results = {name: Result(Verdict.NA) for name in _checks()}
        results["task_outcome"] = CHECKS["task_outcome"](case, error, ctx)
        results[ANSWER] = answer_result(results, known=known_checks(case))
        scores.append(SampleScore(sample=None, results=results, modal=modal is None))
    return scores


def _score_round(
    states: Sequence[CaseState],
    runs: Mapping[str, CaseRun],
    round_: Round,
    ctx: ScoreContext,
    *,
    workers: int,
) -> None:
    def one(state: CaseState) -> None:
        run = runs[state.case.id]
        state.rounds[round_] = score_run(state.case, run, ctx)
        if run.infra_error is not None:
            state.infra_errors[round_] = run.infra_error

    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(contextvars.copy_context().run, one, s) for s in states]
        for task in tasks:
            task.result()


def _release_scope(release: ReleaseService | None) -> AbstractContextManager[object]:
    return nullcontext() if release is None else bound_served_release(release)


async def _with_release(awaitable: Any, release: ReleaseService | None) -> Any:
    with _release_scope(release):
        return await awaitable


async def run_paired(
    head_cases: Mapping[str, list[Case]],
    base_cases: Mapping[str, list[Case]] | None,
    *,
    head_url: str,
    base_url: str,
    samples: int,
    concurrency: int,
    client: httpx.AsyncClient,
    reads: Reads,
) -> list[CaseState]:
    """Run the gate over every eligible case. `base_cases` is None when the base corpus does not
    load.

    `judge` never reads the base probe. A case whose verdict needs base takes the probe, extended to
    `samples`, as its base round.
    """
    new_ids = _new_ids(head_cases, base_cases)
    dropped = _dropped_known(head_cases, base_cases)
    states = [
        CaseState(
            case,
            stem,
            case.id in new_ids,
            dropped.get(case.id, frozenset()),
        )
        for stem, cases in head_cases.items()
        for case in cases
        if not ineligibility(case, implemented_checks=CHECKS)
    ]
    head_release_id = reads.release.snapshot().release_id
    base_release_id = (reads.base_release or reads.release).snapshot().release_id
    head_guide = await _guide_proof(head_url, expected_release=head_release_id, client=client)
    head_ctx = reads.context(
        await fetch_schema(head_url, client=client),
        "head",
        url=head_url,
    )
    base_guide = await _guide_proof(base_url, expected_release=base_release_id, client=client)
    old = [s for s in states if not s.new_case]
    if not old:
        await _run_head(
            states,
            url=head_url,
            samples=samples,
            concurrency=concurrency,
            client=client,
            ctx=head_ctx,
        )
        await _check_guide_proof(
            head_url, head_guide, expected_release=head_release_id, client=client
        )
        await _check_guide_proof(
            base_url, base_guide, expected_release=base_release_id, client=client
        )
        return states
    base_ctx = reads.context(
        await fetch_schema(base_url, client=client),
        "base",
        url=base_url,
    )
    gate = asyncio.Semaphore(concurrency)
    async with asyncio.TaskGroup() as tasks:
        head_task = tasks.create_task(
            _run_head(
                states,
                url=head_url,
                samples=samples,
                concurrency=concurrency,
                client=client,
                ctx=head_ctx,
                gate=gate,
            )
        )
        probe_task = tasks.create_task(
            _with_release(
                _run_probe(
                    old,
                    url=base_url,
                    concurrency=concurrency,
                    client=client,
                    ctx=base_ctx,
                    gate=gate,
                ),
                reads.base_release,
            )
        )
    head_runs, probes = head_task.result(), probe_task.result()

    candidates = [s for s in old if _improvement_candidate(s)]
    to_base = [s for s in states if s.waiting_for(Outcome.NEEDS_BASE)]
    candidate_ids = {s.case.id for s in candidates}
    extended = [*candidates, *(s for s in to_base if s.case.id not in candidate_ids)]
    if extended:
        gate = asyncio.Semaphore(concurrency)
        async with asyncio.TaskGroup() as tasks:
            for round_states, runs, round_, url, ctx in (
                (candidates, head_runs, "head", head_url, head_ctx),
                (extended, probes, "base", base_url, base_ctx),
            ):
                tasks.create_task(
                    _with_release(
                        _extend_round(
                            round_states,
                            runs,
                            round_,
                            url=url,
                            samples=samples,
                            concurrency=concurrency,
                            client=client,
                            ctx=ctx,
                            gate=gate,
                        ),
                        reads.base_release if round_ == "base" else None,
                    )
                )
        for state in extended:
            state.judge()
    for state in candidates:
        state.improvement = False
        if _round_infra(state, ("head", "base")):
            _lose_improvement(state)
    improving = [s for s in candidates if _improvement_holds(s)]

    to_confirm = [s for s in extended if s.waiting_for(Outcome.NEEDS_CONFIRM)]
    to_confirm += improving
    if not to_confirm:
        await _check_guide_proof(
            head_url, head_guide, expected_release=head_release_id, client=client
        )
        await _check_guide_proof(
            base_url, base_guide, expected_release=base_release_id, client=client
        )
        return states
    head_confirm, base_confirm = await _confirm_round(
        [s.case for s in to_confirm],
        head_url=head_url,
        base_url=base_url,
        concurrency=concurrency,
        client=client,
        head_ctx=head_ctx,
        base_ctx=base_ctx,
    )
    _score_round(to_confirm, head_confirm, "confirm_head", head_ctx, workers=concurrency)
    with _release_scope(reads.base_release):
        _score_round(to_confirm, base_confirm, "confirm_base", base_ctx, workers=concurrency)
    for state in to_confirm:
        state.judge()
    for state in improving:
        if _round_infra(state, ("confirm_head", "confirm_base")):
            _lose_improvement(state)
            continue
        state.improvement = _head_passes(state.rounds["confirm_head"]) and _plain_failures(
            state.rounds["confirm_base"]
        )
    await _check_guide_proof(head_url, head_guide, expected_release=head_release_id, client=client)
    await _check_guide_proof(base_url, base_guide, expected_release=base_release_id, client=client)
    return states


def _round_infra(state: CaseState, rounds: Sequence[Round]) -> bool:
    """A degraded base sample counts, since the gate reads it as inconclusive."""
    for round_ in rounds:
        if round_ in state.infra_errors:
            return True
        for score in state.rounds.get(round_, ()):
            if score.sample is None:
                return True
            if (answer := score.results.get(ANSWER)) is not None and answer.infra:
                return True
            if round_ in BASE_ROUNDS and score.sample.degraded:
                return True
    return False


def _lose_improvement(state: CaseState) -> None:
    state.improvement = None
    state.improvement_lost = True


async def _run_probe(
    states: Sequence[CaseState],
    *,
    url: str,
    concurrency: int,
    client: httpx.AsyncClient,
    ctx: ScoreContext,
    gate: asyncio.Semaphore,
) -> dict[str, CaseRun]:
    runs = await run_cases(
        [s.case for s in states],
        url=url,
        samples=1,
        concurrency=concurrency,
        client=client,
        gate=gate,
        **_runner_options(ctx),
    )
    await _off_loop(None, _score_round, states, runs, "base_probe", ctx, workers=concurrency)
    return runs


async def _extend_round(
    states: Sequence[CaseState],
    runs: Mapping[str, CaseRun],
    round_: Round,
    *,
    url: str,
    samples: int,
    concurrency: int,
    client: httpx.AsyncClient,
    ctx: ScoreContext,
    gate: asyncio.Semaphore,
) -> None:
    by_need: dict[int, list[Case]] = {}
    for state in states:
        run = runs[state.case.id]
        if run.infra_error is None and (need := samples - len(run.samples)) > 0:
            by_need.setdefault(need, []).append(state.case)
    async with asyncio.TaskGroup() as tasks:
        pending = [
            tasks.create_task(
                # Exactly `need`: the run being extended already took the case's `repeat`.
                run_cases(
                    cases,
                    url=url,
                    samples=need,
                    concurrency=concurrency,
                    client=client,
                    gate=gate,
                    honour_repeat=False,
                    **_runner_options(ctx),
                )
            )
            for need, cases in by_need.items()
        ]
    more = {case_id: run for task in pending for case_id, run in task.result().items()}
    final = {
        s.case.id: extend_run(runs[s.case.id], more[s.case.id])
        if s.case.id in more
        else runs[s.case.id]
        for s in states
    }
    await _off_loop(None, _score_round, states, final, round_, ctx, workers=concurrency)


def _head_passes(scores: Sequence[SampleScore]) -> bool:
    return bool(scores) and all(
        not s.infra and (r := s.results.get(ANSWER)) is not None and r.verdict == Verdict.PASS
        for s in scores
    )


def _plain_failures(scores: Sequence[SampleScore]) -> bool:
    return bool(scores) and all(
        s.sample is not None
        and not s.sample.degraded
        and not s.sample.request_rejected
        and (r := s.results.get(ANSWER)) is not None
        and r.verdict == Verdict.FAIL
        and not r.infra
        for s in scores
    )


def _improvement_candidate(state: CaseState) -> bool:
    probe = state.rounds.get("base_probe", [])
    return (
        not state.new_case
        and _head_passes(state.rounds.get("head", []))
        and _plain_failures(probe[:1])
    )


def _improvement_holds(state: CaseState) -> bool:
    return _head_passes(state.rounds.get("head", [])) and _plain_failures(
        state.rounds.get("base", [])
    )


async def _off_loop(
    executor: Executor | None, fn: Callable[..., None], *args: Any, **kwargs: Any
) -> None:
    context = contextvars.copy_context()
    await asyncio.get_running_loop().run_in_executor(
        executor, functools.partial(context.run, fn, *args, **kwargs)
    )


async def _run_head(
    states: Sequence[CaseState],
    *,
    url: str,
    samples: int,
    concurrency: int,
    client: httpx.AsyncClient,
    ctx: ScoreContext,
    gate: asyncio.Semaphore | None = None,
    executor: Executor | None = None,
) -> dict[str, CaseRun]:
    """`gate` bounds posts across every call sharing it. Scoring runs on `executor` threads, so
    other cases keep posting.
    """
    first = await run_cases(
        [s.case for s in states],
        url=url,
        samples=1,
        concurrency=concurrency,
        client=client,
        gate=gate,
        **_runner_options(ctx),
    )
    await _off_loop(executor, _score_round, states, first, "head", ctx, workers=concurrency)
    for state in states:
        state.first_head = None if first[state.case.id].infra_error else state.rounds["head"][0]
        state.judge()
    more = [s for s in states if s.wants_more_samples()]
    if samples == 1 or not more:
        return first
    rest = await run_cases(
        [s.case for s in more],
        url=url,
        samples=samples - 1,
        concurrency=concurrency,
        client=client,
        gate=gate,
        **_runner_options(ctx),
    )
    runs = {s.case.id: extend_run(first[s.case.id], rest[s.case.id]) for s in more}
    await _off_loop(executor, _score_round, more, runs, "head", ctx, workers=concurrency)
    for state in more:
        state.judge()
    return {**first, **runs}


async def _confirm_round(
    cases: Sequence[Case],
    *,
    head_url: str,
    base_url: str,
    concurrency: int,
    client: httpx.AsyncClient,
    head_ctx: ScoreContext,
    base_ctx: ScoreContext,
) -> tuple[dict[str, CaseRun], dict[str, CaseRun]]:
    gate = asyncio.Semaphore(concurrency)

    async def one(case: Case, url: str, ctx: ScoreContext) -> dict[str, CaseRun]:
        return await run_cases(
            [case], url=url, samples=1, concurrency=1, client=client, **_runner_options(ctx)
        )

    async def pair(case: Case) -> tuple[CaseRun, CaseRun]:
        async with gate:
            head = await one(case, head_url, head_ctx)
            base = await one(case, base_url, base_ctx)
        return head[case.id], base[case.id]

    async with asyncio.TaskGroup() as tasks:
        pending = {case.id: tasks.create_task(pair(case)) for case in cases}
    pairs = {case_id: task.result() for case_id, task in pending.items()}
    return (
        {case_id: head for case_id, (head, _) in pairs.items()},
        {case_id: base for case_id, (_, base) in pairs.items()},
    )


@dataclass(frozen=True)
class SingleRun:
    states: list[CaseState]
    report: EvaluationReport[CaseInputs, ScoredAnswer, CorpusCase]
    dataset_digest: str


async def run_single(
    cases: Mapping[str, list[Case]],
    *,
    url: str,
    samples: int,
    concurrency: int,
    client: httpx.AsyncClient,
    reads: Reads,
) -> SingleRun:
    """Run every eligible case on one app as head. Every request is built before the first post.

    Raises:
        Exception: The first exception a case's task raised, which cancels the others.
        RuntimeError: The evaluator raised.
    """
    dataset = corpus_dataset(cases, implemented_checks=CHECKS)
    dataset.add_evaluator(SearchChecks())
    by_id = {case.id: (case, stem) for stem, stem_cases in cases.items() for case in stem_cases}
    # A case that cannot build its request raises here, before any post.
    for eval_case in dataset.cases:
        build_request(by_id[eval_case.inputs.case_id][0])
    release_id = reads.release.snapshot().release_id
    guide_digest = await _guide_proof(url, expected_release=release_id, client=client)
    ctx = reads.context(
        await fetch_schema(url, client=client),
        "head",
        url=url,
    )
    gate = asyncio.Semaphore(concurrency)
    states: dict[str, CaseState] = {}
    executor: Executor | None = None

    async def task(inputs: CaseInputs) -> ScoredAnswer:
        case, stem = by_id[inputs.case_id]
        state = CaseState(case, stem, new_case=True)
        states[case.id] = state
        await _run_head(
            [state],
            url=url,
            samples=samples,
            concurrency=1,
            client=client,
            ctx=ctx,
            gate=gate,
            executor=executor,
        )
        return scored_answer(state)

    with ThreadPoolExecutor(max_workers=concurrency) as scorers:
        executor = scorers
        report = await evaluate_or_raise(dataset, task, name=SUITE, max_concurrency=concurrency)
    await _check_guide_proof(url, guide_digest, expected_release=release_id, client=client)
    return SingleRun(
        states=[states[eval_case.inputs.case_id] for eval_case in dataset.cases],
        report=report,
        dataset_digest=corpus_digest(dataset),
    )


def scored_answer(state: CaseState) -> ScoredAnswer:
    """Infra when the run failed on infrastructure, or a read `answer` counts failed.

    Raises:
        ValueError: The head round has no single modal sample.
    """
    modal = [score for score in state.rounds.get("head", []) if score.modal]
    if len(modal) != 1:
        raise ValueError(f"case {state.case.id!r}: {len(modal)} modal head samples, not 1")
    (score,) = modal
    return ScoredAnswer(
        results=score.results,
        infra=answer_is_infra(score.results, run_failed=score.infra),
        trace_id=score.sample.trace_id if score.sample is not None else None,
    )


def case_set_changes(
    head_cases: Mapping[str, list[Case]],
    base_cases: Mapping[str, list[Case]] | None,
    selection: Selection,
) -> dict[str, Any]:
    """The selected cases the change deleted, made ineligible, gave a new known failure or moved out
    of the core tier.

    The tier does not narrow these lists: they cost no model call, and a full case's edit matters to
    the nightly. A base corpus that does not load counts as empty.
    """
    head_ids = {case.id for cases in head_cases.values() for case in cases}
    head = _by_id(selection.filter(head_cases, by_tier=False))
    base = _by_id(selection.filter(base_cases or {}, by_tier=False))
    newly_ineligible = {
        case_id: reasons
        for case_id, case in head.items()
        if (reasons := ineligibility(case, implemented_checks=CHECKS))
        and (case_id not in base or not ineligibility(base[case_id], implemented_checks=CHECKS))
    }
    newly_known = {}
    for case_id, case in head.items():
        before = base.get(case_id)
        old = _marked(before) if before else set()
        added = [
            c for c in (case.known_failure.checks if case.known_failure else []) if c not in old
        ]
        if added:
            newly_known[case_id] = added
    left_core = (
        sorted(
            case_id
            for case_id, case in head.items()
            if case.tier != CORE_TIER and case_id in base and base[case_id].tier == CORE_TIER
        )
        if selection.tier
        else []
    )
    return {
        "deleted": sorted(base.keys() - head_ids),
        "newly_ineligible": newly_ineligible,
        "newly_known_failure": newly_known,
        "left_core": left_core,
    }


def _by_id(by_file: Mapping[str, list[Case]]) -> dict[str, Case]:
    return {case.id: case for cases in by_file.values() for case in cases}


def _expectation_hashes(by_file: Mapping[str, list[Case]]) -> dict[str, str]:
    return {case.id: expectation_hash(case) for cases in by_file.values() for case in cases}


def _marked(case: Case) -> set[str]:
    return set(case.known_failure.checks) if case.known_failure else set()


def _dropped_known(
    head_cases: Mapping[str, list[Case]], base_cases: Mapping[str, list[Case]] | None
) -> dict[str, frozenset[str]]:
    """A check dropped from `known_failure` claims it now passes, but the expectation hash leaves it
    out, so the gate judges it as new.
    """
    base = _by_id(base_cases or {})
    return {
        case.id: dropped
        for cases in head_cases.values()
        for case in cases
        if case.id in base and (dropped := frozenset(_marked(base[case.id]) - _marked(case)))
    }


def _new_ids(
    head_cases: Mapping[str, list[Case]], base_cases: Mapping[str, list[Case]] | None
) -> set[str]:
    """The expectation hash leaves out `activation` and `slice`, so a case going live keeps its hash
    though base has no baseline for it.
    """
    base_hashes = None if base_cases is None else _expectation_hashes(base_cases)
    base = _by_id(base_cases or {})
    return {
        case.id
        for cases in head_cases.values()
        for case in cases
        if is_new_case(case.id, expectation_hash(case), base_hashes)
        or (
            case.id in base
            and ineligibility(base[case.id], implemented_checks=CHECKS)
            and not ineligibility(case, implemented_checks=CHECKS)
        )
    }


def _changed_ids(
    head_cases: Mapping[str, list[Case]], base_cases: Mapping[str, list[Case]]
) -> set[str]:
    return _new_ids(head_cases, base_cases) | _dropped_known(head_cases, base_cases).keys()


def with_changed_cases(
    head_cases: Mapping[str, list[Case]],
    base_cases: Mapping[str, list[Case]] | None,
    selection: Selection,
) -> dict[str, list[Case]]:
    """The selection, plus under a tier every new or changed case its other filters pick."""
    picked = selection.filter(head_cases)
    if selection.tier is None or base_cases is None:
        return picked
    changed = _changed_ids(head_cases, base_cases)
    return {
        stem: [case for case in cases if case.tier == selection.tier or case.id in changed]
        for stem, cases in selection.filter(head_cases, by_tier=False).items()
    }


def case_movement(state: CaseState) -> Movement:
    """The first of these that holds for the case.

    `structural` failure is n/a at base, since it validates head's response against the PR's models.
    """
    outcomes = {j.outcome for j in state.judgements.values()}
    if outcomes & {Outcome.REGRESSION, Outcome.UNVERIFIABLE_AT_BASE}:
        return "regressed"
    if Outcome.STRUCTURAL_FAILURE in outcomes:
        return "structural"
    if Outcome.NEW_CASE_FAILURE in outcomes:
        return "new_failing"
    if outcomes & NOT_JUDGED or state.improvement_lost:
        return "not_judged"
    if state.improvement:
        return "improved"
    if any(j.fixed for j in state.judgements.values()):
        return "fixed"
    unstable = any(j.unstable for j in state.judgements.values())
    if unstable or Outcome.UNSTABLE in outcomes or state.improvement is False:
        return "unstable"
    return "new" if state.new_case else "unchanged"


def count_probe_failures(states: Sequence[CaseState]) -> int:
    return sum(1 for state in states if "base_probe" in state.infra_errors)


def rate_pair(state: CaseState) -> dict[str, bool] | None:
    probe = state.rounds.get("base_probe")
    if state.new_case or state.first_head is None or not probe:
        return None
    if "base_probe" in state.infra_errors:
        return None
    head, base = _answer_passed(state.first_head), _answer_passed(probe[0])
    if head is None or base is None:
        return None
    return {"head": head, "base": base}


def _answer_passed(score: SampleScore) -> bool | None:
    result = score.results.get(ANSWER)
    if score.infra or result is None:
        return None
    return {Verdict.PASS: True, Verdict.FAIL: False}.get(result.verdict)


def count_timeouts(states: Sequence[CaseState]) -> int:
    return sum(
        1
        for state in states
        for round_, error in state.infra_errors.items()
        if error == _TIMEOUT_ERROR and not (round_ == "base" and "base_probe" in state.infra_errors)
    )


def build_report(states: Sequence[CaseState], **header: Any) -> dict[str, Any]:
    cases = {state.case.id: _case_report(state) for state in states}
    return {**header, "cases": cases}


def _case_report(state: CaseState) -> dict[str, Any]:
    case = state.case
    rounds = [round_ for round_ in ROUNDS if round_ in state.rounds]
    checks = {}
    for check, judgement in state.judgements.items():
        entry: dict[str, Any] = {
            "verdict": judgement.outcome.value,
            "blocks": judgement.blocks,
            "unstable": judgement.unstable,
            "fixed": judgement.fixed,
            "degraded": judgement.degraded,
        }
        for round_ in rounds:
            entry[round_] = [_result_entry(s.results.get(check)) for s in state.rounds[round_]]
        if check == ANSWER:
            entry["detail"] = _answer_detail(state)
        checks[check] = entry
    return {
        "file": state.file,
        "query": case.query,
        "new_case": state.new_case,
        "dropped_known_failure": sorted(state.dropped_known),
        "tier": case.tier,
        "known_failure": list(case.known_failure.checks) if case.known_failure else [],
        # Issue 0 means none is filed yet.
        "known_failure_issue": (case.known_failure.issue or None) if case.known_failure else None,
        "movement": case_movement(state),
        "improvement_lost": state.improvement_lost,
        "rate_pair": rate_pair(state),
        "samples": {round_: [_sample_entry(s) for s in state.rounds[round_]] for round_ in rounds},
        "infra_errors": dict(state.infra_errors),
        "checks": checks,
    }


def _answer_detail(state: CaseState) -> str:
    scores = [*state.rounds.get("head", ()), *state.rounds.get("confirm_head", ())]
    return " / ".join(
        result.detail or result.verdict.value
        for score in scores
        if (result := score.results.get(ANSWER)) is not None
    )


def _result_entry(result: Result | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {"verdict": result.verdict.value, "detail": result.detail, "infra": result.infra}


def _sample_entry(score: SampleScore) -> dict[str, Any]:
    sample = score.sample
    if sample is None:
        return {"infra": True}
    return {
        "status": sample.status,
        "modal": score.modal,
        "degraded": sample.degraded,
        "request_rejected": sample.request_rejected,
        "attempts": sample.attempts,
        "elapsed_s": round(sample.elapsed_s, 3),
        "trace_id": sample.trace_id,
    }


def single_exit_code(states: Sequence[CaseState]) -> int:
    return exit_code(j.outcome for s in states for j in s.judgements.values())


def write_responses(states: Sequence[CaseState], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for state in states:
            for round_, scores in state.rounds.items():
                for index, score in enumerate(scores):
                    if score.sample is None:
                        continue
                    row = {
                        "case": state.case.id,
                        "round": round_,
                        "index": index,
                        "status": score.sample.status,
                        "body": score.sample.body,
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--head-url", help="the head app (paired mode)")
    mode.add_argument("--single-url", help="the one app to score (single mode)")
    parser.add_argument("--base-url", help="the base app (paired mode)")
    parser.add_argument("--base-ref", help="the base revision whose corpus/ is the baseline")
    parser.add_argument(
        "--api-version",
        type=int,
        choices=(API_VERSION,),
        default=API_VERSION,
        help="Search API version for both sides",
    )
    parser.add_argument(
        "--test-accounts",
        action="store_true",
        help="every target admits the test accounts of tests/service_accounts.py: ask as them",
    )
    parser.add_argument("--samples", type=int, default=3, help="samples per case (default 3)")
    parser.add_argument("--concurrency", type=int, default=16, help="posts in flight (default 16)")
    parser.add_argument("--case", action="append", default=[], help="run this case id only")
    parser.add_argument("--file", action="append", default=[], help="run this case file stem only")
    parser.add_argument(
        "--shard",
        type=parse_shard,
        metavar="K/N",
        help="run shard K of N (1 <= K <= N): the cases whose id hashes to K - 1 modulo N",
    )
    parser.add_argument(
        "--tier",
        choices=[CORE_TIER],
        help="run the cases of this tier plus, in paired mode, every new or changed case "
        "(default: every eligible case)",
    )
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--report", type=Path, help="write the JSON report here")
    parser.add_argument("--summary", type=Path, help="write the Markdown summary here")
    parser.add_argument("--responses", type=Path, help="write every response body here (JSONL)")
    parser.add_argument(
        "--records",
        type=Path,
        help="write the run record under this root, as <root>/apis-search/<run id>/ (single mode)",
    )
    parser.add_argument(
        "--run-id",
        type=parse_run_id,
        help="the run record's id: letters, digits, '.', '_' and '-' (default: single-<UTC start>)",
    )
    parser.add_argument(
        "--revision",
        help=(
            "the commit the app at --single-url runs, for the run record (default: the corpus "
            "checkout's git HEAD, right only when the app runs from this checkout)"
        ),
    )
    return parser


async def run(args: argparse.Namespace, *, reads: Reads, client: httpx.AsyncClient) -> int:
    if args.head_url and reads.base_release is None:
        raise SetupError("a paired evaluation needs a base graph release")
    with bound_catalogue(reads.catalogue), bound_served_release(reads.release):
        return await _run_bound(args, reads=reads, client=client)


async def _run_bound(args: argparse.Namespace, *, reads: Reads, client: httpx.AsyncClient) -> int:
    try:
        head_cases = load_case_files(args.corpus_dir)
    except CorpusError as exc:
        raise SetupError("\n".join(["the head corpus does not load:", *exc.errors])) from exc
    selection = Selection(
        case_ids=tuple(args.case), files=tuple(args.file), shard=args.shard, tier=args.tier
    )
    picked = selection.pick(head_cases)
    header: dict[str, Any] = {
        "samples": args.samples,
        "shard": str(args.shard) if args.shard else None,
        "tier": args.tier,
        "api_version": API_VERSION,
    }

    single, plan = None, None
    if args.single_url:
        started_at = datetime.now(UTC)
        # A bad record id or revision stops the run before it spends anything.
        plan = _plan_record(args, started_at=started_at) if args.records else None
        single = await run_single(
            picked,
            url=args.single_url,
            samples=args.samples,
            concurrency=args.concurrency,
            client=client,
            reads=reads,
        )
        states = single.states
        code = single_exit_code(states)
        report = build_report(states, mode="single", url=args.single_url, exit_code=code, **header)
        print(single_text(report))
        markdown = single_markdown(report)
    else:
        head_sha = _head_revision(args.corpus_dir)
        base_cases, base_error = load_base_corpus(args.base_ref, args.corpus_dir)
        states = await run_paired(
            with_changed_cases(head_cases, base_cases, selection),
            base_cases,
            head_url=args.head_url,
            base_url=args.base_url,
            samples=args.samples,
            concurrency=args.concurrency,
            client=client,
            reads=reads,
        )
        code = exit_code(j.outcome for s in states for j in s.judgements.values())
        report = build_report(
            states,
            mode="paired",
            head_url=args.head_url,
            head_sha=head_sha,
            base_url=args.base_url,
            base_ref=args.base_ref,
            timeouts=count_timeouts(states),
            probe_failures=count_probe_failures(states),
            base_corpus={"loaded": base_cases is not None, "error": base_error},
            exit_code=code,
            case_set=case_set_changes(head_cases, base_cases, selection),
            **header,
        )
        markdown = paired_markdown(report)
        print(markdown)

    if args.report:
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.summary:
        args.summary.write_text(markdown)
    if args.responses:
        write_responses(states, args.responses)
    # Last, so a record that cannot be written loses no other output.
    if single is not None and plan is not None:
        _write_record(args, single, plan=plan)
    return code


@dataclass(frozen=True)
class RecordPlan:
    run_id: str
    revision: str
    started_at: datetime


def _plan_record(args: argparse.Namespace, *, started_at: datetime) -> RecordPlan:
    """Raises:
    SetupError: The records directory cannot be written, the run directory exists, or git
        cannot read HEAD.
    """
    run_id = args.run_id or started_at.strftime("single-%Y%m%dT%H%M%SZ")
    suite_dir = args.records / SUITE
    try:
        suite_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise SetupError(f"cannot create the records directory {suite_dir}: {exc}") from exc
    if not os.access(suite_dir, os.W_OK):
        raise SetupError(f"cannot write the records directory {suite_dir}")
    run_dir = suite_dir / run_id
    if run_dir.exists():
        raise SetupError(f"the run record {run_dir} already exists; pass another --run-id")
    revision = args.revision or _head_revision(args.corpus_dir)
    return RecordPlan(run_id=run_id, revision=revision, started_at=started_at)


def _write_record(args: argparse.Namespace, single: SingleRun, *, plan: RecordPlan) -> None:
    environment = {"url": args.single_url, "samples": str(args.samples)}
    if args.shard:
        environment["shard"] = str(args.shard)
    if args.case:
        environment["cases"] = ",".join(args.case)
    if args.file:
        environment["files"] = ",".join(args.file)
    manifest = record_manifest(
        run_id=plan.run_id,
        started_at=plan.started_at,
        finished_at=datetime.now(UTC),
        revision=plan.revision,
        environment=environment,
        dataset_digest=single.dataset_digest,
    )
    path = write_run(root=args.records, run=run_record(single.report, manifest=manifest))
    print(f"run record: {path}", file=sys.stderr)


def _head_revision(corpus_dir: Path) -> str:
    """Raises:
    SetupError: git cannot read HEAD.
    """
    try:
        return _git(corpus_dir, "rev-parse", "HEAD").strip()
    except subprocess.CalledProcessError as exc:
        raise SetupError(f"cannot read HEAD of {corpus_dir}: {exc.stderr.strip()}") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.head_url and not (args.base_url and args.base_ref):
        parser.error("paired mode needs --base-url and --base-ref")
    if args.head_url and (args.records or args.run_id or args.revision):
        parser.error("--records, --run-id and --revision are single mode's")
    if (args.run_id or args.revision) and not args.records:
        parser.error("--run-id and --revision describe the run record, so they need --records")
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    # A crash must not read as a regression (1) or infrastructure (3), so it exits 2.
    try:
        catalogue = _load_catalogue()
        release = _load_release()
        with (
            tempfile.TemporaryDirectory(prefix="eval-base-release-") as base_dir,
            score_clients() as clients,
        ):
            base_release = None
            # Each answer names its release, so both services keep theirs for the run.
            release.recheck_only_on_refresh()
            if args.head_url:
                base_release = _load_base_release(release, Path(base_dir))
                base_release.recheck_only_on_refresh()
            reads = Reads(
                catalogue=catalogue,
                release=release,
                base_release=base_release,
                graph=clients.graph,
                sdmx=clients.sdmx,
                coverage=clients.coverage,
                head_parser_observer=os.environ.get("HEAD_PARSER_OBSERVER_URL") or None,
                base_parser_observer=os.environ.get("BASE_PARSER_OBSERVER_URL") or None,
                test_accounts=args.test_accounts,
            )
            return asyncio.run(_main_async(args, reads))
    except SetupError as exc:
        print(f"eval setup error: {exc}", file=sys.stderr)
        return 2
    except Exception:
        traceback.print_exc()
        return 2


def _load_catalogue() -> Catalogue:
    try:
        return get_catalogue_service().snapshot()
    except Exception as exc:
        raise SetupError(f"the origin catalogue does not load: {exc!r}") from exc


def _load_release() -> ReleaseService:
    try:
        return get_release_service()
    except Exception as exc:
        raise SetupError(f"the graph release does not load: {exc!r}") from exc


def _load_base_release(head: ReleaseService, local_dir: Path) -> ReleaseService:
    uri = os.environ.get("BASE_GRAPH_RELEASE_URI", "").strip()
    if not uri:
        raise SetupError("BASE_GRAPH_RELEASE_URI is required for the base graph release")
    if uri == os.environ.get("GRAPH_RELEASE_URI", "").strip():
        return head
    try:
        return ReleaseService(uri=uri, local_dir=local_dir)
    except Exception as exc:
        raise SetupError(f"the base graph release does not load: {exc!r}") from exc


async def _main_async(args: argparse.Namespace, reads: Reads) -> int:
    async with httpx.AsyncClient(
        timeout=_TIMEOUT_S, headers=EVAL_HEADERS, auth=apis_auth()
    ) as client:
        try:
            return await run(args, reads=reads, client=client)
        except httpx.HTTPError as exc:
            print(f"eval infrastructure error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 3
        except Exception as exc:
            if refused := auth_error(exc):
                raise SetupError(str(refused)) from exc
            raise


if __name__ == "__main__":
    sys.exit(main())
