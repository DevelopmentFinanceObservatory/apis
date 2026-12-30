"""`scripts/eval_paired.py` against two fake apps that replay a recorded response.

The base corpus is committed to a temporary git repository and the head corpus is its
working tree, so the driver reads the base through `git show` as it does in CI.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import json
import subprocess
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from dfo_evals.records import FaultClass, read_run
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

import scripts.eval_paired as m
from dfo_apis.search.models.response import RESOLVE_RESPONSE_ADAPTER
from dfo_apis.search.runtime.errors import GraphReadFailure
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.release.serving.service import ReleaseService, get_release_service
from search.eval.apis_auth import apis_auth
from search.eval.cases import Case, asserted_checks, load_case_files, load_cases
from search.eval.checks import ANSWER, Result, Verdict, answer_result
from search.eval.gate import BLOCKING, Judgement, Outcome
from search.eval.runner import Sample, run_cases
from search.eval.summary import pr_comment_markdown
from tests.conftest import _build_worked_example_response
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.data_tools.release.support import build_view_release
from tests.service_accounts import service_headers

REGRESSING = "health ODA grants to Ethiopia since 2015"
STEADY = "health ODA to Ethiopia"

CASES = f"""
- id: eth-health
  query: {REGRESSING}
  why: Ethiopia is the recipient.
  expect:
    definite:
      entities: [{{dcid: country/ETH, role: destination}}]
- id: eth-steady
  query: {STEADY}
  why: Ethiopia is the recipient.
  expect:
    definite:
      entities: [{{dcid: country/ETH, role: destination}}]
"""

GONE = """
- id: gone
  query: population of Kenya
  why: Count_Person answers.
  expect:
    definite: {}
"""


# The catalogue the driver binds; the graph refuses reads made under any other binding.
CATALOGUE = FakeCatalogue()


class AllExist:
    """A graph in which every dcid exists, read under the driver's catalogue."""

    def exists_batch(self, dcids: list[str]) -> set[str]:
        if current_catalogue() is not CATALOGUE:
            raise RuntimeError("the driver's catalogue is not bound on this thread")
        return set(dcids)

    def observation_facets_batch(self, stat_vars, entities, needs_dates=False) -> dict:
        return {}


class ReleaseRecording(AllExist):
    """`AllExist` that records the graph release bound at each read, `None` for none."""

    def __init__(self) -> None:
        self.releases: list[str | None] = []

    def exists_batch(self, dcids: list[str]) -> set[str]:
        bound = bound_release_or_none()
        self.releases.append(bound.release_id if bound is not None else None)
        return super().exists_batch(dcids)


class Raising:
    """A graph whose every read raises ``error``."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def exists_batch(self, dcids: list[str]) -> set[str]:
        raise self.error

    def observation_facets_batch(self, stat_vars, entities, needs_dates=False) -> dict:
        raise self.error


type Reply = Callable[[str, int], tuple[int, dict]]
"""The status and body an app answers a query with, given how many times it was posted."""


def answer() -> dict:
    """The worked example: a definite answer naming Ethiopia as the recipient."""
    return copy.deepcopy(_build_worked_example_response())


def kenya() -> dict:
    body = answer()
    body["parts"][0]["spec"]["definition"]["identity"]["entities"] = {
        "destination": ["country/KEN"]
    }
    return body


def no_data() -> dict:
    body = answer()
    variable_text = body["parts"][0]["variable_text"]
    body["status"] = "no_data"
    body["parts"] = [
        {
            "status": "no_data",
            "variable_text": variable_text,
            "no_data": {"reason": "no_observations"},
        }
    ]
    return body


def problem(status: int, code: str) -> dict:
    return {
        "type": f"/problems/{code}",
        "title": code,
        "status": status,
        "detail": code,
        "code": code,
        "trace_id": "0" * 32,
        "capability_version": "1",
        "retryable": False,
    }


def steady(query: str, n: int) -> tuple[int, dict]:
    return 200, answer()


def regressing(query: str, n: int) -> tuple[int, dict]:
    """Kenya as the recipient for ``REGRESSING``, the worked example for the rest."""
    return 200, kenya() if query == REGRESSING else answer()


def for_regressing(reply: Reply) -> Reply:
    """``reply`` for ``REGRESSING`` and the worked example for the rest."""
    return lambda query, n: reply(query, n) if query == REGRESSING else steady(query, n)


def fake_app(reply: Reply, *, posts: Counter) -> Starlette:
    """An app answering each post with ``reply``."""

    async def schema(request: Request) -> JSONResponse:
        response = RESOLVE_RESPONSE_ADAPTER.json_schema(mode="serialization")
        return JSONResponse({"schema_version": 1, "request": {}, "response": response})

    async def resolve(request: Request) -> JSONResponse:
        query = (await request.json())["input"]["query"]
        posts[query] += 1
        status, body = reply(query, posts[query])
        return JSONResponse(body, status_code=status)

    return Starlette(
        routes=[
            Route("/api/search/json-schema", schema),
            Route("/api/search/resolve", resolve, methods=["POST"]),
        ]
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def make_corpus(root: Path, *, base: str, head: str) -> Path:
    """``corpus/main.yaml`` committed as ``base`` and holding ``head`` in the work tree."""
    corpus = root / "corpus"
    corpus.mkdir()
    (corpus / "main.yaml").write_text(base)
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "base")
    (corpus / "main.yaml").write_text(head)
    return corpus


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A corpus whose base commit holds both cases and `gone`; the head deletes `gone`."""
    return make_corpus(tmp_path, base=CASES + GONE, head=CASES)


@pytest.fixture(autouse=True)
def _no_retry_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(m, "run_cases", functools.partial(run_cases, backoff_s=0))


def _transports(head: Reply, base: Reply) -> tuple[dict, Counter, Counter]:
    head_posts: Counter = Counter()
    base_posts: Counter = Counter()
    transports = {
        "http://head": httpx.ASGITransport(app=fake_app(head, posts=head_posts)),
        "http://base": httpx.ASGITransport(app=fake_app(base, posts=base_posts)),
    }
    return transports, head_posts, base_posts


def run_driver(
    argv: list[str],
    *,
    head: Reply = regressing,
    base: Reply = steady,
    graph: AllExist | Raising | None = None,
    release: ReleaseService | None = None,
    base_release: ReleaseService | None = None,
) -> tuple[int, Counter, Counter]:
    transports, head_posts, base_posts = _transports(head, base)
    args = m._parser().parse_args(argv)
    reads = m.Reads(
        catalogue=CATALOGUE,
        release=release or get_release_service(),
        base_release=base_release,
        graph=graph or AllExist(),
    )

    async def go() -> int:
        async with httpx.AsyncClient(mounts=transports) as client:
            return await m.run(args, reads=reads, client=client)

    return asyncio.run(go()), head_posts, base_posts


def paired_args(corpus: Path, tmp_path: Path) -> list[str]:
    return [
        "--api-version=1",
        "--head-url=http://head",
        "--base-url=http://base",
        "--base-ref=HEAD",
        f"--corpus-dir={corpus}",
        f"--report={tmp_path / 'report.json'}",
        f"--summary={tmp_path / 'summary.md'}",
    ]


def test_a_scripted_regression_exits_1_naming_the_case_and_check(corpus, tmp_path):
    code, head_posts, base_posts = run_driver(paired_args(corpus, tmp_path))

    assert code == 1
    report = json.loads((tmp_path / "report.json").read_text())
    regressed = report["cases"]["eth-health"]
    assert regressed["checks"]["entities"]["verdict"] == "regression"
    assert regressed["checks"]["entities"]["head"][0]["verdict"] == "fail"
    assert regressed["samples"]["head"][0]["trace_id"] == "0" * 32
    assert report["cases"]["eth-steady"]["checks"]["entities"]["verdict"] == "pass"
    # Groundedness reads the graph on the scoring threads under the bound catalogue.
    assert report["cases"]["eth-steady"]["checks"]["groundedness"]["verdict"] == "pass"
    assert report["case_set"]["deleted"] == ["gone"]
    assert regressed["checks"]["answer"]["verdict"] == "regression"
    # The passing case takes one head sample and one probe sample. The regressing case takes
    # all three on each side, its probe sample among them, and one confirm sample.
    assert head_posts == {REGRESSING: 4, STEADY: 1}
    assert base_posts == {REGRESSING: 4, STEADY: 1}
    assert len(regressed["samples"]["base"]) == 3
    assert (regressed["movement"], report["cases"]["eth-steady"]["movement"]) == (
        "regressed",
        "unchanged",
    )
    summary = (tmp_path / "summary.md").read_text()
    assert "| `eth-health` | entities | regression |" in summary
    assert summary.index("Findings to review") < summary.index("Deleted cases")


def test_matching_apps_exit_0_on_one_sample_a_side(corpus, tmp_path):
    code, head_posts, base_posts = run_driver(paired_args(corpus, tmp_path), head=steady)

    assert code == 0
    assert head_posts == base_posts == {REGRESSING: 1, STEADY: 1}
    report = json.loads((tmp_path / "report.json").read_text())
    for entry in report["cases"].values():
        assert entry["movement"] == "unchanged"
        assert entry["rate_pair"] == {"head": True, "base": True}
        assert "base" not in entry["samples"]


def test_every_check_read_sees_the_served_graph_release(corpus, tmp_path):
    root = (tmp_path / "releases").as_uri()
    manifest = build_view_release(root)
    graph = ReleaseRecording()

    code, _, _ = run_driver(
        paired_args(corpus, tmp_path),
        head=steady,
        graph=graph,
        release=ReleaseService(uri=root, local_dir=tmp_path / "local"),
    )

    assert code == 0
    assert graph.releases and set(graph.releases) == {manifest.release_id}


def test_a_base_corpus_that_does_not_load_makes_every_case_new(corpus, tmp_path):
    (corpus / "main.yaml").write_text("- not: a case\n")
    _git(corpus.parent, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "bad")
    (corpus / "main.yaml").write_text(CASES)

    code, _, base_posts = run_driver(paired_args(corpus, tmp_path))

    assert code == 1
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["base_corpus"]["loaded"] is False
    assert report["cases"]["eth-health"]["checks"]["entities"]["verdict"] == "new_case_failure"
    assert not base_posts


def test_single_mode_prints_each_failing_check_per_case(corpus, tmp_path, capsys):
    argv = [
        "--api-version=1",
        "--single-url=http://head",
        f"--corpus-dir={corpus}",
        "--case=eth-health",
    ]

    code, head_posts, _ = run_driver(argv)

    assert code == 1
    assert head_posts == {REGRESSING: 3}
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"eth-health (main) {REGRESSING}"
    assert lines[1].split()[:5] == ["FAIL", "entities", "F", "F", "F"]


def single_record_args(corpus: Path, tmp_path: Path) -> list[str]:
    return [
        "--single-url=http://head",
        f"--corpus-dir={corpus}",
        f"--report={tmp_path / 'report.json'}",
        f"--records={tmp_path / 'runs'}",
        "--run-id=night-1",
        "--revision=abc123",
    ]


def test_single_mode_records_each_case_as_its_modal_sample(corpus, tmp_path):
    code, head_posts, _ = run_driver(single_record_args(corpus, tmp_path))

    assert code == 1
    assert head_posts == {REGRESSING: 3, STEADY: 1}
    run = read_run(tmp_path / "runs" / "apis-search" / "night-1")
    manifest = run.manifest
    assert (manifest.headline_check, manifest.revision) == (ANSWER, "abc123")
    assert manifest.environment == {"url": "http://head", "samples": "3"}
    assert manifest.dataset_digest.startswith("sha256:")
    assert [(r.case_id, r.trial) for r in run.results] == [("eth-health", 1), ("eth-steady", 1)]
    report = json.loads((tmp_path / "report.json").read_text())
    for result in run.results:
        entry = report["cases"][result.case_id]
        (modal,) = [i for i, s in enumerate(entry["samples"]["head"]) if s["modal"]]
        assert {c.name: c.verdict.value for c in result.checks} == {
            name: check["head"][modal]["verdict"] for name, check in entry["checks"].items()
        }
        assert result.tags == ("corpus/main.yaml", "answerability:answer")
        assert result.trace_id == "0" * 32
        assert result.fault is None
    verdicts = {r.case_id: {c.name: c.verdict.value for c in r.checks} for r in run.results}
    assert (verdicts["eth-health"]["entities"], verdicts["eth-health"][ANSWER]) == ("fail", "fail")
    assert verdicts["eth-steady"][ANSWER] == "pass"


def test_a_case_whose_runs_all_fail_on_infrastructure_is_an_infra_fault(corpus, tmp_path):
    down = for_regressing(lambda q, n: (503, problem(503, "service_unavailable")))

    run_driver(single_record_args(corpus, tmp_path), head=down)

    run = read_run(tmp_path / "runs" / "apis-search" / "night-1")
    faults = {r.case_id: r.fault for r in run.results}
    assert faults == {"eth-health": FaultClass.INFRA, "eth-steady": None}


def test_a_failed_answer_stays_a_finding_when_another_read_fails(corpus, tmp_path):
    """A graph read failure makes a case infra only when ``answer`` is not a definite
    failure: the regressing case fails ``entities`` and stays scored, while the steady
    case, whose only gap is the lost read, is an infra fault."""
    run_driver(single_record_args(corpus, tmp_path), graph=Raising(GraphReadFailure("down")))

    run = read_run(tmp_path / "runs" / "apis-search" / "night-1")
    results = {r.case_id: r for r in run.results}
    answers = {
        case_id: next(c for c in r.checks if c.name == ANSWER) for case_id, r in results.items()
    }
    assert answers["eth-health"].verdict.value == "fail"
    assert results["eth-health"].fault is None
    assert answers["eth-steady"].verdict.value == "unverifiable"
    assert results["eth-steady"].fault is FaultClass.INFRA


@pytest.mark.parametrize(("concurrency", "most"), [(1, 1), (4, 2)])
def test_single_mode_bounds_posts_and_runs_a_case_s_samples_side_by_side(
    corpus, tmp_path, concurrency, most
):
    """`eth-health` fails at head, so it takes one sample and then two more. The shared
    bound lets those two run side by side under ``--concurrency=4``; under 1 they wait."""
    in_flight = Counter()

    async def resolve(request: Request) -> JSONResponse:
        in_flight["now"] += 1
        in_flight["max"] = max(in_flight["max"], in_flight["now"])
        await asyncio.sleep(0.01)
        in_flight["now"] -= 1
        query = (await request.json())["input"]["query"]
        return JSONResponse(kenya() if query == REGRESSING else answer())

    async def schema(request: Request) -> JSONResponse:
        response = RESOLVE_RESPONSE_ADAPTER.json_schema(mode="serialization")
        return JSONResponse({"schema_version": 1, "request": {}, "response": response})

    app = Starlette(
        routes=[
            Route("/api/search/json-schema", schema),
            Route("/api/search/resolve", resolve, methods=["POST"]),
        ]
    )
    args = m._parser().parse_args(
        [
            "--single-url=http://head",
            f"--corpus-dir={corpus}",
            "--case=eth-health",
            f"--concurrency={concurrency}",
        ]
    )
    reads = m.Reads(catalogue=CATALOGUE, release=get_release_service(), graph=AllExist())

    async def go() -> int:
        mounts = {"http://head": httpx.ASGITransport(app=app)}
        async with httpx.AsyncClient(mounts=mounts) as client:
            return await m.run(args, reads=reads, client=client)

    assert asyncio.run(go()) == 1
    assert in_flight["max"] == most


def test_a_check_that_raises_in_single_mode_exits_2_with_its_traceback(
    corpus, tmp_path, monkeypatch, capsys
):
    transports, _, _ = _transports(steady, steady)

    @contextmanager
    def score_clients() -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(graph=Raising(ValueError("a bug")), sdmx=None, coverage=None)

    monkeypatch.setattr(m, "_load_catalogue", lambda: CATALOGUE)
    monkeypatch.setattr(m, "score_clients", score_clients)
    monkeypatch.setattr(
        httpx, "AsyncClient", functools.partial(httpx.AsyncClient, mounts=transports)
    )

    assert m.main(["--api-version=1", "--single-url=http://head", f"--corpus-dir={corpus}"]) == 2
    err = capsys.readouterr().err
    # The first crash cancels the other cases and is raised with its own traceback, once.
    assert err.count("Traceback (most recent call last)") == 1
    assert "raise self.error" in err
    assert err.rstrip().endswith("ValueError: a bug")


def test_a_case_that_cannot_build_its_request_stops_single_mode_before_any_post(
    corpus, tmp_path, monkeypatch
):
    real = m.build_request

    def build_request(case: Case) -> dict:
        if case.id == "eth-steady":
            raise ValueError("dataset_resubmit needs an identity definition")
        return real(case)

    monkeypatch.setattr(m, "build_request", build_request)

    with pytest.raises(ValueError, match="needs an identity definition"):
        run_driver(["--api-version=1", "--single-url=http://head", f"--corpus-dir={corpus}"])


@pytest.mark.parametrize("run_id", ["night 1", "-night", "a/b"])
def test_a_run_id_a_directory_cannot_take_is_a_usage_error(corpus, tmp_path, run_id):
    with pytest.raises(SystemExit) as raised:
        m._parser().parse_args(
            [
                "--api-version=1",
                "--single-url=http://head",
                f"--corpus-dir={corpus}",
                f"--run-id={run_id}",
            ]
        )

    assert raised.value.code == 2


def test_a_run_record_that_exists_stops_the_run_before_any_post(corpus, tmp_path):
    (tmp_path / "runs" / "apis-search" / "night-1").mkdir(parents=True)

    with pytest.raises(m.SetupError, match="already exists"):
        run_driver(single_record_args(corpus, tmp_path))


def test_a_records_path_that_is_a_file_stops_the_run_before_any_post(corpus, tmp_path):
    (tmp_path / "runs").write_text("not a directory")

    with pytest.raises(m.SetupError, match="cannot create the records directory"):
        run_driver(single_record_args(corpus, tmp_path))


def test_the_report_is_written_before_the_run_record(corpus, tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(m, "write_run", broken)

    with pytest.raises(OSError, match="disk full"):
        run_driver(single_record_args(corpus, tmp_path))

    assert (tmp_path / "report.json").exists()


@pytest.mark.parametrize("option", ["--run-id=night-1", "--revision=abc123"])
def test_a_record_option_without_records_is_a_usage_error(corpus, option):
    with pytest.raises(SystemExit) as raised:
        m.main(["--api-version=1", "--single-url=http://head", f"--corpus-dir={corpus}", option])

    assert raised.value.code == 2


def test_paired_mode_refuses_the_run_record_options(corpus, tmp_path):
    with pytest.raises(SystemExit) as raised:
        m.main([*paired_args(corpus, tmp_path), f"--records={tmp_path / 'runs'}"])

    assert raised.value.code == 2


def _report(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "report.json").read_text())


def _verdicts(tmp_path: Path, case_id: str) -> dict[str, str]:
    report = _report(tmp_path)
    return {name: e["verdict"] for name, e in report["cases"][case_id]["checks"].items()}


def test_base_infra_costs_only_the_checks_that_sent_the_case_to_base(corpus, tmp_path):
    """`entities` needs base and base fails on infrastructure; the checks that passed at
    head stay pass, so the run exits 3 for `entities` and `answer` alone."""
    unavailable = for_regressing(lambda q, n: (503, problem(503, "service_unavailable")))

    code, _, _ = run_driver(paired_args(corpus, tmp_path), base=unavailable)

    assert code == 3
    verdicts = _verdicts(tmp_path, "eth-health")
    assert {n for n, v in verdicts.items() if v == "infra"} == {"entities", "answer"}
    assert {v for n, v in verdicts.items() if n not in ("entities", "answer")} == {"pass"}


def test_a_base_degraded_on_every_sample_is_base_inconclusive(corpus, tmp_path):
    """The base app times out its own leg on every attempt of every sample, as the slow base
    of synth-ghg-emissions-nigeria did, and answers right. A degraded pass is no baseline,
    so the head's failure is neither a regression nor pre-existing: the run exits 3 and the
    summary names the case."""

    def degraded(query: str, n: int) -> tuple[int, dict]:
        body = answer()
        body["diagnostics"]["timed_out"] = True
        return 200, body

    code, _, base_posts = run_driver(paired_args(corpus, tmp_path), base=for_regressing(degraded))

    assert code == 3
    verdicts = _verdicts(tmp_path, "eth-health")
    assert verdicts["entities"] == verdicts["answer"] == "base_inconclusive"
    assert not set(verdicts.values()) & {"regression", "pre_existing"}
    # Each base sample retried twice and stayed degraded; no confirm round ran.
    assert base_posts[REGRESSING] == 9
    summary = (tmp_path / "summary.md").read_text()
    assert "had a degraded base pass (exit 3)" in summary
    assert "- `eth-health` entities: a base pass was degraded" in summary


def test_a_head_500_against_a_base_200_is_a_regression(corpus, tmp_path):
    crashing = for_regressing(lambda q, n: (500, problem(500, "internal_error")))

    code, head_posts, _ = run_driver(paired_args(corpus, tmp_path), head=crashing)

    assert code == 1
    assert _verdicts(tmp_path, "eth-health")["disposition"] == "regression"
    # Each head sample and the confirm sample retried twice before its 500 was scored.
    assert head_posts[REGRESSING] == 12


def test_a_check_that_raises_an_error_that_is_no_read_failure_exits_2(
    corpus, tmp_path, monkeypatch
):
    transports, _, _ = _transports(steady, steady)

    @contextmanager
    def score_clients() -> Iterator[SimpleNamespace]:
        yield SimpleNamespace(graph=Raising(ValueError("a bug")), sdmx=None, coverage=None)

    monkeypatch.setattr(m, "_load_catalogue", lambda: CATALOGUE)
    monkeypatch.setattr(m, "score_clients", score_clients)
    monkeypatch.setattr(
        httpx, "AsyncClient", functools.partial(httpx.AsyncClient, mounts=transports)
    )

    assert m.main(paired_args(corpus, tmp_path)) == 2


def test_a_rejected_head_request_passes_a_case_expecting_that_problem(tmp_path):
    case = f"""
- id: rejected
  query: {STEADY}
  why: The door refuses the request.
  expect:
    kind: problem
    problem: {{code: request_invalid}}
"""
    corpus = make_corpus(tmp_path, base=case, head=case)
    refusing = lambda q, n: (400, problem(400, "request_invalid"))  # noqa: E731

    code, head_posts, base_posts = run_driver(paired_args(corpus, tmp_path), head=refusing)

    assert code == 0
    assert set(_verdicts(tmp_path, "rejected").values()) == {"pass"}
    # Base answers where the case expects the refusal, so the case improved: three samples
    # a side and a confirm pair.
    assert (head_posts, base_posts) == ({STEADY: 4}, {STEADY: 4})
    assert _report(tmp_path)["cases"]["rejected"]["movement"] == "improved"


@pytest.mark.parametrize(
    ("head", "graph", "code"),
    [
        (lambda q, n: (503, problem(503, "service_unavailable")), None, 0),
        (steady, Raising(GraphReadFailure("graph down")), 3),
    ],
    ids=["failed run", "failed graph read"],
)
def test_a_known_task_failure_excuses_only_a_failed_run(tmp_path, head, graph, code):
    case = f"""
- id: slow
  query: {STEADY}
  why: Ethiopia is the recipient.
  known_failure: {{issue: 1, checks: [task_outcome]}}
  expect:
    definite:
      entities: [{{dcid: country/ETH, role: destination}}]
"""
    corpus = make_corpus(tmp_path, base=case, head=case)

    assert run_driver(paired_args(corpus, tmp_path), head=head, graph=graph)[0] == code


# Of 4 shards, eth-health and eth-steady fall in shard 2 and gone in shard 4, so the
# shard rows also pin the hash: a case that moved shard fails them.
@pytest.mark.parametrize(
    ("selection", "deleted", "ran"),
    [
        ([], ["gone"], {"eth-health", "eth-steady"}),
        (["--file=main"], ["gone"], {"eth-health", "eth-steady"}),
        (["--case=eth-steady"], [], {"eth-steady"}),
        (["--shard=2/4"], [], {"eth-health", "eth-steady"}),
        (["--shard=4/4"], ["gone"], set()),
        (["--shard=2/4", "--case=eth-steady"], [], {"eth-steady"}),
        (["--shard=4/4", "--case=eth-steady"], [], set()),
        (["--shard=4/4", "--file=main"], ["gone"], set()),
    ],
    ids=[
        "everything",
        "the file holding the deleted case",
        "one other case",
        "the shard of the head cases",
        "the shard of the deleted case",
        "a case in the shard",
        "a case outside the shard",
        "a shard of a file",
    ],
)
def test_the_case_set_lists_only_the_selected_cases(corpus, tmp_path, selection, deleted, ran):
    run_driver([*paired_args(corpus, tmp_path), *selection], head=steady)

    report = json.loads((tmp_path / "report.json").read_text())
    assert report["case_set"]["deleted"] == deleted
    assert set(report["cases"]) == ran


def _tiered(case_id: str, *, tier: str | None, known: bool = False, query: str = STEADY) -> str:
    tier_line = f"\n  tier: {tier}" if tier else ""
    known_line = "\n  known_failure: {issue: 1, checks: [entities]}" if known else ""
    return f"""
- id: {case_id}
  query: {query}
  why: Ethiopia is the recipient.{tier_line}{known_line}
  expect:
    definite:
      entities: [{{dcid: country/ETH, role: destination}}]
"""


def test_tier_core_runs_the_core_cases_and_diffs_them_against_base_by_id(tmp_path):
    """A case promoted to core keeps its old known failure unreported; a deleted case is
    listed whatever its tier."""
    base = (
        _tiered("promoted", tier=None, known=True)
        + _tiered("stays-full", tier="full")
        + _tiered("dropped-core", tier="core")
        + _tiered("dropped-full", tier="full")
    )
    head = _tiered("promoted", tier="core", known=True) + _tiered("stays-full", tier="full")
    corpus = make_corpus(tmp_path, base=base, head=head)

    run_driver([*paired_args(corpus, tmp_path), "--tier=core"], head=steady)

    report = json.loads((tmp_path / "report.json").read_text())
    assert set(report["cases"]) == {"promoted"}
    assert report["tier"] == "core"
    assert report["case_set"] == {
        "deleted": ["dropped-core", "dropped-full"],
        "newly_ineligible": {},
        "newly_known_failure": {},
        "left_core": [],
    }


def test_tier_core_lists_full_case_edits_and_runs_the_cases_the_change_adds_or_changes(
    tmp_path,
):
    """A full case gaining a known failure and a core case moved to full are listed; a
    changed or added full case runs beside the core ones, an unchanged one does not."""
    base = (
        _tiered("core", tier="core")
        + _tiered("gains-known", tier="full")
        + _tiered("demoted", tier="core")
        + _tiered("changed", tier="full")
        + _tiered("same", tier="full")
    )
    head = (
        _tiered("core", tier="core")
        + _tiered("gains-known", tier="full", known=True)
        + _tiered("demoted", tier="full")
        + _tiered("changed", tier="full", query=f"{STEADY} in 2020")
        + _tiered("same", tier="full")
        + _tiered("added", tier="full")
    )
    corpus = make_corpus(tmp_path, base=base, head=head)

    run_driver([*paired_args(corpus, tmp_path), "--tier=core"], head=steady)

    report = json.loads((tmp_path / "report.json").read_text())
    assert list(report["cases"]) == ["core", "changed", "added"]
    assert report["cases"]["added"]["new_case"] is True
    assert report["case_set"] == {
        "deleted": [],
        "newly_ineligible": {},
        "newly_known_failure": {"gains-known": ["entities"]},
        "left_core": ["demoted"],
    }


def test_tier_core_runs_a_full_case_whose_known_failure_the_change_drops(tmp_path):
    """Dropping a check from a full case's known failure leaves its hash alone but claims
    the check passes, so the case runs and a failure on the dropped check reads as new; a
    full case keeping its known failure does not run."""
    base = (
        _tiered("core", tier="core")
        + _tiered("fixed", tier="full", known=True, query=REGRESSING)
        + _tiered("still-known", tier="full", known=True)
    )
    head = (
        _tiered("core", tier="core")
        + _tiered("fixed", tier="full", query=REGRESSING)
        + _tiered("still-known", tier="full", known=True)
    )
    corpus = make_corpus(tmp_path, base=base, head=head)

    code, _, _ = run_driver([*paired_args(corpus, tmp_path), "--tier=core"])

    report = json.loads((tmp_path / "report.json").read_text())
    assert list(report["cases"]) == ["core", "fixed"]
    assert report["cases"]["fixed"]["new_case"] is False
    assert report["cases"]["fixed"]["dropped_known_failure"] == ["entities"]
    assert _verdicts(tmp_path, "fixed")["entities"] == "new_case_failure"
    assert code == 1


@pytest.mark.parametrize("tier", [["--tier=core"], []], ids=["core", "every case"])
@pytest.mark.parametrize("ineligible", ["activation: pending_data:crs", "slice: holdout"])
def test_a_case_that_becomes_eligible_runs_and_is_judged_as_new(tmp_path, tier, ineligible):
    """Going live or joining the main slice leaves the expectation hash alone, but base
    never gated the case, so it runs under any tier and its failures read as new."""
    base = _tiered("core", tier="core") + _tiered(
        "activated", tier="full", query=REGRESSING
    ).replace("\n  expect:", f"\n  {ineligible}\n  expect:")
    head = _tiered("core", tier="core") + _tiered("activated", tier="full", query=REGRESSING)
    corpus = make_corpus(tmp_path, base=base, head=head)

    code, _, _ = run_driver([*paired_args(corpus, tmp_path), *tier])

    report = json.loads((tmp_path / "report.json").read_text())
    assert list(report["cases"]) == ["core", "activated"]
    assert report["cases"]["activated"]["new_case"] is True
    assert _verdicts(tmp_path, "activated")["entities"] == "new_case_failure"
    assert code == 1


@pytest.mark.parametrize(
    ("before", "after", "dropped"),
    [
        (None, ["entities"], None),
        (["entities"], ["entities", "measure"], None),
        (["entities", "measure"], ["entities"], ["measure"]),
        (["entities"], ["measure"], ["entities"]),
        (["entities"], None, ["entities"]),
    ],
    ids=["added", "widened", "narrowed", "swapped", "removed"],
)
def test_a_case_changes_when_its_known_failure_drops_a_check(tmp_path, before, after, dropped):
    """Only a dropped check marks the case changed, and only that check is judged as new."""

    def corpus(name: str, checks: list[str] | None) -> dict[str, list[Case]]:
        marker = f"\n  known_failure: {{issue: 1, checks: [{', '.join(checks)}]}}" if checks else ""
        path = tmp_path / name
        path.mkdir()
        (path / "main.yaml").write_text(
            f"- id: x\n  query: {STEADY}\n  why: w.{marker}\n"
            "  expect:\n    definite:\n"
            "      entities: [{dcid: country/ETH, role: destination}]\n"
            "      measure: {shape: {measured_property: amount}}\n"
        )
        return load_case_files(path)

    base, head = corpus("base", before), corpus("head", after)

    assert m._dropped_known(head, base).get("x") == (frozenset(dropped) if dropped else None)
    assert m._changed_ids(head, base) == ({"x"} if dropped else set())


def test_tier_core_keeps_to_core_cases_when_the_base_corpus_does_not_load(tmp_path):
    head = _tiered("core", tier="core") + _tiered("full", tier="full")
    corpus = make_corpus(tmp_path, base="- not: a case\n", head=head)

    run_driver([*paired_args(corpus, tmp_path), "--tier=core"], head=steady)

    report = json.loads((tmp_path / "report.json").read_text())
    assert report["base_corpus"]["loaded"] is False
    assert set(report["cases"]) == {"core"}


def test_without_a_tier_no_case_is_listed_as_leaving_core(tmp_path):
    corpus = make_corpus(
        tmp_path, base=_tiered("demoted", tier="core"), head=_tiered("demoted", tier="full")
    )

    run_driver(paired_args(corpus, tmp_path), head=steady)

    report = json.loads((tmp_path / "report.json").read_text())
    assert report["case_set"]["left_core"] == []


def test_a_case_tier_defaults_to_full_and_rejects_other_values(tmp_path):
    corpus = make_corpus(tmp_path, base=_tiered("x", tier=None), head=_tiered("x", tier="nightly"))

    with pytest.raises(m.SetupError, match="does not load"):
        run_driver([*paired_args(corpus, tmp_path), "--tier=core"], head=steady)
    assert m.load_base_corpus("HEAD", corpus)[0]["main"][0].tier == "full"


def test_shards_partition_the_cases_by_a_stable_hash_of_the_id():
    ids = [f"case-{n}" for n in range(200)]
    shards = [m.Shard(k, 4) for k in range(1, 5)]

    owners = {case_id: [s.index for s in shards if s.holds(case_id)] for case_id in ids}

    assert all(len(owner) == 1 for owner in owners.values())
    assert all(any(owner == [k] for owner in owners.values()) for k in range(1, 5))


@pytest.mark.parametrize("mode", ["paired", "single"])
def test_a_shard_with_no_case_exits_0_and_says_so(corpus, tmp_path, mode):
    argv = paired_args(corpus, tmp_path)
    if mode == "single":
        argv = ["--single-url=http://head", *argv[3:]]

    code, head_posts, base_posts = run_driver([*argv, "--shard=1/4"])

    assert (code, head_posts, base_posts) == (0, {}, {})
    report = json.loads((tmp_path / "report.json").read_text())
    assert (report["shard"], report["cases"]) == ("1/4", {})
    summary = (tmp_path / "summary.md").read_text()
    assert "(shard 1/4)" in summary.splitlines()[0]
    assert "No eligible case falls in this selection" in summary


@pytest.mark.parametrize("spec", ["0/4", "5/4", "x/2", "1/0", "-1/2", "1", "1/2/3"])
def test_a_bad_shard_spec_is_a_usage_error(spec):
    with pytest.raises(SystemExit) as exit_:
        m.main(["--single-url=http://head", f"--shard={spec}"])

    assert exit_.value.code == 2


def test_a_head_wrong_differently_on_each_sample_regresses_on_answer(corpus, tmp_path):
    """No data on every head sample, then a definite answer naming the wrong recipient in
    the confirm round: no single check fails on every head sample, but the answer does."""
    wrong = for_regressing(lambda q, n: (200, no_data() if n <= 3 else kenya()))

    code, head_posts, _ = run_driver(paired_args(corpus, tmp_path), head=wrong)

    assert code == 1
    verdicts = _verdicts(tmp_path, "eth-health")
    assert {n for n, v in verdicts.items() if v in BLOCKING} == {"answer"}
    assert verdicts["answer"] == "regression"
    assert head_posts[REGRESSING] == 4
    summary = (tmp_path / "summary.md").read_text()
    assert (
        "| `eth-health` | answer | regression | disposition / disposition / disposition / entities |"
        in summary
    )


@pytest.mark.parametrize(
    ("known", "answer_verdict"),
    [
        ("", "pre_existing"),
        ("  known_failure: {issue: 1, checks: [entities]}\n", "wrong_answer_at_base"),
    ],
    ids=["entities asserted", "entities a known failure"],
)
def test_a_head_refusing_a_wrong_base_answer_does_not_block(tmp_path, known, answer_verdict):
    """Base answers definite on the wrong recipient and head answers no data. The head has
    no right answer to regress from on `disposition`, nor on `answer` when `entities` is a
    known failure that `answer` leaves out."""
    head_case = f"- id: eth-health\n  query: {REGRESSING}\n"
    cases = CASES.replace(head_case, head_case + known)
    corpus = make_corpus(tmp_path, base=cases, head=cases)
    refusing = for_regressing(lambda q, n: (200, no_data()))

    code, _, _ = run_driver(
        paired_args(corpus, tmp_path),
        head=refusing,
        base=for_regressing(lambda q, n: (200, kenya())),
    )

    assert code == 0
    verdicts = _verdicts(tmp_path, "eth-health")
    assert (verdicts["disposition"], verdicts["answer"]) == ("wrong_answer_at_base", answer_verdict)
    summary = (tmp_path / "summary.md").read_text()
    assert "### Wrong answers at base" in summary
    assert "- `eth-health` disposition: head status: got 'no_data'" in summary
    assert "; base entities: " in summary


def test_a_known_failure_passing_on_one_sample_of_three_is_not_fixed(tmp_path):
    case = f"""
- id: flaky
  query: {REGRESSING}
  why: Ethiopia is the recipient.
  known_failure: {{issue: 1, checks: [entities]}}
  expect:
    definite:
      entities: [{{dcid: country/ETH, role: destination}}]
"""
    corpus = make_corpus(tmp_path, base=case, head=case)
    right_once = lambda q, n: (200, answer() if n == 1 else kenya())  # noqa: E731

    code, head_posts, _ = run_driver(paired_args(corpus, tmp_path), head=right_once)

    assert code == 0
    report = json.loads((tmp_path / "report.json").read_text())
    entities = report["cases"]["flaky"]["checks"]["entities"]
    assert (entities["verdict"], entities["fixed"]) == ("known_failure", False)
    assert head_posts == {REGRESSING: 3}


@pytest.mark.parametrize(
    ("base", "code", "verdict"),
    [
        (steady, 1, "regression"),
        (for_regressing(lambda q, n: (504, problem(504, "timeout"))), 3, "infra"),
    ],
    ids=["base answers", "base times out too"],
)
def test_a_head_timeout_is_judged_against_base(tmp_path, base, code, verdict):
    """A failed head run fails `task_outcome`; only a failed base run is infra. It is n/a
    on the other checks, and a known failure it covers is not fixed."""
    known = f"- id: eth-health\n  query: {REGRESSING}\n  known_failure: {{issue: 1, checks: [entities]}}\n"
    cases = CASES.replace(f"- id: eth-health\n  query: {REGRESSING}\n", known)
    corpus = make_corpus(tmp_path, base=cases, head=cases)
    timing_out = for_regressing(lambda q, n: (504, problem(504, "timeout")))

    result = run_driver(paired_args(corpus, tmp_path), head=timing_out, base=base)[0]

    assert result == code
    report = json.loads((tmp_path / "report.json").read_text())
    # Head's first 504 and then the confirm head's, or the probe's, which the base round
    # reuses without counting it again.
    assert report["timeouts"] == 2
    # Only the probe that timed out at base counts; eth-steady's probe answered.
    assert report["probe_failures"] == (1 if verdict == "infra" else 0)
    checks = report["cases"]["eth-health"]["checks"]
    assert (checks["task_outcome"]["verdict"], checks["answer"]["verdict"]) == (verdict, verdict)
    assert (checks["entities"]["verdict"], checks["entities"]["fixed"]) == ("known_failure", False)
    others = {
        e["verdict"] for n, e in checks.items() if n not in ("task_outcome", "answer", "entities")
    }
    assert others == {"pass"}


def test_a_head_run_with_one_failed_sample_passes_on_the_samples_that_answered(corpus, tmp_path):
    """The first head sample gets the app's timeout, which is not retried; the other two answer."""
    first_fails = for_regressing(
        lambda q, n: (504, problem(504, "timeout")) if n == 1 else (200, answer())
    )

    code, head_posts, base_posts = run_driver(paired_args(corpus, tmp_path), head=first_fails)

    assert code == 0
    report = json.loads((tmp_path / "report.json").read_text())
    checks = report["cases"]["eth-health"]["checks"]
    outcome = {
        n: (checks[n]["verdict"], checks[n]["unstable"])
        for n in ("task_outcome", "answer", "entities")
    }
    assert outcome == {
        "task_outcome": ("pass", True),
        "answer": ("pass", True),
        "entities": ("pass", False),
    }
    assert head_posts[REGRESSING] == 3
    # Only the probe ran at base. Head's first sample failed on infrastructure, so the case
    # has no rate pair, and its 504 is counted.
    assert base_posts == {REGRESSING: 1, STEADY: 1}
    assert report["cases"]["eth-health"]["rate_pair"] is None
    assert report["timeouts"] == 1


def _known_disposition_sample(case: Case, asserted: Verdict) -> m.SampleScore:
    """A sample of ``case`` on which `disposition`, its known failure, fails, every other
    check the case asserts reads ``asserted``, and the rest are n/a."""
    others = asserted_checks(case) - m.known_checks(case)

    def verdict(name: str) -> Verdict:
        if name == "disposition":
            return Verdict.FAIL
        return asserted if name in others else Verdict.NA

    results = {name: Result(verdict(name)) for name in m._checks()}
    results[ANSWER] = answer_result(results, known=m.known_checks(case))
    return m.SampleScore(sample=None, results=results, modal=True)


@pytest.mark.parametrize(("first", "more"), [(Verdict.UNREACHED, True), (Verdict.PASS, False)])
def test_a_first_head_sample_that_reaches_no_asserted_check_takes_more_samples(first, more):
    """dq-crs-048 lists `disposition` as a known failure, so a first answer in a status it
    does not accept leaves every other asserted check unreached. That settles nothing: the
    later samples may reach the checks and fail them."""
    case = next(c for c in load_cases() if c.id == "dq-crs-048")
    others = asserted_checks(case) - m.known_checks(case)
    assert others
    state = m.CaseState(case=case, file="crs", new_case=False)
    state.rounds["head"] = [_known_disposition_sample(case, first)]
    state.judge()
    assert state.wants_more_samples() is more
    if not more:
        return

    state.rounds["head"] += [_known_disposition_sample(case, Verdict.FAIL)] * 2
    state.judge()
    assert {state.judgements[c].outcome for c in {*others, ANSWER}} == {Outcome.NEEDS_BASE}


def other_spec() -> dict:
    """The worked example under another spec id: the same recipient, another reading."""
    body = answer()
    body["parts"][0]["spec"]["spec_id"] = "spec_other"
    return body


@pytest.mark.parametrize(
    ("head", "code", "verdict", "posts"),
    [
        pytest.param(steady, 0, "pass", 3, id="every-run-agrees"),
        pytest.param(
            lambda q, n: (200, other_spec() if n == 2 else answer()),
            1,
            "new_case_failure",
            6,
            id="one-run-differs",
        ),
    ],
)
def test_a_repeated_case_gates_on_every_run_giving_one_answer(tmp_path, head, code, verdict, posts):
    """A new case with `repeat: 3` takes three head samples in the first round, and blocks
    when one of them answers with another spec, though each answer passes its checks. A
    blocked case takes the rest of its samples, at least three more."""
    repeated = CASES.replace(
        "  query: health ODA to Ethiopia\n", "  query: health ODA to Ethiopia\n  repeat: 3\n"
    )
    corpus = make_corpus(tmp_path, base=GONE, head=repeated)

    exit_code, head_posts, _ = run_driver(
        [*paired_args(corpus, tmp_path), "--case=eth-steady"], head=head
    )

    assert exit_code == code
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["cases"]["eth-steady"]["checks"]["agreement"]["verdict"] == verdict
    assert report["cases"]["eth-steady"]["checks"]["entities"]["verdict"] == "pass"
    assert head_posts[STEADY] == posts


def test_the_header_names_the_head_commit_and_each_case_its_known_failure_issue(tmp_path):
    known = f"- id: eth-health\n  query: {REGRESSING}\n  known_failure: {{issue: 1201, checks: [measure]}}\n"
    cases = CASES.replace(f"- id: eth-health\n  query: {REGRESSING}\n", known)
    corpus = make_corpus(tmp_path, base=cases, head=cases)

    run_driver(paired_args(corpus, tmp_path), head=steady)

    report = _report(tmp_path)
    head = subprocess.run(
        ["git", "-C", str(corpus), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert (report["head_sha"], report["timeouts"]) == (head, 0)
    issues = {c: e["known_failure_issue"] for c, e in report["cases"].items()}
    assert issues == {"eth-health": 1201, "eth-steady": None}


def test_a_case_head_fixes_is_improved_after_the_extension_and_the_confirm_pair(corpus, tmp_path):
    """Head answers right and base names the wrong recipient. The first probe sample fails
    plainly, so both sides take their three samples and one confirm pair agrees."""
    code, head_posts, base_posts = run_driver(
        paired_args(corpus, tmp_path), head=steady, base=regressing
    )

    assert code == 0
    assert head_posts == base_posts == {REGRESSING: 4, STEADY: 1}
    entry = _report(tmp_path)["cases"]["eth-health"]
    assert entry["movement"] == "improved"
    assert entry["rate_pair"] == {"head": True, "base": False}
    assert [len(entry["samples"][r]) for r in ("head", "base_probe", "base")] == [3, 1, 3]
    assert entry["checks"]["answer"]["confirm_base"][0]["verdict"] == "fail"
    assert _report(tmp_path)["cases"]["eth-steady"]["movement"] == "unchanged"


@pytest.mark.parametrize(
    ("head", "base", "headline", "section"),
    [
        pytest.param(None, None, "⚠️ 1 regression", "### Regressions (1)", id="regressed"),
        pytest.param(steady, regressing, "✅ 1 improved", "### Improved (1)", id="improved"),
    ],
)
def test_the_driver_report_renders_as_the_pr_comment(
    corpus, tmp_path, head, base, headline, section
):
    """The report the driver writes, not a hand-built fixture, renders the comment."""
    sides = {k: v for k, v in (("head", head), ("base", base)) if v is not None}
    run_driver(paired_args(corpus, tmp_path), **sides)
    report = _report(tmp_path)

    comment = pr_comment_markdown(report, run_url="https://run", shards=1, reasons={})

    assert comment.splitlines()[0] == f"<!-- eval-gate-report head={report['head_sha']} -->"
    assert headline in comment.splitlines()[1]
    assert section in comment
    assert "`eth-health`" in comment


@pytest.mark.parametrize(
    ("base", "posts", "confirmed"),
    [
        pytest.param(
            for_regressing(lambda q, n: (200, kenya() if n <= 3 else answer())),
            4,
            True,
            id="confirm-base-passes",
        ),
        pytest.param(
            for_regressing(lambda q, n: (200, kenya() if n == 1 else answer())),
            3,
            False,
            id="extension-base-passes",
        ),
    ],
)
def test_an_improvement_the_samples_do_not_bear_out_is_unstable(
    corpus, tmp_path, base, posts, confirmed
):
    """A base right on a later sample, of the extension or of the confirm pair, leaves no
    improvement. Only a candidate the extension bears out takes the confirm pair."""
    code, head_posts, base_posts = run_driver(paired_args(corpus, tmp_path), head=steady, base=base)

    assert code == 0
    assert (head_posts[REGRESSING], base_posts[REGRESSING]) == (posts, posts)
    entry = _report(tmp_path)["cases"]["eth-health"]
    assert entry["movement"] == "unstable"
    assert ("confirm_base" in entry["samples"]) is confirmed
    assert entry["rate_pair"] == {"head": True, "base": False}


@pytest.mark.parametrize(
    ("first_failing_post", "confirmed"),
    [pytest.param(2, False, id="base-extension"), pytest.param(4, True, id="confirm-base")],
)
def test_an_improvement_check_lost_to_infrastructure_is_not_judged(
    corpus, tmp_path, first_failing_post, confirmed
):
    """Base fails plainly on the probe, then its extension or its confirm sample fails on
    infrastructure: the candidate is neither improved nor unstable but not judged."""
    base = for_regressing(
        lambda q, n: (200, kenya()) if n < first_failing_post else (503, problem(503, "busy"))
    )

    code, _, _ = run_driver(paired_args(corpus, tmp_path), head=steady, base=base)

    assert code == 0
    entry = _report(tmp_path)["cases"]["eth-health"]
    assert (entry["movement"], entry["improvement_lost"]) == ("not_judged", True)
    assert ("confirm_base" in entry["samples"]) is confirmed
    assert entry["rate_pair"] == {"head": True, "base": False}
    assert _report(tmp_path)["cases"]["eth-steady"]["improvement_lost"] is False


def test_a_degraded_base_extension_loses_the_improvement_check(corpus, tmp_path):
    """The probe fails plainly, then a base extension sample stays degraded after its
    retries: the gate reads such a base as inconclusive, so the candidate is not judged."""

    def degraded_after_probe(query: str, n: int) -> tuple[int, dict]:
        body = kenya()
        if n > 1:
            body["diagnostics"]["timed_out"] = True
        return 200, body

    code, _, _ = run_driver(
        paired_args(corpus, tmp_path), head=steady, base=for_regressing(degraded_after_probe)
    )

    assert code == 0
    entry = _report(tmp_path)["cases"]["eth-health"]
    assert (entry["movement"], entry["improvement_lost"]) == ("not_judged", True)


def test_a_degraded_probe_failure_is_no_improvement_candidate(corpus, tmp_path):
    def degraded_kenya(query: str, n: int) -> tuple[int, dict]:
        body = kenya()
        body["diagnostics"]["timed_out"] = True
        return 200, body

    code, head_posts, base_posts = run_driver(
        paired_args(corpus, tmp_path), head=steady, base=for_regressing(degraded_kenya)
    )

    assert code == 0
    # One probe sample, retried twice as degraded; no extension and no confirm pair.
    assert (head_posts[REGRESSING], base_posts[REGRESSING]) == (1, 3)
    assert _report(tmp_path)["cases"]["eth-health"]["movement"] == "unchanged"


def test_a_base_round_reuses_the_probe_sample(corpus, tmp_path):
    """With two samples a side the regressing case posts once more at base for its base
    round, then once for the confirm pair: the probe is the base round's first sample."""
    code, _, base_posts = run_driver([*paired_args(corpus, tmp_path), "--samples=2"])

    assert code == 1
    assert base_posts == {REGRESSING: 3, STEADY: 1}
    samples = _report(tmp_path)["cases"]["eth-health"]["samples"]
    assert len(samples["base"]) == 2
    assert samples["base"][0]["trace_id"] == samples["base_probe"][0]["trace_id"]


def test_a_base_round_extends_a_repeated_probe_to_exactly_the_samples(tmp_path):
    """A case with `repeat: 2` probes twice at base; at three samples its base round adds one
    sample, not another `repeat`."""
    repeated = CASES.replace(f"  query: {REGRESSING}\n", f"  query: {REGRESSING}\n  repeat: 2\n")
    corpus = make_corpus(tmp_path, base=repeated, head=repeated)

    code, _, base_posts = run_driver([*paired_args(corpus, tmp_path), "--case=eth-health"])

    assert code == 1
    samples = _report(tmp_path)["cases"]["eth-health"]["samples"]
    assert (len(samples["base_probe"]), len(samples["base"])) == (2, 3)
    # Two probe posts, one to extend them to three, then the confirm pair's `repeat` of two.
    assert base_posts[REGRESSING] == 5


@pytest.mark.parametrize("concurrency", [1, 2])
def test_the_head_round_and_the_probe_share_one_bound_on_posts(corpus, tmp_path, concurrency):
    """Two cases a side, run side by side, never hold more than ``--concurrency`` posts in
    flight across both apps."""
    in_flight = Counter()

    def counting_app(reply: Reply) -> Starlette:
        async def resolve(request: Request) -> JSONResponse:
            in_flight["now"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["now"])
            await asyncio.sleep(0.02)
            in_flight["now"] -= 1
            status, body = reply((await request.json())["input"]["query"], 1)
            return JSONResponse(body, status_code=status)

        async def schema(request: Request) -> JSONResponse:
            response = RESOLVE_RESPONSE_ADAPTER.json_schema(mode="serialization")
            return JSONResponse({"schema_version": 1, "request": {}, "response": response})

        return Starlette(
            routes=[
                Route("/api/search/json-schema", schema),
                Route("/api/search/resolve", resolve, methods=["POST"]),
            ]
        )

    args = m._parser().parse_args([*paired_args(corpus, tmp_path), f"--concurrency={concurrency}"])
    release = get_release_service()
    reads = m.Reads(catalogue=CATALOGUE, release=release, graph=AllExist())

    async def go() -> int:
        mounts = {
            "http://head": httpx.ASGITransport(app=counting_app(steady)),
            "http://base": httpx.ASGITransport(app=counting_app(steady)),
        }
        async with httpx.AsyncClient(mounts=mounts) as client:
            return await m.run(args, reads=reads, client=client)

    assert asyncio.run(go()) == 0
    assert in_flight["max"] == concurrency


# -- case_movement, rate_pair and the probe as base, on hand-built states --------------

_ANSWERED = Sample(
    body={}, status=200, degraded=False, request_rejected=False, attempts=1, elapsed_s=0.0
)


def _score(*, answered: bool = True, **verdicts: Verdict) -> m.SampleScore:
    """A sample with the given verdicts, or one whose run failed when not ``answered``."""
    results = {name: Result(v) for name, v in verdicts.items()}
    return m.SampleScore(sample=_ANSWERED if answered else None, results=results, modal=True)


def _state(*, new_case: bool = False, **outcomes: Outcome | Judgement) -> m.CaseState:
    case = next(c for c in load_cases() if c.id == "dq-crs-015")
    state = m.CaseState(case=case, file="crs", new_case=new_case)
    for check, outcome in outcomes.items():
        state.judgements[check] = outcome if isinstance(outcome, Judgement) else Judgement(outcome)
    return state


def test_a_dropped_known_failure_check_reads_new_while_the_others_stay_paired():
    """A check dropped from the known failure that still fails reads as new; another
    check failing at head and base alike stays pre-existing."""
    case = next(c for c in load_cases() if c.id == "dq-crs-015")
    state = m.CaseState(
        case=case, file="crs", new_case=False, dropped_known=frozenset({"entities"})
    )
    state.rounds["head"] = [_score(entities=Verdict.FAIL, measure=Verdict.FAIL)] * 3
    state.rounds["base"] = [_score(entities=Verdict.FAIL, measure=Verdict.FAIL)] * 3

    state.judge()

    assert state.judgements["entities"].outcome == Outcome.NEW_CASE_FAILURE
    assert state.judgements["measure"].outcome == Outcome.PRE_EXISTING


@pytest.mark.parametrize(
    ("outcomes", "new_case", "improvement", "movement"),
    [
        (
            {"measure": Outcome.REGRESSION, ANSWER: Outcome.NEW_CASE_FAILURE},
            False,
            None,
            "regressed",
        ),
        ({"measure": Outcome.UNVERIFIABLE_AT_BASE}, False, None, "regressed"),
        ({"measure": Outcome.NEW_CASE_FAILURE, ANSWER: Outcome.INFRA}, True, None, "new_failing"),
        ({"measure": Outcome.INFRA, ANSWER: Outcome.PASS}, False, True, "not_judged"),
        ({"measure": Outcome.BASE_INCONCLUSIVE}, False, None, "not_judged"),
        ({ANSWER: Outcome.PASS}, False, True, "improved"),
        ({"measure": Judgement(Outcome.KNOWN_FAILURE, fixed=True)}, False, False, "fixed"),
        ({ANSWER: Judgement(Outcome.PASS, unstable=True)}, False, None, "unstable"),
        ({ANSWER: Outcome.UNSTABLE}, False, None, "unstable"),
        ({ANSWER: Outcome.PASS}, False, False, "unstable"),
        ({ANSWER: Outcome.PASS}, False, "lost", "not_judged"),
        ({ANSWER: Outcome.PASS}, True, None, "new"),
        (
            {ANSWER: Outcome.PRE_EXISTING, "measure": Outcome.WRONG_ANSWER_AT_BASE},
            False,
            None,
            "unchanged",
        ),
    ],
)
def test_case_movement_takes_the_first_class_that_holds(outcomes, new_case, improvement, movement):
    state = _state(new_case=new_case, **outcomes)
    if improvement == "lost":
        state.improvement_lost = True
    else:
        state.improvement = improvement

    assert m.case_movement(state) == movement


@pytest.mark.parametrize(
    "probe",
    [
        [_score(structural=Verdict.PASS)],
        [_score(structural=Verdict.NA)],
        [_score(structural=Verdict.FAIL)],
        [_score(answered=False, structural=Verdict.NA)],
        [],
    ],
    ids=["passes", "n/a", "fails", "failed-run", "no-probe"],
)
def test_a_structural_failure_is_a_movement_whatever_the_probe(probe):
    """`structural` validates head's response against the PR's own models and is n/a at
    base, so no probe outcome changes the movement."""
    state = _state(structural=Outcome.STRUCTURAL_FAILURE, **{ANSWER: Outcome.PRE_EXISTING})
    if probe:
        state.rounds["base_probe"] = probe
    if probe and probe[0].infra:
        state.infra_errors["base_probe"] = "HTTP 503"

    assert m.case_movement(state) == "structural"


@pytest.mark.parametrize(
    ("round_", "lost"),
    [("base", True), ("confirm_base", True), ("head", True), ("base_probe", False)],
)
def test_a_failed_graph_read_in_a_checked_round_loses_the_improvement(round_, lost):
    """An ``answer`` a failed graph or coverage read left infra counts as lost, though the
    sample itself answered."""
    read_failed = _score(**{ANSWER: Verdict.FAIL})
    read_failed.results[ANSWER] = Result(Verdict.UNVERIFIABLE, "graph 503", infra=True)
    state = _state(**{ANSWER: Outcome.PASS})
    state.rounds[round_] = [_score(**{ANSWER: Verdict.FAIL}), read_failed]

    assert m._round_infra(state, ("head", "base", "confirm_base")) is lost


def test_probe_failures_count_cases_whose_probe_run_failed_on_infrastructure():
    failed, timed_out, answered = _state(), _state(), _state()
    failed.infra_errors["base_probe"] = "HTTP 503"
    timed_out.infra_errors["base_probe"] = "HTTP 504"
    answered.infra_errors["head"] = "HTTP 503"

    assert m.count_probe_failures([failed, timed_out, answered]) == 2


def test_the_probe_is_read_as_the_base_side_and_never_judged():
    """A failed probe run is base infrastructure, not a failed head run, and a head that
    fails every sample still waits for its base round with the probe in hand."""
    state = _state()
    state.rounds["head"] = [_score(task_outcome=Verdict.FAIL)] * 3
    state.rounds["base_probe"] = [_score(answered=False, task_outcome=Verdict.FAIL)]

    (probe,) = state.observations("base_probe", "task_outcome")
    assert (probe.infra, probe.run_failed) == ("run", False)
    state.judge()
    assert state.judgements["task_outcome"].outcome == Outcome.NEEDS_BASE


@pytest.mark.parametrize(
    ("head", "probe", "new_case", "probe_error", "pair"),
    [
        (Verdict.PASS, Verdict.FAIL, False, False, {"head": True, "base": False}),
        (Verdict.FAIL, Verdict.PASS, False, False, {"head": False, "base": True}),
        (Verdict.PASS, Verdict.PASS, True, False, None),
        (Verdict.PASS, Verdict.UNVERIFIABLE, False, False, None),
        (Verdict.UNREACHED, Verdict.PASS, False, False, None),
        (None, Verdict.PASS, False, False, None),
        (Verdict.PASS, None, False, False, None),
        (Verdict.PASS, Verdict.PASS, False, True, None),
    ],
    ids=[
        "head-only",
        "base-only",
        "new-case",
        "unverifiable",
        "unreached",
        "head-run-failed",
        "no-probe",
        "probe-run-failed",
    ],
)
def test_the_rate_pair_is_head_s_first_sample_against_the_first_probe_sample(
    head, probe, new_case, probe_error, pair
):
    state = _state(new_case=new_case)
    state.first_head = None if head is None else _score(**{ANSWER: head})
    if probe is not None:
        state.rounds["base_probe"] = [_score(answered=not probe_error, **{ANSWER: probe})]
    if probe_error:
        state.infra_errors["base_probe"] = "HTTP 504"

    assert m.rate_pair(state) == pair


def test_a_paired_run_proves_itself_to_a_base_that_reads_a_secret_and_to_one_that_does_not(
    monkeypatch,
):
    monkeypatch.setenv("RECORDS_PRINCIPAL", "base-secret")
    token = service_headers("records")
    url = "http://127.0.0.1:8101"
    assert m.grant_proof(url, "records", secret_env="RECORDS_PRINCIPAL") == {
        **token,
        "x-dfo-principal": "base-secret",
    }
    monkeypatch.delenv("RECORDS_PRINCIPAL")
    assert m.grant_proof(url, "records", secret_env="RECORDS_PRINCIPAL") == token


@pytest.mark.parametrize(
    ("url", "audience"),
    [("https://apis.example", ""), ("http://localhost:8080", "https://apis.example/")],
    ids=["deployed", "proxied"],
)
def test_a_deployed_target_is_sent_no_test_token(monkeypatch, url, audience):
    monkeypatch.setenv("DFO_APIS_AUDIENCE", audience)
    apis_auth.cache_clear()
    try:
        ctx = m.Reads(catalogue=CATALOGUE, release=get_release_service(), api_version=2).context(
            {"components": {"schemas": {"Answer": {}}}}, "head", url=url
        )
    finally:
        apis_auth.cache_clear()
    assert (ctx.records_headers, ctx.first_party_headers) == ({}, {})


def test_native_context_uses_public_schema_and_records_proof():
    reads = m.Reads(
        catalogue=CATALOGUE,
        release=get_release_service(),
        api_version=2,
    )
    document = {
        "components": {"schemas": {"Answer": {"properties": {"status": {"type": "string"}}}}}
    }
    ctx = reads.context(document, "head", url="https://app.test")
    assert ctx.api_version == 2
    assert ctx.schema.has("status")
    assert not ctx.schema.has("kind")
    assert ctx.for_case().datasets is not None
    assert ctx.for_case().members is not None
    assert m._runner_for(ctx) is m.run_v2_cases
    assert m._runner_for(m.ScoreContext(schema=ctx.schema)) is m.run_cases


def test_native_guide_proof_rejects_an_incomplete_index():
    async def run(status, body):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(status, json=body))
        ) as client:
            return await m._guide_proof("http://app", expected_release="r", client=client)

    assert asyncio.run(run(200, {"complete": True, "digest": "a" * 64, "release": "r"})) == "a" * 64
    with pytest.raises(m.SetupError, match="guide index"):
        asyncio.run(run(503, {"complete": False}))


def test_native_guide_proof_rejects_an_index_changed_during_the_run():
    async def run():
        transport = httpx.MockTransport(
            lambda _: httpx.Response(
                200, json={"complete": True, "digest": "b" * 64, "release": "r"}
            )
        )
        async with httpx.AsyncClient(transport=transport) as client:
            await m._check_guide_proof("http://app", "a" * 64, expected_release="r", client=client)

    with pytest.raises(m.SetupError, match="changed"):
        asyncio.run(run())


@pytest.mark.parametrize("own_base_release", [True, False])
def test_paired_scoring_binds_each_sides_release(corpus, tmp_path, monkeypatch, own_base_release):
    """Base without a release of its own, as in every v1 run, is scored under head's."""
    head_root = (tmp_path / "head-release").as_uri()
    base_root = (tmp_path / "base-release").as_uri()
    head_manifest = build_view_release(head_root)
    base_manifest = build_view_release(base_root, facet_scaling="1000")
    head_release = ReleaseService(uri=head_root, local_dir=tmp_path / "head-local")
    base_release = ReleaseService(uri=base_root, local_dir=tmp_path / "base-local")
    seen = []
    original = m.score_run

    def record(case, run, ctx):
        seen.append((ctx.side, bound_release_or_none().release_id))
        return original(case, run, ctx)

    monkeypatch.setattr(m, "score_run", record)
    code, head_posts, base_posts = run_driver(
        paired_args(corpus, tmp_path),
        head=steady,
        base=regressing,
        release=head_release,
        base_release=base_release if own_base_release else None,
    )
    assert code == 0
    assert head_posts[REGRESSING] == base_posts[REGRESSING] == 4
    assert {side for side, _ in seen} == {"head", "base"}
    base_id = (base_manifest if own_base_release else head_manifest).release_id
    assert all(
        release == (head_manifest.release_id if side == "head" else base_id)
        for side, release in seen
    )


@pytest.mark.parametrize(("api_version", "held"), [(1, []), (2, ["head", "base"])])
def test_only_a_v2_run_opens_the_base_release_and_holds_both(monkeypatch, api_version, held):
    """A v1 run needs no BASE_GRAPH_RELEASE_URI and leaves the release's rechecks alone."""
    paused = []

    def service(name):
        return SimpleNamespace(recheck_only_on_refresh=lambda: paused.append(name))

    seen = []

    async def record(args, reads):
        seen.append(reads.base_release)
        return 0

    head, base = service("head"), service("base")
    monkeypatch.delenv("BASE_GRAPH_RELEASE_URI", raising=False)
    monkeypatch.setattr(m, "_load_catalogue", lambda: CATALOGUE)
    monkeypatch.setattr(m, "_load_release", lambda: head)
    if api_version == 2:
        monkeypatch.setattr(m, "_load_base_release", lambda *_: base)
    clients = SimpleNamespace(graph=None, sdmx=None, coverage=None)
    monkeypatch.setattr(m, "score_clients", lambda: nullcontext(clients))
    monkeypatch.setattr(m, "_main_async", record)
    argv = ["--head-url=http://head", "--base-url=http://base", "--base-ref=HEAD"]

    assert m.main([*argv, f"--api-version={api_version}"]) == 0
    assert paused == held
    assert seen == [base if api_version == 2 else None]


def test_paired_v2_mode_refuses_a_missing_base_release(corpus, tmp_path):
    args = m._parser().parse_args(paired_args(corpus, tmp_path))
    reads = m.Reads(catalogue=CATALOGUE, release=get_release_service(), api_version=2)

    async def go():
        async with httpx.AsyncClient() as client:
            with pytest.raises(m.SetupError, match=r"base.*release"):
                await m.run(args, reads=reads, client=client)

    asyncio.run(go())


def test_guide_proof_requires_the_expected_release():
    async def read(body):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
        ) as client:
            return await m._guide_proof(
                "http://app", expected_release="head-release", client=client
            )

    valid = {"complete": True, "digest": "a" * 64, "release": "head-release"}
    assert asyncio.run(read(valid)) == "a" * 64
    for release in (None, "base-release"):
        with pytest.raises(m.SetupError, match="release"):
            asyncio.run(read({**valid, "release": release}))


def test_base_release_requires_an_explicit_valid_uri(tmp_path, monkeypatch):
    root = (tmp_path / "release").as_uri()
    build_view_release(root)
    head = ReleaseService(uri=root, local_dir=tmp_path / "head")
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)
    monkeypatch.setenv("BASE_GRAPH_RELEASE_URI", root)
    assert m._load_base_release(head, tmp_path / "same") is head
    monkeypatch.delenv("BASE_GRAPH_RELEASE_URI")
    with pytest.raises(m.SetupError, match="BASE_GRAPH_RELEASE_URI"):
        m._load_base_release(head, tmp_path / "missing")
    monkeypatch.setenv("BASE_GRAPH_RELEASE_URI", (tmp_path / "absent").as_uri())
    with pytest.raises(m.SetupError, match="base graph release"):
        m._load_base_release(head, tmp_path / "unreadable")


def test_native_samples_require_the_bound_release(tmp_path):
    root = (tmp_path / "release").as_uri()
    manifest = build_view_release(root)
    release = ReleaseService(uri=root, local_dir=tmp_path / "local")
    with m.bound_served_release(release):
        m._check_sample_release(SimpleNamespace(status=200, body={"release": manifest.release_id}))
        m._check_sample_release(SimpleNamespace(status=422, body={"code": "request_invalid"}))
        for value in (None, "other-release"):
            with pytest.raises(m.SetupError, match="release"):
                m._check_sample_release(SimpleNamespace(status=200, body={"release": value}))


@pytest.mark.parametrize(
    ("api_version", "outcome"),
    [(1, Outcome.UNVERIFIABLE_AT_BASE), (2, Outcome.UNVERIFIABLE_BOTH)],
)
def test_a_check_neither_side_verifies_blocks_a_v1_run_alone(api_version, outcome):
    case = next(c for c in load_cases() if c.id == "dq-crs-015")
    state = m.CaseState(case=case, file="crs", new_case=False, api_version=api_version)
    state.rounds["head"] = [_score(measure=Verdict.UNVERIFIABLE)] * 3
    state.rounds["base"] = [_score(measure=Verdict.UNVERIFIABLE)] * 3

    state.judge()

    assert state.judgements["measure"].outcome == outcome
    assert state.judgements["measure"].blocks is (api_version == 1)


@pytest.mark.parametrize("api_version", [1, 2])
def test_only_a_v2_report_names_its_version(corpus, tmp_path, monkeypatch, api_version):
    """A v1 report keeps its headings, which name a version where the report states one."""

    async def run_paired(*_args, **_kwargs):
        return []

    monkeypatch.setattr(m, "run_paired", run_paired)
    args = m._parser().parse_args(paired_args(corpus, tmp_path))
    release = get_release_service()
    reads = m.Reads(
        catalogue=CATALOGUE, release=release, base_release=release, api_version=api_version
    )

    async def go():
        async with httpx.AsyncClient() as client:
            await m.run(args, reads=reads, client=client)

    asyncio.run(go())
    report = json.loads(args.report.read_text())
    assert report.get("api_version") == (2 if api_version == 2 else None)


def test_new_only_native_corpus_still_proves_the_base_release(monkeypatch):
    case = next(c for c in load_cases() if c.id == "dq-crs-015")
    release = get_release_service()
    release_id = release.snapshot().release_id
    reads = m.Reads(
        catalogue=CATALOGUE,
        release=release,
        base_release=release,
        api_version=2,
    )
    requests = []

    async def schema(*args, **kwargs):
        return {}

    async def run_head(*args, **kwargs):
        return {}

    monkeypatch.setattr(m, "fetch_schema", schema)
    monkeypatch.setattr(m, "_run_head", run_head)
    monkeypatch.setattr(m.Reads, "context", lambda *args, **kwargs: None)

    def reply(request):
        requests.append(request.url.host)
        return httpx.Response(
            200, json={"complete": True, "digest": "a" * 64, "release": release_id}
        )

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            with m.bound_served_release(release):
                return await m.run_paired(
                    {"crs": [case]},
                    None,
                    head_url="http://head",
                    base_url="http://base",
                    samples=1,
                    concurrency=1,
                    client=client,
                    reads=reads,
                )

    (state,) = asyncio.run(go())
    assert (state.new_case, state.api_version) == (True, 2)
    assert requests == ["head", "base", "head", "base"]
