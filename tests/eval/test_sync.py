"""`search.eval.sync` against an in-memory Langfuse: the dataset mirror and the nightly."""

from __future__ import annotations

import asyncio
import functools
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from dfo_evals.langfuse_sink import DatasetItemRef, PushIncompleteError, PushTimeoutError
from dfo_evals.records import FaultClass, read_run
from dfo_evals.report import input_digest
from langfuse.api import DatasetStatus, NotFoundError
from langfuse.api.core.api_error import ApiError
from pydantic_evals.reporting import EvaluationReport

import dfo_data_tools.release.serving.service as release_service
import search.eval.sync as m
from dfo_apis.search.runtime.errors import GraphReadFailure
from dfo_apis.v2.limits.ledger import tier_limits
from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, current_release
from dfo_data_tools.platform.runtime.singleton import RefCountedSingleton
from dfo_data_tools.platform.web.app import COMMIT_HEADER
from search.eval.cases import load_case_files
from search.eval.checks import CHECKS, Result, ScoreContext, Verdict, WireSchema
from search.eval.corpus_dataset import SUITE, case_inputs
from search.eval.run_record import record_manifest, run_record
from search.eval.runner import CaseRun, Sample
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import fake_catalogue_service
from tests.eval.native_stub import OPENAPI, ethiopia, read_dataset, read_members
from tests.service_accounts import service_headers

ETHIOPIA = """
- id: eth
  query: health ODA to Ethiopia
  why: Ethiopia is the recipient.
  expect:
    definite:
      entities: [{dcid: country/ETH, role: destination}]
"""

KENYA = """
- id: ken
  query: health ODA to Kenya
  why: Kenya is the recipient.
  expect:
    definite:
      entities: [{dcid: country/KEN, role: destination}]
- id: ken-known
  query: health aid to Kenya
  why: Kenya is the recipient.
  known_failure: {issue: 1, checks: [entities]}
  expect:
    definite:
      entities: [{dcid: country/KEN, role: destination}]
- id: ken-holdout
  query: aid to Kenya
  slice: holdout
  why: Kenya is the recipient.
  expect:
    definite:
      entities: [{dcid: country/KEN, role: destination}]
"""


RESUBMIT = """
- id: resubmit
  query: "dataset_resubmit: aid to Kenya"
  door: dataset_resubmit
  why: A resubmitted identity builds its request from the bound release's code index.
  resubmit:
    variable_text: aid
    shape: {kind: statvar_schema, population_type: FinancialFlow, measured_property: amount, stat_type: measuredValue, measurement_qualifier: Nominal}
    slots: []
    entity_dcids: [country/KEN]
  expect:
    definite:
      entities: [{dcid: country/KEN, role: destination}]
"""

PROJECT_ID = "project-1"


class FakeLangfuse:
    """Datasets and items in memory, with the SDK calls `sync` makes."""

    def __init__(self) -> None:
        self.datasets: dict[str, dict[str, Any]] = {}
        self.items: dict[str, dict[str, SimpleNamespace]] = {}
        self.writes: list[str] = []
        self.api = SimpleNamespace(datasets=SimpleNamespace(list=self._list))

    def create_dataset(self, *, name: str, description: str, metadata: dict) -> None:
        self.datasets[name] = {"name": name, "metadata": metadata}
        self.items.setdefault(name, {})

    def create_dataset_item(self, *, dataset_name: str, id: str, status, **fields) -> None:
        self.writes.append(id)
        item = self.items[dataset_name].setdefault(id, SimpleNamespace(id=id))
        item.status = status
        for key, value in fields.items():
            setattr(item, key, value)

    def flush(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def get_dataset(self, name: str) -> SimpleNamespace:
        if name not in self.items:
            raise NotFoundError(body=name)
        # Langfuse's get_dataset lists active items only.
        active = [i for i in self.items[name].values() if i.status == DatasetStatus.ACTIVE]
        return SimpleNamespace(id=f"id-{name}", items=active)

    def _list(self, *, page: int, limit: int) -> SimpleNamespace:
        rows = [SimpleNamespace(**d) for d in self.datasets.values()]
        pages = [rows[i : i + 1] for i in range(len(rows))] or [[]]
        return SimpleNamespace(data=pages[page - 1], meta=SimpleNamespace(total_pages=len(pages)))


@pytest.fixture(autouse=True)
def _project_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sync and the nightly read the Langfuse project id before they connect."""
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", PROJECT_ID)


def _write(corpus: Path, files: dict[str, str]) -> dict:
    corpus.mkdir(exist_ok=True)
    for path in corpus.glob("*.yaml"):
        path.unlink()
    for stem, text in files.items():
        (corpus / f"{stem}.yaml").write_text(text)
    return load_case_files(corpus)


def _active(fake: FakeLangfuse, name: str) -> set[str]:
    return {i.id for i in fake.items[name].values() if i.status == DatasetStatus.ACTIVE}


def test_sync_keeps_one_dataset_per_file_and_archives_what_is_gone(tmp_path):
    corpus = tmp_path / "corpus"
    fake = FakeLangfuse()
    by_file = _write(corpus, {"eth": ETHIOPIA, "ken": KENYA})

    m.sync(by_file, langfuse=fake)

    assert _active(fake, "search-eth") == {"search-eth:search-case-eth"}
    item = fake.items["search-eth"]["search-eth:search-case-eth"]
    assert item.input == case_inputs(by_file["eth"][0]).model_dump(mode="json")
    assert item.input["case_id"] == "eth"
    assert item.expected_output == {
        "definite": {"entities": [{"dcid": "country/ETH", "role": "destination"}]}
    }
    assert item.metadata["id"] == "eth"
    assert len(_active(fake, "search-ken")) == 3

    # A dropped case and a deleted file are archived; a dataset sync did not create is left.
    fake.create_dataset(name="search-goldens-v1", description="", metadata={})
    fake.create_dataset_item(dataset_name="search-goldens-v1", id="old", status="ACTIVE")
    archived = m.sync(
        _write(corpus, {"ken": KENYA.split("- id: ken-known")[0]}), langfuse=fake
    ).archived

    assert archived == {
        "search-ken": ["search-ken:search-case-ken-known", "search-ken:search-case-ken-holdout"],
        "search-eth": ["search-eth:search-case-eth"],
    }
    assert _active(fake, "search-ken") == {"search-ken:search-case-ken"}
    assert _active(fake, "search-eth") == set()
    assert _active(fake, "search-goldens-v1") == {"old"}


def test_a_sync_writes_only_the_items_that_changed(tmp_path):
    fake = FakeLangfuse()
    corpus = tmp_path / "corpus"
    first = m.sync(_write(corpus, {"ken": KENYA}), langfuse=fake)
    fake.writes.clear()

    again = m.sync(_write(corpus, {"ken": KENYA}), langfuse=fake)
    unchanged_writes = list(fake.writes)
    edited = m.sync(
        _write(corpus, {"ken": KENYA.replace("query: aid to Kenya", "query: all aid to Kenya")}),
        langfuse=fake,
    )

    assert len(first.written["search-ken"]) == 3
    assert again.written == {"search-ken": []}
    assert unchanged_writes == []
    assert edited.written == {"search-ken": ["search-ken:search-case-ken-holdout"]}


def test_a_restored_case_file_brings_its_archived_item_back(tmp_path):
    """Langfuse returns active items only, so an archived item reads as missing and the
    next sync writes it again as active."""
    fake = FakeLangfuse()
    corpus = tmp_path / "corpus"
    item = "search-eth:search-case-eth"

    m.sync(_write(corpus, {"eth": ETHIOPIA, "ken": KENYA}), langfuse=fake)
    m.sync(_write(corpus, {"ken": KENYA}), langfuse=fake)
    archived = _active(fake, "search-eth")
    restored = m.sync(_write(corpus, {"eth": ETHIOPIA, "ken": KENYA}), langfuse=fake)

    assert archived == set()
    assert restored.written["search-eth"] == [item]
    assert _active(fake, "search-eth") == {item}


def test_a_sync_without_a_project_id_exits_2(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write(corpus, {"eth": ETHIOPIA})
    monkeypatch.delenv("LANGFUSE_PROJECT_ID")

    assert m.main([f"--corpus-dir={corpus}"]) == 2


class AllExist:
    def exists_batch(self, dcids: list[str]) -> set[str]:
        return set(dcids)


def score_context(graph) -> ScoreContext:
    return ScoreContext(
        schema=WireSchema.from_openapi(OPENAPI),
        graph=graph,
        datasets=read_dataset,
        members=read_members,
    )


@pytest.fixture
def ctx() -> ScoreContext:
    return score_context(AllExist())


_FIRST_PARTY_RATE = tier_limits()["first-party"]["answer"]["minute"]


def _answered(body, *, rate_limit: int | None = _FIRST_PARTY_RATE) -> Sample:
    """An answer the app counted at `rate_limit` a minute."""
    return Sample(body, 200, False, False, 1, 0.1, rate_limit=rate_limit)


async def _ethiopia_run_cases(cases, **_):
    """The app answers Ethiopia to everything."""
    (case,) = cases
    sample = _answered(ethiopia(current_release().release_id))
    return {case.id: CaseRun(case.id, {}, (sample,), sample, 1, None)}


async def _down_run_cases(cases, **_):
    (case,) = cases
    return {case.id: CaseRun(case.id, {}, (), None, 0, "HTTP 503")}


def _record(run: m.NightlyRun):
    started = datetime(2026, 11, 25, 4, 17, tzinfo=UTC)
    manifest = record_manifest(
        run_id="nightly-test",
        started_at=started,
        finished_at=started,
        revision="abc",
        environment={"url": "https://app", "samples": "1"},
        dataset_digest=run.dataset_digest,
    )
    return run_record(run.report, manifest=manifest)


def test_nightly_lists_only_unmarked_failures_of_eligible_cases(tmp_path, monkeypatch, ctx):
    """The app answers Ethiopia to everything, so `ken` fails `entities` unmarked."""
    by_file = _write(tmp_path / "corpus", {"eth": ETHIOPIA, "ken": KENYA})
    posted: list[str] = []

    async def run_cases(cases, *, gate, **kwargs):
        assert gate is not None, "every case shares one bound on posts"
        posted.append(cases[0].id)
        return await _ethiopia_run_cases(cases, **kwargs)

    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="https://app", ctx=ctx)

    assert sorted(posted) == ["eth", "ken", "ken-known"]
    assert [s.case.id for s in run.states] == ["eth", "ken", "ken-known"]
    markdown = m.nightly_markdown(run.states, experiment="exp", record=None)
    assert "`ken` (ken) `entities`" in markdown
    assert "`ken` (ken) `answer`: entities" in markdown
    assert "ken-known" not in markdown
    assert "`eth`" not in markdown
    assert "Langfuse experiment: `exp`" in markdown
    assert m.nightly_exit_code(run.states) == 1
    assert run.outputs[("ken", 1)] == ethiopia(current_release().release_id)


def test_the_record_holds_one_trial_per_eligible_case(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"eth": ETHIOPIA, "ken": KENYA})
    monkeypatch.setattr(m, "run_cases", _ethiopia_run_cases)

    record = _record(m.nightly(by_file, url="https://app", ctx=ctx))

    assert record.manifest.suite == SUITE
    assert record.manifest.headline_check == "answer"
    by_case = {r.case_id: r for r in record.results}
    assert sorted(by_case) == ["eth", "ken", "ken-known"]
    assert all(r.trial == 1 for r in record.results)
    assert by_case["ken"].tags == ("corpus/ken.yaml", "answerability:answer")
    assert by_case["eth"].tags == ("corpus/eth.yaml", "answerability:answer")
    checks = {c.name: c.verdict for c in by_case["ken"].checks}
    assert checks["entities"] == "fail" and checks["answer"] == "fail"
    assert by_case["eth"].fault is None


def test_a_synced_item_holds_the_input_its_trial_ran_on(tmp_path, monkeypatch, ctx):
    """The sink pushes a trial only onto an item whose input digests as the trial's."""
    by_file = _write(tmp_path / "corpus", {"eth": ETHIOPIA, "ken": KENYA})
    fake = FakeLangfuse()
    m.sync(by_file, langfuse=fake)
    monkeypatch.setattr(m, "run_cases", _ethiopia_run_cases)

    record = _record(m.nightly(by_file, url="https://app", ctx=ctx))

    for result in record.results:
        stem = "eth" if result.case_id == "eth" else "ken"
        item = fake.items[f"search-{stem}"][f"search-{stem}:search-case-{result.case_id}"]
        assert input_digest(item.input) == result.input_digest


def test_nightly_reports_a_post_lost_to_infrastructure(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"eth": ETHIOPIA})
    monkeypatch.setattr(m, "run_cases", _down_run_cases)

    run = m.nightly(by_file, url="https://app", ctx=ctx)

    assert m.nightly_exit_code(run.states) == 3
    assert "HTTP 503" in m.nightly_markdown(run.states, experiment=None, record=None)
    assert run.outputs == {("eth", 1): {"task_error": "HTTP 503"}}
    (result,) = _record(run).results
    assert result.fault == FaultClass.INFRA


@pytest.mark.parametrize(
    ("check", "result", "code"),
    [
        ("measure", Result(Verdict.UNVERIFIABLE, "why"), 0),
        ("structural", Result(Verdict.UNVERIFIABLE, "why"), 1),
        ("measure", Result(Verdict.FAIL, "why"), 1),
        ("measure", Result(Verdict.UNVERIFIABLE, "why", infra=True), 3),
    ],
    ids=["unverifiable", "structural", "failure", "failed-read"],
)
def test_the_nightly_passes_a_check_it_cannot_verify(tmp_path, check, result, code):
    ((case,),) = _write(tmp_path / "corpus", {"eth": ETHIOPIA}).values()
    sample = Sample({}, 200, False, False, 1, 0.1)
    state = m.NightlyCase(
        case,
        "eth",
        run=CaseRun(case.id, {}, (sample,), sample, 1, None),
        results=dict.fromkeys([*CHECKS, "answer"], Result(Verdict.PASS)) | {check: result},
    )

    markdown = m.nightly_markdown([state], experiment=None, record=None)

    assert m.nightly_exit_code([state]) == code
    listed = f"### Unverifiable checks\n\n- `eth` (eth) `{check}`: why" in markdown
    assert listed is (code == 0)
    assert ("1 checks unverifiable" in markdown) is (code == 0)


SLOW = """
- id: slow
  query: health ODA to Ethiopia
  why: Ethiopia is the recipient.
  known_failure: {issue: 1, checks: [task_outcome]}
  expect:
    definite:
      entities: [{dcid: country/ETH, role: destination}]
"""


class DownGraph:
    def exists_batch(self, dcids: list[str]) -> set[str]:
        raise GraphReadFailure("graph down")


@pytest.mark.parametrize(
    ("run", "graph", "code"),
    [
        (CaseRun("slow", {}, (), None, 0, "HTTP 503"), AllExist(), 0),
        (None, DownGraph(), 3),
    ],
    ids=["failed run", "failed graph read"],
)
def test_a_known_task_failure_excuses_only_a_failed_run(tmp_path, monkeypatch, run, graph, code):
    by_file = _write(tmp_path / "corpus", {"slow": SLOW})

    async def run_cases(cases, **_):
        (case,) = cases
        if run is not None:
            return {case.id: run}
        sample = _answered(ethiopia(current_release().release_id))
        return {case.id: CaseRun(case.id, {}, (sample,), sample, 1, None)}

    monkeypatch.setattr(m, "run_cases", run_cases)

    nightly_run = m.nightly(by_file, url="https://app", ctx=score_context(graph))

    assert m.nightly_exit_code(nightly_run.states) == code
    # Either way the sample measures the environment, so the record marks it infra.
    (result,) = _record(nightly_run).results
    assert result.fault == FaultClass.INFRA


@pytest.fixture
def fresh_release_service(monkeypatch) -> None:
    """A release service singleton of the test's own, so `main` opens the release
    `GRAPH_RELEASE_URI` names rather than reading the session's service."""
    monkeypatch.setattr(
        release_service,
        "singleton",
        RefCountedSingleton(build=release_service.build, label="graph release service"),
    )


def _set_release_uri(monkeypatch, tmp_path: Path, uri: str) -> None:
    """``session`` keeps the session release's URI, ``unset`` drops it and ``empty`` names a
    root with no release published."""
    if uri == "unset":
        monkeypatch.delenv(URI_ENV_VAR)
    elif uri == "empty":
        monkeypatch.setenv(URI_ENV_VAR, (tmp_path / "no-release").as_uri())


def _no_release_service():
    raise AssertionError("the release opened")


@pytest.mark.unbound_release
@pytest.mark.parametrize("corpus_text", [RESUBMIT, ETHIOPIA], ids=["resubmit", "raw_text"])
def test_a_plain_sync_opens_no_release(tmp_path, monkeypatch, corpus_text):
    """An item's input is the authored request, which reads no release, so a sync runs
    with no ``GRAPH_RELEASE_URI``."""
    corpus = tmp_path / "corpus"
    by_file = _write(corpus, {"main": corpus_text})
    fake = FakeLangfuse()
    monkeypatch.setattr(m, "_connect", lambda project_id: fake)
    monkeypatch.delenv(URI_ENV_VAR)
    monkeypatch.setattr(m, "get_release_service", _no_release_service)

    assert m.main([f"--corpus-dir={corpus}"]) == 0
    (case,) = by_file["main"]
    item = fake.items["search-main"][f"search-main:search-case-{case.id}"]
    assert item.input == case_inputs(case).model_dump(mode="json")


def _no_langfuse():
    raise RuntimeError("Langfuse credentials missing")


@pytest.mark.parametrize(
    ("corpus_text", "client"),
    [(ETHIOPIA, _no_langfuse), ("- not: a case\n", FakeLangfuse)],
    ids=["missing credentials", "corpus does not load"],
)
def test_a_crash_exits_2(tmp_path, monkeypatch, corpus_text, client):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "eth.yaml").write_text(corpus_text)
    monkeypatch.setattr(m, "_connect", lambda project_id: client())

    assert m.main([f"--corpus-dir={corpus}"]) == 2


def _schema_response(
    status: int, url: str, headers: dict[str, str] | None = None
) -> httpx.Response:
    return httpx.Response(status, json={}, headers=headers, request=httpx.Request("GET", url))


def _app_reply(url: str, *, release: str, headers: dict[str, str] | None = None) -> httpx.Response:
    """What the app answers the nightly's two reads before it posts: its OpenAPI document and
    the graph release it serves."""
    body = {"release": release} if url.endswith("/v2") else OPENAPI
    return httpx.Response(200, json=body, headers=headers, request=httpx.Request("GET", url))


def _refused(url: str, **_: object) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=httpx.Request("GET", url))


@pytest.mark.parametrize(
    ("headers", "revision"),
    [({COMMIT_HEADER: "abc123"}, "abc123"), ({}, "unknown"), ({COMMIT_HEADER: "a,b"}, "unknown")],
    ids=["named", "absent", "comma"],
)
def test_the_schema_read_names_the_apps_commit(monkeypatch, headers, revision):
    paths = []

    def get(url, **_):
        paths.append(url)
        return _schema_response(200, url, headers)

    monkeypatch.setattr(m.httpx, "get", get)

    assert m._schema("https://app") == ({}, revision)
    assert paths == ["https://app/v2/openapi.json"]


@pytest.mark.parametrize(
    "get",
    [_refused, lambda url, **_: _schema_response(503, url)],
    ids=["connection refused", "503"],
)
def test_a_schema_that_does_not_load_exits_3(tmp_path, monkeypatch, get):
    """The schema loads before the release opens, so an app outage exits 3 whatever the
    release does."""
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": RESUBMIT})
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setattr(m, "_connect", lambda project_id: FakeLangfuse())
    monkeypatch.setattr(m.httpx, "get", get)
    monkeypatch.setattr(m, "get_release_service", _no_release_service)

    assert m.main([f"--corpus-dir={corpus}", "--nightly=https://app"]) == 3


@contextmanager
def _fake_score_clients():
    yield SimpleNamespace(graph=AllExist(), sdmx=None, coverage=None)


def _empty_run() -> m.NightlyRun:
    return m.NightlyRun(
        states=[], report=EvaluationReport(name=SUITE, cases=[]), dataset_digest="d", outputs={}
    )


@pytest.mark.unbound_release
@pytest.mark.parametrize(("uri", "code"), [("session", 0), ("unset", 2), ("empty", 3)])
def test_the_nightly_runs_under_the_release_main_opened(
    tmp_path, monkeypatch, fresh_release_service, uri, code
):
    """`_run_nightly` binds the release `main` opened from `GRAPH_RELEASE_URI` around the
    run, where a `dataset_resubmit` request reads it. A release that does not open exits 3,
    an unset URI 2."""
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": ETHIOPIA})
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setattr(m, "_connect", lambda project_id: FakeLangfuse())
    monkeypatch.setattr(m, "push_run", lambda **_: "exp")

    def served(url: str, **_: object) -> httpx.Response:
        # The release is open once the nightly asks the app which one it serves.
        release = release_service.get_release_service().snapshot() if url.endswith("/v2") else None
        return _app_reply(url, release=release.release_id if release else "")

    monkeypatch.setattr(m.httpx, "get", served)
    monkeypatch.setattr(
        "dfo_data_tools.indexes.origin_catalogue.serving.service.get_catalogue_service",
        fake_catalogue_service,
    )
    monkeypatch.setattr("search.eval.live_clients.score_clients", _fake_score_clients)
    _set_release_uri(monkeypatch, tmp_path, uri)
    bound = []

    def spy_nightly(by_file, **_):
        bound.append(current_release())
        return _empty_run()

    monkeypatch.setattr(m, "nightly", spy_nightly)

    assert m.main([f"--corpus-dir={corpus}", "--nightly=https://app"]) == code
    if code == 0:
        assert [release.service for release in bound] == [release_service.get_release_service()]


class BuggyGraph:
    def exists_batch(self, dcids: list[str]) -> set[str]:
        raise ValueError("a bug in the check")


async def _raising_run_cases(cases, **_):
    raise RuntimeError("a bug in the task")


def _stub_nightly(monkeypatch, *, run_cases, graph, push_run) -> FakeLangfuse:
    """Stub everything the nightly reads beyond the corpus: the app's schema and commit
    (``abc``), the posts, the live clients, and both Langfuse clients, one fake."""
    fake = FakeLangfuse()
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setattr(m, "_connect", lambda project_id: fake)
    monkeypatch.setattr(m, "run_cases", run_cases)
    monkeypatch.setattr(m, "push_run", push_run)
    release = current_release().release_id
    monkeypatch.setattr(
        m.httpx,
        "get",
        lambda url, **_: _app_reply(url, release=release, headers={COMMIT_HEADER: "abc"}),
    )
    monkeypatch.setattr(
        m,
        "_run_nightly",
        lambda by_file, url, schema, release, **_: m.nightly(
            by_file, url=url, ctx=score_context(graph)
        ),
    )
    return fake


@pytest.mark.parametrize(
    ("corpus_text", "run_cases", "graph"),
    [(ETHIOPIA, _ethiopia_run_cases, BuggyGraph()), (SLOW, _raising_run_cases, AllExist())],
    ids=["raising check", "raising task on a known task failure"],
)
def test_a_task_or_check_that_raises_exits_2(
    tmp_path, monkeypatch, capsys, corpus_text, run_cases, graph
):
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": corpus_text})
    _stub_nightly(monkeypatch, run_cases=run_cases, graph=graph, push_run=lambda **_: "exp")

    assert m.main([f"--corpus-dir={corpus}", "--nightly=https://app"]) == 2
    err = capsys.readouterr().err
    # The first crash stops the run and is raised with its own traceback, once.
    assert err.count("Traceback (most recent call last)") == 1
    assert "a bug in the" in err.rstrip().splitlines()[-1]


def test_main_writes_the_record_and_pushes_it_onto_the_synced_items(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write(corpus, {"eth": ETHIOPIA, "ken": KENYA})
    pushed: dict[str, Any] = {}

    def push_run(*, client, run, item_of, outputs, **_):
        refs = {r.case_id: item_of(r.case_id) for r in run.results}
        for result in run.results:
            item = client.items[refs[result.case_id].dataset][refs[result.case_id].item_id]
            assert input_digest(item.input) == result.input_digest
        pushed.update(run=run, outputs=outputs, refs=refs)
        return "apis-search/r1 abc 0123"

    _stub_nightly(monkeypatch, run_cases=_ethiopia_run_cases, graph=AllExist(), push_run=push_run)
    records, summary = tmp_path / "records", tmp_path / "nightly.md"

    code = m.main(
        [
            f"--corpus-dir={corpus}",
            "--nightly=https://app",
            f"--records={records}",
            "--run-id=r1",
            f"--summary={summary}",
        ]
    )

    assert code == 1
    record = read_run(records / SUITE / "r1")
    assert record == pushed["run"]
    assert record.manifest.revision == "abc"
    assert record.manifest.environment == {
        "url": "https://app",
        "samples": "1",
        "tier": "full",
        "usage_posts": "3",
    }
    assert pushed["refs"] == {
        "eth": DatasetItemRef(dataset="search-eth", item_id="search-eth:search-case-eth"),
        "ken": DatasetItemRef(dataset="search-ken", item_id="search-ken:search-case-ken"),
        "ken-known": DatasetItemRef(
            dataset="search-ken", item_id="search-ken:search-case-ken-known"
        ),
    }
    assert set(pushed["outputs"]) == {("eth", 1), ("ken", 1), ("ken-known", 1)}
    markdown = summary.read_text()
    assert "Langfuse experiment: `apis-search/r1 abc 0123`" in markdown
    assert "Run record: `apis-search/r1/`" in markdown
    assert "the next step uploads it to the eval runs bucket, its only kept copy" in markdown
    assert "artifact" not in markdown


def test_a_core_run_scores_the_core_cases_and_syncs_every_case(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write(corpus, {"eth": ETHIOPIA.replace("  why:", "  tier: core\n  why:", 1), "ken": KENYA})
    pushed: dict[str, Any] = {}

    def push_run(*, run, outputs, **_):
        pushed.update(run=run, outputs=outputs)
        return "exp"

    fake = _stub_nightly(
        monkeypatch, run_cases=_ethiopia_run_cases, graph=AllExist(), push_run=push_run
    )
    records = tmp_path / "records"

    code = m.main(
        [
            f"--corpus-dir={corpus}",
            "--nightly=https://app",
            f"--records={records}",
            "--tier=core",
        ]
    )

    assert code == 0
    (path,) = (records / SUITE).iterdir()
    assert path.name.startswith("nightly-core-")
    record = read_run(path)
    assert [result.case_id for result in record.results] == ["eth"]
    assert record.manifest.environment["tier"] == "core"
    assert set(pushed["outputs"]) == {("eth", 1)}
    # The sync archives an item whose case it is not given, so it still takes every case.
    kenya = load_case_files(corpus)["ken"]
    assert _active(fake, "search-ken") == {f"search-ken:search-case-{c.id}" for c in kenya}


@pytest.mark.parametrize("option", ["--tier=core", "--test-accounts"])
def test_a_nightly_option_without_the_nightly_is_a_usage_error(tmp_path, capsys, option):
    with pytest.raises(SystemExit):
        m.main([f"--corpus-dir={tmp_path}", option])

    assert option.partition("=")[0] in capsys.readouterr().err.splitlines()[-1]


def test_the_nightly_counts_every_post_of_a_sample_that_answered(tmp_path):
    corpus = tmp_path / "corpus"
    _write(corpus, {"eth": ETHIOPIA, "ken": KENYA})
    cases = [case for cases in load_case_files(corpus).values() for case in cases]
    first, second, lost = (Sample({}, 200, False, False, attempts, 0.1) for attempts in (1, 2, 1))
    # The other cases' tasks raised, so they have no run.
    states = [m.NightlyCase(case, "f") for case in cases]
    states[0].run = CaseRun("a", {}, (first, second), first, 1, None)
    states[1].run = CaseRun("b", {}, (lost,), None, 0, None)

    assert m.run_posts(states) == 4
    assert "retries included, of the samples that answered: 4" in (
        m.nightly_markdown(states, experiment="exp", record=None)
    )


def test_a_nightly_without_a_project_id_exits_2_before_any_case_runs(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write(corpus, {"eth": ETHIOPIA})
    posted = []

    async def run_cases(cases, **kwargs):
        posted.append(cases[0].id)
        return await _ethiopia_run_cases(cases, **kwargs)

    _stub_nightly(monkeypatch, run_cases=run_cases, graph=AllExist(), push_run=lambda **_: "exp")
    monkeypatch.delenv("LANGFUSE_PROJECT_ID")

    assert m.main([f"--corpus-dir={corpus}", "--nightly=https://app"]) == 2
    assert posted == []


def _api_error(message: str) -> Exception:
    return ApiError(status_code=503, body=message)


def _transport_error(message: str) -> Exception:
    return httpx.ConnectError(message, request=httpx.Request("GET", "http://langfuse"))


@pytest.mark.parametrize(
    "error",
    [PushIncompleteError, PushTimeoutError, _api_error, _transport_error],
    ids=["incomplete", "timeout", "api error", "transport error"],
)
@pytest.mark.parametrize(
    ("corpus_text", "code"), [(ETHIOPIA, 3), (KENYA, 1)], ids=["checks pass", "checks fail"]
)
def test_a_push_langfuse_did_not_show_is_infrastructure(
    tmp_path, monkeypatch, error, corpus_text, code
):
    """An unmarked failure outranks the lost push, which otherwise exits 3."""
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": corpus_text})
    records, summary = tmp_path / "records", tmp_path / "nightly.md"

    def push_run(**_):
        raise error("3 cases never appeared")

    _stub_nightly(monkeypatch, run_cases=_ethiopia_run_cases, graph=AllExist(), push_run=push_run)

    argv = [
        f"--corpus-dir={corpus}",
        "--nightly=https://app",
        f"--records={records}",
    ]
    assert m.main([*argv, f"--summary={summary}"]) == code
    assert "the push did not complete" in summary.read_text()
    (written,) = (records / SUITE).iterdir()
    assert written.name.startswith("nightly-")


def test_another_push_error_exits_2_after_writing_the_summary(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": KENYA})
    summary = tmp_path / "nightly.md"

    def push_run(**_):
        raise ValueError("revision holds a comma")

    _stub_nightly(monkeypatch, run_cases=_ethiopia_run_cases, graph=AllExist(), push_run=push_run)

    assert (
        m.main(
            [
                f"--corpus-dir={corpus}",
                "--nightly=https://app",
                f"--summary={summary}",
            ]
        )
        == 2
    )
    text = summary.read_text()
    assert "ValueError: revision holds a comma" in text
    assert "`ken` (main) `entities`" in text


@pytest.mark.parametrize(
    ("env", "base_url"),
    [
        ({"LANGFUSE_BASE_URL": "https://a", "LANGFUSE_HOST": "https://b"}, "https://a"),
        ({"LANGFUSE_HOST": "https://b"}, "https://b"),
        ({}, "https://cloud.langfuse.com"),
    ],
    ids=["base url", "host", "default"],
)
def test_the_client_reads_the_base_url_then_the_host(monkeypatch, env, base_url):
    for name in ("LANGFUSE_BASE_URL", "LANGFUSE_HOST"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    seen = {}
    monkeypatch.setattr(m, "connect", lambda **kwargs: seen.update(kwargs))

    m._connect(PROJECT_ID)

    assert seen["base_url"] == base_url


def test_a_run_id_a_directory_cannot_take_stops_the_nightly_before_it_starts(tmp_path):
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": ETHIOPIA})

    with pytest.raises(SystemExit) as raised:
        m.main(
            [
                f"--corpus-dir={corpus}",
                "--nightly=https://app",
                "--run-id=night 1",
            ]
        )

    assert raised.value.code == 2


def _unreachable(**_):
    raise httpx.ConnectError("no route", request=httpx.Request("GET", "http://langfuse"))


def _down(**_):
    raise ApiError(status_code=503, body="unavailable")


def _refused(**_):
    raise ApiError(status_code=401, body="invalid keys")


@pytest.mark.parametrize(
    ("connect", "corpus_text", "code"),
    [(_unreachable, ETHIOPIA, 3), (_down, ETHIOPIA, 3), (_down, KENYA, 1)],
    ids=["network", "5xx", "5xx with an unmarked failure"],
)
def test_a_langfuse_down_at_the_start_still_runs_and_records_the_nightly(
    tmp_path, monkeypatch, connect, corpus_text, code
):
    """The record outlives Langfuse, so an outage skips only the sync and the push."""
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": corpus_text})
    records, summary = tmp_path / "records", tmp_path / "nightly.md"
    real_connect = m._connect
    fake = _stub_nightly(
        monkeypatch,
        run_cases=_ethiopia_run_cases,
        graph=AllExist(),
        push_run=lambda **_: pytest.fail("pushed with no client"),
    )
    monkeypatch.setattr(m, "_connect", real_connect)
    monkeypatch.setattr(m, "connect", connect)

    argv = [
        f"--corpus-dir={corpus}",
        "--nightly=https://app",
        f"--records={records}",
    ]
    assert m.main([*argv, f"--summary={summary}"]) == code
    assert "Langfuse did not answer at the start" in summary.read_text()
    (written,) = (records / SUITE).iterdir()
    assert written.name.startswith("nightly-")
    assert fake.items == {}


@pytest.mark.parametrize(
    ("status", "code"), [(503, 3), (429, 3), (404, 2)], ids=["503", "429", "404"]
)
def test_a_langfuse_failure_during_the_sync_still_records_the_nightly(
    tmp_path, monkeypatch, status, code
):
    """A sync Langfuse fails part-way is infrastructure, like a failed start. A request
    fault in the sync is a crash, raised once the record and summary are written."""
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": ETHIOPIA})
    records, summary = tmp_path / "records", tmp_path / "nightly.md"
    fake = _stub_nightly(
        monkeypatch,
        run_cases=_ethiopia_run_cases,
        graph=AllExist(),
        push_run=lambda **_: pytest.fail("pushed after a failed sync"),
    )

    def failing(**_):
        raise ApiError(status_code=status, body="sync refused")

    monkeypatch.setattr(fake, "create_dataset", failing)
    argv = [
        f"--corpus-dir={corpus}",
        "--nightly=https://app",
        f"--records={records}",
    ]

    assert m.main([*argv, f"--summary={summary}"]) == code
    # Whoever is at fault, the cases run and the record and summary are written.
    expected = "Langfuse failed during the dataset sync" if code == 3 else "the dataset sync failed"
    assert expected in summary.read_text()
    (written,) = (records / SUITE).iterdir()
    assert written.name.startswith("nightly-")


@pytest.mark.parametrize("actions", ["true", None])
def test_a_push_that_did_not_complete_raises_its_own_annotation(
    tmp_path, monkeypatch, capsys, actions
):
    """The nightly usually exits 1, so a failed push needs a sign of its own in Actions."""
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": KENYA})

    def push_run(**_):
        raise PushTimeoutError("scores never appeared")

    _stub_nightly(monkeypatch, run_cases=_ethiopia_run_cases, graph=AllExist(), push_run=push_run)
    if actions:
        monkeypatch.setenv("GITHUB_ACTIONS", actions)
    else:
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    assert m.main([f"--corpus-dir={corpus}", "--nightly=https://app"]) == 1
    warned = "::warning::The nightly Langfuse push did not complete" in capsys.readouterr().out
    assert warned is (actions == "true")


def test_a_nightly_case_that_fails_its_answer_stays_scored_beside_a_lost_read(
    tmp_path, monkeypatch
):
    """``ken`` answers Ethiopia and fails ``entities`` while the graph is down, so its
    ``answer`` is a definite failure and stays a finding. ``ken-known`` lists
    ``entities`` as known, so its ``answer`` rests on the lost read and is infra."""
    corpus = tmp_path / "corpus"
    _write(corpus, {"ken": KENYA})
    records = tmp_path / "records"
    _stub_nightly(
        monkeypatch, run_cases=_ethiopia_run_cases, graph=DownGraph(), push_run=lambda **_: "exp"
    )

    m.main(
        [
            f"--corpus-dir={corpus}",
            "--nightly=https://app",
            f"--records={records}",
        ]
    )

    (run_dir,) = (records / SUITE).iterdir()
    faults = {r.case_id: r.fault for r in read_run(run_dir).results}
    assert faults == {"ken": None, "ken-known": FaultClass.INFRA}


def test_keys_langfuse_refuses_stop_the_nightly_before_it_starts(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": ETHIOPIA})
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setattr(m, "connect", _refused)
    monkeypatch.setattr(m, "_schema", lambda url: pytest.fail("the nightly ran past the check"))

    assert m.main([f"--corpus-dir={corpus}", "--nightly=https://app"]) == 2


@pytest.mark.parametrize(
    ("status", "code"), [(404, 2), (422, 2), (429, 3), (502, 3)], ids=["404", "422", "429", "502"]
)
def test_a_push_error_is_infrastructure_only_when_langfuse_is_at_fault(
    tmp_path, monkeypatch, status, code
):
    """A 404 from an endpoint Langfuse removed repeats every night, so it is a crash."""
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": ETHIOPIA})
    summary = tmp_path / "nightly.md"

    def push_run(**_):
        raise ApiError(status_code=status, body="refused")

    _stub_nightly(monkeypatch, run_cases=_ethiopia_run_cases, graph=AllExist(), push_run=push_run)

    assert (
        m.main(
            [
                f"--corpus-dir={corpus}",
                "--nightly=https://app",
                f"--summary={summary}",
            ]
        )
        == code
    )
    assert "the push did not complete" in summary.read_text()


@pytest.mark.parametrize(
    ("connect", "code"),
    [(_unreachable, 3), (_down, 3), (_refused, 2)],
    ids=["network", "5xx", "refused keys"],
)
def test_a_plain_sync_whose_langfuse_does_not_answer_is_infrastructure(
    tmp_path, monkeypatch, connect, code
):
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": ETHIOPIA})
    monkeypatch.setattr(m, "connect", connect)

    assert m.main([f"--corpus-dir={corpus}"]) == code


@pytest.mark.parametrize("release", [None, "", "different"])
def test_a_native_sample_from_an_unknown_or_different_release_is_not_scored(release):
    sample = _answered({"release": release})
    with pytest.raises(m._InfraError, match="release"):
        m._check_native_run(CaseRun("c", {}, (sample,), sample, 1, None), "expected")
    refusal = Sample({}, 422, False, False, 1, 0.1)
    m._check_native_run(CaseRun("c", {}, (refusal,), refusal, 1, None), "expected")


@pytest.mark.parametrize(
    ("text", "tier", "metered", "stops"),
    [
        (ETHIOPIA, "first-party", "answer", False),
        (RESUBMIT, "first-party", "read-heavy", False),
        (RESUBMIT, "anonymous", "read-heavy", True),
    ],
    ids=["question", "resubmit", "resubmit-as-a-guest"],
)
def test_each_case_is_checked_at_the_first_party_rate_of_what_it_posts(
    tmp_path, text, tier, metered, stops
):
    """The app states the rate of the class it meters the posted body in."""
    ((case,),) = _write(tmp_path / "corpus", {"main": text}).values()
    release = current_release().release_id
    limit = str(tier_limits()[tier][metered]["minute"])

    def answer(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=ethiopia(release), headers={"X-RateLimit-Limit": limit})

    async def ask() -> CaseRun:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as client:
            runs = await m.run_cases(
                [case], url="https://app", samples=1, concurrency=1, client=client
            )
        return runs[case.id]

    run = asyncio.run(ask())
    with pytest.raises(m._InfraError) if stops else nullcontext():
        m._check_native_run(run, release)


@pytest.mark.parametrize("rate_limit", [20, 60, None], ids=["guest", "account", "unstated"])
def test_the_nightly_stops_at_an_answer_not_counted_as_first_party(
    tmp_path, monkeypatch, capsys, rate_limit
):
    """`eth` passes and `ken` fails unmarked, so a run judged on them would exit 1."""
    corpus, records = tmp_path / "corpus", tmp_path / "records"
    _write(corpus, {"eth": ETHIOPIA, "ken": KENYA})

    async def run_cases(cases, **_):
        (case,) = cases
        sample = _answered(ethiopia(current_release().release_id), rate_limit=rate_limit)
        return {case.id: CaseRun(case.id, {}, (sample,), sample, 1, None)}

    _stub_nightly(monkeypatch, run_cases=run_cases, graph=AllExist(), push_run=lambda **_: "exp")

    assert m.main([f"--corpus-dir={corpus}", "--nightly=https://app", f"--records={records}"]) == 3
    assert "eval infrastructure error" in capsys.readouterr().err
    assert not records.exists()


def test_the_native_nightly_checks_the_served_release_and_required_operations(monkeypatch):
    schema = {"paths": {"/v2/search/resolve": {"post": {}}, "/v2/datasets/{id}": {"get": {}}}}
    seen = []

    def get(url, **_):
        seen.append(url)
        return httpx.Response(200, json={"release": "r1"}, request=httpx.Request("GET", url))

    monkeypatch.setattr(m.httpx, "get", get)
    check = functools.partial(m._check_native_target, test_accounts=False)
    check("https://app", schema, "r1")
    assert seen == ["https://app/v2"]
    with pytest.raises(m._InfraError, match="release"):
        check("https://app", schema, "r2")
    with pytest.raises(m._InfraError, match="POST /v2/search/resolve"):
        check("https://app", {"paths": {}}, "r1")
    # The app's https URL proves the run's account. A local URL shows nothing by itself.
    with pytest.raises(m.ApisAuthError):
        check("http://localhost:8080", schema, "r1")
    assert seen == ["https://app/v2", "https://app/v2"]
    m._check_native_target("http://localhost:8080", schema, "r1", test_accounts=True)


@pytest.mark.parametrize(
    ("member_status", "members", "options", "code", "failure"),
    [
        (200, [{"ref": "statVar/control"}], ["--test-accounts"], 0, ""),
        (200, [{"ref": "statVar/control"}], [], 0, ""),
        (404, [], [], 3, "404"),
        (200, [], [], 3, "has no members"),
    ],
    ids=["registered", "registered-no-test-account", "unknown", "empty"],
)
def test_nightly_checks_selected_native_resubmits_before_sync_and_scoring(
    tmp_path, monkeypatch, capsys, member_status, members, options, code, failure
):
    from search.eval.v2_requests import unchanged_base

    corpus = tmp_path / "corpus"
    core = RESUBMIT.replace("  door:", "  tier: core\n  door:")
    full = (
        RESUBMIT.replace("resubmit\n", "full-resubmit\n", 1)
        .replace("Kenya", "Ethiopia")
        .replace("country/KEN", "country/ETH")
    )
    holdout = (
        core.replace("resubmit\n", "holdout-resubmit\n", 1)
        .replace("  tier: core", "  tier: core\n  slice: holdout")
        .replace("Kenya", "Norway")
        .replace("country/KEN", "country/NOR")
    )
    by_file = _write(corpus, {"main": core + full + holdout + ETHIOPIA})
    selected = by_file["main"][0]
    dataset = unchanged_base(m.build_request(selected))
    assert dataset is not None
    release = current_release()
    prefix = "https://app"
    schema = {"paths": {"/v2/search/resolve": {"post": {}}, "/v2/datasets/{id}": {"get": {}}}}
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        status = 200
        if url == prefix + "/v2/openapi.json":
            body = schema
        elif url == prefix + "/v2":
            body = {"release": release.release_id}
        else:
            assert url == f"{prefix}/internal/datasets/records/{dataset}/members"
            assert kwargs["auth"] is m.apis_auth()
            sent = kwargs["headers"].get("x-dfo-service-token")
            assert sent == (service_headers("records")["x-dfo-service-token"] if options else None)
            status = member_status
            body = {"members": members, "served_count": len(members)}
        return httpx.Response(status, json=body, request=httpx.Request("GET", url))

    def run_nightly(*args, **kwargs):
        calls.append("score")
        return _empty_run()

    monkeypatch.setattr(m.httpx, "get", get)
    monkeypatch.setattr(m, "_open_release", lambda: release)
    monkeypatch.setattr(m, "_connect", lambda project: FakeLangfuse())
    monkeypatch.setattr(m, "_sync", lambda *_: calls.append("sync"))
    monkeypatch.setattr(m, "_run_nightly", run_nightly)
    monkeypatch.setattr(m, "push_nightly", lambda *_, **__: "experiment")

    assert (
        m.main(
            [
                f"--corpus-dir={corpus}",
                f"--nightly={prefix}",
                "--tier=core",
                "--api-version=2",
                *options,
            ]
        )
        == code
    )
    expected = [
        prefix + "/v2/openapi.json",
        prefix + "/v2",
        f"{prefix}/internal/datasets/records/{dataset}/members",
    ]
    if not failure:
        expected += ["sync", "score"]
    else:
        diagnostic = capsys.readouterr().err
        assert selected.id in diagnostic
        assert failure in diagnostic
    assert calls == expected


@pytest.mark.parametrize(
    ("test_accounts", "records", "asks"),
    [
        (True, service_headers("records"), service_headers("publish")),
        (False, {}, {}),
    ],
    ids=["test-app", "unstated"],
)
def test_the_native_nightly_asks_as_the_test_accounts_only_when_told(
    tmp_path, monkeypatch, test_accounts, records, asks
):
    import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service
    import search.eval.live_clients as live_clients

    class Asked(Exception):
        pass

    seen = {}

    @contextmanager
    def clients():
        yield SimpleNamespace(graph=None, sdmx=None, coverage=None)

    async def ask(cases, *, headers, **_):
        seen["asks"] = headers
        raise Asked

    def nightly(by_file, *, url, ctx, inner=m.nightly):
        seen["records"] = ctx.records_headers
        return inner(by_file, url=url, ctx=ctx)

    monkeypatch.setattr(live_clients, "score_clients", clients)
    monkeypatch.setattr(catalogue_service, "get_catalogue_service", fake_catalogue_service)
    monkeypatch.setattr(m, "run_cases", ask)
    monkeypatch.setattr(m, "nightly", nightly)
    by_file = _write(tmp_path / "corpus", {"main": ETHIOPIA})
    with pytest.raises(Asked):
        m._run_nightly(
            by_file,
            "http://127.0.0.1:8100",
            {"components": {"schemas": {"Answer": {}}}},
            current_release(),
            test_accounts=test_accounts,
        )
    assert seen == {"asks": asks, "records": records}
