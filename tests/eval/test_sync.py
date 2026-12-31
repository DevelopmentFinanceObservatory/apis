"""`search.eval.sync` against an in-memory Langfuse: the dataset mirror and the nightly."""

from __future__ import annotations

import copy
import json
import time
from contextlib import contextmanager
from dataclasses import replace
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
from dfo_apis.search.models.doors.response import RESOLVE_RESPONSE_ADAPTER
from dfo_apis.search.runtime.errors import GraphReadFailure
from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, current_release
from dfo_data_tools.platform.runtime.singleton import RefCountedSingleton
from dfo_data_tools.platform.web.app import COMMIT_HEADER
from search.eval.cases import load_case_files
from search.eval.checks import ScoreContext, WireSchema
from search.eval.checks.base import Result, Verdict
from search.eval.corpus_dataset import SUITE, case_inputs
from search.eval.run_record import record_manifest, run_record
from search.eval.runner import CaseRun, Sample
from tests.conftest import _build_worked_example_response
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import fake_catalogue_service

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
def _fresh_extension_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test's nightly starts its extension cutoff now, not when pytest imported the
    module, so a long session cannot cut a test's extra samples."""
    monkeypatch.setattr(m, "_PROCESS_STARTED", time.monotonic())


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
    response = RESOLVE_RESPONSE_ADAPTER.json_schema(mode="serialization")
    schema = {"schema_version": 1, "request": {}, "response": response}
    return ScoreContext(schema=WireSchema.from_document(schema), graph=graph)


@pytest.fixture
def ctx() -> ScoreContext:
    return score_context(AllExist())


async def _ethiopia_run_cases(cases, **_):
    """The app answers Ethiopia to everything, with a trace id naming the case."""
    (case,) = cases
    body = copy.deepcopy(_build_worked_example_response())
    body["diagnostics"]["trace_id"] = f"t-{case.id}"
    sample = Sample(body, 200, False, False, 1, 0.1)
    return {case.id: CaseRun(case.id, {}, (sample,), sample, 1, None)}


async def _down_run_cases(cases, **_):
    (case,) = cases
    return {case.id: CaseRun(case.id, {}, (), None, 0, "HTTP 503")}


def _manifest(run: m.NightlyRun, **environment: str):
    started = datetime(2026, 11, 25, 4, 17, tzinfo=UTC)
    return record_manifest(
        run_id="nightly-test",
        started_at=started,
        finished_at=started,
        revision="abc",
        environment={"url": "http://app", **environment},
        dataset_digest=run.dataset_digest,
    )


def _bare_manifest():
    """A manifest naming no tier, sampling or release, for a summary built from states."""
    started = datetime(2026, 11, 25, 4, 17, tzinfo=UTC)
    return record_manifest(
        run_id="nightly-test",
        started_at=started,
        finished_at=started,
        revision="abc",
        environment={"url": "http://app"},
        dataset_digest="sha256:test",
    )


def _record(run: m.NightlyRun):
    return run_record(run.report, manifest=_manifest(run))


def _markdown(run: m.NightlyRun, *, experiment: str | None = "exp") -> str:
    """The nightly summary of ``run`` with a test manifest and no run record."""
    return m.nightly_markdown(
        run.states, manifest=_manifest(run), experiment=experiment, record=None
    )


def test_nightly_lists_only_unmarked_failures_of_eligible_cases(tmp_path, monkeypatch, ctx):
    """The app answers Ethiopia to everything, so `ken` fails `entities` unmarked."""
    by_file = _write(tmp_path / "corpus", {"eth": ETHIOPIA, "ken": KENYA})
    posted: list[str] = []

    async def run_cases(cases, *, gate, **kwargs):
        assert gate is not None, "every case shares one bound on posts"
        posted.append(cases[0].id)
        return await _ethiopia_run_cases(cases, **kwargs)

    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    # `ken` failed its first sample, so it posts again for the rest of its samples.
    assert sorted(posted) == ["eth", "ken", "ken", "ken-known"]
    assert [s.case.id for s in run.states] == ["eth", "ken", "ken-known"]
    markdown = _markdown(run)
    assert "`ken` (ken) `entities`" in markdown
    assert "`ken` (ken) `answer`: entities" in markdown
    assert "(trace `t-ken`)" in markdown
    assert "ken-known" not in markdown
    assert "`eth`" not in markdown
    assert "Langfuse experiment: `exp`" in markdown
    assert m.nightly_exit_code(run.states) == 1
    assert run.outputs[("ken", 1)]["diagnostics"]["trace_id"] == "t-ken"


def test_the_record_holds_one_trial_per_eligible_case(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"eth": ETHIOPIA, "ken": KENYA})
    monkeypatch.setattr(m, "run_cases", _ethiopia_run_cases)

    record = _record(m.nightly(by_file, url="http://app", ctx=ctx))

    assert record.manifest.suite == SUITE
    assert record.manifest.headline_check == "answer"
    by_case = {r.case_id: r for r in record.results}
    assert sorted(by_case) == ["eth", "ken", "ken-known"]
    assert all(r.trial == 1 for r in record.results)
    assert by_case["ken"].tags == ("corpus/ken.yaml", "answerability:answer")
    assert by_case["eth"].tags == ("corpus/eth.yaml", "answerability:answer")
    assert by_case["ken"].trace_id == "t-ken"
    checks = {c.name: c.verdict for c in by_case["ken"].checks}
    assert checks["entities"] == "fail" and checks["answer"] == "fail"
    assert by_case["eth"].fault is None


def test_a_synced_item_holds_the_input_its_trial_ran_on(tmp_path, monkeypatch, ctx):
    """The sink pushes a trial only onto an item whose input digests as the trial's."""
    by_file = _write(tmp_path / "corpus", {"eth": ETHIOPIA, "ken": KENYA})
    fake = FakeLangfuse()
    m.sync(by_file, langfuse=fake)
    monkeypatch.setattr(m, "run_cases", _ethiopia_run_cases)

    record = _record(m.nightly(by_file, url="http://app", ctx=ctx))

    for result in record.results:
        stem = "eth" if result.case_id == "eth" else "ken"
        item = fake.items[f"search-{stem}"][f"search-{stem}:search-case-{result.case_id}"]
        assert input_digest(item.input) == result.input_digest


def test_nightly_reports_a_post_lost_to_infrastructure(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"eth": ETHIOPIA})
    monkeypatch.setattr(m, "run_cases", _down_run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    assert m.nightly_exit_code(run.states) == 3
    assert "HTTP 503" in _markdown(run, experiment=None)
    assert run.outputs == {("eth", 1): {"task_error": "HTTP 503"}}
    (result,) = _record(run).results
    assert result.fault == FaultClass.INFRA


def _answers(*countries: str):
    """A fake ``run_cases`` whose nth sample of a case answers the nth country, by ISO code,
    honouring the samples asked for, and which records every call's keyword arguments."""
    calls: list[dict[str, Any]] = []
    answered: dict[str, int] = {}

    async def run_cases(cases, *, samples, **kwargs):
        (case,) = cases
        calls.append({"samples": samples, **kwargs})
        taken = []
        for _ in range(samples):
            iso = countries[min(answered.get(case.id, 0), len(countries) - 1)]
            answered[case.id] = answered.get(case.id, 0) + 1
            body = json.loads(
                json.dumps(_build_worked_example_response()).replace(
                    "country/ETH", f"country/{iso}"
                )
            )
            body["diagnostics"]["trace_id"] = f"t-{case.id}-{answered[case.id]}"
            taken.append(Sample(body, 200, False, False, 1, 0.1))
        return {case.id: CaseRun(case.id, {}, tuple(taken), taken[0], len(taken), None)}

    return run_cases, calls


KEN_ONLY = """
- id: ken
  query: health ODA to Kenya
  why: Kenya is the recipient.
  expect:
    definite:
      entities: [{dcid: country/KEN, role: destination}]
"""


def test_a_case_that_fails_then_passes_is_unstable_and_no_unmarked_failure(
    tmp_path, monkeypatch, ctx
):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    run_cases, calls = _answers("ETH", "KEN")
    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    assert [c["samples"] for c in calls] == [1, 2]
    assert [c["honour_repeat"] for c in calls] == [True, False]
    assert all(c["skip_cache"] is True for c in calls)
    (state,) = run.states
    assert state.answer_passes() == [False, True, True]
    assert m.nightly_exit_code(run.states) == 0
    markdown = _markdown(run)
    assert "1 unstable cases" in markdown
    assert "### Unstable" in markdown
    assert "`ken` (ken): `answer` passed 2 of 3 samples; unstable: `entities`, `answer`" in markdown
    assert "### Unmarked failures" not in markdown
    # Trial 1 is the first sample, whatever the later ones answered.
    (result,) = _record(run).results
    checks = {c.name: c for c in result.checks}
    assert checks["answer"].verdict == "fail"
    assert checks["stability"].verdict == "fail"
    assert checks["stability"].detail == "answer passed 2 of 3 samples; unstable: entities, answer"
    assert result.trace_id == "t-ken-1"
    assert run.outputs == {("ken", 1): run.states[0].run.samples[0].body}


def test_a_failure_on_every_sample_is_an_unmarked_failure(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    run_cases, calls = _answers("ETH")
    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    assert sum(c["samples"] for c in calls) == 3
    assert m.nightly_exit_code(run.states) == 1
    (result,) = _record(run).results
    stability = next(c for c in result.checks if c.name == "stability")
    assert (stability.verdict, stability.detail) == ("pass", "answer passed 0 of 3 samples")


def test_a_case_that_passes_its_first_sample_posts_once(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    run_cases, calls = _answers("KEN", "ETH")
    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    assert [c["samples"] for c in calls] == [1]
    assert m.nightly_exit_code(run.states) == 0
    (result,) = _record(run).results
    assert next(c for c in result.checks if c.name == "stability").verdict == "n/a"


KEN_KNOWN = """
- id: ken-known
  query: health aid to Kenya
  why: Kenya is the recipient.
  known_failure: {{issue: {issue}, checks: [entities]}}
  expect:
    definite:
      entities: [{{dcid: country/KEN, role: destination}}]
"""


@pytest.mark.parametrize(("issue", "label"), [(769, "#769"), (0, "no issue linked")])
def test_a_known_failure_passing_every_sample_is_listed_fixed(
    tmp_path, monkeypatch, ctx, issue, label
):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_KNOWN.format(issue=issue)})
    run_cases, calls = _answers("KEN")
    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    # The passing known failure earns the full three samples.
    assert [c["samples"] for c in calls] == [1, 2]
    markdown = _markdown(run)
    assert "1 fixed known failures." in markdown
    assert "### Fixed known failures" in markdown
    assert (
        f"- `ken-known` (ken) `entities` ({label}): passed on 3 of 3 samples; remove "
        "`entities` from the case's `known_failure`"
    ) in markdown


def test_a_fixed_known_failure_does_not_change_the_exit_code(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_KNOWN.format(issue=1)})
    run_cases, _ = _answers("KEN")
    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    assert run.states[0].judgements()["entities"].fixed
    assert m.nightly_exit_code(run.states) == 0
    assert "### Unmarked failures" not in _markdown(run)


def test_a_known_failure_failing_a_sample_is_not_fixed(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_KNOWN.format(issue=1)})
    run_cases, _ = _answers("KEN", "ETH")
    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    assert "### Fixed known failures" not in _markdown(run)
    assert "0 fixed known failures." in _markdown(run)


def test_a_fixed_known_failure_with_lost_extra_samples_is_not_yet_confirmed(
    tmp_path, monkeypatch, ctx
):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_KNOWN.format(issue=1)})
    first, _ = _answers("KEN")

    async def run_cases(cases, *, samples, honour_repeat, **kwargs):
        if honour_repeat:
            return await first(cases, samples=samples, honour_repeat=honour_repeat, **kwargs)
        (case,) = cases
        return {case.id: CaseRun(case.id, {}, (), None, 0, "HTTP 503")}

    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    markdown = _markdown(run)
    assert (
        "- `ken-known` (ken) `entities` (#1): passed on 1 of 1 samples; only 1 samples read "
        "it, not yet confirmed"
    ) in markdown
    assert "remove `entities`" not in markdown


KEN_REPEAT_KNOWN = """
- id: ken-rk
  query: health aid to Kenya
  why: Kenya is the recipient.
  repeat: 2
  known_failure: {issue: 5, checks: [entities]}
  expect:
    definite:
      entities: [{dcid: country/KEN, role: destination}]
"""


def test_a_repeat_case_with_a_lost_extension_is_not_yet_confirmed(tmp_path, monkeypatch, ctx):
    """A ``repeat: 2`` case is extended to three samples; losing the extension leaves its
    fixed known failure unconfirmed on two."""
    by_file = _write(tmp_path / "corpus", {"ken": KEN_REPEAT_KNOWN})
    answers, _ = _answers("KEN")

    async def run_cases(cases, *, samples, honour_repeat, **kwargs):
        (case,) = cases
        if honour_repeat:
            return await answers(cases, samples=case.repeat, honour_repeat=honour_repeat, **kwargs)
        return {case.id: CaseRun(case.id, {}, (), None, 0, "HTTP 503")}

    monkeypatch.setattr(m, "run_cases", run_cases)

    markdown = _markdown(m.nightly(by_file, url="http://app", ctx=ctx))
    assert (
        "- `ken-rk` (ken) `entities` (#5): passed on 2 of 2 samples; only 2 samples read it, "
        "not yet confirmed"
    ) in markdown
    assert "remove `entities`" not in markdown


KEN_REPEAT_AGREEMENT = """
- id: ken-repeat
  query: health aid to Kenya
  why: Kenya is the recipient.
  repeat: 2
  known_failure: {issue: 103, checks: [agreement]}
  expect:
    definite:
      entities: [{dcid: country/KEN, role: destination}]
"""


def test_the_nightly_does_not_judge_agreement(tmp_path, monkeypatch, ctx):
    """The nightly sets no ``run_agreement``, so ``agreement`` is n/a on every sample: a
    known failure of it is neither fixed nor a reason to sample again."""
    by_file = _write(tmp_path / "corpus", {"ken": KEN_REPEAT_AGREEMENT})
    answers, calls = _answers("KEN")

    async def run_cases(cases, *, samples, honour_repeat, **kwargs):
        (case,) = cases
        taken = case.repeat if honour_repeat and case.repeat else samples
        return await answers(cases, samples=taken, honour_repeat=honour_repeat, **kwargs)

    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    assert [c["samples"] for c in calls] == [2]
    assert "agreement" not in run.states[0].judgements()
    assert "### Fixed known failures" not in _markdown(run)


def test_the_summary_heads_with_what_the_run_read(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    monkeypatch.setattr(m, "run_cases", _ethiopia_run_cases)
    run = m.nightly(by_file, url="http://app", ctx=ctx)
    manifest = _manifest(
        run, eval_commit="f" * 40, skip_cache="true", graph_release="release-2026-12-01"
    )

    markdown = m.nightly_markdown(run.states, manifest=manifest, experiment="exp", record=None)

    header = markdown.split("eligible cases")[0]
    assert "- App revision: `abc`" in header
    assert f"- Eval commit: `{'f' * 40}`" in header
    assert "- `skip_cache`: `true`" in header
    assert "- Graph release: `release-2026-12-01`" in header


def test_the_summary_header_says_what_the_manifest_lacks(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    monkeypatch.setattr(m, "run_cases", _ethiopia_run_cases)

    markdown = _markdown(m.nightly(by_file, url="http://app", ctx=ctx))

    assert "- Graph release: not recorded" in markdown


def test_extra_samples_lost_to_infrastructure_leave_the_first_samples_verdict(
    tmp_path, monkeypatch, ctx
):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    first, _ = _answers("ETH")

    async def run_cases(cases, *, samples, honour_repeat, **kwargs):
        if honour_repeat:
            return await first(cases, samples=samples, honour_repeat=honour_repeat, **kwargs)
        (case,) = cases
        return {case.id: CaseRun(case.id, {}, (), None, 0, "HTTP 503")}

    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    assert m.nightly_exit_code(run.states) == 1
    markdown = _markdown(run)
    assert "`ken` (ken) extra samples: HTTP 503 (judged on the samples that completed)" in markdown
    assert "0 checks lost to infrastructure" in markdown


def test_a_refused_skip_cache_crashes_the_nightly(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write(corpus, {"ken": KEN_ONLY})
    refusal = {
        "code": "request_invalid",
        "pointer": "/response_options/skip_cache",
        "detail": "response_options.skip_cache is open only to ...",
    }

    async def run_cases(cases, **_):
        (case,) = cases
        sample = Sample(refusal, 400, False, True, 1, 0.1)
        return {case.id: CaseRun(case.id, {}, (sample,), sample, 1, None)}

    _stub_nightly(monkeypatch, run_cases=run_cases, graph=AllExist(), push_run=lambda **_: "exp")

    assert m.main([f"--corpus-dir={corpus}", "--nightly=http://app"]) == 2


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
        sample = Sample(_build_worked_example_response(), 200, False, False, 1, 0.1)
        return {case.id: CaseRun(case.id, {}, (sample,), sample, 1, None)}

    monkeypatch.setattr(m, "run_cases", run_cases)

    nightly_run = m.nightly(by_file, url="http://app", ctx=score_context(graph))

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


def _refused(url: str, **_: object) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=httpx.Request("GET", url))


@pytest.mark.parametrize(
    ("headers", "revision"),
    [({COMMIT_HEADER: "abc123"}, "abc123"), ({}, "unknown"), ({COMMIT_HEADER: "a,b"}, "unknown")],
    ids=["named", "absent", "comma"],
)
def test_the_schema_read_names_the_apps_commit(monkeypatch, headers, revision):
    monkeypatch.setattr(m.httpx, "get", lambda url, **_: _schema_response(200, url, headers))

    assert m._schema("http://app") == ({}, revision)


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

    assert m.main([f"--corpus-dir={corpus}", "--nightly=http://app"]) == 3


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
    tmp_path, monkeypatch, capsys, fresh_release_service, uri, code
):
    """`_run_nightly` binds the release `main` opened from `GRAPH_RELEASE_URI` around the
    run, where a `dataset_resubmit` request reads it. A release that does not open exits 3,
    an unset URI 2."""
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": ETHIOPIA})
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setattr(m, "_connect", lambda project_id: FakeLangfuse())
    monkeypatch.setattr(m, "push_run", lambda **_: "exp")
    response = RESOLVE_RESPONSE_ADAPTER.json_schema(mode="serialization")
    schema = {"schema_version": 1, "request": {}, "response": response}
    monkeypatch.setattr(
        m.httpx,
        "get",
        lambda url, **_: httpx.Response(200, json=schema, request=httpx.Request("GET", url)),
    )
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

    assert m.main([f"--corpus-dir={corpus}", "--nightly=http://app"]) == code
    if code == 0:
        assert fake_catalogue_service().snapshot().build_id in capsys.readouterr().out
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
    monkeypatch.setattr(
        m.httpx, "get", lambda url, **_: _schema_response(200, url, {COMMIT_HEADER: "abc"})
    )
    monkeypatch.setattr(
        m,
        "_run_nightly",
        lambda by_file, url, schema, release, skip_cache: replace(
            m.nightly(by_file, url=url, ctx=score_context(graph), skip_cache=skip_cache),
            catalogue="c-1",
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

    assert m.main([f"--corpus-dir={corpus}", "--nightly=http://app"]) == 2
    err = capsys.readouterr().err
    # The first crash stops the run and is raised with its own traceback, once.
    assert err.count("Traceback (most recent call last)") == 1
    assert "a bug in the" in err.rstrip().splitlines()[-1]


def test_main_writes_the_record_and_pushes_it_onto_the_synced_items(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_SHA", "c" * 40)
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
            "--nightly=http://app",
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
        "url": "http://app",
        "tier": "full",
        "sampling": "first sample, extended to 3 on a failure",
        "skip_cache": "true",
        "graph_release": m._open_release().release_id,
        "origin_catalogue": "c-1",
        "extensions_cut": "0",
        "eval_commit": "c" * 40,
        # Three first samples and one more for the failing case: the stub answers one
        # sample per post, however many the extension asks for.
        "usage_posts": "4",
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
            "--nightly=http://app",
            f"--records={records}",
            "--tier=core",
            f"--summary={tmp_path / 'nightly.md'}",
        ]
    )

    assert code == 0
    (path,) = (records / SUITE).iterdir()
    assert path.name.startswith("nightly-core-")
    record = read_run(path)
    assert [result.case_id for result in record.results] == ["eth"]
    assert record.manifest.environment["tier"] == "core"
    assert "1 eligible cases (core run)" in (tmp_path / "nightly.md").read_text()
    assert set(pushed["outputs"]) == {("eth", 1)}
    # The sync archives an item whose case it is not given, so it still takes every case.
    kenya = load_case_files(corpus)["ken"]
    assert _active(fake, "search-ken") == {f"search-ken:search-case-{c.id}" for c in kenya}


def test_the_tier_is_the_nightly_s(tmp_path, capsys):
    with pytest.raises(SystemExit):
        m.main([f"--corpus-dir={tmp_path}", "--tier=core"])

    assert "--tier and --no-skip-cache are the nightly's" in capsys.readouterr().err


def test_the_usage_sums_every_sample_s_reported_tokens_and_counts_every_post(tmp_path):
    corpus = tmp_path / "corpus"
    _write(corpus, {"eth": ETHIOPIA, "ken": KENYA})
    cases = [case for cases in load_case_files(corpus).values() for case in cases]

    def sample(usage: object, attempts: int) -> Sample:
        return Sample({"diagnostics": {"llm_usage": usage}}, 200, False, False, attempts, 0.1)

    first = sample({"input_tokens": 100, "output_tokens": 10, "jev_input_tokens": 7}, 1)
    second = sample({"input_tokens": 50, "output_tokens": 5, "timed_out": True}, 2)
    # The other cases' tasks raised, so they have no run.
    states = [m.NightlyCase(case, "f") for case in cases]
    states[0].run = CaseRun("a", {}, (first, second), first, 1, None)
    states[1].run = CaseRun("b", {}, (sample(None, 1),), None, 0, None)

    assert m.run_usage(states) == {
        "posts": 4,
        "input_tokens": 150,
        "output_tokens": 15,
        "jev_input_tokens": 7,
    }
    assert (
        "4 posts, retries included, from samples that answered; tokens the responses reported: input_tokens 150"
        in m.nightly_markdown(states, manifest=_bare_manifest(), experiment="exp", record=None)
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

    assert m.main([f"--corpus-dir={corpus}", "--nightly=http://app"]) == 2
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

    argv = [f"--corpus-dir={corpus}", "--nightly=http://app", f"--records={records}"]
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

    assert m.main([f"--corpus-dir={corpus}", "--nightly=http://app", f"--summary={summary}"]) == 2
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
        m.main([f"--corpus-dir={corpus}", "--nightly=http://app", "--run-id=night 1"])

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

    argv = [f"--corpus-dir={corpus}", "--nightly=http://app", f"--records={records}"]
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
    argv = [f"--corpus-dir={corpus}", "--nightly=http://app", f"--records={records}"]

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

    assert m.main([f"--corpus-dir={corpus}", "--nightly=http://app"]) == 1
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

    m.main([f"--corpus-dir={corpus}", "--nightly=http://app", f"--records={records}"])

    (run_dir,) = (records / SUITE).iterdir()
    faults = {r.case_id: r.fault for r in read_run(run_dir).results}
    assert faults == {"ken": None, "ken-known": FaultClass.INFRA}


def test_keys_langfuse_refuses_stop_the_nightly_before_it_starts(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    _write(corpus, {"main": ETHIOPIA})
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", PROJECT_ID)
    monkeypatch.setattr(m, "connect", _refused)
    monkeypatch.setattr(m, "_schema", lambda url: pytest.fail("the nightly ran past the check"))

    assert m.main([f"--corpus-dir={corpus}", "--nightly=http://app"]) == 2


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
        m.main([f"--corpus-dir={corpus}", "--nightly=http://app", f"--summary={summary}"]) == code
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


def test_two_nightlies_of_one_revision_compare_as_an_aa_pair(tmp_path, monkeypatch, capsys):
    import scripts.eval_compare_runs as compare_runs

    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_SHA", "c" * 40)
    corpus, records = tmp_path / "corpus", tmp_path / "records"
    _write(corpus, {"eth": ETHIOPIA, "ken": KENYA})
    _stub_nightly(
        monkeypatch, run_cases=_ethiopia_run_cases, graph=AllExist(), push_run=lambda **_: "exp"
    )
    for run_id in ("a", "b"):
        m.main(
            [
                f"--corpus-dir={corpus}",
                "--nightly=http://app",
                f"--records={records}",
                f"--run-id={run_id}",
            ]
        )
    capsys.readouterr()

    assert compare_runs.main([str(records / SUITE / "a"), str(records / SUITE / "b")]) == 0
    assert "3 paired cases" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("flags", "skip_cache", "recorded"),
    [([], True, "true"), (["--no-skip-cache"], False, "false")],
    ids=["default", "no-skip-cache"],
)
def test_the_nightly_skips_caches_unless_told_not_to_and_says_which(
    tmp_path, monkeypatch, flags, skip_cache, recorded
):
    """The nightly workflow passes ``--no-skip-cache`` off dev, where the eval reader may not
    skip the app's caches; the manifest and the summary header must say so."""
    corpus, records, summary = tmp_path / "corpus", tmp_path / "records", tmp_path / "n.md"
    _write(corpus, {"ken": KEN_ONLY})
    run_cases, calls = _answers("KEN")
    _stub_nightly(monkeypatch, run_cases=run_cases, graph=AllExist(), push_run=lambda **_: "exp")

    args = ["--nightly=http://app", f"--records={records}", "--run-id=r1", f"--summary={summary}"]
    assert m.main([f"--corpus-dir={corpus}", *args, *flags]) == 0

    assert [c["skip_cache"] for c in calls] == [skip_cache]
    assert read_run(records / SUITE / "r1").manifest.environment["skip_cache"] == recorded
    assert f"- `skip_cache`: `{recorded}`" in summary.read_text()


def test_the_usage_counts_each_later_sample_once(tmp_path):
    corpus = tmp_path / "corpus"
    _write(corpus, {"eth": ETHIOPIA})
    (case,) = [case for cases in load_case_files(corpus).values() for case in cases]

    def sample(tokens: int, attempts: int) -> Sample:
        body = {"diagnostics": {"llm_usage": {"input_tokens": tokens}}}
        return Sample(body, 200, False, False, attempts, 0.1)

    first, repeat, extension = sample(100, 1), sample(10, 2), sample(1, 1)
    state = m.NightlyCase(case, "eth")
    state.run = CaseRun(case.id, {}, (first, repeat), first, 1, None)
    # A repeat case's second post is both in the first round and an extra sample.
    state.extra = [(repeat, {}), (extension, {})]

    assert m.run_usage([state]) == {"posts": 4, "input_tokens": 111}


def test_a_sample_whose_read_was_lost_is_left_out_of_the_answer_count(tmp_path):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    state = m.NightlyCase(by_file["ken"][0], "ken")
    sample = Sample({}, 200, False, False, 1, 0.1)
    state.results = {"answer": Result(Verdict.FAIL)}
    lost = Result(Verdict.UNVERIFIABLE, "graph timed out", infra=True)
    state.extra = [(sample, {"answer": Result(Verdict.PASS)}), (sample, {"answer": lost})]
    assert state.answer_passes() == [False, True]
    state.results = {"answer": lost}
    assert state.answer_passes() == [True]


def test_past_the_extension_cutoff_a_failing_case_is_judged_on_its_first_round(
    tmp_path, monkeypatch, ctx
):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    run_cases, calls = _answers("ETH", "KEN")
    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx, extension_deadline=float("-inf"))

    assert [c["samples"] for c in calls] == [1]
    (state,) = run.states
    assert state.extension_cut
    assert state.answer_passes() == [False]
    # Unconfirmed by more samples, the first sample's failure still counts.
    assert m.nightly_exit_code(run.states) == 1
    markdown = _markdown(run)
    assert "### Not resampled: past the extension cutoff" in markdown
    assert "1 cases not resampled." in markdown
    assert "- `ken` (ken): judged on its first round" in markdown
    (result,) = _record(run).results
    stability = next(c for c in result.checks if c.name == "stability")
    # One sample is neither stable nor unstable.
    assert stability.verdict == "n/a"


def test_a_case_that_passes_its_first_sample_is_not_cut(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    run_cases, calls = _answers("KEN")
    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx, extension_deadline=float("-inf"))

    assert [c["samples"] for c in calls] == [1]
    (state,) = run.states
    assert not state.extension_cut
    assert "Not resampled" not in _markdown(run)


def test_a_known_failure_passing_a_cut_case_is_not_yet_confirmed(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_KNOWN.format(issue=1)})
    run_cases, calls = _answers("KEN")
    monkeypatch.setattr(m, "run_cases", run_cases)

    run = m.nightly(by_file, url="http://app", ctx=ctx, extension_deadline=float("-inf"))

    assert [c["samples"] for c in calls] == [1]
    assert run.states[0].extension_cut
    assert "not resampled past the extension cutoff, not yet confirmed" in _markdown(run)


def test_the_default_deadline_is_the_cutoff_after_the_process_started(tmp_path, monkeypatch, ctx):
    by_file = _write(tmp_path / "corpus", {"ken": KEN_ONLY})
    run_cases, calls = _answers("ETH", "KEN")
    monkeypatch.setattr(m, "run_cases", run_cases)
    monkeypatch.setattr(m, "_PROCESS_STARTED", time.monotonic() - m.NIGHTLY_EXTENSION_CUTOFF_S - 1)

    run = m.nightly(by_file, url="http://app", ctx=ctx)

    assert [c["samples"] for c in calls] == [1]
    assert run.states[0].extension_cut
