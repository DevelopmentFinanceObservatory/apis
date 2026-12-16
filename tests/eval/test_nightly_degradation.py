"""Degradation follows the modal response, independently of pass rates."""

import sys
from dataclasses import replace

from dfo_evals.records import read_run

from scripts import nightly_trend
from search.eval import sync
from search.eval.corpus_dataset import SUITE
from tests.eval.test_sync import (
    ETHIOPIA,
    AllExist,
    _bare_manifest,
    _down_run_cases,
    _ethiopia_run_cases,
    _stub_nightly,
    _write,
)


def test_degraded_pass_reaches_the_private_record_and_trend(tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "corpus"
    cases = "".join(
        ETHIOPIA.replace("id: eth", f"id: {name}") for name in ("ok", "cut", "lost", "error")
    )
    _write(corpus, {"main": cases})

    async def responses(cases, **kwargs):
        case_id = cases[0].id
        if case_id == "lost":
            return await _down_run_cases(cases)
        run = (await _ethiopia_run_cases(cases))[case_id]
        modal = replace(
            run.modal,
            degraded=case_id == "cut",
            attempts=3,
            status=500 if case_id == "error" else 200,
        )
        return {case_id: replace(run, samples=(modal,), modal=modal)}

    _stub_nightly(monkeypatch, run_cases=responses, graph=AllExist(), push_run=lambda **_: "exp")
    records, summary = tmp_path / "records", tmp_path / "nightly.md"
    sync.main(
        [
            f"--corpus-dir={corpus}",
            "--nightly=http://app",
            f"--records={records}",
            "--run-id=nightly-test",
            f"--summary={summary}",
        ]
    )
    record = read_run(records / SUITE / "nightly-test")
    cut = next(result for result in record.results if result.case_id == "cut")
    assert "modal/degraded" in cut.tags
    assert next(check.verdict for check in cut.checks if check.name == "answer") == "pass"
    assert "Degraded answers 1/2 (50.00%)" in summary.read_text()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["nightly_trend", str(records)])
    nightly_trend.main()
    assert "Degraded answers 1/2 (50.00%)" in capsys.readouterr().out


def test_no_answer_has_no_degradation_rate():
    assert "0/0 (unavailable)" in sync.nightly_markdown(
        [], manifest=_bare_manifest(), experiment=None, record=None
    )
