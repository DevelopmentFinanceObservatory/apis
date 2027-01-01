"""`ci` is the one check the rulesets require, so it must need every job, and its rule runs here
under bash with jq. Copied literals must follow the matrices and the workflow-lint job, which no
updater does.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOW_PATH = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
_JOBS = yaml.safe_load(_WORKFLOW_PATH.read_text())["jobs"]
_CI = "ci"
_LOOKUP = "passed-tree"
_RECORD = "record-passed-tree"


def test_just_workflow_lint_runs_the_versions_ci_pins():
    steps = {step["name"]: step["run"] for step in _JOBS["workflow-lint"]["steps"] if "run" in step}
    image = re.search(r"rhysd/actionlint:\S+@sha256:[0-9a-f]{64}", steps["actionlint"]).group()
    zizmor = re.search(r"zizmor==\S+", steps["zizmor"]).group()
    justfile = (_WORKFLOW_PATH.parents[2] / "justfile").read_text()
    recipe = justfile.split("\nworkflow-lint:\n", 1)[1].split("\n\n", 1)[0]
    assert image in recipe
    assert f"uvx {zizmor} " in recipe


def test_image_probe_reads_the_v2_graph_from_the_packaged_release():
    probe = next(
        step["run"]
        for step in _JOBS["docker"]["steps"]
        if step.get("name") == "Run the image read-only and confirm the Graph surface starts"
    )
    assert "--read-only" in probe
    assert "-e DFO_GRAPH_SURFACE=1" in probe
    assert 'graph_probe="/v2/graph/node?kind=source&page_size=1"' in probe
    assert "x-dfo-commit" in probe
    assert "/api/graph/healthz" not in probe


def test_ci_needs_every_job_but_the_record():
    assert sorted(_JOBS[_CI]["needs"]) == sorted(set(_JOBS) - {_CI, _RECORD})


def test_ci_runs_whatever_the_jobs_it_needs_reported():
    """Without `always()` a failed job leaves `ci` skipped, which GitHub counts as passed."""
    assert _JOBS[_CI]["if"].split("&&")[0].strip() == "always()"
    assert _JOBS[_CI]["if"] == _JOBS["test"]["if"]


def _live_job() -> dict:
    path = _WORKFLOW_PATH.with_name("migrations.yml")
    return yaml.safe_load(path.read_text())["jobs"]["migrations"]


def _live_suites() -> list[tuple[str, str]]:
    return [
        (step["run"], match.group(1))
        for step in _live_job()["steps"]
        if (match := re.search(r"--durations-path=(\S+)", step.get("run", "")))
    ]


def test_the_merge_unions_every_shards_durations_into_two_files(tmp_path: Path):
    """One missing shard file saves nothing, since a partial record would unbalance the next run."""
    merge = next(
        step["run"]
        for step in _JOBS["test"]["steps"]
        if step["name"] == "Merge the shards' durations"
    )
    written: dict[str, dict[str, float]] = {".test_durations": {}, ".live_durations": {}}
    names = [
        (".test_durations", f"test-durations-{k}/.test_durations")
        for k in _JOBS["test-shard"]["strategy"]["matrix"]["group"]
    ] + [
        (".live_durations", f"live-durations-{k}/{name}")
        for k in _live_job()["strategy"]["matrix"]["shard"]
        for _, name in _live_suites()
    ]
    for seconds, (target, name) in enumerate(names, 1):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({name: seconds}))
        written[target][name] = seconds

    def run() -> int:
        return subprocess.run(["bash", "-c", merge], cwd=tmp_path, check=False).returncode

    assert run() == 0
    assert {name: json.loads((tmp_path / name).read_text()) for name in written} == written
    (tmp_path / names[-1][1]).unlink()
    assert run() != 0


def test_each_live_suite_splits_by_the_durations_ci_handed_to_the_run():
    """A suite splitting by a file another had rewritten could leave out a test no shard runs."""
    job = _live_job()
    download = next(s for s in job["steps"] if "download-artifact@" in s.get("uses", ""))
    handed = next(s for s in _JOBS[_LOOKUP]["steps"] if "upload-artifact@" in s.get("uses", ""))
    shards = job["strategy"]["matrix"]["shard"]
    suites = _live_suites()

    assert download["with"] == {"name": handed["with"]["name"]}
    assert ".live_durations" in handed["with"]["path"].split()
    assert not {"if", "continue-on-error"} & set(download)
    assert shards == list(range(1, len(shards) + 1))
    assert len({name for _, name in suites}) == len(suites) == 3
    assert len([s for s in job["steps"] if "--splits" in s.get("run", "")]) == len(suites)
    for run, name in suites:
        assert run.index(f"cp .live_durations {name}\n") < run.index("uv run pytest")
        assert "--splits ${{ strategy.job-total }} --group " in run
        script = run[run.index("cp .live_durations") : run.index(" --splitting-algorithm")]
        script = script.replace("cp .live_durations", "# ").replace("uv run pytest", "echo")
        groups = [
            subprocess.run(
                ["bash", "-c", _on_shard(script, shard, len(shards))],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split()[-1]
            for shard in shards
        ]
        assert sorted(map(int, groups)) == shards


def _on_shard(script: str, shard: int, total: int) -> str:
    script = script.replace("${{ matrix.shard }}", str(shard))
    script = script.replace("${{ strategy.job-total }}", str(total))
    assert "${{" not in script
    return script


def _needs(passed: str, **results: str) -> dict:
    needs = {
        name: {"result": results.get(name, "success"), "outputs": {}}
        for name in _JOBS[_CI]["needs"]
    }
    # The rule ignores the lookup's result, whatever `continue-on-error` left.
    needs[_LOOKUP] = {"result": "failure", "outputs": {"passed": passed}}
    return needs


_ON_RECORD = dict.fromkeys(set(_JOBS[_CI]["needs"]) - {_LOOKUP, "test"}, "skipped")


@pytest.mark.skipif(shutil.which("jq") is None, reason="the rule runs under jq, as on the runner")
@pytest.mark.parametrize(
    ("needs", "code"),
    [
        (_needs("false"), 0),
        (_needs(""), 0),
        (_needs("true", **_ON_RECORD), 0),
        (_needs("false", docker="failure"), 1),
        (_needs("false", **{"workflow-lint": "cancelled"}), 1),
        (_needs("false", lint="skipped"), 1),
        (_needs("", **_ON_RECORD), 1),
        (_needs("true", **{**_ON_RECORD, "test": "failure"}), 1),
    ],
    ids=[
        "all-passed",
        "lookup-failed-all-passed",
        "record",
        "failure",
        "cancelled",
        "skipped-without-record",
        "skipped-after-failed-lookup",
        "record-but-test-failed",
    ],
)
def test_ci_passes_when_every_job_passed_or_skipped_on_a_record(needs: dict, code: int):
    step = _JOBS[_CI]["steps"][0]
    assert step["env"] == {"NEEDS": "${{ toJSON(needs) }}"}

    done = subprocess.run(
        ["bash", "-c", step["run"]],
        env={**os.environ, "NEEDS": json.dumps(needs)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == code, done.stdout + done.stderr


def test_contract_history_is_checked_on_both_ci_paths():
    for job, cached in (("test-extras", False), ("test", True)):
        steps = _JOBS[job]["steps"]
        (step,) = [s for s in steps if "validate_all.sh" in s.get("run", "")]
        assert (
            step["env"]["BASE"]
            == "${{ github.event.pull_request.base.sha || github.event.before }}"
        )
        assert 'contract/tools/validate_all.sh "$BASE"' in step["run"]
        assert ("--registry-only" in step["run"]) is cached
        assert "invariants" in step["name"]
        checkout = next(s for s in steps if s.get("uses", "").startswith("actions/checkout@"))
        if cached:
            assert step["if"] == checkout["if"] == "needs.passed-tree.outputs.passed == 'true'"
        else:
            assert "if" not in step
        assert checkout["with"]["fetch-depth"] == 0


def test_every_shard_has_the_history_the_rollback_tests_read():
    (checkout,) = [
        s for s in _JOBS["test-shard"]["steps"] if s.get("uses", "").startswith("actions/checkout@")
    ]
    assert checkout["with"]["fetch-depth"] == 0


def test_no_extras_step_reads_the_matrix():
    """`test-extras` has no matrix, so a matrix condition would skip the step and pass the job."""
    job = _JOBS["test-extras"]
    assert "strategy" not in job
    assert [step for step in job["steps"] if "matrix." in json.dumps(step)] == []


def test_no_workflow_or_script_weakens_the_served_answer_check():
    """`DFO_V2_CONFORMANCE` set to `off` or `report` is for local runs only."""
    root = _WORKFLOW_PATH.parents[2]
    listed = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            ".github",
            "deploy",
            "scripts",
            "contract/tools",
            "justfile",
            "Dockerfile",
            "pyproject.toml",
        ],
        cwd=root,
        capture_output=True,
        check=True,
    )
    paths = [root / name for name in listed.stdout.decode().split("\0") if name]
    assert _WORKFLOW_PATH in paths
    setting = re.compile(rb"DFO_V2_CONFORMANCE\b")
    assert [str(p) for p in paths if p.is_file() and setting.search(p.read_bytes())] == []


@pytest.mark.parametrize(
    ("event_name", "base_ref", "looks"),
    [
        ("push", "", True),
        ("pull_request", "dev", True),
        ("pull_request", "main", False),
        ("pull_request", "v2", False),
    ],
)
def test_a_pull_request_into_another_branch_than_dev_looks_for_no_record(
    event_name: str, base_ref: str, looks: bool
) -> None:
    (lookup,) = [step for step in _JOBS[_LOOKUP]["steps"] if step.get("id") == "lookup"]
    values = {
        "github.event.repository.default_branch": "dev",
        "github.event_name": event_name,
        "github.base_ref": base_ref,
    }
    condition = lookup["if"].replace("||", "or").replace("&&", "and")
    for name, value in values.items():
        condition = condition.replace(name, repr(value))
    assert eval(condition, {"__builtins__": {}}) is looks


@pytest.mark.parametrize(
    ("event_name", "base_ref", "attempt", "passed", "shards", "records"),
    [
        ("push", "", 1, "false", "success", True),
        ("pull_request", "dev", 1, "false", "success", True),
        # A pull request into v2 looks for no record, so the output is empty.
        ("pull_request", "v2", 1, "", "success", True),
        ("pull_request", "v2", 2, "", "success", False),
        ("pull_request", "v2", 1, "", "failure", False),
        ("pull_request", "main", 1, "", "success", False),
        ("pull_request", "feat/x", 1, "", "success", False),
        ("push", "", 1, "true", "success", False),
    ],
)
def test_a_first_run_into_dev_or_v2_whose_jobs_passed_writes_a_record(
    event_name: str, base_ref: str, attempt: int, passed: str, shards: str, records: bool
) -> None:
    condition = _JOBS[_RECORD]["if"].replace("||", "or").replace("&&", "and")
    values = {
        "github.run_attempt": attempt,
        "github.event_name": event_name,
        "github.base_ref": base_ref,
        "needs.passed-tree.outputs.passed": passed,
        "needs.test-shard.result": shards,
    }
    for name, value in values.items():
        condition = condition.replace(name, repr(value))
    condition = re.sub(r"needs\.[\w-]+\.result", repr("success"), condition)
    assert eval(" ".join(condition.split()), {"__builtins__": {}}) is records
