"""Check the eval-gate triggers, jobs and verdict without running an evaluation.

The gate runs when a non-draft PR is opened or reopened, when a draft is marked ready,
and when eval-request.yml dispatches it for the `run-eval` label. A push or a label
event never starts it: a run that skipped its jobs would replace the failed check on a
commit with a skipped one, which GitHub counts as satisfied; ci.yml records the same
hazard. The eval is advisory: the verdict job fails only when the eval could not judge
the PR, and the comment job posts the report as one sticky PR comment. A run that judged
the PR records it as an `eval-judged-<scope>-<head>-<base>` artifact, and a later run for
the same head and base at a scope that record covers skips the eval. The verdict's
combining step, the judgement lookup and the comment job's shell steps run here under
bash, with `gh` stubbed.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_WORKFLOW_PATH = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "eval-gate.yml"
_WORKFLOW = yaml.safe_load(_WORKFLOW_PATH.read_text())
# PyYAML reads the bare `on` key as boolean true.
_TRIGGERS = _WORKFLOW[True]
_REQUEST = yaml.safe_load((_WORKFLOW_PATH.parent / "eval-request.yml").read_text())
# The eval needs the repository's secrets, which a fork PR does not receive. A
# dispatched run has no pull_request payload and passes this clause.
_NOT_FORK = "github.event.pull_request.head.repo.fork != true"
# Every job skips on a draft; a dispatched run has no pull_request payload.
_NOT_DRAFT = "github.event.pull_request.draft != true"
_PR_NUMBER = "github.event.pull_request.number || inputs.pr"
# A run that found an earlier judgement of the same head and base skips these jobs.
_NOT_JUDGED = "needs.changes.outputs.judged != 'true'"


def _clauses(condition: str) -> set[str]:
    """Split a job's ``if`` into its top-level ``&&`` clauses."""
    return {clause.strip() for clause in condition.split("&&")}


def test_a_push_to_a_main_pr_starts_the_gate_and_a_label_does_not():
    pull_request = set(_TRIGGERS["pull_request"]["types"])

    assert set(_TRIGGERS) == {"pull_request", "workflow_dispatch"}
    assert _TRIGGERS["pull_request"]["branches"] == ["main"]
    assert "synchronize" in pull_request
    assert {"labeled", "edited"}.isdisjoint(pull_request)
    assert "ready_for_review" in pull_request
    pr_input = _TRIGGERS["workflow_dispatch"]["inputs"]["pr"]
    assert pr_input["required"] is True and pr_input["type"] == "number"


def test_runs_for_one_pr_share_one_group_on_either_trigger_and_a_native_run_has_its_own():
    assert _WORKFLOW["env"]["PR_NUMBER"] == f"${{{{ {_PR_NUMBER} }}}}"
    assert _WORKFLOW["concurrency"]["group"] == (
        f"eval-gate-${{{{ inputs.native_v2 && 'v2-' || '' }}}}${{{{ {_PR_NUMBER} }}}}"
    )
    assert _WORKFLOW["concurrency"]["cancel-in-progress"] is True
    assert "github.event.pull_request.number" not in yaml.safe_dump(_WORKFLOW["jobs"])


def test_every_job_skips_on_a_draft():
    """A pull_request run on a draft skips every job, the verdict included."""
    for name, job in _WORKFLOW["jobs"].items():
        assert _NOT_DRAFT in _clauses(job["if"]), name


def test_every_job_skips_on_a_fork_pr():
    """A fork PR gets no secrets, so the eval would fail on credentials it cannot read."""
    for name, job in _WORKFLOW["jobs"].items():
        assert _NOT_FORK in _clauses(job["if"]), name


def test_a_dispatched_run_evaluates_the_merge_of_the_head_it_reports_on():
    changes_checkout = _steps("changes")[0]
    run_checkout = _steps("run")[0]
    check = next(step for step in _steps("changes") if step.get("id") == "merge")

    assert "refs/pull/{0}/merge" in changes_checkout["with"]["ref"]
    assert "workflow_dispatch" in changes_checkout["with"]["ref"]
    assert run_checkout["with"]["ref"] == "${{ needs.changes.outputs.merge }}"
    assert _WORKFLOW["jobs"]["changes"]["outputs"]["merge"] == "${{ steps.merge.outputs.sha }}"
    assert check["env"]["HEAD_SHA"] == "${{ github.event.pull_request.head.sha || github.sha }}"
    assert all(step["with"]["fetch-depth"] == 2 for step in (changes_checkout, run_checkout))


def _merge_repo(tmp_path: Path) -> tuple[Path, str, str]:
    """Build a repo whose HEAD merges a branch into its base; return it, the merged
    branch tip, and the base tip."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
        return done.stdout.strip()

    git("init", "-q", "-b", "base")
    git("commit", "-q", "--allow-empty", "-m", "base")
    # Not "head": on a case-insensitive filesystem that branch shadows HEAD.
    git("checkout", "-q", "-b", "topic")
    git("commit", "-q", "--allow-empty", "-m", "head")
    head = git("rev-parse", "HEAD")
    git("checkout", "-q", "base")
    git("commit", "-q", "--allow-empty", "-m", "base 2")
    base = git("rev-parse", "HEAD")
    git("merge", "-q", "--no-ff", "-m", "merge", "topic")
    return repo, head, base


def _check_merge(repo: Path, head_sha: str, script: str) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "HEAD_SHA": head_sha,
        "PR_NUMBER": "7",
        "GITHUB_OUTPUT": str(repo.parent / "output"),
    }
    return subprocess.run(
        ["bash", "-c", script], cwd=repo, env=env, capture_output=True, text=True, check=False
    )


def test_the_merge_check_refuses_a_merge_ref_that_does_not_merge_the_head(tmp_path):
    script = next(step for step in _steps("changes") if step.get("id") == "merge")["run"]
    repo, head, base = _merge_repo(tmp_path)

    assert _check_merge(repo, head, script).returncode == 0
    assert (tmp_path / "output").read_text().startswith("sha=")
    stale = _check_merge(repo, base, script)
    assert stale.returncode == 1
    assert "::error::refs/pull/7/merge merges" in stale.stdout


def test_eval_request_dispatches_only_for_its_labels_on_an_open_same_repo_pr():
    triggers = _REQUEST[True]
    jobs = _REQUEST["jobs"]
    (job,) = jobs.values()

    assert triggers["pull_request"]["types"] == ["labeled"]
    assert _clauses(job["if"]) == {
        "(github.event.label.name == 'run-eval' || github.event.label.name == 'run-eval-full')",
        "github.event.pull_request.state == 'open'",
        "github.event.pull_request.head.repo.full_name == github.repository",
    }
    assert job["name"] != _WORKFLOW["jobs"]["verdict"]["name"]
    assert job["permissions"] == {"actions": "write", "pull-requests": "write"}
    (step,) = job["steps"]
    assert step["env"]["GH_TOKEN"] == "${{ github.token }}"
    assert step["env"]["HEAD_REF"] == "${{ github.event.pull_request.head.ref }}"
    assert step["env"]["LABEL"] == "${{ github.event.label.name }}"


def _run_request_step(tmp_path, label: str, *, gh_exit: int = 0) -> subprocess.CompletedProcess:
    """Run the dispatch step under bash with `gh` stubbed to log its arguments."""
    (step,) = next(iter(_REQUEST["jobs"].values()))["steps"]
    calls = tmp_path / "calls"
    stub = tmp_path / "bin" / "gh"
    stub.parent.mkdir()
    stub.write_text(f'#!/usr/bin/env bash\necho "$*" >> {calls}\nexit {gh_exit}\n')
    stub.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{stub.parent}:{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "PR_NUMBER": "7",
        "HEAD_REF": "feat/x",
        "LABEL": label,
    }
    return subprocess.run(["bash", "-c", step["run"]], env=env, capture_output=True, text=True)


@pytest.mark.parametrize(
    ("label", "inputs"), [("run-eval", "-f pr=7"), ("run-eval-full", "-f pr=7 -f scope=full")]
)
def test_eval_request_dispatches_the_label_s_scope_then_removes_the_label(tmp_path, label, inputs):
    """A core run sends no scope, so a head branch whose gate lacks the input still runs."""
    assert _run_request_step(tmp_path, label).returncode == 0

    dispatch, delete = (tmp_path / "calls").read_text().splitlines()
    assert dispatch == f"workflow run eval-gate.yml --repo owner/repo --ref feat/x {inputs}"
    assert delete == f"api --method DELETE repos/owner/repo/issues/7/labels/{label}"


def test_a_refused_full_dispatch_keeps_the_label_and_says_to_merge_dev(tmp_path):
    result = _run_request_step(tmp_path, "run-eval-full", gh_exit=1)

    assert result.returncode == 1
    assert "merge dev into it, then remove and re-add run-eval-full." in result.stdout
    assert len((tmp_path / "calls").read_text().splitlines()) == 1


def test_the_gate_runs_the_core_tier_unless_a_dispatch_asks_for_every_case():
    scope = _TRIGGERS["workflow_dispatch"]["inputs"]["scope"]
    assert scope["type"] == "choice" and scope["options"] == ["core", "full"]
    assert scope["default"] == "core"
    assert _WORKFLOW["env"]["EVAL_SCOPE"] == "${{ inputs.scope || 'core' }}"
    run = next(
        step["run"] for step in _WORKFLOW["jobs"]["run"]["steps"] if step.get("id") == "eval"
    )
    assert "core) tier_args=(--tier core) ;;" in run
    assert "full) tier_args=() ;;" in run
    assert '"${tier_args[@]}"' in run[run.index("scripts/eval_paired.py") :]


def test_a_head_app_that_died_during_the_run_fails_the_run_job():
    """After the driver, a dead head app exits 1, which no label releases; a dead base
    app only warns, so the driver's code stands."""
    run = next(
        step["run"] for step in _WORKFLOW["jobs"]["run"]["steps"] if step.get("id") == "eval"
    )
    after_driver = run[run.index("scripts/eval_paired.py") :]
    head_branch = after_driver.split('kill -0 "$head_pid"')[1].split("\nfi\n")[0]
    base_branch = after_driver.split('kill -0 "$base_pid"')[1].split("\nfi\n")[0]

    assert re.search(r"^\s*exit 1$", head_branch, re.M)
    assert not re.search(r"^\s*exit\b", base_branch, re.M)
    assert after_driver.index('kill -0 "$base_pid"') < after_driver.index('case "$rc"')


def _steps(job: str) -> list[dict]:
    return _WORKFLOW["jobs"][job]["steps"]


def test_no_job_reads_or_removes_an_override_label():
    """The eval is advisory, so no label releases it and no job clears one."""
    assert "reset" not in _WORKFLOW["jobs"]
    assert "eval-override" not in _WORKFLOW_PATH.read_text()


def test_each_side_has_its_own_resolvekit_cache_with_no_fallback_key():
    caches = {
        step["with"]["path"]: step["with"]
        for step in _steps("run")
        if str(step.get("uses", "")).startswith("actions/cache")
    }

    assert len(caches) == 2
    assert all("restore-keys" not in spec for spec in caches.values())
    assert len({spec["key"] for spec in caches.values()}) == 2
    run = next(step["run"] for step in _steps("run") if step.get("id") == "eval")
    launches = re.findall(r'RESOLVEKIT_CACHE_DIR="(\$\w+)"', run)
    assert launches == ["$HEAD_RESOLVEKIT_DIR", "$BASE_RESOLVEKIT_DIR"] * 2


def test_each_side_checks_and_replays_its_readings_under_its_own_release():
    """`reader_bank` judges a reading against `GRAPH_RELEASE_URI`, which the staging sets for
    head; each command of the base tree names base's."""
    run = next(step["run"] for step in _steps("run") if step.get("id") == "eval")
    checks = re.findall(r"^.*\n.*coverage --queries.*$", run, re.M)
    base_replay = run[: run.index('replay "$BASE_PARSER_PORT" base')].rsplit("(cd ", 1)[1]
    base_release = 'GRAPH_RELEASE_URI="$BASE_GRAPH_RELEASE_URI"'

    assert len(checks) == 2
    assert run.index('export "$name=$uri"') < run.index("coverage --queries")
    assert [base_release in check for check in checks] == [False, True]
    assert base_release in base_replay


def test_each_side_serves_datasets_from_a_database_its_own_tree_migrated():
    """The members door the checks read is on the Datasets surface, so both apps mount it,
    each on its own database, and neither counts as started until it serves."""
    step = next(step for step in _steps("run") if step.get("id") == "eval")
    run = step["run"]
    migrated = re.findall(r"migrate (datasets_\w+)", run)
    served = re.findall(r"DATASET_STORE_DATABASE=(datasets_\w+)", run)

    assert step["env"]["DFO_DATASETS_SURFACE"] == "1"
    assert "postgres" in _WORKFLOW["jobs"]["run"]["services"]
    assert migrated == ["datasets_head", "datasets_base"]
    assert served == ["datasets_head", "datasets_base"] * 2
    assert run.index('cd "$BASE_DIR" && migrate datasets_base') > 0
    assert "/api/datasets/healthz" in run.split("wait_for_app() {")[1].split("\n}")[0]


def test_native_gate_is_opt_in_and_observes_each_local_parser():
    native = _TRIGGERS["workflow_dispatch"]["inputs"]["native_v2"]
    assert native["default"] is False
    step = next(step for step in _steps("run") if step.get("id") == "eval")
    run = step["run"]
    assert '"$driver_dir/eval_v2_app.py" --port "$HEAD_PORT"' in run
    assert '"$driver_dir/eval_v2_app.py" --port "$BASE_PORT"' in run
    assert '"$driver_dir/eval_reader_server.py"' in run
    assert '"$driver_dir/eval_reader_control.py"' in run
    assert 'EVAL_SELECTED_CHECKOUT="$PWD" PYTHONPATH="$PWD/src:$PWD"' in run
    assert 'HEAD_PARSER_OBSERVER_URL="http://127.0.0.1:$HEAD_PARSER_PORT"' in run
    assert 'BASE_PARSER_OBSERVER_URL="http://127.0.0.1:$BASE_PARSER_PORT"' in run
    assert "RECORDS_PRINCIPAL=eval-records-ci-only" in run
    assert "DATASETS_FIRST_PARTY_PRINCIPAL=eval-first-party-ci-only" in run
    assert '--api-version "$EVAL_API_VERSION"' in run
    identity = run.index("export DFO_V2_IDENTITY=true")
    assert identity < run.index('"$driver_dir/eval_v2_app.py" --port "$HEAD_PORT"')
    assert identity < run.index('"$driver_dir/eval_v2_app.py" --port "$BASE_PORT"')
    start = run[run.index("wait_for_app() {") : run.index("# A head that does not serve")]
    assert start.index('/v2"') < start.index('--check-reads --port "$1"')


def test_no_eval_workflow_persists_checkout_credentials():
    workflows = sorted(_WORKFLOW_PATH.parent.glob("eval-*.yml"))
    checkouts = [
        step
        for path in workflows
        for job in yaml.safe_load(path.read_text())["jobs"].values()
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout")
    ]

    # eval-gate.yml checks out in its changes, run and report jobs.
    assert len(workflows) == 4 and len(checkouts) == 5
    assert all(step["with"]["persist-credentials"] is False for step in checkouts)


def test_a_pr_that_changes_the_eval_says_so_in_the_summary():
    note = next(step for step in _steps("changes") if "eval itself" in step.get("run", ""))

    assert "GITHUB_STEP_SUMMARY" in note["run"]
    assert "src/search/eval/" in note["run"]


def test_eval_workflows_authenticate_with_repository_secrets():
    """A pull request job cannot read the `dev` environment's WIF_PROVIDER and WIF_SA."""
    for name in ("eval-gate.yml", "eval-nightly.yml"):
        text = (_WORKFLOW_PATH.parent / name).read_text()
        assert "secrets.EVAL_WIF_PROVIDER" in text and "secrets.EVAL_WIF_SA" in text
        assert not re.search(r"secrets\.WIF_(PROVIDER|SA)", text)


def test_one_changes_job_gates_a_matrix_of_shards_that_do_not_cancel_each_other():
    jobs = _WORKFLOW["jobs"]
    run = jobs["run"]

    assert _clauses(jobs["changes"]["if"]) == {_NOT_DRAFT, _NOT_FORK}
    assert set(jobs["changes"]["outputs"]) == {
        "eval",
        "merge",
        "base",
        "judged",
        "judged_run",
        "shards",
    }
    assert run["needs"] == "changes"
    assert _clauses(run["if"]) == {
        "needs.changes.outputs.eval == 'true'",
        _NOT_JUDGED,
        _NOT_DRAFT,
        _NOT_FORK,
    }
    assert run["strategy"]["fail-fast"] is False
    assert run["strategy"]["matrix"]["shard"] == "${{ fromJSON(needs.changes.outputs.shards) }}"
    assert "matrix.shard" in run["name"]
    assert not any("steps.filter" in str(step.get("if", "")) for step in _steps("run"))


def test_the_matrix_numbers_the_shards_from_1_and_labels_them_by_the_same_number(tmp_path):
    step = next(step for step in _steps("changes") if step.get("id") == "shards")
    output = tmp_path / "output"
    env = {**os.environ, "EVAL_SHARDS": "4", "GITHUB_OUTPUT": str(output)}

    subprocess.run(["bash", "-c", step["run"]], env=env, check=True)

    shards = json.loads(output.read_text().removeprefix("shards="))
    assert [(s["index"], s["label"]) for s in shards] == [(k, f"{k}/4") for k in range(1, 5)]


def test_each_shard_runs_its_own_slice_and_uploads_its_code_under_its_index():
    eval_step = next(step for step in _steps("run") if step.get("id") == "eval")
    upload = next(
        step for step in _steps("run") if str(step.get("uses", "")).startswith("actions/upload")
    )

    assert eval_step["env"]["SHARD"] == "${{ matrix.shard.index }}"
    assert '--shard "$SHARD/$EVAL_SHARDS"' in eval_step["run"]
    assert '--concurrency "$EVAL_CONCURRENCY"' in eval_step["run"]
    assert upload["with"]["name"] == "eval-gate-${{ matrix.shard.index }}"
    assert upload["if"] == "always()"
    # A re-run of a failed shard uploads the same name again in the same run.
    assert upload["with"]["overwrite"] is True
    # A reader bank that does not cover the base app, a base tree that cannot replay its
    # fallback, no deployed build, base migrations that did not apply, a base parser
    # replay or app that did not serve, a reading the base app asked for that the bank
    # lacks, a failed parser counter control, resubmits that did not register in the base
    # database, and the driver's own code (0 or 1, and 3).
    assert eval_step["run"].count('> "$out/code"') == 12
    assert "GITHUB_OUTPUT" not in eval_step["run"]


def test_the_verdict_job_keeps_its_name_and_waits_for_every_job():
    verdict = _WORKFLOW["jobs"]["verdict"]

    # A native run must not report the v1 check, even as a skipped one.
    assert verdict["name"] == "${{ inputs.native_v2 && 'Eval gate (v2)' || 'Eval gate' }}"
    assert set(verdict["needs"]) == {"changes", "run"}
    # Not always(): a run a newer one cancelled leaves no failed check behind.
    assert _clauses(verdict["if"]) == {"!cancelled()", _NOT_DRAFT, _NOT_FORK}
    assert verdict["permissions"] == {}
    download = next(
        step
        for step in verdict["steps"]
        if str(step.get("uses", "")).startswith("actions/download")
    )
    assert download["with"]["pattern"] == "eval-gate-[0-9]*"


def _combine(tmp_path: Path, codes: list[str | None], *, api_version: str = "1") -> tuple[int, str]:
    """Run the verdict job's combining step on shard directories holding ``codes``; None
    is a shard that wrote no code."""
    step = next(step for step in _steps("verdict") if "every shard judged" in step["name"])
    shards = tmp_path / "shards"
    for index, code in enumerate(codes, start=1):
        (shards / f"eval-gate-{index}").mkdir(parents=True)
        if code is not None:
            (shards / f"eval-gate-{index}" / "code").write_text(f"{code}\n")
    env = {
        **os.environ,
        "EVAL_SHARDS": str(len(codes)),
        "EVAL_API_VERSION": api_version,
        "SHARDS_DIR": str(shards),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
    }
    done = subprocess.run(
        ["bash", "-c", step["run"]], env=env, capture_output=True, text=True, check=False
    )
    return done.returncode, done.stdout


@pytest.mark.parametrize(
    ("codes", "message"),
    [
        (["0", "0", "0", "0"], None),
        (["0", "1", "0", "0"], None),
        (["0", "3", "0", "0"], "Eval exited 3"),
        (["3", "1", "0", "1"], "Eval exited 3"),
        (["0", None, "0", "0"], "Shard 2 wrote no exit code"),
        (["0", "2", "0", "0"], "Shard 2 wrote the code '2'"),
    ],
    ids=[
        "all pass",
        "a regression",
        "any infra",
        "infra outranks a regression",
        "missing code",
        "crash code",
    ],
)
def test_the_verdict_fails_only_when_the_eval_could_not_judge(tmp_path, codes, message):
    returncode, out = _combine(tmp_path, codes)

    assert returncode == (0 if message is None else 1)
    if message is not None:
        assert f"::error::{message}" in out


@pytest.mark.parametrize(
    ("api_version", "where"), [("1", "PR comment"), ("2", "Eval run summaries")]
)
def test_a_regression_is_a_notice_that_does_not_block(tmp_path, api_version, where):
    returncode, out = _combine(tmp_path, ["0", "1"], api_version=api_version)

    assert returncode == 0
    assert f"::notice::The eval found something to review; see the {where}." in out
    assert "regression" not in out


def test_each_shard_that_could_not_judge_names_its_reason():
    run = next(step["run"] for step in _steps("run") if step.get("id") == "eval")
    reasons = re.findall(r'echo (\w+) > "\$out/reason"', run)

    assert reasons == [
        "infra",  # staging found no deployed build
        "head_crash",  # head could not rebuild the DFO layer
        "crash",  # staging failed otherwise
        "head_crash",  # the reader bank does not cover the head app's readings
        "infra",  # the reader bank does not cover the base app's readings
        "infra",  # the base tree cannot replay its fallback
        "head_crash",  # head migrations
        "infra",  # base migrations
        "head_crash",  # resubmits did not register in the head database
        "infra",  # resubmits did not register in the base database
        "head_crash",  # head parser replay did not serve
        "infra",  # base parser replay did not serve
        "infra",  # the base tree cannot replay its parser
        "infra",  # a parser control or its counter failed
        "head_crash",  # head app did not serve
        "infra",  # base app did not serve
        "head_crash",  # head app died during the run
        "head_crash",  # the reader bank lacks a reading the head asked for
        "infra",  # the reader bank lacks a reading the base asked for
        "infra",  # driver exited 3
        "crash",  # driver crashed
    ]


def test_the_report_job_runs_after_a_failed_shard_but_not_after_a_cancel():
    report = _WORKFLOW["jobs"]["report"]

    assert set(report["needs"]) == {"changes", "run"}
    assert _clauses(report["if"]) == {
        "!cancelled()",
        "needs.changes.outputs.eval == 'true'",
        _NOT_JUDGED,
        _NOT_DRAFT,
        _NOT_FORK,
    }
    assert report["permissions"] == {"contents": "read"}
    assert report["steps"][0]["with"]["ref"] == "${{ needs.changes.outputs.merge }}"


def test_the_report_job_renders_every_shard_and_uploads_one_comment():
    steps = _steps("report")
    download = next(s for s in steps if str(s.get("uses", "")).startswith("actions/download"))
    upload = next(s for s in steps if str(s.get("uses", "")).startswith("actions/upload"))
    render = next(s for s in steps if "search.eval.summary pr-comment" in s.get("run", ""))

    assert download["with"]["pattern"] == "eval-gate-[0-9]*"
    assert '--shards "$EVAL_SHARDS"' in render["run"]
    assert '--run-url "$RUN_URL"' in render["run"]
    assert '--head-sha "$RUN_HEAD_SHA"' in render["run"]
    assert render["env"]["RUN_HEAD_SHA"] == (
        "${{ github.event.pull_request.head.sha || github.sha }}"
    )
    assert "GITHUB_STEP_SUMMARY" in render["run"]
    assert upload["with"]["name"] == "eval-comment"
    assert upload["with"]["overwrite"] is True


def test_the_comment_job_writes_comments_and_runs_no_pr_code():
    comment = _WORKFLOW["jobs"]["comment"]

    assert set(comment["needs"]) == {"changes", "report", "verdict"}
    assert _clauses(comment["if"]) == {
        "!cancelled()",
        "!inputs.native_v2",
        _NOT_JUDGED,
        _NOT_DRAFT,
        _NOT_FORK,
    }
    assert comment["permissions"] == {"pull-requests": "write"}
    uses = [str(step["uses"]) for step in comment["steps"] if "uses" in step]
    assert uses and all(use.startswith("actions/download-artifact") for use in uses)
    # Untrusted values reach the shell through env, never through an inline expression.
    assert not any("${{" in step.get("run", "") for step in comment["steps"])


def test_the_comment_job_sends_the_body_as_a_file_from_its_own_bot_comment():
    post = next(s for s in _steps("comment") if s["name"].startswith("Post"))["run"]

    assert 'user.login == "github-actions[bot]"' in post
    assert 'startswith("<!-- eval-gate-report")' in post
    assert "gh api --paginate" in post
    assert post.count('-F "body=@$body"') == 2


def _gh_stub(tmp_path: Path, *, head_sha: str = "abc", comments: str = "") -> Path:
    """Write a ``gh`` that logs its arguments, prints ``head_sha`` for the pulls call
    and ``comments`` (ids) for the comments listing."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    log = tmp_path / "gh.log"
    gh.write_text(
        "#!/bin/bash\n"
        f'echo "$*" >> "{log}"\n'
        'case "$*" in\n'
        f'  *"/pulls/"*) echo "{head_sha}" ;;\n'
        f'  *"--paginate"*) printf "%s" "{comments}" ;;\n'
        "esac\n"
    )
    gh.chmod(0o755)
    return bin_dir


def _run_comment_step(
    tmp_path: Path, name: str, bin_dir: Path, **env: str
) -> subprocess.CompletedProcess:
    step = next(s for s in _steps("comment") if s["name"].startswith(name))
    full = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "PR_NUMBER": "7",
        "REPO": "o/r",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        **env,
    }
    return subprocess.run(
        ["bash", "-c", step["run"]], env=full, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(("pr_head", "current"), [("abc", "true"), ("def", "false")])
def test_the_sha_guard_skips_a_run_for_an_older_head(tmp_path, pr_head, current):
    guard = next(s for s in _steps("comment") if s.get("id") == "guard")
    assert guard["env"]["RUN_HEAD_SHA"] == "${{ github.event.pull_request.head.sha || github.sha }}"
    assert all(s["if"] == "steps.guard.outputs.current == 'true'" for s in _steps("comment")[1:])

    done = _run_comment_step(
        tmp_path, "Check this run", _gh_stub(tmp_path, head_sha=pr_head), RUN_HEAD_SHA="abc"
    )

    assert done.returncode == 0
    assert (tmp_path / "output").read_text() == f"current={current}\n"


def _post(
    tmp_path: Path, *, report: str | None, existing: str = "", **env: str
) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run the post step with an optional report file and existing comment id; return
    the result and the ``gh`` calls."""
    report_path = tmp_path / "comment.md"
    if report is not None:
        report_path.write_text(report)
    defaults = {
        "RUN_HEAD_SHA": "abc",
        "REPORT": str(report_path),
        "BODY": str(tmp_path / "body.md"),
        "CHANGES": "success",
        "EVAL": "true",
        "REPORT_RESULT": "success",
        "RUN_URL": "https://example.invalid/run",
    }
    done = _run_comment_step(
        tmp_path, "Post", _gh_stub(tmp_path, comments=existing), **{**defaults, **env}
    )
    log = tmp_path / "gh.log"
    return done, log.read_text().splitlines() if log.exists() else []


def test_a_report_updates_the_existing_comment(tmp_path):
    done, calls = _post(
        tmp_path, report="<!-- eval-gate-report head=abc -->\nbody $(x)\n", existing="11"
    )

    assert done.returncode == 0, done.stderr
    assert (
        calls[-1]
        == f"api --method PATCH repos/o/r/issues/comments/11 -F body=@{tmp_path / 'comment.md'}"
    )


def test_a_report_deletes_every_later_marker_comment(tmp_path):
    done, calls = _post(
        tmp_path, report="<!-- eval-gate-report head=abc -->\nbody\n", existing="11\n12\n13"
    )

    assert done.returncode == 0, done.stderr
    assert calls[1:] == [
        f"api --method PATCH repos/o/r/issues/comments/11 -F body=@{tmp_path / 'comment.md'}",
        "api --method DELETE repos/o/r/issues/comments/12",
        "api --method DELETE repos/o/r/issues/comments/13",
    ]


def test_a_report_without_the_marker_posts_the_fallback(tmp_path):
    done, calls = _post(tmp_path, report="hello\n", REPORT_RESULT="success")

    assert done.returncode == 0, done.stderr
    assert (
        calls[-1]
        == f"api --method POST repos/o/r/issues/7/comments -F body=@{tmp_path / 'body.md'}"
    )
    body = (tmp_path / "body.md").read_text()
    assert body.startswith("<!-- eval-gate-report head=abc -->\n")
    assert "did not complete" in body and "https://example.invalid/run" in body


def test_no_eval_needed_edits_an_existing_comment_but_never_creates_one(tmp_path):
    fresh, edit = tmp_path / "fresh", tmp_path / "edit"
    fresh.mkdir()
    edit.mkdir()

    done, calls = _post(fresh, report=None, EVAL="false")
    assert done.returncode == 0, done.stderr
    assert not any("PATCH" in call or "POST" in call for call in calls)

    done, calls = _post(edit, report=None, existing="11", EVAL="false")
    assert done.returncode == 0, done.stderr
    assert "PATCH repos/o/r/issues/comments/11" in calls[-1]
    assert "Skipped: no eval-relevant changes" in (edit / "body.md").read_text()


def test_a_failed_change_check_posts_did_not_complete(tmp_path):
    done, calls = _post(tmp_path, report=None, CHANGES="failure", EVAL="", REPORT_RESULT="skipped")

    assert done.returncode == 0, done.stderr
    assert "POST repos/o/r/issues/7/comments" in calls[-1]
    body = (tmp_path / "body.md").read_text()
    assert "did not complete" in body
    assert "change detection failed, often a stale merge ref" in body
    assert "add the run-eval label again" in body
    assert "skipped" not in body


@pytest.mark.parametrize(
    ("codes", "code"),
    [(["0", "0"], "0"), (["0", "1"], "1"), (["1", "3"], "3"), (["0", None], None)],
    ids=["judged clean", "judged a regression", "infra", "missing code"],
)
def test_only_a_run_that_judged_records_its_judgement(tmp_path, codes, code):
    """The record steps run on the combined code 0 or 1, which the combining step
    outputs; a shard that wrote no code leaves no combined code."""
    _combine(tmp_path, codes)
    output = tmp_path / "output"
    lines = output.read_text().splitlines() if output.exists() else []
    write, upload = (s for s in _steps("verdict") if "judgement record" in s["name"])

    assert lines == ([] if code is None else [f"code={code}"])
    on_judged = "steps.combine.outputs.code == '0' || steps.combine.outputs.code == '1'"
    assert write["if"] == upload["if"] == on_judged
    assert _WORKFLOW["env"]["JUDGED_RECORD"] == (
        "${{ inputs.native_v2 && 'eval-judged-v2' || 'eval-judged' }}"
    )
    assert upload["with"]["name"] == (
        "${{ env.JUDGED_RECORD }}-${{ env.EVAL_SCOPE }}-"
        "${{ github.event.pull_request.head.sha || github.sha }}-"
        "${{ needs.changes.outputs.base }}"
    )
    assert '--argjson api_version "$EVAL_API_VERSION"' in write["run"]
    assert "api_version: $api_version" in write["run"]
    assert upload["with"]["retention-days"] == 30
    assert upload["with"]["overwrite"] is True


def _lookup(
    tmp_path: Path,
    scope: str,
    records: list[str],
    *,
    prefix: str = "eval-judged",
    force: str = "false",
) -> tuple[dict[str, str], list[str]]:
    """Run the changes job's judgement lookup with ``records`` (artifact names) on file;
    return its outputs and the ``gh`` calls."""
    step = next(s for s in _steps("changes") if s.get("id") == "judged")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "gh.log"
    names = " ".join(records)
    # Prints the run id 42 for an artifact on file, and nothing otherwise, as the
    # lookup's --jq filter does.
    (bin_dir / "gh").write_text(
        "#!/bin/bash\n"
        f'echo "$*" >> "{log}"\n'
        'name="${2#*name=}"\n'
        f'for record in {names}; do [ "$record" = "$name" ] && echo 42; done\n'
        "exit 0\n"
    )
    (bin_dir / "gh").chmod(0o755)
    output = tmp_path / "output"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "EVAL_SCOPE": scope,
        "JUDGED_RECORD": prefix,
        "FORCE": force,
        "REPO": "o/r",
        "HEAD_SHA": "h1",
        "BASE_SHA": "b1",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
    }
    done = subprocess.run(
        ["bash", "-c", step["run"]], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return outputs, log.read_text().splitlines() if log.exists() else []


@pytest.mark.parametrize(
    ("scope", "records", "judged"),
    [
        ("core", ["eval-judged-core-h1-b1"], True),
        ("core", ["eval-judged-full-h1-b1"], True),
        ("full", ["eval-judged-full-h1-b1"], True),
        ("full", ["eval-judged-core-h1-b1"], False),
        ("core", ["eval-judged-core-h1-b2", "eval-judged-full-h2-b1"], False),
        ("core", [], False),
    ],
    ids=[
        "core accepts core",
        "core accepts full",
        "full accepts full",
        "full rejects core",
        "another head or base",
        "no record",
    ],
)
def test_a_run_skips_when_a_record_covers_its_head_base_and_scope(tmp_path, scope, records, judged):
    outputs, calls = _lookup(tmp_path, scope, records)

    assert outputs["judged"] == ("true" if judged else "false")
    if judged:
        assert outputs["run"] == "https://github.com/o/r/actions/runs/42"
        assert "https://github.com/o/r/actions/runs/42" in (tmp_path / "summary").read_text()
    assert all(call.startswith("api repos/o/r/actions/artifacts?name=") for call in calls)


@pytest.mark.parametrize(
    ("record", "judged"),
    [("eval-judged-full-h1-b1", False), ("eval-judged-v2-full-h1-b1", True)],
)
def test_native_run_only_reuses_native_judgements(tmp_path, record, judged):
    outputs, _calls = _lookup(tmp_path, "core", [record], prefix="eval-judged-v2")
    assert (outputs["judged"] == "true") is judged


def test_force_runs_the_eval_without_looking_for_a_record(tmp_path):
    force = _TRIGGERS["workflow_dispatch"]["inputs"]["force"]
    step = next(s for s in _steps("changes") if s.get("id") == "judged")

    outputs, calls = _lookup(tmp_path, "core", ["eval-judged-core-h1-b1"], force="true")

    assert force["type"] == "boolean" and force["default"] is False
    assert step["env"]["FORCE"] == "${{ inputs.force || false }}"
    assert outputs == {"judged": "false"}
    assert calls == []


def test_only_the_changes_job_may_read_artifacts():
    jobs = _WORKFLOW["jobs"]
    readers = [name for name, job in jobs.items() if "actions" in (job.get("permissions") or {})]

    assert readers == ["changes"]
    assert jobs["changes"]["permissions"]["actions"] == "read"
    step = next(s for s in _steps("changes") if s.get("id") == "judged")
    assert step["if"] == "steps.filter.outputs.eval == 'true'"
    assert step["env"]["BASE_SHA"] == "${{ steps.merge.outputs.base }}"


def _check_jobs(tmp_path: Path, **env: str) -> tuple[subprocess.CompletedProcess, str]:
    step = next(s for s in _steps("verdict") if s.get("id") == "jobs")
    output = tmp_path / "output"
    full = {**os.environ, "GITHUB_OUTPUT": str(output), "CHANGES": "success", **env}
    done = subprocess.run(
        ["bash", "-c", step["run"]], env=full, capture_output=True, text=True, check=False
    )
    return done, output.read_text() if output.exists() else ""


def test_a_judged_head_passes_the_verdict_with_a_notice_naming_the_earlier_run(tmp_path):
    step = next(s for s in _steps("verdict") if s.get("id") == "jobs")
    assert step["env"]["JUDGED"] == "${{ needs.changes.outputs.judged }}"
    assert step["env"]["JUDGED_RUN"] == "${{ needs.changes.outputs.judged_run }}"

    done, output = _check_jobs(
        tmp_path, EVAL="true", JUDGED="true", JUDGED_RUN="https://run/1", RUN="skipped"
    )

    assert done.returncode == 0, done.stdout
    assert output == "eval=false\n"
    assert "::notice::https://run/1 already judged this head on this base" in done.stdout


def test_a_skipped_run_job_still_fails_the_verdict_when_nothing_judged(tmp_path):
    done, _ = _check_jobs(tmp_path, EVAL="true", JUDGED="false", RUN="skipped")

    assert done.returncode == 1
    assert "::error::An eval run shard ended with skipped" in done.stdout


def _run_eval_block(
    tmp_path: Path, start: str, end: str, *, uv: str
) -> tuple[subprocess.CompletedProcess, dict[str, str]]:
    """Run the eval step from ``start`` up to ``end`` under bash, with ``uv`` the body of the
    stub and this checkout as the base tree; return the result and the files it wrote."""
    run = next(step["run"] for step in _steps("run") if step.get("id") == "eval")
    block = run[run.index(start) : run.index(end)]
    bin_dir, out = tmp_path / "bin", tmp_path / "out"
    bin_dir.mkdir()
    out.mkdir()
    (bin_dir / "uv").write_text(f"#!/bin/bash\n{uv}\n")
    (bin_dir / "uv").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "BASE_DIR": str(_WORKFLOW_PATH.parents[2]),
        "BASE_GRAPH_RELEASE_URI": "base-release",
        "EVAL_API_VERSION": "2",
        "UV_CALLS": str(out / "calls"),
        "out": str(out),
    }
    done = subprocess.run(
        ["bash", "-c", f"set -euo pipefail\nstore=s\nqueries=q\nmigrate() {{ :; }}\n{block}"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return done, {path.name: path.read_text().strip() for path in out.iterdir()}


def test_a_base_like_this_checkout_replays_its_readings(tmp_path):
    """The next pull request's base is this tree, so the gate must accept its reader bank."""
    done, written = _run_eval_block(
        tmp_path,
        "if ! uv run python -m search.eval.reader_bank --store",
        "# One database per tree",
        uv='echo "$PWD ${GRAPH_RELEASE_URI:-}" >> "$UV_CALLS"',
    )

    assert done.returncode == 0, done.stdout + done.stderr
    assert set(written) == {"calls"}, done.stdout
    assert written["calls"].splitlines()[-1] == f"{_WORKFLOW_PATH.parents[2]} base-release"


@pytest.mark.parametrize(
    ("database", "exit_code", "written"),
    [
        ("datasets_head", 1, {"reason": "head_crash"}),
        ("datasets_base", 0, {"code": "3", "reason": "infra"}),
    ],
)
def test_resubmits_that_do_not_register_state_whose_fault_it_is(
    tmp_path, database, exit_code, written
):
    done, files = _run_eval_block(
        tmp_path,
        'if ! (cd "$BASE_DIR" && migrate datasets_base)',
        "# Each app reads raw_text",
        uv=f'[ "$DATASET_STORE_DATABASE" != {database} ]',
    )

    assert (done.returncode, files) == (exit_code, written), done.stdout + done.stderr


def test_native_read_proof_uses_head_driver_and_each_apps_release(tmp_path):
    run = next(step["run"] for step in _steps("run") if step.get("id") == "eval")
    launch_and_check = run[run.index("base_app=") : run.index('case "$EVAL_SCOPE" in')]
    head, base = tmp_path / "head", tmp_path / "base"
    for tree in (head, base):
        (tree / "src").mkdir(parents=True)
        (tree / "src" / "app_revision.py").write_text(f"REVISION = {tree.name!r}\n")
    (head / "src" / "native_gate_driver.py").write_text("DRIVER_READY = True\n")
    scripts = head / "scripts"
    scripts.mkdir()
    (scripts / "eval_v2_app.py").write_text(
        """import argparse
import json
import os
import sys
from pathlib import Path

sys.path.pop(0)
from app_revision import REVISION

parser = argparse.ArgumentParser()
parser.add_argument("--port", required=True)
parser.add_argument("--check-reads", action="store_true")
args = parser.parse_args()
mode = "check" if args.check_reads else "serve"
if args.check_reads:
    from native_gate_driver import DRIVER_READY
    assert DRIVER_READY
with Path(os.environ["TEST_CALLS"]).open("a") as calls:
    print(json.dumps({
        "mode": mode, "revision": REVISION, "port": args.port,
        "cwd": str(Path.cwd()), "checkout": os.environ["EVAL_SELECTED_CHECKOUT"],
        "release": os.environ["GRAPH_RELEASE_URI"],
    }), file=calls)
"""
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(
        '#!/bin/bash\nset -eu\n[[ "$1 $2" = "run python" ]]\nshift 2\nexec "$TEST_PYTHON" "$@"\n'
    )
    uv.chmod(0o755)
    calls = tmp_path / "calls.jsonl"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "EVAL_API_VERSION": "2",
        "BASE_DIR": str(base),
        "GRAPH_RELEASE_URI": "head-release",
        "BASE_GRAPH_RELEASE_URI": "base-release",
        "HEAD_PORT": "8100",
        "BASE_PORT": "8101",
        "HEAD_PARSER_PORT": "8102",
        "BASE_PARSER_PORT": "8103",
        "HEAD_RESOLVEKIT_DIR": str(tmp_path / "head-cache"),
        "BASE_RESOLVEKIT_DIR": str(tmp_path / "base-cache"),
        "TEST_CALLS": str(calls),
        "TEST_PYTHON": sys.executable,
    }
    setup = """set -euo pipefail
out="$PWD"
driver_dir="$PWD/scripts"
store=reader-bank.jsonl
base_replay=1
base_parser_url="http://127.0.0.1:$BASE_PARSER_PORT"
head_parser_pid=
base_parser_pid=
curl() { [[ "$4" = */v2 ]]; }
"""
    done = subprocess.run(
        ["bash", "-c", setup + launch_and_check + 'wait "$head_pid"\nwait "$base_pid"\n'],
        cwd=head,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert not (head / "code").exists(), done.stdout + done.stderr
    actual = [json.loads(line) for line in calls.read_text().splitlines()]
    assert sorted(actual, key=lambda call: (call["port"], call["mode"])) == [
        {
            "mode": mode,
            "revision": tree.name,
            "port": port,
            "cwd": str(tree),
            "checkout": str(tree),
            "release": release,
        }
        for port, release, server in (
            ("8100", "head-release", head),
            ("8101", "base-release", base),
        )
        for mode, tree in (("check", head), ("serve", server))
    ]
