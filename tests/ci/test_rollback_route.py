"""The dispatched rollback route: target resolution, the scripts' commit, the manifests git
builds for the other image, and the compatibility check the newer image runs, with stand-ins for
gh, gcloud and docker."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database import migrate as datasets_migrate
from tests.ci.test_deploy_workflows import _named, _step, _steps, _triggers, _workflow

_SCRIPTS = Path(__file__).resolve().parents[2] / ".github" / "scripts"
_TIP = "a" * 40
_OLDER = "0" * 40

_GH = """
gh() {
  echo "$*" >> "$GH_LOG"
  if [[ "$2" == "repos/org/apis/compare/${TARGET_SHA:-$GITHUB_SHA}...$DEPLOY_BRANCH" ]]; then
    echo "$ON_BRANCH"
    return 0
  fi
  if [[ "$2 $3" == "repos/org/apis/git/ref/heads/v2 --jq" ]]; then
    echo "$V2_TIP"
    return 0
  fi
  [[ "$1 $2" == "api repos/org/apis/compare/$TARGET_SHA...$GITHUB_SHA" && "$3" == --jq ]] || return 91
  echo "$COMPARE"
}
"""


def _resolve(
    tmp_path: Path,
    *,
    target: str,
    rollback: str,
    compare: str = "ahead",
    v2: bool = False,
    v2_tip: str = _TIP,
    on_branch: str = "ahead",
):
    script = _step("target")["run"]
    script = script.replace(
        "${{ inputs.environment == 'v2' && github.event_name == 'push' }}", "false"
    )
    script = script.replace("${{ inputs.environment == 'v2' }}", str(v2).lower())
    script = script.replace("${{ github.event_name }}", "workflow_dispatch")
    output, log = tmp_path / "output", tmp_path / "gh.log"
    output.touch()
    log.touch()
    ran = subprocess.run(
        ["bash", "-c", _GH + script],
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_REPOSITORY": "org/apis",
            "GITHUB_SHA": _TIP,
            "GITHUB_OUTPUT": str(output),
            "GH_LOG": str(log),
            "TARGET_SHA": target,
            "ROLLBACK": rollback,
            "COMPARE": compare,
            "V2_TIP": v2_tip,
            "DEPLOY_BRANCH": "v2" if v2 else "dev",
            "ON_BRANCH": on_branch,
        },
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return ran, output.read_text(), log.read_text()


@pytest.mark.parametrize("compare", ["ahead", "identical"])
def test_a_rollback_dispatch_deploys_the_named_ancestor(tmp_path: Path, compare: str):
    """A dry run of the target step with `target_sha` resolves that commit, after asking GitHub
    that it is an ancestor of the dispatched tip."""
    target = _TIP if compare == "identical" else _OLDER
    ran, output, calls = _resolve(tmp_path, target=target, rollback="true", compare=compare)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert output == f"sha={target}\n"
    assert calls.splitlines() == [
        f"api repos/org/apis/compare/{target}...dev --jq .status",
        f"api repos/org/apis/compare/{target}...{_TIP} --jq .status",
    ]


@pytest.mark.parametrize("on_branch", ["diverged", "behind", ""])
@pytest.mark.parametrize("target", [_OLDER, ""], ids=["rollback", "tip"])
def test_a_dispatch_of_a_commit_off_the_environments_branch_deploys_nothing(
    tmp_path: Path, target: str, on_branch: str
):
    """A rollback target or a dispatched commit must be reachable from the branch the
    environment deploys from; an older commit on it passes, as the rollback test shows."""
    ran, output, calls = _resolve(
        tmp_path, target=target, rollback="true" if target else "false", on_branch=on_branch
    )

    assert ran.returncode == 1
    assert f"compare status '{on_branch}'" in ran.stdout
    assert output == ""
    assert calls.splitlines() == [f"api repos/org/apis/compare/{target or _TIP}...dev --jq .status"]


@pytest.mark.parametrize(
    ("target", "rollback", "compare", "named"),
    [
        pytest.param(_OLDER, "true", "diverged", "not an ancestor", id="not-an-ancestor"),
        pytest.param(_OLDER, "true", "behind", "not an ancestor", id="newer-than-the-tip"),
        pytest.param(_OLDER, "false", "ahead", "only with rollback", id="without-rollback"),
        pytest.param("c479ef9c2", "true", "ahead", "40-character", id="short-sha"),
    ],
)
def test_a_target_that_is_not_a_reviewed_rollback_deploys_nothing(
    tmp_path: Path, target: str, rollback: str, compare: str, named: str
):
    ran, output, _ = _resolve(tmp_path, target=target, rollback=rollback, compare=compare)

    assert ran.returncode == 1
    assert named in ran.stdout
    assert output == ""


def test_a_v2_rollback_fails_when_the_tip_moved_while_it_waited(tmp_path: Path):
    ran, output, _ = _resolve(tmp_path, target=_OLDER, rollback="true", v2=True, v2_tip="b" * 40)

    assert ran.returncode == 1
    assert f"moved from {_TIP} to {'b' * 40}" in ran.stdout
    assert output == ""
    ran, output, _ = _resolve(tmp_path, target=_OLDER, rollback="true", v2=True)
    assert (ran.returncode, output) == (0, f"sha={_OLDER}\n")


def test_v2_dispatches_a_rollback_from_its_own_tip():
    workflow = _workflow("deploy-v2.yml")
    inputs = _triggers(workflow)["workflow_dispatch"]["inputs"]

    assert inputs["target_sha"]["required"] is True
    assert inputs["rollback"]["type"] == "boolean"
    call = _triggers(_workflow("deploy.yml"))["workflow_call"]["inputs"]
    assert call["rollback"]["default"] is False
    assert call["target_sha"]["default"] == ""


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_every_script_comes_from_the_workflows_commit_when_the_target_is_older(tmp_path: Path):
    """The checkout is the rollback target. The scripts step takes `.github/scripts` from
    `GITHUB_SHA`, and every later step runs them from there."""
    repo = tmp_path / "repo"
    (repo / ".github" / "scripts").mkdir(parents=True)
    _git(repo, "init", "-q")
    for config in (("user.email", "ci@example.invalid"), ("user.name", "ci")):
        _git(repo, "config", *config)
    script = repo / ".github" / "scripts" / "deploy_decide.sh"
    script.write_text("#!/bin/bash\necho older\n")
    script.chmod(0o755)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "older")
    older = _git(repo, "rev-parse", "HEAD")
    script.write_text("#!/bin/bash\necho tip\n")
    _git(repo, "commit", "-q", "-am", "tip")
    tip = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", older)
    runner, env_file = tmp_path / "runner", tmp_path / "env"
    runner.mkdir()
    env_file.touch()

    ran = subprocess.run(
        ["bash", "-c", _named("Take the deploy scripts from the workflow's commit")["run"]],
        cwd=repo,
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_SHA": tip,
            "RUNNER_TEMP": str(runner),
            "GITHUB_ENV": str(env_file),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert ran.returncode == 0, ran.stderr
    scripts = env_file.read_text().strip().removeprefix("DEPLOY_SCRIPTS=")
    assert subprocess.run(
        [f"{scripts}/deploy_decide.sh"], capture_output=True, text=True, check=True
    ).stdout == ("tip\n")
    assert script.read_text() == "#!/bin/bash\necho older\n"
    for step in _steps():
        assert ".github/scripts/" not in step.get("run", ""), step.get("name")


@pytest.mark.parametrize("ref", ["refs/heads/dev", "refs/heads/feat/x"])
def test_a_v2_dispatch_from_another_ref_fails(tmp_path: Path, ref: str):
    """A dispatch from another ref runs the gate, which fails, so it cannot end green."""
    ci = _workflow("deploy-v2.yml")["jobs"]["ci"]
    assert "github.event_name == 'workflow_dispatch'" in ci["if"]
    output = tmp_path / "output"
    output.touch()
    ran = subprocess.run(
        ["bash", "-c", "gh() { return 91; }\n" + ci["steps"][0]["run"]],
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_REF": ref,
            "GITHUB_REPOSITORY": "org/apis",
            "GITHUB_SHA": _TIP,
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_OUTPUT": str(output),
            "ROLLBACK": "true",
        },
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert ran.returncode == 1
    assert f"from v2, not {ref}" in ran.stdout
    assert output.read_text() == ""


def test_the_rollback_check_runs_three_times_around_the_stage_and_switch():
    """The first check comes before the build and every catalogue step. The second reuses the
    serving image the first read and runs right after the search catalogue build starts and
    before the stage, whose revision writes to the store as it starts. The third runs after the
    warm probe and the search catalogue verify, and before the worker, the maintenance job and
    traffic move. No migration job runs on a rollback. The checkout keeps full history, which
    the manifest builder reads."""
    names = [step.get("name") for step in _steps()]
    first, again = _step("rollback_check"), _step("rollback_check_again")
    build = next(i for i, step in enumerate(_steps()) if step.get("id") == "build")
    catalogue = names.index("Ensure a compatible origin catalogue is published")

    assert names.index(first["name"]) < build < catalogue
    assert (
        names.index("Start the search catalogue build on the new image") + 1
        == names.index(again["name"])
        == names.index("Stage the new revision with no traffic") - 1
    )
    rollback = (
        "steps.decide.outputs.deploy == 'true'"
        " && github.event_name == 'workflow_dispatch' && inputs.rollback"
    )
    last = _step("rollback_check_last")
    assert (
        names.index("Wait for the search catalogue build and verify it") + 1
        == names.index(last["name"])
        == names.index("Point the datasets worker at the new image") - 1
        == names.index("Move traffic to the candidate revision") - 2
    )
    assert last["env"]["SERVING_IMAGE"] == again["env"]["SERVING_IMAGE"]
    for step in (first, again, last):
        assert step["if"] == rollback
        assert step["run"] == '"$DEPLOY_SCRIPTS/deploy_compatibility.sh"'
        assert step["env"]["MODE"] == "rollback"
        assert step["env"]["TARGET"] == "${{ steps.target.outputs.sha }}"
        assert "CHECKER" not in step["env"]
        assert "continue-on-error" not in step
    assert "SERVING_IMAGE" not in first["env"]
    assert again["env"]["SERVING_IMAGE"] == "${{ steps.rollback_check.outputs.serving }}"
    for name in ("Run the datasets migration job", "Run the presentation migration job"):
        assert _named(name)["if"] == (
            "steps.decide.outputs.deploy == 'true'"
            " && !(github.event_name == 'workflow_dispatch' && inputs.rollback)"
        )
    checkout = next(s for s in _steps() if str(s.get("uses", "")).startswith("actions/checkout"))
    assert checkout["with"]["fetch-depth"] == 0


_STORES = {
    "datasets": (datasets_migrate, "dfo_apis.stores.database.migrate"),
    "presentation": (presentation_migrate, "dfo_apis.presentation.store.migrate"),
}


def _commit_with_migrations(
    tmp_path: Path, layout: dict[str, str], *, extra: int = 0
) -> tuple[Path, str]:
    """A repository whose one commit holds a `migrate.py` per store at `layout`'s directory,
    naming its bookkeeping table, beside a `migrations` directory of two files, `extra` more
    in the datasets directory, and a nested file the manifest leaves out."""
    repo = tmp_path / "repo"
    for store, directory in layout.items():
        table = _STORES[store][0]._BOOKKEEPING_TABLE
        package = repo / directory
        (package / "migrations" / "nested").mkdir(parents=True)
        (package / "migrate.py").write_text(f'_BOOKKEEPING_TABLE = "{table}"\n')
        (package / "migrations" / "0000_first.sql").write_text(f"-- {store} first\n")
        (package / "migrations" / "0001_second.sql").write_text(f"-- {store} second\n")
        (package / "migrations" / "nested" / "0002_nested.sql").write_text("-- nested\n")
        (package / "migrations" / "README.md").write_text("not a migration\n")
        if store == "datasets":
            for n in range(extra):
                (package / "migrations" / f"{n + 2:04d}_extra.sql").write_text(f"-- {n}\n")
    _git(repo, "init", "-q")
    for config in (("user.email", "ci@example.invalid"), ("user.name", "ci")):
        _git(repo, "config", *config)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "migrations")
    return repo, _git(repo, "rev-parse", "HEAD")


_OLD_LAYOUT = {"datasets": "src/dataset_store", "presentation": "src/presentation_store"}


def _expected_manifest(store: str) -> dict:
    digests = {
        name: hashlib.sha256(f"-- {store} {word}\n".encode()).hexdigest()
        for name, word in (("0000_first.sql", "first"), ("0001_second.sql", "second"))
    }
    return {"bookkeeping_table": _STORES[store][0]._BOOKKEEPING_TABLE, "migrations": digests}


def _later_commit(repo: Path) -> str:
    """A commit on top of HEAD whose datasets store holds one more migration, so its manifest
    differs from HEAD's."""
    (repo / "src/dataset_store/migrations/0003_later.sql").write_text("-- later\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "later")
    return _git(repo, "rev-parse", "HEAD")


def _build(repo: Path, commit: str, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["python3", str(_SCRIPTS / "migration_manifests.py"), commit, str(out)],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_the_manifest_builder_finds_each_store_at_the_commits_own_layout(tmp_path: Path):
    """An older commit keeps its migrate modules elsewhere; the builder finds each store by the
    bookkeeping table its module names and hashes only the files directly in its directory."""
    repo, commit = _commit_with_migrations(tmp_path, _OLD_LAYOUT)

    ran = _build(repo, commit, tmp_path / "out")

    assert ran.returncode == 0, ran.stdout + ran.stderr
    for store in _STORES:
        manifest = json.loads((tmp_path / "out" / f"{store}.json").read_text())
        assert manifest == _expected_manifest(store)
        table = _STORES[store][0]._BOOKKEEPING_TABLE
        assert (
            datasets_migrate.read_manifest(json.dumps(manifest), bookkeeping_table=table).migrations
            == manifest["migrations"]
        )


def test_the_manifest_builder_reads_the_protections_a_commit_states(tmp_path: Path):
    """The builder reads the lines at the commit it is given, in `src` alone, so a commit from
    before the statement, or after a revert of its module, states nothing."""
    repo, before = _commit_with_migrations(tmp_path, _OLD_LAYOUT)
    for path in ("src/shares/door.py", "tests/test_door.py"):
        (repo / path).parent.mkdir()
        name = "hidden_cards" if path.startswith("src") else "only_a_test"
        (repo / path).write_text(f'import re\n\nHONOURS = "{name}"\n')
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "protect")
    stated = _git(repo, "rev-parse", "HEAD")

    for commit, honours in ((before, frozenset()), (stated, {"hidden_cards"})):
        assert _build(repo, commit, tmp_path / commit).returncode == 0
        for store, (module, _) in _STORES.items():
            text = (tmp_path / commit / f"{store}.json").read_text()
            table = module._BOOKKEEPING_TABLE
            manifest = datasets_migrate.read_manifest(text, bookkeeping_table=table)
            assert manifest.honours == honours
            assert ("honours" in json.loads(text)) == bool(honours)


def test_the_manifest_builder_matches_this_trees_own_manifest(tmp_path: Path):
    """At this tree's commit the git manifest equals what each migrate module computes from
    its files, so the bytes git hashes are the bytes in the image."""
    root = _SCRIPTS.parents[1]
    head = _git(root, "rev-parse", "HEAD")
    ran = _build(root, head, tmp_path / "out")

    assert ran.returncode == 0, ran.stdout + ran.stderr
    for store, (module, _) in _STORES.items():
        manifest = json.loads((tmp_path / "out" / f"{store}.json").read_text())
        on_disk = datasets_migrate.migration_manifest(module.MIGRATIONS_DIR)
        assert manifest["migrations"] == on_disk


_PRE_V2 = "389f13451"
_FIXTURES = _SCRIPTS.parents[1] / "tests" / "apis" / "stores" / "database" / "compatibility"


def test_the_manifest_builder_reproduces_the_committed_pre_v2_manifests(tmp_path: Path):
    """The pre-v2 commit's git manifests equal the fixtures the compatibility tests read. It
    needs that commit in the clone, which a shallow checkout lacks."""
    root = _SCRIPTS.parents[1]
    known = subprocess.run(
        ["git", "cat-file", "-e", f"{_PRE_V2}^{{commit}}"], cwd=root, capture_output=True
    )
    if known.returncode != 0:
        pytest.skip(f"{_PRE_V2} is not in this clone; it needs a checkout with full history")

    ran = _build(root, _PRE_V2, tmp_path / "out")

    assert ran.returncode == 0, ran.stdout + ran.stderr
    for store in _STORES:
        built = json.loads((tmp_path / "out" / f"{store}.json").read_text())
        assert built == json.loads((_FIXTURES / f"pre_v2_{store}.json").read_text())


@pytest.mark.parametrize("fault", ["missing", "twice", "empty", "unknown-commit"])
def test_the_manifest_builder_fails_when_a_store_cannot_be_found(tmp_path: Path, fault: str):
    layout = dict(_OLD_LAYOUT)
    if fault == "missing":
        del layout["presentation"]
    repo, commit = _commit_with_migrations(tmp_path, layout)
    if fault == "twice":
        copy = repo / "src" / "copy"
        copy.mkdir()
        (copy / "migrate.py").write_text((repo / "src/dataset_store/migrate.py").read_text())
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", "twice")
    if fault == "empty":
        _git(
            repo,
            "rm",
            "-q",
            "src/presentation_store/migrations/0000_first.sql",
            "src/presentation_store/migrations/0001_second.sql",
        )
        _git(repo, "commit", "-q", "-m", "empty")
    commit = "e" * 40 if fault == "unknown-commit" else _git(repo, "rev-parse", "HEAD")

    ran = _build(repo, commit, tmp_path / "out")

    assert ran.returncode == 1
    assert "::error::Cannot build the migration manifests" in ran.stdout


_SERVING = "host/repo/dfo-apis@sha256:serving"
_INCOMING = "host/repo/dfo-apis:incoming"
_BEFORE = "host/repo/dfo-apis@sha256:before"

# Stands in for `gcloud run`; any other command fails. State: the service's traffic, each
# job's task exit status (None succeeds), the image every migration job ran before, and the
# calls that fail, and the one during which the run is cancelled.
_GCLOUD = """#!/usr/bin/env python3
import json, os, signal, sys
from pathlib import Path

state_path = Path({state!r})
state = json.loads(state_path.read_text())
args = sys.argv[1:]
state["calls"].append(args)
again = args in state["calls"][:-1]
state_path.write_text(json.dumps(state))
words = " ".join(args)
if state["cancel"] and words.startswith(state["cancel"]):
    os.kill(os.getppid(), signal.SIGTERM)
if any(words.startswith(prefix) for prefix in state["fail"]):
    sys.exit(1)
if words.startswith("run services describe"):
    print(json.dumps({{"status": {{"traffic": state["traffic"]}}}}))
elif words.startswith("run revisions describe"):
    print(state["revisions"][args[3]])
elif words.startswith("run jobs describe"):
    container = {{"image": state["before"], "args": ["-m", "old.migrate", "up"]}}
    spec = {{"spec": {{"containers": [container]}}}}
    job = {{"spec": {{"template": {{"spec": {{"template": spec}}}}}}}}
    print(json.dumps(job) if "--format=json" in args else state["before"])
elif words.startswith("run jobs update"):
    pass
elif words.startswith("run jobs execute"):
    print(args[3] + "-x")
elif words.startswith("run jobs executions describe"):
    job = args[4].removesuffix("-x")
    if "completionTime" in words:
        print("2026-12-18T00:00:00Z")
    else:
        print("1" if state["exits"].get(job) is None else "0")
elif words.startswith("run jobs executions tasks list"):
    execution = next(a.split("=", 1)[1] for a in args if a.startswith("--execution="))
    code = state["exits"][execution.removesuffix("-x")]
    # A list gives each read in turn: its first entry, then its second for good.
    print(code[again] if isinstance(code, list) else code)
else:
    sys.exit(2)
"""

# Stands in for the registry, which refuses every read when `SERVING_EXPECTED` names no image, and
# the first read of `FAILS_ONCE`.
_DOCKER = """#!/bin/bash
[ "$1 $2 $3" = "buildx imagetools inspect" ] || exit 9
[ "$SERVING_EXPECTED" != nothing ] || exit 9
if [ "$4" = "${FAILS_ONCE:-}" ] && [ ! -e "$0.failed" ]; then
  touch "$0.failed"
  exit 9
fi
case "$4" in
  "$SERVING_EXPECTED") commit="$SERVING_COMMIT" ;;
  "$NEWEST_EXPECTED") commit="$NEWEST_COMMIT" ;;
  *) exit 9 ;;
esac
echo "{\\"config\\": {\\"Env\\": [\\"PATH=/bin\\", \\"DFO_BUILD_COMMIT=$commit\\"]}}"
"""


def _check(
    tmp_path: Path,
    repo: Path,
    *,
    mode: str,
    target: str,
    serving_commit: str,
    newest: str | None = None,
    exits: dict[str, int | list[int | str] | None] | None = None,
    scripts: Path = _SCRIPTS,
    image: str = _SERVING,
    traffic: list[dict] | None = None,
    fail: list[str] | None = None,
    cancel: str = "",
    **env: str,
) -> tuple[subprocess.CompletedProcess, list[list[str]], str]:
    """Run the script. Both migration jobs hold an image built from `newest`, which is the serving
    commit unless a rollback left an older image serving."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    state = tmp_path / "gcloud.json"
    state.write_text(
        json.dumps(
            {
                "traffic": traffic or [{"revisionName": "apis-1", "percent": 100}],
                "revisions": {"apis-1": image, "apis-2": "host/repo/dfo-apis@sha256:other"},
                "exits": exits or {},
                "before": _BEFORE,
                "fail": fail or [],
                "cancel": cancel,
                "calls": [],
            }
        )
    )
    for name, text in (("gcloud", _GCLOUD.format(state=str(state))), ("docker", _DOCKER)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    output = tmp_path / "output"
    output.write_text("")
    ran = subprocess.run(
        ["bash", str(scripts / "deploy_compatibility.sh")],
        cwd=repo,
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "MODE": mode,
            "TARGET": target,
            "JOB_DATASETS": "migrate-datasets",
            "JOB_PRESENTATION": "migrate-presentation",
            "SERVICE": "apis",
            "REGION": "r",
            "PROJECT_ID": "p",
            "POLL_SECONDS": "0",
            "GITHUB_OUTPUT": str(output),
            "SERVING_EXPECTED": _SERVING,
            "SERVING_COMMIT": serving_commit,
            "NEWEST_EXPECTED": _BEFORE,
            "NEWEST_COMMIT": newest or serving_commit,
            **({"CHECKER": _INCOMING} if mode == "forward" else {}),
            **env,
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return ran, json.loads(state.read_text())["calls"], output.read_text()


def _executions(calls: list[list[str]]) -> list[tuple[str, dict, list[str]]]:
    """Each check execution: its job, the manifest in its environment, and its args."""
    found = []
    for call in calls:
        if call[:3] != ["run", "jobs", "execute"]:
            continue
        variables = next(a for a in call if a.startswith("--update-env-vars="))
        name, value = variables.removeprefix("--update-env-vars=^@^").split("=", 1)
        assert name == "DFO_OTHER_MANIFEST"
        args = next(a for a in call if a.startswith("--args=")).removeprefix("--args=")
        found.append((call[3], json.loads(value), args.split(",")))
    return found


def _outputs(output: str) -> dict[str, str]:
    """The step outputs the script wrote, by name."""
    return dict(line.split("=", 1) for line in output.splitlines())


def _updates(calls: list[list[str]]) -> list[tuple[str, str]]:
    return [(call[3], call[4]) for call in calls if call[:3] == ["run", "jobs", "update"]]


def _history(tmp_path: Path, **kwargs) -> tuple[Path, str, str]:
    """An older commit and a newer one whose datasets store holds one more migration."""
    repo, older = _commit_with_migrations(tmp_path, _OLD_LAYOUT, **kwargs)
    return repo, older, _later_commit(repo)


def _route(mode: str, older: str, newer: str) -> dict[str, str]:
    """A rollback goes from the newer serving commit to the older target; a forward deploy goes
    from the older serving commit to the newer target."""
    if mode == "rollback":
        return {"target": older, "serving_commit": newer}
    return {"target": newer, "serving_commit": older}


_CHECK_ARGS = ["verify-compatible", "--other-manifest-env", "DFO_OTHER_MANIFEST"]


@pytest.mark.parametrize("rolled_back_before", [False, True])
def test_a_rollback_checks_both_stores_in_the_newest_deployed_image(
    tmp_path: Path, rolled_back_before: bool
):
    """Each store's `verify-compatible` runs as an execution of its migration job, in the image the
    job holds, over the manifest git built from the target commit and from nothing else: the
    serving commit holds another migration. An image an earlier rollback left serving does not run
    it, and no job moves."""
    repo, older, newer = _history(tmp_path)
    newest = newer
    if rolled_back_before:
        (repo / "later.txt").write_text("later\n")
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", "later")
        newest = _git(repo, "rev-parse", "HEAD")

    ran, calls, output = _check(
        tmp_path, repo, mode="rollback", newest=newest, **_route("rollback", older, newer)
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert _outputs(output) == {
        "serving": _SERVING,
        "serving_commit": newer,
        "direction": "rollback",
    }
    assert _updates(calls) == []
    assert _executions(calls) == [
        (
            f"migrate-{store}",
            _expected_manifest(store),
            ["-m", module, *_CHECK_ARGS, "--direction", "rollback"],
        )
        for store, (_, module) in _STORES.items()
    ]
    assert all("--async" in call for call in calls if call[:3] == ["run", "jobs", "execute"])
    image = _BEFORE.rsplit("/", 1)[1]
    assert f"datasets check runs in {image} against the migrations of {older}." in ran.stdout
    assert "datasets approves (execution migrate-datasets-x).\n" in ran.stdout
    assert "gcloud logging read" not in ran.stdout


@pytest.mark.parametrize("newest", ["older", "unknown"])
def test_a_rollback_is_unchecked_when_the_migration_jobs_image_may_not_know_the_serving_code(
    tmp_path: Path, newest: str
):
    repo, older, newer = _history(tmp_path)
    route = _route("rollback", older, newer)

    ran, calls, _ = _check(
        tmp_path, repo, mode="rollback", newest={"older": older}.get(newest, newest), **route
    )

    assert ran.returncode == 4
    assert len(_executions(calls)) == 2


@pytest.mark.parametrize("states", ["serving", "newest"])
def test_a_forward_deploy_that_drops_a_stated_protection_is_refused(tmp_path: Path, states: str):
    """The incoming image no longer knows the protection, so its own check approves. `newest` is a
    revert pushed after a rollback to an image from before the protection, and the one an override
    passes. The other moves no job. A deploy that keeps the protection, or adds it, passes."""
    repo, first, _ = _history(tmp_path)
    module = repo / "src" / "guard.py"

    def commit(text: str) -> str:
        module.write_text(text)
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", "guard")
        return _git(repo, "rev-parse", "HEAD")

    stated = commit('HONOURS = "hides_rows"\n')
    kept = commit('HONOURS = "hides_rows"\nX = 1\n')
    reverted = commit("X = 1\n")
    serving = {"serving": stated, "newest": first}[states]

    def deploy(target: str, **env: str) -> tuple[subprocess.CompletedProcess, list[list[str]]]:
        ran, calls, _ = _check(
            tmp_path,
            repo,
            mode="forward",
            target=target,
            serving_commit=serving,
            newest=stated,
            **env,
        )
        return ran, calls

    assert deploy(kept)[0].returncode == 0
    ran, calls = deploy(reverted)
    assert ran.returncode == (5 if states == "serving" else 3)
    assert ran.stdout.count(f"::error::{reverted} does not state the protection 'hides_rows'") == 1
    returned = [(f"migrate-{store}", f"--image={_BEFORE}") for store in _STORES]
    assert _updates(calls)[-2:] == ([] if states == "serving" else returned)
    passed = 5 if states == "serving" else 0
    for override in (reverted, f"{reverted} unread"):
        assert deploy(reverted, OVERRIDE=override)[0].returncode == passed

    ran, _, _ = _check(
        tmp_path, repo, mode="forward", target=stated, serving_commit=first, newest=first
    )
    assert ran.returncode == 0, ran.stdout


_SPLIT = [{"revisionName": f"apis-{n}", "percent": 50} for n in (1, 2)]


@pytest.mark.parametrize(
    ("serving", "kept"),
    [
        ({"traffic": _SPLIT}, 4),
        ({"serving_commit": "unknown"}, 4),
        ({"serving_commit": "e" * 40}, 4),
        ({"image": "gcr.io/cloudrun/hello"}, 0),
    ],
    ids=["split-traffic", "no-build-commit", "not-in-clone", "placeholder"],
)
def test_a_protection_a_migration_jobs_image_states_is_kept_when_no_serving_commit_is_read(
    tmp_path: Path, serving: dict, kept: int
):
    """No serving commit says that the data is shown already, so neither override passes the drop.
    A target that keeps the protection needs the one its serving image asks for."""
    repo, _, _ = _history(tmp_path)
    module = repo / "src" / "guard.py"
    commits = []
    for text in ('HONOURS = "hides_rows"\n', 'HONOURS = "hides_rows"\nX = 1\n', "X = 1\n"):
        module.write_text(text)
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", "guard")
        commits.append(_git(repo, "rev-parse", "HEAD"))
    stated, keeps, drops = commits

    def deploy(target: str, override: str) -> subprocess.CompletedProcess:
        given = {"serving_commit": "unknown", **serving}
        ran, calls, _ = _check(
            tmp_path,
            repo,
            mode="forward",
            target=target,
            newest=stated,
            OVERRIDE=override,
            **given,
        )
        assert _executions(calls) == _updates(calls) == []
        return ran

    for override in ("", drops, f"{drops} unread"):
        ran = deploy(drops, override)
        assert ran.returncode == 5, ran.stdout + ran.stderr
        assert "The protection 'hides_rows'" in ran.stdout
    ran = deploy(keeps, keeps)
    assert ran.returncode == kept, ran.stdout + ran.stderr
    assert ("This deploy may drop one" in ran.stdout) == bool(kept)
    assert deploy(keeps, f"{keeps} unread").returncode == 0


@pytest.mark.parametrize(("held", "code"), [(None, 0), (33, 5)])
def test_a_rollback_over_a_placeholder_lets_the_stores_decide(
    tmp_path: Path, held: int | None, code: int
):
    """The way out for a target that drops a protection the migration jobs' image states."""
    repo, older, newer = _history(tmp_path)

    ran, calls, _ = _check(
        tmp_path,
        repo,
        mode="rollback",
        target=older,
        serving_commit="unknown",
        image="gcr.io/cloudrun/hello",
        newest=newer,
        exits={"migrate-datasets": held},
        OVERRIDE=f"{older} unread",
    )

    assert ran.returncode == code, ran.stdout + ran.stderr
    assert len(_executions(calls)) == 2
    assert _updates(calls) == []


def test_a_forward_deploy_that_can_read_no_image_says_that_no_protection_was_compared(
    tmp_path: Path,
):
    repo, older, newer = _history(tmp_path)
    route = _route("forward", older, newer)

    ran, _, _ = _check(
        tmp_path,
        repo,
        mode="forward",
        SERVING_EXPECTED="nothing",
        OVERRIDE=f"{newer} unread",
        **route,
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    warned = [line for line in ran.stdout.splitlines() if line.startswith("::warning::override")]
    assert sum("were not compared" in line for line in warned) == 3


@pytest.mark.parametrize(
    "unread",
    [
        {"traffic": _SPLIT},
        {"fail": ["run services describe"]},
        {"SERVING_EXPECTED": "nothing"},
        {"SERVING_IMAGE": "host/repo/dfo-apis@sha256:earlier"},
        {"newest": "unknown"},
    ],
    ids=["split-traffic", "service", "registry", "serving-changed", "job-image"],
)
def test_a_rollback_asks_both_stores_whatever_else_is_unread(tmp_path: Path, unread: dict):
    repo, older, newer = _history(tmp_path)
    route = _route("rollback", older, newer)

    def roll_back(override: str, **more) -> tuple[int, int]:
        ran, calls, _ = _check(
            tmp_path, repo, mode="rollback", OVERRIDE=override, **unread, **more, **route
        )
        return ran.returncode, len(_executions(calls))

    assert roll_back("") == roll_back(older) == (4, 2)
    assert roll_back(f"{older} unread") == (0, 2)
    assert roll_back(f"{older} unread", exits={"migrate-presentation": 33}) == (5, 2)


def test_a_forward_deploy_checks_in_the_incoming_image_against_the_serving_commits_manifest(
    tmp_path: Path,
):
    """The serving image's build commit names the manifest, not the target, which holds
    another migration; the check runs in the incoming image, and the jobs stay on it for
    `up`."""
    repo, older, newer = _history(tmp_path)

    ran, calls, _ = _check(tmp_path, repo, mode="forward", **_route("forward", older, newer))

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert _updates(calls) == [
        ("migrate-datasets", f"--image={_INCOMING}"),
        ("migrate-presentation", f"--image={_INCOMING}"),
    ]
    assert [(manifest, args) for _, manifest, args in _executions(calls)] == [
        (_expected_manifest(store), ["-m", module, *_CHECK_ARGS, "--direction", "forward"])
        for store, (_, module) in _STORES.items()
    ]
    assert f"against the migrations of {older}." in ran.stdout
    # Its warning lines live in the execution's log alone, so each approval names the query.
    for store in _STORES:
        execution = f"migrate-{store}-x"
        assert (
            f"{store} approves (execution {execution}). A forward check prints any warning lines"
            " to its log only: gcloud logging read"
            f' \'labels."run.googleapis.com/execution_name"="{execution}"\''
            " --project=p --freshness=1d --format='value(jsonPayload,textPayload)'"
        ) in ran.stdout.splitlines()


@pytest.mark.parametrize(
    ("mode", "serving", "direction"),
    [
        pytest.param("forward", "newer", "rollback", id="older-ref-forward"),
        pytest.param("rollback", "older", "forward", id="newer-ref-rollback"),
    ],
)
def test_a_run_whose_rollback_input_disagrees_with_the_commits_is_refused(
    tmp_path: Path, mode: str, serving: str, direction: str
):
    """The direction comes from ancestry; the override does not change it."""
    repo, older, newer = _history(tmp_path)
    commits = {"older": older, "newer": newer}
    target = commits["older" if serving == "newer" else "newer"]

    ran, calls, output = _check(
        tmp_path, repo, mode=mode, target=target, serving_commit=commits[serving], OVERRIDE=target
    )

    assert ran.returncode == 1
    assert _outputs(output)["direction"] == direction
    assert _executions(calls) == []
    assert _updates(calls) == []


def test_diverged_commits_need_the_override_that_accepts_unread_state(tmp_path: Path):
    repo, older, newer = _history(tmp_path)
    _git(repo, "checkout", "-q", "-b", "side", older)
    (repo / "side.txt").write_text("side\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "side")
    side = _git(repo, "rev-parse", "HEAD")

    ran, calls, output = _check(tmp_path, repo, mode="rollback", target=side, serving_commit=newer)
    assert ran.returncode == 4
    assert _outputs(output)["direction"] == "unknown"
    assert len(_executions(calls)) == 2

    ran, calls, _ = _check(
        tmp_path, repo, mode="rollback", target=side, serving_commit=newer, OVERRIDE=side
    )
    assert ran.returncode == 4
    assert len(_executions(calls)) == 2

    ran, calls, output = _check(
        tmp_path,
        repo,
        mode="rollback",
        target=side,
        serving_commit=newer,
        OVERRIDE=f"{side} unread",
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert _outputs(output)["direction"] == "unknown"
    assert len(_executions(calls)) == 2


def test_a_rerun_of_a_rollback_whose_target_already_serves_carries_on(tmp_path: Path):
    """The serving image was built from the target, so an earlier run moved traffic: the
    store already runs beside the target, and the rerun goes on to the steps after the
    switch without a check."""
    repo, older, _ = _history(tmp_path)

    for extra in ({}, {"SERVING_IMAGE": _SERVING, "SERVING_COMMIT": older}):
        ran, calls, output = _check(
            tmp_path, repo, mode="rollback", target=older, serving_commit=older, **extra
        )
        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert _outputs(output) == {
            "serving": _SERVING,
            "serving_commit": older,
            "outcome": "rerun",
        }
        assert _executions(calls) == []
        assert _updates(calls) == []


def test_the_later_rollback_checks_read_the_service_again_and_not_the_registry(tmp_path: Path):
    """They take the serving commit the first check read, and stop when the service no longer serves
    the image it read. The registry here refuses every read, which the
    first check reports as an unchecked store with the registry's error."""
    repo, older, newer = _history(tmp_path)
    route = _route("rollback", older, newer)
    first = {"SERVING_IMAGE": _SERVING, "SERVING_COMMIT": newer, "SERVING_EXPECTED": "nothing"}

    ran, calls, output = _check(tmp_path, repo, mode="rollback", **first, **route)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert _outputs(output) == {
        "serving": _SERVING,
        "serving_commit": newer,
        "direction": "rollback",
    }
    assert len(_executions(calls)) == 2

    earlier = "host/repo/dfo-apis@sha256:earlier"
    ran, calls, output = _check(
        tmp_path, repo, mode="rollback", **{**first, "SERVING_IMAGE": earlier}, **route
    )
    assert ran.returncode == 4
    assert _outputs(output) == {"outcome": "serving_changed", "direction": "unknown"}
    assert len(_executions(calls)) == 2

    ran, calls, output = _check(
        tmp_path, repo, mode="rollback", SERVING_EXPECTED="nothing", **route
    )
    assert ran.returncode == 4
    assert _outputs(output)["serving_commit"] == ""
    assert "::warning::Could not read the config of dfo-apis@sha256:serving" in ran.stdout


@pytest.mark.parametrize(
    ("exits", "code", "failures"),
    [
        pytest.param({"migrate-datasets": 11}, 3, [("datasets", "refused", 11)], id="refused"),
        pytest.param(
            {"migrate-presentation": 4}, 4, [("presentation", "unchecked", 4)], id="unchecked"
        ),
        pytest.param({"migrate-datasets": 1}, 4, [("datasets", "unchecked", 1)], id="other"),
        pytest.param(
            {"migrate-datasets": 4, "migrate-presentation": 11},
            3,
            [("datasets", "unchecked", 4), ("presentation", "refused", 11)],
            id="both",
        ),
    ],
)
@pytest.mark.parametrize("mode", ["rollback", "forward"])
def test_a_refusal_or_an_unchecked_store_stops_the_run(
    tmp_path: Path, exits: dict, code: int, failures: list, mode: str
):
    """The task's exit status decides: 11 refuses and 4 or 1 is unchecked. Both stop
    the step after both stores ran, each naming its class, its execution and a log query an
    operator can paste, and both migration jobs are left on the image they ran. The script
    reads no logs itself."""
    repo, older, newer = _history(tmp_path)

    ran, calls, _ = _check(tmp_path, repo, mode=mode, exits=exits, **_route(mode, older, newer))

    assert ran.returncode == code
    assert len(_executions(calls)) == 2
    errors = [line for line in ran.stdout.splitlines() if line.startswith("::error::")]
    for store, kind, exit_code in failures:
        execution = f"migrate-{store}-x"
        line = next(e for e in errors if e.startswith(f"::error::{store}: "))
        assert line.startswith(f"::error::{store}: {kind} (exit {exit_code}")
        assert f" in execution {execution}." in line
        assert (
            f'gcloud logging read \'labels."run.googleapis.com/execution_name"="{execution}"\''
            " --project=p --freshness=1d --format='value(jsonPayload,textPayload)'"
        ) in line
        assert ("withdrawn data may be shown again" in line) == (kind == "unchecked")
    assert not [call for call in calls if call[0] == "logging"]
    returned = [(f"migrate-{store}", f"--image={_BEFORE}") for store in _STORES]
    assert _updates(calls)[-2:] == (returned if mode == "forward" else [])
    assert "override_compatibility" in ran.stdout


def test_a_cancellation_while_the_jobs_go_back_does_not_stop_their_return(tmp_path: Path):
    repo, older, newer = _history(tmp_path)

    ran, calls, _ = _check(
        tmp_path,
        repo,
        mode="forward",
        exits={"migrate-datasets": 33},
        cancel=f"run jobs update migrate-datasets --image={_BEFORE}",
        **_route("forward", older, newer),
    )

    assert ran.returncode == 5, ran.stdout + ran.stderr
    assert _updates(calls)[-2:] == [(f"migrate-{store}", f"--image={_BEFORE}") for store in _STORES]
    back = [call for call in calls if f"--image={_BEFORE}" in call]
    assert [call[5] for call in back] == ["--args=^@^-m@old.migrate@up"] * 2


def test_a_manifest_over_the_variable_limit_is_unchecked_before_its_execution(tmp_path: Path):
    repo, older, newer = _history(tmp_path, extra=400)

    ran, calls, _ = _check(tmp_path, repo, mode="rollback", **_route("rollback", older, newer))

    assert ran.returncode == 4
    assert "over Cloud Run's 32768-byte limit" in ran.stdout
    assert [job for job, _, _ in _executions(calls)] == ["migrate-presentation"]


@pytest.mark.parametrize("mode", ["rollback", "forward"])
def test_the_typed_override_turns_each_failure_into_a_warning_it_names(tmp_path: Path, mode: str):
    """A forward deploy then proceeds on the incoming image; a rollback moves no job."""
    repo, older, newer = _history(tmp_path)
    route = _route(mode, older, newer)

    ran, calls, _ = _check(
        tmp_path,
        repo,
        mode=mode,
        exits={"migrate-datasets": 11, "migrate-presentation": 11},
        OVERRIDE=route["target"],
        **route,
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    overrode = [line for line in ran.stdout.splitlines() if " overrode: " in line]
    assert len(overrode) == 2
    assert all(
        line.startswith(f"::warning::override_compatibility={route['target']}") for line in overrode
    )
    moved = [(f"migrate-{store}", f"--image={_INCOMING}") for store in _STORES]
    assert _updates(calls) == (moved if mode == "forward" else [])


@pytest.mark.parametrize(
    ("exits", "stopped"),
    [
        ({"migrate-presentation": 37}, ["presentation: operator_withdrawals_present"]),
        (
            {"migrate-datasets": 33, "migrate-presentation": 11},
            ["datasets: computed_address_withdrawals_present"],
        ),
        (
            {"migrate-datasets": 4, "migrate-presentation": 99},
            ["presentation: a code newer than this script"],
        ),
        (
            {"migrate-datasets": 20, "migrate-presentation": 28},
            ["datasets: v2_jobs_present", "presentation: component_withdrawals_present"],
        ),
    ],
    ids=["alone", "beside-an-overridable-one", "unnamed-beside-unchecked", "both-stores"],
)
@pytest.mark.parametrize("mode", ["rollback", "forward"])
@pytest.mark.parametrize("override", ["", "{target}", "{target} unread"])
def test_no_override_passes_a_code_that_must_never_be_overridden(
    tmp_path: Path, exits: dict, stopped: list, mode: str, override: str
):
    """The step names the code, and a forward deploy's jobs go back to the image they ran."""
    repo, older, newer = _history(tmp_path)
    route = _route(mode, older, newer)

    ran, calls, _ = _check(
        tmp_path, repo, mode=mode, exits=exits, OVERRIDE=override.format(**route), **route
    )

    assert ran.returncode == 5, ran.stdout + ran.stderr
    named = [
        line.removeprefix("::error::").split(" stopped the run.")[0]
        for line in ran.stdout.splitlines()
        if " stopped the run. No override" in line
    ]
    assert named == stopped
    returned = [(f"migrate-{store}", f"--image={_BEFORE}") for store in _STORES]
    assert _updates(calls)[-2:] == (returned if mode == "forward" else [])


@pytest.mark.parametrize("mode", ["rollback", "forward"])
@pytest.mark.parametrize(
    "unread",
    [
        {"exits": {"migrate-datasets": 4}},
        {"exits": {"migrate-datasets": ["", ""], "migrate-presentation": 11}},
        {"exits": {"migrate-datasets": 3}},
        {"fail": ["run jobs executions describe"], "WAIT_SECONDS": "0"},
        {"traffic": [{"revisionName": f"apis-{n}", "percent": 50} for n in (1, 2)]},
        {"SERVING_EXPECTED": "nothing"},
    ],
    ids=["unread", "no-status", "older-image", "timed-out", "split-traffic", "registry"],
)
def test_only_the_override_that_accepts_unread_state_passes_it(
    tmp_path: Path, unread: dict, mode: str
):
    """The commit alone does not, and the run says what may stand there."""
    repo, older, newer = _history(tmp_path)
    route = _route(mode, older, newer)

    for override in ("", route["target"]):
        ran, _, _ = _check(tmp_path, repo, mode=mode, OVERRIDE=override, **unread, **route)
        assert ran.returncode in (3, 4), ran.stdout + ran.stderr
        assert "withdrawn data may be shown again" in ran.stdout
        assert f"'{route['target']} unread'" in ran.stdout

    accepted = f"{route['target']} unread"
    ran, _, _ = _check(tmp_path, repo, mode=mode, OVERRIDE=accepted, **unread, **route)
    assert ran.returncode == 0, ran.stdout + ran.stderr


@pytest.mark.parametrize(("second", "code"), [(11, 0), (37, 5)])
def test_a_status_the_first_read_does_not_give_is_read_once_more(
    tmp_path: Path, second: int, code: int
):
    repo, older, newer = _history(tmp_path)
    route = _route("rollback", older, newer)

    ran, _, _ = _check(
        tmp_path,
        repo,
        mode="rollback",
        exits={"migrate-presentation": ["", second]},
        OVERRIDE=route["target"],
        **route,
    )

    assert ran.returncode == code, ran.stdout + ran.stderr


@pytest.mark.parametrize("image", [_SERVING, _BEFORE], ids=["serving", "job"])
@pytest.mark.parametrize("mode", ["rollback", "forward"])
def test_an_image_config_the_first_read_does_not_give_is_read_once_more(
    tmp_path: Path, mode: str, image: str
):
    repo, older, newer = _history(tmp_path)

    ran, _, _ = _check(tmp_path, repo, mode=mode, FAILS_ONCE=image, **_route(mode, older, newer))

    assert (tmp_path / "bin" / "docker.failed").exists()
    assert ran.returncode == 0, ran.stdout + ran.stderr


@pytest.mark.parametrize(
    ("image", "code"),
    [
        ("gcr.io/cloudrun/hello", 0),
        ("gcr.io/cloudrun/hello@sha256:abc", 0),
        (_SERVING, 4),
        ("host/repo/gcr.io/cloudrun/hello", 4),
    ],
)
def test_the_commit_alone_passes_a_fresh_projects_placeholder_image(
    tmp_path: Path, image: str, code: int
):
    """An image of ours whose config names no commit is no placeholder."""
    repo, older, newer = _history(tmp_path)

    ran, calls, _ = _check(
        tmp_path,
        repo,
        mode="forward",
        image=image,
        target=newer,
        serving_commit="unknown",
        SERVING_EXPECTED=image,
        newest=older,
        OVERRIDE=newer,
    )

    assert ran.returncode == code, ran.stdout + ran.stderr
    assert _executions(calls) == []


def test_the_slot_code_is_overridden_only_for_a_target_that_hides_cards_unstated(tmp_path: Path):
    """The script tests the target itself: it holds the protection and predates its line."""
    repo, before = _commit_with_migrations(tmp_path, _OLD_LAYOUT)
    commits = []
    for name in ("protected", "stated", "serving"):
        _git(repo, "commit", "-q", "--allow-empty", "-m", name)
        commits.append(_git(repo, "rev-parse", "HEAD"))
    protected, stated, serving = commits
    scripts = tmp_path / "scripts"
    shutil.copytree(_SCRIPTS, scripts)
    script = scripts / "deploy_compatibility.sh"
    text = script.read_text()
    for name, commit in (("SHARES_PROTECTED", protected), ("SHARES_STATED", stated)):
        text, found = re.subn(rf"^{name}=[0-9a-f]{{40}}$", f"{name}={commit}", text, flags=re.M)
        assert found == 1
    script.write_text(text)

    def check(target: str, override: str) -> int:
        return _check(
            tmp_path,
            repo,
            mode="rollback",
            scripts=scripts,
            target=target,
            serving_commit=serving,
            exits={"migrate-presentation": 10},
            OVERRIDE=override,
        )[0].returncode

    assert (check(protected, ""), check(protected, protected)) == (3, 0)
    for target in (before, stated):
        assert [check(target, word) for word in ("", target, f"{target} unread")] == [5, 5, 5]


@pytest.mark.parametrize(
    "override", ["yes", "unread", "{target}  unread", "{target} Unread", "{target} unread "]
)
def test_an_override_of_another_form_fails_before_any_check(tmp_path: Path, override: str):
    repo, older, newer = _history(tmp_path)

    route = _route("rollback", older, newer)

    ran, calls, _ = _check(
        tmp_path, repo, mode="rollback", OVERRIDE=override.format(**route), **route
    )

    assert ran.returncode == 1
    assert "does not name the commit this run deploys" in ran.stdout
    assert calls == []


@pytest.mark.parametrize("fault", ["split", "unknown-target", "no-build-commit"])
def test_a_state_the_check_cannot_read_is_unchecked(tmp_path: Path, fault: str):
    repo, older, newer = _history(tmp_path)
    route = _route("rollback", older, newer)
    traffic = None
    if fault == "split":
        traffic = [
            {"revisionName": "apis-1", "percent": 50},
            {"revisionName": "apis-2", "percent": 50},
        ]
    elif fault == "unknown-target":
        route["target"] = "e" * 40
    else:
        route["serving_commit"] = "unknown"

    ran, calls, _ = _check(tmp_path, repo, mode="rollback", traffic=traffic, **route)

    assert ran.returncode == 4
    assert len(_executions(calls)) == (0 if fault == "unknown-target" else 2)
    assert _updates(calls) == []


def test_the_first_deploy_over_a_pre_v2_serving_image_checks_both_stores(tmp_path: Path):
    """A forward deploy of this tree over an image built from the pre-v2 commit runs both
    checks in the incoming image over the pre-v2 manifests and proceeds with no override."""
    root = _SCRIPTS.parents[1]
    head = _git(root, "rev-parse", "HEAD")
    known = subprocess.run(
        ["git", "merge-base", "--is-ancestor", _PRE_V2, head], cwd=root, capture_output=True
    )
    if known.returncode != 0:
        pytest.skip(f"{_PRE_V2} is not in this clone; it needs a checkout with full history")
    pre_v2 = _git(root, "rev-parse", _PRE_V2)

    ran, calls, _ = _check(tmp_path, root, mode="forward", target=head, serving_commit=pre_v2)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "Both stores approve" in ran.stdout
    assert [(job, manifest) for job, manifest, _ in _executions(calls)] == [
        (f"migrate-{store}", json.loads((_FIXTURES / f"pre_v2_{store}.json").read_text()))
        for store in _STORES
    ]


_MIGRATION_JOBS = {
    "datasets": ("JOB_DATASETS_MIGRATE", "Run the datasets migration job"),
    "presentation": ("JOB_PRESENTATION_MIGRATE", "Run the presentation migration job"),
}


def _run_step(tmp_path: Path, step: dict) -> subprocess.CompletedProcess:
    """Runs a deploy step's script against the gcloud stand-in `_check` installed."""
    run = step["run"].replace("${{ steps.image.outputs.image }}", _INCOMING)
    for store, (variable, _) in _MIGRATION_JOBS.items():
        run = run.replace(f"${{{{ vars.{variable} }}}}", f"migrate-{store}")
    run = run.replace("${{ vars.REGION }}", "r").replace("${{ vars.PROJECT_ID }}", "p")
    assert "${{" not in run
    return subprocess.run(
        ["bash", "-c", run],
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


@pytest.mark.parametrize("fault", ["split", "no-build-commit", "unknown-serving-commit"])
def test_an_overridden_forward_check_that_stopped_early_still_moves_both_migration_jobs(
    tmp_path: Path, fault: str
):
    """The override carries a forward deploy past a check that stopped before it pointed either
    job anywhere. The step before each migration then points that job at the incoming image
    with its module's `up` args, so `up` never runs the image that served."""
    repo, older, newer = _history(tmp_path)
    route = _route("forward", older, newer)
    traffic = None
    if fault == "split":
        traffic = [
            {"revisionName": "apis-1", "percent": 50},
            {"revisionName": "apis-2", "percent": 50},
        ]
    elif fault == "no-build-commit":
        route["serving_commit"] = "unknown"
    else:
        route["serving_commit"] = "e" * 40

    ran, calls, _ = _check(
        tmp_path,
        repo,
        mode="forward",
        traffic=traffic,
        OVERRIDE=f"{route['target']} unread",
        **route,
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert _updates(calls) == []

    names = [step.get("name") for step in _steps()]
    forward = names.index(_step("forward_check")["name"])
    for store, (_, execute) in _MIGRATION_JOBS.items():
        update = _named(f"Point the {store} migration job at the new image")
        assert forward < names.index(update["name"]) == names.index(execute) - 1
        assert update["if"] == _named(execute)["if"]
        stepped = _run_step(tmp_path, update)
        assert stepped.returncode == 0, stepped.stdout + stepped.stderr
    state = json.loads((tmp_path / "gcloud.json").read_text())
    assert [call[3:6] for call in state["calls"] if call[:3] == ["run", "jobs", "update"]] == [
        [f"migrate-{store}", f"--image={_INCOMING}", f"--args=-m,{module},up"]
        for store, (_, module) in _STORES.items()
    ]


@pytest.mark.parametrize(
    "fault",
    [
        "run jobs describe migrate-presentation",
        f"run jobs update migrate-presentation --image={_INCOMING}",
    ],
    ids=["describe", "update"],
)
def test_a_forward_check_that_cannot_move_a_migration_job_fails_whatever_the_override(
    tmp_path: Path, fault: str
):
    """A job it cannot read stops it before it moves one. A job it moved goes back."""
    repo, older, newer = _history(tmp_path)
    route = _route("forward", older, newer)

    ran, calls, _ = _check(
        tmp_path, repo, mode="forward", fail=[fault], OVERRIDE=f"{route['target']} unread", **route
    )

    assert ran.returncode == 1
    assert "The override does not cover a migration job" in ran.stdout
    moved = "update" in fault
    assert (("migrate-datasets", f"--image={_BEFORE}") in _updates(calls)) == moved
    assert len(_executions(calls)) == moved


def test_a_rollback_to_a_target_without_the_dfo_data_tools_package_is_refused_first(
    tmp_path: Path,
):
    """The target's tree decides. The refusal comes before the login, so the run changes
    nothing, and names its code and the manual route."""
    step = _named("Refuse a rollback target without the dfo_data_tools package")
    names = [s.get("name") for s in _steps()]
    auth = next(i for i, s in enumerate(_steps()) if s.get("id") == "auth")
    assert names.index("Take the deploy scripts from the workflow's commit") + 1 == names.index(
        step["name"]
    )
    assert names.index(step["name"]) + 1 == auth
    assert step["if"] == (
        "steps.target.outputs.sha != ''"
        " && github.event_name == 'workflow_dispatch' && inputs.rollback"
    )
    repo, old = _commit_with_migrations(tmp_path, _OLD_LAYOUT)
    package = repo / "packages" / "dfo-data-tools" / "src" / "dfo_data_tools"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "package")
    current = _git(repo, "rev-parse", "HEAD")

    def refuse(target: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", "-c", step["run"]],
            cwd=repo,
            env={**os.environ, "TARGET": target},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    assert refuse(current).returncode == 0
    refused, unknown = refuse(old), refuse("e" * 40)
    assert (refused.returncode, unknown.returncode) == (1, 1)
    assert "::error::rollback_target_layout: " in refused.stdout
    assert "deploy/README.md" in refused.stdout
    assert "rollback_target_layout" not in unknown.stdout
