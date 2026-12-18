"""The dispatched rollback route: target resolution, the scripts' commit, the manifests git
builds for the other image, and the compatibility check the newer image runs, with stand-ins for
gh, gcloud and docker."""

from __future__ import annotations

import hashlib
import json
import os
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
    assert calls.splitlines() == [f"api repos/org/apis/compare/{target}...{_TIP} --jq .status"]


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


def test_the_rollback_check_runs_twice_in_the_serving_image_the_second_right_before_the_switch():
    """The first check comes before the build and every catalogue step; the second reuses the
    serving image the first read and runs right before the worker and traffic move. No
    migration job runs on a rollback. The checkout keeps full history, which the manifest
    builder reads."""
    names = [step.get("name") for step in _steps()]
    first, again = _step("rollback_check"), _step("rollback_check_again")
    build = next(i for i, step in enumerate(_steps()) if step.get("id") == "build")
    catalogue = names.index("Ensure a compatible origin catalogue is published")

    assert names.index(first["name"]) < build < catalogue
    assert (
        names.index(again["name"]) + 1
        == names.index("Point the datasets worker at the new image")
        == names.index("Move traffic to the candidate revision") - 1
    )
    rollback = (
        "steps.decide.outputs.deploy == 'true'"
        " && github.event_name == 'workflow_dispatch' && inputs.rollback"
    )
    for step in (first, again):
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
            datasets_migrate.read_manifest(json.dumps(manifest), bookkeeping_table=table)
            == manifest["migrations"]
        )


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

# Stands in for `gcloud run`; any other command fails. State: the service's traffic and each
# job's task exit status (None succeeds).
_GCLOUD = """#!/usr/bin/env python3
import json, sys
from pathlib import Path

state_path = Path({state!r})
state = json.loads(state_path.read_text())
args = sys.argv[1:]
state["calls"].append(args)
state_path.write_text(json.dumps(state))
words = " ".join(args)
if words.startswith("run services describe"):
    print(json.dumps({{"status": {{"traffic": state["traffic"]}}}}))
elif words.startswith("run revisions describe"):
    print(state["revisions"][args[3]])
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
    print(state["exits"][execution.removesuffix("-x")])
else:
    sys.exit(2)
"""

_DOCKER = """#!/bin/bash
[ "$1 $2 $3 $4" = "buildx imagetools inspect $SERVING_EXPECTED" ] || exit 9
echo "{\\"config\\": {\\"Env\\": [\\"PATH=/bin\\", \\"DFO_BUILD_COMMIT=$SERVING_COMMIT\\"]}}"
"""


def _check(
    tmp_path: Path,
    repo: Path,
    *,
    mode: str,
    target: str,
    exits: dict[str, int | None] | None = None,
    traffic: list[dict] | None = None,
    **env: str,
) -> tuple[subprocess.CompletedProcess, list[list[str]], str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    state = tmp_path / "gcloud.json"
    state.write_text(
        json.dumps(
            {
                "traffic": traffic or [{"revisionName": "apis-1", "percent": 100}],
                "revisions": {"apis-1": _SERVING, "apis-2": "host/repo/dfo-apis@sha256:other"},
                "exits": exits or {},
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
        ["bash", str(_SCRIPTS / "deploy_compatibility.sh")],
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


def test_a_rollback_checks_both_stores_in_the_serving_image_against_the_targets_git_manifest(
    tmp_path: Path,
):
    """The serving image runs each store's `verify-compatible`, as an execution of that store's
    migration job pointed at it, over the manifest git built from the target commit and from
    nothing else: the serving commit, checked out and newer, holds another migration. No image
    of the target runs."""
    repo, target = _commit_with_migrations(tmp_path, _OLD_LAYOUT)
    serving_commit = _later_commit(repo)

    ran, calls, output = _check(
        tmp_path, repo, mode="rollback", target=target, SERVING_COMMIT=serving_commit
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert output == f"serving={_SERVING}\n"
    updates = [call for call in calls if call[:3] == ["run", "jobs", "update"]]
    assert [(call[3], call[4]) for call in updates] == [
        ("migrate-datasets", f"--image={_SERVING}"),
        ("migrate-presentation", f"--image={_SERVING}"),
    ]
    assert _executions(calls) == [
        (
            f"migrate-{store}",
            _expected_manifest(store),
            ["-m", module, "verify-compatible", "--other-manifest-env", "DFO_OTHER_MANIFEST"],
        )
        for store, (_, module) in _STORES.items()
    ]
    assert all("--async" in call for call in calls if call[:3] == ["run", "jobs", "execute"])
    assert f"against the migrations of {target}." in ran.stdout


def test_a_rollback_to_the_serving_images_own_commit_stops_before_the_check(tmp_path: Path):
    """A manifest carries no image identity, so the serving image's own manifest would approve
    itself; a target equal to its build commit rolls nothing back and fails."""
    repo, target = _commit_with_migrations(tmp_path, _OLD_LAYOUT)

    ran, calls, _ = _check(
        tmp_path, repo, mode="rollback", target=target, SERVING_COMMIT=target, OVERRIDE=target
    )

    assert ran.returncode == 1
    assert f"was built from {target}, the rollback target" in ran.stdout
    assert _executions(calls) == []


def test_the_second_rollback_check_reuses_the_serving_image_the_first_read(tmp_path: Path):
    repo, target = _commit_with_migrations(tmp_path, _OLD_LAYOUT)
    earlier = "host/repo/dfo-apis@sha256:earlier"

    ran, calls, output = _check(
        tmp_path, repo, mode="rollback", target=target, SERVING_IMAGE=earlier
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert output == f"serving={earlier}\n"
    assert not [call for call in calls if call[:2] == ["run", "services"]]
    assert {call[4] for call in calls if call[:3] == ["run", "jobs", "update"]} == {
        f"--image={earlier}"
    }


@pytest.mark.parametrize(
    ("exits", "code", "failures"),
    [
        pytest.param({"migrate-datasets": 3}, 3, [("datasets", "refused", 3)], id="refused"),
        pytest.param(
            {"migrate-presentation": 4}, 4, [("presentation", "unchecked", 4)], id="unchecked"
        ),
        pytest.param({"migrate-datasets": 1}, 4, [("datasets", "unchecked", 1)], id="other"),
        pytest.param(
            {"migrate-datasets": 4, "migrate-presentation": 3},
            3,
            [("datasets", "unchecked", 4), ("presentation", "refused", 3)],
            id="both",
        ),
    ],
)
@pytest.mark.parametrize("mode", ["rollback", "forward"])
def test_a_refusal_or_an_unchecked_store_stops_the_run(
    tmp_path: Path, exits: dict, code: int, failures: list, mode: str
):
    """The task's exit status decides: 3 refuses and any other failure is unchecked. Both stop
    the step after both stores ran, each naming its class, its execution and a log query an
    operator can paste. The script reads no logs itself."""
    repo, commit = _commit_with_migrations(tmp_path, _OLD_LAYOUT)

    ran, calls, _ = _check(
        tmp_path,
        repo,
        mode=mode,
        target="d" * 40 if mode == "forward" else commit,
        exits=exits,
        CHECKER=_INCOMING,
        SERVING_COMMIT=commit,
    )

    assert ran.returncode == code
    assert len(_executions(calls)) == 2
    errors = [line for line in ran.stdout.splitlines() if line.startswith("::error::")]
    for store, kind, exit_code in failures:
        execution = f"migrate-{store}-x"
        line = next(e for e in errors if e.startswith(f"::error::{store}: "))
        assert line.startswith(
            f"::error::{store}: {kind} (exit {exit_code}) in execution {execution}."
        )
        assert line.endswith(
            f'gcloud logging read \'labels."run.googleapis.com/execution_name"="{execution}"\''
            " --project=p --freshness=1d --format='value(jsonPayload,textPayload)'"
        )
    assert not [call for call in calls if call[0] == "logging"]
    assert "override_compatibility" in ran.stdout


def test_a_manifest_over_the_variable_limit_is_unchecked_before_its_execution(tmp_path: Path):
    repo, target = _commit_with_migrations(tmp_path, _OLD_LAYOUT, extra=400)

    ran, calls, _ = _check(tmp_path, repo, mode="rollback", target=target)

    assert ran.returncode == 4
    assert "over Cloud Run's 32768-byte limit" in ran.stdout
    assert [job for job, _, _ in _executions(calls)] == ["migrate-presentation"]


def test_the_typed_override_turns_each_failure_into_a_warning_it_names(tmp_path: Path):
    repo, target = _commit_with_migrations(tmp_path, _OLD_LAYOUT)

    ran, _, _ = _check(
        tmp_path,
        repo,
        mode="rollback",
        target=target,
        exits={"migrate-datasets": 3, "migrate-presentation": 4},
        OVERRIDE=target,
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    overrode = [line for line in ran.stdout.splitlines() if " overrode: " in line]
    assert len(overrode) == 2
    assert all(line.startswith(f"::warning::override_compatibility={target}") for line in overrode)


def test_an_override_naming_another_commit_fails_before_any_check(tmp_path: Path):
    repo, target = _commit_with_migrations(tmp_path, _OLD_LAYOUT)

    ran, calls, _ = _check(tmp_path, repo, mode="rollback", target=target, OVERRIDE="yes")

    assert ran.returncode == 1
    assert "does not name the commit this run deploys" in ran.stdout
    assert calls == []


@pytest.mark.parametrize("fault", ["split", "unknown-target"])
def test_a_state_the_check_cannot_read_is_unchecked(tmp_path: Path, fault: str):
    repo, target = _commit_with_migrations(tmp_path, _OLD_LAYOUT)
    traffic = None
    if fault == "split":
        traffic = [
            {"revisionName": "apis-1", "percent": 50},
            {"revisionName": "apis-2", "percent": 50},
        ]
    else:
        target = "e" * 40

    ran, calls, _ = _check(tmp_path, repo, mode="rollback", target=target, traffic=traffic)

    assert ran.returncode == 4
    assert _executions(calls) == []


def test_a_forward_deploy_checks_in_the_incoming_image_against_the_serving_commits_manifest(
    tmp_path: Path,
):
    """The serving image's build commit, read from its config, names the manifest, not the
    target or the checked-out commit, which hold another migration; the check runs in the
    incoming image."""
    repo, serving_commit = _commit_with_migrations(tmp_path, _OLD_LAYOUT)
    target = _later_commit(repo)

    ran, calls, _ = _check(
        tmp_path,
        repo,
        mode="forward",
        target=target,
        CHECKER=_INCOMING,
        SERVING_COMMIT=serving_commit,
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert {call[4] for call in calls if call[:3] == ["run", "jobs", "update"]} == {
        f"--image={_INCOMING}"
    }
    assert [manifest for _, manifest, _ in _executions(calls)] == [
        _expected_manifest(store) for store in _STORES
    ]
    assert f"against the migrations of {serving_commit}." in ran.stdout


def test_a_serving_image_without_a_build_commit_is_unchecked(tmp_path: Path):
    repo, _ = _commit_with_migrations(tmp_path, _OLD_LAYOUT)

    ran, calls, _ = _check(
        tmp_path,
        repo,
        mode="forward",
        target="d" * 40,
        CHECKER=_INCOMING,
        SERVING_COMMIT="unknown",
    )

    assert ran.returncode == 4
    assert "names no build commit" in ran.stdout
    assert _executions(calls) == []
