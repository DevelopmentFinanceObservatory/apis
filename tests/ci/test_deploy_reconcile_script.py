"""Test `deploy_reconcile.sh`, alone and after `deploy_decide.sh` on a same-commit retry."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.ci import cloud_run_fake
from tests.ci.test_deploy_decide_script import (
    _JOBS,
    _SERVING,
    _SERVING_DIGEST,
    _STAGED,
    _STAGED_DIGEST,
    _commit,
    _git,
    _image_for,
    _run_decide,
)

_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "deploy_reconcile.sh"


def _service(*, spec_traffic: list, status_traffic: list, template: str = "") -> dict:
    return {
        "spec": {
            "template": {"spec": {"containers": [{"image": template}]}},
            "traffic": spec_traffic,
        },
        "status": {
            "latestCreatedRevisionName": _STAGED,
            "latestReadyRevisionName": _STAGED,
            "traffic": status_traffic,
        },
    }


def _install(bin_dir: Path, service: dict, *, job_images: dict[str, str], fail_updates: tuple = ()):
    return cloud_run_fake.install(
        bin_dir,
        service=service,
        revisions={_SERVING: _SERVING_DIGEST, _STAGED: _STAGED_DIGEST},
        jobs=job_images,
        fail_updates=fail_updates,
    )


def _run_reconcile(bin_dir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(_SCRIPT)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SERVICE": "dfo-apis-dev",
            "JOBS": " ".join(_JOBS),
            "REGION": "northamerica-northeast1",
            "PROJECT_ID": "dev-fin-observatory",
        },
    )


def _updates(state: Path) -> list[str]:
    return [call for call in cloud_run_fake.read(state)["calls"] if " update " in f" {call} "]


@pytest.mark.parametrize(
    "behind",
    [(), (_JOBS[1],), _JOBS],
    ids=["matching", "graph-release-differing", "all-differing"],
)
def test_each_job_moves_to_the_serving_image_only_when_it_runs_another(
    tmp_path: Path, behind: tuple[str, ...]
):
    """A revision with the `candidate` tag and no traffic does not serve."""
    service = _service(
        spec_traffic=[
            {"percent": 100, "revisionName": _SERVING},
            {"revisionName": _STAGED, "tag": "candidate"},
        ],
        status_traffic=[
            {"percent": 100, "revisionName": _SERVING},
            {"revisionName": _STAGED, "tag": "candidate"},
        ],
    )
    state = _install(
        tmp_path / "bin",
        service,
        job_images={
            job: "host/repo/dfo-apis@sha256:old" if job in behind else _SERVING_DIGEST
            for job in _JOBS
        },
    )

    ran = _run_reconcile(tmp_path / "bin")

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert cloud_run_fake.read(state)["jobs"] == dict.fromkeys(_JOBS, _SERVING_DIGEST)
    assert _updates(state) == [
        f"run jobs update {job} --image={_SERVING_DIGEST} --quiet" for job in behind
    ]


@pytest.mark.parametrize("fault", ["describe", "update"])
def test_a_job_that_cannot_be_returned_leaves_no_later_job_behind(tmp_path: Path, fault: str):
    """The first job cannot be read or updated; every later job still moves, and the script
    fails at the end naming the first."""
    serving = [{"percent": 100, "revisionName": _SERVING}]
    service = _service(spec_traffic=serving, status_traffic=serving)
    jobs = dict.fromkeys(_JOBS, "host/repo/dfo-apis@sha256:old")
    if fault == "describe":
        del jobs[_JOBS[0]]
    state = _install(
        tmp_path / "bin",
        service,
        job_images=jobs,
        fail_updates=(_JOBS[0],) if fault == "update" else (),
    )

    ran = _run_reconcile(tmp_path / "bin")

    assert ran.returncode == 1
    after = cloud_run_fake.read(state)["jobs"]
    assert {job: after.get(job) for job in _JOBS[1:]} == dict.fromkeys(_JOBS[1:], _SERVING_DIGEST)
    assert ran.stdout.splitlines()[-1].endswith(f": {_JOBS[0]}.")


def test_traffic_split_across_images_warns_and_leaves_the_job(tmp_path: Path):
    split = [
        {"percent": 50, "revisionName": _SERVING},
        {"percent": 50, "revisionName": _STAGED},
    ]
    old = dict.fromkeys(_JOBS, "host/repo/dfo-apis@sha256:old")
    state = _install(
        tmp_path / "bin", _service(spec_traffic=split, status_traffic=split), job_images=old
    )

    ran = _run_reconcile(tmp_path / "bin")

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "::warning::" in ran.stdout
    assert _updates(state) == []
    assert cloud_run_fake.read(state)["jobs"] == old


def test_unparseable_service_json_exits_nonzero_with_its_own_error(tmp_path: Path):
    state = _install(
        tmp_path / "bin",
        "{not json",  # type: ignore[arg-type]
        job_images=dict.fromkeys(_JOBS, _SERVING_DIGEST),
    )

    ran = _run_reconcile(tmp_path / "bin")

    assert ran.returncode == 1
    assert "::error::" in ran.stderr
    assert "JSONDecodeError" in ran.stderr
    assert _updates(state) == []


_PINNED_PREVIOUS = [
    {"percent": 100, "revisionName": _SERVING},
    {"revisionName": _STAGED, "tag": "candidate"},
]
_PINNED_CANDIDATE = [
    {"percent": 100, "revisionName": _STAGED},
    {"revisionName": _STAGED, "tag": "candidate"},
]
_RELEASED = [{"percent": 100, "latestRevision": True, "revisionName": _STAGED}]


@pytest.mark.parametrize(
    ("spec_traffic", "status_traffic", "serving"),
    [
        # Cancelled before Cloud Run received the traffic move: the stage pinned traffic to the
        # previous revision, and nothing makes traffic follow the candidate.
        (_PINNED_PREVIOUS, _PINNED_PREVIOUS, _SERVING_DIGEST),
        # Cancelled after the traffic move, before the scheduled job's update.
        (_PINNED_CANDIDATE, _PINNED_CANDIDATE, _STAGED_DIGEST),
        # The scheduled job's update failed and the run went on to release the service.
        ([{"percent": 100, "latestRevision": True}], _RELEASED, _STAGED_DIGEST),
    ],
    ids=["cancelled-before-move", "cancelled-after-move", "failed-job-update"],
)
def test_a_same_commit_retry_deploys_and_points_the_job_at_the_serving_image(
    tmp_path: Path, spec_traffic: list, status_traffic: list, serving: str
):
    """The job stays on the previous image in each state, and the retry's decide step deploys
    whatever the traffic, so its reconcile step leaves the job on the image that serves."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    sha = _commit(repo, "init", {"src/app.py": "1\n"})
    bin_dir = tmp_path / "bin"
    state = _install(
        bin_dir,
        _service(
            spec_traffic=spec_traffic, status_traffic=status_traffic, template=_image_for(sha)
        ),
        job_images=dict.fromkeys(_JOBS, _SERVING_DIGEST),
    )

    decided, output = _run_decide(repo, bin_dir, tmp_path, target=sha)
    reconciled = _run_reconcile(bin_dir)

    assert decided.returncode == 0, decided.stdout + decided.stderr
    assert output == "deploy=true\n"
    assert reconciled.returncode == 0, reconciled.stdout + reconciled.stderr
    assert cloud_run_fake.read(state)["jobs"] == dict.fromkeys(_JOBS, serving)
