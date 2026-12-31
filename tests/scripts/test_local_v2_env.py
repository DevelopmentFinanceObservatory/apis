"""The local server recipes start an app that serves `/v2`."""

import re
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dfo_apis.app import create_v2_app
from dfo_apis.datasets.runtime.config import DatasetsSettings
from dfo_apis.datasets.serving.operations.task_client import TaskClientSettings

_ROOT = Path(__file__).resolve().parents[2]
_SETTINGS = _ROOT / "scripts" / "local_v2_env.sh"


def _exported(cwd: Path, **env: str) -> tuple[dict[str, str], str]:
    """The environment after sourcing the settings in `cwd`, where the script reads `.env`, and
    what the script printed."""
    script = f'set -euo pipefail; source "{_SETTINGS}"; env -0'
    run = subprocess.run(
        ["bash", "-c", script],
        cwd=cwd,
        env={"PATH": "/usr/bin:/bin", "SEARCH_GRAPH_BASE": "https://graph.test", **env},
        capture_output=True,
        text=True,
        check=True,
    )
    return dict(line.split("=", 1) for line in run.stdout.split("\0") if line), run.stderr


@pytest.mark.parametrize("recipe", ["_dev APP:", "eval-app PORT:"])
def test_the_recipe_sources_the_settings_before_it_starts_the_app(recipe):
    body = (_ROOT / "justfile").read_text().split(f"\n{recipe}\n", 1)[1]
    body = re.split(r"\n(?=\S)", body, maxsplit=1)[0]

    graph, settings, app = (
        body.index(text)
        for text in ("export SEARCH_GRAPH_BASE=", "source scripts/local_v2_env.sh", "uvicorn")
    )
    assert graph < settings < app


def test_an_app_started_with_the_settings_serves_v2(tmp_path, monkeypatch):
    exported, _ = _exported(tmp_path)
    for name, value in exported.items():
        if name.startswith(("DFO_", "DATASET")):
            monkeypatch.setenv(name, value)

    client = TestClient(create_v2_app())

    assert client.get("/v2").status_code == 200
    # The lifespan reads these two, which the client above does not enter.
    settings = DatasetsSettings.from_env()
    for bucket in (settings.artifact_bucket_working, settings.artifact_bucket_pinned):
        assert bucket.endswith(".invalid"), "nobody can register a bucket under this domain"
    assert TaskClientSettings.from_env().worker_url == exported["DFO_WORKER_URL"]


def test_settings_already_made_keep_their_values(tmp_path):
    (tmp_path / ".env").write_text(
        "DATASET_STORE_INSTANCE_CONNECTION_NAME=project:region:store\nDFO_WORKER_URL=http://worker.test\n"
    )

    exported, _ = _exported(tmp_path, DFO_PUBLIC_SITE_URL="https://site.test")

    assert exported["DFO_PUBLIC_SITE_URL"] == "https://site.test"
    assert exported["DATASETS_GRAPH_BASE_URL"] == "https://graph.test/core/api"
    # The app reads these two from `.env`, which gives way to an exported name.
    assert not exported.keys() & {
        "DFO_WORKER_URL",
        "DATASET_STORE_HOST",
        "DATASET_STORE_RUNTIME_DB_USER",
    }


@pytest.mark.parametrize(
    ("dotenv", "env", "store"),
    [
        (None, {}, "127.0.0.1"),
        (
            "DATASET_STORE_INSTANCE_CONNECTION_NAME=project:region:store\n",
            {},
            "project:region:store",
        ),
        ("DATASET_STORE_HOST=other.test\n", {"DATASET_STORE_HOST": "db.test"}, "db.test"),
    ],
)
def test_the_script_prints_the_store_the_app_writes_to(tmp_path, dotenv, env, store):
    if dotenv is not None:
        (tmp_path / ".env").write_text(dotenv)

    _, printed = _exported(tmp_path, **env)

    assert store in printed


@pytest.mark.parametrize(
    ("dotenv", "env"),
    [
        ("DATASET_STORE_INSTANCE_CONNECTION_NAME=\n", {}),
        ("DATASET_STORE_INSTANCE_CONNECTION_NAME= \nDATASET_STORE_HOST=\n", {}),
        (
            "DATASET_STORE_INSTANCE_CONNECTION_NAME=project:region:store\n",
            {"DATASET_STORE_INSTANCE_CONNECTION_NAME": ""},
        ),
    ],
)
def test_a_blank_store_name_leaves_the_app_on_the_local_stack(tmp_path, dotenv, env):
    (tmp_path / ".env").write_text(dotenv)

    exported, _ = _exported(tmp_path, **env)

    assert (exported["DATASET_STORE_HOST"], exported["DATASET_STORE_PORT"]) == (
        "127.0.0.1",
        "55418",
    )
