"""Check that every workflow's setup-uv step installs the uv the Dockerfile copies in.

CI resolves and tests with the uv that `astral-sh/setup-uv` installs, and the image builds
with the uv binary the Dockerfile takes from the uv image. One version on both sides means
a lock that CI accepts is a lock the image build accepts.
"""

import re
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = _ROOT / ".github" / "workflows"


def _dockerfile_uv_version() -> str:
    match = re.search(
        r"^FROM\b.*\bghcr\.io/astral-sh/uv:(\d+\.\d+\.\d+)@sha256:[0-9a-f]{64}\s+AS\s+uv\s*$",
        (_ROOT / "Dockerfile").read_text(),
        re.MULTILINE,
    )
    assert match, "Dockerfile has no `FROM ghcr.io/astral-sh/uv:<version>@sha256:... AS uv` stage"
    return match.group(1)


def _setup_uv_versions() -> dict[str, str | None]:
    versions = {}
    for path in sorted(_WORKFLOWS.glob("*.yml")):
        for job_name, job in yaml.safe_load(path.read_text())["jobs"].items():
            for index, step in enumerate(job.get("steps", [])):
                if str(step.get("uses", "")).startswith("astral-sh/setup-uv@"):
                    version = step.get("with", {}).get("version")
                    versions[f"{path.name}:{job_name}:{index}"] = version
    return versions


def test_every_setup_uv_step_pins_the_dockerfile_uv_version():
    expected = _dockerfile_uv_version()
    versions = _setup_uv_versions()

    assert versions, "no setup-uv steps found under .github/workflows"
    assert {step: version for step, version in versions.items() if version != expected} == {}
