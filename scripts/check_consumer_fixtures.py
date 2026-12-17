"""Reproduce the four Step 5 fixture sets from committed revisions, offline.

Run from a clean API checkout with the projection dependencies installed.
Use trusted repositories only. Node runs the website's fixture modules with
the dependencies installed in that checkout for the selected revision.

    python -m scripts.check_consumer_fixtures \\
        --website ../website HEAD --sdk ../sdk HEAD --ai ../ai HEAD

A match checks the recorded inputs, approved differences, imports and projected
answers. It cannot establish equality for unrecorded or unprojectable answers.
Repeat --check-producer NAME=REV for consumers generated on another API commit.
Only the expected manifest stamp changes. All outputs are regenerated here.
Exit 0 for a match, 1 for drift, or 3 for unused approvals alone.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
import tempfile
from collections.abc import Sequence
from pathlib import Path

from scripts import project_consumer_fixtures as fixtures

# Studio re-recorded these cases on v2. Retain the v1 sources for comparison
# while still discovering new imports elsewhere on the candidate.
_AI_V1 = "89f078c6161ee580d2c4ad91fb64f6ca0ec667d3"
# Pin the hashes independently of the files and manifest under test.
_AI_ORIGINALS = "5b5c10f228ccabb94e297326fc782baeed4de635"
_RECORDINGS = (
    "evals/src/evals/planner_entry/cases",
    "services/harness/tests/fixtures/cards/chart_parity_replies.json",
    "evals/tests/planner_entry/planner_entry_data/us-oda-kenya-scope.json",
    "evals/tests/planner_entry/planner_entry_data/growth-uk-oda-kenya.json",
)
_PATHS = {
    "website": ("src", "pnpm-lock.yaml"),
    "sdk": ("python/tests/data", "python/tests/data-v2"),
    "ai": (
        "evals",
        "packages/common/tests",
        "packages/testkit",
        "services/data-mcp/tests/fixtures",
        "services/data-mcp/tests/fixtures-v2",
        "services/data-mcp/tests/contract-v2",
        "services/harness/tests",
    ),
}
_CONTRACTS = (
    "src/lib/search/v2/test/fixtures/contract-openapi.json",
    "services/data-mcp/tests/contract-v2/openapi.json",
)


def _revision(repo: Path, ref: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
        text=True,
    ).strip()


def _extract(root: Path, repo: Path, revision: str, paths: Sequence[str]) -> None:
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "-C", str(repo), "archive", revision, "--", *paths],
            stdout=archive,
            check=True,
        )
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            tar.extractall(root, filter="data")


def _original_hashes(repo: Path) -> dict[str, str]:
    directory = fixtures.DEFAULT_MANIFEST["consumers"]["ai"]["out"]
    manifest = f"{_AI_ORIGINALS}:{directory}/{fixtures.MANIFEST_NAME}"
    data = subprocess.check_output(["git", "-C", str(repo), "show", manifest])
    return {row["v2"]: row["v1_sha256"] for row in json.loads(data)["rows"] if "v2" in row}


def _copy_errors(root: Path, originals: dict[str, str]) -> list[str]:
    contract = fixtures.REPO_ROOT / "src/dfo_apis/v2/openapi.json"
    errors = [
        f"contract differs: {path}"
        for path in _CONTRACTS
        if not (root / path).is_file() or (root / path).read_bytes() != contract.read_bytes()
    ]
    for consumer in fixtures.DEFAULT_MANIFEST["consumers"].values():
        directory = root / consumer["out"]
        actual = {file.name for file in directory.glob("*.json")}
        errors.extend(
            f"Unlisted answer: {consumer['out']}/{name}"
            for name in sorted(actual - fixtures._listed(directory))
        )
    ai = root / fixtures.DEFAULT_MANIFEST["consumers"]["ai"]["out"]
    if not (ai / fixtures.MANIFEST_NAME).is_file():
        return [*errors, "Missing AI manifest"]
    saved = {
        path.name: fixtures.v1_sha256(json.loads(path.read_bytes()))
        for path in (ai / "v1").glob("*.json")
    }
    errors.extend(
        f"AI original differs: {name}"
        for name in sorted(originals.keys() | saved.keys())
        if saved.get(name) != originals.get(name)
    )
    return errors


def _website_modules(repo: Path, root: Path) -> Path:
    """Require the installed pnpm dependency graph for the archived revision."""
    modules = repo / "node_modules"
    installed = modules / ".pnpm/lock.yaml"
    if (
        not (modules / "@developmentfinance/client").is_dir()
        or not installed.is_file()
        or installed.read_bytes() != (root / "pnpm-lock.yaml").read_bytes()
    ):
        raise SystemExit("Install the website candidate's dependencies with pnpm first.")
    return modules


def main(argv: Sequence[str] | None = None) -> int:
    """Compare the candidate commits without changing any checkout."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in _PATHS:
        parser.add_argument(f"--{name}", nargs=2, metavar=("PATH", "REV"), required=True)
    parser.add_argument(
        "--check-producer",
        action="append",
        metavar="NAME=REV",
        help="expected API producer of a consumer manifest",
    )
    args = parser.parse_args(argv)
    apis = fixtures.REPO_ROOT
    if subprocess.check_output(["git", "-C", str(apis), "status", "--porcelain"]):
        parser.error("run from a clean API checkout")
    print("apis", _revision(apis, "HEAD"))
    with tempfile.TemporaryDirectory() as scratch:
        # The three consumers have disjoint fixture paths, as the generator's
        # single output tree requires. Only the API contract stays in place.
        root = Path(scratch)
        (root / "contract").symlink_to(apis / "contract", target_is_directory=True)
        project = ["--out", scratch, "--check"]
        for producer in args.check_producer or ():
            project += ["--check-producer", producer]
        for name, paths in _PATHS.items():
            path, ref = getattr(args, name)
            repo = Path(path).resolve()
            revision = _revision(repo, ref)
            print(name, revision)
            _extract(root, repo, revision, paths)
            if name == "ai":
                print("AI v1 recordings", _AI_V1)
                _extract(root, repo, _AI_V1, _RECORDINGS)
            if name == "website":
                (root / "node_modules").symlink_to(
                    _website_modules(repo, root), target_is_directory=True
                )
            project += ["--repo", f"{name}={scratch}"]
        status = fixtures.main(project)
        errors = _copy_errors(root, _original_hashes(Path(args.ai[0]).resolve()))
        for error in errors:
            print(error)
        if not errors:
            print("The contract copies and saved AI originals match.")
        return 1 if errors else status


if __name__ == "__main__":
    raise SystemExit(main())
