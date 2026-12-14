"""Stage the six distributions and validate the resulting spec-kit checkout."""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import check_package_data

ROOT = check_package_data.CONTRACT.parent
DISTRIBUTIONS = (
    "spec-kit",
    "frame-grammar",
    "descriptions",
    "provenance-docs",
    "dfo-spec-kit-components",
    "client-contract",
)
DIRECTORIES = ("docs", "policies", "schemas", "registries", "vectors/identity", "vectors/units")
VALIDATORS = (
    "validate_client_contract.py",
    "client_contract_jcs.py",
)


# The apis workspace resolves these imports centrally. The standalone
# distributions in spec-kit resolve them from neighbouring directories.
SIBLINGS = {
    "frame-grammar": ("dfo-spec-kit", "spec-kit"),
    "dfo-spec-kit-components": ("dfo-spec-kit-descriptions", "descriptions"),
}


def standalone_sources(staging: Path) -> None:
    for distribution, (dependency, sibling) in SIBLINGS.items():
        path = staging / "python" / distribution / "pyproject.toml"
        with path.open("a") as manifest:
            manifest.write(
                f'\n[tool.uv.sources]\n{dependency} = {{ path = "../{sibling}", editable = true }}\n'
            )


def check_order(target: Path) -> None:
    previous = target / "APIS_REVISION"
    if previous.is_file():
        revision = previous.read_text().strip()
        if (
            not re.fullmatch("[a-f0-9]{40}", revision)
            or subprocess.run(
                ["git", "merge-base", "--is-ancestor", revision, "HEAD"], cwd=ROOT, check=False
            ).returncode
        ):
            raise ValueError(f"Release does not descend from the last publication {revision}")


def stage(target: Path) -> None:
    """Replace the release payload, including the complete tools directory."""
    target = target.resolve()
    if target == ROOT or target in ROOT.parents or target == ROOT / "contract":
        raise ValueError("The mirror must be a separate checkout")
    if (
        target.exists()
        and any(target.iterdir())
        and not (target / "python/client-contract").is_dir()
    ):
        raise ValueError("Expected a spec-kit checkout or an empty staging directory")
    if (target / "APIS_REVISION").is_symlink():
        raise ValueError("Refusing a linked revision file")
    check_order(target)
    check_package_data.run()
    paths = {Path("contract", name): Path(name) for name in DIRECTORIES}
    paths.update({Path("packages", name): Path("python", name) for name in DISTRIBUTIONS})
    paths.update({Path("contract/tools", name): Path("tools", name) for name in VALIDATORS})
    outputs = {dest for dest in paths.values() if dest.parts[0] != "tools"} | {Path("tools")}
    for dest in outputs:
        if (target / dest).resolve() != target / dest:
            raise ValueError(f"Refusing a linked mirror path: {dest}")
    # Release checkouts contain caches after validation. Only tracked files belong in a tag.
    tracked = (
        subprocess.check_output(["git", "ls-files", "-z", "--", *paths], cwd=ROOT)
        .decode()
        .split("\0")
    )
    with tempfile.TemporaryDirectory() as work:
        staging = Path(work)
        for name in filter(None, tracked):
            path = Path(name)
            source = next(base for base in paths if path.is_relative_to(base))
            dest = staging / paths[source] / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, dest)
        for dest in paths.values():
            if not (staging / dest).exists():
                raise ValueError(f"Missing publication input for {dest}")
        standalone_sources(staging)
        subprocess.run(
            [sys.executable, "-B", "tools/validate_client_contract.py"], cwd=staging, check=True
        )
        (staging / "tools/README.md").write_text(
            "Run `python tools/validate_client_contract.py` from the mirror root. "
            "Other validators and tests run in the apis repository at APIS_REVISION. "
            "Paths under packages/ and contract/ in the imported documentation refer to that checkout.\n"
        )
        for dest in outputs:
            output = target / dest
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.is_dir():
                shutil.rmtree(output)
            shutil.move(staging / dest, output)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    (target / "APIS_REVISION").write_text(revision)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target", type=Path, nargs="?", help="spec-kit checkout, omitted for a dry run"
    )
    args = parser.parse_args()
    if args.target is None:
        with tempfile.TemporaryDirectory() as tmp:
            stage(Path(tmp))
    else:
        stage(args.target)


if __name__ == "__main__":
    main()
