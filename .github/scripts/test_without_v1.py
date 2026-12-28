"""Exercise the same removal in a temporary checkout or write it to a clean worktree."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(".github/scripts/remove_v1.patch")
# The trial runs this script and its inputs inside the stripped copy, so only `--write`
# deletes them.
TRIAL = (
    Path(".github/scripts/test_without_v1.py"),
    PATCH,
    Path("v1-folders.txt"),
    Path("v1-tests.txt"),
)


def paths(root: Path) -> list[Path]:
    # Retire the v1 wire comparison and the v1-only rehearsal with their callers.
    result = [
        Path(".github/workflows/rehearsal.yml"),
        Path("contract/tools/served_openapi.py"),
        Path("contract/tools/tests/test_served_openapi.py"),
        Path("tests/apis/live_refresh/wire_pairs.json"),
        Path("scripts/local-stack/seed.py"),
        Path("scripts/local-stack/smoke.py"),
        Path("scripts/sentence_panel/run.py"),
        Path("scripts/v1_wire_gate.py"),
        Path("scripts/v1_wire_gate_data"),
        Path("scripts/v1_wire_gate_legs"),
        Path("scripts/v1_wire_gate_probe.py"),
    ]
    for manifest, directory in (("v1-folders.txt", "src"), ("v1-tests.txt", "tests")):
        entries = [
            Path(line)
            for line in (root / manifest).read_text().splitlines()
            if line and not line.startswith("#")
        ]
        if not entries:
            raise ValueError(f"{manifest} is empty")
        for path in entries:
            if (
                len(path.parts) < 3
                or path.parts[0] != directory
                or ".." in path.parts
                or (root / path).resolve() != root / path
                or (directory == "tests" and path.suffix != ".py")
                or any(old == path or old in path.parents or path in old.parents for old in result)
            ):
                raise ValueError(f"Unsafe or overlapping removal in {manifest}: {path}")
            result.append(path)
    return result


def checkout(target: Path) -> None:
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    )
    for name in filter(None, names.split(b"\0")):
        path = Path(os.fsdecode(name))
        source = ROOT / path
        if not source.resolve().is_relative_to(ROOT):
            raise ValueError(f"Outside the checkout: {path}")
        if source.is_file():
            (target / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / path, follow_symlinks=False)


def remove(root: Path) -> None:
    targets = paths(root)
    missing = [path for path in targets if not (root / path).exists()]
    if missing:
        raise ValueError(f"Partial removal: {missing}")
    fixture = root / "tests/conformance/route_metadata.json"
    retained = {"datasets_post_publish", "presentation_put_share_import"}
    rows = [row for row in json.loads(fixture.read_text()) if row["operation_id"] in retained]
    if {row["operation_id"] for row in rows} != retained or len(rows) != len(retained):
        raise ValueError("Missing or repeated route in the retained contract")
    subprocess.run(["git", "apply", PATCH], cwd=root, check=True)
    fixture.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    for path in targets:
        target = root / path
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    print(f"Removed {len(targets)} paths from the trial", flush=True)


def imports() -> None:
    import importlib

    root = Path.cwd()
    names = set()
    for source in [root / "src", *sorted(root.glob("packages/*/src"))]:
        for path in sorted(source.rglob("*.py")):
            parts = path.relative_to(source).with_suffix("").parts
            name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
            module = importlib.import_module(name)
            if not module.__file__ or Path(module.__file__).resolve() != path:
                raise RuntimeError(f"Resolved {name} outside the trial: {module.__file__}")
            names.add(name)
    if "dfo_apis.app" not in names or "search.engine.app" not in names:
        raise RuntimeError("Missing service entry points")
    print(f"Imported {len(names)} modules", flush=True)


def main(args: list[str]) -> int:
    if args == ["--write"]:
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
            raise SystemExit("Use a clean worktree for --write")
        remove(ROOT)
        for path in TRIAL:
            (ROOT / path).unlink()
        return 0
    if args == ["--imports"]:
        imports()
        return 0
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve()
        checkout(root)
        remove(root)
        env = dict(os.environ, PYTHONPATH=str(root / "src"))
        for key in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "UV_NO_SYNC"):
            env.pop(key, None)
        groups = (
            ["--all-packages", "--group", "lint", "--group", "typecheck"]
            if args == ["--check"]
            else ["--group", "test"]
        )
        subprocess.run(
            [
                "uv",
                "sync",
                "--quiet",
                "--frozen",
                "--no-default-groups",
                *groups,
                "--extra",
                "engine",
                "--extra",
                "datasets",
                "--extra",
                "graph",
                "--extra",
                "eval",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        tools = root / ".venv/bin"
        if args == ["--check"]:
            for command in (
                [tools / "python", root / ".github/scripts/test_without_v1.py", "--imports"],
                [tools / "ty", "check"],
                [tools / "lint-imports"],
            ):
                subprocess.run(command, cwd=root, env=env, check=True)
            return 0
        if not args:
            raise SystemExit("Pass --check, --write or pytest arguments")
        # All shards must start from the same durations, including on reruns.
        for name in (".test_durations", "deletion.durations"):
            if (ROOT / name).is_file():
                shutil.copyfile(ROOT / name, root / name)
        result = subprocess.call([tools / "python", "-m", "pytest", *args], cwd=root, env=env)
        if (
            result == 0
            and "--durations-path=deletion.durations" in args
            and "--store-durations" in args
        ):
            shutil.copyfile(root / "deletion.durations", ROOT / "deletion.durations")
        return result


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
