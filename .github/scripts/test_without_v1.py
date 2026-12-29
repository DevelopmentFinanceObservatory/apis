"""Exercise the same removal in a temporary checkout or write it to a clean worktree."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote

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
# Recorded answers, whose documentation links take the route that the patch makes the default.
SNAPSHOTS = Path("tests/fixtures/first_answer_place_scenarios.json")
# `deploy_warm.sh` takes a checkout without this package for an image without the `/api` routes.
WARM_PROBE_MARKER = Path("src/dfo_apis/skills")
# Phrases of lines that a patch hunk would hold whole, though other changes to the guide edit
# the rest of them.
TAKEDOWN_GUIDE = Path("deploy/takedown.md")
TAKEDOWN_WORDING = (
    (
        "`ids /api/datasets/spec_.../versions` | `spec_...@cv_...`, with the dataset from your "
        "link |",
        "`ids /v2/datasets/spec_.../versions` | The `cv_...` of the period your link was public. "
        "The list leaves out each version that only `/api` had, so it can be empty or lack yours. "
        "Ask the people who maintain the API to read those from `datasets.version_record`, and "
        "write each as `spec_...@cv_...` |",
    ),
    (
        "`ids /api/presentation/shares/SHARE_ID`",
        '`ids "/v2/components/SHARE_ID?expand=items"`',
    ),
    (
        "`ids` prints a `cv_...` alone for a `/v2` version, and `spec_...@cv_...` for an `/api` "
        "one |",
        "`ids` prints a `cv_...` alone for a `/v2` version, and `spec_...@cv_...` for an `/api` "
        "one. If it prints `not_found`, the share was never moved to `/v2`, or is private, though "
        "its page can be open. Ask the people who maintain the API to read the versions its "
        "cards show, and write each as `spec_...@cv_...`. For a `live` share they are in "
        "`presentation.share_slot_check`, in the row of the slot's current card and revision. "
        "For a `snapshot`, or a slot with no such row, they are in `presentation.share_slot`. "
        "What a slot showed on an earlier date is in `presentation.served_frame` |",
    ),
    (
        "| The `cv_...` marked `(version)` |",
        "| The `cv_...` marked `(version)`. If it prints `not_found` for a `cmp_...`, the chart "
        "was never moved to `/v2`, or is private: ask for the `frame_ref` in its "
        "`stored_intent`, in `presentation.component_revision` |",
    ),
    (
        "**The reason is public**, since `/api` quotes it to anyone who asks for the version, so "
        "leave out",
        "The reason stays on record with the version, so leave out",
    ),
    (
        "nothing starts the `/api` builds: `figures_hidden_until_built`",
        "nothing starts those builds: `figures_hidden_until_built`",
    ),
    (
        "The reply names `version_withdrawn`, `version_replaced`, or `snapshot_revoked`. If it",
        "The reply names `version_withdrawn` or `version_replaced`. For a `spec_...@cv_...` that "
        "only `/api` had it is `version_unknown`, as it was before the takedown, so it proves "
        "nothing: go by `state`, and by the pages in step 8. If the reply",
    ),
    (
        "If the reply is `version_expired`, there are no rows to read.",
        "If the reply is `version_expired`, or `version_unknown` for a `spec_...@cv_...`, there "
        "are no rows to read.",
    ),
    (
        "a sum or a selection that `/api` made after the lift",
        "a sum or a selection made on `/api` after the lift",
    ),
    (
        "Do not send a `/v/...` or `/api/...` address: it gives raw data and no page.",
        "Do not send a `/v/...` address, which gives raw data and no page, or an `/api/...` one, "
        "which answers nothing.",
    ),
    (
        'so check it with `rows "$VERSION"`.',
        'so check it with `rows "$VERSION"`. For a `spec_...@cv_...` that answers '
        "`version_unknown`, do the dry run again: it lists the version in `would_revoke` while it "
        "is public.",
    ),
    ("and some requests to `/api` answer 503", "and some requests answer 503"),
    ("It replaces the public one in `REASON`", "It replaces the one in `REASON`"),
    (
        "If it prints `New questions are not answered now`, put the same question to `ask-api`. "
        "Each line",
        "If it prints `New questions are not answered now`, Search answers no new question, so do "
        "this when `DFO_V2_IDENTITY` is on. Each line",
    ),
    (
        ', or `ids "/api/datasets/spec_.../versions"` after `ask-api`, and read them',
        ", and read them",
    ),
    (
        "A 410 has two possible causes:\n\n- On `/api`, `snapshot_revoked` can mean that no build has "
        "run. `/api` checks the source again only after 15 minutes. Wait that long and send the "
        "command again. If the second answer is a 410 too, a build ran and found the withdrawn "
        "rows again.\n- On `/v2`, the lift",
        "The lift",
    ),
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
        # Scripts that mint, list members or resolve through a v1 route, with their inputs.
        Path(".github/workflows/datasets-bench.yml"),
        Path("scripts/bench_datasets.py"),
        Path("scripts/closest_match_confusion.py"),
        Path("scripts/measure_house_move_nouls.py"),
        Path("scripts/probe_ledger_admission.py"),
        Path("tests/fixtures/house_move_labels.yaml"),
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
    if WARM_PROBE_MARKER not in result:
        raise ValueError(
            f"v1-folders.txt must list {WARM_PROBE_MARKER}, which deploy_warm.sh reads"
        )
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


def with_v2_links(snapshots: str) -> str:
    text, count = re.subn(
        r'"/api/graph/documentation/([^"]+)"',
        lambda link: f'"/v2/graph/node/detail?id={quote(link[1], safe="")}"',
        snapshots,
    )
    if not count or '"/api/' in text:
        raise ValueError(f"Missing or unknown /api links in {SNAPSHOTS}")
    return text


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
    guide = root / TAKEDOWN_GUIDE
    text = guide.read_text()
    for old, new in TAKEDOWN_WORDING:
        if text.count(old) != 1:
            raise ValueError(f"Not once in {TAKEDOWN_GUIDE}: {old}")
        text = text.replace(old, new)
    guide.write_text(text)
    snapshots = root / SNAPSHOTS
    snapshots.write_text(with_v2_links(snapshots.read_text()))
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
