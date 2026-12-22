#!/usr/bin/env python3
"""Write the migration manifests of a commit for both stores, with git alone.

deploy_compatibility.sh runs this for the commit whose image the check runs against: the
serving image's commit on a forward deploy, the target on a rollback. It reads the commit's
tree and blobs and runs none of its code, so it works for any commit the clone holds,
whatever its layout.

A store's migration directory is the `migrations` directory beside the one `migrate.py` at
the commit that sets `_BOOKKEEPING_TABLE` to the store's bookkeeping table. The module and
its migrations have moved between releases, so the directory is found at the commit rather
than assumed.

Each manifest is the shape `verify-compatible --other-manifest` reads:
`{"bookkeeping_table": T, "migrations": {name: sha256}}`, one entry per `*.sql` blob
directly under the directory, the digest taken over the blob's raw bytes, sorted by name.

A module that honours store rows without a migration of its own, such as one that hides
withdrawn data, states it in a line `HONOURS = "<protection>"`. When any module under `src` at
the commit has such a line, both manifests also hold `"honours": [name, ...]`, sorted. The key
is left out otherwise, so a check that predates it still reads the manifest.

Usage: migration_manifests.py COMMIT OUT_DIR
       migration_manifests.py --honours COMMIT

Writes OUT_DIR/datasets.json and OUT_DIR/presentation.json and prints one line per store
naming its directory and file count. Exits 1 with `::error::` when the commit is unknown, a
store has no such `migrate.py` or more than one, or its directory holds no migration.
`--honours` prints the protections COMMIT states, one to a line.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

STORES = {
    "datasets": "datasets.dataset_store_schema_migrations",
    "presentation": "presentation.presentation_store_schema_migrations",
}
_TABLE = re.compile(r'^_BOOKKEEPING_TABLE = "([a-z_.]+)"$', re.MULTILINE)
# Both a Python and a POSIX extended expression, since `git grep` finds the lines.
_HONOURS = r'^HONOURS = "([a-z][a-z0-9_]*)"$'


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def _tree(commit: str) -> dict[str, str]:
    """Every blob at `commit`, path to object id."""
    blobs: dict[str, str] = {}
    for entry in _git("ls-tree", "-r", "-z", "--full-tree", commit).split(b"\0"):
        if not entry:
            continue
        meta, path = entry.decode().split("\t", 1)
        _mode, kind, oid = meta.split()
        if kind == "blob":
            blobs[path] = oid
    return blobs


def _directory(blobs: dict[str, str], *, table: str, commit: str) -> str:
    modules = [
        path
        for path, oid in blobs.items()
        if path.endswith("/migrate.py")
        and table in _TABLE.findall(_git("cat-file", "blob", oid).decode(errors="replace"))
    ]
    if len(modules) != 1:
        raise LookupError(f"{commit} has {len(modules)} migrate.py modules for {table}: {modules}")
    return modules[0].rsplit("/", 1)[0] + "/migrations"


def _honours(commit: str) -> list[str]:
    """The protections the modules under `src` state at `commit`, sorted."""
    ran = subprocess.run(
        ["git", "grep", "-hE", _HONOURS, commit, "--", ":(top)src/*.py"], capture_output=True
    )
    if ran.returncode > 1:  # 1 is no match
        raise subprocess.CalledProcessError(ran.returncode, ran.args, ran.stdout, ran.stderr)
    return sorted(set(re.findall(_HONOURS, ran.stdout.decode(), re.MULTILINE)))


def manifests(commit: str) -> dict[str, tuple[str, dict]]:
    """Each store's directory and manifest at `commit`."""
    blobs = _tree(commit)
    honours = _honours(commit)
    found: dict[str, tuple[str, dict]] = {}
    for store, table in STORES.items():
        directory = _directory(blobs, table=table, commit=commit)
        migrations = {
            path.rsplit("/", 1)[1]: hashlib.sha256(_git("cat-file", "blob", oid)).hexdigest()
            for path, oid in sorted(blobs.items())
            if path.rsplit("/", 1)[0] == directory and path.endswith(".sql")
        }
        if not migrations:
            raise LookupError(f"{directory} at {commit} holds no migration")
        manifest: dict = {"bookkeeping_table": table, "migrations": migrations}
        if honours:
            manifest["honours"] = honours
        found[store] = (directory, manifest)
    return found


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("::error::usage: migration_manifests.py COMMIT OUT_DIR, or --honours COMMIT")
        return 1
    stated = argv[0] == "--honours"
    commit = argv[1] if stated else argv[0]
    try:
        if stated:
            print("\n".join(_honours(commit)))
            return 0
        found = manifests(commit)
    except (LookupError, subprocess.CalledProcessError) as exc:
        detail = (
            exc.stderr.decode().strip() if isinstance(exc, subprocess.CalledProcessError) else exc
        )
        print(f"::error::Cannot build the migration manifests of {commit}: {detail}")
        return 1
    out = argv[1]
    Path(out).mkdir(parents=True, exist_ok=True)
    for store, (directory, manifest) in found.items():
        Path(out, f"{store}.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
        print(f"{store}: {len(manifest['migrations'])} migrations in {directory} at {commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
