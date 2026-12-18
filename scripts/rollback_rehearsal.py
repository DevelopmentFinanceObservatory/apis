"""Rehearse the first deploy of the head over the previous image, and its rollback.

    python scripts/rollback_rehearsal.py --previous DIR --head DIR \\
        --pg-host H --pg-port P --pg-user U --pg-password W [--work DIR]

Each tree runs with its own interpreter (`<tree>/.venv/bin/python`, or `--previous-python`
and `--head-python`) from its own root. The Postgres server is a throwaway one: the script
creates the stores' roles and its own `rehearsal_datasets` and `rehearsal_presentation`
databases on it, and drops them first when they exist. The `--pg-user` role must be able to
create roles and databases.

The legs run in order over both stores, Datasets and Presentation:

1. control: the previous tree imports, migrates the fresh databases, and passes the smoke.
2. forward: the head's `verify-compatible` against the previous tree's manifest approves,
   and the head's `migrate up` applies files.
3. head smoke: the head passes the smoke with no `DFO_V2_*` setting, and afterwards every
   v2 state table the check names holds no row.
4. head check: the head's check against the previous manifest exits 0.
5. previous on head schema: the previous tree's smoke passes over the head-migrated stores,
   finishing an operation the head created and reading a share the head wrote, and each of
   its maintenance tasks in `MAINTENANCE_TASKS` that exists there exits 0 with no error line.
6. roll forward: the head's `migrate up` applies nothing, and its smoke passes over the rows
   the previous tree wrote.
7. v2 refusal: the head seeds one row of each v2 state kind with the v2 settings on, and its
   check against the previous manifest exits 3 with exactly the codes of the head's state table.
8. v2 refusal with a queued job: the head queues a v2 build job, and the Datasets check adds
   `precondition_rows` (the approval of `1003_v2_jobs.sql`) to the state codes.

What the rehearsal does not prove:

- The worker leg delivers each operation to the tree's own run route, which claims it, but
  the runner is a stub that finishes the row, so no v1 mint runs.
- Both trees serve one graph release, built once by the previous tree's test support, since
  that support differs between the trees; neither tree's own release builder is checked.
- The leg 7 seeds are shaped so no approval precondition matches (the job finished, the
  component withdrawn by a released v1 refill), so leg 7 sees the state codes alone and leg 8
  alone shows a precondition refusal.

The smoke is `scripts/rollback_rehearsal_data/agent.py`: one fixed set of v1 requests and one
worker operation, the same file for every smoke leg and both trees. It reads no graph and
calls no model. Both trees read one graph release, which the previous tree's test support
builds once, and each tree's own fake origin catalogue, which must be byte-identical in both
(`SHARED_FAKES`).

The previous tree's manifest is built with git alone, from the commit its root has checked
out, in the format `migrate verify-compatible --other-manifest` reads.

Each leg prints its item counts and a verdict line. The script stops at the first failed leg,
names it, and exits 1. A leg fails when any of its counts is zero.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

AGENT = Path(__file__).resolve().parent / "rollback_rehearsal_data" / "agent.py"
SHARED_FAKES = ("tests/data_tools/indexes/origin_catalogue/fake_catalogue.py",)
"""Test doubles both trees import in the smoke, compared by hash."""

DATASETS = "datasets"
PRESENTATION = "presentation"
DATABASES = {DATASETS: "rehearsal_datasets", PRESENTATION: "rehearsal_presentation"}
MIGRATE = {
    DATASETS: "dfo_apis.stores.database.migrate",
    PRESENTATION: "dfo_apis.presentation.store.migrate",
}
MIGRATIONS_DIR = {
    DATASETS: "src/dfo_apis/stores/database/migrations",
    PRESENTATION: "src/dfo_apis/presentation/store/migrations",
}
BOOKKEEPING = {
    DATASETS: "datasets.dataset_store_schema_migrations",
    PRESENTATION: "presentation.presentation_store_schema_migrations",
}
RUNTIME_PASSWORD = "rehearsal-runtime"
ROLES = {
    "runtime-placeholder@ci.dev": True,
    "worker-placeholder@ci.dev": True,
    "presentation-runtime-placeholder@ci.dev": True,
    "reference_gate_reader": False,
}
"""The stores' roles, and whether each logs in."""


MAINTENANCE_TASKS = ("settle", "age-operations", "recover", "rewrite-warnings", "backfill-warnings")
"""The maintenance tasks a rollback runs, of which leg 5 runs those the previous tree has."""
TASK_ERROR = re.compile(
    r'"severity": "(ERROR|CRITICAL)"|datasets_(memo_cleanup|maintenance)_failed'
)

V2_SETTINGS = {
    "DFO_V2_IDENTITY": "true",
    "DFO_V2_KEEPING": "true",
    "DFO_V2_DEFINITION_ROWS": "true",
    "DFO_V2_COMPONENT_WRITES": "true",
    "DFO_V2_LIVE_SLOT_PASS": "true",
    "DFO_V2_MOUNT_SERVICE": "true",
    "DFO_V2_MOUNT_DATASETS": "true",
    "DFO_V2_MOUNT_JOBS": "true",
    "DFO_V2_MOUNT_SEARCH": "true",
}
OFFLINE_SETTINGS = {
    "DFO_DATASETS_SURFACE": "1",
    "DFO_PRESENTATION_SURFACE": "1",
    "DFO_GRAPH_SURFACE": "0",
    "DFO_SKILLS_SURFACE": "0",
    "SEARCH_GRAPH_BASE": "https://graph.offline.invalid",
    "DATASETS_GRAPH_BASE_URL": "https://graph.offline.invalid",
    "DATASETS_SDMX_BASE_URL": "https://sdmx.offline.invalid",
    "DATASETS_ARTIFACT_BUCKET_WORKING": "rehearsal-working",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "rehearsal-pinned",
    "DFO_LOCAL_STACK": "1",
    "STORAGE_EMULATOR_HOST": "http://127.0.0.1:9",
    "DFO_TASKS_QUEUE": "projects/rehearsal/locations/offline/queues/operations",
    "DFO_WORKER_URL": "https://worker.rehearsal.invalid",
    "DFO_WORKER_INVOKER_SERVICE_ACCOUNT": "invoker@rehearsal.invalid",
    "DFO_CALLER_HMAC_KEY": "rehearsal-caller-key",
    "DFO_PUBLIC_SITE_URL": "https://site.example",
    "DFO_FREEZE_HEAP": "false",
}
"""Production defaults with every outside service unreachable: graph, SDMX and Cloud Tasks
hosts that do not resolve, and a storage emulator on a closed port."""


class LegFailed(Exception):
    def __init__(self, leg: str, reason: str) -> None:
        super().__init__(f"{leg}: {reason}")
        self.leg = leg
        self.reason = reason


@dataclasses.dataclass(frozen=True)
class Tree:
    name: str
    root: Path
    python: Path


@dataclasses.dataclass(frozen=True)
class Ran:
    code: int
    out: str
    err: str


class Server(Protocol):
    """The throwaway Postgres server."""

    def reset(self) -> None:
        """Create the roles, and drop and create the rehearsal's databases."""

    def count(self, store: str, sql: str) -> int:
        """The single integer `sql` selects from `store`'s database."""


Runner = Callable[[Tree, Sequence[str], Mapping[str, str]], Ran]


@dataclasses.dataclass
class Rehearsal:
    previous: Tree
    head: Tree
    server: Server
    run: Runner
    store_env: dict[str, str]
    work: Path
    manifests: dict[str, Path] = dataclasses.field(default_factory=dict)
    say: Callable[[str], None] = print
    _state: dict[str, dict[str, str]] | None = None

    def state_checks(self) -> dict[str, dict[str, str]]:
        """The head's state table (`migrate.V2_STATE`), read through the head's agent: each
        store's state codes and the SQL counting the rows behind each."""
        if self._state is None:
            ran = self.call(self.head, [str(AGENT), "v2-state"])
            table = last_json(ran.out)
            if ran.code != 0 or not table:
                raise LegFailed(
                    "state table", f"the head's state table is unreadable: {ran.err[-2000:]}"
                )
            self._state = {store: table[BOOKKEEPING[store]] for store in (DATASETS, PRESENTATION)}
        return self._state

    def state_codes(self) -> dict[str, frozenset[str]]:
        return {store: frozenset(rows) for store, rows in self.state_checks().items()}

    def env(self, *, v2: bool = False) -> dict[str, str]:
        settings = {
            **OFFLINE_SETTINGS,
            **self.store_env,
            "GRAPH_RELEASE_URI": (self.work / "release" / "releases").as_uri(),
            "RESOLVEKIT_CACHE_DIR": str(self.work / "resolvekit"),
        }
        return {**settings, **V2_SETTINGS} if v2 else settings

    def call(self, tree: Tree, args: Sequence[str], *, v2: bool = False) -> Ran:
        return self.run(tree, args, self.env(v2=v2))

    def smoke(self, tree: Tree, state: Path, leg: str, *, others: bool = True) -> dict[str, int]:
        ran = self.call(tree, [str(AGENT), "smoke", str(state), tree.name])
        report = last_json(ran.out)
        if ran.code != 0 or report is None:
            failures = report["failures"] if report else ran.err[-3000:]
            raise LegFailed(leg, f"the {tree.name} smoke failed: {failures}")
        counts = {f"smoke_{name}": value for name, value in report["counts"].items()}
        if not others:
            # The first smoke has no other tree's rows to read.
            counts = {name: value for name, value in counts.items() if "other_trees" not in name}
        return counts

    def migrate_up(self, tree: Tree, leg: str) -> dict[str, int]:
        counts = {}
        for store in (DATASETS, PRESENTATION):
            before = self.applied(store)
            ran = self.call(tree, ["-m", MIGRATE[store], "up"])
            if ran.code != 0:
                raise LegFailed(leg, f"{tree.name} {MIGRATE[store]} up failed: {ran.err[-3000:]}")
            counts[f"{store}_applied_files"] = self.applied(store) - before
        return counts

    def applied(self, store: str) -> int:
        try:
            return self.server.count(store, f"SELECT count(*) FROM {BOOKKEEPING[store]}")
        except LookupError:
            return 0

    def check(self, store: str) -> tuple[int, list[dict[str, object]]]:
        """The head's `verify-compatible` against the previous manifest of `store`."""
        ran = self.call(
            self.head,
            [
                "-m",
                MIGRATE[store],
                "verify-compatible",
                "--other-manifest",
                str(self.manifests[store]),
            ],
        )
        lines = [json.loads(line) for line in ran.out.splitlines() if line.startswith("{")]
        if ran.code not in (0, 3):
            raise LegFailed("check", f"{store} check exited {ran.code}: {lines or ran.err[-2000:]}")
        return ran.code, lines


def last_json(text: str) -> dict | None:
    for line in reversed(text.splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    return None


def require_items(leg: str, counts: Mapping[str, int]) -> None:
    empty = sorted(name for name, value in counts.items() if value == 0)
    if not counts or empty:
        raise LegFailed(leg, f"covered no items: {empty or 'no counts'}")


def control(r: Rehearsal) -> dict[str, int]:
    leg = "control"
    imported = r.call(
        r.previous,
        [
            "-c",
            "import dfo_apis.app, dfo_apis.datasets.doors.worker.app, dfo_apis.maintenance.cli",
        ],
    )
    if imported.code != 0:
        raise LegFailed(leg, f"the previous tree does not import: {imported.err[-2000:]}")
    r.server.reset()
    counts = r.migrate_up(r.previous, leg)
    counts |= r.smoke(r.previous, r.work / "state.json", leg, others=False)
    return counts


def forward(r: Rehearsal) -> dict[str, int]:
    leg = "forward"
    counts = {}
    for store in (DATASETS, PRESENTATION):
        code, lines = r.check(store)
        if code != 0:
            raise LegFailed(leg, f"the head's forward check refused {store}: {lines}")
        counts[f"{store}_files_the_previous_lacks"] = len(lines[-1].get("lacked", []))
    return counts | r.migrate_up(r.head, leg)


def head_smoke(r: Rehearsal) -> dict[str, int]:
    leg = "head smoke"
    counts = r.smoke(r.head, r.work / "state.json", leg)
    for store, rows in r.state_checks().items():
        code, lines = r.check(store)
        if code != 0:
            raise LegFailed(leg, f"the {store} state check refused after the head smoke: {lines}")
        held = {name: r.server.count(store, sql) for name, sql in rows.items()}
        if any(held.values()):
            raise LegFailed(leg, f"v2 rows after the head smoke at defaults: {held}")
        counts[f"{store}_v2_tables_empty"] = len(held)
    return counts


def head_check(r: Rehearsal) -> dict[str, int]:
    counts = {}
    for store in (DATASETS, PRESENTATION):
        code, lines = r.check(store)
        if code != 0:
            raise LegFailed("head check", f"{store} refused: {lines}")
        counts[f"{store}_compatible"] = sum(1 for line in lines if line.get("compatible"))
    return counts


def maintenance_tasks(r: Rehearsal) -> list[str]:
    ran = r.call(r.previous, ["-m", "dfo_apis.maintenance.cli", "--help"])
    listed = re.search(r"\{([a-z0-9,-]+)\}", ran.out)
    present = set(listed.group(1).split(",")) if listed else set()
    return [task for task in MAINTENANCE_TASKS if task in present]


def previous_on_head(r: Rehearsal) -> dict[str, int]:
    leg = "previous on head schema"
    counts = r.smoke(r.previous, r.work / "state.json", leg)
    tasks = maintenance_tasks(r)
    for task in tasks:
        ran = r.call(r.previous, ["-m", "dfo_apis.maintenance.cli", task])
        output = ran.out + ran.err
        if ran.code != 0 or TASK_ERROR.search(output):
            raise LegFailed(leg, f"maintenance {task} exited {ran.code}: {output[-3000:]}")
    counts["maintenance_tasks"] = len(tasks)
    return counts


def roll_forward(r: Rehearsal) -> dict[str, int]:
    leg = "roll forward"
    applied = r.migrate_up(r.head, leg)
    if any(applied.values()):
        raise LegFailed(leg, f"the head's migrate up applied files on roll forward: {applied}")
    counts = {f"{store}_recorded_files": r.applied(store) for store in (DATASETS, PRESENTATION)}
    counts |= r.smoke(r.head, r.work / "state.json", leg)
    return counts


def expect_refusals(
    r: Rehearsal, leg: str, expected: Mapping[str, frozenset[str]]
) -> dict[str, int]:
    """Each store's check against the previous manifest exits 3 with exactly `expected`."""
    counts = {}
    for store, codes in expected.items():
        code, lines = r.check(store)
        refused = {str(line["refused"]) for line in lines if "refused" in line}
        if code != 3 or refused != codes:
            raise LegFailed(
                leg,
                f"{store} check exited {code} with {sorted(refused)}, not 3 with {sorted(codes)}",
            )
        counts[f"{store}_refusals"] = len(refused)
    return counts


def v2_refusal(r: Rehearsal) -> dict[str, int]:
    leg = "v2 refusal"
    seeded = r.call(r.head, [str(AGENT), "seed-v2"], v2=True)
    if seeded.code != 0:
        raise LegFailed(leg, f"the v2 seed failed: {seeded.err[-3000:]}")
    return expect_refusals(r, leg, r.state_codes())


def queued_job_refusal(r: Rehearsal) -> dict[str, int]:
    leg = "v2 refusal with a queued job"
    queued = r.call(r.head, [str(AGENT), "queue-v2-job"], v2=True)
    if queued.code != 0:
        raise LegFailed(leg, f"the queued v2 job failed: {queued.err[-3000:]}")
    return expect_refusals(r, leg, {DATASETS: r.state_codes()[DATASETS] | {"precondition_rows"}})


LEGS: tuple[tuple[str, Callable[[Rehearsal], dict[str, int]]], ...] = (
    ("control", control),
    ("forward", forward),
    ("head smoke", head_smoke),
    ("head check", head_check),
    ("previous on head schema", previous_on_head),
    ("roll forward", roll_forward),
    ("v2 refusal", v2_refusal),
    ("v2 refusal with a queued job", queued_job_refusal),
)


def rehearse(
    r: Rehearsal, legs: Sequence[tuple[str, Callable[[Rehearsal], dict[str, int]]]] = LEGS
) -> int:
    for number, (name, leg) in enumerate(legs, start=1):
        try:
            counts = leg(r)
            r.say(f"leg {number} {name}: {json.dumps(counts, sort_keys=True)}")
            require_items(name, counts)
        except LegFailed as failed:
            r.say(f"leg {number} {name}: FAIL {failed.reason}")
            r.say(f"rehearsal failed at leg {number} ({name})")
            return 1
        r.say(f"leg {number} {name}: PASS")
    r.say(f"rehearsal passed: {len(legs)} legs")
    return 0


def git(root: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True).stdout


def build_manifest(root: Path, store: str) -> dict[str, object]:
    """The migration manifest of `store` at `root`'s checked-out commit, read from git."""
    commit = git(root, "rev-parse", "HEAD").decode().strip()
    migrations = {}
    for line in (
        git(root, "ls-tree", commit, "--", MIGRATIONS_DIR[store] + "/").decode().splitlines()
    ):
        meta, path = line.split("\t", 1)
        _mode, kind, oid = meta.split()
        name = path.rsplit("/", 1)[-1]
        if kind == "blob" and name.endswith(".sql"):
            migrations[name] = hashlib.sha256(git(root, "cat-file", "blob", oid)).hexdigest()
    if not migrations:
        raise SystemExit(f"no migrations under {MIGRATIONS_DIR[store]} at {root} {commit}")
    return {"bookkeeping_table": BOOKKEEPING[store], "migrations": dict(sorted(migrations.items()))}


def differing_fakes(previous: Path, head: Path) -> list[str]:
    def digest(path: Path) -> str | None:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None

    return [
        name
        for name in SHARED_FAKES
        if digest(previous / name) is None or digest(previous / name) != digest(head / name)
    ]


def subprocess_runner(tree: Tree, args: Sequence[str], env: Mapping[str, str]) -> Ran:
    completed = subprocess.run(
        [str(tree.python), "-B", *args],
        cwd=tree.root,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", "/tmp"),
            "PYTHONDONTWRITEBYTECODE": "1",
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    return Ran(completed.returncode, completed.stdout, completed.stderr)


@dataclasses.dataclass
class PostgresServer:
    host: str
    port: int
    user: str
    password: str

    def _connect(self, database: str):
        import pg8000.native

        return pg8000.native.Connection(
            self.user, host=self.host, port=self.port, password=self.password, database=database
        )

    def reset(self) -> None:
        connection = self._connect("postgres")
        try:
            for role, login in ROLES.items():
                if not connection.run("SELECT 1 FROM pg_roles WHERE rolname = :r", r=role):
                    connection.run(f'CREATE ROLE "{role}" NOLOGIN')
                if login:
                    connection.run(f"ALTER ROLE \"{role}\" LOGIN PASSWORD '{RUNTIME_PASSWORD}'")
            for database in DATABASES.values():
                connection.run(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)')
                connection.run(f'CREATE DATABASE "{database}"')
        finally:
            connection.close()

    def count(self, store: str, sql: str) -> int:
        import pg8000.exceptions

        connection = self._connect(DATABASES[store])
        try:
            return int(connection.run(sql)[0][0])
        except pg8000.exceptions.DatabaseError as error:
            if "does not exist" in str(error):
                raise LookupError(str(error)) from error
            raise
        finally:
            connection.close()


def store_env(server: PostgresServer) -> dict[str, str]:
    env = {}
    for store, prefix in ((DATASETS, "DATASET_STORE"), (PRESENTATION, "PRESENTATION_STORE")):
        env |= {
            f"{prefix}_HOST": server.host,
            f"{prefix}_PORT": str(server.port),
            f"{prefix}_DATABASE": DATABASES[store],
            f"{prefix}_MIGRATOR_DB_USER": server.user,
            f"{prefix}_MIGRATOR_DB_PASSWORD": server.password,
            f"{prefix}_RUNTIME_DB_PASSWORD": RUNTIME_PASSWORD,
        }
    return env | {
        "DATASET_STORE_RUNTIME_DB_USER": "runtime-placeholder@ci.dev",
        "DATASET_STORE_WORKER_DB_USER": "worker-placeholder@ci.dev",
        "PRESENTATION_STORE_RUNTIME_DB_USER": "presentation-runtime-placeholder@ci.dev",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--previous-python", type=Path)
    parser.add_argument("--head-python", type=Path)
    parser.add_argument("--pg-host", default="127.0.0.1")
    parser.add_argument("--pg-port", type=int, required=True)
    parser.add_argument("--pg-user", default="postgres")
    parser.add_argument("--pg-password", required=True)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args(argv)

    previous, head = (
        Tree(name, root.resolve(), (python or root / ".venv/bin/python").absolute())
        for name, root, python in (
            ("previous", args.previous, args.previous_python),
            ("head", args.head, args.head_python),
        )
    )
    for tree in (previous, head):
        if not (tree.root / "src" / "dfo_apis").is_dir():
            print(f"the {tree.name} tree is not a dfo-apis source tree: {tree.root}")
            return 1
        if not tree.python.exists():
            print(f"the {tree.name} tree has no interpreter at {tree.python}")
            return 1
    differ = differing_fakes(previous.root, head.root)
    if differ:
        print(f"the shared fakes differ between the trees: {differ}")
        return 1
    print(f"previous {git(previous.root, 'rev-parse', 'HEAD').decode().strip()} at {previous.root}")
    print(f"head {git(head.root, 'rev-parse', 'HEAD').decode().strip()} at {head.root}")

    work = args.work or Path(tempfile.mkdtemp(prefix="rollback-rehearsal-"))
    work.mkdir(parents=True, exist_ok=True)
    (work / "state.json").unlink(missing_ok=True)
    server = PostgresServer(args.pg_host, args.pg_port, args.pg_user, args.pg_password)
    rehearsal = Rehearsal(
        previous=previous,
        head=head,
        server=server,
        run=subprocess_runner,
        store_env=store_env(server),
        work=work,
    )
    for store in (DATASETS, PRESENTATION):
        manifest = build_manifest(previous.root, store)
        path = work / f"previous_{store}.json"
        path.write_text(json.dumps(manifest, indent=1))
        rehearsal.manifests[store] = path
        print(f"previous {store} manifest: {len(manifest['migrations'])} files")
    released = rehearsal.call(previous, [str(AGENT), "release", str(work / "release")])
    if released.code != 0:
        print(f"the previous tree could not build the graph release: {released.err[-3000:]}")
        return 1
    return rehearse(rehearsal)


if __name__ == "__main__":
    sys.exit(main())
