"""Rehearse the first deploy of the head over the previous image, and its rollback.

    python scripts/rollback_rehearsal.py --previous DIR --head DIR \\
        --pg-host H --pg-port P --pg-user U --pg-password W [--work DIR] [--previous-sha SHA]
    python scripts/rollback_rehearsal.py --previous DIR --head DIR --layout-only

Each tree runs with its own interpreter (`<tree>/.venv/bin/python`, or `--previous-python`
and `--head-python`) from its own root. The Postgres server is a throwaway one: the script
creates the stores' roles and its own `rehearsal_datasets` and `rehearsal_presentation`
databases on it, and drops them first when they exist. The `--pg-user` role must be able to
create roles and databases.

The legs run in order over both stores, Datasets and Presentation:

1. control: the previous tree imports, migrates the fresh databases, and passes the smoke.
2. forward: the head's `verify-compatible` against the previous tree's manifest approves,
   and the head's `migrate up` applies the files the previous image lacks. A head that adds
   no migration is a valid case: the leg prints the count of each store's new files on a line
   of its own, and zero passes.
3. head smoke: the head passes the smoke with no `DFO_V2_*` setting, and afterwards every
   v2 state table the check names holds no row.
4. head check: the head's check against the previous manifest exits 0.
5. previous on head schema: the previous tree's smoke passes over the head-migrated stores,
   finishing the v1 operation it left pending in leg 1, which a head without the v1 runner
   received in leg 3 and left as it was, and reading a share the head wrote, and each of
   its maintenance tasks in `MAINTENANCE_TASKS` that exists there exits 0 with no error line.
   The leg names each task it skips because the previous tree lacks it.
6. roll forward: the head's `migrate up` applies nothing, and its smoke passes over the rows
   the previous tree wrote.
7. v2 refusal: the head seeds one row of each v2 state kind with the v2 settings on, and its
   check against the previous manifest refuses with exactly the codes in `STATE_CODES` whose
   trigger, a migration or a stated protection, the previous image lacks, or exits 0 when it lacks none. The codes are
   written out here, so a state check missing from the head's table fails the leg. The check's
   exit status must say whether an operator may override the refusal: one from
   `OVERRIDABLE_EXITS` when every code is in `OVERRIDABLE_CODES`, and one from
   `NEVER_OVERRIDE_EXITS` otherwise.
   When the previous image lacks `WITHDRAWAL_MIGRATION`, the Presentation check adds
   `PRECONDITION_CODE`, since the approval of that migration allows no operator's withdrawal.
8. v2 refusal with a queued job: the head queues a v2 build job. When the previous image
   lacks `JOB_MIGRATION`, the Datasets check adds `PRECONDITION_CODE` (that migration's
   approval) to the codes of leg 7.

What the rehearsal does not prove:

- The worker leg delivers each v1 operation to the tree's own run route. A tree with the v1
  runner claims it, but the runner is a stub that finishes the row, so no v1 mint runs. A tree
  without it answers 200 and leaves the row, and no leg runs a v2 job.
- Both trees serve one graph release, built once by the previous tree's test support, since
  that support differs between the trees; neither tree's own release builder is checked.
- The leg 7 seeds are shaped so no approval precondition but the withdrawal's matches (the job
  finished), so leg 7 shows no other precondition refusal and leg 8 shows the job's.
- It runs the two source trees with their own locked environments, not the built images.
- Search is left out of the smoke app, since its startup warms the resolver and calls Gemini.
- It calls each store's `migrate verify-compatible` itself. The deploy script
  (`deploy_compatibility.sh`) and the Cloud Run path (revisions, jobs, the traffic move) do
  not run.
- The previous manifest comes from `.github/scripts/migration_manifests.py`, the builder the
  deploy runs, so a fault in that builder reaches the rehearsal and the deploy alike.

The smoke is `scripts/rollback_rehearsal_data/agent.py`: one fixed set of v1 requests and one
worker operation, the same file for every smoke leg and both trees. It reads no graph and
calls no model. Both trees read one graph release, which the previous tree's test support
builds once, and each tree's own fake origin catalogue, which must be byte-identical in both
(`SHARED_FAKES`).

The previous tree's manifests come from `.github/scripts/migration_manifests.py` in the head,
run in the head's clone over the previous commit (`--previous-sha`, else the commit the
previous root has checked out), so the head's clone must hold that commit.

`--layout-only` checks that the previous tree holds every path in `REQUIRED_PATHS` and exits,
before any environment is synced. A previous tree with the stores' old layout, whose migrate
modules are `OLD_LAYOUT` and which holds none of `REQUIRED_PATHS`' migrate modules, exits
`OLD_LAYOUT_EXIT` with one line saying it cannot be rehearsed. Any other missing path exits 1
with one line naming what is missing.

Each leg prints its item counts and a verdict line. The script stops at the first failed leg,
names it, and exits 1. A leg fails when any of its counts is zero: the requests, operations,
shares, tasks and checks it exercised. Migration counts that can be zero, such as the files a
head adds, are printed on lines of their own and are no items.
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
REQUIRED_PATHS = (
    "src/dfo_apis/app.py",
    "src/dfo_apis/datasets/doors/worker/app.py",
    "src/dfo_apis/maintenance/cli.py",
    "src/dfo_apis/stores/database/migrate.py",
    "src/dfo_apis/presentation/store/migrate.py",
    "tests/data_tools/release/support.py",
    *SHARED_FAKES,
)
"""The files of the previous tree the smoke, the migrations and the release build use."""

DATASETS = "datasets"
PRESENTATION = "presentation"
DATABASES = {DATASETS: "rehearsal_datasets", PRESENTATION: "rehearsal_presentation"}
MIGRATE = {
    DATASETS: "dfo_apis.stores.database.migrate",
    PRESENTATION: "dfo_apis.presentation.store.migrate",
}
MANIFEST_BUILDER = Path(".github/scripts/migration_manifests.py")
"""The deploy's manifest builder, relative to the head's root."""
JOB_MIGRATION = "1003_v2_jobs.sql"
"""The migration whose approval refuses while a v2 job is queued or running."""
WITHDRAWAL_MIGRATION = "1003_component_withdrawal.sql"
"""The migration whose approval refuses once an operator or owner has withdrawn a component."""
BOOKKEEPING = {
    DATASETS: "datasets.dataset_store_schema_migrations",
    PRESENTATION: "presentation.presentation_store_schema_migrations",
}
STATE_CODES = {
    DATASETS: {
        "v2_jobs_present": JOB_MIGRATION,
        "v2_versions_present": "1002_v2_versions.sql",
        "v2_definitions_present": "1001_reference_gate_registry.sql",
        "account_pin_principals": "1021_v2_live_components.sql",
        "dataset_blocks_present": "1029_v2_dataset_block.sql",
        "dataset_blocks_in_api_present": "dataset_blocks_in_api",
        "api_row_withdrawals_present": "withdrawn_rows_in_api",
        "withheld_contents_present": "withdrawn_contents_in_every_unit",
        "withheld_rows_present": "1040_v2_withheld_rows.sql",
        "share_withdrawals_present": "withdrawn_versions_in_shares",
        "share_revocations_present": "withdrawn_versions_in_shares",
        "component_card_withdrawals_present": "withdrawn_versions_in_components",
        "component_card_revocations_present": "withdrawn_versions_in_components",
        "computed_address_withdrawals_present": "withdrawn_inputs_at_computed_addresses",
        "computed_address_revocations_present": "withdrawn_inputs_at_computed_addresses",
        "share_input_withdrawals_present": "withdrawn_components_and_inputs_in_shares",
        "share_input_revocations_present": "withdrawn_components_and_inputs_in_shares",
    },
    PRESENTATION: {
        "answer_shares_present": "1000_v2_component.sql",
        "v2_components_present": "1000_v2_component.sql",
        "component_writes_present": "1001_component_write.sql",
        "component_subjects_present": "1001_component_write.sql",
        "component_withdrawals_present": WITHDRAWAL_MIGRATION,
        "slot_withdrawals_present": "withdrawn_versions_in_shares",
        "operator_withdrawals_present": "withdrawn_components_and_inputs_in_shares",
    },
}
"""Per store, each v2 state code the head's check must refuse with and its trigger, a
migration or a protection the image states."""
PRECONDITION_CODE = "precondition_rows"
"""The code the Datasets check adds while a v2 job is queued over an image lacking
`JOB_MIGRATION`."""
OVERRIDABLE_CODES = frozenset({"slot_withdrawals_present"})
"""The codes the legs can meet that an operator may override."""
OVERRIDABLE_EXITS = range(10, 20)
"""The check's exit statuses for a refusal an operator may override."""
NEVER_OVERRIDE_EXITS = range(20, 100)
"""The check's exit statuses for a refusal that `deploy_compatibility.sh` never overrides."""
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
    # The Search surface refuses to build under the Jev binder, the default, without a
    # TypeSafe key. The smoke drops Search before any lifespan, so no leg sends this anywhere.
    "TYPESAFE_API_KEY": "rollback-rehearsal-placeholder-not-a-key",
    "DFO_PUBLIC_SITE_URL": "https://site.example",
    "DFO_FREEZE_HEAP": "false",
}
"""Production defaults with every outside service unreachable: graph, SDMX and Cloud Tasks
hosts that do not resolve, a storage emulator on a closed port, and placeholder keys."""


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
    lacked: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    """Per store, the head's files the previous image lacks, from the forward check."""
    unstated: dict[str, frozenset[str]] = dataclasses.field(default_factory=dict)
    """Per store, the protections the previous image does not state, from the same check."""
    _state: dict[str, dict[str, dict[str, str]]] | None = None

    def state_checks(self) -> dict[str, dict[str, dict[str, str]]]:
        """The head's state table (`migrate.V2_STATE`), read through the head's agent: per
        store, each code's `sql` counting the rows behind it and its `trigger`."""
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
        """Per store, the `STATE_CODES` whose trigger the previous image lacks."""
        return {
            store: frozenset(
                code
                for code, trigger in codes.items()
                if trigger in self.lacked[store] | self.unstated[store]
            )
            for store, codes in STATE_CODES.items()
        }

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
        """The head's `verify-compatible` against the previous manifest of `store`, in the
        rollback direction: the previous image is the one about to serve."""
        ran = self.call(
            self.head,
            [
                "-m",
                MIGRATE[store],
                "verify-compatible",
                "--other-manifest",
                str(self.manifests[store]),
                "--direction",
                "rollback",
            ],
        )
        lines = [json.loads(line) for line in ran.out.splitlines() if line.startswith("{")]
        if ran.code not in (0, *OVERRIDABLE_EXITS, *NEVER_OVERRIDE_EXITS):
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
        r.lacked[store] = frozenset(lines[-1].get("lacked", []))
        r.unstated[store] = frozenset(lines[-1].get("unstated", []))
        counts[f"{store}_compatible"] = 1
    applied = r.migrate_up(r.head, leg)
    for store in (DATASETS, PRESENTATION):
        lacked, ran = len(r.lacked[store]), applied[f"{store}_applied_files"]
        r.say(f"forward {store}: {lacked} files the previous image lacks, {ran} applied")
        if ran != lacked:
            raise LegFailed(leg, f"{store} applied {ran} files, not the {lacked} the check lists")
    return counts


def head_smoke(r: Rehearsal) -> dict[str, int]:
    leg = "head smoke"
    counts = r.smoke(r.head, r.work / "state.json", leg)
    for store, rows in r.state_checks().items():
        code, lines = r.check(store)
        if code != 0:
            raise LegFailed(leg, f"the {store} state check refused after the head smoke: {lines}")
        held = {name: r.server.count(store, check["sql"]) for name, check in rows.items()}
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
    for task in MAINTENANCE_TASKS:
        if task not in present:
            r.say(f"skipped maintenance task {task}: the previous tree's CLI has no such task")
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
    """Each store's check against the previous manifest refuses with exactly `expected`, and
    exits 0 when that is empty."""
    counts = {}
    for store, codes in expected.items():
        code, lines = r.check(store)
        refused = {str(line["refused"]) for line in lines if "refused" in line}
        exits: Sequence[int] = (0,)
        if codes:
            exits = NEVER_OVERRIDE_EXITS if codes - OVERRIDABLE_CODES else OVERRIDABLE_EXITS
        if code not in exits or refused != codes:
            raise LegFailed(
                leg, f"{store} check exited {code} with {sorted(refused)}, not {sorted(codes)}"
            )
        r.say(f"{leg} {store}: {len(refused)} refusal codes: {sorted(refused)}")
        counts[f"{store}_checks"] = 1
    return counts


def v2_refusal(r: Rehearsal) -> dict[str, int]:
    leg = "v2 refusal"
    seeded = r.call(r.head, [str(AGENT), "seed-v2"], v2=True)
    if seeded.code != 0:
        raise LegFailed(leg, f"the v2 seed failed: {seeded.err[-3000:]}")
    codes = r.state_codes()
    if WITHDRAWAL_MIGRATION in r.lacked[PRESENTATION]:
        codes[PRESENTATION] |= {PRECONDITION_CODE}
    return expect_refusals(r, leg, codes)


def queued_job_refusal(r: Rehearsal) -> dict[str, int]:
    leg = "v2 refusal with a queued job"
    queued = r.call(r.head, [str(AGENT), "queue-v2-job"], v2=True)
    if queued.code != 0:
        raise LegFailed(leg, f"the queued v2 job failed: {queued.err[-3000:]}")
    codes = r.state_codes()[DATASETS]
    if JOB_MIGRATION in r.lacked[DATASETS]:
        codes |= {PRECONDITION_CODE}
    return expect_refusals(r, leg, {DATASETS: codes})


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


def build_manifests(head: Path, commit: str, out: Path) -> dict[str, Path]:
    """Both stores' manifests of `commit`, from the deploy's builder run in the head's clone."""
    built = subprocess.run(
        [sys.executable, str(head / MANIFEST_BUILDER), commit, str(out)],
        cwd=head,
        capture_output=True,
        text=True,
        check=False,
    )
    print(built.stdout, end="")
    if built.returncode != 0:
        raise SystemExit(f"the manifest builder failed for {commit}: {built.stdout}{built.stderr}")
    return {store: out / f"{store}.json" for store in (DATASETS, PRESENTATION)}


OLD_LAYOUT = ("src/dataset_store/migrate.py", "src/presentation_store/migrate.py")
"""The migrate modules of the layout before `src/dfo_apis` held both stores."""
OLD_LAYOUT_EXIT = 5
"""The exit status of a previous tree with the old layout, which the rehearsal cannot run."""


def has_old_layout(root: Path) -> bool:
    """The tree holds the old layout's migrate modules and neither of the current ones."""
    current = [path for path in REQUIRED_PATHS if path.endswith("/migrate.py")]
    return all((root / path).is_file() for path in OLD_LAYOUT) and not any(
        (root / path).is_file() for path in current
    )


def missing_layout(root: Path) -> list[str]:
    return [path for path in REQUIRED_PATHS if not (root / path).is_file()]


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
    parser.add_argument("--previous-sha")
    parser.add_argument("--pg-port", type=int)
    parser.add_argument("--pg-user", default="postgres")
    parser.add_argument("--pg-password")
    parser.add_argument("--work", type=Path)
    parser.add_argument("--layout-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.layout_only and (args.pg_port is None or args.pg_password is None):
        parser.error("--pg-port and --pg-password are required unless --layout-only")

    previous, head = (
        Tree(name, root.resolve(), (python or root / ".venv/bin/python").absolute())
        for name, root, python in (
            ("previous", args.previous, args.previous_python),
            ("head", args.head, args.head_python),
        )
    )
    for tree in (previous, head):
        if not tree.root.is_dir():
            print(f"the {tree.name} tree does not exist: {tree.root}")
            return 1
        if tree is previous and has_old_layout(tree.root):
            print(
                f"the previous tree at {tree.root} has the old store layout "
                f"({', '.join(OLD_LAYOUT)}), which the rehearsal cannot run"
            )
            return OLD_LAYOUT_EXIT
        missing = missing_layout(tree.root)
        if missing:
            print(f"the {tree.name} tree at {tree.root} lacks {', '.join(missing)}")
            return 1
    if args.layout_only:
        print(f"the previous tree at {previous.root} holds every path the rehearsal uses")
        return 0
    for tree in (previous, head):
        if not tree.python.exists():
            print(f"the {tree.name} tree has no interpreter at {tree.python}")
            return 1
    differ = differing_fakes(previous.root, head.root)
    if differ:
        print(f"the shared fakes differ between the trees: {differ}")
        return 1
    previous_sha = args.previous_sha or git(previous.root, "rev-parse", "HEAD").decode().strip()
    print(f"previous {previous_sha} at {previous.root}")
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
    rehearsal.manifests = build_manifests(head.root, previous_sha, work / "previous_manifests")
    released = rehearsal.call(previous, [str(AGENT), "release", str(work / "release")])
    if released.code != 0:
        print(f"the previous tree could not build the graph release: {released.err[-3000:]}")
        return 1
    return rehearse(rehearsal)


if __name__ == "__main__":
    sys.exit(main())
