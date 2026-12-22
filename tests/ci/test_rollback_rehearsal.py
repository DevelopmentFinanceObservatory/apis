"""The rollback rehearsal's legs, run over a fake server and fake trees."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
import yaml

from scripts import rollback_rehearsal as rehearsal
from scripts.rollback_rehearsal import DATASETS, PRESENTATION, Ran, Tree

ROOT = Path(__file__).resolve().parents[2]

SMOKE_COUNTS = {
    "requests": 9,
    "operations_finished": 2,
    "operations_of_other_trees": 1,
    "operations_polled": 2,
    "shares_written": 1,
    "shares_read": 2,
    "shares_of_other_trees": 1,
}
STATE = {
    store: {
        code: {"sql": f"SELECT '{code}'", "trigger": trigger} for code, trigger in codes.items()
    }
    for store, codes in rehearsal.STATE_CODES.items()
}
"""The state table the fake head reports: every code the rehearsal expects."""
PREVIOUS_FILES = {DATASETS: 64, PRESENTATION: 21}
TRIGGERS = {
    store: {check["trigger"] for check in checks.values()} for store, checks in STATE.items()
}
HEAD_ADDS = {
    store: sorted(name for name in names if name.endswith(".sql"))
    for store, names in TRIGGERS.items()
}
"""The files the fake head has and the fake previous image lacks, per store."""


class FakeTrees:
    """Two trees over one fake server: `migrate up` records each tree's files, the check lists
    `adds` as lacked and, once the v2 seed has run, refuses with each code whose trigger the
    previous image lacks, adds `precondition_rows` on Presentation while it lacks the withdrawal
    migration, and on Datasets once a v2 job is queued while
    the previous image lacks the job migration, and the smoke reports `SMOKE_COUNTS`."""

    def __init__(self) -> None:
        self.adds = {store: list(files) for store, files in HEAD_ADDS.items()}
        self.unstated = {store: sorted(TRIGGERS[store] - {*HEAD_ADDS[store]}) for store in STATE}
        self.state = {store: dict(checks) for store, checks in STATE.items()}
        self.applied = {DATASETS: 0, PRESENTATION: 0}
        self.seeded = False
        self.queued = False
        self.resets = 0
        self.imports = 0
        self.tasks_listed = "{sweep,settle,age-operations,rewrite-warnings}"
        self.extra_refusal: str | None = None
        self.never_exit = 20
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def reset(self) -> None:
        self.resets += 1

    def count(self, store: str, sql: str) -> int:
        if sql.endswith(rehearsal.BOOKKEEPING[store]):
            return self.applied[store]
        return int(self.seeded)

    def run(self, tree: Tree, args: Sequence[str], env: Mapping[str, str]) -> Ran:
        self.calls.append((tree.name, tuple(args)))
        if args[0] == "-c":
            return Ran(self.imports, "", "ModuleNotFoundError: dfo_apis" if self.imports else "")
        if args[-1] == "up":
            store = DATASETS if "stores.database" in args[1] else PRESENTATION
            self.applied[store] = PREVIOUS_FILES[store] + (
                len(self.adds[store]) if tree.name == "head" else 0
            )
            return Ran(0, "", "")
        if "verify-compatible" in args:
            return self._check(DATASETS if "stores.database" in args[1] else PRESENTATION)
        if args[-1] == "--help":
            return Ran(0, f"usage: datasets-maintenance [-h] {self.tasks_listed} ...", "")
        if args[0] == "-m":
            return Ran(0, '{"event": "done"}', "")
        if args[1] == "v2-state":
            table = {rehearsal.BOOKKEEPING[store]: rows for store, rows in self.state.items()}
            return Ran(0, json.dumps(table), "")
        if args[1] == "queue-v2-job":
            self.queued = True
            return Ran(0, '{"queued": 1}', "")
        if args[1] == "seed-v2":
            assert env["DFO_V2_IDENTITY"] == "true"
            self.seeded = True
            return Ran(0, '{"seeded": 7}', "")
        assert not any(name.startswith("DFO_V2") for name in env)
        report = {"tree": tree.name, "counts": SMOKE_COUNTS, "failures": []}
        return Ran(0, json.dumps(report), "")

    def _check(self, store: str) -> Ran:
        lacked, unstated = self.adds[store], self.unstated[store]
        codes = []
        if self.seeded:
            codes = [
                code
                for code, check in self.state[store].items()
                if check["trigger"] in lacked + unstated
            ]
            codes += [self.extra_refusal] * bool(self.extra_refusal)
            if store == PRESENTATION and rehearsal.WITHDRAWAL_MIGRATION in lacked:
                codes.append(rehearsal.PRECONDITION_CODE)
        if self.queued and store == DATASETS and rehearsal.JOB_MIGRATION in lacked:
            codes.append(rehearsal.PRECONDITION_CODE)
        if not codes:
            outcome = {"compatible": True, "store": store, "lacked": lacked, "unstated": unstated}
            return Ran(0, json.dumps(outcome), "")
        lines = [
            json.dumps({"refused": code, "store": store, "subject": "f", "count": 1})
            for code in codes
        ]
        harmless = rehearsal.OVERRIDABLE_CODES.issuperset(codes)
        return Ran(10 if harmless else self.never_exit, "\n".join(lines), "")


@pytest.fixture
def trees() -> FakeTrees:
    return FakeTrees()


def rehearse(trees: FakeTrees, tmp_path: Path) -> tuple[int, list[str]]:
    said: list[str] = []
    run = rehearsal.Rehearsal(
        previous=Tree("previous", tmp_path, tmp_path / "python"),
        head=Tree("head", tmp_path, tmp_path / "python"),
        server=trees,
        run=trees.run,
        store_env={},
        work=tmp_path,
        manifests={DATASETS: tmp_path / "d.json", PRESENTATION: tmp_path / "p.json"},
        say=said.append,
    )
    return rehearsal.rehearse(run), said


def test_every_leg_passes_over_compatible_trees(trees: FakeTrees, tmp_path: Path) -> None:
    code, said = rehearse(trees, tmp_path)

    assert code == 0, said
    assert [line for line in said if line.endswith("PASS")] == [
        f"leg {n} {name}: PASS" for n, (name, _) in enumerate(rehearsal.LEGS, start=1)
    ]
    maintenance = [
        args[2] for tree, args in trees.calls if args[:2] == ("-m", "dfo_apis.maintenance.cli")
    ]
    assert maintenance == ["--help", "settle", "age-operations", "rewrite-warnings"]
    checks = [args for tree, args in trees.calls if "verify-compatible" in args]
    assert checks
    assert all(args[-2:] == ("--direction", "rollback") for args in checks)


def test_an_unimportable_previous_tree_fails_the_control_before_any_migration(
    trees: FakeTrees, tmp_path: Path
) -> None:
    trees.imports = 1

    code, said = rehearse(trees, tmp_path)

    assert code == 1
    assert said[-1] == "rehearsal failed at leg 1 (control)"
    assert trees.resets == 0


@pytest.mark.parametrize(
    ("tasks_listed", "smoke_shares_of_other_trees"),
    [("{sweep,backfill-frame1}", 1), ("{settle}", 0)],
    ids=["no-maintenance-task", "no-share-of-the-head"],
)
def test_a_leg_that_covers_no_item_fails(
    trees: FakeTrees, tmp_path: Path, tasks_listed: str, smoke_shares_of_other_trees: int
) -> None:
    trees.tasks_listed = tasks_listed
    smoke = {**SMOKE_COUNTS, "shares_of_other_trees": smoke_shares_of_other_trees}
    original = trees.run

    def run(tree: Tree, args: Sequence[str], env: Mapping[str, str]) -> Ran:
        ran = original(tree, args, env)
        if list(args[1:2]) == ["smoke"] and tree.name == "previous":
            return Ran(0, json.dumps({"counts": smoke, "failures": []}), "")
        return ran

    trees.run = run  # type: ignore[method-assign]

    code, said = rehearse(trees, tmp_path)

    assert code == 1
    assert said[-1] == "rehearsal failed at leg 5 (previous on head schema)"
    assert "covered no items" in said[-2]


def test_a_refusal_beyond_the_state_codes_fails_the_v2_leg(
    trees: FakeTrees, tmp_path: Path
) -> None:
    trees.extra_refusal = "precondition_rows"

    code, said = rehearse(trees, tmp_path)

    assert code == 1
    assert said[-1] == "rehearsal failed at leg 7 (v2 refusal)"


@pytest.mark.parametrize(
    ("store", "code"),
    [(DATASETS, "account_pin_principals"), (PRESENTATION, "component_withdrawals_present")],
    ids=[DATASETS, PRESENTATION],
)
def test_a_head_missing_one_state_check_fails_the_v2_leg(
    trees: FakeTrees, tmp_path: Path, store: str, code: str
) -> None:
    del trees.state[store][code]

    ran, said = rehearse(trees, tmp_path)

    assert ran == 1
    assert said[-1] == "rehearsal failed at leg 7 (v2 refusal)"
    assert code in said[-2]


def test_a_head_that_lets_an_override_pass_a_v2_state_code_fails_the_v2_leg(
    trees: FakeTrees, tmp_path: Path
) -> None:
    trees.never_exit = 3

    code, said = rehearse(trees, tmp_path)

    assert code == 1
    assert said[-1] == "rehearsal failed at leg 7 (v2 refusal)"


def test_a_fake_that_differs_between_the_trees_is_named(tmp_path: Path) -> None:
    for tree, body in (("previous", "a"), ("head", "b")):
        fake = tmp_path / tree / rehearsal.SHARED_FAKES[0]
        fake.parent.mkdir(parents=True)
        fake.write_text(body)

    assert rehearsal.differing_fakes(tmp_path / "previous", tmp_path / "head") == list(
        rehearsal.SHARED_FAKES
    )


def test_a_queued_job_that_trips_no_precondition_fails_its_leg(
    trees: FakeTrees, tmp_path: Path
) -> None:
    original = trees.run

    def run(tree: Tree, args: Sequence[str], env: Mapping[str, str]) -> Ran:
        ran = original(tree, args, env)
        trees.queued = False
        return ran

    trees.run = run  # type: ignore[method-assign]

    code, said = rehearse(trees, tmp_path)

    assert code == 1
    assert said[-1] == "rehearsal failed at leg 8 (v2 refusal with a queued job)"


@pytest.mark.parametrize(
    "unchanged", [(DATASETS,), (PRESENTATION,), (DATASETS, PRESENTATION)], ids="-".join
)
def test_a_head_that_adds_no_migration_or_protection_passes(
    trees: FakeTrees, tmp_path: Path, unchanged: tuple[str, ...]
) -> None:
    for store in unchanged:
        trees.adds[store] = trees.unstated[store] = []

    code, said = rehearse(trees, tmp_path)

    assert code == 0, said
    for store in unchanged:
        assert f"forward {store}: 0 files the previous image lacks, 0 applied" in said
        assert f"v2 refusal {store}: 0 refusal codes: []" in said


def test_a_maintenance_task_the_previous_tree_lacks_is_named(
    trees: FakeTrees, tmp_path: Path
) -> None:
    code, said = rehearse(trees, tmp_path)

    assert code == 0, said
    skipped = [line for line in said if line.startswith("skipped maintenance task")]
    assert skipped == [
        "skipped maintenance task recover: the previous tree's CLI has no such task",
        "skipped maintenance task backfill-warnings: the previous tree's CLI has no such task",
    ]


def _tree(root: Path, paths: Sequence[str]) -> Path:
    for path in paths:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("")
    return root


@pytest.mark.parametrize(
    ("paths", "status"),
    [
        (rehearsal.OLD_LAYOUT, rehearsal.OLD_LAYOUT_EXIT),
        ((*rehearsal.OLD_LAYOUT, *rehearsal.REQUIRED_PATHS[:-1]), 1),
        (rehearsal.REQUIRED_PATHS[1:], 1),
        (rehearsal.REQUIRED_PATHS, 0),
    ],
    ids=["old-layout", "both-layouts-missing-a-fake", "new-layout-missing-the-app", "complete"],
)
def test_the_layout_check_tells_the_old_layout_from_a_missing_file(
    tmp_path: Path, paths: Sequence[str], status: int
) -> None:
    previous = _tree(tmp_path / "previous", paths)

    ran = rehearsal.main(["--previous", str(previous), "--head", str(ROOT), "--layout-only"])

    assert ran == status


def _layout_step() -> str:
    workflow = yaml.safe_load((ROOT / ".github/workflows/migrations.yml").read_text())
    steps = workflow["jobs"]["rollback-rehearsal"]["steps"]
    return next(step for step in steps if step.get("id") == "layout")["run"]


@pytest.mark.parametrize(
    ("status", "outcome", "rehearse"),
    [(0, 0, "true"), (rehearsal.OLD_LAYOUT_EXIT, 0, "false"), (1, 1, None), (2, 2, None)],
    ids=["layout-holds", "old-layout-tolerated", "missing-file-fails", "usage-error-fails"],
)
def test_the_workflow_tolerates_only_the_old_layout(
    tmp_path: Path, status: int, outcome: int, rehearse: str | None
) -> None:
    stub = tmp_path / "head" / "scripts" / "rollback_rehearsal.py"
    stub.parent.mkdir(parents=True)
    stub.write_text(f"import sys\nsys.exit({status})\n")
    output, summary = tmp_path / "output", tmp_path / "summary"
    env = {
        "PATH": os.environ["PATH"],
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(summary),
        "SHA": "c7485ff1",
    }

    ran = subprocess.run(["bash", "-e", "-c", _layout_step()], cwd=tmp_path, env=env, check=False)

    assert ran.returncode == outcome
    written = output.read_text() if output.exists() else ""
    assert written == (f"rehearse={rehearse}\n" if rehearse else "")
    noted = summary.read_text() if summary.exists() else ""
    assert ("old store layout" in noted) == (status == rehearsal.OLD_LAYOUT_EXIT)


@pytest.mark.parametrize("placeholder", [True, False], ids=["placeholder", "no-key"])
def test_the_smoke_environment_builds_the_search_surface_under_the_default_binder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placeholder: bool
) -> None:
    from dfo_apis.search.runtime import config
    from search.engine import app

    run = rehearsal.Rehearsal(
        previous=Tree("previous", tmp_path, tmp_path / "python"),
        head=Tree("head", tmp_path, tmp_path / "python"),
        server=FakeTrees(),
        run=FakeTrees().run,
        store_env={},
        work=tmp_path,
    )
    env = run.env()
    if not placeholder:
        del env["TYPESAFE_API_KEY"]
    for name in ("TYPESAFE_API_KEY", "SEARCH_BINDER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(config, "SETTINGS", config.SearchSettings())

    if placeholder:
        app._require_jev_key()
    else:
        with pytest.raises(RuntimeError, match="TYPESAFE_API_KEY"):
            app._require_jev_key()
