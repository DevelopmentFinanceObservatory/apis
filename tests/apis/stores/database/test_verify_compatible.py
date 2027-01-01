"""`verify-compatible` refuses to judge a manifest it cannot read, before it opens the store, and
its exit status tells a refusal no override passes from one an operator may override."""

from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path

import pytest

from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database import migrate as datasets_migrate
from dfo_apis.stores.database.migrate import (
    _BOOKKEEPING_TABLE,
    COMPATIBLE_EXIT,
    NEVER_OVERRIDE,
    OVERRIDABLE,
    UNCHECKED_EXIT,
    V2_STATE,
    Refusal,
    run_compatibility_check,
)

_DIGEST = "a" * 64


def _no_store():
    raise AssertionError("an unreadable manifest must not open the store")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "{}",
        json.dumps({"bookkeeping_table": _BOOKKEEPING_TABLE, "migrations": {}}),
        json.dumps(
            {
                "bookkeeping_table": "presentation.presentation_store_schema_migrations",
                "migrations": {"0001_bootstrap.sql": _DIGEST},
            }
        ),
        json.dumps(
            {
                "bookkeeping_table": _BOOKKEEPING_TABLE,
                "migrations": {"0001_bootstrap.sql": "A" * 64},
            }
        ),
        json.dumps(
            {
                "bookkeeping_table": _BOOKKEEPING_TABLE,
                "migrations": {"migrations/0001_bootstrap.sql": _DIGEST},
            }
        ),
        json.dumps(
            {
                "bookkeeping_table": _BOOKKEEPING_TABLE,
                "migrations": {"0001_bootstrap.sql": _DIGEST},
                "commit": "abc",
            }
        ),
        json.dumps(
            {
                "bookkeeping_table": _BOOKKEEPING_TABLE,
                "migrations": {"0001_bootstrap.sql": _DIGEST},
                "honours": "withdrawn_versions_in_shares",
            }
        ),
    ],
    ids=[
        "empty",
        "not-json",
        "no-keys",
        "no-migrations",
        "other-store",
        "upper-digest",
        "path-name",
        "extra-key",
        "honours-no-list",
    ],
)
def test_an_unreadable_manifest_is_unchecked(tmp_path: Path, text, capsys):
    manifest = tmp_path / "other.json"
    manifest.write_text(text)

    ran = run_compatibility_check(
        other_manifest=manifest,
        connect=_no_store,
        migrations_dir=tmp_path,
        bookkeeping_table=_BOOKKEEPING_TABLE,
    )

    assert ran == UNCHECKED_EXIT
    assert json.loads(capsys.readouterr().out)["unchecked"] == "manifest_invalid"


def test_a_missing_manifest_file_is_unchecked(tmp_path: Path, capsys):
    ran = run_compatibility_check(
        other_manifest=tmp_path / "absent.json",
        connect=_no_store,
        migrations_dir=tmp_path,
        bookkeeping_table=_BOOKKEEPING_TABLE,
    )

    assert ran == UNCHECKED_EXIT
    assert json.loads(capsys.readouterr().out)["unchecked"] == "manifest_invalid"


_MANIFEST = json.dumps(
    {"bookkeeping_table": _BOOKKEEPING_TABLE, "migrations": {"0001_bootstrap.sql": _DIGEST}}
)


def _unreachable_store():
    raise ConnectionRefusedError("no store in this test")


def _check_env(var: str) -> int:
    return run_compatibility_check(
        other_manifest_env=var,
        connect=_unreachable_store,
        migrations_dir=Path("."),
        bookkeeping_table=_BOOKKEEPING_TABLE,
    )


def test_a_manifest_in_the_environment_reaches_the_store(monkeypatch, capsys):
    monkeypatch.setenv("OTHER_MANIFEST", _MANIFEST)

    assert _check_env("OTHER_MANIFEST") == UNCHECKED_EXIT
    assert json.loads(capsys.readouterr().out)["unchecked"] == "store_unreadable"


@pytest.mark.parametrize("value", [None, "", "{}"], ids=["unset", "empty", "no-keys"])
def test_an_unusable_manifest_variable_is_unchecked(monkeypatch, value, capsys):
    monkeypatch.delenv("OTHER_MANIFEST", raising=False)
    if value is not None:
        monkeypatch.setenv("OTHER_MANIFEST", value)
    connected = []
    ran = run_compatibility_check(
        other_manifest_env="OTHER_MANIFEST",
        connect=lambda: connected.append(1) or _no_store(),
        migrations_dir=Path("."),
        bookkeeping_table=_BOOKKEEPING_TABLE,
    )

    assert ran == UNCHECKED_EXIT
    assert json.loads(capsys.readouterr().out)["unchecked"] == "manifest_invalid"
    assert connected == []


@pytest.mark.parametrize("module", [datasets_migrate, presentation_migrate])
@pytest.mark.parametrize(
    "argv",
    [
        ["verify-compatible"],
        ["verify-compatible", "--other-manifest", "m.json", "--other-manifest-env", "M"],
        ["up", "--other-manifest-env", "M"],
        ["up", "--direction", "forward"],
        ["verify-compatible", "--other-manifest-env", "M", "--direction", "sideways"],
    ],
    ids=["neither", "both", "other-command", "direction-on-up", "unknown-direction"],
)
def test_verify_compatible_takes_exactly_one_manifest_source(module, argv):
    with pytest.raises(SystemExit) as exited:
        module.main(argv)

    assert exited.value.code == 2


@pytest.mark.parametrize("module", [datasets_migrate, presentation_migrate])
def test_a_configuration_error_is_unchecked(module, tmp_path: Path, monkeypatch, capsys):
    for name in ("DATASET_STORE_MIGRATOR_DB_USER", "PRESENTATION_STORE_MIGRATOR_DB_USER"):
        monkeypatch.delenv(name, raising=False)
    manifest = tmp_path / "other.json"
    manifest.write_text(_MANIFEST)

    ran = module.main(["verify-compatible", "--other-manifest", str(manifest)])

    assert ran == UNCHECKED_EXIT
    line = json.loads(capsys.readouterr().out)
    assert (line["unchecked"], line["store"]) == ("config_invalid", module._BOOKKEEPING_TABLE)


@pytest.mark.parametrize("module", [datasets_migrate, presentation_migrate])
def test_a_connector_that_cannot_be_built_is_unchecked(module, tmp_path: Path, monkeypatch, capsys):
    for prefix in ("DATASET_STORE_", "PRESENTATION_STORE_"):
        monkeypatch.setenv(f"{prefix}MIGRATOR_DB_USER", "migrator")
        monkeypatch.setenv(f"{prefix}MIGRATOR_DB_PASSWORD", "secret")
        monkeypatch.setenv(f"{prefix}INSTANCE_CONNECTION_NAME", "project:region:instance")

    built = []

    def no_connector():
        built.append(True)
        raise RuntimeError("no credentials")

    monkeypatch.setattr(datasets_migrate.connection, "build_connector", no_connector)
    manifest = tmp_path / "other.json"
    manifest.write_text(
        json.dumps(
            {
                "bookkeeping_table": module._BOOKKEEPING_TABLE,
                "migrations": {"0001_bootstrap.sql": _DIGEST},
            }
        )
    )

    ran = module.main(["verify-compatible", "--other-manifest", str(manifest)])

    assert ran == UNCHECKED_EXIT
    line = json.loads(capsys.readouterr().out)
    assert (line["unchecked"], line["store"]) == ("store_unreadable", module._BOOKKEEPING_TABLE)
    assert built == [True]


@pytest.mark.parametrize(
    "option",
    [
        ["--bookkeeping-table", "presentation.presentation_store_schema_migrations"],
        ["--bookkeeping-schema", "datasets"],
    ],
    ids=["table", "schema"],
)
def test_verify_compatible_refuses_a_bookkeeping_override(option):
    with pytest.raises(SystemExit) as exited:
        datasets_migrate.main(["verify-compatible", "--other-manifest-env", "M", *option])

    assert exited.value.code == 2


def test_an_unknown_bookkeeping_table_is_unchecked(tmp_path: Path, capsys):
    manifest = tmp_path / "other.json"
    manifest.write_text(_MANIFEST)

    ran = run_compatibility_check(
        other_manifest=manifest,
        connect=_no_store,
        migrations_dir=tmp_path,
        bookkeeping_table="datasets.other_schema_migrations",
    )

    assert ran == UNCHECKED_EXIT
    assert json.loads(capsys.readouterr().out)["unchecked"] == "config_invalid"


_ROOT = Path(__file__).resolve().parents[4]


def _every_code() -> set[str]:
    """The codes of `V2_STATE`, and those `verify_compatible` writes out itself."""
    tree = ast.parse(inspect.getsource(datasets_migrate.verify_compatible))
    calls = [
        node.args[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Refusal"
    ]
    written = {arg.value for arg in calls if isinstance(arg, ast.Constant)}
    computed = [ast.unparse(arg) for arg in calls if not isinstance(arg, ast.Constant)]
    assert written
    assert computed == ["check.code"]
    return written | {check.code for checks in V2_STATE.values() for check in checks}


def test_every_code_is_stated_overridable_or_never():
    assert not NEVER_OVERRIDE.keys() & OVERRIDABLE.keys()
    assert NEVER_OVERRIDE.keys() | OVERRIDABLE.keys() == _every_code()


_STATUSES = {
    10: "slot_withdrawals_present",
    11: "migration_digest_differs",
    20: "v2_jobs_present",
    21: "v2_versions_present",
    22: "v2_definitions_present",
    23: "account_pin_principals",
    24: "answer_shares_present",
    25: "v2_components_present",
    26: "component_writes_present",
    27: "component_subjects_present",
    28: "component_withdrawals_present",
    29: "share_withdrawals_present",
    30: "share_revocations_present",
    31: "component_card_withdrawals_present",
    32: "component_card_revocations_present",
    33: "computed_address_withdrawals_present",
    34: "computed_address_revocations_present",
    35: "share_input_withdrawals_present",
    36: "share_input_revocations_present",
    37: "operator_withdrawals_present",
    38: "precondition_rows",
    39: "history_ambiguous",
    40: "migration_unrecorded",
    41: "migration_absent",
    42: "migration_unapproved",
    43: "dataset_blocks_present",
    44: "dataset_blocks_in_api_present",
    45: "api_row_withdrawals_present",
    46: "withheld_contents_present",
    47: "withheld_rows_present",
    48: "closed_account_components_present",
}
"""Images of every age return these, so a row may be added here, and none may change or go."""


def test_no_status_of_a_code_changes():
    assert {status: code for code, status in (OVERRIDABLE | NEVER_OVERRIDE).items()} == _STATUSES
    assert len(OVERRIDABLE | NEVER_OVERRIDE) == len(_STATUSES)
    assert all(10 <= status <= 19 for status in OVERRIDABLE.values())
    assert all(20 <= status <= 99 for status in NEVER_OVERRIDE.values())


def test_the_deploy_script_names_the_code_of_every_status():
    """The script reads the status alone, and stops whatever the override says from 20 to 99."""
    script = (_ROOT / ".github/scripts/deploy_compatibility.sh").read_text()
    named = re.findall(r"^    (\d+)\) echo ([a-z0-9_]+) ;;$", script, re.MULTILINE)

    assert {int(status): code for status, code in named} == _STATUSES


def test_the_deploy_guide_marks_the_same_codes_never_override():
    guide = (_ROOT / "deploy/README.md").read_text()
    never, allowed = set(), set()
    for line in guide.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split(" | ")]
        if len(cells) == 4 and cells[1] == "refused":
            codes = set(re.findall(r"`([a-z0-9_]+)`", cells[0]))
            (never if cells[3].startswith("Never override.") else allowed).update(codes)

    assert (never, allowed) == (set(NEVER_OVERRIDE), set(OVERRIDABLE))


@pytest.mark.parametrize(
    ("codes", "warnings", "status"),
    [
        (["migration_digest_differs", "slot_withdrawals_present"], [], 10),
        (["operator_withdrawals_present"], [], 37),
        (["slot_withdrawals_present", "operator_withdrawals_present"], [], 37),
        (["migration_unapproved", "v2_jobs_present"], [], 20),
        (["migration_digest_differs"], ["v2_jobs_present"], 11),
        ([], ["v2_jobs_present"], COMPATIBLE_EXIT),
    ],
    ids=["overridable", "never", "mixed", "several", "never-as-warning", "warning"],
)
def test_the_exit_status_names_a_refusal_no_override_passes(monkeypatch, codes, warnings, status):
    refusals = [Refusal(code, "0001_bootstrap.sql") for code in codes]
    refusals += [Refusal(code, "0001_bootstrap.sql", 1, warning=True) for code in warnings]
    monkeypatch.setattr(datasets_migrate, "verify_compatible", lambda **_: refusals)
    monkeypatch.setenv("OTHER_MANIFEST", _MANIFEST)

    assert _check_env("OTHER_MANIFEST") == status
