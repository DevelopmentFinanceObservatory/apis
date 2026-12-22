"""`verify-compatible` refuses to judge a manifest it cannot read, before it opens the store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database import migrate as datasets_migrate
from dfo_apis.stores.database.migrate import (
    _BOOKKEEPING_TABLE,
    UNCHECKED_EXIT,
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
