"""`verify-compatible` refuses to judge a manifest it cannot read, before it opens the store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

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
