"""The statements and bucket reads of `admin collect-identity-references`, with no store."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager

import pytest

from dfo_apis.maintenance.identity_parts import SOURCES, read_part
from dfo_apis.maintenance.identity_snapshot import collect_part
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database.bounds import TransactionBounds

_SPEC = "spec_" + "1" * 32
_CV = "cv_" + "2" * 32

_PERSONAL = {
    "actor",
    "actor_key",
    "caller",
    "caller_key",
    "create_request_sha256",
    "held_bytes",
    "id",
    "incoming_bytes",
    "legacy_owner",
    "owner",
    "owner_kind",
    "principal",
    "question_hash",
    "title",
    "trace_id",
    "write_token_sha256",
}


class _EmptyStore:
    """A store with no rows, which records every statement."""

    bounds = TransactionBounds()

    def __init__(self) -> None:
        self.statements: list[str] = []

    @contextmanager
    def transaction(self, *, deadline: float | None = None) -> Generator[_EmptyStore]:
        yield self

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        self.statements.append(sql)

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        self.statements.append(sql)
        return None if "to_regclass" in sql else {"n": 0}

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        self.statements.append(sql)
        return []


class _Objects:
    """Bucket objects by name. One with no bytes is listed and gone at its read."""

    def __init__(self, objects: Mapping[str, bytes | None]) -> None:
        self._objects = objects

    def names(self, prefix: str) -> list[str]:
        return sorted(name for name in self._objects if name.startswith(prefix))

    def read(self, object_name: str) -> bytes:
        data = self._objects[object_name]
        if data is None:
            raise ObjectMissing(bucket="ai", object_name=object_name)
        return data


def _collect(objects: Mapping[str, bytes | None]):
    datasets, presentation, out = _EmptyStore(), _EmptyStore(), io.StringIO()
    collect_part(
        out,
        release="rel-1",
        datasets=datasets,
        presentation=presentation,
        objects=_Objects(objects),
    )
    return read_part(out.getvalue().splitlines(), name="apis"), datasets, presentation


def test_no_statement_names_a_personal_column_and_each_database_is_read_in_one_snapshot():
    part, datasets, presentation = _collect({})

    assert part.trailer.counts == dict.fromkeys(SOURCES["apis"], 0)
    for store in (datasets, presentation):
        assert "REPEATABLE READ, READ ONLY" in store.statements[0]
        assert "statement_timeout" in store.statements[1]
        for sql in store.statements:
            # A selected column is a bare word: string literals hold JSON keys, and an alias
            # follows AS.
            words = set(re.findall(r"\w+", re.sub(r"'[^']*'|\bAS \w+", "", sql)))
            assert not words & _PERSONAL, sql
            assert "*" not in re.sub(r"'[^']*'|\(\*\)|2 \* count", "", sql), sql


def _json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def test_bucket_records_of_every_layout_are_read_and_an_expired_object_is_not_counted():
    pair = {"spec_id": _SPEC, "content_version": _CV}
    mint = {"frame": pair, "dataset": pair, "scope": {"note": "free text"}}
    grouped = {"format": "parquet", "groupby": {"by": ["time_period"]}}
    part, _, _ = _collect(
        {
            "mints/v4/a.json": _json({**mint, "options": {"format": "parquet"}}),
            "mints/v5/b.json": _json({**mint, "options": grouped}),
            "mints/v5/expired.json": None,
            "anchors/v5/c.json": _json(
                {
                    "populations": [
                        {"spec_id": _SPEC, "bindings": {}},
                        {"pair": [[{"spec_id": _SPEC, "bindings": {}}], []], "keys": {}},
                    ],
                    "roots": [pair],
                    "period": "2024",
                }
            ),
        }
    )

    assert (part.trailer.counts["mint_records"], part.trailer.counts["anchors"]) == (2, 3)
    options = [line.options for line in part.references if line.source == "mint_records"]
    assert options == [None, {"groupby": {"by": ["time_period"]}}]


@pytest.mark.parametrize("data", [b"not json", b"[]", b'{"dataset":{}}'])
def test_an_object_that_is_no_record_fails_the_run(data: bytes):
    with pytest.raises(ValueError, match=r"mints/v5/bad\.json"):
        _collect({"mints/v5/bad.json": data})
