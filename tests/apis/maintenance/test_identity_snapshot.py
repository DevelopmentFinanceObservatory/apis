"""The statements and bucket reads of `admin collect-identity-references`, with no store."""

from __future__ import annotations

import io
import json
import re
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from dfo_apis.maintenance import identity_snapshot
from dfo_apis.maintenance.identity_parts import EXPECTED_TABLES, SOURCES, read_part
from dfo_apis.maintenance.identity_snapshot import (
    DATASETS_SOURCES,
    PRESENTATION_SOURCES,
    UNREAD,
    CollectionRefused,
    collect_identity_references_command,
    collect_part,
)
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.database.bounds import TransactionBounds

_SPEC = "spec_" + "1" * 32
_OTHER = "spec_" + "3" * 32
_NESTED = "spec_" + "4" * 32
_GONE = "spec_" + "6" * 32
_CV, _HELD = "cv_" + "2" * 32, "cv_" + "5" * 32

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


_SEARCHED = (
    r"ARRAY\(SELECT m\[1\] FROM regexp_matches\("
    r"t\.\"\w+\"::text, '[^']*', 'g'\) AS m\)"
)


class _EmptyStore:
    """A store with every declared column and no rows, which records every statement."""

    bounds = TransactionBounds()

    def __init__(self, schema: str) -> None:
        self.statements: list[str] = []
        sources = DATASETS_SOURCES if schema == "datasets" else PRESENTATION_SOURCES
        names = {f"{schema}.{column}" for source in sources for column in source.columns}
        names |= {name for name in UNREAD if name.startswith(f"{schema}.")}
        types = dict.fromkeys(names, "text")
        types |= {f"{table}.n": "bigint" for table in EXPECTED_TABLES if table.startswith(schema)}
        self.columns: list[Mapping[str, object]] = [
            {
                "schema_name": schema,
                "table_name": table,
                "column_name": column,
                "type_name": type_name,
                "granted": True,
            }
            for (_, table, column), type_name in (
                (name.split("."), type_name) for name, type_name in sorted(types.items())
            )
        ]

    @contextmanager
    def transaction(self, *, deadline: float | None = None) -> Generator[_EmptyStore]:
        yield self

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        self.statements.append(sql)

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        self.statements.append(sql)
        return None

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        self.statements.append(sql)
        return self.columns if "pg_attribute" in sql else []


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
    datasets, presentation, out = (
        _EmptyStore("datasets"),
        _EmptyStore("presentation"),
        io.StringIO(),
    )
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
        for sql in store.statements[2:]:
            # A selected column is a bare word: string literals hold JSON keys, and an alias
            # follows AS. A search returns the ids it matches and no other text.
            bare = re.sub(_SEARCHED, "", sql)
            if "FROM datasets.v2_version v" in sql:
                # `id` is a share's address, and here a version's.
                bare = bare.replace("v.id", "")
            words = set(re.findall(r"\w+", re.sub(r"'[^']*'|\bAS \w+", "", bare)))
            assert not words & _PERSONAL, sql
            assert "*" not in re.sub(r"'[^']*'|\(\*\)|2 \* count", "", bare), sql


def _json(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()


def test_bucket_records_of_every_layout_are_read_and_a_deleted_one_keeps_the_ids_of_its_name():
    pair = {"spec_id": _SPEC, "content_version": _CV}
    mint = {"frame": pair, "dataset": pair, "scope": {f"source_{_NESTED}": f"/{_OTHER}/{_HELD}"}}
    grouped = {"format": "parquet", "groupby": {"by": ["time_period"]}}
    part, _, _ = _collect(
        {
            "mints/v4/a.json": _json({**mint, "options": {"format": "parquet"}}),
            "mints/v5/b.json": _json({**mint, "options": grouped}),
            f"mints/v5/{_GONE}/{_CV}.json": None,
            "exports/conversation-frames/v1/a.jsonl": None,
            f"frames/v5/{_OTHER}/{_CV}.parquet": None,
            f"frames/v5/{_OTHER}/{_HELD}.parquet": None,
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

    assert (part.trailer.counts["mint_records"], part.trailer.counts["anchors"]) == (4, 3)
    assert part.trailer.objects["mints/"].model_dump() == {
        "listed": 3,
        "gone": 1,
        "gone_ids": (_GONE,),
        "gone_versions": (f"{_GONE}@{_CV}",),
    }
    options = [line.options for line in part.references if line.source == "mint_records"]
    assert options == [None, None, *[{"groupby": {"by": ["time_period"]}}] * 2]
    assert part.trailer.text_ids["ai_bucket.mints/"].unextracted == (_OTHER, _NESTED, _GONE)
    # No record names the pair of the frame object. A record also holds one version of the two.
    frames = part.trailer.unnamed_frames
    assert frames is not None
    assert (frames.ids, frames.versions) == ((_OTHER,), (f"{_OTHER}@{_CV}", f"{_OTHER}@{_HELD}"))
    assert part.trailer.text_ids["ai_bucket.frames/"].unextracted == ()
    assert part.trailer.unextracted_versions == (f"{_OTHER}@{_HELD}", f"{_GONE}@{_CV}")


def test_a_mint_record_with_a_damaged_pair_is_counted_and_the_run_goes_on():
    pair = {"spec_id": _SPEC, "content_version": _CV}
    options = {"columns": ["party_kind"]}
    part, _, _ = _collect(
        {
            f"mints/v5/{at}.json": _json(
                {"frame": pair, "dataset": pair | damaged, "options": options}
            )
            for at, damaged in enumerate(({"spec_id": [_SPEC]}, {"content_version": {"v": _CV}}))
        }
    )

    assert part.trailer.other_ids == {"mint_records": 1}
    assert part.trailer.counts["mint_records"] == 4
    assert Counter((line.content_version, line.version_dropped) for line in part.references) == {
        (_CV, None): 2,
        (None, True): 1,
    }


def test_an_object_outside_the_declared_prefixes_stops_the_run_by_prefix():
    objects = dict.fromkeys(
        ("exports/other/v1/a", "exports/other/b", "plans/v1/a", "Private words", "frames/v5/a")
    )
    with pytest.raises(CollectionRefused) as refused:
        _collect(objects)
    stated = "{'': 1, 'exports/other/': 2, 'plans/': 1}"
    assert str(refused.value).endswith(stated)


@pytest.mark.parametrize("data", [b"not json", b"[]", b'{"dataset":{}}'])
def test_an_object_that_is_no_record_fails_the_run(data: bytes):
    with pytest.raises(CollectionRefused, match=r"mints/v5/bad\.json"):
        _collect({"mints/v5/bad.json": data})


def test_a_failed_read_logs_no_stored_value(monkeypatch, capsys, tmp_path):
    """A database error can quote the row it failed on."""
    stored = "Private words"

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError({"C": "22P02", "M": stored})

    monkeypatch.setattr(identity_snapshot, "collect_part", fail)
    monkeypatch.setattr(identity_snapshot, "shared_pool", lambda: None)
    monkeypatch.setattr(identity_snapshot, "close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.presentation.store.provider.shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.presentation.store.provider.close_shared_pool", lambda: None)
    monkeypatch.setattr(identity_snapshot, "storage_client", MagicMock())

    target = tmp_path / "part"
    assert collect_identity_references_command(ai_bucket="ai", out=str(target)) == 1
    logged = capsys.readouterr().err
    assert json.loads(logged)["error_type"] == "RuntimeError"
    assert json.loads(logged)["sqlstate"] == "22P02"
    assert "Private" not in logged
    assert not target.exists()
