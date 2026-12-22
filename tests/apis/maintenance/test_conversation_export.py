"""`conversation_export.read_conversation_export`: the export `ai`'s harness job writes, read
and verified before the cited-frame backfill or its gate uses it. The bytes are those
`harness.cited_frames_export.encode` writes."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from google.api_core.exceptions import Forbidden

from dfo_apis.maintenance.conversation_export import (
    ExportRefused,
    Refusal,
    Role,
    read_conversation_export,
)
from dfo_data_tools.platform.telemetry.job_output import failure_text
from tests.apis.datasets.serving.builds._support import DirectoryObjects

_NAME = "exports/conversation-frames/v1/20261215T090000Z.jsonl"
_GENERATED = datetime(2026, 12, 15, 9, tzinfo=UTC)
_PAIRS = [
    {
        "spec_id": "spec_" + "1" * 32,
        "content_version": "cv_" + "1" * 32,
        "roles": ["fetched", "member", "served"],
        "conversations": 2,
        "last_seen": "2026-12-14T08:00:00Z",
    },
    {
        "spec_id": "spec_" + "2" * 32,
        "content_version": "cv_" + "2" * 32,
        "roles": ["requested"],
        "conversations": 1,
        "last_seen": "2026-12-14T08:00:00Z",
    },
]


def _encode(*, pairs_declared: int = len(_PAIRS), lines: list[dict] | None = None) -> bytes:
    header = {
        "export_version": 1,
        "generated_at": "2026-12-15T09:00:00Z",
        "conversations": 2,
        "pairs": pairs_declared,
    }
    return "".join(
        json.dumps(line, separators=(",", ":")) + "\n"
        for line in [header, *(_PAIRS if lines is None else lines)]
    ).encode()


_DENIED = b"denied"
"""A bucket whose read the store refuses, as without the identity's grant."""


def _denied(object_name: str) -> bytes:
    raise Forbidden(f"GET {object_name}: storage.objects.get denied")


def _bucket(tmp_path: Path, data: bytes | None) -> DirectoryObjects:
    """`ai`'s frame bucket holding `data` under `_NAME`, or no object with `None`."""
    path = tmp_path / "ai" / _NAME
    path.parent.mkdir(parents=True)
    if data is not None:
        path.write_bytes(data)
    return DirectoryObjects(tmp_path / "ai")


def test_an_export_with_its_digest_count_and_age_reads_every_pair_and_role(tmp_path: Path):
    data = _encode()

    export = read_conversation_export(
        _bucket(tmp_path, data),
        _NAME,
        sha256=hashlib.sha256(data).hexdigest(),
        now=_GENERATED + timedelta(hours=23),
    )

    assert export.generated_at == _GENERATED
    assert [(p.pair, p.roles) for p in export.pairs] == [
        (("spec_" + "1" * 32, "cv_" + "1" * 32), {Role.FETCHED, Role.MEMBER, Role.SERVED}),
        (("spec_" + "2" * 32, "cv_" + "2" * 32), {Role.REQUESTED}),
    ]


@pytest.mark.parametrize(
    ("data", "digest_of", "age", "reason"),
    [
        (None, _encode(), timedelta(hours=1), Refusal.UNREADABLE),
        (_DENIED, _encode(), timedelta(hours=1), Refusal.UNREADABLE),
        (_encode(), _encode() + b"\n", timedelta(hours=1), Refusal.DIGEST_MISMATCH),
        (_encode(pairs_declared=3), None, timedelta(hours=1), Refusal.PAIR_COUNT_MISMATCH),
        (_encode(lines=_PAIRS[:1]), None, timedelta(hours=1), Refusal.PAIR_COUNT_MISMATCH),
        (_encode(), None, timedelta(hours=24, seconds=1), Refusal.STALE),
    ],
    ids=[
        "absent",
        "permission-denied",
        "digest",
        "header-count-above",
        "line-dropped",
        "older-than-a-day",
    ],
)
def test_a_tampered_or_stale_export_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: bytes | None,
    digest_of: bytes | None,
    age: timedelta,
    reason: Refusal,
):
    bucket = _bucket(tmp_path, None if data is _DENIED else data)
    if data is _DENIED:
        monkeypatch.setattr(bucket, "read", _denied)
    with pytest.raises(ExportRefused) as refused:
        read_conversation_export(
            bucket,
            _NAME,
            sha256=hashlib.sha256(digest_of or data or b"").hexdigest(),
            now=_GENERATED + age,
        )

    assert refused.value.reason is reason
    if data is _DENIED:
        assert "Forbidden" in str(refused.value)


_HEADER, _FIRST, _SECOND = _encode().splitlines()


@pytest.mark.parametrize(
    ("data", "stated"),
    [
        (_HEADER.replace(b':1,"gen', b':"MADEUP","gen'), "line 1: 'export_version' is not 1"),
        (_HEADER.replace(b"00Z", b"00"), "line 1: 'generated_at' names no time zone"),
        (_HEADER.replace(b"2026-", b"MADEUP"), "line 1: 'generated_at' is not a date and time"),
        (_HEADER.replace(b'"pairs"', b'"MADEUP"'), "line 1: no 'pairs'"),
        (b"", "the export is empty"),
        (b"\xff", "the export is not UTF-8"),
        (_HEADER + b"\n\n" + _FIRST + b"\n" + _SECOND[:60], "line 4: not JSON at column 52"),
        (_HEADER + b'\n["MADEUP"]', "line 2: a list, not an object"),
        (_HEADER + b"\n" + _FIRST.replace(b'"roles"', b'"MADEUP"'), "line 2: no 'roles'"),
        (
            _HEADER + b"\n" + _FIRST.replace(b'["fetched","member","served"]', b"[]"),
            "line 2: the pair has no role",
        ),
        (
            _HEADER + b"\n" + _FIRST.replace(b"fetched", b"MADEUP"),
            "line 2: 'roles' names one that is not served, requested, member, fetched",
        ),
        (
            _HEADER + b"\n" + _FIRST.replace(b'"cv_' + b"1" * 32 + b'"', b'{"MADEUP":1}'),
            "line 2: 'spec_id' and 'content_version' are not two strings",
        ),
    ],
)
def test_a_malformed_export_is_refused_by_line_and_member_with_no_value_of_it(
    tmp_path: Path, data: bytes, stated: str
):
    with pytest.raises(ExportRefused) as refused:
        read_conversation_export(
            _bucket(tmp_path, data),
            _NAME,
            sha256=hashlib.sha256(data).hexdigest(),
            now=_GENERATED,
        )

    assert failure_text(refused.value) == f"ExportRefused: malformed: {stated}"
