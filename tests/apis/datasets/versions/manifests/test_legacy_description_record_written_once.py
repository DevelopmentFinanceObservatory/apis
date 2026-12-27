"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

from tests.apis.datasets._description_doubles import (
    forget_record,
    read_record,
)
from tests.apis.datasets._legacy_description_doubles import datasets_client, mint_definition
from tests.apis.datasets._rendering_store_doubles import _FakeHeadStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore

_STALE = timedelta(days=30)


def _rebuilt(client, heads: _FakeHeadStore, spec_id: str) -> dict[str, Any]:
    """A second mint of the `definition` fixture after its head has aged, so it materialises
    again and writes onto the version the first mint stored. A head hit writes no record."""
    heads.age_head(spec_id, age=_STALE)
    manifest = mint_definition(client)
    assert manifest["trace"]["served_from"] != "head"
    return manifest


def test_a_mint_that_finds_its_version_recorded_leaves_the_record_as_it_is() -> None:
    store = FakeVersionRecordDatasetStore()
    heads = _FakeHeadStore()
    client = datasets_client(store, head_store=heads)
    first = mint_definition(client)
    spec_id, content_version = first["definition"]["spec_id"], first["content_version"]
    written = read_record(store, subject_id=spec_id, content_version=content_version)
    assert written is not None

    second = _rebuilt(client, heads, spec_id)

    assert second["content_version"] == content_version
    assert read_record(store, subject_id=spec_id, content_version=content_version) == written


def test_a_mint_that_finds_its_version_without_a_record_writes_one() -> None:
    store = FakeVersionRecordDatasetStore()
    heads = _FakeHeadStore()
    client = datasets_client(store, head_store=heads)
    first = mint_definition(client)
    spec_id, content_version = first["definition"]["spec_id"], first["content_version"]
    forget_record(store, subject_id=spec_id, content_version=content_version)

    _rebuilt(client, heads, spec_id)

    record = read_record(store, subject_id=spec_id, content_version=content_version)
    assert record is not None
    assert record.basis == "mint"


_WINNER_PREPARED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


_WINNER_SOURCE_NAME = "The winner's source name"


def test_a_writer_that_lost_the_race_records_the_winners_citation_and_date() -> None:
    """The version row holds what the first writer stored, here a date and a source name no
    mint of this test would produce. A later mint that rebuilds the same version, finding no
    record, builds it from the stored version and not from its own trace."""
    store = FakeVersionRecordDatasetStore()
    heads = _FakeHeadStore()
    client = datasets_client(store, head_store=heads)
    first = mint_definition(client)
    spec_id, content_version = first["definition"]["spec_id"], first["content_version"]
    forget_record(store, subject_id=spec_id, content_version=content_version)
    citation = first["citation"]
    citation["sources"][0]["label"] = _WINNER_SOURCE_NAME
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_record SET prepared_at = %s, citation = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (_WINNER_PREPARED, citation, spec_id, content_version),
        )

    loser = _rebuilt(client, heads, spec_id)

    assert loser["content_version"] == content_version
    record = read_record(store, subject_id=spec_id, content_version=content_version)
    assert record is not None
    assert record.evidence.prepared == date(2026, 1, 2)
    assert [source.name for source in record.evidence.sources] == [_WINNER_SOURCE_NAME]
