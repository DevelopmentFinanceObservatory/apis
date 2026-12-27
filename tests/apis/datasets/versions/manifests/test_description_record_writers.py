"""Every call that writes a version row writes the version's description record in the same
transaction.

The four writers are a `spec_` mint, a collapse at mint of a multi-contributor version, a
collapsed head served from the subject head (`manifest.record_collapsed_head_version`), and an
`ops_` publish. Each record names its basis. A collapsed version's record derives from its raw
version's record, plus one step that names what was summed. A computed version's inputs are the
roots its `retrieve` steps name, and without steps each input's `id` is `null`. A failed record
insert is a store failure: it rolls the version row back and answers 503 `service_unavailable`.
A defect while building the record is not: the version is stored and served without a record,
the defect logged once at error level, for the backfill to describe once it is fixed.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager

import httpx
import pytest

from dfo_apis.datasets.admission.ledger import held_reservation
from dfo_apis.datasets.versions.manifests import version_descriptions
from dfo_apis.datasets.versions.manifests.description_record import publish_record_of
from dfo_apis.datasets.versions.manifests.version_descriptions import (
    PublishDescriber,
)
from dfo_apis.datasets.versions.storage.description_store import DESCRIPTION_RECORD_INVALID_MARKER
from dfo_apis.datasets.wire.records.versions import DESCRIPTION_BUILD_FAILED_MARKER
from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
)
from dfo_data_tools.description.records.facts import SCHEMA_VERSION
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._description_doubles import (
    DENOMINATOR,
    NUMERATOR,
    OCV,
    OPS_ID,
    publish,
    publish_body,
    publish_client,
    quotient_steps,
    read_record,
    served_steps,
    version_rows,
)
from tests.apis.datasets._version_record_store import (
    FakeVersionRecordDatasetStore,
    _VersionRecordFakeTransaction,
)


def test_an_ops_publish_writes_its_record_with_its_step_records_and_basis_publish() -> None:
    store = FakeVersionRecordDatasetStore()
    client = publish_client(store)
    steps = quotient_steps()

    response = publish(client, publish_body(steps=steps))
    assert response.status_code == 200, response.text

    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert (record.id, record.content_version, record.basis) == (OPS_ID, OCV, "publish")
    assert record.variables is None
    assert record.computed is not None
    assert sorted((ref.id, ref.content_version) for ref in record.computed.inputs) == sorted(
        [NUMERATOR, DENOMINATOR]
    )
    assert served_steps(record) == steps
    assert record.series.series == 1
    assert record.late_fields == []


def test_an_ops_publish_without_steps_records_its_inputs_without_ids() -> None:
    """With no `retrieve` step to name them, the inputs keep their content versions and an
    `id` of `null`."""
    store = FakeVersionRecordDatasetStore()

    response = publish(publish_client(store), publish_body())
    assert response.status_code == 200, response.text

    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert record.basis == "publish"
    assert record.steps is None
    assert record.computed is not None
    assert [(ref.id, ref.content_version) for ref in record.computed.inputs] == [
        (None, NUMERATOR[1]),
        (None, DENOMINATOR[1]),
    ]
    assert (record.caveats, record.evidence.labels) == (None, None)


class _RecordInsertFailingStore(FakeVersionRecordDatasetStore):
    """Fails any statement that writes `datasets.description_record`, inside the transaction
    that writes the version row."""

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[_FailingRecordWrites, None, None]:
        with super().transaction() as tx:
            yield _FailingRecordWrites(tx)


class _FailingRecordWrites:
    def __init__(self, tx: _VersionRecordFakeTransaction) -> None:
        self._tx = tx

    @staticmethod
    def _refuse(sql: str) -> None:
        if "description_record" in sql and sql.lstrip().upper().startswith("INSERT"):
            raise RuntimeError("record insert failed")

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        self._refuse(sql)
        self._tx.execute(sql, params)

    def fetch_one(self, sql: str, params: Sequence[object] = ()):
        self._refuse(sql)
        return self._tx.fetch_one(sql, params)

    def fetch_all(self, sql: str, params: Sequence[object] = ()):
        self._refuse(sql)
        return self._tx.fetch_all(sql, params)


def test_a_failed_record_insert_rolls_back_the_published_version_row() -> None:
    store = _RecordInsertFailingStore()

    response = publish(publish_client(store), publish_body())

    _assert_store_unavailable(response)
    assert version_rows(store, OPS_ID) == set()


def _assert_store_unavailable(response: httpx.Response) -> None:
    assert response.status_code == 503, response.text
    body = response.json()
    assert (body["code"], body["retryable"]) == ("service_unavailable", True)


def _defect(*args: object, **kwargs: object) -> None:
    raise RuntimeError("a defect in the record builder")


def _publish(store: FakeVersionRecordDatasetStore) -> tuple[str, str]:
    response = publish(publish_client(store), publish_body(steps=quotient_steps()))
    assert response.status_code == 200, response.text
    return OPS_ID, OCV


def _assert_a_record_builder_defect_stores_and_serves_the_version_without_a_record(
    broken: tuple[object, str],
    write: Callable[[object], tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A builder that raises, before the version write or inside its transaction, leaves the
    version stored and served with no record, and logs the defect once at error level."""
    monkeypatch.setattr(*broken, _defect)
    store = FakeVersionRecordDatasetStore()

    with caplog.at_level(logging.ERROR):
        subject_id, content_version = write(store)

    assert version_rows(store, subject_id) == {content_version}
    assert read_record(store, subject_id=subject_id, content_version=content_version) is None
    failures = [r for r in caplog.records if DESCRIPTION_BUILD_FAILED_MARKER in r.getMessage()]
    assert len(failures) == 1
    assert failures[0].levelno == logging.ERROR
    assert f"content_version={content_version}" in failures[0].getMessage()


@pytest.mark.parametrize(
    ("broken", "write"),
    [
        pytest.param(
            (version_descriptions, "publish_record_of"),
            _publish,
            id="publish-before-the-write",
        ),
        pytest.param((PublishDescriber, "describe"), _publish, id="publish-in-the-write"),
    ],
)
def test_a_record_builder_defect_stores_and_serves_the_version_without_a_record(
    broken: tuple[object, str],
    write: Callable[[object], tuple[str, str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _assert_a_record_builder_defect_stores_and_serves_the_version_without_a_record(
        broken, write, monkeypatch, caplog
    )


def _damage_record(
    store: FakeVersionRecordDatasetStore, *, subject_id: str, content_version: str
) -> None:
    """Leave the version's stored record as JSON that fails validation."""
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.description_record SET record = %s "
            "WHERE subject_id = %s AND content_version = %s",
            ('{"id": "damaged"}', subject_id, content_version),
        )


def _assert_a_rewrite_replaces_a_stored_record_that_no_longer_validates(
    write: Callable[[object], tuple[str, str]], basis: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A second write of a version whose stored record fails validation is served and stores
    the record it builds in the damaged one's place, logging the damaged one."""
    store = FakeVersionRecordDatasetStore()
    subject_id, content_version = write(store)
    written = read_record(store, subject_id=subject_id, content_version=content_version)
    _damage_record(store, subject_id=subject_id, content_version=content_version)

    # A fresh client holds no subject head, so the re-mint writes the version again.
    with caplog.at_level(logging.ERROR):
        assert write(store) == (subject_id, content_version)

    repaired = read_record(store, subject_id=subject_id, content_version=content_version)
    assert written is not None
    assert repaired is not None
    assert repaired.basis == basis
    assert repaired == written
    invalid = [r for r in caplog.records if DESCRIPTION_RECORD_INVALID_MARKER in r.getMessage()]
    assert invalid
    assert all(f"content_version={content_version}" in r.getMessage() for r in invalid)


@pytest.mark.parametrize(
    ("write", "basis"),
    [
        pytest.param(_publish, "publish", id="republish"),
    ],
)
def test_a_rewrite_replaces_a_stored_record_that_no_longer_validates(
    write: Callable[[object], tuple[str, str]], basis: str, caplog: pytest.LogCaptureFixture
) -> None:
    _assert_a_rewrite_replaces_a_stored_record_that_no_longer_validates(write, basis, caplog)


def _assert_a_rewrite_leaves_a_record_of_a_later_schema_as_it_stands(
    write: Callable[[object], tuple[str, str]],
) -> None:
    """A version a later image recorded, rewritten by this image during a rollout or after a
    rollback, is served and keeps the later image's record."""
    store = FakeVersionRecordDatasetStore()
    subject_id, content_version = write(store)
    later = {"id": subject_id, "schema_version": SCHEMA_VERSION + 1, "a_later_member": True}
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.description_record SET schema_version = %s, record = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (SCHEMA_VERSION + 1, json.dumps(later), subject_id, content_version),
        )

    # A fresh client holds no subject head, so the re-mint writes the version again.
    assert write(store) == (subject_id, content_version)

    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT schema_version, record FROM datasets.description_record "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )
    assert row is not None
    assert (row["schema_version"], row["record"]) == (SCHEMA_VERSION + 1, later)


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(_publish, id="republish"),
    ],
)
def test_a_rewrite_leaves_a_record_of_a_later_schema_as_it_stands(
    write: Callable[[object], tuple[str, str]],
) -> None:
    _assert_a_rewrite_leaves_a_record_of_a_later_schema_as_it_stands(write)


def _summing_steps() -> list[dict[str, object]]:
    """`quotient_steps` and a sum step, which names a graph ref the record's labels are read
    for."""
    return [
        *quotient_steps(),
        {
            "id": "s4",
            "op": "sum_variables",
            "input": "s3",
            "summed": {"count": 1, "variables": [{"ref": "Count_Person"}]},
        },
    ]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(GraphDeadlineExceededError("deadline passed"), id="past-its-deadline"),
        pytest.param(
            GraphCapExceededError("body too large", cap_kind="bytes", cap=1, observed=2),
            id="past-its-size-cap",
        ),
    ],
)
def test_a_publish_label_read_is_bounded_and_a_failed_one_still_stores_the_record(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The publish's label read runs under the description route's 10 s bound, and a read that
    fails leaves the labels unread and the record stored."""
    deadlines: list[float | None] = []

    def failing(self: EnrichmentLookup, refs: object, *, deadline: float | None = None) -> None:
        deadlines.append(deadline)
        raise error

    monkeypatch.setattr(EnrichmentLookup, "lookup", failing)
    store = FakeVersionRecordDatasetStore()
    steps = _summing_steps()
    started = time.monotonic()

    response = publish(publish_client(store), publish_body(steps=steps))

    assert response.status_code == 200, response.text
    assert len(deadlines) == 1
    assert deadlines[0] is not None
    assert started < deadlines[0] <= time.monotonic() + 10
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert served_steps(record) == steps
    assert record.evidence.labels == []


def test_a_publish_label_read_holds_no_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The publish's label read waits on the graph, so it runs once the publish's reservation
    has ended, and the record is stored with the labels read."""
    held_at_read: list[bool] = []
    lookup = EnrichmentLookup.lookup

    def watched(self: EnrichmentLookup, refs, *, deadline: float | None = None):
        held_at_read.append(held_reservation() is not None)
        return lookup(self, refs, deadline=deadline)

    monkeypatch.setattr(EnrichmentLookup, "lookup", watched)
    store = FakeVersionRecordDatasetStore()

    response = publish(publish_client(store), publish_body(steps=_summing_steps()))

    assert response.status_code == 200, response.text
    assert held_at_read == [False]
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert served_steps(record) == _summing_steps()


def test_a_publish_reads_its_labels_under_the_requests_graph_release() -> None:
    """The label read on the work executor reads the code index from the release the request
    bound, so the record is stored. Lost on the pool thread, the binding would fail the read and
    leave the version without a record."""
    store = FakeVersionRecordDatasetStore()

    response = publish(publish_client(store), publish_body(steps=_summing_steps()))

    assert response.status_code == 200, response.text
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert served_steps(record) == _summing_steps()


def test_a_publish_builds_its_record_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The record built to read its labels before the write is the one the write stores."""
    built: list[object] = []

    def counted(*args: object, **kwargs: object) -> object:
        built.append(args)
        return publish_record_of(*args, **kwargs)

    monkeypatch.setattr(version_descriptions, "publish_record_of", counted)
    store = FakeVersionRecordDatasetStore()

    response = publish(publish_client(store), publish_body(steps=quotient_steps()))

    assert response.status_code == 200, response.text
    assert len(built) == 1
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert served_steps(record) == quotient_steps()
