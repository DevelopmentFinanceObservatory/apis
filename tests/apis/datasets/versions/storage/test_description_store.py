"""Tests for the description store, over the SQLite store double that runs its real SQL."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from typing import Any, cast, get_args

import pytest
from jsonschema import Draft202012Validator

from dfo_apis.datasets.versions.storage.description_store import (
    DESCRIPTION_RECORD_INVALID_MARKER,
    LiveDescriptionStore,
)
from dfo_data_tools.description.records.facts import (
    SCHEMA_VERSION,
    Builds,
    ComputedFacts,
    DescriptionRecord,
    Evidence,
    InputVersion,
    LabelEvidence,
    LateField,
    SeriesFacts,
    StatusCounts,
)
from dfo_data_tools.description.text.compose import describe_version
from tests.apis.datasets._v1_rows import store_description
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.versions.manifests.test_description_record import (
    STAMPED_BINDINGS,
    _mint,
    family_raw_bound,
)
from tests.data_tools.description.text.test_accept_compose import todays_words

_OPS_ID = "ops_3c9e1f7a2b8d4e6f"
_OCV = "ocv_8d2a6f1c9e3b7a5d"
_INPUT = InputVersion(
    id="spec_91d7345eec81a029629938b3d0ffd775",
    content_version="cv_b785befb9f87471de96eb31cd7c56f5c",
)
_RECORDED = datetime(2026, 10, 11, 8, 0, tzinfo=UTC)


def _evidence(title: str) -> Evidence:
    return Evidence(
        prepared="2026-10-11",
        title=title,
        sources=[],
        source_release=None,
        labels=[],
        membership=None,
        builds=Builds(origin_catalogue=None, code_index=None, coverage=None, method_status=None),
    )


def _record(*, title: str = "Gross ODA per capita", **overrides: Any) -> DescriptionRecord:
    """An `ops_` record whose `steps` and status counts are still `null`."""
    fields: dict[str, Any] = {
        "id": _OPS_ID,
        "content_version": _OCV,
        "schema_version": SCHEMA_VERSION,
        "basis": "publish",
        "index_stamp": None,
        "variables": None,
        "computed": ComputedFacts(inputs=[_INPUT], composed=None),
        "series": SeriesFacts(
            series=3,
            rows=None,
            periods=None,
            span=None,
            grain=None,
            latest_period=None,
            series_reaching_latest=None,
            entities_by_role=None,
            by_source_unit=None,
            status=StatusCounts(estimated=None, provisional=None),
        ),
        "steps": None,
        "caveats": [],
        "evidence": _evidence(title),
        "late_fields": [],
    }
    return DescriptionRecord.model_validate(fields | overrides)


@pytest.fixture
def dataset_store() -> Iterator[FakeVersionRecordDatasetStore]:
    store = FakeVersionRecordDatasetStore()
    yield store
    store.close()


@pytest.fixture
def store(dataset_store: FakeVersionRecordDatasetStore) -> LiveDescriptionStore:
    return LiveDescriptionStore(store=dataset_store)


def _insert(dataset_store: FakeVersionRecordDatasetStore, record: DescriptionRecord) -> None:
    store_description(dataset_store, record, recorded_at=_RECORDED)


def test_a_record_reads_back_as_written_and_an_absent_one_reads_none(
    dataset_store: FakeVersionRecordDatasetStore, store: LiveDescriptionStore
) -> None:
    record = _record()

    assert store.read_description(id=_OPS_ID, content_version=_OCV) is None
    _insert(dataset_store, record)
    assert store.read_description(id=_OPS_ID, content_version=_OCV) == record


def test_a_batched_read_returns_each_stored_record_by_version_and_leaves_out_absent_ones(
    dataset_store: FakeVersionRecordDatasetStore, store: LiveDescriptionStore
) -> None:
    first = _record()
    other = ("ops_" + "e" * 16, "ocv_" + "e" * 16)
    second = _record(id=other[0], content_version=other[1])
    absent = ("ops_" + "0" * 16, "ocv_" + "0" * 16)
    _insert(dataset_store, first)
    _insert(dataset_store, second)

    read = store.read_descriptions(versions=[other, absent, (_OPS_ID, _OCV)])

    assert read == {other: second, (_OPS_ID, _OCV): first}
    assert store.read_descriptions(versions=[]) == {}


def test_a_row_that_fails_validation_reads_as_none_and_is_logged(
    dataset_store: FakeVersionRecordDatasetStore,
    store: LiveDescriptionStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _insert(dataset_store, _record())
    with dataset_store.transaction() as tx:
        tx.execute("UPDATE datasets.description_record SET record = %s", ('{"id": "damaged"}',))

    with caplog.at_level(logging.ERROR):
        assert store.read_description(id=_OPS_ID, content_version=_OCV) is None

    invalid = [r for r in caplog.records if DESCRIPTION_RECORD_INVALID_MARKER in r.getMessage()]
    assert [r.levelno for r in invalid] == [logging.ERROR]
    assert all(f"content_version={_OCV}" in r.getMessage() for r in invalid)


def test_a_row_of_a_later_schema_reads_as_none_and_is_not_logged_as_damaged(
    dataset_store: FakeVersionRecordDatasetStore,
    store: LiveDescriptionStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A later image's record is no record to this image."""
    later = {
        **_record(title="Later", basis="publish").model_dump(mode="json"),
        "schema_version": SCHEMA_VERSION + 1,
        "a_later_member": True,
    }
    with dataset_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.description_record "
            "(subject_id, content_version, schema_version, basis, record, recorded_at) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (_OPS_ID, _OCV, SCHEMA_VERSION + 1, "publish", json.dumps(later), _RECORDED),
        )

    with caplog.at_level(logging.INFO):
        assert store.read_description(id=_OPS_ID, content_version=_OCV) is None

    assert not [r for r in caplog.records if DESCRIPTION_RECORD_INVALID_MARKER in r.getMessage()]


def _store_version_1_row(dataset_store: FakeVersionRecordDatasetStore, record: DescriptionRecord):
    """Store `record` as an image of schema version 1 wrote it: its JSON and its column both
    say 1, and it holds no member version 2 added. Returns the stored JSON."""
    stored = {**record.model_dump(mode="json"), "schema_version": 1}
    with dataset_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.description_record "
            "(subject_id, content_version, schema_version, basis, record, recorded_at) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (_OPS_ID, _OCV, 1, record.basis, json.dumps(stored), _RECORDED),
        )
    return stored


def _stored_row(dataset_store: FakeVersionRecordDatasetStore) -> tuple[int, dict[str, Any]]:
    with dataset_store.transaction() as tx:
        row = tx.fetch_one("SELECT schema_version, record FROM datasets.description_record")
    assert row is not None
    return cast(int, row["schema_version"]), cast(dict[str, Any], row["record"])


_VERSION_1_RECORD = _record(
    basis="backfill",
    steps=[],
    evidence=_evidence("A version 1 title").model_copy(
        update={
            "labels": [
                LabelEvidence(ref="country/KEN", label="Kenya", read=datetime(2026, 10, 1).date())
            ]
        }
    ),
    late_fields=[LateField(field="steps", arrived=_RECORDED, basis="publish")],
)


def test_a_version_1_row_reads_as_the_latest_version_and_is_not_rewritten(
    dataset_store: FakeVersionRecordDatasetStore, store: LiveDescriptionStore
) -> None:
    """A record an earlier image wrote reads whole, its basis, label evidence and late fields
    kept, at this image's schema version, which its description serves; the read leaves the
    row as it was."""
    stored = _store_version_1_row(dataset_store, _VERSION_1_RECORD)

    read = store.read_description(id=_OPS_ID, content_version=_OCV)
    batched = store.read_descriptions(versions=[(_OPS_ID, _OCV)])

    assert read == _VERSION_1_RECORD
    assert batched == {(_OPS_ID, _OCV): _VERSION_1_RECORD}
    assert describe_version(read, todays_words())["built_from"]["facts_schema"] == SCHEMA_VERSION
    assert _stored_row(dataset_store) == (1, stored)


@pytest.mark.parametrize(("binding", "stamp"), STAMPED_BINDINGS)
def test_a_stored_record_reads_on_the_shape_of_the_version_it_is_stamped(
    dataset_store: FakeVersionRecordDatasetStore,
    store: LiveDescriptionStore,
    binding: Mapping[str, Any] | None,
    stamp: int,
) -> None:
    """A record holding nothing version 2 added is stored at version 1, and its JSON is one
    an image of version 1 validates; a record narrowing a dimension to a set is stored at
    version 2, whose shape reads it and version 1's refuses it. Both read back here whole."""
    record = _mint(family_raw_bound(binding))

    _insert(dataset_store, record)
    column, stored = _stored_row(dataset_store)

    assert (column, stored["schema_version"]) == (stamp, stamp)
    assert not list(Draft202012Validator(_record_shape(stamp)).iter_errors(stored))
    as_version_1 = {**stored, "schema_version": 1}
    assert Draft202012Validator(_record_shape(1)).is_valid(as_version_1) is (stamp == 1)
    read = store.read_description(id=record.id, content_version=record.content_version)
    assert read == record.model_copy(update={"schema_version": SCHEMA_VERSION})


# The digest of `DescriptionRecord.model_json_schema()` under each `SCHEMA_VERSION`.
_RECORD_SCHEMA_DIGESTS = {
    1: "0bb8f26a863e0a7ed2a4a5500a078dcb45e96133bf78700fae694df77d640b42",
    2: "d23afdaef1a2f273b0145014153dc85f16d96a9266b652f298b94f9827cf2148",
    3: "af5d6e71ebe944ef6340910dc519b1db475424034eeda786015e792987844332",
    4: "696ff47415a5c40fc63854e5a5340770729b2149511394c0d2354afc20e5cbef",
    5: "0d174085f610a352e2c87c430515a453f1aedfd3a69482f3f02804a9ad8d3adb",
    6: "8ac0ddea943c7e05801ab201592412d5ced61dc611de0095bf5d7033b0af5f45",
    7: "561d7315ca8dce30df581f1066188407e2781915f145398594eddc6a1dc4f651",
}

# The members each schema version added to the record's models, by model name.
_ADDED_IN = {
    2: (("DimensionFacts", "within_set"),),
    3: (("SimpleUnit", "deflation_basis"),),
    4: (("Step", "reporters_summed"),),
    5: (("Step", "reporters_combined"),),
    6: (("CaveatFact", "reason"),),
    7: (("LeftOut", "unranked_members"), ("LeftOut", "undeclared_totals")),
}

# The values each schema version added to an enumerated member, by model and member name.
_VALUES_ADDED_IN = {
    4: (("CaveatFact", "kind", "reporters_summed"),),
    5: (("CaveatFact", "kind", "reporters_combined"),),
    6: (("CaveatFact", "kind", "change_left_out"),),
}

# The digest of each schema version's record shape (`_record_shape`). Version 1's is that of
# the version 1 image's own model, descriptions aside.
_RECORD_SHAPE_DIGESTS = {
    1: "e3197940e10137db6cf5e84378cc620b245468c7a176dc0e19e87e97b3b8aa66",
    2: "f4e469419b8dccce899ed42093ff5c21a009e879af0838f48bfde403fd366af0",
    3: "9a08b1a7da7df70b92bea03a305ec7fe8302209e9023f1ceb4842535df063be2",
    4: "30527cf8e1061310ff3fec93cc9e374ba04925eac86d4bcfca656703c1808288",
    5: "dfad7c33e7605e8a72523ef317ecdbb09a29abe8b801902966746b03dcb96ec6",
    6: "a8e396f5920adfb61a0117f0fc3d37f0daf7a4b755db03bb7aa65318686e808a",
    7: "f723a80f7d64256c05ddc5dd798929c740b01140196c16698c014243ea914fca",
}


def _without_descriptions(schema: object) -> object:
    if isinstance(schema, dict):
        return {k: _without_descriptions(v) for k, v in schema.items() if k != "description"}
    if isinstance(schema, list):
        return [_without_descriptions(v) for v in schema]
    return schema


def _record_shape(version: int) -> dict[str, Any]:
    """The JSON schema an image of schema `version` validates a stored record against, read
    from this model: its `schema_version` is `version`, and it lacks each member a later
    version added. Descriptions are left out, since they do not change what reads."""
    schema = copy.deepcopy(DescriptionRecord.model_json_schema())
    schema["properties"]["schema_version"] = {
        "const": version,
        "title": "Schema Version",
        "type": "integer",
    }
    for added, members in _ADDED_IN.items():
        if added > version:
            for model, member in members:
                del schema["$defs"][model]["properties"][member]
    for added, values in _VALUES_ADDED_IN.items():
        if added > version:
            for model, member, value in values:
                schema["$defs"][model]["properties"][member]["enum"].remove(value)
    return cast(dict[str, Any], _without_descriptions(schema))


def _digest(schema: object) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def test_the_record_model_is_the_one_its_schema_version_names() -> None:
    """A row names the schema version it was written at, so a record model that changes under
    the same version would read as damaged to an earlier image after a rollback. A changed model either takes a new `SCHEMA_VERSION` or, while no
    released image has written the old one, a new digest here."""
    annotation = DescriptionRecord.model_fields["schema_version"].annotation

    assert get_args(annotation) == tuple(range(1, SCHEMA_VERSION + 1))
    assert _RECORD_SCHEMA_DIGESTS.get(SCHEMA_VERSION) == _digest(
        DescriptionRecord.model_json_schema()
    )


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, 6, 7])
def test_each_schema_version_reads_the_shape_its_image_validates(version: int) -> None:
    """A record stamped `version` is one an image of that version reads: this model at
    `version` keeps the shape that version's model had, so a change to the record's models
    that an earlier image would refuse takes a new version."""
    assert _RECORD_SHAPE_DIGESTS[version] == _digest(_record_shape(version))
