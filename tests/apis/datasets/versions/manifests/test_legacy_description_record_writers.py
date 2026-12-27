"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

import pytest

from dfo_apis.datasets.admission.ledger import Reservation, held_reservation
from dfo_apis.datasets.versions.manifests import version_descriptions
from dfo_apis.datasets.versions.manifests.version_descriptions import (
    MintDescriber,
)
from dfo_data_tools.description.records.facts import SCHEMA_VERSION, ComposedVariable
from tests.apis.datasets._description_doubles import (
    FAMILY_AXIS,
    FAMILY_MEMBERS,
    GROUPBY_OPTIONS,
    GROUPBY_QUERY,
    OCV,
    OPS_ID,
    forget_record,
    publish,
    publish_body,
    read_record,
    version_rows,
)
from tests.apis.datasets._legacy_description_doubles import (
    datasets_client,
    definition_mint,
    mint_definition,
    mint_family,
)
from tests.apis.datasets._version_record_store import (
    FakeVersionRecordDatasetStore,
)
from tests.apis.datasets.versions.manifests.test_description_record_writers import (
    _assert_a_record_builder_defect_stores_and_serves_the_version_without_a_record,
    _assert_a_rewrite_leaves_a_record_of_a_later_schema_as_it_stands,
    _assert_a_rewrite_replaces_a_stored_record_that_no_longer_validates,
    _assert_store_unavailable,
    _RecordInsertFailingStore,
)


def test_a_spec_mint_writes_its_record_with_basis_mint() -> None:
    store = FakeVersionRecordDatasetStore()
    manifest = mint_definition(datasets_client(store))
    spec_id, content_version = manifest["definition"]["spec_id"], manifest["content_version"]

    record = read_record(store, subject_id=spec_id, content_version=content_version)

    assert record is not None
    assert (record.id, record.content_version, record.schema_version, record.basis) == (
        spec_id,
        content_version,
        SCHEMA_VERSION,
        "mint",
    )
    assert record.computed is None
    assert record.variables is not None
    assert (record.variables.admitted_at_mint, record.variables.with_data) == (1, 1)
    assert record.series.series == manifest["series_count"]
    assert record.evidence.prepared.isoformat() == manifest["prepared_at"][:10]
    assert [source.ref for source in record.evidence.sources] == [
        source["ref"] for source in manifest["citation"]["sources"]
    ]
    assert record.late_fields == []


def _summed_steps(record) -> list:
    return [step for step in record.steps if step.model_dump(mode="json").get("summed")]


def _assert_derived_from_raw(collapsed, raw) -> None:
    """A collapsed version's record keeps its raw version's population, evidence and steps, and
    adds one step naming the two members it summed. The groupby by recipient sums the test
    axis away; the definition binds it to the set of both members, so the collapse is the
    set's total and keeps the axis narrowed to the set, varying over no value."""
    assert collapsed.basis == "mint"
    assert raw.variables is not None
    (axis,) = raw.variables.dimensions or ()
    assert axis.property == FAMILY_AXIS
    assert axis.within_set == ["TestAxisA", "TestAxisB"]
    assert collapsed.variables == raw.variables.model_copy(
        update={
            "dimensions": [
                axis.model_copy(update={"values": [], "undeclared_variables": 0, "partial": False})
            ]
        }
    )
    assert collapsed.evidence.prepared == raw.evidence.prepared
    assert collapsed.evidence.sources == raw.evidence.sources
    assert raw.steps is not None
    assert collapsed.steps is not None
    assert collapsed.steps[: len(raw.steps)] == raw.steps
    assert len(collapsed.steps) == len(raw.steps) + 1
    (summed,) = _summed_steps(collapsed)
    assert summed.summed.count == 2
    assert sorted(ref.ref for ref in summed.summed.variables) == sorted(FAMILY_MEMBERS)
    assert _summed_steps(raw) == []


def test_a_collapse_at_mint_writes_a_record_derived_from_its_raw_versions_record() -> None:
    store = FakeVersionRecordDatasetStore()
    client = datasets_client(store, fixture="family")

    collapsed = mint_family(client, options=GROUPBY_OPTIONS)
    spec_id = collapsed["definition"]["spec_id"]
    (raw_version,) = version_rows(store, spec_id) - {collapsed["content_version"]}

    raw = read_record(store, subject_id=spec_id, content_version=raw_version)
    derived = read_record(store, subject_id=spec_id, content_version=collapsed["content_version"])

    assert raw is not None
    assert derived is not None
    _assert_derived_from_raw(derived, raw)


def test_a_collapsed_head_writes_a_record_derived_from_its_base_versions_record() -> None:
    """A plain mint primes the subject head, so the groupby read that follows collapses the
    head through `record_collapsed_head_version`, which creates the collapsed version's row."""
    store = FakeVersionRecordDatasetStore()
    client = datasets_client(store, fixture="family")
    raw_manifest = mint_family(client, options={"bundle": False})
    spec_id = raw_manifest["definition"]["spec_id"]

    response = client.get(f"/api/datasets/{spec_id}?{GROUPBY_QUERY}")
    assert response.status_code == 200, response.text
    served = response.json()
    assert served["trace"]["served_from"] == "head"

    raw = read_record(store, subject_id=spec_id, content_version=raw_manifest["content_version"])
    derived = read_record(store, subject_id=spec_id, content_version=served["content_version"])

    assert raw is not None
    assert derived is not None
    _assert_derived_from_raw(derived, raw)


def _watch_label_reads(monkeypatch: pytest.MonkeyPatch) -> list[Reservation | None]:
    """For each description label read from here on, the reservation the context holds."""
    reads: list[Reservation | None] = []
    read_labels = version_descriptions.read_labels

    def reading(*args, **kwargs):
        reads.append(held_reservation())
        return read_labels(*args, **kwargs)

    monkeypatch.setattr(version_descriptions, "read_labels", reading)
    return reads


@pytest.mark.parametrize("served", ["mint", "head"])
def test_a_collapse_label_read_holds_no_reservation(
    monkeypatch: pytest.MonkeyPatch, served: str
) -> None:
    """A mint's and a head render's description label reads wait on the graph after every file
    is stored, so each runs once its reservation has ended, and both records are stored with
    the labels read. A mint reads the raw version's labels, then the collapse's once the
    rendering that collapses it has ended."""
    store = FakeVersionRecordDatasetStore()
    client = datasets_client(store, fixture="family")
    if served == "mint":
        reads = _watch_label_reads(monkeypatch)
        manifest = mint_family(client, options=GROUPBY_OPTIONS)
    else:
        raw = mint_family(client, options={"bundle": False})
        reads = _watch_label_reads(monkeypatch)
        response = client.get(f"/api/datasets/{raw['definition']['spec_id']}?{GROUPBY_QUERY}")
        assert response.status_code == 200, response.text
        manifest = response.json()
        assert manifest["trace"]["served_from"] == "head"

    assert reads == ([None, None] if served == "mint" else [None])
    spec_id = manifest["definition"]["spec_id"]
    assert read_record(store, subject_id=spec_id, content_version=manifest["content_version"])


def test_a_collapsed_head_whose_base_holds_no_record_is_logged_without_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A base the previous image minted holds no record until the backfill runs, so its
    collapsed head gets none, and a warning names both content versions."""
    store = FakeVersionRecordDatasetStore()
    client = datasets_client(store, fixture="family")
    raw_manifest = mint_family(client, options={"bundle": False})
    spec_id, base_version = raw_manifest["definition"]["spec_id"], raw_manifest["content_version"]
    forget_record(store, subject_id=spec_id, content_version=base_version)

    with caplog.at_level(logging.WARNING, logger=version_descriptions.__name__):
        response = client.get(f"/api/datasets/{spec_id}?{GROUPBY_QUERY}")

    assert response.status_code == 200, response.text
    content_version = response.json()["content_version"]
    assert read_record(store, subject_id=spec_id, content_version=content_version) is None
    (warning,) = [r for r in caplog.records if r.name == version_descriptions.__name__]
    assert warning.levelno == logging.WARNING
    assert f"content_version={content_version}" in warning.getMessage()
    assert f"base_content_version={base_version}" in warning.getMessage()


def test_a_failed_record_insert_rolls_back_the_minted_version_row() -> None:
    store = _RecordInsertFailingStore()

    response = definition_mint(datasets_client(store))

    _assert_store_unavailable(response)
    with store.transaction() as tx:
        assert tx.fetch_all("SELECT subject_id FROM datasets.version_record") == []


def test_a_republish_describes_the_composed_variables_its_stored_lineage_holds() -> None:
    """A version whose stored lineage holds composed variables, as one published while the
    door stored them does, gets them in the record a republish writes for it, though the
    publish posts none."""
    store = FakeVersionRecordDatasetStore()
    client = datasets_client(store)
    assert publish(client, publish_body()).status_code == 200
    forget_record(store, subject_id=OPS_ID, content_version=OCV)
    composed = {
        "stat_var": "dcid:Exemplar",
        "relation": "quotient",
        "first": ["dcid:Amount_GDP"],
        "second": ["dcid:Count_Person"],
    }
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_record SET composed_stat_vars = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (json.dumps([composed]), OPS_ID, OCV),
        )

    response = publish(client, publish_body())

    assert response.status_code == 200, response.text
    record = read_record(store, subject_id=OPS_ID, content_version=OCV)
    assert record is not None
    assert record.computed is not None
    assert record.computed.composed == [
        ComposedVariable(
            variable="Exemplar", relation="quotient", first=["Amount_GDP"], second=["Count_Person"]
        )
    ]


def _mint(store: FakeVersionRecordDatasetStore) -> tuple[str, str]:
    manifest = mint_definition(datasets_client(store))
    return manifest["definition"]["spec_id"], manifest["content_version"]


@pytest.mark.parametrize(
    ("broken", "write"),
    [
        pytest.param((version_descriptions, "mint_record"), _mint, id="mint-before-the-write"),
        pytest.param((MintDescriber, "describe"), _mint, id="mint-in-the-write"),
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


@pytest.mark.parametrize(
    ("write", "basis"),
    [
        pytest.param(_mint, "mint", id="re-mint"),
    ],
)
def test_a_rewrite_replaces_a_stored_record_that_no_longer_validates(
    write: Callable[[object], tuple[str, str]], basis: str, caplog: pytest.LogCaptureFixture
) -> None:
    _assert_a_rewrite_replaces_a_stored_record_that_no_longer_validates(write, basis, caplog)


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(_mint, id="re-mint"),
    ],
)
def test_a_rewrite_leaves_a_record_of_a_later_schema_as_it_stands(
    write: Callable[[object], tuple[str, str]],
) -> None:
    _assert_a_rewrite_leaves_a_record_of_a_later_schema_as_it_stands(write)
