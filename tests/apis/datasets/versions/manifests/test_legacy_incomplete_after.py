"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta

from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from tests.apis.datasets._description_doubles import FAMILY_MEMBERS, GROUPBY_OPTIONS, GROUPBY_QUERY
from tests.apis.datasets._legacy_description_doubles import datasets_client, mint_family
from tests.apis.datasets._rendering_store_doubles import _FakeHeadStore
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.versions.manifests.test_incomplete_after import (
    _DAC2A,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FAKE_BUILT_AT,
    dev_provenance_nodes,
    documenting,
)


def _marked(mark: str) -> dict[str, tuple[str, ...]]:
    """The dev graph's DAC2A arcs, marking `mark` partial."""
    return {**dev_provenance_nodes()[_DAC2A], "partialObservationDate": (mark,)}


def _stored_record_of(store: FakeVersionRecordDatasetStore, content_version: str) -> object:
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT incomplete_after FROM datasets.version_record WHERE content_version = %s",
            (content_version,),
        )
    assert row is not None
    return row["incomplete_after"]


def _partial(stat_vars: list[str], mark: str) -> list[dict[str, object]]:
    return [
        {
            "provenance": "OECD_DAC2A",
            "stat_vars": stat_vars,
            "source": "OECD_DAC2A",
            "status": "partial",
            "partial_period": mark,
        }
    ]


def test_a_groupby_served_from_the_head_stores_the_judgement_of_its_base(
    serve_catalogue: Callable[[Catalogue], None],
) -> None:
    """A plain mint opting in to partial periods primes the head, so the groupby read that
    follows collapses the head (`current._record_head_hit_derived`), deriving its record
    from the base version's."""
    serve_catalogue(documenting({"OECD_DAC2A": _marked("1900")}))
    store = FakeVersionRecordDatasetStore()
    client = datasets_client(store, fixture="family")
    base = mint_family(
        client, options={"bundle": False}, window={"kind": "all", "include": ["partial"]}
    )
    spec_id = base["definition"]["spec_id"]

    response = client.get(f"/api/datasets/{spec_id}?{GROUPBY_QUERY}")

    assert response.status_code == 200, response.text
    collapsed = response.json()
    assert collapsed["trace"]["served_from"] == "head"
    recorded = {
        content_version: _stored_record_of(store, content_version)
        for content_version in (base["content_version"], collapsed["content_version"])
    }
    assert recorded[base["content_version"]] == _partial(
        sorted(f"dcid:{member}" for member in FAMILY_MEMBERS), "1900"
    )
    assert recorded[collapsed["content_version"]] == _partial([f"dcid:{spec_id}"], "1900")
    with store.transaction() as tx:
        built = {
            row["content_version"]: row["incomplete_after_built_at"]
            for row in tx.fetch_all(
                "SELECT content_version, incomplete_after_built_at FROM datasets.version_record"
            )
        }
    assert built[collapsed["content_version"]] == built[base["content_version"]] == FAKE_BUILT_AT
    runs = _stored_runs_of(store)
    assert runs[collapsed["content_version"]] == runs[base["content_version"]] != "absent"
    assert collapsed["coverage"]["held_back"] == base["coverage"]["held_back"]


def _stored_runs_of(store: FakeVersionRecordDatasetStore) -> dict[str, object]:
    """Each version's stored `held_back` runs by content version, `"absent"` when its
    `coverage` states none."""
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT content_version, coverage FROM datasets.version_record")
    return {row["content_version"]: row["coverage"].get("held_back", "absent") for row in rows}


def test_a_later_mint_refreshes_the_runs_of_its_collapse_with_its_base_s(
    serve_catalogue: Callable[[Catalogue], None],
) -> None:
    """A collapse and its base stored without runs take the runs the next
    mint of the collapse judges, the collapse a copy of its base's."""
    serve_catalogue(documenting({"OECD_DAC2A": _marked("1900")}))
    store = FakeVersionRecordDatasetStore()
    heads = _FakeHeadStore()
    client = datasets_client(store, fixture="family", head_store=heads)
    window = {"kind": "all", "include": ["partial"]}
    first = mint_family(client, options=GROUPBY_OPTIONS, window=window)
    with store.transaction() as tx:
        for row in tx.fetch_all("SELECT content_version, coverage FROM datasets.version_record"):
            coverage = dict(row["coverage"])
            coverage.pop("held_back")
            tx.execute(
                "UPDATE datasets.version_record SET coverage = %s WHERE content_version = %s",
                (json.dumps(coverage), row["content_version"]),
            )

    heads.age_head(first["definition"]["spec_id"], age=timedelta(days=30))
    again = mint_family(client, options=GROUPBY_OPTIONS, window=window)

    assert again["trace"]["served_from"] == "materialise"
    assert again["content_version"] == first["content_version"]
    runs = _stored_runs_of(store)
    assert len(runs) == 2
    assert all(held == again["coverage"]["held_back"] for held in runs.values())
    assert again["coverage"]["held_back"][0]["start_year"] == 1900
