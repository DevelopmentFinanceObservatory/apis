"""Derived reads: the manifest of a frame the runner stored, with its retention, recipe, roots,
citation and the series every step of its recipe left out, and its rows as files, through the
app factory and live store SQL."""

from __future__ import annotations

import asyncio
import contextvars
import copy
import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pyarrow.parquet as pq
import pytest
import rfc8785
from fastapi.testclient import TestClient
from starlette.types import Message

import dfo_apis.datasets.doors.computed.analysis as analysis_door
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.ledger import HandedBytes, hand_over_held, holding
from dfo_apis.datasets.analysis.derived import (
    DerivedFile,
    DerivedReads,
    read_derived_manifest,
    root_reads,
    roots_citation,
)
from dfo_apis.datasets.analysis.recipes.store import StoredRecipeInvalid
from dfo_apis.datasets.analysis.runner.answers import run_analysis
from dfo_apis.datasets.analysis.runner.requests import AnalysisRequest
from dfo_apis.datasets.doors.computed import analysis_routes
from dfo_apis.datasets.doors.computed.derived import (
    DerivedManifestRoot,
    HeldFileResponse,
    link_cache_control,
)
from dfo_apis.datasets.execution.deps import build_ledger
from dfo_apis.datasets.render import render_and_store as render_render_and_store
from dfo_apis.datasets.render.renditions import (
    frame_file_location,
    frame_file_rendering,
    stored_frame_location,
)
from dfo_apis.datasets.render.retention import WORKING_TIER_RETENTION
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import ManifestFacts, StoredVersion
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_BILATERAL
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import (
    canonical_frame_document,
    read_canonical_frame_table,
)
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._analysis_doubles import (
    AID,
    AID_V1,
    AID_V2,
    POPULATION,
    POPULATION_V1,
    FakeRootSource,
    Stores,
    dataset,
    step,
    strip_rolling_rule,
)
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._deps_doubles import closable_ledgers
from tests.apis.datasets._frame_doubles import (
    FRAME1_PAST_DECODE_CAP,
    link_frame1_only,
    spy_on_requests,
)
from tests.apis.datasets._held_io import HeldTransactionRefused, refuse_held_transactions
from tests.apis.datasets._release_doubles import IndexServingRelease, bound_index
from tests.apis.datasets._render_inputs import SITE
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.data_tools.materialise._ledger import LEDGER, MEMBERS, SOLO, ledger_index


def _aid(provenance: str = "dcid:dc/base/OECD_CRS") -> Any:
    """ODA to three recipients over 2021 and 2022, each recipient a party, read from
    `provenance`."""
    return build_frame(
        role_keys=["financingRecipient", "financingRecipient_party_kind"],
        rows=[
            {
                "stat_var": "dcid:Amount_ODA",
                "financingRecipient": recipient,
                "financingRecipient_party_kind": "party",
                "time_period": year,
                "value": 10.0,
                "unit": "USDollar",
                "provenance": provenance,
            }
            for recipient in ("country/GHA", "country/KEN", "country/NGA")
            for year in ("2021", "2022")
        ],
    )


def _population() -> Any:
    """Population of Kenya in both years and of Nigeria in 2021 alone; none of Ghana."""
    return build_frame(
        role_keys=["observationAbout"],
        rows=[
            {
                "stat_var": "dcid:Count_Person",
                "observationAbout": place,
                "time_period": year,
                "value": 100.0,
                "unit": "Person",
            }
            for place, year in (
                ("country/KEN", "2021"),
                ("country/KEN", "2022"),
                ("country/NGA", "2021"),
            )
        ],
    )


# Aid per person, then its change from 2021 to 2022. The quotient drops Ghana, which has no
# population, and Nigeria's 2022, which its population lacks; the growth then drops Nigeria,
# which lacks its 2022 endpoint.
_CHAIN = step(
    "growth",
    step(
        "quotient_of",
        dataset(AID, AID_V1),
        dataset(POPULATION, POPULATION_V1),
        on={"destination": "place"},
    ),
    window_start="2021",
    window_end="2022",
    entity_by=["financingRecipient"],
    change="absolute",
)


def _roots(stores: Stores, *, aid: Any = None) -> FakeRootSource:
    return FakeRootSource(
        frames={
            (AID, AID_V1): _aid() if aid is None else aid,
            (POPULATION, POPULATION_V1): _population(),
        },
        newest={AID: AID_V1, POPULATION: POPULATION_V1},
        recipes=stores.recipe_store,
    )


def _stored(stores: Stores, *, aid: Any = None, tree: Any = _CHAIN) -> dict[str, Any]:
    result = run_analysis(
        AnalysisRequest.model_validate({"tree": tree}),
        source=_roots(stores, aid=aid),
        stores=stores.analysis(),
    )
    return result.ref()["members"][0]


def _client(stores: Stores, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(analysis_door, "LiveRootSource", lambda **_: _roots(stores))
    monkeypatch.setattr(analysis_routes, "LiveRootSource", lambda **_: _roots(stores))
    return make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=DatasetsBuildSettings.from_env(),
        artifact_store=stores.artifact_store,
        snapshot_reader=stores.snapshot_reader,
        version_writer=stores.version_writer,
        recipe_store=stores.recipe_store,
        version_lister=LiveVersionLister(store=stores.store),
        now=lambda: stores.now,
    )


def _path(member: dict[str, Any], suffix: str = "") -> str:
    return f"/api/datasets/derived/{member['spec']['spec_id']}/{member['content_version']}{suffix}"


def test_the_manifest_lists_what_every_step_of_the_chain_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    member = _stored(stores)

    with _client(stores, monkeypatch) as client:
        response = client.get(_path(member))

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["spec_id"] == member["spec"]["spec_id"]
    assert body["retention"]["pinned"] is False
    assert body["retention"]["held_until"].startswith("2026-11-27")
    assert body["recipe"]["replay_key"] == member["spec"]["recipe"]["replay_key"]
    assert body["roots"] == member["roots"]
    assert body["resolved_periods"] == [] and body["anchor"] is None
    left_out = [
        (
            row["step"]["node"],
            row["step"]["verb"],
            row["side"],
            row["reason"],
            row["coordinates"]["financingRecipient"],
            row["rows"],
        )
        for row in body["left_out"]
    ]
    assert left_out == [
        (0, "growth", "data", "endpoint_missing", "country/NGA", 1),
        (1, "quotient_of", "data", "unmatched_key", "country/GHA", 2),
        (1, "quotient_of", "data", "period_unmatched", "country/NGA", 1),
    ]
    assert body["left_out_complete"] is True


@pytest.mark.parametrize(
    ("stored", "frozen"),
    [(2, None), (1, None), (1, "basis_undetermined")],
    ids=["route-written", "unswept", "accepted"],
)
def test_the_manifest_states_the_stored_recipes_schema_version(
    monkeypatch: pytest.MonkeyPatch, stored: int, frozen: str | None
) -> None:
    """The route writes version 2; a row stated at version 1, as one written before the
    canonical form, is served at 1, as the recipe door serves it. A version 1 row the owner
    accepted as frozen serves its mark (`recipe_store.FROZEN_MARK`), so a reader of the
    manifest's recipe tells it from a row the sweep may still settle; any other row serves
    none."""
    stores = Stores()
    member = _stored(stores)
    pair = (member["spec"]["spec_id"], member["content_version"])
    marked = {} if frozen is None else {"frozen": frozen}
    if stored == 1:
        with stores.store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT recipe FROM datasets.frame_recipe "
                "WHERE subject_id = %s AND content_version = %s",
                pair,
            )
            assert row is not None
            assert row["recipe"]["schema_version"] == 2  # ty: ignore[not-subscriptable]
            tx.execute(
                "UPDATE datasets.frame_recipe SET recipe = %s "
                "WHERE subject_id = %s AND content_version = %s",
                ({**row["recipe"], "schema_version": 1, **marked}, *pair),  # ty: ignore[invalid-argument-type]
            )

    with _client(stores, monkeypatch) as client:
        manifest = client.get(_path(member))

    assert manifest.status_code == 200, manifest.text
    recipe = manifest.json()["recipe"]
    assert (recipe["schema_version"], recipe.get("frozen", "absent")) == (
        stored,
        frozen or "absent",
    )


@pytest.mark.parametrize("anchored", [True, False], ids=["anchored", "anchorless"])
def test_the_manifest_of_a_recipe_whose_rolling_entry_does_not_parse_refuses_where_it_walks_it(
    anchored: bool,
) -> None:
    """The manifest walks a recipe's tree only for the periods its rolling anchor states
    (`resolved_periods`), so it refuses naming the entry there, and serves a recipe stating no
    anchor as it is."""
    stores = Stores()
    tree = step(
        "growth",
        dataset(AID, AID_V1),
        entity_by=["financingRecipient"],
        window_start={"anchor": "latest", "offset": -1},
        window_end={"anchor": "latest", "offset": 0},
    )
    member = _stored(stores, tree=tree)
    pair = {"spec_id": member["spec"]["spec_id"], "content_version": member["content_version"]}
    strip_rolling_rule(stores, **pair)
    if not anchored:
        record = stores.recipe_store.read_recipe(**pair)
        assert record is not None and record.body.get("anchor") is not None
        with stores.store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
                ({**record.body, "anchor": None}, pair["spec_id"]),
            )
    reads = DerivedReads(
        snapshot_reader=stores.snapshot_reader,
        version_writer=stores.version_writer,
        artifact_store=stores.artifact_store,
        recipe_reader=stores.recipe_store,
        # The manifest refuses before it reads move facts, so no stamp is read.
        facts_stamp="",
        now=lambda: stores.now,
        frame1_max_bytes=DatasetsBuildSettings().frame1_decode_max_bytes,
    )

    def read() -> Any:
        return read_derived_manifest(
            **pair, reads=reads, site=SITE, serving_policy=frozenset(), read_facts=False
        )

    if not anchored:
        assert read().recipe is not None
        return
    with pytest.raises(StoredRecipeInvalid) as raised:
        read()

    assert raised.value.at == "tree.op_spec.parameters.rolling.window_start"


def test_the_manifest_of_a_stored_tree_leaving_out_a_literal_latest_fills_serves_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored anchored tree may leave out a window bound its verb declares, which a
    `latest` run fills (`dfo_analysis_engine.spec.op_spec.latest_fills`)."""
    stores = Stores()
    tree = step(
        "growth",
        dataset(AID, AID_V1),
        entity_by=["financingRecipient"],
        window_start={"anchor": "latest", "offset": -1},
        window_end={"anchor": "latest", "offset": 0},
    )
    member = _stored(stores, tree=tree)
    pair = {"spec_id": member["spec"]["spec_id"], "content_version": member["content_version"]}
    record = stores.recipe_store.read_recipe(**pair)
    assert record is not None
    body = copy.deepcopy(dict(record.body))
    del body["tree"]["op_spec"]["parameters"]["window_start"]
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s WHERE subject_id = %s",
            (body, pair["spec_id"]),
        )

    with _client(stores, monkeypatch) as client:
        manifest = client.get(_path(member))

    assert manifest.status_code == 200, manifest.text


def test_a_derived_root_alone_recomputes_its_recipe_under_its_own_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    member = _stored(stores)
    tree = {"spec_id": member["spec"]["spec_id"], "content_version": member["content_version"]}

    with _client(stores, monkeypatch) as client:
        response = client.post("/api/datasets/analysis", json={"tree": tree, "latest": True})

    assert response.status_code == 200, response.text
    again = response.json()["ref"]["members"][0]
    assert again["spec"]["spec_id"] == member["spec"]["spec_id"]
    assert again["content_version"] == member["content_version"]
    assert again["output_digest"] == member["output_digest"]
    assert again["artifact"]["digest"] == member["artifact"]["digest"]


@pytest.mark.parametrize(
    ("query", "media_type"),
    [
        ("format=csv&bundle=false", "text/csv"),
        ("format=parquet&bundle=false&layout=frame", "application/vnd.apache.parquet"),
        ("format=xlsx&bundle=false", None),
        ("", "application/zip"),
    ],
)
def test_the_file_route_writes_the_frame_in_each_format(
    monkeypatch: pytest.MonkeyPatch, query: str, media_type: str | None
) -> None:
    """Each format renders under its reservation reading no record there: the recipe and the
    citation a file names its sources from are read before it (`pricing`, rules 2 and 3)."""
    stores = Stores()
    member = _stored(stores)
    held = refuse_held_transactions(monkeypatch)

    with _client(stores, monkeypatch) as client:
        response = client.get(_path(member, f"/file?{query}"))

    assert held == []
    assert response.status_code == 200, response.text
    if media_type is not None:
        assert response.headers["content-type"].startswith(media_type)
    assert "attachment" in response.headers["content-disposition"]
    if query.startswith("format=csv"):
        rows = list(csv.DictReader(io.StringIO(response.text)))
        assert [row["financingRecipient"] for row in rows] == ["country/KEN"]
    if "parquet" in query:
        table = pq.read_table(io.BytesIO(response.content))
        assert table.column("financingRecipient").to_pylist() == ["country/KEN"]
        # Bare Parquet is the stored frame file, the bytes the ref's digest names.
        digest = "sha256:" + hashlib.sha256(response.content).hexdigest()
        assert digest == member["artifact"]["digest"]
        assert table.column("unit").to_pylist() == _unit_texts(stores, member)
    if not query:
        names = zipfile.ZipFile(io.BytesIO(response.content)).namelist()
        assert "datapackage.json" in names
        assert any(name.startswith("data/") and name.endswith(".csv") for name in names)


def test_a_bundle_of_a_frame_over_a_composite_cites_its_tables_and_names_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A derived frame keeps its root's composite provenance. Its bundle cites the composite's
    component table, as every other bundle does, and names the composite with what it reads
    and the destinations it keeps."""
    stores = Stores()
    # Aid's change from 2021 to 2022, a step on one root, which keeps its provenance.
    growth = step(
        "growth",
        dataset(AID, AID_V1),
        window_start="2021",
        window_end="2022",
        entity_by=["financingRecipient"],
        change="absolute",
    )
    member = _stored(stores, aid=_aid(DAC2A_BILATERAL), tree=growth)
    composite = DECLARED_COMPOSITES[DAC2A_BILATERAL]
    (table,) = {recipe.dataset for recipe in composite.components}

    with _client(stores, monkeypatch) as client:
        response = client.get(_path(member, "/file"))

    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
        files = {name: bundle.read(name).decode() for name in bundle.namelist()}
    descriptor = json.loads(files["datapackage.json"])
    # The roots here carry no stored citation, so the table is named by its ref.
    assert [source["title"] for source in descriptor["sources"]] == [table]
    cut = "counting bilateral flows to countries and regions, without core contributions"
    for text in (files["README.md"], files["SOURCES.md"], descriptor["description"]):
        assert "OECD DAC2a (bilateral flows)" in text
        assert DAC2A_BILATERAL in text
        assert cut in text


@pytest.mark.parametrize("declared", [LEDGER, SOLO], ids=["two-members", "one-member"])
def test_a_bundle_of_a_frame_over_a_declared_dataset_cites_it_once_and_no_member(
    monkeypatch: pytest.MonkeyPatch, declared: str
) -> None:
    """A dataset's rows carry its id, so the derived bundle cites the dataset once, and no
    file of it names a member provenance."""
    stores = Stores()
    growth = step(
        "growth",
        dataset(AID, AID_V1),
        window_start="2021",
        window_end="2022",
        entity_by=["financingRecipient"],
        change="absolute",
    )
    monkeypatch.setattr(analysis_door, "LiveRootSource", lambda **_: _roots(stores))
    monkeypatch.setattr(analysis_routes, "LiveRootSource", lambda **_: _roots(stores))

    with bound_index(ledger_index()):
        member = _stored(stores, aid=_aid(declared), tree=growth)
        client = make_client(
            registry=LiveSpecRegistry(store=FakeDatasetStore()),
            settings=DatasetsBuildSettings.from_env(),
            artifact_store=stores.artifact_store,
            snapshot_reader=stores.snapshot_reader,
            version_writer=stores.version_writer,
            recipe_store=stores.recipe_store,
            version_lister=LiveVersionLister(store=stores.store),
            now=lambda: stores.now,
            release=IndexServingRelease(ledger_index()),
        )
        with client:
            manifest = client.get(_path(member))
            response = client.get(_path(member, "/file"))

    assert response.status_code == 200, response.text
    with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
        files = {name: bundle.read(name).decode() for name in bundle.namelist()}
    descriptor = json.loads(files["datapackage.json"])
    assert [source["title"] for source in descriptor["sources"]] == [declared]
    for text in (manifest.text, *files.values()):
        assert not [m for m in MEMBERS if m in text]


def _locations(stores: Stores, member: dict[str, Any]) -> Any:
    return stores.snapshot_reader.read_artifact_locations(
        member["spec"]["spec_id"], member["content_version"]
    )


def _unit_texts(stores: Stores, member: dict[str, Any]) -> list[str]:
    """The `unit` cells of the member's canonical frame as a flat file writes them: a ref as
    its string, a converted or composed unit as its JCS text."""
    location = stored_frame_location(_locations(stores, member))
    assert location is not None
    raw = stores.artifact_store.get(artifact_digest=location.artifact_digest, tier=Tier.working)
    document = canonical_frame_document(read_canonical_frame_table(raw))
    unit = cast("list[str]", document["columns"]).index("unit")
    rows = cast("list[list[str | dict[str, Any]]]", document["rows"])
    cells = [row[unit] for row in rows]
    assert any(isinstance(cell, dict) for cell in cells)
    return [rfc8785.dumps(cell).decode() if isinstance(cell, dict) else cell for cell in cells]


def _refuse_held_inventory_writes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make an inventory write a store makes for itself refuse while the context holds a ledger
    reservation, and return the refused calls. A render's deferred view writes none: its rows
    go to its batch, which the render writes once its reservation ends."""
    refused: list[str] = []
    for name in ("record", "renew"):
        write = getattr(LiveArtifactInventory, name)

        def refusing(self, *args, _write=write, _name=name, **kwargs):
            if holding():
                refused.append(_name)
                raise AssertionError(f"an inventory {_name} ran under a reservation")
            return _write(self, *args, **kwargs)

        monkeypatch.setattr(LiveArtifactInventory, name, refusing)
    return refused


def _held_lookups(monkeypatch: pytest.MonkeyPatch) -> tuple[list[bool], list[bool]]:
    """Record, at each `render.render_and_store` call and each enrichment lookup, whether the
    context holds a ledger reservation, and return the two lists."""
    renders: list[bool] = []
    lookups: list[bool] = []
    render_and_store = render_render_and_store.render_and_store
    lookup = EnrichmentLookup.lookup

    def recorded_render(*args: Any, **kwargs: Any) -> Any:
        renders.append(holding())
        return render_and_store(*args, **kwargs)

    def recorded_lookup(self: EnrichmentLookup, *args: Any, **kwargs: Any) -> Any:
        lookups.append(holding())
        return lookup(self, *args, **kwargs)

    monkeypatch.setattr(render_render_and_store, "render_and_store", recorded_render)
    monkeypatch.setattr(EnrichmentLookup, "lookup", recorded_lookup)
    return renders, lookups


def test_a_frame_file_whose_bytes_are_gone_renders_again_to_the_ref_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the stored frame file's object deleted, bare Parquet renders again from the
    canonical frame and gives the bytes the ref's digest names. The render runs while its
    reservation holds the frame's bytes and reads no graph name there (`pricing`, rule 3)."""
    stores = Stores()
    member = _stored(stores)
    frame_file = frame_file_location(_locations(stores, member), site=SITE)
    assert frame_file is not None and frame_file.artifact_digest == member["artifact"]["digest"]
    hex_digest = frame_file.artifact_digest.removeprefix("sha256:")
    deleted = 0
    for bucket in stores.gcs.buckets.values():
        for key in [key for key in bucket.objects if hex_digest in str(key)]:
            del bucket.objects[key]
            deleted += 1
    assert deleted == 1
    refused = _refuse_held_inventory_writes(monkeypatch)
    held = refuse_held_transactions(monkeypatch)
    renders, lookups = _held_lookups(monkeypatch)

    with _client(stores, monkeypatch) as client:
        response = client.get(_path(member, "/file?format=parquet&bundle=false&layout=frame"))

    assert refused == [] and held == []
    assert renders == [True]
    assert True not in lookups
    assert response.status_code == 200, response.text
    assert "sha256:" + hashlib.sha256(response.content).hexdigest() == member["artifact"]["digest"]


async def _on_the_loop(open_: Callable[[], None]) -> None:
    open_()


async def _in_the_send(open_: Callable[[], None], handed: HandedBytes) -> None:
    """Send a one-row file under `handed`, opening a transaction as each message leaves. The
    response gives `handed` back as it ends."""
    file = DerivedFile(data=b"a\n1\n", media_type="text/csv", file_name="f.csv", rows=1, columns=1)
    response = HeldFileResponse(
        file, release=handed, headers={}, accept_encoding="", stall_seconds=5.0
    )

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(_message: Message) -> None:
        open_()

    await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)


@pytest.mark.parametrize(
    ("opened_in", "refused"),
    [
        pytest.param(lambda open_, _handed: open_(), True, id="handing-context"),
        # The send runs on the event loop, in a context of its own.
        pytest.param(
            lambda open_, handed: contextvars.Context().run(
                asyncio.run, _in_the_send(open_, handed)
            ),
            True,
            id="the-send",
        ),
        # Another request's work, on a worker thread in a context of its own, holds none.
        pytest.param(
            lambda open_, _handed: contextvars.Context().run(open_), False, id="another-request"
        ),
        # Async work on another event loop, which sends none of them, holds none either.
        pytest.param(
            lambda open_, _handed: contextvars.Context().run(asyncio.run, _on_the_loop(open_)),
            False,
            id="another-loop",
        ),
    ],
)
def test_no_transaction_runs_while_handed_bytes_are_held(
    refused_held_transactions: list[str],
    opened_in: Callable[[Callable[[], None], HandedBytes], None],
    refused: bool,
) -> None:
    """The guard every test runs under (`_held_io`) refuses a transaction opened while bytes a
    reservation handed over to a send are held past the slot's end, in the context that handed
    them over or in the send of them (`doors.derived._HeldFileResponse`), and admits one once
    they are given back: the code holding them writes no record (`pricing`, rule 7). Another
    request's work and async work on another event loop hold none of them, and open one."""
    settings = DatasetsBuildSettings.from_env()
    ledger = build_ledger(settings)
    store = FakeVersionRecordDatasetStore()

    class Body:
        pass

    body = Body()
    try:
        with bounded_materialise_slot(
            ledger, charge=pricing.build(settings.materialise_build_charge_bytes), wait_seconds=0
        ):
            handed = hand_over_held(body, keep=1)

        def open_transaction() -> None:
            with store.transaction():
                pass

        if refused:
            with pytest.raises(HeldTransactionRefused):
                opened_in(open_transaction, handed)
        else:
            opened_in(open_transaction, handed)
        handed()
        opened_in(open_transaction, handed)
    finally:
        store.close()
    assert len(refused_held_transactions) == int(refused)
    refused_held_transactions.clear()


def test_a_frame_stored_without_its_file_links_the_file_its_first_read_stores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame published before frames stored their file links none. The first bare Parquet
    read renders and stores it, and links it under the version, so later reads serve it."""
    stores = Stores()
    member = _stored(stores)
    digest = member["artifact"]["digest"]
    with stores.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.version_artifact WHERE artifact_digest = %s", (digest,))
    assert frame_file_location(_locations(stores, member), site=SITE) is None
    refused = _refuse_held_inventory_writes(monkeypatch)

    with _client(stores, monkeypatch) as client:
        response = client.get(_path(member, "/file?format=parquet&bundle=false&layout=frame"))

    assert refused == []
    assert response.status_code == 200, response.text
    assert "sha256:" + hashlib.sha256(response.content).hexdigest() == digest
    linked = frame_file_location(_locations(stores, member), site=SITE)
    assert linked is not None and linked.artifact_digest == digest


def test_a_frame1_file_past_the_decode_bound_refuses_with_every_permit_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A derived frame stored as a frame1 document recorded one byte past
    `frame1_decode_max_bytes` is past the bound of a read that decodes it. Its record decides
    that, so the file route refuses `over_ceiling` (`bytes`) with every materialise permit
    held, where a wait for one would refuse a retryable 503, and never requests the document."""
    permits = closable_ledgers(monkeypatch)
    stores = Stores()
    member = _stored(stores)
    digest = link_frame1_only(
        stores.store,
        stores.artifact_store,
        subject_id=member["spec"]["spec_id"],
        content_version=member["content_version"],
    )
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_inventory SET size_bytes = %s WHERE artifact_digest = %s",
            (FRAME1_PAST_DECODE_CAP, digest),
        )
    requested = spy_on_requests(monkeypatch, stores.artifact_store, digest=digest)

    with _client(stores, monkeypatch) as client:
        for held in permits:
            held.closed = True
        response = client.get(_path(member, "/file?format=csv&bundle=false"))

    assert response.status_code == 422, response.text
    assert (response.json()["code"], response.json()["ceiling_kind"]) == ("over_ceiling", "bytes")
    assert requested == []


def _frame_file_link(stores: Stores, member: dict[str, Any]) -> dict[str, Any]:
    """The link row of the frame file of the pair `member` names."""
    with stores.store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT * FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            (member["spec"]["spec_id"], member["content_version"]),
        )
    (row,) = [
        row
        for row in rows
        if cast("dict[str, Any]", row["rendering"]) == frame_file_rendering(SITE)
    ]
    return dict(row)


def test_the_manifest_reads_its_facts_from_the_frame_files_link_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The manifest states the record the run wrote on the frame file's link, read in the
    servable listing of the pair it reads anyway: it reads no stored answer, no stored file,
    and no version but the pair's and those its roots' citations read."""
    stores = Stores()
    result = run_analysis(
        AnalysisRequest.model_validate({"tree": _CHAIN}),
        source=_roots(stores),
        stores=stores.analysis(),
    )
    member = result.ref()["members"][0]

    def no_answer(**_: object) -> None:
        raise AssertionError("the derived manifest read a stored answer")

    monkeypatch.setattr(stores.recipe_store, "read_answer", no_answer)

    def no_frame_read(**_: object) -> bytes:
        raise AssertionError("the derived manifest read a stored file")

    monkeypatch.setattr(stores.artifact_store, "get", no_frame_read)
    subjects: list[str] = []
    for name in ("read_version", "read_version_state", "read_artifact_locations"):
        read = getattr(stores.snapshot_reader, name)

        def recording(subject_id: str, *args: Any, _read: Any = read, **kwargs: Any) -> Any:
            subjects.append(subject_id)
            return _read(subject_id, *args, **kwargs)

        monkeypatch.setattr(stores.snapshot_reader, name, recording)

    with _client(stores, monkeypatch) as client:
        response = client.get(_path(member))

    assert response.status_code == 200, response.text
    assert response.json()["move_facts"] == result.body()["summary"]["move_facts"]
    assert set(subjects) <= {member["spec"]["spec_id"], AID, POPULATION}


def test_a_frame_file_with_no_record_states_null_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame file with no record, as a client's publish links it, states null facts."""
    stores = Stores()
    member = _stored(stores)
    row = _frame_file_link(stores, member)
    with stores.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.move_facts "
            "WHERE subject_id = %s AND content_version = %s AND artifact_digest = %s",
            (row["subject_id"], row["content_version"], row["artifact_digest"]),
        )

    with _client(stores, monkeypatch) as client:
        response = client.get(_path(member))

    assert response.status_code == 200, response.text
    assert response.json()["move_facts"] is None


def test_an_unknown_frame_refuses_snapshot_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    stores = Stores()
    with _client(stores, monkeypatch) as client:
        manifest = client.get(f"/api/datasets/derived/ops_{'a' * 32}/ocv_{'b' * 32}")
        file = client.get(f"/api/datasets/derived/ops_{'a' * 32}/ocv_{'b' * 32}/file")

    assert manifest.status_code == 404
    assert manifest.json()["code"] == "snapshot_not_found"
    assert file.status_code == 404
    assert file.json()["code"] == "snapshot_not_found"


def _version(
    subject_id: str,
    content_version: str,
    *,
    citation: dict[str, Any],
    trace: dict[str, Any] | None = None,
) -> StoredVersion:
    return StoredVersion(
        subject_id=subject_id,
        subject_kind="spec",
        content_version=content_version,
        schema_version=1,
        facts=ManifestFacts(
            prepared_at=datetime(2026, 1, 1, tzinfo=UTC),
            definition={},
            coverage={},
            citation=citation,
            trace=trace or {},
            warnings=(),
        ),
    )


class _Versions:
    """Root versions holding one citation each, and the traces `traces` names."""

    def __init__(
        self,
        citations: dict[tuple[str, str], dict[str, Any]],
        traces: dict[tuple[str, str], dict[str, Any]] | None = None,
    ) -> None:
        self.citations = citations
        self.traces = traces or {}

    def read_version(self, subject_id: str, content_version: str) -> StoredVersion | None:
        citation = self.citations.get((subject_id, content_version))
        if citation is None:
            return None
        return _version(
            subject_id,
            content_version,
            citation=citation,
            trace=self.traces.get((subject_id, content_version)),
        )


_CUT_ENTRIES = [
    {
        "role": "financingRecipient",
        "provenance": "dcid:dc/base/OECD_CRS",
        "entities": ["dcid:DACCountriesTotal"],
    },
    {
        "role": "financingRecipient",
        "provenance": None,
        "entities": ["dcid:GroupOfSeven"],
        "kept_in": [
            {
                "series": {
                    "financingProvider": "dcid:DACCountriesTotal",
                    "measurementMethod": None,
                    "stat_var": "dcid:SV",
                    "unit": {"currency": "USD", "prices": "current"},
                },
                "time_periods": ["1968"],
            }
        ],
    },
]


def test_each_root_carries_the_party_totals_its_own_version_left_out() -> None:
    citation = {"text": "OECD.", "sources": []}
    reader = _Versions(
        {(AID, AID_V1): citation, (AID, AID_V2): citation, (POPULATION, POPULATION_V1): citation},
        traces={(AID, AID_V2): {"party_totals_left_out": _CUT_ENTRIES, "other": 1}},
    )
    roots = [
        {"spec_id": AID, "content_version": AID_V1, "rendering": {"format": "csv"}},
        {
            "spec_id": AID,
            "content_version": AID_V2,
            "rendering": {"format": "csv", "without_party_totals": True},
        },
        {"spec_id": POPULATION, "content_version": POPULATION_V1, "rendering": {}},
        {"spec_id": "spec_" + "f" * 32, "content_version": "cv_" + "f" * 32, "rendering": {}},
    ]

    served, _ = root_reads(reader, roots)  # ty: ignore[invalid-argument-type] -- a reader double

    wire = [DerivedManifestRoot.model_validate(root).model_dump(mode="json") for root in served]
    assert [root.get("party_totals_left_out") for root in wire] == [
        None,
        _CUT_ENTRIES,
        None,
        None,
    ]
    assert [set(root) for root in wire] == [
        {"spec_id", "content_version", "rendering"},
        {"spec_id", "content_version", "rendering", "party_totals_left_out"},
        {"spec_id", "content_version", "rendering"},
        {"spec_id", "content_version", "rendering"},
    ]


class _CutAidReader:
    """The stores' snapshot reader, with the aid root's version a cut whose trace lists
    `_CUT_ENTRIES`."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def read_version(self, subject_id: str, content_version: str) -> StoredVersion | None:
        if (subject_id, content_version) == (AID, AID_V1):
            return _version(
                AID,
                AID_V1,
                citation={"text": "OECD.", "sources": []},
                trace={"party_totals_left_out": _CUT_ENTRIES},
            )
        return self._inner.read_version(subject_id, content_version)


def test_the_derived_manifest_alone_names_the_totals_a_root_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    monkeypatch.setattr(analysis_door, "LiveRootSource", lambda **_: _roots(stores))
    monkeypatch.setattr(analysis_routes, "LiveRootSource", lambda **_: _roots(stores))
    client = make_client(
        registry=LiveSpecRegistry(store=FakeDatasetStore()),
        settings=DatasetsBuildSettings.from_env(),
        artifact_store=stores.artifact_store,
        snapshot_reader=_CutAidReader(stores.snapshot_reader),
        version_writer=stores.version_writer,
        recipe_store=stores.recipe_store,
        version_lister=LiveVersionLister(store=stores.store),
        now=lambda: stores.now,
    )

    with client:
        answer = client.post("/api/datasets/analysis", json={"tree": _CHAIN})
        member = answer.json()["ref"]["members"][0]
        manifest = client.get(_path(member))

    assert answer.status_code == 200, answer.text
    assert [set(root) for root in member["roots"]] == [
        {"spec_id", "content_version", "rendering"},
        {"spec_id", "content_version", "rendering"},
    ]
    assert manifest.status_code == 200, manifest.text
    roots = manifest.json()["roots"]
    assert [(root["spec_id"], root.get("party_totals_left_out")) for root in roots] == [
        (AID, _CUT_ENTRIES),
        (POPULATION, None),
    ]
    assert [{**root, "party_totals_left_out": None} for root in roots] == [
        {**root, "party_totals_left_out": None} for root in member["roots"]
    ]


def test_the_citation_names_each_roots_sources_once() -> None:
    crs = {"ref": "dcid:dc/base/OECD_CRS", "label": "OECD CRS"}
    wdi = {"ref": "dcid:dc/base/WorldBank_WDI", "label": "World Bank WDI"}
    reader = _Versions(
        {
            (AID, AID_V1): {"text": "OECD.", "sources": [crs]},
            (POPULATION, POPULATION_V1): {"text": "World Bank.", "sources": [wdi, crs]},
        }
    )
    roots = [
        {"spec_id": AID, "content_version": AID_V1},
        {"spec_id": POPULATION, "content_version": POPULATION_V1},
        {"spec_id": "spec_" + "f" * 32, "content_version": "cv_" + "f" * 32},
    ]

    citation = roots_citation(reader, roots)  # ty: ignore[invalid-argument-type] -- a reader double

    assert citation.text == "OECD.\n\nWorld Bank."
    assert [source.ref for source in citation.sources] == [crs["ref"], wdi["ref"]]
    assert json.loads(citation.model_dump_json())["sources"][1]["label"] == "World Bank WDI"


def _link(member: dict[str, Any]) -> str:
    return _path(member, f"/files/{member['artifact']['digest']}")


@pytest.fixture
def _signing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sign as a URL the object name, with no V4 date, so the redirect's life is the shortest a
    reused signature leaves."""
    monkeypatch.setattr(
        "dfo_apis.stores.artifacts.store.sign_get_url",
        lambda **kwargs: f"https://storage.googleapis.com/b/{kwargs['object_name']}",
    )


def _pin(stores: Stores, member: dict[str, Any]) -> None:
    """Move every object of the member's version to the pinned tier."""
    digests = [location.artifact_digest for location in _locations(stores, member)]
    with stores.store.transaction() as tx:
        for digest in digests:
            tx.execute(
                "UPDATE datasets.artifact_location SET tier = %s, bucket = %s "
                "WHERE artifact_digest = %s",
                ("pinned", "pinned-bucket", digest),
            )


def _held_for(stores: Stores, member: dict[str, Any], seconds: int) -> None:
    """Store the member's objects so that the working-tier hold ends `seconds` from now."""
    stored_at = stores.now - WORKING_TIER_RETENTION + timedelta(seconds=seconds)
    digests = [location.artifact_digest for location in _locations(stores, member)]
    with stores.store.transaction() as tx:
        for digest in digests:
            tx.execute(
                "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
                (stored_at.isoformat(), digest),
            )


@pytest.mark.parametrize(
    ("hold", "tier", "cache_control"),
    [
        # The signed URL lives at least 240 s (its 5 minutes less the 1-minute reuse window),
        # and a cached redirect keeps 60 s of it.
        pytest.param(None, "working", "public, max-age=180", id="working-held-long"),
        pytest.param(100, "working", "public, max-age=100", id="working-held-100s"),
        pytest.param(30, "working", "no-store", id="working-held-30s"),
        pytest.param("pinned", "pinned", "public, max-age=180", id="pinned"),
    ],
)
@pytest.mark.usefixtures("_signing")
def test_the_digest_link_redirects_cacheably_within_the_url_life_and_the_hold(
    monkeypatch: pytest.MonkeyPatch, hold: int | str | None, tier: str, cache_control: str
) -> None:
    stores = Stores()
    member = _stored(stores)
    if hold == "pinned":
        _pin(stores, member)
    elif isinstance(hold, int):
        _held_for(stores, member, hold)

    with _client(stores, monkeypatch) as client:
        response = client.get(_link(member), follow_redirects=False)

    assert response.status_code == 302, response.text
    assert response.headers["cache-control"] == cache_control
    assert response.headers["x-dfo-artifact-tier"] == tier
    assert member["artifact"]["digest"].removeprefix("sha256:") in response.headers["location"]


def test_the_digest_link_reads_the_v4_expiry_of_the_signed_url() -> None:
    now = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
    url = (
        "https://storage.googleapis.com/b/o?X-Goog-Algorithm=GOOG4-RSA-SHA256"
        "&X-Goog-Date=20261122T115900Z&X-Goog-Expires=300&X-Goog-Signature=f"
    )

    assert link_cache_control(url, now=now, held_until=None) == "public, max-age=180"
    assert link_cache_control(url, now=now + timedelta(seconds=150), held_until=None) == (
        "no-store"
    )


def test_the_digest_link_refuses_as_the_dataset_link_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stores = Stores()
    member = _stored(stores)
    unknown = _path(member, "/files/sha256:" + "f" * 64)
    absent = f"/api/datasets/derived/ops_{'a' * 32}/ocv_{'b' * 32}/files/sha256:{'f' * 64}"
    with _client(stores, monkeypatch) as client:
        not_linked = client.get(unknown, follow_redirects=False)
        not_found = client.get(absent, follow_redirects=False)

    assert (not_linked.status_code, not_linked.json()["code"]) == (404, "artifact_not_found")
    assert (not_found.status_code, not_found.json()["code"]) == (404, "snapshot_not_found")
    assert not_linked.headers["cache-control"] == "no-store"


@pytest.mark.usefixtures("_signing")
def test_the_digest_link_renews_a_file_past_retention_whose_bytes_are_gone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The frame file is past working retention and its object is deleted: the link renders
    it again from the stored frame, the same digest, and redirects to it."""
    stores = Stores()
    member = _stored(stores)
    digest = member["artifact"]["digest"]
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest = %s",
            ((stores.now - timedelta(days=60)).isoformat(), digest),
        )
    hex_digest = digest.removeprefix("sha256:")
    for bucket in stores.gcs.buckets.values():
        for key in [key for key in bucket.objects if hex_digest in str(key)]:
            del bucket.objects[key]
    refused = _refuse_held_inventory_writes(monkeypatch)
    held = refuse_held_transactions(monkeypatch)

    with _client(stores, monkeypatch) as client:
        response = client.get(_link(member), follow_redirects=False)

    assert refused == [] and held == []
    assert response.status_code == 302, response.text
    assert hex_digest in response.headers["location"]
