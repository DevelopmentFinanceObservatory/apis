"""A mint holds a ledger reservation only while it builds or renders, and waits on the graph
holding nothing else.

`serve.serve_definition` builds under the build charge (`serve.build_version`), then describes
and records the version holding nothing, and the rendering a call asks for renders from the
stored frame under a reservation of its own (`current.head_rendering`). These tests read the
ledger at every graph read and every inventory write across the mints that take each path, and
check what a build hands on once its slot exits.
"""

from __future__ import annotations

import ast
import collections.abc
import contextvars
import dataclasses
import gc
import types
import typing
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame
from pydantic import BaseModel

from artifact_store import LiveArtifactInventory, StoredArtifact, Tier
from artifact_store.inventory import InventoryBatch
from dataset_store.snapshot import LiveSnapshotReader
from datasets_api import current, render, serve
from datasets_api.config import DatasetsBuildSettings
from datasets_api.description_record import PublishedFrameFacts
from datasets_api.doors import publish as publish_door
from datasets_api.ledger import holding
from datasets_api.version_store import LiveHeadStore, LiveVersionRecordWriter
from materialise.enrichment import EnrichmentLookup
from materialise.frame_build import ParquetFrameChunks
from materialise.pipeline import ConcatenatedFrameChunks, MaterialisationResult

from . import _analysis_doubles as analysis_doubles
from . import test_serve_groupby_collapse as groupby_fixture
from ._app_factories import RunningClient
from ._deps_doubles import settings_with
from ._description_doubles import (
    OCV,
    OPS_ID,
    datasets_client,
    publish,
    publish_body,
    store_as_frame1_era,
)
from ._graph_doubles import FakeMintGraphReader
from ._held_io import refuse_held_transactions
from ._version_record_store import FakeVersionRecordDatasetStore
from .test_analysis_door import _client as analysis_door_client
from .test_definition_door import _client as definition_door_client
from .test_description_record_writers import _summing_steps
from .test_remint_returns_persisted_version import (
    _FACET,
    _RECIPIENT,
    _arcs,
    _bundled,
    _client,
    _mint_body,
    _RaceObservingWriter,
)
from .test_snapshot_lifecycle import _deferred_batch, _InventoryRecordingArtifactStore

_SERVE = Path(serve.__file__)

# Every `FakeMintGraphReader` method that reads the graph. Materialisation's probes and fetch
# planning, the describe stage's citation and origin reads, and every label read go through one
# of them, an enrichment lookup's included.
_GRAPH_READS = (
    "node_label",
    "node_labels_batch",
    "variable_facets_batch",
    "observation_facets_batch_many",
    "child_places_batch",
    "entities_with_data_by_variable",
    "default_facet_policy",
    "node_arc_values",
    "node_subjects",
    "node_arcs_many",
    "node_arc_targets_many",
    "node_names_many",
)

# The holder a read runs inside, set by the wrapped holders below.
_INSIDE: contextvars.ContextVar[str | None] = contextvars.ContextVar("inside", default=None)

# The holders a graph read may run inside while a reservation is held (`pricing`, rule 3):
# materialisation's own reads and the enrichment label reads of a render.
_HELD_READERS = {"materialise", "render"}


@dataclasses.dataclass(frozen=True)
class _Read:
    method: str
    held: bool
    inside: str | None


class _RecordingGraph(FakeMintGraphReader):
    """A `FakeMintGraphReader` that records, at each read, whether the context holds a ledger
    reservation (`ledger.holding`) and which holder the read runs inside."""

    def __init__(self, reads: list[_Read], **kwargs) -> None:
        super().__init__(**kwargs)
        self.reads = reads


def _recorded(name: str) -> Callable[..., object]:
    read = getattr(FakeMintGraphReader, name)

    def recorded(self: _RecordingGraph, *args, **kwargs):
        self.reads.append(_Read(name, holding(), _INSIDE.get()))
        return read(self, *args, **kwargs)

    return recorded


for _name in _GRAPH_READS:
    setattr(_RecordingGraph, _name, _recorded(_name))


def _inside(monkeypatch: pytest.MonkeyPatch, module: object, name: str, holder: str) -> None:
    """Run `module.name` with `holder` as the holder its graph reads run inside."""
    call = getattr(module, name)

    def wrapped(*args, **kwargs):
        token = _INSIDE.set(holder)
        try:
            return call(*args, **kwargs)
        finally:
            _INSIDE.reset(token)

    monkeypatch.setattr(module, name, wrapped)


def _record_lookups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record every `EnrichmentLookup.lookup` over a `_RecordingGraph` as a read, cache hits
    included."""
    lookup = EnrichmentLookup.lookup

    def recorded(self: EnrichmentLookup, *args, **kwargs):
        graph = self._graph
        if isinstance(graph, _RecordingGraph):
            graph.reads.append(_Read("lookup", holding(), _INSIDE.get()))
        return lookup(self, *args, **kwargs)

    monkeypatch.setattr(EnrichmentLookup, "lookup", recorded)


class _HeldWriteRefused(AssertionError):
    """A store write recorded its inventory row while the context held a reservation."""


class _DeferringStore(_InventoryRecordingArtifactStore):
    """An `_InventoryRecordingArtifactStore` that refuses a write recording its inventory row
    while the context holds a ledger reservation (`ledger.holding`), and counts the writes a
    `deferred` view makes under one, which add their rows to the view's batch.
    """

    def __init__(self, *, inventory: LiveArtifactInventory) -> None:
        super().__init__(inventory=inventory)
        self.refused: list[str] = []
        self.deferred_while_held = 0

    def _record(self, stored: StoredArtifact) -> StoredArtifact:
        if holding():
            if _deferred_batch.get() is None:
                self.refused.append(stored.digest)
                raise _HeldWriteRefused(stored.digest)
            self.deferred_while_held += 1
        return super()._record(stored)


def _graph(reads: list[_Read], stat_vars: list[str], arcs) -> _RecordingGraph:
    return _RecordingGraph(
        reads,
        arcs=arcs,
        facets={(stat_var.removeprefix("dcid:"), _RECIPIENT): [_FACET] for stat_var in stat_vars},
        labels={_RECIPIENT: "Kenya"},
    )


def _recording_client(version_store, reads: list[_Read], stat_vars: list[str], **kwargs):
    arcs = _arcs(stat_vars)
    return _client(
        version_store=version_store,
        stat_vars=stat_vars,
        arcs=arcs,
        graph=_graph(reads, stat_vars, arcs),
        **kwargs,
    )


def _pivot_capped_client(version_store, reads: list[_Read], stat_vars: list[str], **kwargs):
    """A client writing heads whose pivots refuse past one output cell."""
    return _recording_client(
        version_store,
        reads,
        stat_vars,
        head_writer=LiveHeadStore(store=version_store),
        settings=settings_with(DatasetsBuildSettings(), update={"pivot_max_output_cells": 1}),
        **kwargs,
    )


def _pivoted(stat_vars: list[str]) -> dict:
    """Two years of one recipient, pivoted to two cells."""
    return {
        **_mint_body(statvars=stat_vars),
        "options": {"bundle": False, "pivot": {"index": "recipient", "columns": "time_period"}},
    }


def _server_timing_count(response, name: str) -> int:
    for metric in response.headers["server-timing"].split(", "):
        metric_name, _, value = metric.partition(";desc=")
        if metric_name == name:
            return int(value)
    return 0


def test_every_graph_read_under_a_reservation_is_materialisation_or_render_enrichment(
    version_store, monkeypatch: pytest.MonkeyPatch
):
    """A bundle first mint, a re-mint of a version on record, a write that loses a concurrent
    first mint, a render refusal and a first-mint groupby collapse each read the graph while
    they hold a reservation only inside materialisation (`serve._materialise_scoped`) or a
    render's enrichment (`render.render_and_store`), and every label read of a build's output
    profile holds nothing. Each also reads the graph holding nothing, to describe the version
    or to read its labels. An enrichment lookup counts as a read
    whether or not its cache answers it, so a label read placed under a reservation shows even
    when an earlier read warmed the cache.

    Every store write made under a reservation goes through a `deferred` view of the artifact
    store, so none records its inventory row while the reservation is held: the store refuses
    one that does (`_DeferringStore`). No mint reads or writes a record under a reservation
    either: a database transaction opened under one refuses (`refuse_held_transactions`)."""
    _inside(monkeypatch, serve, "_materialise_scoped", "materialise")
    _inside(monkeypatch, current, "render_and_store", "render")
    _record_lookups(monkeypatch)
    held = refuse_held_transactions(monkeypatch)
    reads: dict[str, list[_Read]] = {}
    store = _DeferringStore(inventory=LiveArtifactInventory(store=version_store))

    def scenario(name: str) -> list[_Read]:
        return reads.setdefault(name, [])

    def answered(response, status: int = 200) -> None:
        assert store.refused == []
        assert held == []
        assert response.status_code == status, response.text

    bundle = ["dcid:HeldBundle"]
    client, _ = _recording_client(
        version_store, scenario("bundle_first_mint"), bundle, artifact_store=store
    )
    first = client.post("/api/datasets", json=_bundled(bundle))
    answered(first)

    # The client writes no head, so the re-mint builds again and finds the version on record.
    client, _ = _recording_client(
        version_store, scenario("remint_on_record"), bundle, artifact_store=store
    )
    again = client.post("/api/datasets", json=_bundled(bundle))
    answered(again)
    assert again.json()["content_version"] == first.json()["content_version"]

    race = ["dcid:HeldRace"]
    winner, _ = _recording_client(version_store, [], race, artifact_store=store)
    answered(winner.post("/api/datasets", json=_mint_body(statvars=race)))
    writer = _RaceObservingWriter(LiveVersionRecordWriter(store=version_store))
    loser, _ = _recording_client(
        version_store,
        scenario("lost_concurrent_write"),
        race,
        artifact_store=store,
        version_writer=writer,
    )
    lost = loser.post("/api/datasets", json=_bundled(race))
    answered(lost)
    assert [written.created for written in writer.written] == [False]

    pivoted = ["dcid:HeldPivot"]
    client, _ = _pivot_capped_client(
        version_store, scenario("render_refusal"), pivoted, artifact_store=store
    )
    refused = client.post("/api/datasets", json=_pivoted(pivoted))
    answered(refused, 422)
    assert refused.json()["code"] == "pivot_over_cell_cap"

    fixture = groupby_fixture._graph()
    spec_id, sidecar = groupby_fixture._spec_id_and_sidecar()
    groupby_fixture._mint(
        definition_door_client(
            graph=_RecordingGraph(
                scenario("groupby_collapse"), arcs=fixture._arcs, labels=fixture._labels
            ),
            sdmx_transport=groupby_fixture._sdmx_transport(),
            version_store=version_store,
            artifact_store=store,
            code_index=groupby_fixture._code_index(),
            coverage=groupby_fixture._coverage_service(),
        ),
        spec_id=spec_id,
        sidecar=sidecar,
        options={"bundle": True, "groupby": {"by": ["recipient"], "op": "sum"}},
    )
    assert store.refused == []
    assert held == []
    with version_store.transaction() as tx:
        recorded = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s",
            (spec_id,),
        )
    # The base and the collapsed version.
    assert len(recorded) == 2

    unexpected = {
        name: [read for read in made if read.held and read.inside not in _HELD_READERS]
        for name, made in reads.items()
    }
    assert unexpected == {name: [] for name in reads}
    # Each mint read the graph holding nothing, and materialisation read it under the build.
    assert all(any(not read.held for read in made) for made in reads.values()), reads
    assert any(
        read.held and read.inside == "materialise" for made in reads.values() for read in made
    ), reads
    # Every build is labelled once, holding nothing (`serve.describe_version`): a label read
    # under a reservation is a render's own, never materialisation's.
    held_lookups = {
        name: [read for read in made if read.method == "lookup" and read.held]
        for name, made in reads.items()
    }
    assert {
        name: [read for read in made if read.inside != "render"]
        for name, made in held_lookups.items()
    } == {name: [] for name in reads}
    assert all(
        any(read.method == "lookup" and not read.held for read in made) for made in reads.values()
    ), reads
    # The builds and the renders stored under their reservations, each through a deferred view.
    assert store.deferred_while_held > 0


def test_a_render_refusal_on_a_first_mint_leaves_the_version_and_the_head_it_built(
    version_store,
):
    """The version is recorded and the head advanced before the rendering is planned, so a
    rendering refused from the stored facts leaves both, and the next call for another
    rendering renders it from the stored frame with no SDMX request."""
    stat_vars = ["dcid:RefusedPivot"]
    client, _ = _pivot_capped_client(version_store, [], stat_vars)

    refused = client.post("/api/datasets", json=_pivoted(stat_vars))
    served = client.post("/api/datasets", json=_mint_body(statvars=stat_vars))

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "pivot_over_cell_cap"
    assert served.status_code == 200, served.text
    assert served.json()["trace"]["served_from"] == "head"
    assert _server_timing_count(served, "sdmx_requests") == 0
    spec_id, content_version = (
        served.json()["definition"]["spec_id"],
        served.json()["content_version"],
    )
    with version_store.transaction() as tx:
        versions = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s",
            (spec_id,),
        )
        heads = tx.fetch_all(
            "SELECT content_version FROM datasets.subject_head WHERE subject_id = %s",
            (spec_id,),
        )
    assert [row["content_version"] for row in versions] == [content_version]
    assert [row["content_version"] for row in heads] == [content_version]


def test_a_build_s_frame_is_freed_when_its_slot_exits(
    version_store, monkeypatch: pytest.MonkeyPatch
):
    """The materialised frame, the Parquet bytes the build's chunks read, is alive while the
    build stores it and unreferenced once the build's slot exits, before the stages after it
    run."""
    frames: list[weakref.ref[object]] = []
    stored_alive: list[bool] = []
    freed: list[bool] = []
    materialise, store_frame, slot = (
        serve.materialise_group,
        serve._store_canonical_frame,
        serve.bounded_materialise_slot,
    )

    def watched_materialise(*args, **kwargs):
        result = materialise(*args, **kwargs)
        frames.append(weakref.ref(result.frame_chunks))
        return result

    def watched_store(result, **kwargs):
        record = store_frame(result, **kwargs)
        stored_alive.append(all(frame() is not None for frame in frames))
        return record

    @contextmanager
    def watched_slot(*args, **kwargs) -> Iterator[object]:
        with slot(*args, **kwargs) as reservation:
            yield reservation
        gc.collect()
        freed.append(all(frame() is None for frame in frames))

    monkeypatch.setattr(serve, "materialise_group", watched_materialise)
    monkeypatch.setattr(serve, "_store_canonical_frame", watched_store)
    monkeypatch.setattr(serve, "bounded_materialise_slot", watched_slot)
    stat_vars = ["dcid:FreedFrame"]
    client, _ = _client(version_store=version_store, stat_vars=stat_vars, arcs=_arcs(stat_vars))

    minted = client.post("/api/datasets", json=_mint_body(statvars=stat_vars))

    assert minted.status_code == 200, minted.text
    assert len(frames) == 1
    assert stored_alive == [True]
    assert freed == [True]


# What holds a frame's rows: a frame, its table or batches, a result that holds its chunks, and
# the chunk sources themselves.
_FRAME_HOLDERS = (
    Frame,
    pa.Table,
    pa.RecordBatch,
    MaterialisationResult,
    ParquetFrameChunks,
    ConcatenatedFrameChunks,
)


# Names a dataclass's module imports for type checking alone (`artifact_store.inventory`).
_TYPE_CHECKING_NAMES = {"Tier": Tier}


def _held_types(annotation: object, *, seen: set[object]) -> set[type]:
    """Every class `annotation` names, through generic arguments and the fields of the
    dataclasses it names."""
    if isinstance(annotation, list):
        # A `Callable`'s parameter list.
        return set().union(*(_held_types(arg, seen=seen) for arg in annotation))
    if annotation in seen:
        return set()
    seen.add(annotation)
    found: set[type] = set()
    for arg in typing.get_args(annotation):
        found |= _held_types(arg, seen=seen)
    origin = typing.get_origin(annotation)
    if origin is not None and origin is not types.UnionType and origin is not typing.Union:
        found |= _held_types(origin, seen=seen)
    if isinstance(annotation, type):
        found.add(annotation)
        if dataclasses.is_dataclass(annotation):
            hints = typing.get_type_hints(annotation, localns=_TYPE_CHECKING_NAMES)
            for field in dataclasses.fields(annotation):
                found |= _held_types(hints[field.name], seen=seen)
        elif issubclass(annotation, BaseModel):
            for model_field in annotation.model_fields.values():
                found |= _held_types(model_field.annotation, seen=seen)
    return found


def test_a_built_version_holds_no_frame():
    """`serve.BuiltVersion` names no type that holds a frame's rows, in any field or any field
    of the dataclasses its fields name, while `MaterialisationResult`, which it replaces after
    the build, does."""
    built = _held_types(serve.BuiltVersion, seen=set())
    result = _held_types(MaterialisationResult, seen=set())

    assert Frame in result
    assert set(_FRAME_HOLDERS) & (built - {serve.BuiltVersion}) == set()


def test_serve_imports_nothing_from_the_ledger_at_run_time():
    """`serve` reaches the ledger only through `admission.bounded_materialise_slot`: it names
    `ledger.ByteLedger` for type checking alone, and never calls into the ledger."""
    module = ast.parse(_SERVE.read_text())
    type_checking = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
    ]
    for_types = {
        id(child) for block in type_checking for stmt in block.body for child in ast.walk(stmt)
    }
    ledger_imports = [
        node
        for node in ast.walk(module)
        if (
            isinstance(node, ast.ImportFrom)
            and (
                node.module == "datasets_api.ledger"
                or (node.module == "datasets_api" and any(a.name == "ledger" for a in node.names))
            )
        )
        or (
            isinstance(node, ast.Import)
            and any(alias.name == "datasets_api.ledger" for alias in node.names)
        )
    ]
    run_time = [node.lineno for node in ledger_imports if id(node) not in for_types]

    assert ledger_imports, "serve names the ledger's type for its deps"
    assert run_time == []


def _publish_scenario(
    reads: list[_Read], store: FakeVersionRecordDatasetStore
) -> tuple[RunningClient, _DeferringStore]:
    """A Datasets surface over `store` publishing through a `_DeferringStore`, whose label
    reads go to a `_RecordingGraph` that records into `reads`."""
    artifacts = _DeferringStore(inventory=LiveArtifactInventory(store=store))
    graph = _RecordingGraph(reads, labels={"Count_Person": "People"})
    return datasets_client(store, artifact_store=artifacts, graph_reader=graph), artifacts


def test_a_publish_reads_and_writes_no_record_and_reads_no_graph_under_its_reservation(
    monkeypatch: pytest.MonkeyPatch,
):
    """A first publish, a republish of a recorded pair, a republish that settles late steps, a
    republish of a pair recorded without a frame hash, a first publish that loses to a
    concurrent one and a publish of another frame at a recorded pair each open no database
    transaction (`refuse_held_transactions`) and read the graph for no label under a ledger
    reservation, store every artifact under one through a `deferred` view (`_DeferringStore`),
    and read the graph holding nothing to label the record. The hashless republish reads the
    stored frame under a reservation of its own after the publish's has ended."""
    _record_lookups(monkeypatch)
    held = refuse_held_transactions(monkeypatch)
    reads: dict[str, list[_Read]] = {}
    stores: list[_DeferringStore] = []
    outcomes: dict[str, tuple[int, bool | None]] = {}

    def scenario(name: str) -> tuple[RunningClient, FakeVersionRecordDatasetStore]:
        store = FakeVersionRecordDatasetStore()
        client, artifacts = _publish_scenario(reads.setdefault(name, []), store)
        stores.append(artifacts)
        return client, store

    def answered(name: str, response) -> None:
        body = response.json()
        created = body["published"]["created"] if response.status_code == 200 else None
        outcomes[name] = (response.status_code, created)

    steps = _summing_steps()
    client, _ = scenario("first_publish")
    answered("first_publish", publish(client, publish_body(steps=steps)))

    client, _ = scenario("republish_recorded")
    assert publish(client, publish_body(steps=steps)).status_code == 200
    answered("republish_recorded", publish(client, publish_body(steps=steps)))

    client, _ = scenario("republish_settling_late_steps")
    assert publish(client, publish_body()).status_code == 200
    answered("republish_settling_late_steps", publish(client, publish_body(steps=steps)))

    client, store = scenario("republish_hashless")
    assert publish(client, publish_body(steps=steps)).status_code == 200
    store_as_frame1_era(store, stores[-1], subject_id=OPS_ID, content_version=OCV)
    compared: list[bool] = []
    hashed = render.stored_frame_sha256

    def watched_hash(*args, **kwargs):
        compared.append(holding())
        return hashed(*args, **kwargs)

    monkeypatch.setattr(publish_door, "stored_frame_sha256", watched_hash)
    answered("republish_hashless", publish(client, publish_body(steps=steps)))
    monkeypatch.setattr(publish_door, "stored_frame_sha256", hashed)

    client, _ = scenario("lost_concurrent_first_publish")
    assert publish(client, publish_body(steps=steps)).status_code == 200
    read_version = LiveSnapshotReader.read_version
    blind = [True]

    def blind_once(self, spec_id: str, content_version: str):
        if blind.pop() if blind else False:
            return None
        return read_version(self, spec_id, content_version)

    monkeypatch.setattr(LiveSnapshotReader, "read_version", blind_once)
    answered("lost_concurrent_first_publish", publish(client, publish_body(steps=steps)))
    monkeypatch.setattr(LiveSnapshotReader, "read_version", read_version)

    client, _ = scenario("diverging_frame")
    assert publish(client, publish_body(steps=steps)).status_code == 200
    answered("diverging_frame", publish(client, publish_body(steps=steps, value=2.0)))

    assert outcomes == {
        "first_publish": (200, True),
        "republish_recorded": (200, False),
        "republish_settling_late_steps": (200, False),
        "republish_hashless": (200, False),
        "lost_concurrent_first_publish": (200, False),
        "diverging_frame": (409, None),
    }
    assert compared == [True]
    assert held == []
    assert [artifacts.refused for artifacts in stores] == [[]] * len(stores)
    assert all(artifacts.deferred_while_held > 0 for artifacts in stores)
    assert {name: [read for read in made if read.held] for name, made in reads.items()} == {
        name: [] for name in reads
    }
    # Every publish that records a description reads its labels, holding nothing.
    assert all(
        any(read.method == "lookup" for read in made)
        for name, made in reads.items()
        if name != "diverging_frame"
    ), reads


def test_an_analysis_run_stores_every_artifact_under_its_reservation_through_a_deferred_view(
    monkeypatch: pytest.MonkeyPatch,
):
    """An analysis run that publishes its frame writes no inventory row while it holds its
    reservation: every store write under it adds its row to a batch that is written once the
    stores end (`artifact_store.ArtifactStore.deferred`)."""
    refused: list[str] = []
    deferred: list[str] = []
    record, renew, add = (
        LiveArtifactInventory.record,
        LiveArtifactInventory.renew,
        InventoryBatch.add,
    )

    def refusing_record(self, *args, **kwargs):
        if holding():
            refused.append("record")
            raise _HeldWriteRefused("record")
        return record(self, *args, **kwargs)

    def refusing_renew(self, *args, **kwargs):
        if holding():
            refused.append("renew")
            raise _HeldWriteRefused("renew")
        return renew(self, *args, **kwargs)

    def counted_add(self, entry):
        if holding():
            deferred.append(entry.digest)
        return add(self, entry)

    monkeypatch.setattr(LiveArtifactInventory, "record", refusing_record)
    monkeypatch.setattr(LiveArtifactInventory, "renew", refusing_renew)
    monkeypatch.setattr(InventoryBatch, "add", counted_add)
    stores = analysis_doubles.Stores()
    roots = analysis_doubles.source(stores)
    with analysis_door_client(stores, roots, monkeypatch) as client:
        response = client.post("/api/datasets/analysis", json={"tree": _ANALYSIS_TREE})

    assert response.status_code == 200, response.text
    assert refused == []
    # The canonical frame and the frame file the run published.
    assert len(deferred) >= 2


_ANALYSIS_TREE = analysis_doubles.step(
    "quotient_of",
    analysis_doubles.dataset(analysis_doubles.AID, analysis_doubles.AID_V1),
    analysis_doubles.dataset(analysis_doubles.POPULATION, analysis_doubles.POPULATION_V1),
    on={"destination": "place"},
)


def test_a_published_frame_is_freed_when_the_publish_slot_exits(
    monkeypatch: pytest.MonkeyPatch,
):
    """The frame a publish builds is alive while it is stored and unreferenced once the
    publish's slot exits, before the record reads anything."""
    tables: list[weakref.ref[object]] = []
    stored_alive: list[bool] = []
    freed: list[bool] = []
    store_frame, slot = publish_door.store_published_frame, publish_door.bounded_materialise_slot

    def watched_store(*, frame: Frame, **kwargs):
        tables.append(weakref.ref(frame.table))
        stored = store_frame(frame=frame, **kwargs)
        stored_alive.append(all(table() is not None for table in tables))
        return stored

    @contextmanager
    def watched_slot(*args, **kwargs) -> Iterator[object]:
        with slot(*args, **kwargs) as reservation:
            yield reservation
        gc.collect()
        freed.append(all(table() is None for table in tables))

    monkeypatch.setattr(publish_door, "store_published_frame", watched_store)
    monkeypatch.setattr(publish_door, "bounded_materialise_slot", watched_slot)

    response = publish(
        datasets_client(FakeVersionRecordDatasetStore()), publish_body(steps=_summing_steps())
    )

    assert response.status_code == 200, response.text
    assert len(tables) == 1
    assert stored_alive == [True]
    assert freed == [True]


def test_a_stored_frame_holds_no_frame():
    """`doors.publish.StoredFrame`, which a publish's store hands its record, names no type
    that holds a frame's rows, no bytes and no callable, in any field or any field of the
    dataclasses its fields name."""
    held = _held_types(publish_door.StoredFrame, seen=set()) - {publish_door.StoredFrame}

    assert set(_FRAME_HOLDERS) & held == set()
    assert {bytes, bytearray, memoryview} & held == set()
    assert not any(issubclass(kind, collections.abc.Callable) for kind in held), held
    assert PublishedFrameFacts in held
