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
import logging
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

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.recipe import pair
from dfo_apis.datasets.admission.ledger import holding
from dfo_apis.datasets.analysis import published
from dfo_apis.datasets.analysis.roots import source as analysis_roots
from dfo_apis.datasets.analysis.roots import version_facts
from dfo_apis.datasets.analysis.runner import answers, computing, recording
from dfo_apis.datasets.analysis.runner import requests as analysis
from dfo_apis.datasets.doors.computed import analysis as analysis_door_module
from dfo_apis.datasets.doors.computed import publish as publish_door
from dfo_apis.datasets.doors.stored import observations as observations_door
from dfo_apis.datasets.render import renditions
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.reads import frame_rendering as current
from dfo_apis.datasets.serving.reads import persisted_responses, serve
from dfo_apis.datasets.versions.manifests import version_descriptions
from dfo_apis.datasets.versions.manifests.description_record import PublishedFrameFacts
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.artifacts.inventory import InventoryBatch, LiveArtifactInventory
from dfo_apis.stores.artifacts.store import StoredArtifact, Tier
from dfo_apis.stores.dataset_records.snapshot import LiveSnapshotReader
from dfo_data_tools.materialise.frames.frame_build import ParquetFrameChunks
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.run.request import ConcatenatedFrameChunks, MaterialisationResult
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from tests.apis.datasets import _analysis_doubles as analysis_doubles
from tests.apis.datasets import test_analysis_summed_roots as summed_fixture
from tests.apis.datasets._app_factories import RunningClient
from tests.apis.datasets._deps_doubles import settings_with
from tests.apis.datasets._description_doubles import (
    OCV,
    OPS_ID,
    datasets_client,
    publish,
    publish_body,
    store_as_frame1_era,
)
from tests.apis.datasets._frame_doubles import (
    FRAME1_PAST_DECODE_CAP,
    link_frame1_only,
    record_frame1_size,
)
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._held_io import refuse_held_transactions
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.analysis.runner.test_analysis import (
    _ELSEWHERE,
    _computed_apart,
    _computed_under,
    _hashless,
)
from tests.apis.datasets.doors.computed.test_analysis_door import _PROBE as _VERIFY
from tests.apis.datasets.doors.computed.test_analysis_door import (
    _PROBE_PRINCIPAL as _VERIFY_PRINCIPAL,
)
from tests.apis.datasets.doors.computed.test_analysis_door import _client as analysis_door_client
from tests.apis.datasets.doors.computed.test_analysis_door import _RenamingSource
from tests.apis.datasets.doors.minting.test_definition_door import _client as definition_door_client
from tests.apis.datasets.serving.reads import test_serve_groupby_collapse as groupby_fixture
from tests.apis.datasets.test_remint_returns_persisted_version import (
    _FACET,
    _RECIPIENT,
    _arcs,
    _bundled,
    _client,
    _mint_body,
    _RaceObservingWriter,
)
from tests.apis.datasets.test_snapshot_lifecycle import (
    _deferred_batch,
    _InventoryRecordingArtifactStore,
)
from tests.apis.datasets.versions.manifests.test_description_record_writers import _summing_steps

# `serve` and the deps and response helpers it imports from `persisted_responses`.
_SERVE_FILES = (Path(serve.__file__), Path(persisted_responses.__file__))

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

# The holders a graph read may run inside while a reservation is held, rule 3's three
# exceptions (`pricing`): materialisation's own reads, the enrichment label reads of a render
# and the observations preview's assembly. `_tag_held_readers` tags each.
_HELD_READERS = {"materialise", "render", "observations"}


class _HeldGraphReadRefused(AssertionError):
    """A graph read under a ledger reservation outside the holders `_HELD_READERS` names."""


def _read(name: str) -> _Read:
    """The read `name` makes now, refused under a reservation outside `_HELD_READERS`."""
    read = _Read(name, holding(), _INSIDE.get())
    if read.held and read.inside not in _HELD_READERS:
        raise _HeldGraphReadRefused(f"{name} under a reservation inside {read.inside}")
    return read


@dataclasses.dataclass(frozen=True)
class _Read:
    method: str
    held: bool
    inside: str | None


class _RecordingGraph(FakeMintGraphReader):
    """A `FakeMintGraphReader` that records, at each read, whether the context holds a ledger
    reservation (`ledger.holding`) and which holder the read runs inside, and refuses a read
    under a reservation outside the holders `_HELD_READERS` names (`_read`)."""

    def __init__(self, reads: list[_Read], **kwargs) -> None:
        super().__init__(**kwargs)
        self.reads = reads


def _recorded(name: str) -> Callable[..., object]:
    read = getattr(FakeMintGraphReader, name)

    def recorded(self: _RecordingGraph, *args, **kwargs):
        self.reads.append(_read(name))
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


@pytest.fixture(autouse=True)
def _tag_held_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tag the holders whose graph reads a reservation may run under (`_HELD_READERS`)."""
    _inside(monkeypatch, serve, "_materialise_scoped", "materialise")
    _inside(monkeypatch, current, "render_and_store", "render")
    _inside(monkeypatch, observations_door, "_snapshot_observations", "observations")


def _record_lookups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record every `EnrichmentLookup.lookup` over a `_RecordingGraph` as a read, cache hits
    included, refused as a graph read is (`_read`)."""
    lookup = EnrichmentLookup.lookup

    def recorded(self: EnrichmentLookup, *args, **kwargs):
        graph = self._graph
        if isinstance(graph, _RecordingGraph):
            graph.reads.append(_read("lookup"))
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


# Names a dataclass's module imports for type checking alone (`dfo_apis.stores.artifacts.inventory`).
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
    modules = [ast.parse(path.read_text()) for path in _SERVE_FILES]
    type_checking = [
        node
        for module in modules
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
        for module in modules
        for node in ast.walk(module)
        if (
            isinstance(node, ast.ImportFrom)
            and (
                node.module == "dfo_apis.datasets.admission.ledger"
                or (
                    node.module == "dfo_apis.datasets.admission"
                    and any(a.name == "ledger" for a in node.names)
                )
            )
        )
        or (
            isinstance(node, ast.Import)
            and any(alias.name == "dfo_apis.datasets.admission.ledger" for alias in node.names)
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
    hashed = renditions.stored_frame_sha256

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
    store_frame, slot = published.store_published_frame, publish_door.bounded_materialise_slot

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
    held = _held_types(published.StoredFrame, seen=set()) - {published.StoredFrame}

    assert set(_FRAME_HOLDERS) & held == set()
    assert {bytes, bytearray, memoryview} & held == set()
    assert not any(issubclass(kind, collections.abc.Callable) for kind in held), held
    assert PublishedFrameFacts in held


@dataclasses.dataclass
class _Asks:
    """Each ledger ask an analysis door makes (`doors.analysis.analysis_permit`), by its price's
    kind and whether the context already held a reservation."""

    made: list[tuple[str, bool]] = dataclasses.field(default_factory=list)


def _record_asks(monkeypatch: pytest.MonkeyPatch) -> _Asks:
    """Record the asks of the analysis door's permit (`doors.analysis.analysis_permit`) and of
    a root source's own slots (`analysis_roots`)."""
    asks = _Asks()
    for module in (analysis_door_module, version_facts):
        slot = module.bounded_materialise_slot

        @contextmanager
        def recorded_slot(ledger, *, charge, slot=slot, **kwargs) -> Iterator[object]:
            asks.made.append((charge.kind.value, holding()))
            with slot(ledger, charge=charge, **kwargs) as reservation:
                yield reservation

        monkeypatch.setattr(module, "bounded_materialise_slot", recorded_slot)
    return asks


_ANALYSIS_PATH = "/api/datasets/analysis"


@dataclasses.dataclass
class _AnalysisScenario:
    """A Datasets surface over fresh analysis stores whose artifacts go to a `_DeferringStore`
    and whose label reads go to a `_RecordingGraph`, with `_ANALYSIS_TREE` run and stored
    once and its answer forgotten, so the next request computes the tree again."""

    client: RunningClient
    stores: analysis_doubles.Stores
    roots: analysis_doubles.FakeRootSource
    patched: pytest.MonkeyPatch
    stored: FrameRef


class _AnalysisScenarios:
    """The guarded analysis door scenarios of one test, and what each recorded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _record_lookups(monkeypatch)
        # A derived frame's record here names no ref, so each names the root's StatVar too,
        # and every record written reads a label.
        named_refs = version_descriptions.named_refs
        monkeypatch.setattr(
            version_descriptions,
            "named_refs",
            lambda record: sorted({*named_refs(record), "dcid:Amount_ODA"}),
        )
        self.held = refuse_held_transactions(monkeypatch)
        self.asks = _record_asks(monkeypatch)
        self.reads: dict[str, list[_Read]] = {}
        self.made: dict[str, list[tuple[str, bool]]] = {}
        self.artifacts: list[_DeferringStore] = []
        self._monkeypatch = monkeypatch

    @contextmanager
    def __call__(
        self,
        name: str,
        roots_of: Callable[
            [analysis_doubles.FakeRootSource], analysis_doubles.FakeRootSource
        ] = lambda roots: roots,
        **settings,
    ) -> Iterator[_AnalysisScenario]:
        stores = analysis_doubles.Stores()
        artifacts = _DeferringStore(inventory=LiveArtifactInventory(store=stores.store))
        stores.artifact_store = artifacts  # ty: ignore[invalid-assignment] -- a store double
        self.artifacts.append(artifacts)
        graph = _RecordingGraph(self.reads.setdefault(name, []), labels={})
        with self._monkeypatch.context() as patched:
            roots = roots_of(analysis_doubles.source(stores))
            with analysis_door_client(stores, roots, patched, graph=graph, **settings) as client:
                first = client.post(_ANALYSIS_PATH, json={"tree": _ANALYSIS_TREE})
                assert first.status_code == 200, first.text
                member = first.json()["ref"]["members"][0]
                stored = FrameRef(
                    spec_id=member["spec"]["spec_id"], content_version=member["content_version"]
                )
                with stores.store.transaction() as tx:
                    tx.execute("DELETE FROM datasets.analysis_answer", ())
                self.asks.made.clear()
                yield _AnalysisScenario(
                    client=client, stores=stores, roots=roots, patched=patched, stored=stored
                )
                self.made[name] = list(self.asks.made)

    def unexpected(self) -> dict[str, object]:
        """What any scenario did that a holder may not: a transaction or an undeferred store
        write under a reservation, a graph read under one, or a slot entered while one is
        held."""
        found: dict[str, object] = {
            "transactions": self.held,
            "undeferred_writes": [store.refused for store in self.artifacts if store.refused],
            "graph_reads": {
                name: [read for read in made if read.held]
                for name, made in self.reads.items()
                if any(read.held for read in made)
            },
            "nested_asks": {
                name: [ask for ask in made if ask[1]]
                for name, made in self.made.items()
                if any(ask[1] for ask in made)
            },
        }
        return {key: value for key, value in found.items() if value}


def _renamed_under(monkeypatch: pytest.MonkeyPatch, ref: FrameRef) -> None:
    """Make every later run compute the frame it computes now under the pair `ref`, as one
    whose root a later derivation of `analysis_roots.frame_ref_for` names apart does."""
    evaluated = computing._evaluated

    def renamed(*args, **kwargs):
        computed = evaluated(*args, **kwargs)
        moved = dataclasses.replace(computed.evaluation, ref=ref)
        return dataclasses.replace(computed, evaluation=moved)

    monkeypatch.setattr(computing, "_evaluated", renamed)
    monkeypatch.setattr(answers, "_evaluated", renamed)


def _answered(response) -> tuple[int, object]:
    """A run's status and the pair its answer names, or its refusal's code."""
    body = response.json()
    if response.status_code != 200:
        return response.status_code, body["code"]
    member = body["ref"]["members"][0]
    return 200, (member["spec"]["spec_id"], member["content_version"])


def test_an_analysis_run_reads_and_writes_no_record_and_reads_no_graph_under_its_reservation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """An analysis run holds its reservation only while it reads its roots, computes and stores
    its frame (`analysis._stored_run`), and reads and writes every record holding nothing
    (`analysis._record_run`). A run whose pair is held with its frame hash recorded and
    without, a replayed pair matching by its recorded hash and by its output digest, one that
    differs and gives up its key, one whose stored frame the comparison refuses for capacity,
    and a run diverging from its own held pair each open no database transaction under a
    reservation (`refuse_held_transactions`), read the graph for no label under one, and store
    every artifact under one through a `deferred` view (`_DeferringStore`), as the first run of
    each does. The ledger sees the run's `analysis` ask, then a `stored_read` ask for each run
    that reads a stored frame to compare it, each taken holding nothing. A run answered from a replayed pair whose frame file is not the one it
    stored logs that it left its own stored frame unlinked."""
    scenario = _AnalysisScenarios(monkeypatch)
    outcomes: dict[str, tuple[int, object]] = {}
    owns: dict[str, tuple[str, str]] = {}

    def run(name: str, at: _AnalysisScenario) -> None:
        owns[name] = (at.stored.spec_id, at.stored.content_version)
        outcomes[name] = _answered(at.client.post(_ANALYSIS_PATH, json={"tree": _ANALYSIS_TREE}))

    with scenario("held_recorded") as at:
        run("held_recorded", at)
    with scenario("held_hashless") as at:
        _hashless(at.stores, at.stored)
        run("held_hashless", at)
    with scenario("replayed_by_hash") as at:
        _renamed_under(at.patched, _ELSEWHERE)
        run("replayed_by_hash", at)
    with scenario("replayed_by_digest") as at, caplog.at_level(logging.INFO):
        _computed_under(at.patched, _ELSEWHERE)
        run("replayed_by_digest", at)
    with scenario("replayed_gives_up_its_key") as at:
        _computed_apart(at.patched, _ELSEWHERE)
        run("replayed_gives_up_its_key", at)
    with scenario("replayed_refused_for_capacity") as at:
        digest = link_frame1_only(
            at.stores.store,
            at.stores.artifact_store,
            subject_id=at.stored.spec_id,
            content_version=at.stored.content_version,
        )
        record_frame1_size(at.stores.store, digest=digest, size_bytes=FRAME1_PAST_DECODE_CAP)
        _hashless(at.stores, at.stored)
        _computed_under(at.patched, _ELSEWHERE)
        run("replayed_refused_for_capacity", at)
        replays = at.stores.recipe_store
        assert replays.read_recipe(**pair(_ELSEWHERE)) is None
    with scenario("diverging") as at:
        _computed_apart(at.patched)
        run("diverging", at)

    elsewhere = (_ELSEWHERE.spec_id, _ELSEWHERE.content_version)
    assert outcomes == {
        "held_recorded": (200, owns["held_recorded"]),
        "held_hashless": (200, owns["held_hashless"]),
        "replayed_by_hash": (200, owns["replayed_by_hash"]),
        "replayed_by_digest": (200, owns["replayed_by_digest"]),
        "replayed_gives_up_its_key": (200, elsewhere),
        "replayed_refused_for_capacity": (422, "over_ceiling"),
        "diverging": (500, "internal_error"),
    }
    assert scenario.unexpected() == {}
    assert all(store.deferred_while_held > 0 for store in scenario.artifacts)
    # Each scenario's first run records a description, reading its labels holding nothing.
    # A run answered from a stored pair, or refused, records none.
    assert all(any(read.method == "lookup" for read in made) for made in scenario.reads.values())
    compared = {
        "held_hashless",
        "replayed_by_digest",
        "replayed_gives_up_its_key",
        "replayed_refused_for_capacity",
    }
    assert scenario.made == {
        name: [("analysis", False), *([("stored_read", False)] if name in compared else [])]
        for name in outcomes
    }
    left = [
        getattr(record, JSON_FIELDS_ATTR)
        for record in caplog.records
        if getattr(record, JSON_FIELDS_ATTR, {}).get("event")
        == "datasets_analysis_frame_left_unlinked"
    ]
    assert [(one["answered_spec_id"], one["spec_id"]) for one in left] == [
        (owns["replayed_by_digest"][0], _ELSEWHERE.spec_id)
    ]


def test_an_analysis_run_s_frame_is_freed_when_its_slot_exits(monkeypatch: pytest.MonkeyPatch):
    """The frame an analysis run computes is alive while the run stores it and unreferenced once
    the run's slot exits, before the run reads or writes any record."""
    tables: list[weakref.ref[object]] = []
    stored_alive: list[bool] = []
    freed: list[bool] = []
    store_frame, slot = (
        answers.store_published_frame,
        analysis_door_module.bounded_materialise_slot,
    )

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

    monkeypatch.setattr(answers, "store_published_frame", watched_store)
    monkeypatch.setattr(analysis_door_module, "bounded_materialise_slot", watched_slot)
    stores = analysis_doubles.Stores()
    with analysis_door_client(stores, analysis_doubles.source(stores), monkeypatch) as client:
        response = client.post(_ANALYSIS_PATH, json={"tree": _ANALYSIS_TREE})

    assert response.status_code == 200, response.text
    assert len(tables) == 1
    assert stored_alive == [True]
    assert freed == [True]


def test_what_an_analysis_run_hands_on_from_its_slot_holds_no_frame():
    """`analysis._Evaluated`, which a run's reservation hands to its record, and
    `analysis.AnalysisResult` name no type that holds a frame's rows, in any field or any field
    of the dataclasses their fields name, while `analysis.Computed` does."""
    computed = _held_types(computing.Computed, seen=set())
    for handed in (recording._Evaluated, analysis.AnalysisResult):
        held = _held_types(handed, seen=set()) - {handed}
        assert set(_FRAME_HOLDERS) & held == set(), handed
    assert Frame in computed


def _counted_frame_reads(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Each stored frame read to compare it from here on, `"frame"` for one that finds a copy
    and `None` for one that finds none."""
    reads: list[str | None] = []
    linked = recording.linked_stored_frame

    def counted(*args, **kwargs):
        frame = linked(*args, **kwargs)
        reads.append(None if frame is None else "frame")
        return frame

    monkeypatch.setattr(recording, "linked_stored_frame", counted)
    return reads


def _replayed_under_a_renamed_pair(at: _AnalysisScenario, asks: _Asks) -> None:
    """Make `at.stored` keep its frame file while it records no frame hash and links no stored
    frame, so a comparison reads no frame from it, and make its replay key name the pair a run
    stores once its roots are renamed, the asks of that run forgotten."""
    replays = at.stores.analysis().recipe_store
    recipe = replays.read_recipe(**pair(at.stored))
    assert recipe is not None
    replays.supersede_replay(replay_key=recipe.replay_key, **pair(at.stored))
    at.roots.renamed = True
    renamed = at.client.post(_ANALYSIS_PATH, json={"tree": _ANALYSIS_TREE})
    assert renamed.status_code == 200, renamed.text
    assert replays.read_replay(replay_key=recipe.replay_key) != pair(at.stored)
    at.roots.renamed = False
    _hashless(at.stores, at.stored)
    with at.stores.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.analysis_answer", ())
        tx.execute(
            "DELETE FROM datasets.version_artifact WHERE content_version = %s "
            'AND rendering LIKE \'%%"format": "frame"%%\'',
            (at.stored.content_version,),
        )
    asks.made.clear()


def _verdict(response) -> tuple[int, object, object]:
    """A verification's status, outcome and refusal code, or its error's code."""
    body = response.json()
    if response.status_code != 200:
        return response.status_code, body["code"], None
    return 200, body["outcome"], body["refusal_code"]


def test_a_verification_reads_and_writes_no_record_and_reads_no_graph_under_any_reservation(
    monkeypatch: pytest.MonkeyPatch,
):
    """A verification holds at most one reservation at a time, nothing between them, and reads
    and writes no record and reads no graph under any. Over roots located from records, roots
    named under other pairs so the stored frame matches only by its output digest, a stored
    pair recording no frame hash, an unavailable root, a refused computation with a stored
    frame, a hashless one and none, and a computed pair recording no frame hash and holding no
    stored frame whose replayed pair is read in its place, each verification opens no database
    transaction under a reservation (`refuse_held_transactions`), reads the graph under none,
    and stores nothing (`_DeferringStore`). The ledger sees one `verification` ask while a root
    will be read, then one `stored_read` ask for the stored frames read to compare it, the
    computed pair's and the replayed pair's under the one, each taken holding nothing."""
    scenario = _AnalysisScenarios(monkeypatch)
    verdicts: dict[str, tuple[int, object, object]] = {}
    held = (analysis_doubles.POPULATION, analysis_doubles.POPULATION_V1)

    def verify(name: str, at: _AnalysisScenario, tree: dict | None = None) -> None:
        objects = len(at.stores.artifact_store._objects)
        response = at.client.post(
            _ANALYSIS_PATH,
            json={"tree": pair(at.stored) if tree is None else tree, "verify": True},
            headers=_VERIFY,
        )
        verdicts[name] = _verdict(response)
        assert len(at.stores.artifact_store._objects) == objects, name

    def refused(at: _AnalysisScenario) -> None:
        # A population root holding aid rows, which the quotient refuses.
        at.roots.frames[held] = analysis_doubles.aid_frame()

    principal = {"verify_principal": _VERIFY_PRINCIPAL}
    with scenario("located_from_records", _RenamingSource, **principal) as at:
        verify("located_from_records", at)
    with scenario("matched_by_output_digest", _RenamingSource, **principal) as at:
        at.roots.renamed = True
        verify("matched_by_output_digest", at)
    with scenario("hashless_stored_pair", **principal) as at:
        _hashless(at.stores, at.stored)
        verify("hashless_stored_pair", at)
    with scenario("unavailable_root", **principal) as at:
        del at.roots.frames[held]
        verify("unavailable_root", at)
    with scenario("refused_with_a_stored_frame", **principal) as at:
        refused(at)
        verify("refused_with_a_stored_frame", at)
    with scenario("refused_with_a_hashless_stored_frame", **principal) as at:
        _hashless(at.stores, at.stored)
        refused(at)
        verify("refused_with_a_hashless_stored_frame", at)
    with scenario("refused_with_no_stored_frame", **principal) as at:
        refused(at)
        verify("refused_with_no_stored_frame", at, tree=_ANALYSIS_TREE)
    with scenario("hashless_unread_then_replayed", _RenamingSource, **principal) as at:
        _replayed_under_a_renamed_pair(at, scenario.asks)
        frames = _counted_frame_reads(at.patched)
        verify("hashless_unread_then_replayed", at, tree=_ANALYSIS_TREE)
        assert frames == [None, "frame"]

    engine = verdicts["refused_with_a_stored_frame"][2]
    assert engine is not None
    assert verdicts == {
        "located_from_records": (200, "same", None),
        "matched_by_output_digest": (200, "same", None),
        "hashless_stored_pair": (200, "same", None),
        "unavailable_root": (200, "roots_unavailable", None),
        "refused_with_a_stored_frame": (200, "different", engine),
        "refused_with_a_hashless_stored_frame": (200, "different", engine),
        "refused_with_no_stored_frame": (200, "not_stored", engine),
        "hashless_unread_then_replayed": (200, "same", None),
    }
    assert scenario.unexpected() == {}
    compared = {
        "matched_by_output_digest",
        "hashless_stored_pair",
        "refused_with_a_hashless_stored_frame",
        "hashless_unread_then_replayed",
    }
    assert scenario.made == {
        name: [("verification", False), *([("stored_read", False)] if name in compared else [])]
        for name in verdicts
    }


@pytest.mark.parametrize("trace", ["counted", "old"])
def test_a_verification_rendering_in_memory_reserves_one_phase_at_a_time(
    monkeypatch: pytest.MonkeyPatch, trace: str
):
    """A verification over a root whose implied sum no file stores renders it in memory under
    the computation's reservation, from the plan its records gave, reading no record. A root of
    a version whose trace counts no observations first has its `stat_var` column read under a
    reservation of its own. Neither opens a database transaction under a reservation, reads the
    graph under one, nor holds two reservations at once, and the ledger sees a `stat_var_read`
    ask for the column read, then one `verification` ask."""
    if trace == "old":
        summed_fixture._old_trace(monkeypatch)
    client, _, root, _ = summed_fixture._verifying(monkeypatch)
    held = refuse_held_transactions(monkeypatch)
    asks = _record_asks(monkeypatch)
    graph_reads: list[_Read] = []
    for name in _GRAPH_READS:
        read = getattr(FakeMintGraphReader, name)

        def recorded(self, *args, read=read, name=name, **kwargs):
            graph_reads.append(_Read(name, holding(), None))
            return read(self, *args, **kwargs)

        monkeypatch.setattr(FakeMintGraphReader, name, recorded)
    rendered: list[bool] = []
    render_unstored = analysis_roots.render_unstored

    def watched(**kwargs):
        rendered.append(holding())
        return render_unstored(**kwargs)

    monkeypatch.setattr(analysis_roots, "render_unstored", watched)

    verified = client.post(
        _ANALYSIS_PATH,
        json={"tree": summed_fixture._aggregate(root, group_by=["recipient"]), "verify": True},
        headers=summed_fixture._PROBE,
    )

    assert verified.status_code == 200, verified.text
    assert (verified.json()["outcome"], verified.json()["refusal_code"]) == ("not_stored", None)
    assert rendered == [True]
    assert held == []
    assert [read for read in graph_reads if read.held] == []
    column = [("stat_var_read", False)] if trace == "old" else []
    assert asks.made == [*column, ("verification", False)]
