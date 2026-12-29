"""Tests head freshness in `serve_current` by dependency fingerprint.

A head is current for `head_recheck_interval` with no read. Past it, one graph read of the
stored source refs' `lastDataRefreshDate` builds the current fingerprint and
`dependency_changes` compares it with the head's: a match confirms the head with no SDMX
request, and a mismatch rebuilds. A head older than `head_max_age` rebuilds regardless, and a
head stored with no fingerprint rebuilds once. A head whose sources are all DFO's records the
import key of the bound graph release (`Release.imported_data`), serves past `head_max_age`
while the bound release carries that key, whatever its builder or DC serving revision, up to
`head_imported_data_max_age_seconds`, and rebuilds once it carries another. A head over a
StatVar base Data Commons also holds records no key. Each serve's
`datasets.timings` labels name the `rebuild_reason` and count `sdmx_requests` and
`graph_requests`.

The materialiser, `serve_current` and the head store are real. The graph is
`FakeMintGraphReader`, SDMX a counting mock transport, and the store
`FakeVersionRecordDatasetStore`.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import threading
import time
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from contextvars import copy_context
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import cast, override

import httpx
import pytest

from dfo_apis.datasets.execution.definition import resolve_spec_requests
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.serving.heads import current, head_freshness
from dfo_apis.datasets.serving.heads.current import (
    serve_current,
)
from dfo_apis.datasets.serving.heads.head_freshness import (
    StoredHeadAnswer,
    serve_stored_head,
)
from dfo_apis.datasets.serving.heads.kinds import spec_id
from dfo_apis.datasets.serving.heads.mint_deps import MintDeps
from dfo_apis.datasets.serving.operations.store import LiveOperationStore, OperationBacklogFull
from dfo_apis.datasets.serving.operations.submit import OperationSubmitted
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.reads import serve
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
)
from dfo_apis.datasets.serving.reads.snapshots import read_snapshot_manifest
from dfo_apis.datasets.versions.manifests import excluded_series
from dfo_apis.datasets.versions.storage.head_store import LiveHeadStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.codes.materialise import ExcludedByRegistry
from dfo_apis.datasets.wire.refusals.mint import MintBackpressure
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.dataset_records.snapshot import (
    EVERY_FACTS_ROW,
    BuildBlocked,
    LiveSnapshotReader,
    NamedRowsRead,
    SnapshotRevoked,
)
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import LiveSpecReader, StoredDefinition
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO, DataCommons
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.materialise.frames.content_version import recipe_dependency_fingerprint
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES
from dfo_data_tools.materialise.rates.recipes import RecipeNotDeclaredError
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.telemetry.timings import PhaseTimings, collecting
from dfo_data_tools.release.format import PartRef
from dfo_data_tools.release.serving.service import Release
from dfo_data_tools.release.serving.views import CODE_INDEX_PART, DECLARATIONS_PART
from tests.apis.datasets import _party_totals_doubles as party_totals
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore
from tests.apis.datasets._operation_store import FakeOperationDatasetStore
from tests.apis.datasets._single_statvar_doubles import _CSV_BODY, _coverage_service
from tests.apis.datasets._statvar_feed import _FACET, _STAT_VAR
from tests.apis.datasets._version_record_store import (
    FakeVersionRecordDatasetStore,
    block_dataset,
    lift_blocks,
    take_down,
)
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.datasets.test_materialisation_record import _registered
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row
from tests.data_tools.release.support import release_with

_PROVENANCE = "OECD_DAC2A"
_REFRESH_DATE = "2026-10-07"
_RECHECK = timedelta(seconds=900)
_MAX_AGE = timedelta(hours=24)
_OLD_DAC2A_SOURCE = {"ref": "provenance/OECDDAC2A", "token": "2026-01-01"}
"""A source of a run that recorded no provider membership."""
_CORRECTION = ("1000", "1001")
"""A value of the source's answer before and after its correction."""
_START = datetime(2026, 10, 11, 9, 0, tzinfo=UTC)
_DFO_SOURCE = FakeCatalogue(
    provenances={_PROVENANCE: provenance_row(_PROVENANCE, DFO)},
    dfo_variables=frozenset({_STAT_VAR}),
)


@dataclasses.dataclass(frozen=True)
class _HeldByDfoAndBase(FakeCatalogue):
    """Lists the StatVar under DFO and base Data Commons, as the origin catalogue's overlap set
    does for a StatVar both hold."""

    @override
    def data_commons(self, variable: str) -> tuple[DataCommons, ...]:
        return (DFO, BASE)


_OVERLAP = _HeldByDfoAndBase(provenances={_PROVENANCE: provenance_row(_PROVENANCE, DFO)})
_RECIPE_ID = next(iter(sorted(RECIPE_BODIES)))


class _Clock:
    def __init__(self) -> None:
        self.at = _START

    def __call__(self) -> datetime:
        return self.at


class _CountingSdmx(httpx.MockTransport):
    def __init__(self, body: str = _CSV_BODY) -> None:
        self.requests = 0

        def _respond(_request: httpx.Request) -> httpx.Response:
            self.requests += 1
            return httpx.Response(
                200,
                text=body,
                headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            )

        super().__init__(_respond)


class _Rig:
    """One definition served through `serve_current` against shared fakes and a clock."""

    def __init__(self, version_store: FakeVersionRecordDatasetStore, *, dated: bool) -> None:
        self.clock = _Clock()
        self.transport = _CountingSdmx()
        self.version_store = version_store
        self.arcs: dict[str, dict[str, tuple[str, ...]]] = {
            _STAT_VAR: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            },
            _PROVENANCE: {"lastDataRefreshDate": (_REFRESH_DATE,)} if dated else {},
        }
        self.graph = FakeMintGraphReader(
            arcs=self.arcs,
            facets={(_STAT_VAR, "country/KEN"): [_FACET]},
            labels={_PROVENANCE: "OECD DAC2a", "country/KEN": "Kenya"},
        )
        store = FakeDatasetStore()
        self.deps = DefinitionDeps(
            registry=LiveSpecRegistry(store=store),
            spec_reader=LiveSpecReader(store=store),
            graph=self.graph,
            sdmx=SdmxClient(
                base_url="https://datacommons.one.org/core/api", transport=self.transport
            ),
            artifact_store=_InventoryRecordingArtifactStore(
                inventory=LiveArtifactInventory(store=version_store)
            ),
            materialiser_build="test-build",
            capability_version="dset_test",
            ceiling=1_000_000,
            member_concurrency=4,
            enumerator=MemberEnumerator(),
            enrichment=EnrichmentLookup(self.graph),
            code_index=get_index(),
            rate_cache=RateTableCache(),
            coverage=_coverage_service(),
            version_writer=LiveVersionRecordWriter(store=version_store),
            snapshot_reader=LiveSnapshotReader(store=version_store, facts_stamp=EVERY_FACTS_ROW),
            head_store=LiveHeadStore(store=version_store, now=self.clock),
            head_recheck_interval=_RECHECK,
            head_max_age=_MAX_AGE,
            now=self.clock,
        )
        self.stored: StoredDefinition
        self.stored, self.request = _registered(self.deps)
        self.options = MintOptions(bundle=False)
        self.resolve: Callable[[], list[MaterialisationRequest]] = lambda: [self.request]

    def serve(
        self, request: MaterialisationRequest | None = None
    ) -> tuple[Manifest, dict[str, str]]:
        """Serve a GET of the definition, returning the manifest and the call's timing labels
        and counts."""
        timings = PhaseTimings()
        with collecting(timings):
            manifest = serve_current(
                self.stored,
                resolve_requests=self.resolve if request is None else lambda: [request],
                options=self.options,
                trigger="get",
                deps=self.deps,
                trace_id=None,
            )
        fields = dict(item.split("=", 1) for item in timings.as_log_field().split())
        return manifest, fields

    def graph_reads(self) -> int:
        return sum(self.graph.calls.values())

    def reset_counts(self) -> None:
        self.transport.requests = 0
        for method in self.graph.calls:
            self.graph.calls[method] = 0

    def set_head_dependencies(self, dependencies: Mapping[str, object] | None) -> None:
        with self.version_store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.subject_head SET dependencies = %s WHERE subject_id = %s",
                (dependencies, self.stored.spec_id),
            )

    def shorten_head(self) -> None:
        """Mark the head as built while the full list of places could not be read."""
        self.set_head_dependencies({**self.head_dependencies(), "scope_unsettled": True})

    def lose_frames(self) -> None:
        """Drop every stored file, so no head answers a call."""
        with self.version_store.transaction() as tx:
            tx.execute("DELETE FROM datasets.version_artifact")

    def materialisation_runs(self) -> int:
        """The `datasets.materialisation` rows recorded for the definition."""
        with self.version_store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT count(*) AS runs FROM datasets.materialisation WHERE subject_id = %s",
                (self.stored.spec_id,),
            )
        assert row is not None
        return int(cast(int, row["runs"]))

    def head_dependencies(self) -> dict[str, object]:
        head = self.deps.head_store.read_head(self.stored.spec_id)
        assert head is not None and head.dependencies is not None
        return dict(head.dependencies)


def _cut_rig(version_store: FakeVersionRecordDatasetStore) -> _Rig:
    """`_Rig` over `test_serve_party_totals`'s flow, whose open provider side holds France and
    the DAC total, served with the totals cut, which makes a derived version over the head's base
    version."""
    rig = _Rig(version_store, dated=True)
    rig.transport = _CountingSdmx(party_totals._CSV_BODY)
    rig.graph = party_totals._graph()
    index = party_totals._code_index()
    rig.deps = replace(
        rig.deps,
        graph=rig.graph,
        sdmx=SdmxClient(base_url="https://datacommons.one.org/core/api", transport=rig.transport),
        coverage=party_totals._coverage_service(),
        code_index=index,
        enrichment=EnrichmentLookup(rig.graph),
    )
    recomputed = recompute_identity(party_totals._IDENTITY)
    rig.deps.registry.register_definition(
        identity_definition=recomputed.identity,
        schema_version=1,
        supplied_spec_id=recomputed.spec_id,
    )
    rig.stored, requests = resolve_spec_requests(spec_id=recomputed.spec_id, deps=rig.deps)
    (rig.request,) = requests
    rig.options = MintOptions(format="csv", bundle=False, without_party_totals=True)
    return rig


@pytest.fixture
def version_store() -> Generator[FakeVersionRecordDatasetStore]:
    store = FakeVersionRecordDatasetStore()
    try:
        yield store
    finally:
        store.close()


def test_a_first_serve_rebuilds_with_reason_no_head(version_store):
    rig = _Rig(version_store, dated=True)

    manifest, fields = rig.serve()

    assert manifest.trace["served_from"] == "materialise"
    assert fields["rebuild_reason"] == "no_head"
    assert int(fields["sdmx_requests"]) == rig.transport.requests > 0


def test_a_head_inside_the_recheck_window_serves_with_no_read(version_store):
    rig = _Rig(version_store, dated=True)
    rig.serve()
    rig.reset_counts()
    rig.clock.at += _RECHECK - timedelta(seconds=1)

    manifest, fields = rig.serve()

    assert manifest.trace["served_from"] == "head"
    assert "rebuild_reason" not in fields
    assert fields["sdmx_requests"] == "0"
    assert fields["graph_requests"] == "0"
    assert rig.graph_reads() == 0
    assert rig.transport.requests == 0


def test_past_the_recheck_window_an_unchanged_fingerprint_costs_one_graph_read(version_store):
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    rig.reset_counts()
    rig.clock.at += _RECHECK + timedelta(seconds=1)

    manifest, fields = rig.serve()

    assert manifest.trace["served_from"] == "head"
    assert manifest.content_version == minted.content_version
    assert "rebuild_reason" not in fields
    assert rig.graph.calls["node_arcs_many"] == 1
    assert rig.graph_reads() == 1
    assert rig.transport.requests == 0
    assert fields["sdmx_requests"] == "0"
    head = rig.deps.head_store.read_head(rig.stored.spec_id)
    assert head is not None and head.confirmed_at == rig.clock.at


def _revoke_head(rig: _Rig, content_version: str) -> None:
    """Withdraw the version alone, as a takedown whose block an operator lifted leaves it."""
    with rig.version_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, revoked_at) VALUES (%s, %s, %s, %s)",
            (rig.stored.spec_id, content_version, "error", rig.clock.at),
        )


@pytest.mark.parametrize(
    ("elapsed", "blocked", "builds"),
    [
        pytest.param(_RECHECK - timedelta(seconds=1), False, 0, id="inside-the-window"),
        pytest.param(_RECHECK + timedelta(seconds=1), False, 1, id="past-the-window"),
        pytest.param(_RECHECK + timedelta(seconds=1), True, 0, id="blocked"),
    ],
)
def test_a_revoked_head_is_not_confirmed_by_an_unchanged_source(
    version_store, elapsed: timedelta, blocked: bool, builds: int
):
    """The refresh date stays as it was. A revoked head past the recheck window rebuilds once,
    and that build starts a new window. A blocked dataset reads no source."""
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    runs = rig.materialisation_runs()
    _revoke_head(rig, minted.content_version)
    if blocked:
        block_dataset(version_store, rig.stored.spec_id)
    rig.clock.at += elapsed
    rig.reset_counts()

    for _ in range(3):
        with pytest.raises(SnapshotRevoked):
            rig.serve()

    assert rig.materialisation_runs() - runs == builds
    assert (rig.transport.requests > 0) == bool(builds)


@pytest.mark.parametrize("revoked", [False, True], ids=["readable", "revoked"])
def test_a_unit_that_only_renames_the_figures_is_built_again_for_a_readable_version_alone(
    version_store, monkeypatch, revoked: bool
):
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    runs = rig.materialisation_runs()

    def refuse(_stored, _requests):
        raise RecipeNotDeclaredError("exemplar", cause="nominal_undeclared")

    monkeypatch.setattr(current, "refuse_relabelled", refuse)
    if revoked:
        _revoke_head(rig, minted.content_version)
    rig.clock.at += _MAX_AGE + timedelta(seconds=1)

    with pytest.raises(RecipeNotDeclaredError) if revoked else nullcontext():
        rig.serve()

    assert rig.materialisation_runs() - runs == (not revoked)


@pytest.mark.parametrize("state", ["full-list", "scope-unsettled", "old-donor-membership"])
@pytest.mark.parametrize("fails", ["build", "member-read"])
@pytest.mark.parametrize("past", [_RECHECK, _MAX_AGE], ids=["window", "maximum-age"])
def test_a_failed_rebuild_of_a_revoked_head_is_tried_once_a_window(
    version_store, monkeypatch, state, fails, past
):
    """The call that tried names the failure, and the withdrawal refuses the next ones, whatever
    else would rebuild the head. A source that answers again publishes the correction."""
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    if state == "scope-unsettled":
        rig.shorten_head()
    elif state == "old-donor-membership":
        rig.set_head_dependencies(rig.head_dependencies() | {"sources": [_OLD_DAC2A_SOURCE]})
    _revoke_head(rig, minted.content_version)
    resolve, build = rig.resolve, serve.build_version
    asked: list[int] = []

    def down(*_args, **_kwargs):
        asked.append(1)
        return _graph_down()

    if fails == "build":
        monkeypatch.setattr(serve, "build_version", down)
    else:
        rig.resolve = down

    for elapsed, error in (
        (past, GraphReadError),
        (timedelta(0), SnapshotRevoked),
        (_RECHECK - timedelta(seconds=1), SnapshotRevoked),
        (timedelta(seconds=1), GraphReadError),
        (timedelta(0), SnapshotRevoked),
    ):
        rig.clock.at += elapsed
        with pytest.raises(error):
            rig.serve()
    assert len(asked) == 2

    rig.resolve = resolve
    monkeypatch.setattr(serve, "build_version", build)
    rig.transport = _CountingSdmx(_CSV_BODY.replace(*_CORRECTION))
    rig.deps = replace(
        rig.deps,
        sdmx=SdmxClient(base_url="https://datacommons.one.org/core/api", transport=rig.transport),
    )
    rig.clock.at += _RECHECK
    corrected, fields = rig.serve()
    assert corrected.content_version != minted.content_version
    assert fields["rebuild_reason"] == "revoked"


def _name_rows(rig: _Rig) -> None:
    """Take down a version of another dataset, whose rows for `_STAT_VAR` an operator names."""
    taken_down = block_dataset(rig.version_store, "spec_" + "7" * 32)
    with rig.version_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.withheld_rows (version_id, stat_var, nodes) VALUES (%s, %s, %s)",
            (taken_down, _STAT_VAR.removeprefix("dcid:"), []),
        )


def test_a_head_answers_for_a_window_after_a_build_that_read_named_rows(version_store):
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    _name_rows(rig)

    requests = []
    for elapsed in (_MAX_AGE, timedelta(0), _RECHECK):
        rig.clock.at += elapsed
        rig.reset_counts()
        assert rig.serve()[0].content_version == minted.content_version
        requests.append(rig.transport.requests)

    assert requests[0] > 0 and requests[1:] == [0, requests[0]]


def test_a_dataset_with_no_head_reads_named_rows_once_a_window(version_store):
    rig = _Rig(version_store, dated=True)
    _name_rows(rig)

    requests = []
    for elapsed in (timedelta(0), timedelta(0), _RECHECK):
        rig.clock.at += elapsed
        rig.reset_counts()
        with pytest.raises(NamedRowsRead) as refused:
            rig.serve()
        assert refused.value.content_version == "cv_" + "a" * 32
        requests.append(rig.transport.requests)

    assert requests[0] > 0 and requests[1:] == [0, requests[0]]
    assert rig.materialisation_runs() == 0
    lift_blocks(version_store)
    assert rig.serve()[0].content_version


def test_a_revoked_head_is_built_as_soon_as_the_named_rows_are_lifted(version_store):
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    _revoke_head(rig, minted.content_version)
    _name_rows(rig)
    rig.clock.at += _RECHECK
    for _ in range(2):
        with pytest.raises(NamedRowsRead):
            rig.serve()

    rig.transport = _CountingSdmx(_CSV_BODY.replace(*_CORRECTION))
    rig.deps = replace(
        rig.deps,
        sdmx=SdmxClient(base_url="https://datacommons.one.org/core/api", transport=rig.transport),
    )
    with pytest.raises(NamedRowsRead):
        rig.serve()
    assert rig.transport.requests == 0
    lift_blocks(version_store)
    assert rig.serve()[0].content_version != minted.content_version


@pytest.mark.parametrize(
    "refusal",
    [OperationBacklogFull(in_flight=1, limit=1), MintBackpressure()],
    ids=["full-queue", "full-ledger"],
)
def test_a_rebuild_of_a_revoked_head_that_never_reached_a_source_starts_no_window(
    version_store, monkeypatch, refusal
):
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    _revoke_head(rig, minted.content_version)
    before = rig.deps.head_store.read_head(rig.stored.spec_id)
    rig.clock.at += _RECHECK

    def refuse(**_kwargs):
        raise refusal

    monkeypatch.setattr(current, "submit_over_budget", refuse)
    with pytest.raises(type(refusal)):
        rig.serve()

    assert rig.deps.head_store.read_head(rig.stored.spec_id) == before


def test_a_head_minted_at_the_countries_fallback_rebuilds_past_the_recheck_window(version_store):
    """Its fingerprint matches, so without the mark a check would confirm it until its maximum
    age. The rebuild settles the scope and leaves no mark, so the next check confirms."""
    rig = _Rig(version_store, dated=True)
    rig.serve()
    rig.shorten_head()

    served = []
    for elapsed in (timedelta(seconds=1), _RECHECK, _RECHECK + timedelta(seconds=1)):
        rig.clock.at += elapsed
        manifest, fields = rig.serve()
        served.append((manifest.trace["served_from"], fields.get("rebuild_reason")))

    assert served == [("head", None), ("materialise", "scope_unsettled"), ("head", None)]
    assert "scope_unsettled" not in rig.head_dependencies()


def _fall_back(monkeypatch: pytest.MonkeyPatch, _rig: _Rig) -> None:
    """Every later build takes the countries for the full list of places."""
    build = serve.build_version

    def fallen_back(**kwargs):
        built = build(**kwargs)
        return replace(built, dependencies=replace(built.dependencies, scope_unsettled=True))

    monkeypatch.setattr(serve, "build_version", fallen_back)


def _graph_down(*_args, **_kwargs):
    raise GraphReadError("the graph did not answer", upstream_status=503)


def _fail_builds(monkeypatch: pytest.MonkeyPatch, _rig: _Rig) -> None:
    monkeypatch.setattr(serve, "build_version", _graph_down)


def _fail_member_read(_monkeypatch: pytest.MonkeyPatch, rig: _Rig) -> None:
    rig.resolve = _graph_down


def _block(_monkeypatch: pytest.MonkeyPatch, rig: _Rig) -> None:
    """A takedown of another version of the dataset blocks its builds."""
    block_dataset(rig.version_store, rig.stored.spec_id)


def _fill_the_queue(monkeypatch: pytest.MonkeyPatch, _rig: _Rig) -> None:
    def full(**_kwargs):
        raise OperationBacklogFull(in_flight=1, limit=1)

    monkeypatch.setattr(current, "submit_over_budget", full)


@pytest.mark.parametrize(
    ("short", "break_builds", "past"),
    [
        pytest.param(True, _fail_builds, _RECHECK, id="failed-repair"),
        pytest.param(True, _fail_member_read, _RECHECK, id="failed-member-read"),
        pytest.param(True, _fill_the_queue, _RECHECK, id="full-queue"),
        pytest.param(False, _fall_back, _MAX_AGE, id="fallback-over-a-full-list"),
    ],
)
def test_a_rebuild_that_cannot_better_the_head_leaves_it_and_waits_a_recheck_window(
    version_store, monkeypatch, caplog, short, break_builds, past
):
    """The stored version answers, the run is recorded nowhere, and the next try comes a window
    after this one, whatever the head's own age."""
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    if short:
        rig.shorten_head()
    break_builds(monkeypatch, rig)

    served = []
    for elapsed in (past, _RECHECK - timedelta(seconds=1), timedelta(seconds=1)):
        rig.clock.at += elapsed
        manifest, fields = rig.serve()
        assert manifest.content_version == minted.content_version
        served.append((manifest.trace["served_from"], "rebuild_reason" in fields))

    assert served == [("head", True), ("head", False), ("head", True)]
    assert rig.materialisation_runs() == 1
    # Each attempt logs how old the head it leaves is, which its confirmations hide.
    ages = [record.args[-1] for record in caplog.records if "in place" in record.msg]
    assert ages == [past.total_seconds(), (past + _RECHECK).total_seconds()]


@pytest.mark.parametrize(
    ("short", "servable", "past"),
    [
        pytest.param(True, True, _RECHECK, id="over-a-fallback"),
        pytest.param(True, False, _RECHECK, id="over-a-fallback-that-cannot-answer"),
        pytest.param(False, False, _RECHECK, id="over-a-full-list-that-cannot-answer"),
        pytest.param(False, False, _MAX_AGE, id="over-an-old-full-list-that-cannot-answer"),
    ],
)
def test_a_fallback_replaces_a_head_at_a_fallback_or_one_that_cannot_answer(
    version_store, monkeypatch, short, servable, past
):
    rig = _Rig(version_store, dated=True)
    rig.serve()
    if short:
        rig.shorten_head()
    if not servable:
        rig.lose_frames()
    _fall_back(monkeypatch, rig)
    rig.clock.at += past

    first, _ = rig.serve()
    second, _ = rig.serve()

    assert (first.trace["served_from"], second.trace["served_from"]) == ("materialise", "head")
    assert rig.materialisation_runs() == 2
    assert rig.head_dependencies()["scope_unsettled"] is True


def test_a_caller_answers_from_a_short_head_while_another_repairs_it(version_store):
    """It waits for nothing, its deadline past, and leaves the confirmation to the caller whose
    repair runs."""
    rig = _Rig(version_store, dated=True)
    rig.serve()
    rig.shorten_head()
    rig.clock.at += _RECHECK
    rig.deps = replace(rig.deps, deadline=time.monotonic())
    subject_id = rig.stored.spec_id
    before = rig.deps.head_store.read_head(subject_id)

    with rig.deps.rebuilds.turn(subject_id, deadline=None, wait_seconds=0):
        manifest, _ = rig.serve()

    assert manifest.trace["served_from"] == "head"
    assert rig.deps.head_store.read_head(subject_id) == before


def test_a_blocked_short_head_is_served_with_no_repair_until_the_block_is_lifted(
    version_store, monkeypatch
):
    rig = _Rig(version_store, dated=True)
    rig.serve()
    rig.shorten_head()
    _block(monkeypatch, rig)
    rig.clock.at += _RECHECK

    served = [rig.serve()[0].trace["served_from"]]
    runs = rig.materialisation_runs()
    lift_blocks(version_store)
    served.append(rig.serve()[0].trace["served_from"])

    assert served == ["head", "materialise"]
    assert (runs, rig.materialisation_runs()) == (1, 2)


def test_a_blocked_short_head_whose_source_changed_refuses_as_a_full_one_does(version_store):
    """A comparison that fails says nothing of the source, so the head answers for a window."""
    rig = _Rig(version_store, dated=True)
    rig.serve()
    rig.shorten_head()
    block_dataset(version_store, rig.stored.spec_id)
    rig.clock.at += _RECHECK
    resolve, rig.resolve = rig.resolve, _graph_down

    assert rig.serve()[0].trace["served_from"] == "head"

    rig.resolve = resolve
    _source_token_moved(rig)
    assert rig.serve()[0].trace["served_from"] == "head"
    rig.clock.at += _RECHECK
    with pytest.raises(BuildBlocked):
        rig.serve()
    assert rig.materialisation_runs() == 1


def test_a_blocked_short_head_whose_source_is_known_to_have_changed_keeps_refusing(version_store):
    """Neither a failed comparison, however long after the last, nor a caller whose deadline
    passes while it waits for another's forgets the change."""
    rig = _Rig(version_store, dated=True)
    rig.serve()
    rig.shorten_head()
    block_dataset(version_store, rig.stored.spec_id)
    rig.clock.at += _RECHECK
    _source_token_moved(rig)
    with pytest.raises(BuildBlocked):
        rig.serve()
    resolve, rig.resolve = rig.resolve, _graph_down
    rig.clock.at += 3 * _RECHECK

    with pytest.raises(BuildBlocked):
        rig.serve()
    rig.resolve = resolve
    with pytest.raises(BuildBlocked):
        rig.serve()

    rig.clock.at += _RECHECK
    head = rig.deps.head_store.read_head(rig.stored.spec_id)
    assert head is not None
    rig.deps = replace(rig.deps, deadline=time.monotonic())
    comparison = ("source_change", head.subject_id, head.content_version, head.confirmed_at)
    with (
        rig.deps.rebuilds.turn(comparison, deadline=None, wait_seconds=0),
        pytest.raises(BuildBlocked),
    ):
        rig.serve()


@pytest.mark.parametrize("changed", [False, True], ids=["same-source", "changed-source"])
def test_callers_of_a_blocked_short_head_share_one_comparison_a_recheck_window(
    version_store, monkeypatch, changed
):
    """The first caller's read is held until every other caller has asked, and lifting the block
    ends the wait for the next window."""
    rig = _Rig(version_store, dated=True)
    rig.serve()
    rig.shorten_head()
    _block(monkeypatch, rig)
    rig.clock.at += _RECHECK
    if changed:
        _source_token_moved(rig)
    callers = 20
    asked = threading.Barrier(callers)
    compared: list[int] = []
    build_blocked, source_change = current.build_blocked, head_freshness.source_change

    def ask_together(subject_id, *, deps):
        blocked = build_blocked(subject_id, deps=deps)
        asked.wait(timeout=10)
        return blocked

    def compare(*args, **kwargs):
        compared.append(1)
        time.sleep(0.05)
        return source_change(*args, **kwargs)

    monkeypatch.setattr(current, "build_blocked", ask_together)
    monkeypatch.setattr(head_freshness, "source_change", compare)

    def answer() -> str:
        try:
            return str(rig.serve()[0].trace["served_from"])
        except BuildBlocked:
            return "blocked"

    def answers() -> set[str]:
        with ThreadPoolExecutor(callers) as pool:
            calls = [pool.submit(copy_context().run, answer) for _ in range(callers)]
            return {call.result(timeout=20) for call in calls}

    rig.reset_counts()
    rounds, reads = [], []
    for elapsed in (timedelta(0), _RECHECK - timedelta(seconds=1), timedelta(seconds=1)):
        rig.clock.at += elapsed
        rounds.append(answers())
        reads.append((len(compared), rig.graph_reads()))

    assert rounds == [{"blocked" if changed else "head"}] * 3
    assert reads == [(1, 1), (1, 1), (2, 2)]

    monkeypatch.setattr(current, "build_blocked", build_blocked)
    lift_blocks(version_store)
    assert rig.serve()[0].trace["served_from"] == "materialise"


@pytest.mark.parametrize("fails", [False, True], ids=["finished-repair", "failed-repair"])
@pytest.mark.parametrize("own", [True, False], ids=["its-version", "another-version"])
def test_a_takedown_during_a_repair_is_read_before_the_head_answers(
    version_store, monkeypatch, own, fails
):
    """The head's own withdrawal refuses the call. A takedown of another version leaves the head
    to answer. Neither confirms it, so a repair is due as soon as the block is lifted."""
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    rig.shorten_head()
    rig.clock.at += _RECHECK
    subject_id = rig.stored.spec_id
    before = rig.deps.head_store.read_head(subject_id)
    build = serve.build_version

    def taken_down_meanwhile(**kwargs):
        if own:
            take_down(version_store, subject_id, minted.content_version)
        else:
            block_dataset(version_store, subject_id)
        return _graph_down() if fails else build(**kwargs)

    monkeypatch.setattr(serve, "build_version", taken_down_meanwhile)

    if own:
        with pytest.raises(SnapshotRevoked):
            rig.serve()
    else:
        assert rig.serve()[0].content_version == minted.content_version
    assert before is not None
    assert rig.deps.head_store.read_head(subject_id) == replace(before, revoked=own)
    assert rig.materialisation_runs() == 1


@pytest.mark.parametrize("state", ["short", "blocked", "revoked"])
def test_a_mint_queues_one_repair_of_a_short_head_or_rebuild_of_a_revoked_one_a_window(
    version_store, monkeypatch, state
):
    """A short head answers meanwhile, and queues nothing under a block. A revoked one answers
    the operation, whose failed row does not restart inside the window."""
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    if state == "revoked":
        _revoke_head(rig, minted.content_version)
    else:
        rig.shorten_head()
    if state == "blocked":
        _block(monkeypatch, rig)
    rig.clock.at += _RECHECK
    operations = LiveOperationStore(store=FakeOperationDatasetStore(clock=rig.clock))
    for module in (current, spec_id):
        monkeypatch.setattr(module, "within_sync_budget", lambda _estimate, **_: False)
    tasks = FakeTaskClient()
    rig.deps = replace(
        rig.deps,
        operation_store=operations,
        task_client=tasks,
    )
    deps = SimpleNamespace(
        to_definition_deps=lambda: rig.deps,
        **{
            name: getattr(rig.deps, name)
            for name in (
                "coverage",
                "member_concurrency",
                "settings",
                "operation_store",
                "task_client",
            )
        },
    )

    def queued_by_a_mint() -> int:
        """The tasks created once the mint has answered. The worker then loses its run."""
        with pytest.raises(OperationSubmitted) if state == "revoked" else nullcontext():
            manifest = spec_id.serve_mint(
                rig.stored,
                requests=[rig.request],
                options=rig.options,
                deps=cast(MintDeps, deps),
                trace_id=None,
            )
            assert manifest.trace["served_from"] == "head"
            assert manifest.content_version == minted.content_version
        for operation_id, _ in tasks.enqueued:
            row = operations.get(operation_id)
            assert row is not None
            if row.state == "pending":
                claimed = operations.claim(
                    row.id,
                    submission_count=row.submission_count,
                    lease_seconds=60,
                    final_delivery=True,
                )
                assert claimed is not None
                operations.fail(
                    row.id,
                    attempt=claimed.attempt_count,
                    refusal_code="internal_error",
                    retryable=True,
                )
        return len(tasks.enqueued)

    queued = [queued_by_a_mint()]
    for elapsed in (_RECHECK - timedelta(seconds=1), timedelta(seconds=1)):
        rig.clock.at += elapsed
        queued.append(queued_by_a_mint())

    assert queued == ([0, 0, 0] if state == "blocked" else [1, 1, 2])


_FIRST_FAMILY = MemberFamily(digest="a" * 64, count=3)
_FIRST_STUBS = ("dcid:Stub_A",)
_RECHECK_PAST = _RECHECK + timedelta(seconds=1)
_MAX_AGE_PAST = _MAX_AGE + timedelta(seconds=1)


def _plain_rig(version_store: FakeVersionRecordDatasetStore) -> _Rig:
    return _Rig(version_store, dated=True)


_MOVED_FAMILY = MemberFamily(digest="b" * 64, count=4)


def _family_of(trace: Mapping[str, object]) -> tuple[object, object]:
    return trace["family_member_digest"], trace["family_member_count"]


@pytest.mark.parametrize(
    ("make_rig", "elapsed", "served_from", "rebuild_reason", "new_runs"),
    [
        pytest.param(_plain_rig, _RECHECK_PAST, "head", None, 0, id="recheck-confirms"),
        pytest.param(_plain_rig, _MAX_AGE_PAST, "materialise", "max_age", 1, id="max-age-rebuild"),
        pytest.param(_cut_rig, _RECHECK_PAST, "head", None, 0, id="cut-recheck-confirms"),
        pytest.param(
            _cut_rig, _MAX_AGE_PAST, "materialise", "max_age", 1, id="cut-max-age-rebuild"
        ),
    ],
)
def test_a_family_that_moves_under_the_same_bytes_is_served_while_the_record_keeps_the_first(
    version_store,
    make_rig: Callable[[FakeVersionRecordDatasetStore], _Rig],
    elapsed: timedelta,
    served_from: str,
    rebuild_reason: str | None,
    new_runs: int,
):
    """The family stays out of the fingerprint and the bytes, so a recheck confirms the head
    with no materialisation and a max-age rebuild makes the same version. Either way the head
    stores the family resolved now, every serve through it states that family, and the stored
    version keeps the first mint's, stub candidates included. A rendering that cuts party
    totals serves a derived version while the head stays on the base, and states the same
    family."""
    rig = make_rig(version_store)
    minted, _ = rig.serve(replace(rig.request, family=_FIRST_FAMILY, stub_candidates=_FIRST_STUBS))
    assert _family_of(minted.trace) == (_FIRST_FAMILY.digest, _FIRST_FAMILY.count)
    runs = rig.materialisation_runs()
    rig.clock.at += elapsed
    rig.reset_counts()

    moved = replace(rig.request, family=_MOVED_FAMILY)
    manifest, fields = rig.serve(moved)

    assert manifest.trace["served_from"] == served_from
    assert fields.get("rebuild_reason") == rebuild_reason
    assert manifest.content_version == minted.content_version
    assert rig.materialisation_runs() == runs + new_runs
    assert (rig.transport.requests > 0) == bool(new_runs)
    assert _family_of(manifest.trace) == (_MOVED_FAMILY.digest, _MOVED_FAMILY.count)
    head = rig.deps.head_store.read_head(rig.stored.spec_id)
    assert head is not None and head.family is not None
    assert head.family.stated.members == _MOVED_FAMILY
    # The cut serves a version of its own while the head stays on the base.
    assert (head.content_version != minted.content_version) == (make_rig is _cut_rig)

    rig.clock.at += timedelta(seconds=1)
    hit, _ = rig.serve(moved)
    assert hit.trace["served_from"] == "head"
    assert _family_of(hit.trace) == (_MOVED_FAMILY.digest, _MOVED_FAMILY.count)
    assert "stub_candidates" not in manifest.trace and "stub_candidates" not in hit.trace

    stored = read_snapshot_manifest(
        id=rig.stored.spec_id,
        content_version=minted.content_version,
        spec_reader=rig.deps.spec_reader,
        snapshot_reader=rig.deps.snapshot_reader,
        now=rig.clock,
        settings=rig.deps.settings,
        enrichment_digest=None,
        code_index=get_index(),
    )
    assert _family_of(stored.trace) == (_FIRST_FAMILY.digest, _FIRST_FAMILY.count)
    assert stored.trace["stub_candidates"] == list(_FIRST_STUBS)


def _graph_release_moved(_rig: _Rig) -> AbstractContextManager[object]:
    return bound_release(_redeployed())


def _catalogue_build_moved(_rig: _Rig) -> AbstractContextManager[object]:
    catalogue = current_catalogue()
    assert isinstance(catalogue, FakeCatalogue) and catalogue.build_id != "catalogue-next"
    return bound_catalogue(dataclasses.replace(catalogue, build_id="catalogue-next"))


def _code_index_moved(rig: _Rig) -> AbstractContextManager[object]:
    index = copy.copy(rig.deps.code_index)
    index.stamp = dataclasses.replace(index.stamp, content_hash="code-index-next")
    rig.deps = replace(rig.deps, code_index=index)
    return nullcontext()


def _image_build_moved(rig: _Rig) -> AbstractContextManager[object]:
    rig.deps = replace(rig.deps, materialiser_build="test-build-next")
    return nullcontext()


def _confirmed_by_an_image_recording_no_family(rig: _Rig) -> AbstractContextManager[object]:
    head = rig.deps.head_store.read_head(rig.stored.spec_id)
    assert head is not None
    with rig.version_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.subject_head SET confirmed_at = %s WHERE subject_id = %s",
            (head.confirmed_at + timedelta(seconds=1), rig.stored.spec_id),
        )
    return nullcontext()


@pytest.mark.parametrize(
    "stale",
    [
        pytest.param(_code_index_moved, id="code-index-moved"),
        pytest.param(_graph_release_moved, id="release-moved"),
        pytest.param(_catalogue_build_moved, id="catalogue-build-moved"),
        pytest.param(_image_build_moved, id="build-moved"),
        pytest.param(_confirmed_by_an_image_recording_no_family, id="confirmed-without-family"),
    ],
)
def test_a_head_whose_family_does_not_describe_it_states_it_unknown_until_its_recheck(
    version_store, stale: Callable[[_Rig], AbstractContextManager[object]]
):
    """A head states its family only while it was stated at the head's own confirmation under
    the serving basis. A moved code index, graph release, catalogue build or image build, or a
    confirmation an image recording no family wrote, leaves freshness alone. Inside the window
    the head serves with no read and no materialisation and states the family unknown. Past
    the window the recheck states the family resolved now."""
    rig = _Rig(version_store, dated=True)
    rig.serve(replace(rig.request, family=_FIRST_FAMILY))
    runs = rig.materialisation_runs()
    serving = stale(rig)
    moved = replace(rig.request, family=_MOVED_FAMILY)
    rig.clock.at += timedelta(seconds=2)
    rig.reset_counts()

    with serving:
        inside, fields = rig.serve(moved)

        assert inside.trace["served_from"] == "head"
        assert "rebuild_reason" not in fields
        assert rig.materialisation_runs() == runs
        assert (rig.graph_reads(), rig.transport.requests) == (0, 0)
        assert _family_of(inside.trace) == (None, None)

        rig.clock.at += _RECHECK
        rechecked, fields = rig.serve(moved)

    assert rechecked.trace["served_from"] == "head"
    assert "rebuild_reason" not in fields
    assert rig.materialisation_runs() == runs
    assert _family_of(rechecked.trace) == (_MOVED_FAMILY.digest, _MOVED_FAMILY.count)


def _source_token_moved(rig: _Rig) -> MaterialisationRequest | None:
    rig.arcs[_PROVENANCE] = {"lastDataRefreshDate": ("2026-10-10",)}
    return None


def _member_digest_differs(rig: _Rig) -> MaterialisationRequest | None:
    rig.set_head_dependencies({**rig.head_dependencies(), "members": "sha256:other"})
    return None


def _recipe_digest_differs(rig: _Rig) -> MaterialisationRequest | None:
    rig.set_head_dependencies(
        {**rig.head_dependencies(), "recipes": [{"id": _RECIPE_ID, "digest": "sha256:stale"}]}
    )
    return None


def _window_end_moves(rig: _Rig) -> MaterialisationRequest | None:
    return replace(
        rig.request,
        window=RequestedWindow(kind="range", start_year=2015, end_year=2027, end_unstated=True),
    )


_OPEN_2026 = RequestedWindow(kind="range", start_year=2015, end_year=2026, end_unstated=True)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param(_source_token_moved, f"sources:{_PROVENANCE}", id="source-token"),
        pytest.param(_member_digest_differs, "members", id="member-digest"),
        pytest.param(_recipe_digest_differs, f"recipes:{_RECIPE_ID}", id="recipe-digest"),
        pytest.param(_window_end_moves, "window", id="window-end"),
    ],
)
def test_a_changed_fingerprint_member_rebuilds_and_names_it(
    version_store, change: Callable[[_Rig], MaterialisationRequest | None], reason: str
):
    assert recipe_dependency_fingerprint(_RECIPE_ID) is not None
    rig = _Rig(version_store, dated=True)
    opened = replace(rig.request, window=_OPEN_2026)
    rig.serve(opened)
    rig.clock.at += _RECHECK + timedelta(seconds=1)
    request = change(rig) or opened
    rig.reset_counts()

    manifest, fields = rig.serve(request)

    assert manifest.trace["served_from"] == "materialise"
    assert fields["rebuild_reason"] == reason
    assert rig.transport.requests > 0
    assert fields["sdmx_requests"] == str(rig.transport.requests)


def test_a_source_with_no_refresh_date_never_rebuilds_on_its_token(version_store):
    rig = _Rig(version_store, dated=False)
    rig.serve()
    assert rig.head_dependencies()["sources"] == [{"ref": _PROVENANCE, "token": None}]

    for _ in range(3):
        rig.clock.at += _RECHECK + timedelta(seconds=1)
        rig.reset_counts()
        manifest, fields = rig.serve()

        assert manifest.trace["served_from"] == "head"
        assert "rebuild_reason" not in fields
        assert rig.transport.requests == 0


def _import_max_age(rig: _Rig) -> timedelta:
    return timedelta(seconds=rig.deps.settings.head_imported_data_max_age_seconds)


def _role_axes_moved() -> dict[str, bytes]:
    """The bound release's `declarations` part with one role axis changed."""
    declarations = json.loads(current_release().loaded.blobs[DECLARATIONS_PART])
    role, axis = next(iter(sorted(declarations["role_axes"].items())))
    declarations["role_axes"][role] = "destination" if axis != "destination" else "origin"
    return {DECLARATIONS_PART: json.dumps(declarations).encode()}


def _part_moved(name: str) -> tuple[PartRef, ...]:
    """The bound release's parts with the part `name` given another hash."""
    parts = current_release().manifest.parts
    assert any(ref.name == name for ref in parts)
    return tuple(
        dataclasses.replace(ref, sha256="f" * 64) if ref.name == name else ref for ref in parts
    )


def _redeployed() -> Release:
    """A release of the same import from another builder and DC serving revision, its
    `declarations` text and `base_parties` part rebuilt, the code index and role axes as they
    were."""
    redeployed = release_with(
        dc_serving_revision="dc-serving-next",
        builder_code_hash="b" * 64,
        declarations_hash="d" * 64,
        parts=tuple(
            dataclasses.replace(ref, sha256="f" * 64)
            if ref.name in {DECLARATIONS_PART, "base_parties"}
            else ref
            for ref in current_release().manifest.parts
        ),
    )
    assert redeployed.release_id != current_release().release_id
    return redeployed


def _imported() -> Release:
    return release_with(import_execution_id="import-next")


def _code_index_rebuilt() -> Release:
    return release_with(parts=_part_moved(CODE_INDEX_PART))


def _role_axes_rebuilt() -> Release:
    return release_with(blobs=_role_axes_moved())


def _base_source(rig: _Rig) -> timedelta:
    """The fake catalogue lists no provenance, so the head is keyed on no import."""
    assert "imported_data" not in rig.head_dependencies()
    return _MAX_AGE


def _keyed_past_the_import_backstop(rig: _Rig) -> timedelta:
    assert rig.head_dependencies()["imported_data"] == current_release().imported_data
    return _import_max_age(rig)


def _written_before_import_keys(rig: _Rig) -> timedelta:
    dependencies = rig.head_dependencies()
    del dependencies["imported_data"]
    rig.set_head_dependencies(dependencies)
    return _MAX_AGE


@pytest.mark.parametrize(
    ("catalogue", "age_limit"),
    [
        pytest.param(None, _base_source, id="unlisted-source"),
        pytest.param(_DFO_SOURCE, _keyed_past_the_import_backstop, id="import-backstop"),
        pytest.param(_DFO_SOURCE, _written_before_import_keys, id="head-without-import"),
    ],
)
def test_a_head_older_than_the_maximum_age_rebuilds(
    version_store,
    bind_catalogue,
    catalogue: Catalogue | None,
    age_limit: Callable[[_Rig], timedelta],
):
    if catalogue is not None:
        bind_catalogue(catalogue)
    rig = _Rig(version_store, dated=True)
    rig.serve()
    rig.clock.at += age_limit(rig) + timedelta(seconds=1)
    rig.reset_counts()

    manifest, fields = rig.serve()

    assert manifest.trace["served_from"] == "materialise"
    assert fields["rebuild_reason"] == "max_age"
    assert rig.transport.requests > 0


def test_a_keyed_head_rebuilds_once_the_catalogue_lists_base_for_its_statvar(
    version_store, bind_catalogue
):
    """The catalogue is rebuilt apart from the release, so the DFO-alone test runs again when
    the head is judged, and a head keyed under a catalogue listing DFO alone rebuilds once one
    lists base Data Commons beside it."""
    bind_catalogue(_DFO_SOURCE)
    rig = _Rig(version_store, dated=True)
    rig.serve()
    assert rig.head_dependencies()["imported_data"] == current_release().imported_data
    bind_catalogue(_OVERLAP)
    rig.clock.at += _RECHECK + timedelta(seconds=1)
    rig.reset_counts()

    manifest, fields = rig.serve()

    assert manifest.trace["served_from"] == "materialise"
    assert fields["rebuild_reason"] == "imported_data"
    assert "imported_data" not in rig.head_dependencies()


def test_an_unpinned_head_over_a_statvar_base_also_holds_keeps_the_day_limit(
    version_store, bind_catalogue
):
    """Election ranks every admitted facet of an unpinned request's StatVar, so a base facet
    that gains a requested country can win it with no import of ours. The head records no
    import key, and two days on it rebuilds on age."""
    bind_catalogue(_OVERLAP)
    rig = _Rig(version_store, dated=True)
    unpinned = replace(rig.request, facet_bindings={})
    minted, _ = rig.serve(unpinned)
    assert minted.trace["served_from"] == "materialise"
    assert "imported_data" not in rig.head_dependencies()
    rig.clock.at += timedelta(days=2)
    rig.reset_counts()

    manifest, fields = rig.serve(unpinned)

    assert manifest.trace["served_from"] == "materialise"
    assert fields["rebuild_reason"] == "max_age"


@pytest.mark.parametrize(
    "release", [current_release, _redeployed], ids=["same-release", "redeployed-release"]
)
def test_a_head_keyed_on_the_bound_import_serves_past_the_maximum_age(
    version_store, bind_catalogue, release: Callable[[], Release]
):
    bind_catalogue(_DFO_SOURCE)
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    assert rig.head_dependencies()["imported_data"] == current_release().imported_data
    rig.clock.at += _import_max_age(rig) - timedelta(seconds=1)
    rig.reset_counts()

    with bound_release(release()):
        manifest, fields = rig.serve()

    assert manifest.trace["served_from"] == "head"
    assert manifest.content_version == minted.content_version
    assert "rebuild_reason" not in fields
    assert rig.transport.requests == 0


@pytest.mark.parametrize(
    "elapsed",
    [_RECHECK - timedelta(seconds=1), _MAX_AGE + timedelta(seconds=1)],
    ids=["inside-recheck-window", "past-maximum-age"],
)
@pytest.mark.parametrize(
    "release",
    [_imported, _code_index_rebuilt, _role_axes_rebuilt],
    ids=["new-import", "new-code-index", "new-role-axes"],
)
def test_a_head_keyed_on_a_replaced_import_rebuilds_and_records_the_new_one(
    version_store, bind_catalogue, elapsed: timedelta, release: Callable[[], Release]
):
    bind_catalogue(_DFO_SOURCE)
    rig = _Rig(version_store, dated=True)
    rig.serve()
    rig.clock.at += elapsed
    rig.reset_counts()

    with bound_release(release()) as published:
        manifest, fields = rig.serve()

    assert manifest.trace["served_from"] == "materialise"
    assert fields["rebuild_reason"] == "imported_data"
    assert rig.transport.requests > 0
    assert published.imported_data != current_release().imported_data
    assert rig.head_dependencies()["imported_data"] == published.imported_data


@pytest.mark.parametrize(
    ("release", "answered"),
    [(current_release, True), (_imported, False)],
    ids=["bound-import", "replaced-import"],
)
def test_a_get_past_the_window_hands_a_head_on_a_replaced_import_to_the_request(
    version_store, bind_catalogue, release: Callable[[], Release], answered: bool
):
    """`serve_stored_head` answers a stale head at once only while the bound release carries
    the import it is keyed on; a replaced import rebuilds in the request, and no check is
    submitted."""
    bind_catalogue(_DFO_SOURCE)
    rig = _Rig(version_store, dated=True)
    rig.serve()
    task_client = FakeTaskClient()
    rig.deps = replace(
        rig.deps,
        operation_store=LiveOperationStore(store=FakeOperationDatasetStore()),
        task_client=task_client,
    )
    rig.clock.at += _RECHECK + timedelta(seconds=1)

    with bound_release(release()):
        answer = serve_stored_head(
            rig.stored, deps=rig.deps, options=rig.options, trigger="get", trace_id=None
        )

    assert isinstance(answer, StoredHeadAnswer) is answered
    assert (len(task_client.enqueued) == 1) is answered


def _drop_fingerprint(rig: _Rig) -> None:
    rig.set_head_dependencies(None)


def _name_a_run_of_another_version(rig: _Rig) -> None:
    """The head's run produced another version, as when a writer moved `content_version`
    without naming its run."""
    with rig.version_store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record "
            "(subject_id, subject_kind, content_version, schema_version, immutable_body, "
            "recorded_at) VALUES (%s, %s, %s, %s, %s, %s)",
            (rig.stored.spec_id, "spec", "cv-other", 1, {}, _START),
        )
        tx.execute(
            "UPDATE datasets.materialisation SET content_version = %s WHERE id = "
            "(SELECT materialisation_id FROM datasets.subject_head WHERE subject_id = %s)",
            ("cv-other", rig.stored.spec_id),
        )


@pytest.mark.parametrize(
    "lose_fingerprint",
    [_drop_fingerprint, _name_a_run_of_another_version],
    ids=["no-dependencies", "run-of-another-version"],
)
def test_a_head_with_no_fingerprint_rebuilds_once(version_store, lose_fingerprint):
    rig = _Rig(version_store, dated=True)
    rig.serve()
    lose_fingerprint(rig)
    rig.clock.at += _RECHECK + timedelta(seconds=1)

    rebuilt, rebuilt_fields = rig.serve()
    rig.clock.at += _RECHECK + timedelta(seconds=1)
    rig.reset_counts()
    again, again_fields = rig.serve()

    assert rebuilt.trace["served_from"] == "materialise"
    assert rebuilt_fields["rebuild_reason"] == "schema"
    assert again.trace["served_from"] == "head"
    assert "rebuild_reason" not in again_fields
    assert rig.transport.requests == 0


def test_a_refresh_date_read_is_never_served_from_a_cache_under_one_generation():
    """A source's refresh date can move while the graph generation holds still, so the
    freshness read must reach the graph each time. `node_arcs_many` sends every read, even
    with the arcs cache on and the generation unchanged, and returns the date the graph
    holds now."""
    dates = iter(("2026-10-07", "2026-10-10"))
    posted: list[object] = []

    def _respond(request: httpx.Request) -> httpx.Response:
        posted.append(request.content)
        date = next(dates)
        return httpx.Response(
            200,
            json={
                "data": {
                    _PROVENANCE: {"arcs": {"lastDataRefreshDate": {"nodes": [{"value": date}]}}}
                }
            },
        )

    client = GraphClient(
        base_url="http://fake/core/api",
        transport=httpx.MockTransport(_respond),
        generation=FakeGeneration(token="generation-1"),
        arcs_cache_size=10_000,
    )

    first = client.node_arcs_many([_PROVENANCE], properties=("lastDataRefreshDate",))
    second = client.node_arcs_many([_PROVENANCE], properties=("lastDataRefreshDate",))

    assert first[_PROVENANCE] == {"lastDataRefreshDate": ("2026-10-07",)}
    assert second[_PROVENANCE] == {"lastDataRefreshDate": ("2026-10-10",)}
    assert len(posted) == 2


def test_a_fresh_head_of_a_run_over_dac2a_without_the_donor_membership_rebuilds(version_store):
    """A head inside its recheck window whose run read DAC2a with no donor membership
    recorded read private donors' rows, so it rebuilds under `donor_membership`."""
    rig = _Rig(version_store, dated=True)
    rig.serve()
    stored = rig.head_dependencies()
    rig.set_head_dependencies({**stored, "sources": [_OLD_DAC2A_SOURCE]})

    rebuilt, fields = rig.serve()

    assert rebuilt.trace["served_from"] == "materialise"
    assert fields["rebuild_reason"] == "donor_membership"


@pytest.mark.parametrize("age", [timedelta(0), _RECHECK * 2], ids=["fresh", "past-the-window"])
def test_a_head_stored_before_its_series_was_excluded_answers_no_current_read(
    version_store, monkeypatch, age
):
    """The version recorded its variable and provenance when it was built. Once the registry
    excludes the pair, no head path serves it, the refusal of the new build reaches the caller,
    and the version still answers at its own id."""
    rig = _Rig(version_store, dated=True)
    minted, _ = rig.serve()
    rig.clock.at += age
    kwargs = {"deps": rig.deps, "options": rig.options, "trigger": "get", "trace_id": None}
    assert rig.serve()[0].trace["served_from"] == "head"
    assert isinstance(serve_stored_head(rig.stored, **kwargs), StoredHeadAnswer)

    monkeypatch.setattr(
        excluded_series, "base_series_exclusions", lambda: {_STAT_VAR: frozenset({_PROVENANCE})}
    )

    def refuse(**_kwargs):
        raise ExcludedByRegistry(variables=(_STAT_VAR,), provenances=(_PROVENANCE,))

    with monkeypatch.context() as building:
        building.setattr(serve, "build_version", refuse)
        assert not isinstance(serve_stored_head(rig.stored, **kwargs), StoredHeadAnswer)
        with pytest.raises(ExcludedByRegistry):
            rig.serve()
    stored = read_snapshot_manifest(
        id=rig.stored.spec_id,
        content_version=minted.content_version,
        spec_reader=rig.deps.spec_reader,
        snapshot_reader=rig.deps.snapshot_reader,
        now=rig.clock,
        settings=rig.deps.settings,
        enrichment_digest=None,
        code_index=get_index(),
    )
    assert stored.content_version == minted.content_version

    rebuilt, fields = rig.serve()
    assert rebuilt.trace["served_from"] == "materialise"
    assert fields["rebuild_reason"] == "excluded_series"
