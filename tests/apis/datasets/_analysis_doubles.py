"""Doubles for the analysis runner: a root source holding frames by version, and stores over one
SQLite-backed dataset store, so the runner publishes and writes recipes through the live SQL."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, Literal, Self

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.analysis.published import (
    record_published_frame,
    store_published_frame,
)
from dfo_apis.datasets.analysis.recipes.root_options import RootRendering, mint_options
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.analysis.runner.computing import (
    derived_facts_stamp,
)
from dfo_apis.datasets.analysis.runner.requests import (
    STORED,
    AnalysisPending,
    AnalysisStores,
    DatasetRoot,
    Latest,
    LatestAsked,
    LocatedRoot,
    ResolvedRoot,
    RootNotStored,
    SpecRoot,
    StoredHead,
)
from dfo_apis.datasets.doors.computed.publish import (
    held_stored_frame_hash,
)
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.frames.frame_build import build_frame
from tests.apis.datasets._render_inputs import ENRICHMENT, PREPARED_AT, SITE
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.stores.artifacts.conftest import FakeGCSClient

AID = "spec_" + "a" * 32
POPULATION = "spec_" + "b" * 32
AID_V1 = "cv_" + "1" * 32
AID_V2 = "cv_" + "2" * 32
POPULATION_V1 = "cv_" + "3" * 32
_STAT_VAR = "dcid:Amount_ODA"
_POPULATION_STAT_VAR = "dcid:Count_Person"


def aid_frame(
    *,
    scale: float = 1.0,
    stat_var: str = _STAT_VAR,
    years: tuple[str, ...] = ("2021", "2022"),
    recipient_years: Mapping[str, tuple[str, ...]] | None = None,
) -> Frame:
    """ODA from one donor to two recipients over 2021 and 2022, each recipient a party.
    `recipient_years` gives each named recipient its own years instead, one series per
    recipient, so the half rule's latest period differs between sets of frames."""
    if recipient_years is not None:
        return build_frame(
            role_keys=["financingRecipient", "financingRecipient_party_kind", "origin"],
            rows=[
                {
                    "stat_var": stat_var,
                    "financingRecipient": recipient,
                    "financingRecipient_party_kind": "party",
                    "origin": "country/DEU",
                    "time_period": year,
                    "value": (10.0 * (index + 1) + int(year) - 2020) * scale,
                    "unit": "USDollar",
                }
                for index, (recipient, held) in enumerate(sorted(recipient_years.items()))
                for year in held
            ],
        )
    rows = [
        {
            "stat_var": stat_var,
            "financingRecipient": recipient,
            "financingRecipient_party_kind": "party",
            "origin": donor,
            "time_period": year,
            "value": value * scale,
            "unit": "USDollar",
        }
        for recipient, donor, year, value in (
            ("country/KEN", "country/DEU", "2021", 10.0),
            ("country/KEN", "country/DEU", "2022", 12.0),
            ("country/NGA", "country/DEU", "2021", 20.0),
            ("country/NGA", "country/DEU", "2022", 30.0),
        )
        if year in years
    ]
    return build_frame(
        role_keys=["financingRecipient", "financingRecipient_party_kind", "origin"], rows=rows
    )


def population_frame(*, years: tuple[str, ...] = ("2021", "2022")) -> Frame:
    rows = [
        {
            "stat_var": _POPULATION_STAT_VAR,
            "observationAbout": place,
            "time_period": year,
            "value": value,
            "unit": "Person",
        }
        for place, year, value in (
            ("country/KEN", "2021", 50.0),
            ("country/KEN", "2022", 60.0),
            ("country/NGA", "2021", 200.0),
            ("country/NGA", "2022", 210.0),
        )
        if year in years
    ]
    return build_frame(role_keys=["observationAbout"], rows=rows)


def _options(rendering: RootRendering) -> dict[str, Any]:
    """The mint options a root of `rendering` is read with (`root_options.mint_options`), with
    no enrichment columns where `rendering` names none."""
    if rendering.columns is None:
        rendering = rendering.model_copy(update={"columns": ()})
    return mint_options(rendering)


def _record(dataset: FrameRef, options: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "frame": dataset.model_dump(),
        "dataset": dataset.model_dump(),
        "options": dict(options),
        "scope": {},
    }


class FakeRootSource:
    """Frames by `(spec_id, content_version)`, the newest version of each dataset, and the
    recipes of the stores' derived frames. `pending` names datasets whose newest version is
    still building. A root's version records its frame's rows unless `recorded_rows` is false.
    Breakdown filter values resolve through `dfo_data_tools.indexes.code_index` when it is given. Under `latest:
    "stored"` a root reads its dataset's newest version and names it as its head, with the
    dataset's `freshness`, `current` by default. A root names the datasets its rows come from
    as `datasets` lists them for its spec, and none known without `datasets`. Every resolve is
    recorded."""

    def __init__(
        self,
        *,
        frames: Mapping[tuple[str, str], Frame],
        newest: Mapping[str, str],
        recipes: LiveRecipeStore | None = None,
        pending: Mapping[str, str] | None = None,
        recorded_rows: bool = True,
        code_index: CodeIndex | None = None,
        freshness: Mapping[str, Literal["current", "pending", "stale"]] | None = None,
        datasets: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.code_index = code_index
        self.datasets = None if datasets is None else dict(datasets)
        self.freshness = dict(freshness or {})
        self.frames = dict(frames)
        self.recorded_rows = recorded_rows
        self.newest = dict(newest)
        self.recipes = recipes
        self.pending = dict(pending or {})
        self.resolved: list[tuple[str, str | None, bool]] = []
        self.reads = 0
        # The versions a run reads in place of its heads (`LiveRootSource.versions`): none,
        # since this source reads `newest` on every resolve.
        self.versions: Mapping[str, str] = {}

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
    ) -> ResolvedRoot:
        """`root` at its version, read as it is: the planner's path words imply no sum here,
        which `analysis_roots.LiveRootSource` reads."""
        given = root.content_version if isinstance(root, DatasetRoot) else None
        self.resolved.append((root.spec_id, given, latest))
        if root.spec_id in self.pending and (latest or given is None):
            raise AnalysisPending(operations=(self.pending[root.spec_id],), retry_after_s=2.0)
        content_version = given if given is not None and not latest else self.newest[root.spec_id]
        if (root.spec_id, content_version) not in self.frames:
            raise RootNotStored(
                spec_id=root.spec_id, content_version=content_version, reason="not held"
            )
        dataset = FrameRef(spec_id=root.spec_id, content_version=content_version)
        options = _options(root.rendering)
        frame = self.frames[(root.spec_id, content_version)]
        head = (
            StoredHead(
                spec_id=root.spec_id,
                content_version=content_version,
                freshness=self.freshness.get(root.spec_id, "current"),
            )
            if latest == STORED
            else None
        )
        return ResolvedRoot(
            frame=dataset,
            dataset=dataset,
            record=_record(dataset, options),
            rendering=options,
            rows=frame.num_rows if self.recorded_rows else None,
            head=head,
            datasets=None if self.datasets is None else self.datasets.get(root.spec_id, ()),
        )

    def locate(self, root: ResolvedRoot) -> LocatedRoot:
        """`root` as it is. The frames are held in memory."""
        return LocatedRoot.of(root)

    def read(self, root: LocatedRoot) -> Frame:
        self.reads += 1
        return self.frames[(root.dataset.spec_id, root.dataset.content_version)]

    def recipe(self, *, spec_id: str, content_version: str) -> Mapping[str, Any] | None:
        if self.recipes is None:
            return None
        record = self.recipes.read_recipe(spec_id=spec_id, content_version=content_version)
        return None if record is None else record.body

    def is_ratio(self, _unit: UnitCell) -> bool:
        return False

    def rules(self) -> None:
        return None


class CellRules:
    """The rules of a source that knows no more of its frames than their cells state."""

    latest_asked: LatestAsked | None = None

    def rules(self) -> Self:
        return self

    def input_refused(self, _frame: Frame, _tree: Mapping[str, Any]) -> None:
        return None

    def of_root(self, _content_version: str) -> None:
        return None

    def after(self, _op_spec: Any, _known_by_slot: Mapping[str, object], *, name: str) -> None:
        return None

    def compared_unit(self, unit: UnitCell | None, known: object) -> ComparedUnit:
        return ComparedUnit(key=unit)

    def zero_years(self, _tree: Mapping[str, Any]) -> None:
        return None


class CarryingRootSource(FakeRootSource):
    """`FakeRootSource` whose roots carry `carried`, the facts their renderings' links state
    (`ResolvedRoot.carried`), as after a refill stored them. `None`, the default, states
    none."""

    carried: CarriedFacts | None = None

    def resolve(
        self,
        root: SpecRoot | DatasetRoot,
        *,
        latest: Latest,
        trace_id: str | None,
        path_words: frozenset[str] | None = None,
    ) -> ResolvedRoot:
        resolved = super().resolve(root, latest=latest, trace_id=trace_id, path_words=path_words)
        return dataclasses.replace(resolved, carried=self.carried)


class Stores:
    """The runner's stores over `store`, one SQLite-backed dataset store by default."""

    def __init__(self, store: Any = None) -> None:
        self.store = FakeVersionRecordDatasetStore() if store is None else store
        self.now = datetime(2026, 10, 28, tzinfo=UTC)
        self.gcs = FakeGCSClient()
        self.artifact_store = LiveArtifactStore(
            buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
            inventory=LiveArtifactInventory(store=self.store, now=lambda: self.now),
            client=self.gcs,
            now=lambda: self.now,
        )
        self.snapshot_reader = LiveSnapshotReader(store=self.store, facts_stamp=EVERY_FACTS_ROW)
        self.version_writer = LiveVersionRecordWriter(store=self.store, now=lambda: self.now)
        self.recipe_store = LiveRecipeStore(store=self.store, now=lambda: self.now)

    def analysis(self) -> AnalysisStores:
        return AnalysisStores(
            snapshot_reader=self.snapshot_reader,
            version_writer=self.version_writer,
            artifact_store=self.artifact_store,
            recipe_store=self.recipe_store,
            enrichment=ENRICHMENT,
            site=SITE,
            now=lambda: self.now,
            ledger=None,
            facts_stamp=derived_facts_stamp(serving_facts_stamp(get_index())),
        )

    def version_count(self) -> int:
        with self.store.transaction() as tx:
            row = tx.fetch_one("SELECT COUNT(*) AS n FROM datasets.version_record", ())
        assert row is not None
        return int(row["n"])  # ty: ignore[invalid-argument-type] -- the fake returns an int


def record_frame(
    stores: Stores,
    *,
    spec_id: str,
    content_version: str,
    frame: Frame,
    inputs: Sequence[str] = (AID_V1,),
) -> None:
    """Store `frame` as the canonical frame and frame file of `spec_id` at `content_version`,
    computed from the versions `inputs`, and record the version, as a publish does
    (`doors.publish.publish_frame`)."""
    stored = store_published_frame(
        frame=frame,
        spec_id=spec_id,
        content_version=content_version,
        artifact_store=stores.artifact_store,
        site=SITE,
        prepared_at=PREPARED_AT,
    )
    record_published_frame(
        stored,
        input_content_versions=list(inputs),
        snapshot_reader=stores.snapshot_reader,
        version_writer=stores.version_writer,
        stored_frame_hash=held_stored_frame_hash(
            ledger=None, wait_seconds=0.0, artifact_store=stores.artifact_store, now=PREPARED_AT
        ),
    )


def source(stores: Stores, **overrides: Any) -> FakeRootSource:
    """A source holding two versions of the aid dataset and one of population."""
    defaults: dict[str, Any] = {
        "frames": {
            (AID, AID_V1): aid_frame(),
            (AID, AID_V2): aid_frame(scale=2.0),
            (POPULATION, POPULATION_V1): population_frame(),
        },
        "newest": {AID: AID_V2, POPULATION: POPULATION_V1},
        "recipes": stores.recipe_store,
    }
    defaults.update(overrides)
    return FakeRootSource(**defaults)


def dataset(spec_id: str, content_version: str) -> dict[str, str]:
    return {"spec_id": spec_id, "content_version": content_version}


def step(verb: str, data: object, other: object | None = None, **arguments: object) -> dict:
    inputs: dict[str, object] = {"data": data}
    if other is not None:
        inputs["other"] = other
    return {"verb": verb, "arguments": arguments, "inputs": inputs}


def ref_of(*members: tuple[str, str]) -> dict[str, Any]:
    """A format 1 ref holding `members`, as a client saves it."""
    return {
        "format_version": 1,
        "members": [
            {
                "parts": [],
                "sentence": "A sentence.",
                "spec": {"spec_id": spec_id, "definition": {}},
                "content_version": content_version,
                "artifact": {
                    "digest": "sha256:" + "0" * 64,
                    "rendering": {"format": "parquet", "bundle": False},
                },
            }
            for spec_id, content_version in members
        ],
    }


def strip_rolling_rule(stores: Stores, *, spec_id: str, content_version: str) -> None:
    """Drop `rule` from `rolling.window_start` in the pair's stored recipe, a growth over a
    rolling window, so that entry does not parse as a `RollingRef`."""
    record = stores.recipe_store.read_recipe(spec_id=spec_id, content_version=content_version)
    assert record is not None
    recipe = copy.deepcopy(dict(record.body))
    del recipe["tree"]["op_spec"]["parameters"]["rolling"]["window_start"]["rule"]
    with stores.store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET recipe = %s "
            "WHERE subject_id = %s AND content_version = %s",
            (recipe, spec_id, content_version),
        )
