"""Build the live `FrameStore` shared by the components, frames and shares doors, with the
snapshot, recipe and description readers it reads through. Its pins spend from the limit
ledger the door passes (`dfo_apis.datasets.admission.retention_admission`). Beside it comes a store over the
same readers whose pins spend nothing, which the share import pins through. Both stores have
the keeping deps (`dfo_apis.datasets.serving.builds.keeping`), on the same dataset store and the
artefact store's buckets: with `DFO_V2_KEEPING` on they keep a v2 version they pin, and once any
v2 version exists they load a v2 version and release its `hold` row with the setting on or off. The render routes decide whether a target frame may stand in for a stored one from the snapshot and
recipe readers.
Each door borrows the ref-counted dataset pool independently. This function closes the pool
borrow and graph client if construction fails.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore, RecipeReader
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.versions.storage.reference_store import LiveArtifactReferenceWriter
from dfo_apis.presentation.config import (
    PRESENTATION_COMPONENTS_TIMEOUT_SECONDS,
    PRESENTATION_FRAMES_TIMEOUT_SECONDS,
    PresentationSettings,
)
from dfo_apis.presentation.frames.deps import DescriptionReader
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database.provider import close_shared_pool as close_dataset_pool
from dfo_apis.stores.database.provider import shared_pool as dataset_shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader, SnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_data_tools.indexes.origin_catalogue.serving.graph import (
    OriginGraphClient,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    build_graph_client,
)

__all__ = ["LiveFrames", "build_live_frame_store"]


@dataclass(frozen=True)
class LiveFrames:
    """A live frame store, the graph client to close at teardown, and the readers over the
    datasets pool the frame store was built on. `unmetered_frame_store` pins over the same
    readers and spends no limit or budget, for the share import; it reads no graph.
    `keeping` is what the frame stores keep v2 versions through, which the slot pass keeps
    through too."""

    frame_store: LiveFrameStore
    unmetered_frame_store: LiveFrameStore
    graph: OriginGraphClient
    snapshot_reader: SnapshotReader
    recipe_reader: RecipeReader
    keeping: KeepingDeps | None = None


def build_live_frame_store(
    *,
    settings: PresentationSettings,
    allowances: SharedAllowanceLedger | None,
    wrap_store: Callable[[DatasetStore], DatasetStore] | None = None,
) -> LiveFrames:
    """Build a frame store over the datasets pool and return it with its graph client and
    readers. Its pins spend from `allowances`, `None` for a door that never pins
    (`LiveFrameStore`). Every reader reads the pool's store through `wrap_store` when one is
    given. Success registers one pool borrow for the caller to release. Failure closes that
    borrow and any graph client already built.
    """
    connections = dataset_shared_pool()
    graph: OriginGraphClient | None = None
    try:
        store: DatasetStore = LiveDatasetStore(connections=connections)
        if wrap_store is not None:
            store = wrap_store(store)
        graph = build_graph_client(
            base_url=settings.datasets.graph_base_url,
            token=settings.graph_token,
            un_base_url=settings.datasets.un_graph_base_url,
        )
        # Presentation states no move facts, so its version reads load no facts row.
        snapshot_reader = LiveSnapshotReader(store=store, facts_stamp=NO_FACTS)
        recipe_reader = LiveRecipeStore(store=store)
        description_reader: DescriptionReader = LiveDescriptionStore(store=store)
        artifacts = LiveArtifactStore(
            buckets={
                Tier.working: settings.datasets.artifact_bucket_working,
                Tier.pinned: settings.datasets.artifact_bucket_pinned,
            },
            inventory=LiveArtifactInventory(store=store),
        )
        reference_writer = LiveArtifactReferenceWriter(store=store)
        spec_reader = LiveSpecReader(store=store)
        # A pin of a v2 version keeps it while `DFO_V2_KEEPING` is on, read per pin. A load or
        # release reads the v2 store on a v1 miss (`frame_record.resolve_frame`).
        keeping = KeepingDeps(
            store=store,
            copies=artifacts.named_copies(source=Tier.working, target=Tier.pinned),
            objects={tier: artifacts.named_objects(tier) for tier in Tier},
        )
        frame_store = LiveFrameStore(
            snapshots=snapshot_reader,
            artifacts=artifacts,
            graph=graph,
            reference_writer=reference_writer,
            spec_reader=spec_reader,
            recipe_reader=recipe_reader,
            description_reader=description_reader,
            allowances=allowances,
            # Both doors call `load()`, so the shorter wait bounds its graph reads.
            read_budget_seconds=min(
                PRESENTATION_COMPONENTS_TIMEOUT_SECONDS, PRESENTATION_FRAMES_TIMEOUT_SECONDS
            ),
            frame1_max_bytes=settings.frame1_decode_max_bytes,
            keeping=keeping,
        )
        unmetered_frame_store = LiveFrameStore(
            snapshots=snapshot_reader,
            artifacts=artifacts,
            graph=None,
            reference_writer=reference_writer,
            allowances=None,
            spec_reader=spec_reader,
            recipe_reader=recipe_reader,
            frame1_max_bytes=settings.frame1_decode_max_bytes,
            keeping=keeping,
        )
    except BaseException:
        if graph is not None:
            graph.close()
        close_dataset_pool()
        raise
    return LiveFrames(
        frame_store=frame_store,
        unmetered_frame_store=unmetered_frame_store,
        graph=graph,
        snapshot_reader=snapshot_reader,
        recipe_reader=recipe_reader,
        keeping=keeping,
    )
