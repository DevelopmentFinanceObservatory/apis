"""Build the live `FrameStore` of the share operations and its readers."""

from __future__ import annotations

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
    """`keeping` is shared with the slot pass."""

    frame_store: LiveFrameStore
    graph: OriginGraphClient
    snapshot_reader: SnapshotReader
    recipe_reader: RecipeReader
    keeping: KeepingDeps | None = None


def build_live_frame_store(
    *,
    settings: PresentationSettings,
    allowances: SharedAllowanceLedger | None,
) -> LiveFrames:
    """`allowances` is `None` for a door that never pins. On success the caller releases one pool
    borrow; failure closes it and any graph client.
    """
    connections = dataset_shared_pool()
    graph: OriginGraphClient | None = None
    try:
        store: DatasetStore = LiveDatasetStore(connections=connections)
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
            # The shorter of the two waits bounds the graph reads of a load.
            read_budget_seconds=min(
                PRESENTATION_COMPONENTS_TIMEOUT_SECONDS, PRESENTATION_FRAMES_TIMEOUT_SECONDS
            ),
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
        graph=graph,
        snapshot_reader=snapshot_reader,
        recipe_reader=recipe_reader,
        keeping=keeping,
    )
