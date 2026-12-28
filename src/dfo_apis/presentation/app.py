"""The Presentation surface: the lifespan that opens the stores and executor the share operations
(`dfo_apis.presentation.shares.operations`) use, as one `Surface`. `/v2` serves those operations.

It serves no route. The prefix stays reserved, so a request under it answers the platform's 404.
The lifespan opens when a share store is injected or the surface builds its stores live (no
`revision_store` injected), so a surface composed over test doubles without one reaches for no
live database.

Construction resolves the pinned catalogue to compute `capability_version` from packaged data,
and loads the origin catalogue, whose snapshot each request binds. With `GRAPH_RELEASE_URI` set,
each request also binds the release service's served release, and an unreadable release fails
construction. Live stores and credentials load in the lifespan.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from fastapi import APIRouter
from fastapi.exceptions import RequestValidationError

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.serving.operations.jobs import Job

if TYPE_CHECKING:
    from dfo_apis.presentation.reads.newest_frames import NewestFrames
from dfo_apis.presentation.store.revisions import FrameCheck
from dfo_apis.presentation.store.shares import ShareStore
from dfo_apis.presentation.version import compute_presentation_capability_version
from dfo_apis.presentation.wire.codes import PRESENTATION_CODE_CATALOGUE, SHARE_CODE_CATALOGUE
from dfo_apis.presentation.wire.refusals import request_validation_spec, with_retry_mode
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.snapshot import SnapshotReader
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.ports import (
    FrameStore,
    ReleaseRegistry,
    RevisionStore,
    VocabularySource,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.web.app import Surface
from dfo_data_tools.platform.wire.codes import merge_catalogues
from dfo_data_tools.release.serving.service import get_release_service

__all__ = ["presentation_surface"]

logger = logging.getLogger(__name__)


def presentation_surface(
    *,
    revision_store: RevisionStore | None = None,
    frame_store: FrameStore | None = None,
    release_registry: ReleaseRegistry | None = None,
    snapshot_reader: SnapshotReader | None = None,
    vocabulary_source: VocabularySource | None = None,
    share_store: ShareStore | None = None,
    allowances: SharedAllowanceLedger | None = None,
    caller_settings: CallerSettings | None = None,
    newest_frames: NewestFrames | None = None,
    dispatch_pass: Callable[[Job], object] | None = None,
    dataset_store: DatasetStore | None = None,
    check_frame: FrameCheck | None = None,
) -> Surface:
    """Build the Presentation `Surface`. Unset stores use live dependencies. The pinned release
    supplies the surface capability version.

    `share_store`, `allowances` and `caller_settings` serve the share operations: the share
    records, the ledger of each caller's daily limits, and how a caller is named. The lifespan
    opens with a share store given or with no `revision_store` given, and builds whichever of
    the three is left out. `snapshot_reader` reads the version records history entries take
    their retention from. `vocabulary_source` gives the words cards' descriptions are composed
    from, and defaults to a `LiveVocabularySource` over the code index. `newest_frames` answers
    a live share slot's check for newer data (`dfo_apis.presentation.reads.newest_frames`); with
    none, every live slot serves its card's frame and states it stale. `dispatch_pass`
    dispatches the pass job a share write's settle inserts. Without one the job waits for the
    `recover` task. `dataset_store` is where a v2 answer's share reads its datasets
    (`dfo_apis.presentation.shares.search_parts`), the built frame store's when left out with no
    `frame_store` given. `check_frame` refuses the frames share slots may not show. A
    `revision_store` that brings no such check of its own needs it when the lifespan opens.

    Each request binds the origin catalogue's loaded snapshot and the release service's served
    graph release, so an unset `GRAPH_RELEASE_URI` or an unreadable release fails startup.
    """
    effective_release_registry: ReleaseRegistry = (
        release_registry if release_registry is not None else BakedReleaseRegistry()
    )
    release = effective_release_registry.pinned()
    catalogue = get_catalogue_service()
    release_service = get_release_service()
    capability_version = compute_presentation_capability_version(release=release)
    logger.info(
        "Presentation surface resolved catalog_version=%s capability_version=%s",
        release.catalog_version,
        capability_version,
    )

    lifespan = None
    if share_store is not None or revision_store is None:
        from dfo_apis.presentation.shares.operations import build_shares_lifespan

        lifespan = build_shares_lifespan(
            release_registry=effective_release_registry,
            share_store=share_store,
            revision_store=revision_store,
            frame_store=frame_store,
            snapshot_reader=snapshot_reader,
            newest=newest_frames,
            dispatch_pass=dispatch_pass,
            vocabulary_source=vocabulary_source,
            allowances=allowances,
            caller=caller_settings,
            dataset_store=dataset_store,
            check_frame=check_frame,
        )

    @contextmanager
    def request_scope() -> Generator[None]:
        with bound_catalogue(catalogue.snapshot()), bound_served_release(release_service):
            yield

    return Surface(
        name="presentation",
        description="The stores and executor of the share operations `/v2` serves.",
        prefix="/api/presentation",
        router=APIRouter(),
        capability_version=capability_version,
        codes=merge_catalogues(PRESENTATION_CODE_CATALOGUE, SHARE_CODE_CATALOGUE),
        classify=request_validation_spec,
        exception_types=(RequestValidationError,),
        exception_exemplars=(RequestValidationError([]),),
        # Every refusal body states its retry mode, the platform's defaults included.
        finish=with_retry_mode,
        lifespan=lifespan,
        request_scope=request_scope,
    )
