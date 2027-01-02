"""The Presentation surface: the lifespan that opens the stores and executor of the share
operations. It serves no route, and the prefix stays reserved.

The lifespan opens only with a share store injected or no `revision_store` injected, so a surface
over test doubles reaches for no live database.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager

from fastapi import APIRouter
from fastapi.exceptions import RequestValidationError

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.presentation.store.revisions import FrameCheck
from dfo_apis.presentation.store.shares import ShareStore
from dfo_apis.presentation.wire.codes import PRESENTATION_CODE_CATALOGUE, SHARE_CODE_CATALOGUE
from dfo_apis.presentation.wire.refusals import request_validation_spec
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
from dfo_data_tools.platform.web.version import PLATFORM_CAPABILITY_VERSION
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
    dispatch_pass: Callable[[Job], object] | None = None,
    dataset_store: DatasetStore | None = None,
    check_frame: FrameCheck | None = None,
) -> Surface:
    """Build the Presentation `Surface`. Unset stores use live dependencies.

    An unset `GRAPH_RELEASE_URI` or an unreadable release fails startup. Without `dispatch_pass` a
    settle's pass job waits for the `recover` task. A `revision_store` with no `check_frame` needs
    it when the lifespan opens.
    """
    effective_release_registry: ReleaseRegistry = (
        release_registry if release_registry is not None else BakedReleaseRegistry()
    )
    release = effective_release_registry.pinned()
    catalogue = get_catalogue_service()
    release_service = get_release_service()
    logger.info("Presentation surface resolved catalog_version=%s", release.catalog_version)

    lifespan = None
    if share_store is not None or revision_store is None:
        from dfo_apis.presentation.shares.operations import build_shares_lifespan

        lifespan = build_shares_lifespan(
            release_registry=effective_release_registry,
            share_store=share_store,
            revision_store=revision_store,
            frame_store=frame_store,
            snapshot_reader=snapshot_reader,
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
        capability_version=PLATFORM_CAPABILITY_VERSION,
        codes=merge_catalogues(PRESENTATION_CODE_CATALOGUE, SHARE_CODE_CATALOGUE),
        classify=request_validation_spec,
        exception_types=(RequestValidationError,),
        exception_exemplars=(RequestValidationError([]),),
        lifespan=lifespan,
        request_scope=request_scope,
    )
