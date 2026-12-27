"""Compose the meta, components, frames, release, and shares doors into one `Surface`.
Injected stores are shared across doors. Missing stores are built in each door's lifespan.
The shares door mounts when a share store is injected or the surface builds its stores live
(no `revision_store` injected), so a surface composed over test doubles without one serves no
share route rather than reaching for a live database.

Construction resolves the pinned catalogue to compute `capability_version` from packaged data,
and loads the origin catalogue, whose snapshot each request binds. With `GRAPH_RELEASE_URI` set,
each request also binds the release service's served release, and an unreadable release fails
construction. Live stores and credentials load in door lifespans. The website's proxy answers
`429` once an IP passes its limit, 120 calls a minute on `/api/*` by default, counted in a
fixed window that every proxy instance shares in Postgres. A call whose count fails goes
through. The proxy passes `Authorization` upstream unread. A `cmp_`
or `cps_` id grants read of a draft, and the write token its create returned grants write, so the
doors do not take any session. The two render routes of `dfo_apis.presentation.doors.render` admit the
live-refresh principal the composition passes in, and refuse every caller when it passes none.
A card create or revise names its caller for the card limit, and the share routes
(`dfo_apis.presentation.shares.operations`) for the share limit. A replace or delete of a share takes
its write token. The share import route admits the principal the composition's `principals`
grants `share_import`, and refuses every caller when it passes none.

The surface maps refusals to RFC 9457 problem details through the platform `Envelope`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI

from dfo_apis.datasets.admission.allowance import SharedAllowanceLedger
from dfo_apis.datasets.admission.class_executor import build_class_executor
from dfo_apis.datasets.admission.live_refresh import LiveRefreshPrincipal
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.datasets.analysis.recipes.store import RecipeReader
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.presentation.config import PRESENTATION_FRAMES_BARE_MAX_CONCURRENCY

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
from dfo_data_tools.platform.web.doors import (
    DoorContribution,
    check_endpoint_exemplars,
    classify_by_door,
    combine_classifiers,
    endpoint_exemplars,
    flatten,
)
from dfo_data_tools.platform.wire.codes import merge_catalogues
from dfo_data_tools.release.serving.service import get_release_service

__all__ = ["presentation_surface"]

logger = logging.getLogger(__name__)


def presentation_surface(
    *,
    with_doors: bool = True,
    stored_shares: bool = False,
    revision_store: RevisionStore | None = None,
    frame_store: FrameStore | None = None,
    release_registry: ReleaseRegistry | None = None,
    snapshot_reader: SnapshotReader | None = None,
    recipe_reader: RecipeReader | None = None,
    vocabulary_source: VocabularySource | None = None,
    live_refresh: LiveRefreshPrincipal | None = None,
    share_store: ShareStore | None = None,
    allowances: SharedAllowanceLedger | None = None,
    caller_settings: CallerSettings | None = None,
    principals: Principals | None = None,
    newest_frames: NewestFrames | None = None,
    dispatch_pass: Callable[[Job], object] | None = None,
    dataset_store: DatasetStore | None = None,
    check_frame: FrameCheck | None = None,
) -> Surface:
    """Build the Presentation `Surface`. Unset stores use live dependencies. Injected stores
    are shared across doors. The pinned release supplies the surface capability version.
    With `with_doors=False`, the surface keeps that capability version. With `stored_shares`
    it also opens the shared store for the private operations.

    `live_refresh` is the caller the render routes admit. `None`, the default, refuses every
    call to them, as an empty principal does. `snapshot_reader` and `recipe_reader` are the
    Datasets records those routes accept a target frame from: version records for a dataset
    frame and recipes for a derived one. With no `frame_store` injected the components door
    builds both over the datasets pool. With one injected, a reader left out accepts no frame
    by its rule, so only the frame a revision is stored on renders. `vocabulary_source` gives
    the words cards' descriptions are composed from, and defaults to a `LiveVocabularySource`
    over the code index.

    `share_store`, `allowances` and `caller_settings` serve the share routes: the share
    records, the ledger of each caller's daily limits, and how a caller is named. The
    components door spends the same ledger's card limit when `allowances` is given or no
    `revision_store` is, except for a caller whose principal `principals` grants `publish`
    (`DatasetsBuildSettings`' by default). The share import route admits the caller
    `principals` grants `share_import`, and with no `principals` refuses every caller. The
    shares door mounts with a share store given or with no `revision_store` given, and builds
    whichever of the three is left out. `newest_frames` answers a live share slot's check for
    newer data (`dfo_apis.presentation.reads.newest_frames`); with none, every live slot serves its card's
    frame and states it stale. The frames door's bare `spec_id` route and a component create
    whose `frame_ref` names a dataset id alone resolve through it too, and refuse
    `frame_unavailable` without one. `dispatch_pass` dispatches the pass job a share write's
    settle inserts. Without one the job waits for the `recover` task. `dataset_store` is where a
    v2 answer's share reads its datasets (`dfo_apis.presentation.shares.search_parts`), the
    built frame store's when left out with no `frame_store` given.
    `check_frame` refuses the frames share slots may not show. A `revision_store` that brings no
    such check of its own needs it when the shares door mounts.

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

    doors: tuple[DoorContribution, ...] = ()
    private_shares = None
    if with_doors:
        from dfo_apis.presentation.doors.components import build_components_door
        from dfo_apis.presentation.doors.frames import build_frames_door
        from dfo_apis.presentation.doors.meta import build_meta_door
        from dfo_apis.presentation.doors.release import build_release_door

        bare_reads = build_class_executor(
            PRESENTATION_FRAMES_BARE_MAX_CONCURRENCY, "frames-bare", surface="presentation"
        )
        doors = (
            build_meta_door(
                capability_version=capability_version, catalog_version=release.catalog_version
            ),
            build_components_door(
                frame_store=frame_store,
                revision_store=revision_store,
                release_registry=effective_release_registry,
                snapshot_reader=snapshot_reader,
                recipe_reader=recipe_reader,
                vocabulary_source=vocabulary_source,
                live_refresh=live_refresh,
                allowances=allowances,
                caller=caller_settings,
                principals=principals,
                newest=newest_frames,
                bare_reads=bare_reads,
            ),
            build_frames_door(frame_store=frame_store, newest=newest_frames, bare_reads=bare_reads),
            build_release_door(release_registry=effective_release_registry),
        )
    if (with_doors or stored_shares) and (share_store is not None or revision_store is None):
        from dfo_apis.presentation.shares.operations import (
            answer_shares_enabled,
            build_shares_lifespan,
        )

        answer_shares = answer_shares_enabled()
        shared_lifespan = build_shares_lifespan(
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
            answer_shares=answer_shares,
        )
        if with_doors:
            from dfo_apis.presentation.doors.shares import share_routes

            doors = (
                *doors,
                share_routes(
                    lifespan=shared_lifespan,
                    principals=principals,
                    answer_shares=answer_shares,
                ),
            )
        else:
            private_shares = shared_lifespan

    router = flatten(doors)
    # The door whose route raised classifies first. Request validation runs before route
    # handlers, so the surface classifies it.
    classify = combine_classifiers(classify_by_door(doors), request_validation_spec)
    check_endpoint_exemplars(doors, classify)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with AsyncExitStack() as stack:
            if private_shares is not None:
                await stack.enter_async_context(private_shares(app))
            for door in doors:
                if door.lifespan is not None:
                    await stack.enter_async_context(door.lifespan(app))
            yield

    @contextmanager
    def request_scope() -> Generator[None]:
        with bound_catalogue(catalogue.snapshot()), bound_served_release(release_service):
            yield

    return Surface(
        name="presentation",
        description=(
            "Create, revise and render presentation components, publish them as shares, and "
            "read frames and the release."
        ),
        prefix="/api/presentation",
        router=router,
        capability_version=capability_version,
        codes=merge_catalogues(PRESENTATION_CODE_CATALOGUE, SHARE_CODE_CATALOGUE),
        classify=classify,
        # Every refusal body states its retry mode, the platform's defaults included.
        finish=with_retry_mode,
        exception_types=tuple(exc_type for door in doors for exc_type in door.exception_types),
        exception_exemplars=endpoint_exemplars(doors),
        lifespan=lifespan,
        registry_endpoints={
            key: endpoint for door in doors for key, endpoint in door.registry_endpoints.items()
        },
        request_scope=request_scope,
        public_paths=frozenset(path for door in doors for path in door.public_paths),
    )
