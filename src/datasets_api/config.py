"""Read Datasets API settings from the environment in two tiers.

`DatasetsBuildSettings` supplies safe defaults and validates supplied values at door construction.
Its one required value is the public website origin (`site`, a `PublicSiteSettings` from
`dfo_platform.config`), which every bundle render links to, fakes included.
`DatasetsSettings` requires graph, SDMX, and artifact-store values. It is validated once at app
startup when live clients are built. Tests can inject fakes without constructing that tier.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Annotated, Self

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from artifact_store.signing import SIGNED_URL_REUSE_WINDOW
from dataset_store.snapshot import WORKING_TIER_RETENTION
from dfo_platform.config import (
    CallerSettings,
    PublicSiteSettings,
    env_validation_error_message,
)
from materialise import DEFAULT_MEMBER_CONCURRENCY
from origin_catalogue.graph import (
    ARCS_CACHE_SIZE,
    LABEL_TYPE_CACHE_SIZE,
    OBS_CACHE_SIZE,
    OBS_PROPERTIES_CACHE_SIZE,
    UN_BASE_URL,
    UN_BASE_URL_ENV,
    GraphClientOptions,
)
from statvar_members import DEFAULT_SUBJECT_CEILING

# `DATASETS_OPERATION_DEADLINE_SECONDS` where the environment sets none, derived at
# `DatasetsBuildSettings.operation_deadline_seconds`.
DEFAULT_OPERATION_DEADLINE_SECONDS = 36_000
DEFAULT_MATERIALISE_WAIT_SECONDS = 30
# `DATASETS_GROUPBY_FOLD_MAX_ROWS` where the environment sets none, which also sizes the frame1
# document a read decodes (`render.frame1_decode_max_bytes`).
DEFAULT_GROUPBY_FOLD_MAX_ROWS = 2_000_000
# Frame rows a groupby that sums a frame folds as Arrow. A larger frame refuses over_ceiling
# (rows). The Arrow fold peaks at about 1 KiB a row above the frame it reads (505 MiB over
# spec_09ff's 488,979 rows), so a fold at this ceiling takes about 2 GiB. A frame1 document a
# read decodes is held to that memory too (`render.frame1_decode_max_bytes`). Declared once for
# `FoldCeilingSettings` and Presentation's settings (`presentation_api.config`).
GroupbyFoldMaxRows = Annotated[int, Field(default=DEFAULT_GROUPBY_FOLD_MAX_ROWS, ge=1)]


class DatasetsConfigError(Exception):
    """Invalid `DATASETS_*` settings and door dependency-injection conflicts."""


class FoldCeilingSettings(BaseSettings):
    """The fold ceiling, read once for both surfaces: `DatasetsBuildSettings` extends it, and
    Presentation's frame store, which reads no other Datasets setting, reads it alone
    (`presentation_api.config.PresentationSettings`), so the two bound a frame1 document alike.
    """

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    groupby_fold_max_rows: GroupbyFoldMaxRows

    @classmethod
    def from_env(cls) -> Self:
        """Construct settings and translate validation failures to `DatasetsConfigError`."""
        try:
            return cls()
        except ValidationError as exc:
            raise DatasetsConfigError(
                env_validation_error_message(exc, env_prefix="DATASETS_")
            ) from exc


class DatasetsBuildSettings(FoldCeilingSettings):
    """Settings with a safe default, resolved once at door-build time.
    See the module docstring for the two-tier split this is one half of.
    """

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    # Inline row/request budgets. Requests over either bound become queued operations.
    sync_budget_rows: int = Field(default=100_000, ge=1)
    sync_budget_requests: int = Field(default=40, ge=1)

    # Async row/request ceilings keep worker time below roughly 300 seconds on 2 vCPU.
    async_max_rows: int = Field(default=2_000_000, ge=1)
    async_max_requests: int = Field(default=800, ge=1)

    # Read executor threads: snapshot, observations, operations polls, members, pin, register,
    # recipe, and head hits. A same-sized semaphore refuses retryable 503 when full.
    read_max_concurrency: int = Field(default=8, ge=1)

    # Work executor threads: mints, rebuilds, publishes, and frame refreshes. Kept apart from the
    # read executor, so a queue of materialisations cannot delay a poll or a download. A
    # same-sized semaphore refuses retryable 503 when full. At most `materialise_max_concurrency`
    # of the threads that mint, rebuild or refresh hold a frame at once. A publish takes no
    # materialise permit, so every thread that runs one holds its frame as well.
    work_max_concurrency: int = Field(default=4, ge=1)

    # Concurrent SDMX member fetches per mint. The surface's one mint SDMX client allows as many
    # GETs in flight, so mints running at once on one instance share them.
    mint_member_max_concurrency: int = Field(default=DEFAULT_MEMBER_CONCURRENCY, ge=1)

    # A mint's deadline. Every SDMX, graph and metadata read of the mint takes it, and the door
    # answers timeout (504, retryable) when it passes.
    mint_timeout_seconds: float = Field(default=120, gt=0)

    # SDMX transport timeout. Each request also has a deadline, and the earlier one applies.
    sdmx_timeout_seconds: int = Field(default=90, ge=1)

    # Pivot cell limit. Format column caps bound width only, and CSV/Parquet have no width cap.
    pivot_max_output_cells: int = Field(default=5_000_000, ge=1)

    # Groupby folds the process runs at once. Permits times the fold's 2 GiB at its ceiling must
    # fit the service's fold memory, so the 4 GiB service takes one. A further collapse waits.
    groupby_fold_max_concurrency: int = Field(default=1, ge=1)

    # Summed reads a frame-layout file's move facts run at once, on permits of their own, so a
    # groupby mint never waits on the facts and the facts never wait on a mint: one that finds
    # none free within `render._FACTS_PERMIT_WAIT_S` defers the facts to the worker's refill
    # (`operations.move_facts_refill`). Each is one fold beside the mints' folds: at 2,000,000 CRS rows a
    # render with its facts peaks at 450 to 500 MB above its input, against 198 to 212 MB with
    # them off, so each permit adds about 250 to 300 MB at the fold ceiling.
    move_facts_fold_max_concurrency: int = Field(default=1, ge=1)

    # The deadline of a definition GET, `/options` call, or frame refresh, taken as a mint's is.
    # On a head hit it also covers on-demand rendering and storage.
    definition_timeout_seconds: float = Field(default=120, gt=0)

    # Materialise permits per instance. The frames alive at once across mints, rebuilds, head-hit
    # renders, file renewals and observation reads. A serve holds one from its first SDMX request
    # to its last artifact write, and a graph release swap holds every one. A publish builds its
    # frame outside them, bounded by `work_max_concurrency`. The service has 4 GiB. The default
    # of 2 stays until a load test measures resident memory per materialisation.
    materialise_max_concurrency: int = Field(default=2, ge=1)

    # Slot wait limit. The semaphore uses the earlier of this limit and the request deadline (503).
    materialise_wait_seconds: float = Field(default=DEFAULT_MATERIALISE_WAIT_SECONDS, gt=0)

    # Analysis executor threads (`datasets_api.doors.analysis`): recipe trees the runner
    # computes. A same-sized semaphore refuses retryable 503 when full. A run reads its root
    # frames, computes and stores under one materialise permit, so at most
    # `materialise_max_concurrency` runs hold frames at once across every frame path. A
    # verification leaves one thread and one materialise permit free, so settings that set
    # `verify_principal` refuse to load with either below 2.
    analysis_max_concurrency: int = Field(default=2, ge=1)

    # Analysis keying threads (`datasets_api.doors.analysis`): a run's roots resolved, its key
    # taken and its stored answer read, before it takes an analysis thread. A request waits up to
    # 5 seconds for one, four requests to a thread, so a burst of stored answers queues here and
    # meets no 503 of a busy analysis executor. A warm key reads a few rows, and a cold one can serve a root's
    # rebuild inline, so the pool stays small to bound the dataset store connections it borrows.
    analysis_key_max_concurrency: int = Field(default=4, ge=1)

    # The requests one caller (`dfo_platform.caller.resolve_caller`) may have waiting for or
    # holding a keying thread, and an analysis thread, on one instance. A request past its
    # caller's share refuses retryable 429 `caller_over_share` while other callers are admitted.
    # Unset, each is half its stage's in-flight bound, at least 1: the keying bound is
    # `analysis_key_max_concurrency` x 5 (a thread and four waiting), 20 at the defaults, so 10;
    # the analysis bound is `analysis_max_concurrency` x 5, 10 at the defaults, so 5. Half keeps
    # room for a second caller at each stage, and the defaults admit a browser's two analysis
    # requests at a time (the website's `ANALYSIS_CONCURRENCY`) and a build runner's lanes of a
    # few. Callers the service cannot name share one share.
    analysis_key_max_per_caller: int | None = Field(default=None, ge=1)
    analysis_max_per_caller: int | None = Field(default=None, ge=1)

    # A run's deadline, from admission to its answer. A run past it answers timeout (504,
    # retryable) and its thread finishes and stores its frame and answer. A retry while it runs
    # joins it (202, `Retry-After` 5), and a retry after it ends answers the stored body.
    analysis_timeout_seconds: float = Field(default=120, gt=0)

    # The most nodes one tree holds, steps and roots, after each derived root is expanded into
    # its stored recipe.
    analysis_max_nodes: int = Field(default=64, ge=1)

    # The most rows a tree's root frames hold together. Every verb but `join` writes no more
    # rows than its `data` side holds, and a `join` writes at most `analysis_max_join_rows`, so
    # the two bound every frame a run holds.
    analysis_max_root_rows: int = Field(default=2_000_000, ge=1)
    analysis_max_join_rows: int = Field(default=250_000, ge=1)

    # Whether a sum the planner infers for a root reads the codes the filters over it keep as
    # its `groupby.codes` selection (`analysis.PlannedRoot.codes`). A release before the one
    # that reads `groupby.codes` refuses a stored root rendering that states it, so this stays
    # off until every serving revision reads it, and goes off again before a rollback below
    # that release. Off, the root reads the sum of every StatVar, as the filter's answer is the
    # same either way.
    analysis_sum_selected_codes: bool = False

    # Whether a run that stores its answer refuses a derived root whose stored recipe is not at
    # the canonical form, schema version 2, and holds no root stating a scope, with retryable
    # `recipe_not_migrated` (`analysis.AnalysisBounds.refuse_unmigrated_recipes`). Off, such a
    # run reads that recipe over its recorded roots, as a computation storing nothing does, and
    # refuses a frozen one, or a scoped root, either way. It turns on only once `maintenance reference-gate` passes after every writer
    # of a version 1 recipe has stopped (deploy/README.md), and goes off again before a rollback
    # that brings such a writer back.
    analysis_refuse_unmigrated_recipes: bool = False

    # Refuse a recipe write stating schema version 1 that the write-time rewrite cannot bring
    # to version 2 (`recipe_store.LiveRecipeStore.write_fence`): the publish and recipe routes
    # answer request_invalid (400) naming its skip reasons and write nothing. Off, such a
    # recipe is stored as sent at version 1 and logged. A version 1 recipe the rewrite brings
    # to version 2 is stored either way.
    recipe_write_fence: bool = False

    # Subjects a described arm's member walk reads when its first reverse page truncates
    # without a confirmed root. The walk takes the whole filtered set up to this many and
    # confirms it by the subjects' arcs. The default, shared with Search's resubmit, covers the deepest measured
    # families (Person/count by gender, about 13,800) and bounds the read near 40 s and
    # 40 MB. A larger set refuses over_ceiling (candidate_window).
    member_subject_ceiling: int = Field(default=DEFAULT_SUBJECT_CEILING, ge=1)

    # Seconds a member walk's graph reads may run, counted from the start of resolution and
    # capped by the request's own deadline. A walk past it answers timeout (504, retryable),
    # since a retry walks again.
    member_read_seconds: float = Field(default=60, gt=0)

    # Seconds before the next GET probes facet currency again. Default 900s keeps probes below
    # upstream weekly-to-monthly release cadence.
    head_recheck_seconds: int = Field(default=900, ge=1)

    # Maximum head age before rebuilding. Catches count- and date-invariant value corrections.
    head_max_age_seconds: int = Field(default=86_400, ge=1)

    # Maximum age of a head keyed on an import (`materialise.dependencies.run_imported_data`),
    # which serves while the bound graph release carries that import and rebuilds once it
    # carries another. Bounds a Spanner edit that lands no import and a catalogue change no
    # import carries.
    head_imported_data_max_age_seconds: int = Field(default=604_800, ge=1)

    # Maximum age of a head `GET /api/datasets/{id}` serves at once past the recheck window,
    # counted from its last materialisation, while a head check runs on the worker
    # (`current.serve_stored_head`). An older head takes the checked path in the request.
    # Always greater than `head_max_age_seconds` and `head_imported_data_max_age_seconds`, so
    # the worker makes the rebuild of a head past either limit. The default is twice the
    # imported-data age, since a head check that only confirms a head leaves `materialised_at`
    # alone, and an import-keyed head would otherwise pass both limits together.
    head_serve_stale_max_age_seconds: int = Field(default=1_209_600, ge=1)

    # How long an analysis root's read of a groupby sum or party-totals cut keeps that
    # rendering in the render ahead of a new head (`datasets_api.render_ahead`): a rendering read
    # within it is rendered from the new head before a reader asks, and one read earlier is not.
    render_ahead_read_window_seconds: int = Field(default=1_209_600, ge=1)

    # The most renderings one render ahead makes from one head: the worker's after an operation
    # that materialised a version, and `datasets-maintenance render-ahead` per dataset, latest
    # read first. 0 renders nothing ahead.
    render_ahead_per_head: int = Field(default=16, ge=0)

    # The most renderings one `datasets-maintenance render-ahead` run makes across datasets.
    render_ahead_max: int = Field(default=200, ge=0)

    # How long before a read working-tier file's retention ends the read queues its renewal
    # (`datasets_api.operations.renewal`): a read root rendering's frame and file, a stored
    # analysis answer's frame file, and a file download. 0 renews nothing ahead.
    renew_margin_seconds: int = Field(default=604_800, ge=0)

    # New pinned copies the pin door and the share routes make per UTC day
    # (`datasets_api.retention_admission`), a budget spent as an allowance is
    # (`datasets_api.allowance`). A repin of an already pinned artifact and a serving-frame copy
    # spend none. 0 refuses every new pinned copy.
    pin_daily_max: int = Field(default=2_500, ge=0)

    # New pinned copies callers without the pin grant may make together per UTC day, spent with
    # `pin_daily_max` and the caller's `pin_daily_allowance` in one transaction. Their copies
    # spend `pin_daily_max` as well, so open callers leave the pin grant's holders at least
    # `pin_daily_max` minus this.
    pin_open_daily_max: int = Field(default=2_000, ge=0)

    # New pinned copies one caller without the pin grant may make per UTC day
    # (`datasets_api.allowance`), through the pin door or a share's pins
    # (`datasets_api.retention_admission`). A repin of an already pinned artifact spends none.
    pin_daily_allowance: int = Field(default=100, ge=0)

    # Shares one caller may write per UTC day (`datasets_api.allowance`).
    share_daily_allowance: int = Field(default=250, ge=0)

    # Presentation card creates and revisions one caller may write per UTC day
    # (`datasets_api.allowance`). A caller holding the publish grant spends none.
    card_daily_allowance: int = Field(default=500, ge=0)

    # Sent as `x-graph-token` to live graph/SDMX clients to bypass the graph WAF. Empty omits the
    # header.
    graph_token: str = Field(default="")

    # Proxy header naming the authenticated caller. This API enforces pin permission.
    principal_header: str = Field(default="x-dfo-principal")

    # Sole publish principal. Empty denies all. Pin uses a separate principal because pinning is
    # irreversible on this surface.
    first_party_principal: str = Field(default="")

    # Sole pin principal, independent of publish. Empty denies all.
    pin_first_party_principal: str = Field(default="")

    # Sole principal of the live-refresh routes: the frame refresh here and the Presentation
    # render routes. Read from `LIVE_REFRESH_PRINCIPAL`, the name the website and `ai` mount
    # the same secret under. Empty denies all. It opens no publish, recipe, or pin route.
    live_refresh_principal: str = Field(default="", validation_alias="live_refresh_principal")

    # Sole principal of the Presentation share import route, the website's share migration
    # job. Read from `PRESENTATION_SHARE_IMPORT_PRINCIPAL`. Empty denies all. It opens no other
    # route.
    presentation_share_import_principal: str = Field(
        default="", validation_alias="presentation_share_import_principal"
    )

    # Sole principal of verification: an analysis request with `verify` set and the
    # Presentation share sample. Read from `VERIFY_PRINCIPAL`. Empty denies all. It opens no
    # other route.
    verify_principal: str = Field(default="", validation_alias="verify_principal")

    # The queue's `max_attempts`, which `infra` sets from the queue's own `max_attempts` local
    # (3). The worker marks the operation failed on its final transient attempt. It caps the
    # runs of one submission across the queue's own retries and the worker's retry tasks.
    operation_max_attempts: int = Field(default=3, ge=1)

    # How long after a submission's first run failed transiently and released its row the
    # worker schedules the operation's next run, as a new task (`operations.worker_app`). A
    # crashed run releases nothing and waits for the queue's own backoff instead.
    operation_retry_delay_seconds: int = Field(default=60, ge=1)

    # The same delay after any later run of the submission fails, so its runs span an outage of
    # several minutes. It stays below the queue's 1,680-second backoff, so the retry task runs
    # before the queue would have redelivered.
    operation_retry_later_delay_seconds: int = Field(default=900, ge=1)

    # Maximum live pending/running rows. `create_or_get` refuses a new operation at the limit.
    operation_backlog_max: int = Field(default=20, ge=1)

    # The application's deadline for one submission of an operation, counted from its dispatch,
    # or its submission when no dispatch is recorded. A `pending` row, or a `running` row whose
    # lease has ended, that is still unfinished after it fails retryable at the next poll, a
    # delivery that arrives later fails the row without running it, and the backlog stops
    # counting the row. It says nothing about the queue's state. Cloud Tasks may still hold the
    # task. The default lets every delivery wait behind a full backlog and then run to its
    # dispatch deadline, with the backoff between deliveries and a margin. `infra` computes it
    # from the queue's own locals as
    #   attempts x (ceil(backlog_max / dispatch_concurrency) x dispatch_deadline
    #     + dispatch_deadline) + (attempts - 1) x backoff + margin
    # = 3 x (ceil(20 / 4) x 1,800 + 1,800) + 2 x 1,680 + 240 = 36,000 s.
    operation_deadline_seconds: int = Field(default=DEFAULT_OPERATION_DEADLINE_SECONDS, ge=1)

    # The website bundles link to, read from `DFO_PUBLIC_SITE_URL` (required) and
    # `DFO_SITE_DATASET_LINKS`, which the presentation surface reads too.
    site: PublicSiteSettings = Field(default_factory=PublicSiteSettings.from_env)

    # How a request's caller is named for its allowances, read from `DFO_CALLER_PRINCIPAL`,
    # `DFO_CALLER_HMAC_KEY` and `DFO_TRUSTED_PROXY_HOPS` (`dfo_platform.config.CallerSettings`).
    caller: CallerSettings = Field(default_factory=CallerSettings.from_env)

    @model_validator(mode="after")
    def _check_head_recheck_before_max_age(self) -> DatasetsBuildSettings:
        """Require the probe interval to be shorter than the maximum head age."""
        if self.head_recheck_seconds >= self.head_max_age_seconds:
            raise ValueError(
                "DATASETS_HEAD_RECHECK_SECONDS must be < DATASETS_HEAD_MAX_AGE_SECONDS "
                f"({self.head_max_age_seconds}), got {self.head_recheck_seconds}"
            )
        return self

    @model_validator(mode="after")
    def _check_verify_leaves_capacity(self) -> DatasetsBuildSettings:
        """Require two analysis threads and two materialise permits when `verify` is granted,
        since a verification leaves one of each free and could never run with one."""
        if not self.verify_principal:
            return self
        for name, value in (
            ("DATASETS_ANALYSIS_MAX_CONCURRENCY", self.analysis_max_concurrency),
            ("DATASETS_MATERIALISE_MAX_CONCURRENCY", self.materialise_max_concurrency),
        ):
            if value < 2:
                raise ValueError(
                    f"{name} must be >= 2 when VERIFY_PRINCIPAL is set, since a verification "
                    f"leaves one free, got {value}"
                )
        return self

    @model_validator(mode="after")
    def _check_serve_stale_past_max_age(self) -> DatasetsBuildSettings:
        """Require the serve-stale ceiling to exceed the maximum head age, the imported-data
        maximum age and the recheck interval."""
        floor = max(
            self.head_max_age_seconds,
            self.head_imported_data_max_age_seconds,
            self.head_recheck_seconds,
        )
        if self.head_serve_stale_max_age_seconds <= floor:
            raise ValueError(
                "DATASETS_HEAD_SERVE_STALE_MAX_AGE_SECONDS must be > "
                f"DATASETS_HEAD_MAX_AGE_SECONDS ({self.head_max_age_seconds}), "
                "DATASETS_HEAD_IMPORTED_DATA_MAX_AGE_SECONDS "
                f"({self.head_imported_data_max_age_seconds}) and "
                f"DATASETS_HEAD_RECHECK_SECONDS ({self.head_recheck_seconds}), got "
                f"{self.head_serve_stale_max_age_seconds}"
            )
        return self

    @model_validator(mode="after")
    def _check_renew_margin_inside_retention(self) -> DatasetsBuildSettings:
        """Require the renewal margin to be shorter than working-tier retention, so a file is
        not renewed at every read from the moment it is written."""
        retention = int(WORKING_TIER_RETENTION.total_seconds())
        if self.renew_margin_seconds >= retention:
            raise ValueError(
                f"DATASETS_RENEW_MARGIN_SECONDS must be < working-tier retention ({retention}), "
                f"got {self.renew_margin_seconds}"
            )
        return self


class DatasetsSettings(BaseSettings):
    """Settings with no safe default, validated fail-fast, once, from the
    surface's `lifespan`: the graph and SDMX endpoints, and the two
    artifact-store bucket names, a live mint door needs to build its
    `OriginGraphClient`/`SdmxClient`/`LiveArtifactStore`. `datasets_api
    .operations.task_client.TaskClientSettings`/`datasets_api.operations
    .worker_app.WorkerSettings` are this same no-safe-default tier for the
    async worker's env, read separately rather than folded in here: the
    api app (enqueuing) needs `DFO_TASKS_QUEUE` and this deployment never
    sets it on the worker app, which never enqueues anything, so a single
    settings object required by both would force an unused var onto
    whichever one doesn't read it.
    """

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    graph_base_url: str = Field(min_length=1)
    # The UN System Data Commons API root, which serves `undata/` dcids, read from
    # `UN_GRAPH_BASE_URL` like every other surface's.
    un_graph_base_url: str = Field(
        default=UN_BASE_URL, min_length=1, validation_alias=UN_BASE_URL_ENV
    )
    sdmx_base_url: str = Field(min_length=1)
    artifact_bucket_working: str = Field(min_length=1)
    artifact_bucket_pinned: str = Field(min_length=1)
    # Graph client cache sizes, defaulting to Search's, since both surfaces read the same graph.
    # Zero turns a cache off.
    graph_label_type_cache_size: int = Field(default=LABEL_TYPE_CACHE_SIZE, ge=0)
    graph_arcs_cache_size: int = Field(default=ARCS_CACHE_SIZE, ge=0)
    graph_obs_properties_cache_size: int = Field(default=OBS_PROPERTIES_CACHE_SIZE, ge=0)
    graph_obs_cache_size: int = Field(default=OBS_CACHE_SIZE, ge=0)

    def graph_cache_options(self) -> GraphClientOptions:
        """The cache sizes every Datasets `build_graph_client` call passes."""
        return GraphClientOptions(
            label_cache_size=self.graph_label_type_cache_size,
            type_cache_size=self.graph_label_type_cache_size,
            arcs_cache_size=self.graph_arcs_cache_size,
            obs_properties_cache_size=self.graph_obs_properties_cache_size,
            obs_cache_size=self.graph_obs_cache_size,
        )

    @classmethod
    def from_env(cls) -> DatasetsSettings:
        try:
            return cls()
        except ValidationError as exc:
            raise DatasetsConfigError(
                env_validation_error_message(exc, env_prefix="DATASETS_")
            ) from exc


# Lifetime of the signed URL a download link redirects to. The artifact store reuses a signed URL
# for up to `SIGNED_URL_REUSE_WINDOW`, so a redirect carries at least the difference.
DOWNLOAD_SIGNED_URL_TTL: timedelta = timedelta(minutes=5)

# Fail at import if a reused signed URL could reach a client already expired.
if DOWNLOAD_SIGNED_URL_TTL <= SIGNED_URL_REUSE_WINDOW:
    raise ValueError(
        f"DOWNLOAD_SIGNED_URL_TTL {DOWNLOAD_SIGNED_URL_TTL!r} does not outlast artifact_store."
        f"signing's {SIGNED_URL_REUSE_WINDOW!r} reuse window"
    )
