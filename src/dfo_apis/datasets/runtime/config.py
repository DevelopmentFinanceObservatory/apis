"""Datasets API settings from the environment, in two tiers: `DatasetsBuildSettings` has safe
defaults and is validated at door construction, and `DatasetsSettings`, needed only for live
clients, at app startup.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from dfo_apis.stores.artifacts.signing import SIGNED_URL_REUSE_WINDOW
from dfo_apis.stores.database.connection import ConnectionSettings
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    ARCS_CACHE_SIZE,
    LABEL_TYPE_CACHE_SIZE,
    OBS_CACHE_SIZE,
    OBS_PROPERTIES_CACHE_SIZE,
    UN_BASE_URL,
    UN_BASE_URL_ENV,
    GraphClientOptions,
)
from dfo_data_tools.indexes.statvar_members.member_groups import DEFAULT_SUBJECT_CEILING
from dfo_data_tools.materialise.run.request import DEFAULT_MEMBER_CONCURRENCY
from dfo_data_tools.platform.runtime.config import (
    CallerSettings,
    PublicSiteSettings,
    env_validation_error_message,
)

DEFAULT_OPERATION_DEADLINE_SECONDS = 33_000
DEFAULT_MATERIALISE_WAIT_SECONDS = 30
_MIB = 2**20
# Resident bytes a render from a stored frame has besides its share per row.
STORED_RENDER_BASE_BYTES = 96 * _MIB
STORED_RENDER_BYTES_PER_ROW = 160
# Bytes per row a summing groupby fold has above the frame it reads. Well above measured, as a
# margin for the splice check, the move facts buffers and wider strings.
ARROW_FOLD_BYTES_PER_ROW = 600
ARROW_FOLD_BYTES_PER_GROUP = 800
# Bytes a row of a frame-layout file is allowed when the one-holder ledger is sized, a generous
# margin over measured.
FILE_BYTES_PER_ROW = 100
# Peak bytes `read_frame1` uses per byte of the document, the document included, rounded up from
# measurements.
FRAME1_DECODE_BYTES_PER_BYTE = 10
DEFAULT_BUDGET_BYTES = 1_440 * _MIB
DEFAULT_STUDIO_RESERVE_BYTES = 480 * _MIB
DEFAULT_FLAT_CHARGE_BYTES = 480 * _MIB


def frame1_decode_fitting(flat_charge: int) -> int:
    return max(1, (flat_charge - STORED_RENDER_BASE_BYTES) // FRAME1_DECODE_BYTES_PER_BYTE)


def stored_render_bytes(
    rows: int, *, folds: bool, fold_max_rows: int, groups: int | None = None
) -> int:
    """The bytes a render of a stored frame has. The fold term stops at `fold_max_rows`, since a
    larger frame refuses before allocating.
    """
    folded = min(rows, fold_max_rows) if folds else 0
    kept = folded if groups is None else min(groups, folded)
    return (
        STORED_RENDER_BASE_BYTES
        + rows * STORED_RENDER_BYTES_PER_ROW
        + folded * ARROW_FOLD_BYTES_PER_ROW
        + kept * ARROW_FOLD_BYTES_PER_GROUP
    )


def file_fold_bytes_bound(rows: int, *, fold_max_rows: int, frame1_max_bytes: int) -> int:
    """The bytes of one holder that has a stored frame, a fold of it and a file of the version."""
    frame = max(
        stored_render_bytes(rows, folds=False, fold_max_rows=fold_max_rows),
        STORED_RENDER_BASE_BYTES + FRAME1_DECODE_BYTES_PER_BYTE * frame1_max_bytes,
    )
    folded = min(rows, fold_max_rows)
    fold = folded * (ARROW_FOLD_BYTES_PER_ROW + ARROW_FOLD_BYTES_PER_GROUP)
    return frame + fold + rows * FILE_BYTES_PER_ROW


def stored_render_rows_fitting(
    cap: int, *, folds: bool, fold_max_rows: int, groups: int | None = None
) -> int:
    """0 when no rows fit."""
    room = cap - STORED_RENDER_BASE_BYTES
    if not folds:
        return max(0, room // STORED_RENDER_BYTES_PER_ROW)
    folding = STORED_RENDER_BYTES_PER_ROW + ARROW_FOLD_BYTES_PER_ROW
    if groups is None:
        folding += ARROW_FOLD_BYTES_PER_GROUP
    else:
        room -= groups * ARROW_FOLD_BYTES_PER_GROUP
    if room < 0:
        return 0
    if fold_max_rows * folding > room:
        return room // folding
    rest = room - fold_max_rows * folding
    return fold_max_rows + rest // STORED_RENDER_BYTES_PER_ROW


def fold_rows_fitting(outside_cap: int) -> int:
    """For a fold keeping one group. One that keeps more fits fewer rows, and its price refuses it."""
    room = outside_cap - STORED_RENDER_BASE_BYTES - ARROW_FOLD_BYTES_PER_GROUP
    return max(1, room // (STORED_RENDER_BYTES_PER_ROW + ARROW_FOLD_BYTES_PER_ROW))


DEFAULT_FRAME1_DECODE_MAX_BYTES = frame1_decode_fitting(DEFAULT_FLAT_CHARGE_BYTES)
DEFAULT_GROUPBY_FOLD_MAX_ROWS = fold_rows_fitting(
    DEFAULT_BUDGET_BYTES - DEFAULT_STUDIO_RESERVE_BYTES
)
# Also the worker's fold ceiling. One frame at a time, its ledger must fit the 6 GiB instance beside
# the idle process (the `infra` repository), which three million rows would nearly fill.
DEFAULT_ASYNC_MAX_ROWS = 2_000_000


class DatasetsConfigError(Exception):
    """Invalid `DATASETS_*` settings and door dependency-injection conflicts."""


class WorkerFoldBelowAsyncRows(DatasetsConfigError):
    """`worker_groupby_fold_max_rows` set below `async_max_rows` in a process that folds under it."""

    def __init__(self, *, worker_fold_max_rows: int, async_max_rows: int) -> None:
        super().__init__(
            "DATASETS_WORKER_GROUPBY_FOLD_MAX_ROWS must be >= DATASETS_ASYNC_MAX_ROWS "
            f"({async_max_rows}), so the operations worker folds every summing groupby async "
            f"admission allows, got {worker_fold_max_rows}"
        )
        self.worker_fold_max_rows = worker_fold_max_rows
        self.async_max_rows = async_max_rows


class LedgerPastMemory(DatasetsConfigError):
    """A one-holder ledger past the container's memory limit, or, with `limit_bytes` `None`, a Linux
    host with no cgroup limit to check against.
    """

    def __init__(self, *, ledger_bytes: int, idle_bytes: int, limit_bytes: int | None) -> None:
        held = (
            f"the one-holder ledger ({ledger_bytes} bytes, DatasetsBuildSettings."
            f"single_holder_bytes) and the idle process ({idle_bytes} bytes, "
            "DATASETS_PROCESS_IDLE_BYTES)"
        )
        if limit_bytes is None:
            message = (
                f"{held} cannot be checked: this Linux host reads no cgroup memory limit. Set a "
                "cgroup memory limit on the container, or set "
                "DATASETS_ALLOW_LEDGER_PAST_MEMORY=1 to start anyway"
            )
        else:
            message = (
                f"{held} pass the container's memory limit ({limit_bytes} bytes). Give the "
                "instance more memory, lower DATASETS_ASYNC_MAX_ROWS, or set "
                "DATASETS_ALLOW_LEDGER_PAST_MEMORY=1 to start anyway"
            )
        super().__init__(message)
        self.ledger_bytes = ledger_bytes
        self.idle_bytes = idle_bytes
        self.limit_bytes = limit_bytes


def _set_derived(settings: BaseSettings, name: str, value: object) -> None:
    """Set outside `model_fields_set`, so a copy can tell a derived value from an environment one."""
    settings.__dict__[name] = value


class Frame1DecodeSettings(BaseSettings):
    """The frame1 decode ceiling and the flat charge it fits, read once for both surfaces:
    `DatasetsBuildSettings` extends it, and Presentation's frame store, which reads no other
    Datasets setting, reads it alone (`dfo_apis.presentation.config.PresentationSettings`), so the
    two bound a frame1 document alike.
    """

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    # Sizes the ledger's holder count. No holder reserves it: each reserves its price.
    materialise_flat_charge_bytes: int = Field(default=DEFAULT_FLAT_CHARGE_BYTES, ge=1)

    # The largest frame1 document a serving read decodes. A render's base plus the decode's peak
    # must fit the flat charge, so a larger value refuses to load.
    frame1_decode_max_bytes: int = Field(default=DEFAULT_FRAME1_DECODE_MAX_BYTES, ge=1)

    @model_validator(mode="after")
    def _derive_frame1_decode_cap(self) -> Self:
        if "frame1_decode_max_bytes" not in self.model_fields_set:
            _set_derived(
                self,
                "frame1_decode_max_bytes",
                frame1_decode_fitting(self.materialise_flat_charge_bytes),
            )
        return self

    @model_validator(mode="after")
    def _check_frame1_decode_fits_flat_charge(self) -> Self:
        most = frame1_decode_fitting(self.materialise_flat_charge_bytes)
        if self.frame1_decode_max_bytes > most:
            raise ValueError(
                f"DATASETS_FRAME1_DECODE_MAX_BYTES must be <= {most}, so its decode "
                f"({FRAME1_DECODE_BYTES_PER_BYTE} bytes a byte over a "
                f"{STORED_RENDER_BASE_BYTES}-byte base) fits "
                f"DATASETS_MATERIALISE_FLAT_CHARGE_BYTES ({self.materialise_flat_charge_bytes}), "
                f"got {self.frame1_decode_max_bytes}"
            )
        return self

    @classmethod
    def from_env(cls) -> Self:
        try:
            return cls()
        except ValidationError as exc:
            raise DatasetsConfigError(
                env_validation_error_message(exc, env_prefix="DATASETS_", settings=cls)
            ) from exc


SERVICE_ACCOUNT_EMAIL = re.compile(r"[a-z0-9._-]+@[a-z0-9.-]+\.gserviceaccount\.com")
"""Google writes service account addresses in lower case."""


class Grant(StrEnum):
    """The Datasets permissions that a first-party credential can grant."""

    publish = "publish"
    pin = "pin"
    refresh = "refresh"
    # Grants nothing, but `DATASETS_PRINCIPAL_ACCOUNTS` names it in every environment, and a missing
    # name here would stop the service starting.
    share_import = "share_import"
    verify = "verify"
    records = "records"
    component_accounts = "component_accounts"


class PrincipalSettings(BaseSettings):
    """First-party grants shared by Graph, Search, Presentation, and Datasets."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    # By email address as Google's tokens write it.
    principal_accounts: Annotated[dict[Grant, frozenset[str]], NoDecode] = Field(
        default_factory=dict
    )

    # The audience of the ID token in `x-dfo-service-token`, the apis service's URL. Empty grants
    # nothing.
    service_token_audience: str = ""

    @field_validator("principal_accounts", mode="before")
    @classmethod
    def _parse_principal_accounts(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (ValueError, RecursionError):
                raise ValueError("expected a JSON object mapping grants to accounts") from None
        return value

    @field_validator("principal_accounts")
    @classmethod
    def _check_accounts(cls, value: dict[Grant, frozenset[str]]) -> dict[Grant, frozenset[str]]:
        """Drop blank entries and refuse one no verified token could match."""
        accounts = {
            grant: frozenset(email.strip() for email in emails if email.strip())
            for grant, emails in value.items()
        }
        for email in frozenset().union(*accounts.values()):
            if not SERVICE_ACCOUNT_EMAIL.fullmatch(email):
                raise ValueError(
                    f"{email!r} is not a service account's email address, in lower case"
                )
        return accounts


class DatasetsBuildSettings(Frame1DecodeSettings, PrincipalSettings):
    """Settings with a safe default, resolved once at door-build time.
    See the module docstring for the two-tier split this is one half of.
    """

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    # Requests over either bound become queued operations.
    sync_budget_rows: int = Field(default=100_000, ge=1)
    sync_budget_requests: int = Field(default=40, ge=1)

    # Keeps worker time below roughly 300 seconds on 2 vCPU.
    async_max_rows: int = Field(default=DEFAULT_ASYNC_MAX_ROWS, ge=1)
    async_max_requests: int = Field(default=800, ge=1)

    # One SDMX client serves every mint, so mints on an instance share these.
    mint_member_max_concurrency: int = Field(default=DEFAULT_MEMBER_CONCURRENCY, ge=1)

    # The request deadline applies too, whichever is earlier.
    sdmx_timeout_seconds: int = Field(default=90, ge=1)

    # Format column caps bound width only, and CSV and Parquet have none.
    pivot_max_output_cells: int = Field(default=5_000_000, ge=1)

    # A summing groupby refuses a larger frame. A one-group fold of this many rows must fit the
    # outside class's cap, so a larger value refuses to load.
    groupby_fold_max_rows: int = Field(default=DEFAULT_GROUPBY_FOLD_MAX_ROWS, ge=1)

    # No ledger class cap bounds it. An estimate does not bound the frame, so a frame that grows
    # past the ceiling still refuses at the fold. Must not be below `async_max_rows`.
    worker_groupby_fold_max_rows: int = Field(default=DEFAULT_ASYNC_MAX_ROWS, ge=1)

    # The worker's idle resident bytes, beside which its one-holder ledger must fit the memory
    # limit.
    process_idle_bytes: int = Field(default=1_190 * _MIB, ge=0)

    allow_ledger_past_memory: bool = False

    definition_timeout_seconds: float = Field(default=120, gt=0)

    # Resident bytes above the idle process that frames alive at once may reserve, each priced from
    # records before it reads a byte. It leaves the instance room for builds that overshoot their
    # charge. Callers other than Studio get the budget less the Studio reserve, so a Studio build
    # finds its bytes.
    materialise_budget_bytes: int = Field(default=DEFAULT_BUDGET_BYTES, ge=1)
    materialise_build_charge_bytes: int = Field(default=480 * _MIB, ge=1)
    materialise_studio_reserve_bytes: int = Field(default=DEFAULT_STUDIO_RESERVE_BYTES, ge=0)
    materialise_background_cap_bytes: int = Field(default=480 * _MIB, ge=1)

    # Read from the store's variable, so a process can refuse a ledger with more holders than the
    # pool serves.
    store_pool_size: int = Field(
        default=ConnectionSettings.model_fields["pool_size"].default,
        ge=1,
        validation_alias="DATASET_STORE_POOL_SIZE",
    )

    # Also bounded by the request deadline (503).
    materialise_wait_seconds: float = Field(default=DEFAULT_MATERIALISE_WAIT_SECONDS, gt=0)

    # Counted after each derived root is expanded into its stored recipe.
    analysis_max_nodes: int = Field(default=64, ge=1)

    # Only a `join` writes more rows than its `data` side, so these two bounds cover every frame.
    analysis_max_root_rows: int = Field(default=2_000_000, ge=1)
    analysis_max_join_rows: int = Field(default=250_000, ge=1)

    # A release that predates `groupby.codes` refuses a stored root that states it, so keep this off
    # until every serving revision reads it, and turn it off before a rollback below that.
    analysis_sum_selected_codes: bool = False

    # Read by nothing in this image, but set by the deployed environment for another image.
    analysis_refuse_unmigrated_recipes: bool = False

    # Read by nothing in this image, but set by the deployed environment for another image.
    recipe_write_fence: bool = False

    # A larger set refuses `too_many_rows` (`candidate_window`). Shared with Search's resubmit.
    member_subject_ceiling: int = Field(default=DEFAULT_SUBJECT_CEILING, ge=1)

    # A walk past it answers a retryable 504.
    member_read_seconds: float = Field(default=60, gt=0)

    # New pinned copies without an account per UTC day. A repin spends none. 0 refuses all.
    pin_daily_max: int = Field(default=2_500, ge=0)

    # Open callers' shared cap, which spends `pin_daily_max` too, so pin grant holders keep the
    # rest.
    pin_open_daily_max: int = Field(default=2_000, ge=0)

    # Per caller without the pin grant, per UTC day.
    pin_daily_allowance: int = Field(default=100, ge=0)

    share_daily_allowance: int = Field(default=250, ge=0)

    # Sent as `x-graph-token` to bypass the graph WAF. Empty omits it.
    graph_token: str = Field(default="")

    operation_backlog_max: int = Field(default=20, ge=1)

    # A foreground join moves a raised background build to a new submission only with a separate
    # queue.
    tasks_background_queue: str | None = Field(
        default=None, min_length=1, validation_alias="DFO_TASKS_BACKGROUND_QUEUE"
    )

    # The deadline of one submission of an operation, not of its queue task. The default lets a
    # delivery wait behind a full backlog, with every retry. Must agree with `infra`'s queue
    # settings, which set it.
    operation_deadline_seconds: int = Field(default=DEFAULT_OPERATION_DEADLINE_SECONDS, ge=1)

    site: PublicSiteSettings = Field(default_factory=PublicSiteSettings.from_env)

    caller: CallerSettings = Field(default_factory=CallerSettings.from_env)

    @model_validator(mode="after")
    def _check_class_caps_cover_a_build(self) -> DatasetsBuildSettings:
        """Every ledger class, and a non-zero Studio reserve, must fit one build and one flat
        holder, or it would refuse each.
        """
        charges = (
            ("DATASETS_MATERIALISE_BUILD_CHARGE_BYTES", self.materialise_build_charge_bytes),
            ("DATASETS_MATERIALISE_FLAT_CHARGE_BYTES", self.materialise_flat_charge_bytes),
        )
        outside = self.materialise_budget_bytes - self.materialise_studio_reserve_bytes
        covered = [
            ("DATASETS_MATERIALISE_BUDGET_BYTES", self.materialise_budget_bytes),
            (
                "DATASETS_MATERIALISE_BUDGET_BYTES less DATASETS_MATERIALISE_STUDIO_RESERVE_BYTES",
                outside,
            ),
            ("DATASETS_MATERIALISE_BACKGROUND_CAP_BYTES", self.materialise_background_cap_bytes),
        ]
        if self.materialise_studio_reserve_bytes > 0:
            covered.append(
                (
                    "DATASETS_MATERIALISE_STUDIO_RESERVE_BYTES",
                    self.materialise_studio_reserve_bytes,
                )
            )
        for name, value in covered:
            for charge_name, charge in charges:
                if value < charge:
                    raise ValueError(
                        f"{name} must cover one charge of {charge_name} ({charge}), got {value}"
                    )
        return self

    @model_validator(mode="after")
    def _derive_fold_ceiling(self) -> DatasetsBuildSettings:
        if "groupby_fold_max_rows" not in self.model_fields_set:
            outside = self.materialise_budget_bytes - self.materialise_studio_reserve_bytes
            rows = min(DEFAULT_GROUPBY_FOLD_MAX_ROWS, fold_rows_fitting(outside))
            _set_derived(self, "groupby_fold_max_rows", rows)
        return self

    @model_validator(mode="after")
    def _check_fold_fits_outside_cap(self) -> DatasetsBuildSettings:
        """The cheapest fold at the ceiling must fit the outside cap. Dearer folds are refused by
        their price, so none asks above a class cap.
        """
        outside = self.materialise_budget_bytes - self.materialise_studio_reserve_bytes
        most = fold_rows_fitting(outside)
        if self.groupby_fold_max_rows > most:
            per_row = STORED_RENDER_BYTES_PER_ROW + ARROW_FOLD_BYTES_PER_ROW
            base = STORED_RENDER_BASE_BYTES + ARROW_FOLD_BYTES_PER_GROUP
            raise ValueError(
                f"DATASETS_GROUPBY_FOLD_MAX_ROWS must be <= {most}, so a render folding that "
                f"many rows to one group ({per_row} bytes a row over a {base}-byte base) "
                "fits DATASETS_MATERIALISE_BUDGET_BYTES less "
                f"DATASETS_MATERIALISE_STUDIO_RESERVE_BYTES ({outside}), "
                f"got {self.groupby_fold_max_rows}"
            )
        return self

    @model_validator(mode="after")
    def _derive_worker_fold_ceiling(self) -> DatasetsBuildSettings:
        """Follows `async_max_rows`, so raising it raises the worker's fold ceiling."""
        if "worker_groupby_fold_max_rows" not in self.model_fields_set:
            _set_derived(self, "worker_groupby_fold_max_rows", self.async_max_rows)
        return self

    def one_holder_fold_max_rows(self) -> int:
        """Only processes that fold under it call this, so a serving surface loads any configured
        value.

        Raises:
            WorkerFoldBelowAsyncRows: An operation admitted on its estimate could refuse at the fold.
        """
        if self.worker_groupby_fold_max_rows < self.async_max_rows:
            raise WorkerFoldBelowAsyncRows(
                worker_fold_max_rows=self.worker_groupby_fold_max_rows,
                async_max_rows=self.async_max_rows,
            )
        return self.worker_groupby_fold_max_rows

    @property
    def single_holder_bytes(self) -> int:
        """The budget of a one-holder ledger: the largest charge such a process prices, so every
        render up to `async_max_rows` rows fits.

        Raises:
            WorkerFoldBelowAsyncRows: The worker ceiling is below `async_max_rows`.
        """
        fold_max_rows = self.one_holder_fold_max_rows()
        render = stored_render_bytes(self.async_max_rows, folds=True, fold_max_rows=fold_max_rows)
        with_file = file_fold_bytes_bound(
            self.async_max_rows,
            fold_max_rows=fold_max_rows,
            frame1_max_bytes=self.frame1_decode_max_bytes,
        )
        return max(
            self.materialise_build_charge_bytes,
            self.materialise_flat_charge_bytes,
            render,
            with_file,
        )


def check_pool_covers_holders(*, holders: int, pool_size: int) -> None:
    """Two connections per holder and two more for the reads beside them.

    Raises:
        DatasetsConfigError: The pool is too small.
    """
    if holders * 2 + 2 > pool_size:
        raise DatasetsConfigError(
            f"DATASET_STORE_POOL_SIZE ({pool_size}) must be >= {holders * 2 + 2}: the ledger "
            f"admits {holders} holder(s) at once (DATASETS_MATERIALISE_BUDGET_BYTES over the "
            "smaller of DATASETS_MATERIALISE_BUILD_CHARGE_BYTES and "
            "DATASETS_MATERIALISE_FLAT_CHARGE_BYTES, and one more kept for Studio when "
            "DATASETS_MATERIALISE_STUDIO_RESERVE_BYTES is set), each holding two connections, "
            "and two more serve the reads beside them"
        )


CGROUP_MEMORY_LIMITS = (
    Path("/sys/fs/cgroup/memory.max"),
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
)
MEMINFO = Path("/proc/meminfo")
"""`MemTotal` lowers a cgroup limit, and its presence marks a Linux host."""

_CGROUP_UNLIMITED = 2**62
"""cgroup v1 reports no limit as a huge page-rounded value."""


def _cgroup_memory_limit(paths: Sequence[Path]) -> int | None:
    for path in paths:
        try:
            text = path.read_text().strip()
        except OSError:
            continue
        try:
            limit = int(text)
        except ValueError:
            continue
        if limit < _CGROUP_UNLIMITED:
            return limit
    return None


def _meminfo_total(path: Path) -> int | None:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        name, _, value = line.partition(":")
        if name == "MemTotal":
            amount, _, unit = value.strip().partition(" ")
            try:
                return int(amount) * (1024 if unit == "kB" else 1)
            except ValueError:
                return None
    return None


def container_memory_limit(
    paths: Sequence[Path] | None = None, meminfo: Path | None = None
) -> int | None:
    """The cgroup limit, lowered to `MemTotal` where smaller. `None` where no cgroup limit is
    readable, since `MemTotal` alone can be a whole host. Cloud Run reports the exact limit
    through cgroup v1.
    """
    cgroup = _cgroup_memory_limit(CGROUP_MEMORY_LIMITS if paths is None else paths)
    if cgroup is None:
        return None
    total = _meminfo_total(MEMINFO if meminfo is None else meminfo)
    return cgroup if total is None else min(cgroup, total)


def refuse_ledger_past_memory(
    settings: DatasetsBuildSettings,
    *,
    paths: Sequence[Path] | None = None,
    meminfo: Path | None = None,
) -> int | None:
    """Refuse to start a one-frame process whose ledger and idle process pass the memory limit.
    Returns the limit, or `None` where unknown, which only a host without `/proc` may start on.

    Raises:
        LedgerPastMemory: Past the limit or, on Linux, no limit, and `allow_ledger_past_memory` is off.
        WorkerFoldBelowAsyncRows: As `single_holder_bytes`.
    """
    ledger = settings.single_holder_bytes
    limit = container_memory_limit(paths, meminfo)
    if settings.allow_ledger_past_memory:
        return limit
    linux = (MEMINFO if meminfo is None else meminfo).exists()
    if (limit is None and linux) or (
        limit is not None and ledger + settings.process_idle_bytes > limit
    ):
        raise LedgerPastMemory(
            ledger_bytes=ledger, idle_bytes=settings.process_idle_bytes, limit_bytes=limit
        )
    return limit


class DatasetsSettings(BaseSettings):
    """Settings with no safe default, validated fail-fast, once, from the
    surface's `lifespan`: the graph and SDMX endpoints, and the two
    artifact-store bucket names, a live build needs for its
    `OriginGraphClient`/`SdmxClient`/`LiveArtifactStore`. `datasets_api
    .operations.task_client.TaskClientSettings`/`dfo_apis.datasets.serving.operations
    .worker_app.WorkerSettings` are this same no-safe-default tier for the
    async worker's env, read separately rather than folded in here: the
    api app (enqueuing) needs `DFO_TASKS_QUEUE` and this deployment never
    sets it on the worker app, which never enqueues anything, so a single
    settings object required by both would force an unused var onto
    whichever one doesn't read it.
    """

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    graph_base_url: str = Field(min_length=1)
    # Serves `undata/` dcids.
    un_graph_base_url: str = Field(
        default=UN_BASE_URL, min_length=1, validation_alias=UN_BASE_URL_ENV
    )
    sdmx_base_url: str = Field(min_length=1)
    artifact_bucket_working: str = Field(min_length=1)
    artifact_bucket_pinned: str = Field(min_length=1)
    # Default to Search's, since both surfaces read one graph. Zero turns a cache off.
    graph_label_type_cache_size: int = Field(default=LABEL_TYPE_CACHE_SIZE, ge=0)
    graph_arcs_cache_size: int = Field(default=ARCS_CACHE_SIZE, ge=0)
    graph_obs_properties_cache_size: int = Field(default=OBS_PROPERTIES_CACHE_SIZE, ge=0)
    graph_obs_cache_size: int = Field(default=OBS_CACHE_SIZE, ge=0)

    def graph_cache_options(self) -> GraphClientOptions:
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
                env_validation_error_message(exc, env_prefix="DATASETS_", settings=cls)
            ) from exc


# The artefact store reuses a signed URL for up to `SIGNED_URL_REUSE_WINDOW`.
DOWNLOAD_SIGNED_URL_TTL: timedelta = timedelta(minutes=5)

# Fail at import if a reused signed URL could reach a client already expired.
if DOWNLOAD_SIGNED_URL_TTL <= SIGNED_URL_REUSE_WINDOW:
    raise ValueError(
        f"DOWNLOAD_SIGNED_URL_TTL {DOWNLOAD_SIGNED_URL_TTL!r} does not outlast artifact_store."
        f"signing's {SIGNED_URL_REUSE_WINDOW!r} reuse window"
    )
