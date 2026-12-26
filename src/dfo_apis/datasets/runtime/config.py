"""Read Datasets API settings from the environment in two tiers.

`DatasetsBuildSettings` supplies safe defaults and validates supplied values at door construction.
Its one required value is the public website origin (`site`, a `PublicSiteSettings` from
`dfo_data_tools.platform.runtime.config`), which every bundle render links to, fakes included.
`DatasetsSettings` requires graph, SDMX, and artefact-store values. It is validated once at app
startup when live clients are built. Tests can inject fakes without constructing that tier.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from dfo_apis.stores.artifacts.signing import SIGNED_URL_REUSE_WINDOW
from dfo_apis.stores.database.connection import ConnectionSettings
from dfo_apis.stores.dataset_records.snapshot import WORKING_TIER_RETENTION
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

# `DATASETS_OPERATION_DEADLINE_SECONDS` where the environment sets none, derived at
# `DatasetsBuildSettings.operation_deadline_seconds`.
DEFAULT_OPERATION_DEADLINE_SECONDS = 36_000
DEFAULT_MATERIALISE_WAIT_SECONDS = 30
_MIB = 2**20
# The work threads Studio keeps when the outside seats are unset, and the most of the outside
# seats background mints take then (`DatasetsBuildSettings.work_outside_seats`).
_STUDIO_WORK_SEATS = 2
_BACKGROUND_WORK_SEATS = 2
# Resident bytes a render from a stored frame has, measured on Linux with the image's
# allocator settings (`pricing.stored_render_charge`): a base and a share per frame row. Head-hit
# renders of 250,000, 750,000 and 1,000,000-row canonical frames to CSV, Excel and Parquet,
# bundled or not, peaked at most at 100, 116 and 147 MiB above the idle process, against 134,
# 210 and 249 MiB at this price.
STORED_RENDER_BASE_BYTES = 96 * _MIB
STORED_RENDER_BYTES_PER_ROW = 160
# Bytes a groupby fold that sums a frame has above the frame it reads
# (`render._reshape_groupby_collapse`, `dfo_data_tools.materialise.output.groupby_codes.collapse_codes`), the fold of
# a move facts' summed read included (`pricing.facts_fold_bytes`): a share per frame row and a
# share per group its last sum keeps (`groupby.recorded_fold_groups`). The shares come from 21
# runs of `scripts/measure_fold_rss.py` on `collapse_codes` in a 6 GiB Cloud Run job with the
# production image. A render that keeps one group a row prices 160 + 600 + 800 = 1,560 bytes a
# row in all (`stored_render_bytes`), against at most 1,358 measured: a facet frame of
# 1,000,001 rows, one group a row, peaked at 1,295 MiB, and 2,000,000 rows, one group a row,
# peaked at 1,859 MiB, 975 bytes a row.
# Bytes a frame row: about 126 measured, 2,000,000 rows folded to 100 groups peaking at about
# 546 MiB. 600 keeps the one-group-a-row runs above within the price with a margin for what the
# runs did not measure: the summed read's splice check (`groupby.SpliceCheck`), the move facts
# tap's buffers, and CRS strings wider than the measured frame's.
ARROW_FOLD_BYTES_PER_ROW = 600
# Bytes a group: about 686 measured, from 2,000,000 groups against 10,000 groups at
# 2,000,000 rows.
ARROW_FOLD_BYTES_PER_GROUP = 800
# Bytes a row of a version's frame-layout Parquet file is allowed when the operations worker's
# one-holder ledger is sized to have a move facts refill, which has the file whole beside the
# stored frame and the summed read's fold (`refill_bytes_bound`). No render bounds a file's
# size, so a refill whose recorded file passes it may price past the ledger, which settles the
# link's facts as none (`operations.move_facts_refill`). The render's frame file of a CRS-like
# frame of random values over 4,000 statistical variables, 60 providers, 200 recipients and 55 years used
# 12.2 to 12.5 bytes a row at 500,000 and 2,000,000 rows; 100 is eight times that.
REFILL_FILE_BYTES_PER_ROW = 100
# Peak bytes `dfo_data_tools.materialise.output.formats.read_frame1` uses per byte of the document it decodes, the
# document included: 8.8 to 9.3 measured over 300,000-row documents of 68, 124 and 169 bytes a
# row, and 9.0 to 10.1 on Linux over 250,000 to 1,000,000-row documents of 116, rounded up.
FRAME1_DECODE_BYTES_PER_BYTE = 10
# The ledger's defaults (`DatasetsBuildSettings`): its budget, the Studio reserve, and the
# flat charge.
DEFAULT_BUDGET_BYTES = 1_440 * _MIB
DEFAULT_STUDIO_RESERVE_BYTES = 480 * _MIB
DEFAULT_FLAT_CHARGE_BYTES = 480 * _MIB


def frame1_decode_fitting(flat_charge: int) -> int:
    """The largest frame1 document whose decode, `FRAME1_DECODE_BYTES_PER_BYTE` per byte over a
    render's `STORED_RENDER_BASE_BYTES`, fits `flat_charge`, at least 1."""
    return max(1, (flat_charge - STORED_RENDER_BASE_BYTES) // FRAME1_DECODE_BYTES_PER_BYTE)


def stored_render_bytes(
    rows: int, *, folds: bool, fold_max_rows: int, groups: int | None = None
) -> int:
    """The bytes a render of a stored frame of `rows` rows has: `STORED_RENDER_BASE_BYTES`
    and `STORED_RENDER_BYTES_PER_ROW` a row, and when it `folds`, `ARROW_FOLD_BYTES_PER_ROW` a
    row for at most `fold_max_rows` rows, since a fold refuses a frame past its ceiling before
    it allocates (`render.refuse_past_fold_ceiling`), and `ARROW_FOLD_BYTES_PER_GROUP` for each
    of at most `groups` groups it keeps, one a folded row when `groups` is `None`."""
    folded = min(rows, fold_max_rows) if folds else 0
    kept = folded if groups is None else min(groups, folded)
    return (
        STORED_RENDER_BASE_BYTES
        + rows * STORED_RENDER_BYTES_PER_ROW
        + folded * ARROW_FOLD_BYTES_PER_ROW
        + kept * ARROW_FOLD_BYTES_PER_GROUP
    )


def refill_bytes_bound(rows: int, *, fold_max_rows: int, frame1_max_bytes: int) -> int:
    """The most bytes a move facts refill of a version of `rows` recorded rows prices
    (`pricing.facts_refill`) when its file has at most `REFILL_FILE_BYTES_PER_ROW` a row: the
    stored frame's read, a render's share of `rows` or a frame1 document's decode within
    `frame1_max_bytes`, whichever is larger, the summed read's fold of at most `fold_max_rows`
    rows kept one group a row, and the file."""
    frame = max(
        stored_render_bytes(rows, folds=False, fold_max_rows=fold_max_rows),
        STORED_RENDER_BASE_BYTES + FRAME1_DECODE_BYTES_PER_BYTE * frame1_max_bytes,
    )
    folded = min(rows, fold_max_rows)
    fold = folded * (ARROW_FOLD_BYTES_PER_ROW + ARROW_FOLD_BYTES_PER_GROUP)
    return frame + fold + rows * REFILL_FILE_BYTES_PER_ROW


def stored_render_rows_fitting(
    cap: int, *, folds: bool, fold_max_rows: int, groups: int | None = None
) -> int:
    """The most rows of a stored frame whose render (`stored_render_bytes`) fits `cap`, its
    fold keeping `groups` groups, or one a row when `groups` is `None`, 0 when none does."""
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
    """The most frame rows a single-group fold can fit within the `outside_cap` byte budget: `STORED_RENDER_BASE_BYTES` and
    `ARROW_FOLD_BYTES_PER_GROUP`, then `STORED_RENDER_BYTES_PER_ROW` plus
    `ARROW_FOLD_BYTES_PER_ROW` a row (`pricing.stored_render_charge`), at least 1. A fold that
    keeps more groups fits fewer rows, and its price refuses it (`pricing.render`)."""
    room = outside_cap - STORED_RENDER_BASE_BYTES - ARROW_FOLD_BYTES_PER_GROUP
    return max(1, room // (STORED_RENDER_BYTES_PER_ROW + ARROW_FOLD_BYTES_PER_ROW))


# `DATASETS_FRAME1_DECODE_MAX_BYTES` at the default flat charge, where the environment sets
# none: 40,265,318 bytes (38.4 MiB).
DEFAULT_FRAME1_DECODE_MAX_BYTES = frame1_decode_fitting(DEFAULT_FLAT_CHARGE_BYTES)
# `DATASETS_GROUPBY_FOLD_MAX_ROWS` where the environment sets none and the ledger's outside cap
# has it: the most rows a render whose fold keeps one group fits within the 960 MiB outside
# callers may have at the default budget and Studio reserve (`fold_rows_fitting`), 1,192,064.
# A fold that keeps one group a row fits 580,749 rows there, and its price refuses a larger one.
DEFAULT_GROUPBY_FOLD_MAX_ROWS = fold_rows_fitting(
    DEFAULT_BUDGET_BYTES - DEFAULT_STUDIO_RESERVE_BYTES
)
# `DATASETS_ASYNC_MAX_ROWS` where the environment sets none, and with it the operations worker's
# fold ceiling (`DatasetsBuildSettings.worker_groupby_fold_max_rows`). The worker and the
# maintenance job have one frame at a time (`ByteLedger.single`) on a 6 GiB instance (the `infra`
# repository's `infra/stacks/apis/datasets_worker.tf`). Their ledger admits the larger of a
# render of 2,000,000 rows that folds them all to one group a row and a move facts refill of
# such a version (`single_holder_bytes`). The render is 96 MiB, plus 2,000,000 rows at 160 bytes
# and 2,000,000 folded rows at 1,400, 3,071 MiB. The refill is the larger, 3,341 MiB: the stored
# frame's read at the 480 MiB a frame1 decode within the cap uses, above the render's 401 MiB
# share, 2,000,000 folded rows at 1,400 and a file of 2,000,000 rows at
# `REFILL_FILE_BYTES_PER_ROW` (`refill_bytes_bound`). The worker idles at about 1,190 MiB on dev,
# the median of its hourly fifth-percentile memory over two weeks, so the two come to 4,531 MiB
# of the instance's 6,144. At 3,000,000 rows the ledger is 4,845 MiB, 6,035 MiB with the idle
# process; past 3,068,663 rows the two pass 6 GiB.
DEFAULT_ASYNC_MAX_ROWS = 2_000_000


class DatasetsConfigError(Exception):
    """Invalid `DATASETS_*` settings and door dependency-injection conflicts."""


class WorkerFoldBelowAsyncRows(DatasetsConfigError):
    """`worker_groupby_fold_max_rows` set below `async_max_rows` in a process that folds under
    it (`DatasetsBuildSettings.one_holder_fold_max_rows`)."""

    def __init__(self, *, worker_fold_max_rows: int, async_max_rows: int) -> None:
        super().__init__(
            "DATASETS_WORKER_GROUPBY_FOLD_MAX_ROWS must be >= DATASETS_ASYNC_MAX_ROWS "
            f"({async_max_rows}), so the operations worker folds every summing groupby async "
            f"admission allows, got {worker_fold_max_rows}"
        )
        self.worker_fold_max_rows = worker_fold_max_rows
        self.async_max_rows = async_max_rows


class LedgerPastMemory(DatasetsConfigError):
    """A one-holder ledger that, beside the idle process, passes the container's memory limit,
    or, with `limit_bytes` `None`, a Linux host that reads no cgroup limit to check it against
    (`refuse_ledger_past_memory`)."""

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
    """Set the field `name` of `settings` to a value derived from other fields, outside
    `model_fields_set`, so a copy can tell it from one the environment set."""
    settings.__dict__[name] = value


class Frame1DecodeSettings(BaseSettings):
    """The frame1 decode ceiling and the flat charge it fits, read once for both surfaces:
    `DatasetsBuildSettings` extends it, and Presentation's frame store, which reads no other
    Datasets setting, reads it alone (`dfo_apis.presentation.config.PresentationSettings`), so the
    two bound a frame1 document alike.
    """

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    # The bytes a frame1 decode at `frame1_decode_max_bytes` fits, and with the build charge
    # the smaller charge the ledger's holder count is sized by (`ledger.ByteLedger`). No holder
    # reserves it: each reserves its price (`dfo_apis.datasets.admission.pricing`).
    materialise_flat_charge_bytes: int = Field(default=DEFAULT_FLAT_CHARGE_BYTES, ge=1)

    # The largest frame1 document, by the size its location records, a serving read decodes.
    # A larger document refuses over_ceiling (bytes) before its object is requested. Its decode
    # peaks at `FRAME1_DECODE_BYTES_PER_BYTE` per byte, so a render's base plus that peak must
    # fit the flat charge: unset, it is the largest that does (`frame1_decode_fitting`, 38.4
    # MiB at the default charge), and a larger value refuses to load. The maintenance job's
    # `backfill-frame1` gives every version a frame1 copy could serve a canonical frame that
    # outlives it, which no cap bounds, except a version whose canonical copy Presentation's
    # card load would refuse (`dfo_apis.presentation.frames.admission.frame_refusal`), which it leaves
    # on its frame1 copy.
    frame1_decode_max_bytes: int = Field(default=DEFAULT_FRAME1_DECODE_MAX_BYTES, ge=1)

    @model_validator(mode="after")
    def _derive_frame1_decode_cap(self) -> Self:
        """Fill an unset `frame1_decode_max_bytes` with the cap the parsed flat charge fits."""
        if "frame1_decode_max_bytes" not in self.model_fields_set:
            _set_derived(
                self,
                "frame1_decode_max_bytes",
                frame1_decode_fitting(self.materialise_flat_charge_bytes),
            )
        return self

    @model_validator(mode="after")
    def _check_frame1_decode_fits_flat_charge(self) -> Self:
        """Require a frame1 decode at `frame1_decode_max_bytes` to fit the flat charge, which
        the cap allows for every class (`DatasetsBuildSettings`), so the decode price of the largest
        document a read may decode (`pricing.frame1_decode_bytes`) fits every class."""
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
        """Construct settings and translate validation failures to `DatasetsConfigError`."""
        try:
            return cls()
        except ValidationError as exc:
            raise DatasetsConfigError(
                env_validation_error_message(exc, env_prefix="DATASETS_", settings=cls)
            ) from exc


class Grant(StrEnum):
    """The Datasets permissions that a first-party credential can grant."""

    publish = "publish"
    pin = "pin"
    refresh = "refresh"
    share_import = "share_import"
    verify = "verify"
    records = "records"
    component_accounts = "component_accounts"


class PrincipalSource(StrEnum):
    """Which first-party credential grants access."""

    SECRET = "secret"
    ACCOUNT = "account"


class PrincipalSettings(BaseSettings):
    """First-party grants shared by Graph, Search, Presentation, and Datasets."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    # Proxy header naming the authenticated caller. This API enforces pin permission.
    principal_header: str = Field(default="x-dfo-principal")

    # Roll out an audience in secret mode first to compare authenticated service accounts
    # with existing grants before switching the decision to account mode.
    principal_source: PrincipalSource = PrincipalSource.SECRET
    principal_accounts: Annotated[dict[Grant, frozenset[str]], NoDecode] = Field(
        default_factory=dict
    )
    service_token_audience: str = ""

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

    # Only the two record readers accept this credential. It cannot sample shares or run a replay.
    records_principal: str = Field(default="", validation_alias="records_principal", repr=False)

    @field_validator("principal_accounts", mode="before")
    @classmethod
    def _parse_principal_accounts(cls, value: object) -> object:
        if isinstance(value, str):
            try:
                return json.loads(value)
            except (ValueError, RecursionError):
                raise ValueError("expected a JSON object mapping grants to accounts") from None
        return value

    @model_validator(mode="after")
    def _check_account_audience(self) -> Self:
        if (
            self.principal_source is PrincipalSource.ACCOUNT
            and not self.service_token_audience.strip()
        ):
            raise ValueError("DATASETS_SERVICE_TOKEN_AUDIENCE is required in account mode")
        return self


class DatasetsBuildSettings(Frame1DecodeSettings, PrincipalSettings):
    """Settings with a safe default, resolved once at door-build time.
    See the module docstring for the two-tier split this is one half of.
    """

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    # Inline row/request budgets. Requests over either bound become queued operations.
    sync_budget_rows: int = Field(default=100_000, ge=1)
    sync_budget_requests: int = Field(default=40, ge=1)

    # Async row/request ceilings keep worker time below roughly 300 seconds on 2 vCPU.
    async_max_rows: int = Field(default=DEFAULT_ASYNC_MAX_ROWS, ge=1)
    async_max_requests: int = Field(default=800, ge=1)

    # Read executor threads: snapshot, observations, operations polls, members, pin, register,
    # recipe, and head hits. A same-sized semaphore refuses retryable 503 when full.
    read_max_concurrency: int = Field(default=8, ge=1)

    # Work executor threads: mints, rebuilds, publishes, and frame refreshes. Kept apart from the
    # read executor, so a queue of materialisations cannot delay a poll or a download. A
    # same-sized semaphore refuses retryable 503 when full. Seats go by caller class
    # (`class_executor.ClassSeats`): callers other than Studio have at most
    # `work_outside_seats` of them, background mints at most `work_background_seats`, and Studio
    # may take any. Unset, outside callers get all but `_STUDIO_WORK_SEATS` of the threads
    # (4 of the default 6, at least 1) and background mints at most 2 of those. A seated job still needs a byte reservation to load a frame (`materialise_budget_bytes`).
    work_max_concurrency: int = Field(default=6, ge=1)
    work_outside_max_concurrency: int | None = Field(default=None, ge=1)
    work_background_max_concurrency: int | None = Field(default=None, ge=0)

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

    # Frame rows a groupby that sums a frame folds as Arrow. A larger frame refuses
    # over_ceiling (rows), a refusal for capacity (`render.FoldPastCeiling`). A render whose
    # fold keeps one group of a frame at this ceiling reserves `STORED_RENDER_BASE_BYTES` and
    # `ARROW_FOLD_BYTES_PER_GROUP`, then `STORED_RENDER_BYTES_PER_ROW` plus
    # `ARROW_FOLD_BYTES_PER_ROW` a row, which must fit the outside class's cap
    # (`fold_rows_fitting`): unset, it is `DEFAULT_GROUPBY_FOLD_MAX_ROWS` or the most rows that
    # cap fits when fewer, and a larger value refuses to load. A fold that
    # keeps more groups is priced by them, and its price refuses it past its caller's cap
    # (`pricing.render`). The operations worker folds up to `worker_groupby_fold_max_rows`
    # instead.
    groupby_fold_max_rows: int = Field(default=DEFAULT_GROUPBY_FOLD_MAX_ROWS, ge=1)

    # The operations worker's and the maintenance job's fold ceiling (`operations.worker_app`).
    # Each has one frame at a time, so no ledger class cap bounds it. Unset, it is
    # `async_max_rows` (`_derive_worker_fold_ceiling`), so the worker folds every frame of up to
    # the rows async admission allows an estimate. An estimate does not bound the frame: the
    # raw-fetch guard admits 1.5 times it and uncovered members are unpriced, so a frame that
    # grows past the ceiling still refuses `rows` at the fold, after its fetch. A process that
    # folds under it refuses to start with it set below `async_max_rows`
    # (`one_holder_fold_max_rows`).
    worker_groupby_fold_max_rows: int = Field(default=DEFAULT_ASYNC_MAX_ROWS, ge=1)

    # The resident bytes of the operations worker's process at idle, beside which its one-holder
    # ledger must fit the container's memory limit at start (`refuse_ledger_past_memory`). The
    # default is the median of the dev worker's hourly fifth-percentile memory over two weeks.
    process_idle_bytes: int = Field(default=1_190 * _MIB, ge=0)

    # Start the worker or a maintenance task whose one-holder ledger and idle process pass the
    # container's memory limit, which `refuse_ledger_past_memory` otherwise refuses.
    allow_ledger_past_memory: bool = False

    # The deadline of a definition GET, `/options` call, or frame refresh, taken as a mint's is.
    # On a head hit it also covers on-demand rendering and storage.
    definition_timeout_seconds: float = Field(default=120, gt=0)

    # The byte ledger (`dfo_apis.datasets.admission.ledger.ByteLedger`): resident bytes above the idle process
    # that the frames alive at once across mints, rebuilds, head-hit renders, observation
    # reads, analysis runs and publishes may reserve. Every holder reserves a price
    # computed from records before it reads a frame byte (`dfo_apis.datasets.admission.pricing`): a serve the
    # build charge from its first SDMX request to its last artefact write, a render from a
    # stored frame a charge priced from the frame's recorded rows, an analysis run its roots'
    # reads and an engine share per root row by its verbs, a publish a base and a charge per
    # decoded body byte, and a graph release swap the whole budget. The service has 4,096 MiB, and the idle
    # process with the origin catalogue loaded uses about 1,600 MiB of it. An inline build at
    # the 250,000-row ceiling peaks at up to 430 MiB, and at about 460 MiB when it keeps 250,000
    # of 1,250,000 fetched rows (`tests/apis/datasets/test_build_peak_rss.py`), so the build
    # charge covers both. A build that keeps 250,000 of the 5,000,000 rows the raw-fetch guard
    # admits can peak at about 625 MiB. A mint whose groupby folds its 250,000 kept rows folds
    # beside the built frame once the fetch has freed its bytes: on Linux arm64 with the image's
    # allocator settings it peaked at 438 to 516 MiB, against 316 to 409 MiB unfolded, and at
    # 495 MiB with 5,000,000 rows fetched, so the fold overshoots the charge by less than that
    # fetch does. Callers other than Studio have at most the budget less
    # `materialise_studio_reserve_bytes`, so a Studio build always finds its bytes, and
    # background mints at most `materialise_background_cap_bytes`, never waiting. An ask above
    # its class's cap raises (`ledger.AskAboveCap`). Beside the ledger, each work thread can process
    # one publish body as sent, read and not yet reserved for: on the wire, which Cloud Run caps
    # at 32 MiB for an HTTP/1 request, so six threads have up to 192 MiB outside it. The 1,600
    # MiB idle, the 1,440 MiB budget and those 192 MiB come to 3,232 MiB, which leaves 864 MiB
    # for three builds that overshoot their charge, up to 288 MiB.
    # The flat charge (`Frame1DecodeSettings.materialise_flat_charge_bytes`) is no holder's
    # ask: it sizes the frame1 decode bound and, with the build charge, the holder count.
    materialise_budget_bytes: int = Field(default=DEFAULT_BUDGET_BYTES, ge=1)
    materialise_build_charge_bytes: int = Field(default=480 * _MIB, ge=1)
    materialise_studio_reserve_bytes: int = Field(default=DEFAULT_STUDIO_RESERVE_BYTES, ge=0)
    materialise_background_cap_bytes: int = Field(default=480 * _MIB, ge=1)

    # The dataset store's connection pool size, read from the store's variable, so each
    # process can refuse a ledger that admits more holders than the pool serves
    # (`check_pool_covers_holders`).
    store_pool_size: int = Field(
        default=ConnectionSettings.model_fields["pool_size"].default,
        ge=1,
        validation_alias="DATASET_STORE_POOL_SIZE",
    )

    # Ledger wait limit. A wait for ledger bytes ends at the earlier of this limit and the
    # request deadline (503).
    materialise_wait_seconds: float = Field(default=DEFAULT_MATERIALISE_WAIT_SECONDS, gt=0)

    # Seconds a derived file's send (`doors.derived._HeldFileResponse`) waits for the server to
    # accept one slice. A send past it is cut off and gives its ledger bytes back, so a client
    # that stops reading keeps the bytes for at most this interval. It must be finite: an endless
    # wait would let a stalled client have them for good.
    derived_send_stall_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)

    # Analysis executor threads (`dfo_apis.datasets.doors.computed.analysis`): recipe trees the runner
    # computes. A same-sized semaphore refuses retryable 503 when full. A run reads its root
    # frames, computes and stores under one ledger reservation priced from its roots' records
    # and its verbs (`pricing.analysis`), refused past its caller's class cap. A
    # verification leaves one thread free and reserves as the outside class without waiting, so
    # settings that set `verify_principal` refuse to load with fewer than 2 threads.
    analysis_max_concurrency: int = Field(default=2, ge=1)

    # Analysis keying threads (`dfo_apis.datasets.doors.computed.analysis`): a run's roots resolved, its key
    # taken and its stored answer read, before it takes an analysis thread. A request waits up to
    # 5 seconds for one, four requests to a thread, so a burst of stored answers queues here and
    # meets no 503 of a busy analysis executor. A warm key reads a few rows, and a cold one can serve a root's
    # rebuild inline, so the pool stays small to bound the dataset store connections it borrows.
    analysis_key_max_concurrency: int = Field(default=4, ge=1)

    # The requests one caller (`dfo_data_tools.platform.wire.caller.resolve_caller`) may have waiting for or
    # with a keying thread, and an analysis thread, on one instance. A request past its
    # caller's share refuses retryable 429 `caller_over_share` while other callers are admitted.
    # Unset, each is half its stage's in-flight bound, at least 1: the keying bound is
    # `analysis_key_max_concurrency` x 5 (a thread and four waiting), 20 at the defaults, so 10;
    # the analysis bound is `analysis_max_concurrency` x 5, 10 at the defaults, so 5. Half keeps
    # room for a second caller at each stage, and the defaults admit a browser's two analysis
    # requests at a time (the website's `ANALYSIS_CONCURRENCY`) and a build runner's lanes of a
    # few. Callers the service cannot name share one share.
    analysis_key_max_per_caller: int | None = Field(default=None, ge=1)
    analysis_max_per_caller: int | None = Field(default=None, ge=1)

    # Settle jobs (`analysis_roots.settle_heads`) the analysis door runs at once on one
    # instance, each on a work-executor thread. A request past it waits up to 5 seconds for a
    # place, then refuses retryable 503. At 2, analysis requests have at most half of the 4
    # work threads callers other than Studio have at the defaults (`work_outside_seats`), so
    # mints, definition GETs and publishes keep the other 2 however many requests settle.
    analysis_settle_max_concurrency: int = Field(default=2, ge=1)

    # Stale heads one settle job rebuilds inline, the first the request names once every head
    # is judged. Every other stale head is submitted as an operation before they start, and
    # the request answers 202 naming them. At 1 a request settling several stale heads does
    # the inline work of one definition GET of a stale head, so the settle jobs at the default
    # concurrency have at most 2 inline rebuilds. At 0 every rebuild is submitted.
    analysis_settle_inline_rebuilds: int = Field(default=1, ge=0)

    # A run's deadline, from admission to its answer. A run past it answers timeout (504,
    # retryable) and its thread finishes and stores its frame and answer. A retry while it runs
    # joins it (202, `Retry-After` 5), and a retry after it ends answers the stored body.
    analysis_timeout_seconds: float = Field(default=120, gt=0)

    # The maximum nodes in one tree, steps and roots, after each derived root is expanded into
    # its stored recipe.
    analysis_max_nodes: int = Field(default=64, ge=1)

    # The most rows a tree's root frames have together. Every verb but `join` writes no more
    # rows than its `data` side has, and a `join` writes at most `analysis_max_join_rows`, so
    # the two bound every frame a run has.
    analysis_max_root_rows: int = Field(default=2_000_000, ge=1)
    analysis_max_join_rows: int = Field(default=250_000, ge=1)

    # Whether a sum the planner infers for a root reads the codes the filters over it keep as
    # its `groupby.codes` selection (`analysis.PlannedRoot.codes`). A release before the one
    # that reads `groupby.codes` refuses a stored root rendering that states it, so this stays
    # off until every serving revision reads it, and goes off again before a rollback below
    # that release. Off, the root reads the sum of every `StatVar`, as the filter's answer is the
    # same either way.
    analysis_sum_selected_codes: bool = False

    # Whether a run that stores its answer refuses a derived root whose stored recipe is not at
    # the canonical form, schema version 2, and has no root stating a scope, with retryable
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
    # capped by the request's deadline. A walk past it answers timeout (504, retryable),
    # since a retry walks again.
    member_read_seconds: float = Field(default=60, gt=0)

    # Seconds before the next GET probes facet currency again. Default 900s keeps probes below
    # upstream weekly-to-monthly release cadence.
    head_recheck_seconds: int = Field(default=900, ge=1)

    # Maximum head age before rebuilding. Catches count- and date-invariant value corrections.
    head_max_age_seconds: int = Field(default=86_400, ge=1)

    # Maximum age of a head keyed on an import (`dfo_data_tools.materialise.run.dependencies.run_imported_data`),
    # which serves while the bound graph release includes that import and rebuilds once it
    # includes another. Bounds a Spanner edit without an import and a catalogue change
    # outside any import.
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
    # rendering in the render ahead of a new head (`dfo_apis.datasets.serving.heads.render_ahead`): a rendering read
    # within it is rendered from the new head before a reader asks, and one read earlier is not.
    render_ahead_read_window_seconds: int = Field(default=1_209_600, ge=1)

    # The most renderings one render ahead makes from one head: the worker's after an operation
    # that materialised a version, and `datasets-maintenance render-ahead` per dataset, latest
    # read first. 0 renders nothing ahead.
    render_ahead_per_head: int = Field(default=16, ge=0)

    # The most renderings one `datasets-maintenance render-ahead` run makes across datasets.
    render_ahead_max: int = Field(default=200, ge=0)

    # How long before a read working-tier file's retention ends the read queues its renewal
    # (`dfo_apis.datasets.serving.operations.renewal`): a read root rendering's frame and file, a stored
    # analysis answer's frame file, and a file download. 0 renews nothing ahead.
    renew_margin_seconds: int = Field(default=604_800, ge=0)

    # New pinned copies the pin door, the share routes and components without an account make per UTC day
    # (`dfo_apis.datasets.admission.retention_admission`), a budget spent as an limit is
    # (`dfo_apis.datasets.admission.allowance`). A repin of an already pinned artefact and a serving-frame copy
    # spend none. 0 refuses every new pinned copy.
    pin_daily_max: int = Field(default=2_500, ge=0)

    # New pinned copies callers without the pin grant may make together per UTC day, spent with
    # `pin_daily_max` and the caller's `pin_daily_allowance` in one transaction. Their copies
    # spend `pin_daily_max` as well, so open callers leave the pin grant's holders at least
    # `pin_daily_max` minus this.
    pin_open_daily_max: int = Field(default=2_000, ge=0)

    # New pinned copies one caller without the pin grant may make per UTC day
    # (`dfo_apis.datasets.admission.allowance`), through the pin door, a share's pins or a component
    # (`dfo_apis.datasets.admission.retention_admission`). A repin of an already pinned artefact spends none.
    pin_daily_allowance: int = Field(default=100, ge=0)

    # Shares one caller may write per UTC day (`dfo_apis.datasets.admission.allowance`).
    share_daily_allowance: int = Field(default=250, ge=0)

    # Presentation card creates and revisions one caller may write per UTC day
    # (`dfo_apis.datasets.admission.allowance`). A caller with the publish grant spends none.
    card_daily_allowance: int = Field(default=500, ge=0)

    # Sent as `x-graph-token` to live graph/SDMX clients to bypass the graph WAF. Empty omits the
    # header.
    graph_token: str = Field(default="")

    # The queue's `max_attempts`, which `infra` sets from the queue's `max_attempts` local
    # (3). The worker marks the operation failed on its final transient attempt. It caps the
    # runs of one submission across the queue's retries and the worker's retry tasks.
    operation_max_attempts: int = Field(default=3, ge=1)

    # How long after a submission's first run failed transiently and released its row the
    # worker schedules the operation's next run, as a new task (`operations.worker_app`). A
    # crashed run releases nothing and waits for the queue's backoff instead.
    operation_retry_delay_seconds: int = Field(default=60, ge=1)

    # The same delay after any later run of the submission fails, so its runs span an outage of
    # several minutes. It stays below the queue's 1,680-second backoff, so the retry task runs
    # before the queue would have redelivered.
    operation_retry_later_delay_seconds: int = Field(default=900, ge=1)

    # Maximum live pending/running rows. `create_or_get` refuses a new operation at the limit.
    operation_backlog_max: int = Field(default=20, ge=1)

    # Whether background builds have a separate queue, read from the task client's
    # `DFO_TASKS_BACKGROUND_QUEUE`. A foreground join moves a raised background build to a new
    # submission only when they do (`operations.jobs.LiveJobStore.create_or_join`).
    tasks_background_queue: str | None = Field(
        default=None, min_length=1, validation_alias="DFO_TASKS_BACKGROUND_QUEUE"
    )

    # The application's deadline for one submission of an operation, counted from its dispatch,
    # or its submission when no dispatch is recorded. A `pending` row, or a `running` row whose
    # lease has ended, that is still unfinished after it fails retryable at the next poll, a
    # delivery that arrives later fails the row without running it, and the backlog stops
    # counting the row. It says nothing about the queue's state. Cloud Tasks may still have the
    # task. The default lets every delivery wait behind a full backlog and then run to its
    # dispatch deadline, with the backoff between deliveries and a margin. `infra` computes it
    # from the queue's locals as
    #   attempts x (ceil(backlog_max / dispatch_concurrency) x dispatch_deadline
    #     + dispatch_deadline) + (attempts - 1) x backoff + margin
    # = 3 x (ceil(20 / 4) x 1,800 + 1,800) + 2 x 1,680 + 240 = 36,000 s.
    operation_deadline_seconds: int = Field(default=DEFAULT_OPERATION_DEADLINE_SECONDS, ge=1)

    # The website bundles link to, read from `DFO_PUBLIC_SITE_URL` (required) and
    # `DFO_SITE_DATASET_LINKS`, which the presentation surface reads too.
    site: PublicSiteSettings = Field(default_factory=PublicSiteSettings.from_env)

    # How a request's caller is named for its limits, read from `DFO_CALLER_PRINCIPAL`,
    # `DFO_CALLER_HMAC_KEY` and `DFO_TRUSTED_PROXY_HOPS` (`dfo_data_tools.platform.runtime.config.CallerSettings`).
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
        """Require two analysis threads when `verify` is granted, since a verification leaves
        one free and could never run with one."""
        verification_enabled = (
            bool(self.verify_principal)
            if self.principal_source is PrincipalSource.SECRET
            else bool(self.service_token_audience and self.principal_accounts.get(Grant.verify))
        )
        if verification_enabled and self.analysis_max_concurrency < 2:
            source = (
                "VERIFY_PRINCIPAL"
                if self.principal_source is PrincipalSource.SECRET
                else "the verify service-account grant"
            )
            raise ValueError(
                f"DATASETS_ANALYSIS_MAX_CONCURRENCY must be >= 2 when {source} is set, "
                f"since a verification leaves one free, got {self.analysis_max_concurrency}"
            )
        return self

    @model_validator(mode="after")
    def _check_class_caps_cover_a_build(self) -> DatasetsBuildSettings:
        """Require every ledger class's cap to fit one build and one flat holder: the budget
        Studio may fill, what outside callers may reserve, and the background cap. A class that
        could not have one would refuse each such holder (`ledger.AskAboveCap`).
        A Studio reserve above 0 must fit one of each too, so a Studio build or read finds its bytes
        free while outside callers have all they may."""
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
        """Fill an unset `groupby_fold_max_rows` with `DEFAULT_GROUPBY_FOLD_MAX_ROWS`, or the
        most rows the outside class's cap fits when that is fewer."""
        if "groupby_fold_max_rows" not in self.model_fields_set:
            outside = self.materialise_budget_bytes - self.materialise_studio_reserve_bytes
            rows = min(DEFAULT_GROUPBY_FOLD_MAX_ROWS, fold_rows_fitting(outside))
            _set_derived(self, "groupby_fold_max_rows", rows)
        return self

    @model_validator(mode="after")
    def _check_fold_fits_outside_cap(self) -> DatasetsBuildSettings:
        """Require the charge of a render that folds a frame at `groupby_fold_max_rows` to one
        group, the cheapest fold of that many rows, to fit the bytes outside callers may reserve.
        A fold that keeps more groups is priced by them before it reserves, and its price
        refuses past its caller's cap (`pricing.render`), so no fold asks above that class's
        cap (`ledger.AskAboveCap`)."""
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
        """Fill an unset `worker_groupby_fold_max_rows` with the parsed `async_max_rows`, so
        raising the async ceiling raises the worker's fold ceiling with it."""
        if "worker_groupby_fold_max_rows" not in self.model_fields_set:
            _set_derived(self, "worker_groupby_fold_max_rows", self.async_max_rows)
        return self

    def one_holder_fold_max_rows(self) -> int:
        """`worker_groupby_fold_max_rows`, the rows a process that folds under it, the operations
        worker or the maintenance job, folds. Only those processes call it, so a serving surface
        loads either process's configured value.

        Raises:
            WorkerFoldBelowAsyncRows: It is set below `async_max_rows`, so an operation admitted
                on its estimate could refuse at the fold on its estimated rows."""
        if self.worker_groupby_fold_max_rows < self.async_max_rows:
            raise WorkerFoldBelowAsyncRows(
                worker_fold_max_rows=self.worker_groupby_fold_max_rows,
                async_max_rows=self.async_max_rows,
            )
        return self.worker_groupby_fold_max_rows

    @property
    def single_holder_bytes(self) -> int:
        """The budget of a ledger that admits one holder at a time (`ledger.ByteLedger.single`),
        the operations worker's and a maintenance run's: the largest charge such a process
        prices: a build, the flat charge, a render of a stored frame of `async_max_rows` rows
        that folds up to `one_holder_fold_max_rows` of them, or a move facts refill of such a
        version whose file has at most `REFILL_FILE_BYTES_PER_ROW` a row
        (`refill_bytes_bound`), so every render and every such refill up to `async_max_rows`
        rows fits it.

        Raises:
            WorkerFoldBelowAsyncRows: `worker_groupby_fold_max_rows` is set below
                `async_max_rows`."""
        fold_max_rows = self.one_holder_fold_max_rows()
        render = stored_render_bytes(self.async_max_rows, folds=True, fold_max_rows=fold_max_rows)
        refill = refill_bytes_bound(
            self.async_max_rows,
            fold_max_rows=fold_max_rows,
            frame1_max_bytes=self.frame1_decode_max_bytes,
        )
        return max(
            self.materialise_build_charge_bytes,
            self.materialise_flat_charge_bytes,
            render,
            refill,
        )

    @property
    def work_outside_seats(self) -> int:
        """The work threads callers other than Studio may occupy (`work_max_concurrency`)."""
        if self.work_outside_max_concurrency is not None:
            return self.work_outside_max_concurrency
        return max(1, self.work_max_concurrency - _STUDIO_WORK_SEATS)

    @property
    def work_background_seats(self) -> int:
        """The work threads background mints may occupy (`work_max_concurrency`)."""
        if self.work_background_max_concurrency is not None:
            return self.work_background_max_concurrency
        return min(_BACKGROUND_WORK_SEATS, self.work_outside_seats)

    @model_validator(mode="after")
    def _check_work_seats_leave_studio_one(self) -> DatasetsBuildSettings:
        """Require at least two work threads, outside seats (set or derived) that leave Studio
        one of them, and background seats within the outside ones."""
        if self.work_max_concurrency < 2:
            raise ValueError(
                "DATASETS_WORK_MAX_CONCURRENCY must be >= 2, so outside callers and Studio "
                f"each keep a work thread, got {self.work_max_concurrency}"
            )
        if self.work_outside_seats >= self.work_max_concurrency:
            raise ValueError(
                "DATASETS_WORK_OUTSIDE_MAX_CONCURRENCY must be < DATASETS_WORK_MAX_CONCURRENCY "
                f"({self.work_max_concurrency}), so Studio keeps a seat, got "
                f"{self.work_outside_seats}"
            )
        if self.work_background_seats > self.work_outside_seats:
            raise ValueError(
                "DATASETS_WORK_BACKGROUND_MAX_CONCURRENCY must be <= the outside work seats "
                f"({self.work_outside_seats}), got {self.work_background_seats}"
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


def check_pool_covers_holders(*, holders: int, pool_size: int) -> None:
    """Refuse a dataset store pool that cannot serve `holders` ledger holders at once, two
    connections each, and two more for the reads beside them. Each process checks the ledger
    it builds (`deps.build_ledger`, and the worker's and maintenance's single-build ledgers),
    so a worker that admits one build is not limited to the API's count.

    Raises:
        DatasetsConfigError: `DATASET_STORE_POOL_SIZE` is below `holders * 2 + 2`.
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
"""The container memory limit under cgroup v2, then under cgroup v1."""

MEMINFO = Path("/proc/meminfo")
"""The kernel's memory report, whose `MemTotal` lowers a cgroup limit where it is smaller. Its
presence marks a Linux host (`refuse_ledger_past_memory`)."""

_CGROUP_UNLIMITED = 2**62
"""A cgroup limit at or above this is none: cgroup v1 reports no limit as the largest
page-rounded 64-bit value."""


def _cgroup_memory_limit(paths: Sequence[Path]) -> int | None:
    """The first cgroup memory limit of `paths`, `None` where each file is missing, unreadable,
    `max` or at least `_CGROUP_UNLIMITED`."""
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
    """`MemTotal` of the meminfo file at `path` in bytes, `None` where it is unreadable."""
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
    """The memory limit in bytes: the cgroup limit (`paths`,
    `CGROUP_MEMORY_LIMITS` when `None`: v2 `memory.max`, then v1 `memory.limit_in_bytes`),
    lowered to `MemTotal` (`meminfo`, `MEMINFO` when `None`) where that is smaller. `None` where
    no cgroup limit is readable, a file missing, `max` or at least `_CGROUP_UNLIMITED`, as on
    macOS: `MemTotal` alone can then be the whole host, where the limit sits on a parent cgroup.
    Measured on dev, Cloud Run reports the exact limit through cgroup v1 on both a service and
    a job: a 4 GiB job gives `memory.limit_in_bytes` 4,294,967,296 and `MemTotal` 4,008,864 kB,
    a 4 GiB service 4,294,967,296 and 4,194,304 kB, and a 6 GiB job 6,442,450,944 and
    6,067,100 kB."""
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
    """Refuse to start a process with one frame at a time, the operations worker or a
    maintenance task, whose one-holder ledger (`single_holder_bytes`) and idle process
    (`process_idle_bytes`) pass the container's memory limit (`container_memory_limit`), where
    it would otherwise run out of memory at its largest render. Return the limit, or `None`
    where it is unknown, which the caller logs and starts on.

    A Linux host, where `meminfo` (`MEMINFO` when `None`) exists, that reads no cgroup limit
    refuses, since `MemTotal` alone can be a whole host whose limit sits on a parent cgroup.
    Cloud Run exposes the exact cgroup v1 limit, so this refuses nothing there. Only a host
    without `/proc`, such as macOS, starts on an unknown limit.

    Raises:
        LedgerPastMemory: The two pass the limit, or a Linux host reads none (`limit_bytes`
            `None`), and `allow_ledger_past_memory` is off.
        WorkerFoldBelowAsyncRows: `single_holder_bytes` refuses."""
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
    artifact-store bucket names, a live mint door needs to build its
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
                env_validation_error_message(exc, env_prefix="DATASETS_", settings=cls)
            ) from exc


# Lifetime of the signed URL a download link redirects to. The artefact store reuses a signed URL
# for up to `SIGNED_URL_REUSE_WINDOW`, so a redirect includes at least the difference.
DOWNLOAD_SIGNED_URL_TTL: timedelta = timedelta(minutes=5)

# Fail at import if a reused signed URL could reach a client already expired.
if DOWNLOAD_SIGNED_URL_TTL <= SIGNED_URL_REUSE_WINDOW:
    raise ValueError(
        f"DOWNLOAD_SIGNED_URL_TTL {DOWNLOAD_SIGNED_URL_TTL!r} does not outlast artifact_store."
        f"signing's {SIGNED_URL_REUSE_WINDOW!r} reuse window"
    )
