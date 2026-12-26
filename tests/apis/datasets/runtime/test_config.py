"""Settings tests cover environment defaults, overrides, and fast failures for invalid or
missing required values. Each test changes the environment before constructing settings.
"""

from __future__ import annotations

import asyncio
import itertools
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import cast

import pytest
from pydantic import ValidationError

from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass, admitting_as
from dfo_apis.datasets.admission.pricing import class_cap, facts_refill, stored_render_charge
from dfo_apis.datasets.doors.computed.publish import (
    MAX_PUBLISH_BODY_BYTES,
    publish_charge,
    publish_decoded_cap,
)
from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.datasets.doors.worker.app import build_worker_app
from dfo_apis.datasets.execution.deps import build_ledger
from dfo_apis.datasets.runtime.config import (
    FRAME1_DECODE_BYTES_PER_BYTE,
    REFILL_FILE_BYTES_PER_ROW,
    STORED_RENDER_BASE_BYTES,
    DatasetsBuildSettings,
    DatasetsConfigError,
    DatasetsSettings,
    Frame1DecodeSettings,
    LedgerPastMemory,
    WorkerFoldBelowAsyncRows,
    check_pool_covers_holders,
    refuse_ledger_past_memory,
)
from dfo_apis.datasets.serving.operations.store import NullOperationStore
from dfo_apis.datasets.serving.operations.task_client import FakeTaskClient
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
)
from dfo_apis.datasets.serving.reads.stored_reads import (
    StoredRenderPlan,
    located_frame_charge,
)
from dfo_apis.datasets.wire.models.mint import MintOptions
from dfo_apis.datasets.wire.records.versions import NullHeadWriter, NullVersionRecordWriter
from dfo_apis.datasets.wire.refusals.mint import MintBackgroundDeclined
from dfo_apis.maintenance.frame1_backfill import job_budget_bytes
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.indexes.binding.release import bound_release
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE, FRAME1_MEDIA_TYPE
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.runtime.config import env_validation_errors
from dfo_data_tools.release.serving.service import Release
from tests.apis.datasets._app_factories import make_app, offline_allowances, offline_recipe_stores
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._deps_doubles import settings_with
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.doors.stored.test_pin_door import FakeArtifactReferenceWriter
from tests.apis.datasets.support.fixtures import FakeDatasetStore


def test_account_principal_source_requires_an_audience(monkeypatch):
    monkeypatch.setenv("DATASETS_PRINCIPAL_SOURCE", "account")
    monkeypatch.delenv("DATASETS_SERVICE_TOKEN_AUDIENCE", raising=False)
    with pytest.raises(DatasetsConfigError, match="DATASETS_SERVICE_TOKEN_AUDIENCE"):
        DatasetsBuildSettings.from_env()


@pytest.mark.parametrize("value", ["", "{bad json"])
def test_invalid_principal_account_settings_get_a_datasets_configuration_error(monkeypatch, value):
    monkeypatch.setenv("DATASETS_PRINCIPAL_ACCOUNTS", value)
    with pytest.raises(DatasetsConfigError, match="DATASETS_PRINCIPAL_ACCOUNTS"):
        DatasetsBuildSettings.from_env()


def test_sync_budget_rows_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASETS_SYNC_BUDGET_ROWS", "12345")
    assert DatasetsBuildSettings().sync_budget_rows == 12345


def test_sync_budget_requests_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASETS_SYNC_BUDGET_REQUESTS", "7")
    assert DatasetsBuildSettings().sync_budget_requests == 7


@pytest.mark.parametrize(
    "field",
    [
        # Revisions that cannot read `groupby.codes` may still serve.
        "analysis_sum_selected_codes",
        # Writers of version 1 recipes may still serve until the reference gate passes.
        "analysis_refuse_unmigrated_recipes",
    ],
)
def test_an_analysis_switch_is_off_until_the_environment_turns_it_on(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    assert getattr(DatasetsBuildSettings(), field) is False
    monkeypatch.setenv(f"DATASETS_{field.upper()}", "true")
    assert getattr(DatasetsBuildSettings(), field) is True


def test_the_recipe_write_fence_is_on_only_when_the_environment_turns_it_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert DatasetsBuildSettings().recipe_write_fence is False
    monkeypatch.setenv("DATASETS_RECIPE_WRITE_FENCE", "true")
    assert DatasetsBuildSettings().recipe_write_fence is True


def test_sync_budget_rows_non_integer_fails_fast_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATASETS_SYNC_BUDGET_ROWS", "not-an-int")
    with pytest.raises(DatasetsConfigError, match="DATASETS_SYNC_BUDGET_ROWS"):
        DatasetsBuildSettings.from_env()


def test_sync_budget_rows_below_minimum_fails_fast_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATASETS_SYNC_BUDGET_ROWS", "0")
    with pytest.raises(DatasetsConfigError, match="DATASETS_SYNC_BUDGET_ROWS"):
        DatasetsBuildSettings.from_env()


def test_sync_budget_requests_below_minimum_fails_fast_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATASETS_SYNC_BUDGET_REQUESTS", "0")
    with pytest.raises(DatasetsConfigError, match="DATASETS_SYNC_BUDGET_REQUESTS"):
        DatasetsBuildSettings.from_env()


def test_datasets_graph_token_defaults_to_empty() -> None:
    assert DatasetsBuildSettings().graph_token == ""


def test_datasets_graph_token_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASETS_GRAPH_TOKEN", "shh-secret")
    assert DatasetsBuildSettings().graph_token == "shh-secret"


def test_head_recheck_at_or_past_max_age_fails_fast_naming_both_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATASETS_HEAD_RECHECK_SECONDS", "900")
    monkeypatch.setenv("DATASETS_HEAD_MAX_AGE_SECONDS", "900")
    with pytest.raises(
        DatasetsConfigError,
        match=r"DATASETS_HEAD_RECHECK_SECONDS.*DATASETS_HEAD_MAX_AGE_SECONDS",
    ):
        DatasetsBuildSettings.from_env()


@pytest.mark.parametrize(("margin", "refused"), [("2592000", True), ("2591999", False)])
def test_a_renew_margin_at_or_past_working_retention_fails_fast_naming_it(
    monkeypatch: pytest.MonkeyPatch, margin: str, refused: bool
) -> None:
    monkeypatch.setenv("DATASETS_RENEW_MARGIN_SECONDS", margin)
    if refused:
        with pytest.raises(DatasetsConfigError, match=r"DATASETS_RENEW_MARGIN_SECONDS"):
            DatasetsBuildSettings.from_env()
    else:
        assert DatasetsBuildSettings.from_env().renew_margin_seconds == int(margin)


@pytest.mark.parametrize(
    ("ceiling", "named"),
    [
        ("86400", "DATASETS_HEAD_MAX_AGE_SECONDS"),
        ("3600", "DATASETS_HEAD_MAX_AGE_SECONDS"),
        ("604800", "DATASETS_HEAD_IMPORTED_DATA_MAX_AGE_SECONDS"),
    ],
)
def test_serve_stale_ceiling_at_or_under_a_max_age_fails_fast_naming_the_variables(
    monkeypatch: pytest.MonkeyPatch, ceiling: str, named: str
) -> None:
    monkeypatch.setenv("DATASETS_HEAD_SERVE_STALE_MAX_AGE_SECONDS", ceiling)
    with pytest.raises(
        DatasetsConfigError,
        match=rf"DATASETS_HEAD_SERVE_STALE_MAX_AGE_SECONDS.*{named}",
    ):
        DatasetsBuildSettings.from_env()


@pytest.mark.parametrize(("principal", "refused"), [("probe-secret", True), ("", False)])
def test_a_verify_grant_with_one_analysis_thread_fails_fast_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch, principal: str, refused: bool
) -> None:
    """A verification leaves one analysis thread free, so with one it could never run."""
    monkeypatch.setenv("VERIFY_PRINCIPAL", principal)
    monkeypatch.setenv("DATASETS_ANALYSIS_MAX_CONCURRENCY", "1")
    if not refused:
        assert DatasetsBuildSettings.from_env().analysis_max_concurrency == 1
        return
    with pytest.raises(
        DatasetsConfigError, match=r"DATASETS_ANALYSIS_MAX_CONCURRENCY.*VERIFY_PRINCIPAL"
    ):
        DatasetsBuildSettings.from_env()


_MIB = 2**20
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_BUDGET = "DATASETS_MATERIALISE_BUDGET_BYTES"
_BUILD = "DATASETS_MATERIALISE_BUILD_CHARGE_BYTES"
_FLAT = "DATASETS_MATERIALISE_FLAT_CHARGE_BYTES"
_RESERVE = "DATASETS_MATERIALISE_STUDIO_RESERVE_BYTES"
_BACKGROUND = "DATASETS_MATERIALISE_BACKGROUND_CAP_BYTES"
_FRAME1 = "DATASETS_FRAME1_DECODE_MAX_BYTES"
_FOLD = "DATASETS_GROUPBY_FOLD_MAX_ROWS"


@pytest.mark.parametrize(
    ("env", "pool_size", "refused"),
    [
        pytest.param({}, 10, False, id="three-builds-and-studio-on-ten"),
        pytest.param({}, 9, True, id="three-builds-and-studio-past-nine"),
        pytest.param({_RESERVE: "0"}, 8, False, id="three-builds-and-no-studio-reserve-on-eight"),
        pytest.param({_RESERVE: "0"}, 7, True, id="three-builds-and-no-studio-reserve-past-seven"),
        pytest.param(
            {"DATASETS_MATERIALISE_FLAT_CHARGE_BYTES": str(240 * _MIB)},
            14,
            True,
            id="six-flat-holders-and-studio-past-fourteen",
        ),
        pytest.param(
            {"DATASETS_MATERIALISE_FLAT_CHARGE_BYTES": str(240 * _MIB)},
            16,
            False,
            id="six-flat-holders-and-studio-on-sixteen",
        ),
    ],
)
def test_the_ledger_refuses_a_pool_that_cannot_serve_its_holders(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], pool_size: int, refused: bool
) -> None:
    """The ledger a process builds admits budget over the smaller charge holders at once and
    one more kept for Studio, two connections each and two more for reads, and refuses a
    smaller pool. A single-build ledger, the worker's, needs four connections whatever the
    API's budget admits."""
    for variable, value in {**env, "DATASET_STORE_POOL_SIZE": str(pool_size)}.items():
        monkeypatch.setenv(variable, value)
    settings = DatasetsBuildSettings.from_env()
    if refused:
        with pytest.raises(DatasetsConfigError, match="DATASET_STORE_POOL_SIZE"):
            build_ledger(settings)
    else:
        build_ledger(settings)
    single = ByteLedger.single(settings.materialise_build_charge_bytes)
    check_pool_covers_holders(holders=single.most_holders, pool_size=4)
    with pytest.raises(DatasetsConfigError):
        check_pool_covers_holders(holders=single.most_holders, pool_size=3)


@pytest.mark.parametrize(
    ("env", "named"),
    [
        pytest.param({}, None, id="defaults"),
        pytest.param(
            {"DATASETS_MATERIALISE_BUDGET_BYTES": str(400 * _MIB)},
            rf"{_BUDGET} (?!less).*{_BUILD}",
            id="budget-below-a-build",
        ),
        pytest.param(
            {
                "DATASETS_MATERIALISE_BUDGET_BYTES": str(2_000 * _MIB),
                "DATASETS_MATERIALISE_FLAT_CHARGE_BYTES": str(1_600 * _MIB),
            },
            rf"{_BUDGET}\b.*{_RESERVE}\b.*{_FLAT}",
            id="outside-cap-below-a-flat-holder",
        ),
        pytest.param(
            {"DATASETS_MATERIALISE_FLAT_CHARGE_BYTES": str(600 * _MIB)},
            rf"{_BACKGROUND}\b.*{_FLAT}",
            id="background-cap-below-a-flat-holder",
        ),
        pytest.param(
            {"DATASETS_MATERIALISE_STUDIO_RESERVE_BYTES": str(1_000 * _MIB)},
            rf"{_BUDGET}\b.*{_RESERVE}\b.*{_BUILD}",
            id="outside-cap-below-a-build",
        ),
        pytest.param(
            {"DATASETS_MATERIALISE_BACKGROUND_CAP_BYTES": str(100 * _MIB)},
            rf"{_BACKGROUND}\b.*{_BUILD}",
            id="background-cap-below-a-build",
        ),
        pytest.param(
            {_RESERVE: str(100 * _MIB)},
            rf"(?<!less ){_RESERVE}\b.*{_BUILD}",
            id="studio-reserve-below-a-build",
        ),
        pytest.param(
            {_RESERVE: str(500 * _MIB), _FLAT: str(600 * _MIB), _BACKGROUND: str(600 * _MIB)},
            rf"(?<!less ){_RESERVE}\b.*{_FLAT}",
            id="studio-reserve-below-a-flat-holder",
        ),
        pytest.param({_FOLD: "1192064"}, None, id="fold-filling-the-outside-cap"),
        pytest.param(
            {_FOLD: "1192065"}, rf"{_FOLD}\b.*{_BUDGET}\b.*{_RESERVE}", id="fold-past-outside-cap"
        ),
        pytest.param(
            {_FOLD: "1600000", _BUDGET: str(3_000 * _MIB)},
            None,
            id="fold-within-a-larger-outside-cap",
        ),
        pytest.param({_FRAME1: str(40_265_318)}, None, id="frame1-decode-filling-a-flat-charge"),
        pytest.param(
            {_FRAME1: str(40_265_319)},
            rf"{_FRAME1}\b.*{_FLAT}",
            id="frame1-decode-past-a-flat-charge",
        ),
        pytest.param(
            {_FLAT: str(240 * _MIB), _FRAME1: str(40_265_318)},
            rf"{_FRAME1}\b.*{_FLAT}",
            id="decode-cap-past-a-lowered-flat-charge",
        ),
        pytest.param(
            {"DATASETS_WORK_OUTSIDE_MAX_CONCURRENCY": "6"},
            r"DATASETS_WORK_OUTSIDE_MAX_CONCURRENCY\b.*DATASETS_WORK_MAX_CONCURRENCY",
            id="outside-seats-leave-studio-none",
        ),
        pytest.param(
            {"DATASETS_WORK_BACKGROUND_MAX_CONCURRENCY": "5"},
            r"DATASETS_WORK_BACKGROUND_MAX_CONCURRENCY\b",
            id="background-seats-past-outside",
        ),
        pytest.param(
            {"DATASETS_WORK_MAX_CONCURRENCY": "1"},
            r"DATASETS_WORK_MAX_CONCURRENCY\b",
            id="one-work-thread",
        ),
        pytest.param(
            {"DATASETS_WORK_MAX_CONCURRENCY": "2", "DATASETS_WORK_OUTSIDE_MAX_CONCURRENCY": "2"},
            r"DATASETS_WORK_OUTSIDE_MAX_CONCURRENCY\b.*DATASETS_WORK_MAX_CONCURRENCY",
            id="two-threads-all-outside",
        ),
    ],
)
def test_ledger_and_seat_settings_refuse_what_the_ledger_cannot_admit(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], named: str | None
) -> None:
    """Every class cap covers a build, the pool serves every build the budget admits, the work
    seats leave Studio one, a render folding `groupby_fold_max_rows` rows fits the outside
    class's cap, and a frame1 decode at `frame1_decode_max_bytes` fits the flat charge."""
    for variable, value in env.items():
        monkeypatch.setenv(variable, value)
    if named is None:
        DatasetsBuildSettings.from_env()
        return
    with pytest.raises(DatasetsConfigError, match=named):
        DatasetsBuildSettings.from_env()


@pytest.mark.parametrize(
    ("env", "decode_cap", "fold_rows"),
    [
        pytest.param({}, 40_265_318, 1_192_064, id="defaults"),
        pytest.param(
            {_FLAT: str(240 * _MIB), _BUDGET: str(960 * _MIB)},
            15_099_494,
            529_805,
            id="a-smaller-ledger",
        ),
    ],
)
def test_an_unset_decode_cap_and_fold_ceiling_fit_the_ledger(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], decode_cap: int, fold_rows: int
) -> None:
    """Unset, the frame1 decode cap is the largest document whose decode fits the flat charge,
    and the fold ceiling is the most rows a render folding them to one group fits in the outside
    class's cap at the defaults, or in a smaller ledger's, so it loads with smaller bounds."""
    for variable, value in env.items():
        monkeypatch.setenv(variable, value)

    settings = DatasetsBuildSettings.from_env()

    assert (settings.frame1_decode_max_bytes, settings.groupby_fold_max_rows) == (
        decode_cap,
        fold_rows,
    )
    assert Frame1DecodeSettings.from_env().frame1_decode_max_bytes == decode_cap


def _location(media_type: str) -> StoredArtifactLocation:
    return StoredArtifactLocation(
        artifact_digest="sha256:aaa",
        rendering_key="frame",
        rendering={"format": "frame"},
        media_type=media_type,
        size_bytes=1,
        created_at=_NOW,
        stored_at=_NOW,
        tier="working",
        bucket="bucket",
        object_name="object",
    )


def _render_outcomes(settings: DatasetsBuildSettings, ledger: ByteLedger) -> set[str]:
    """Drive the one reserve site of a render from a stored frame (`located_frame_charge`, then
    `bounded_materialise_slot`) for every class, both stored media types, with and without a
    fold, its groups recorded as one or not at all, at recorded rows up to `async_max_rows`,
    the most an operation stores. Each render fits its class's cap, refuses `over_ceiling` on
    its rows before it reserves, or, for a background caller, declines. `AskAboveCap` escapes
    nothing here."""
    deps = cast("DefinitionDeps", SimpleNamespace(settings=settings, materialise_ledger=ledger))
    outcomes: set[str] = set()
    row_counts = {1, settings.groupby_fold_max_rows, settings.async_max_rows}
    for caller, media_type, groupby, fold_groups, rows in itertools.product(
        CallerClass,
        (CANONICAL_FRAME_MEDIA_TYPE, FRAME1_MEDIA_TYPE),
        (None, {"by": ["recipient"], "op": "sum"}),
        (None, 1),
        sorted(row_counts),
    ):
        plan = StoredRenderPlan(output_profile=None, frame_sha256=None, fold_groups=fold_groups)
        options = cast("MintOptions", SimpleNamespace(groupby=groupby))
        case = (caller, media_type, groupby is not None, rows)
        with admitting_as(caller), bound_release(cast("Release", _Served())):
            try:
                charge, _priced = located_frame_charge(
                    _location(media_type), options=options, plan=plan, rows=rows, deps=deps
                )
            except OverCeilingError as refused:
                assert (refused.ceiling_kind, refused.count) == ("rows", rows), case
                assert refused.cap is not None and refused.cap < rows, case
                outcomes.add("over_ceiling")
                continue
            try:
                with bounded_materialise_slot(ledger, charge=charge, wait_seconds=0):
                    assert charge.bytes <= ledger.cap(caller), case
                    outcomes.add("fits")
            except MintBackgroundDeclined:
                assert caller is CallerClass.background, case
                assert charge.bytes > ledger.cap(caller), case
                outcomes.add("declined")
    return outcomes


class _Served:
    served = True


@pytest.mark.parametrize(
    ("env", "outcomes"),
    [
        pytest.param({}, {"fits", "over_ceiling", "declined"}, id="defaults"),
        pytest.param(
            {_FLAT: str(240 * _MIB), _BUDGET: str(960 * _MIB), "DATASET_STORE_POOL_SIZE": "12"},
            {"fits", "over_ceiling"},
            id="a-smaller-ledger",
        ),
    ],
)
def test_every_charge_at_the_configured_bounds_fits_the_cap_of_the_class_that_asks_it(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], outcomes: set[str]
) -> None:
    """At the bounds the settings load with, each charge is within the cap of every class that
    asks it: a build and the flat charge for every class, a publish at its class's decoded cap
    within the cap its price is checked against (`pricing.class_cap`), the outside class's for
    a background caller, whose reservation declines past its own, a render folding
    `groupby_fold_max_rows` rows to one group for Studio and outside callers, and a frame1
    decode at `frame1_decode_max_bytes` within the flat charge. A render of any recorded rows
    up to `async_max_rows` fits, refuses or declines before it asks (`_render_outcomes`).
    Raising either render bound past what its cap fits fails here or at loading."""
    for variable, value in env.items():
        monkeypatch.setenv(variable, value)
    settings = DatasetsBuildSettings.from_env()
    ledger = build_ledger(settings)

    for caller in CallerClass:
        cap = ledger.cap(caller)
        assert settings.materialise_build_charge_bytes <= cap, caller
        assert settings.materialise_flat_charge_bytes <= cap, caller
        decoded_cap = publish_decoded_cap(ledger, caller=caller)
        assert 0 < decoded_cap <= MAX_PUBLISH_BODY_BYTES, caller
        assert publish_charge(decoded_cap) <= class_cap(ledger, caller=caller), caller
    fold = stored_render_charge(
        _location(CANONICAL_FRAME_MEDIA_TYPE),
        rows=settings.groupby_fold_max_rows,
        folds=True,
        fold_max_rows=settings.groupby_fold_max_rows,
        groups=1,
    )
    for caller in (CallerClass.studio, CallerClass.outside):
        assert fold <= ledger.cap(caller), caller
    decode = STORED_RENDER_BASE_BYTES + FRAME1_DECODE_BYTES_PER_BYTE * (
        settings.frame1_decode_max_bytes
    )
    assert decode <= settings.materialise_flat_charge_bytes
    assert _render_outcomes(settings, ledger) == outcomes


_ASYNC_ROWS = "DATASETS_ASYNC_MAX_ROWS"
_WORKER_FOLD = "DATASETS_WORKER_GROUPBY_FOLD_MAX_ROWS"


@pytest.mark.parametrize(
    ("env", "worker_rows", "async_rows", "refused"),
    [
        pytest.param({}, 2_000_000, 2_000_000, False, id="defaults"),
        pytest.param(
            {_ASYNC_ROWS: "2500000"}, 2_500_000, 2_500_000, False, id="unset-worker-follows"
        ),
        pytest.param(
            {_ASYNC_ROWS: "3000000.0"},
            3_000_000,
            3_000_000,
            False,
            id="unset-worker-follows-a-parsed-float-string",
        ),
        pytest.param(
            {_ASYNC_ROWS: "3000000", _WORKER_FOLD: "3000000"},
            3_000_000,
            3_000_000,
            False,
            id="both-raised",
        ),
        pytest.param(
            {_WORKER_FOLD: "1600000"}, 1_600_000, 2_000_000, True, id="worker-fold-below-async"
        ),
        pytest.param(
            {_ASYNC_ROWS: "3000000", _WORKER_FOLD: "2000000"},
            2_000_000,
            3_000_000,
            True,
            id="async-rows-past-worker-fold",
        ),
    ],
)
def test_a_one_holder_ledger_fits_every_render_its_process_prices(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    worker_rows: int,
    async_rows: int,
    refused: bool,
) -> None:
    """The operations worker and a maintenance run fold up to `worker_groupby_fold_max_rows`,
    the parsed `async_max_rows` when unset, on a one-holder ledger of `single_holder_bytes`,
    which fits every render up to `async_max_rows` rows, so none refuses on its rows. A worker
    fold ceiling set below `async_max_rows` refuses where it is folded under, at worker start
    and in a maintenance task's budget, and the serving and Presentation surfaces load with it.
    A frame past `async_max_rows`, which an estimate does not rule out, still refuses `rows` at
    the fold after its fetch."""
    for variable, value in env.items():
        monkeypatch.setenv(variable, value)
    settings = DatasetsBuildSettings.from_env()
    assert (settings.worker_groupby_fold_max_rows, settings.async_max_rows) == (
        worker_rows,
        async_rows,
    )
    if refused:
        datasets_surface(registry=LiveSpecRegistry(store=FakeDatasetStore()))
        presentation_surface()
        for start in (build_worker_app, job_budget_bytes):
            with pytest.raises(WorkerFoldBelowAsyncRows) as raised:
                start()
            assert (raised.value.worker_fold_max_rows, raised.value.async_max_rows) == (
                worker_rows,
                async_rows,
            )
        return
    worker = settings.model_copy(
        update={"groupby_fold_max_rows": settings.one_holder_fold_max_rows()}
    )
    ledger = ByteLedger.single(worker.single_holder_bytes)

    assert _render_outcomes(worker, ledger) == {"fits"}
    # A move facts refill of a version of `async_max_rows` rows, its groups unbounded, its file
    # at `REFILL_FILE_BYTES_PER_ROW` a row and its stored frame a frame1 document at the decode
    # cap or a canonical frame, fits the same ledger as the background class it reserves as.
    rows = worker.async_max_rows
    copies = [
        replace(_location(FRAME1_MEDIA_TYPE), size_bytes=worker.frame1_decode_max_bytes),
        _location(CANONICAL_FRAME_MEDIA_TYPE),
    ]
    with admitting_as(CallerClass.background):
        refill = facts_refill(
            copies,
            rows=rows,
            file_bytes=rows * REFILL_FILE_BYTES_PER_ROW,
            fold_max_rows=worker.groupby_fold_max_rows,
            ledger=ledger,
        )
    reservation = ledger.try_reserve(refill.bytes, caller=CallerClass.background)
    assert reservation is not None
    reservation.release()


_V1_UNLIMITED = "9223372036854771712\n"
"""What cgroup v1 reports for no limit: the largest page-rounded 64-bit value."""


@pytest.mark.parametrize(
    ("files", "limit", "refused"),
    [
        pytest.param({"memory.max": "4294967296\n"}, 4 * 2**30, True, id="v2-4-gib-refuses"),
        pytest.param({"memory.max": "6442450944\n"}, 6 * 2**30, False, id="v2-6-gib-loads"),
        pytest.param(
            {"memory.limit_in_bytes": "4294967296\n"}, 4 * 2**30, True, id="v1-4-gib-refuses"
        ),
        pytest.param(
            {"memory.limit_in_bytes": _V1_UNLIMITED, "meminfo": "MemTotal:  4008864 kB\n"},
            None,
            True,
            id="linux-v1-unlimited-refuses",
        ),
        pytest.param(
            {"memory.max": "max\n", "meminfo": "MemTotal:  4008864 kB\nMemFree:  1 kB\n"},
            None,
            True,
            id="linux-v2-max-refuses",
        ),
        pytest.param(
            {"meminfo": "MemTotal:  4008864 kB\n"}, None, True, id="linux-without-cgroup-refuses"
        ),
        pytest.param(
            {"memory.limit_in_bytes": "6442450944\n", "meminfo": "MemTotal:  4008864 kB\n"},
            4_008_864 * 1024,
            True,
            id="memtotal-lowers-the-cgroup-limit",
        ),
        pytest.param(
            {"memory.limit_in_bytes": "6442450944\n", "meminfo": "MemTotal:  6067100 kB\n"},
            6_067_100 * 1024,
            False,
            id="a-6-gib-job-as-measured-loads",
        ),
        pytest.param({}, None, False, id="no-proc-is-unknown-and-starts"),
    ],
)
def test_a_one_holder_ledger_past_the_container_memory_refuses(
    tmp_path, files: dict[str, str], limit: int | None, refused: bool
) -> None:
    """The limit is the cgroup limit, v2 then v1, lowered to `MemTotal` where that is smaller.
    At the 2,000,000-row default the one-holder ledger, 3,341 MiB, and the idle process,
    1,190 MiB, pass a 4 GiB container and fit a 6 GiB one. With no cgroup limit readable the
    limit is unknown, whatever `MemTotal` says: a Linux host, where meminfo exists, refuses
    with no limit carried, and a host without `/proc` passes the unknown limit to the caller to
    log. The override starts a process the check would refuse."""
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    paths = (tmp_path / "memory.max", tmp_path / "memory.limit_in_bytes")
    meminfo = tmp_path / "meminfo"
    settings = DatasetsBuildSettings()

    if refused:
        with pytest.raises(LedgerPastMemory) as raised:
            refuse_ledger_past_memory(settings, paths=paths, meminfo=meminfo)
        assert (raised.value.ledger_bytes, raised.value.idle_bytes, raised.value.limit_bytes) == (
            settings.single_holder_bytes,
            1_190 * _MIB,
            limit,
        )
        allowed = settings_with(settings, {"allow_ledger_past_memory": True})
        assert refuse_ledger_past_memory(allowed, paths=paths, meminfo=meminfo) == limit
        return
    assert refuse_ledger_past_memory(settings, paths=paths, meminfo=meminfo) == limit


_REQUIRED_SETTINGS_ENV = {
    "DATASETS_GRAPH_BASE_URL": "https://graph.example.org",
    "DATASETS_SDMX_BASE_URL": "https://sdmx.example.org",
    "DATASETS_ARTIFACT_BUCKET_WORKING": "dev-fin-observatory-datasets-working",
    "DATASETS_ARTIFACT_BUCKET_PINNED": "dev-fin-observatory-datasets-pinned",
}


def test_datasets_settings_from_env_succeeds_with_every_required_var_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var, value in _REQUIRED_SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    settings = DatasetsSettings.from_env()
    assert settings == DatasetsSettings(
        graph_base_url=_REQUIRED_SETTINGS_ENV["DATASETS_GRAPH_BASE_URL"],
        sdmx_base_url=_REQUIRED_SETTINGS_ENV["DATASETS_SDMX_BASE_URL"],
        artifact_bucket_working=_REQUIRED_SETTINGS_ENV["DATASETS_ARTIFACT_BUCKET_WORKING"],
        artifact_bucket_pinned=_REQUIRED_SETTINGS_ENV["DATASETS_ARTIFACT_BUCKET_PINNED"],
    )


@pytest.mark.parametrize("missing_var", sorted(_REQUIRED_SETTINGS_ENV))
def test_datasets_settings_from_env_fails_fast_naming_each_missing_var(
    missing_var: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var, value in _REQUIRED_SETTINGS_ENV.items():
        if var != missing_var:
            monkeypatch.setenv(var, value)
    monkeypatch.delenv(missing_var, raising=False)

    with pytest.raises(DatasetsConfigError, match=missing_var):
        DatasetsSettings.from_env()


@pytest.mark.parametrize("empty_var", sorted(_REQUIRED_SETTINGS_ENV))
def test_datasets_settings_from_env_fails_fast_naming_each_empty_var(
    empty_var: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var, value in _REQUIRED_SETTINGS_ENV.items():
        monkeypatch.setenv(var, value)
    monkeypatch.setenv(empty_var, "")

    with pytest.raises(DatasetsConfigError, match=empty_var):
        DatasetsSettings.from_env()


def test_datasets_settings_from_env_is_actually_invoked_by_the_surfaces_own_lifespan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Proves `DatasetsSettings.from_env()` is live wiring, not a call site
    that exists in prose only: a `from_env` that raises must fail the
    surface's lifespan entry once it builds a live client, the same way a
    real required setting added to `DatasetsSettings` would. Every store is
    injected, so the live graph client is the first thing built.
    """

    def _raise() -> DatasetsSettings:
        raise DatasetsConfigError("missing required env var DATASETS_SOMETHING_FUTURE")

    monkeypatch.setattr(DatasetsSettings, "from_env", staticmethod(_raise))
    store = FakeDatasetStore()
    surface = datasets_surface(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        snapshot_reader=FakeSnapshotReader(),
        version_writer=NullVersionRecordWriter(),
        head_writer=NullHeadWriter(),
        operation_store=NullOperationStore(),
        reference_writer=FakeArtifactReferenceWriter(),
        artifact_store=FakeArtifactStore(),
        task_client=FakeTaskClient(),
        allowances=offline_allowances(),
        **offline_recipe_stores(),
    )

    async def _enter_and_exit_lifespan() -> None:
        async with surface.lifespan(None):
            pass

    with pytest.raises(DatasetsConfigError, match="DATASETS_SOMETHING_FUTURE"):
        asyncio.run(_enter_and_exit_lifespan())


def test_datasets_build_settings_refuse_a_missing_public_site_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DFO_PUBLIC_SITE_URL", raising=False)

    with pytest.raises(ValueError, match="invalid env var DFO_PUBLIC_SITE_URL"):
        DatasetsBuildSettings.from_env()


def test_the_datasets_surface_refuses_to_build_without_the_public_site_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DFO_PUBLIC_SITE_URL", raising=False)

    with pytest.raises(ValueError, match="invalid env var DFO_PUBLIC_SITE_URL"):
        datasets_surface(registry=LiveSpecRegistry(store=FakeDatasetStore()))


def test_the_test_helpers_refuse_settings_the_service_refuses() -> None:
    """`make_app` and `settings_with` validate the settings they build, so a test cannot run on
    one work thread, which the service refuses to load, while a valid update applies."""
    registry = LiveSpecRegistry(store=FakeDatasetStore())
    with pytest.raises(ValidationError) as from_make_app:
        make_app(registry=registry, work_max_concurrency=1)
    base = DatasetsBuildSettings.from_env()
    with pytest.raises(ValidationError) as from_settings_with:
        settings_with(base, update={"work_max_concurrency": 1})
    for refused in (from_make_app.value, from_settings_with.value):
        [error] = refused.errors()
        assert error["type"] == "value_error"
        assert "DATASETS_WORK_MAX_CONCURRENCY" in str(error["ctx"]["error"])
    updated = settings_with(base, update={"work_max_concurrency": 3, "store_pool_size": 12})
    assert (updated.work_max_concurrency, updated.store_pool_size) == (3, 12)


@pytest.mark.parametrize(
    ("base", "worker_rows"),
    [
        pytest.param({}, 2_500_000, id="derived-follows-the-update"),
        pytest.param({"worker_groupby_fold_max_rows": 3_000_000}, 3_000_000, id="set-is-kept"),
    ],
)
def test_settings_with_derives_again_only_a_bound_its_base_left_unset(
    base: dict[str, int], worker_rows: int
) -> None:
    """A worker fold ceiling `base` derived follows an updated `async_max_rows`, and one `base`
    set is kept."""
    updated = settings_with(DatasetsBuildSettings(**base), {"async_max_rows": 2_500_000})

    assert updated.worker_groupby_fold_max_rows == worker_rows


@pytest.mark.parametrize(
    ("variable", "env_name"),
    [
        ("DATASET_STORE_POOL_SIZE", "DATASET_STORE_POOL_SIZE"),
        ("DATASETS_ANALYSIS_MAX_CONCURRENCY", "DATASETS_ANALYSIS_MAX_CONCURRENCY"),
        ("DATASETS_DERIVED_SEND_STALL_SECONDS", "DATASETS_DERIVED_SEND_STALL_SECONDS"),
    ],
)
def test_an_invalid_setting_is_reported_under_the_variable_it_is_read_from(
    monkeypatch: pytest.MonkeyPatch, variable: str, env_name: str
) -> None:
    """A field read from its own variable (`validation_alias`) is named without the `DATASETS_`
    prefix, and any other field with it."""
    monkeypatch.setenv(variable, "0")
    with pytest.raises(ValidationError) as raised:
        DatasetsBuildSettings()
    [(reported, _)] = env_validation_errors(
        raised.value, env_prefix="DATASETS_", settings=DatasetsBuildSettings
    )
    assert reported == env_name
