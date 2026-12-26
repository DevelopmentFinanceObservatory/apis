"""The analysis door: `POST /api/datasets/analysis` and `POST /api/datasets/analysis/anchor`.

`POST /api/datasets/analysis` takes a recipe tree (`analysis.AnalysisRequest`) and answers:

- 200 `AnalysisReady`: the format 2 ref of the stored frame, its frame `cv_` and output digest,
  the top step's `summary` (`dfo_analysis_engine.run.calls.VerbCall.summary`) as served
  (`analysis.wire_summary`), the result's shape facts, the execution identity, and each period
  the recipe states relative to the latest. Under a summary cut to its minimal envelope the body
  states `exclusions` null and `exclusion_counts` in its place (`analysis.served_exclusions`).
  A `latest: "stored"` request adds `resolved_roots`, each dataset's stored head version and
  freshness from the roots it resolved (`analysis.stored_heads`), composed here and never
  stored. A request stating `include` receives `summary` only when it names it, reading a
  stored answer without it, and `manifest`, the derived manifest of the answer's pair read now
  (`doors.derived.derived_manifest_model`), when it names that, whose `move_facts` reads the
  record on the frame file's link the answer's summary states, so the body states one set of
  facts. A request naming neither gets the body it always has.
- 202 `AnalysisPendingBody` with `Retry-After`, when a root's dataset is still building, or
  under `latest: "stored"` has no servable head and its rebuild is queued, or a newest root's
  head is still unsettled where it is read.
- 500 `internal_error` when the pair the run computed already has a different recipe or frame
  (`analysis.AnalysisStoreDiverges`), a fault this service logs with both identities, or when
  the recipe store refuses the recipe the run built (`analysis.AnalysisRecipeInvalid`), logged
  with its faults, or when the run's warnings break the bounds of a warning row
  (`recipe_store.RunWarningsRefused`).
- a problem document otherwise. An engine refusal, `several_members`, `over_ceiling` and a root
  the runner cannot read (`snapshot_not_found`, `artifact_expired`, `recipe_not_found`,
  `rendering_not_recorded`) include `retry_mode` and `fix` beside the code, as the engine's
  refusal body (`dfo_analysis_engine.refusal.Refusal.as_json`) does. `snapshot_not_found` and
  `artifact_expired` name `latest: true` as their fix, except for a root that pins a file
  (`artifact_digest`), whose fix is a `fetch` naming its `advice`: `same_version` when the
  link of the version the root posts moved, `newest` when the pin succeeded and the read failed or
  the root read the version its dataset resolved to (`analysis.FrameUnavailable.pin_advice`);
  `recipe_not_found` and `rendering_not_recorded`, which no version clears, name no fix and
  `do_not_retry` (`analysis.FrameUnavailable.latest_clears`), and `rendering_not_recorded`
  names the root the recipe cannot read, a root a version 1 recipe reads under a scope among them. A derived root
  whose stored recipe states a `schema_version` other than 2, with
  `analysis_refuse_unmigrated_recipes` on, refuses retryable `recipe_not_migrated` (503) with `retry_mode` `retry_after_delay`, no fix
  and `Retry-After` `analysis.RECIPE_SETTLE_RETRY_AFTER_S`, whose detail says an operator
  settles the recipe with `normalise-recipes` (`analysis.RecipeNotMigrated`), and one whose
  recipe the owner accepted as frozen, or whose body is no recipe, refuses `recipe_frozen`
  (422) with `retry_mode` `do_not_retry` and no fix (`analysis.RecipeFrozen`).

`POST /api/datasets/analysis/anchor` takes roots and the populations a rolling step counts over
(`analysis.AnchorRequest`) and answers the latest period, its rule and the observation groups it leaves out,
storing nothing.

A request with `verify` set computes the tree again at the versions its roots name and
answers 200 `AnalysisVerified` (`analysis.verify_analysis`): `outcome` (`same`,
`rendering_unproven`, `different`, `not_stored` or `roots_unavailable`), the pair the computation names with its frame `cv_` and
output digest, the pair compared with and the `cv_` of the frame stored there, the stored
frame's output digest when the two `cv_`s differ, the execution identity that computed it and
the one the stored recipe records, the refusal the computation met (`refusal_code`,
`refusal_reason`), `unavailable_roots`, and `unproven_roots`. An answer reproduces when the
`cv_`s or the output digests match and no expanded recipe marks a root `rendering_shared`.
with such a root they answer `rendering_unproven`, naming its dataset pair in `unproven_roots`,
since its recorded options may be another request's and which rendering the stored frame was
computed from cannot be proved. An engine refusal or a cap the computation meets answers `different` when a
frame is stored under the pair compared with. `unavailable_roots` names every root that cannot
be read at its version, up to the root-row bound (`over_ceiling` then), with its code:
`artifact_expired` once its stored frame has aged out, `snapshot_revoked` once its version is
taken down. A root that pins a file includes its refusal's `fix` too, `newest` for a version
taken down, and is named apart from the same root unpinned. A root whose rendering's file has
aged out is rendered in memory from its stored frame, unless it pins that file, which then
refuses `artifact_expired`. A verification has at most one ledger reservation at a time and
nothing between them:
one per `stat_var` column it reads, one for its in-memory renderings, root reads and
computation, and one for a stored frame it reads to compare with (`analysis.verify_analysis`). A
verification reads no stored answer and writes nothing: no frame, recipe, answer, version
record or rendering, and it pins nothing. It admits the caller with the `verify`
grant (`dfo_apis.datasets.admission.principals`, `VERIFY_PRINCIPAL`) alone and refuses any other
`verify_not_permitted` (403). It takes an analysis thread only while another stays free for
runs and anchors, waiting for one as a run waits, and reserves as the outside class
(`ledger.CallerClass.outside`) without waiting the price a run of its tree would take, each
root it renders in memory at its charge (`verification_charge`), refusing `over_ceiling`
past the class's cap before any read, else refuses retryable
`service_unavailable` (503), so verifications never have the last analysis thread or the bytes
Studio keeps, and never take bytes ahead of a caller waiting for them. They do not share any cap with
background mints, which have the background cap for a whole SDMX fetch. Settings that grant
`verify` need two analysis threads (`DatasetsBuildSettings`). It does not take any thread of the
analysis key executor. It logs no `datasets.delivery` line, since it serves no frame. A
`verify` request that also sets `latest`, `true` or `"stored"`, or names a Spec root, refuses
`request_invalid` (400), since neither names a version, and so does one that sets `include`.

Both routes spend no limit. The caller is resolved once per request
(`dfo_data_tools.platform.wire.caller.resolve_caller`), for the call's log line and for its share of the door, and
a caller this service cannot name logs as unresolved, a malformed `x-dfo-caller` of a vouched
request included. Each caller has a share of each stage on this instance: requests waiting for
or with a keying thread (`DATASETS_ANALYSIS_KEY_MAX_PER_CALLER`), and runs, anchors and
verifications waiting for or with an analysis thread (`DATASETS_ANALYSIS_MAX_PER_CALLER`).
Unset, each share is half its stage's in-flight bound, at least 1: 10 of the 20 keying requests
and 5 of the 10 analysis requests at the default pool sizes, so one caller never fills a stage
and a browser's two requests at a time fit. A request past its caller's share refuses retryable
`caller_over_share` (429) with `Retry-After` 2 at once, while other callers are still admitted,
and its `Server-Timing` header and `datasets.timings` line count `caller_over_share`, the line
naming the stage as `over_share_stage`. Every caller this service cannot name shares one share.
A count is taken before the stage's bound is checked and released when the request leaves
the stage, however it leaves it, a timeout included, so a stored answer releases its keying count
and does not take any analysis count. Counts are kept per process. Every Datasets code the routes answer
goes out at the status the code registry maps on `datasets.analysis`.

A run is keyed first (`analysis.prepare_analysis`), on a thread of the analysis key executor
(`DATASETS_ANALYSIS_KEY_MAX_CONCURRENCY`). A request waits for one up to `_KEY_WAIT_SECONDS` or
its deadline, whichever comes first, and refuses retryable `service_unavailable` (503) at that
bound, when `_KEY_QUEUE_PER_THREAD` requests per thread already wait, or as soon as a swap
replaces the graph release it bound (`admission.bound_release_served`), as a request waiting for
a ledger reservation does. Keying resolves every request's roots from records alone
(`LiveRootSource(defer_renders=True)`): it renders nothing, reads no frame and no graph, and
does not take any ledger reservation, so every refusal the records decide, and the pending body of a
`latest: "stored"` root still building, answers from it. A newest root (a Spec root, or a
dataset root under `latest: true`) reads the version its dataset's head records serve. When a
head's records cannot serve it, keying names every such dataset across the request's roots,
and one job on the work executor settles them all (`analysis_roots.settle_heads`): each head
judged as the definition door judges it, and the first
`DATASETS_ANALYSIS_SETTLE_INLINE_REBUILDS` stale heads rebuilt inline within the sync budget
once every other stale head's rebuild is submitted as an operation, one 202 naming every
rebuild past the budget or past that count. At most `DATASETS_ANALYSIS_SETTLE_MAX_CONCURRENCY`
settle jobs run at once on an instance; a request finding every place occupied waits up to
`_SETTLE_WAIT_SECONDS` for one, then refuses a retryable 503. The request is then keyed once
more over the versions settled. The caller has one of its keying share across keying and
settling. A run or anchor that finds the stored frame of a newest root's version linked and
servable but its bytes gone (`analysis.HeadFrameUnreadable`) settles that head again with the
frame named, which rebuilds it, and runs once more; a second such refusal answers
`artifact_expired`. A run whose roots need a frame read or a render to be keyed is keyed on
its analysis thread, its newest roots reading the versions keying read, so no analysis thread
reads a head. Keying never waits on the ledger: a ledger slot entered on a keying thread
raises at once (`admission.keying_holds_no_bytes`), and the run is keyed on its analysis
thread, where the slot may wait, so a full ledger never has a keying thread. That thread records on the
version's records the statistical variables it counts from a stored frame for a trace that counts none, and
a sum the datasets door refuses, so keying reads both from records from then on. An anchor with a newest root is
resolved and settled the same way (`anchor_key_job`) before it takes an analysis thread. A
head still unsettled where a root reads it, after the second key or on an analysis thread, as
when a registry change moves a posted id to another served definition between stages, answers
the pending body with no operations and `Retry-After` 5 and logs one
`datasets_analysis_heads_unsettled` line. A key that has a stored answer whose frame
file is still served answers that body there (`analysis.stored_answer`), taking no analysis
thread and no ledger reservation, so stored answers keep answering while every analysis thread
computes. One whose check of what its sums count twice failed 15 minutes ago or longer
(`Answered.recheck`) is computed again, and still answers where that run finds no thread, joins one
of its key, or fails (`analysis_routes.unless_taken_down`). One that fails is not made again
by this process for 15 minutes (`RunningAnalyses.check_failed`). Any other run then waits for a thread of the analysis executor
(`DATASETS_ANALYSIS_MAX_CONCURRENCY`) as keying waits for a slot, up to `_RUN_WAIT_SECONDS`
or its deadline with `_RUN_QUEUE_PER_THREAD` runs waiting per thread, refusing retryable
`service_unavailable` (503) at either bound or on a release swap, and computes the key it was
given, keying nothing again. An anchor and a verification wait for a thread under the same
bounds and queue, and while one waits every waiting run leaves free the threads it needs
(`Reservations`), so runs queued for every thread never starve it. A key another request of
this process is computing answers the pending body, 202
with `Retry-After` 5 and no operations, so a retry after a timeout joins the one run and later
finds its answer stored. A run that has its key reads the stored answer again before it
computes, so an answer another request stored after this one keyed answers as stored. The key is
released when the run ends, whether it succeeds or fails. The run has one ledger reservation
for its frames, priced from its roots' records and its verbs before it reads any
(`pricing.analysis`): a price past the cap of the caller's class refuses `over_ceiling`
(`bytes`) before any wait. The request answers timeout (504) after
`DATASETS_ANALYSIS_TIMEOUT_SECONDS`, counted from admission over keying and computing together. A timeout while the run computes
leaves its thread running on to store the frame and answer. A timeout while it keys stores
nothing, since the run never reaches an analysis thread, and a retry keys it again.

A run's `Server-Timing` header and `datasets.timings` line include phases whose sum covers
`total`: `queue`, from the request's wait for an executor thread to the job's start, and
`handoff`, from the job's end back to the event loop, summed over the keying, settling and
analysis hops;
`resolve_roots`, planning the tree and resolving its roots (`analysis.prepare_analysis`);
`request_key`; `stored_answer`, the answer read, its frame file check and the renewal of a file
near the end of its retention; `derived_manifest`, under `include: ["manifest"]`; `body`,
validating and dumping `AnalysisReady`; and `serialise`, encoding the response. A run that
computes adds `locate_roots`, reading its root frames; `evaluate`, the engine's evaluation of
the tree over them (`analysis._evaluated_frames`); `store_frame`, writing the computed frame; and
`write_answer`, recording the answer under its request key. Phases recorded inside these say where
their time went, such as `snapshot_state`, `head_read`, `coverage` and `head_check` inside
`resolve_roots`, and the connection pool's `db_pool_wait`, `db_connect` and `db_ping` inside
whichever phase borrowed the connection.

A `latest: "stored"` request keys through `dfo_apis.stores.dataset_records.snapshot.SharedVersionReads`, so the
roots' resolution, the stored answer's file check and a hit's derived manifest read each
version once for each set of revoking ids.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import cachetools
from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from dfo_analysis_engine.refusal import AnalysisRefused, RetryMode
from dfo_analysis_engine.run.result import StatVarsSummed
from dfo_apis.datasets.admission.admission import (
    SlotWhileKeying,
    bounded_materialise_slot,
    keying_holds_no_bytes,
)
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.datasets.analysis.derived import record_facts
from dfo_apis.datasets.analysis.roots.plans import CarriedReads
from dfo_apis.datasets.analysis.roots.source import LiveRootSource
from dfo_apis.datasets.analysis.runner.answers import (
    UNCHECKED_FOR,
    Answered,
    PreparedAnalysis,
    prepare_analysis,
    stored_answered,
    stored_heads,
)
from dfo_apis.datasets.analysis.runner.computing import (
    Permit,
    derived_facts_stamp,
    resolve_roots,
)
from dfo_apis.datasets.analysis.runner.planning import (
    PlannedRoot,
)
from dfo_apis.datasets.analysis.runner.requests import (
    STORED,
    AnalysisBounds,
    AnalysisPending,
    AnalysisRequest,
    AnalysisStores,
    AnalysisTooLarge,
    FrameUnavailable,
    HeadFrameUnreadable,
    HeadsUnsettled,
    PinnedRootRevoked,
    RecipeFrozen,
    RecipeNotMigrated,
    RenderNeeded,
    RootSource,
    SeveralMembers,
    SpecRoot,
)
from dfo_apis.datasets.analysis.runner.verification import (
    AnchorRequest,
    run_anchor,
)
from dfo_apis.datasets.doors.computed.derived import DerivedManifest, derived_manifest_model
from dfo_apis.datasets.doors.headers import NO_STORE_HEADERS
from dfo_apis.datasets.execution.deps import Deps
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.timings import PhaseTimings, phase
from dfo_apis.datasets.serving.operations.renewal import renew_on_hit
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.codes.analysis import ANALYSIS_STATUSES
from dfo_apis.datasets.wire.codes.catalogue import CODE_CATALOG
from dfo_apis.datasets.wire.models.manifest import WarningModel
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.dataset_records.snapshot import stamped_reader
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.wire.caller import (
    CallerHeaderInvalid,
    CallerUnresolved,
    resolve_caller,
)
from dfo_data_tools.platform.wire.problem import Envelope, ProblemSpec, Refusal, log_problem
from dfo_data_tools.platform.wire.response_model import is_none

logger = logging.getLogger(__name__)

ANALYSIS_PATH = "/api/datasets/analysis"
ANCHOR_PATH = "/api/datasets/analysis/anchor"
_ENVELOPE = Envelope(catalogue=CODE_CATALOG, capability_version=DATASETS_CAPABILITY_VERSION)
_CORRECT = RetryMode.CORRECT_AND_RETRY.value


class AnalysisBackpressure(Backpressure):
    """Every analysis thread is busy. Maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    def __init__(self) -> None:
        super().__init__("the analysis door is at its concurrent capacity right now; retry")


# The `Retry-After` of a request past its caller's share. A share frees as one of the caller's
# requests ends, and a stored answer keys in well under a second.
_OVER_SHARE_RETRY_AFTER_S = 2


class CallerOverShare(Refusal):
    """The caller already has its share of one stage of the door on this instance. Maps to
    retryable `caller_over_share` (429) with `Retry-After`."""

    code = "caller_over_share"
    retryable = True
    headers = MappingProxyType({"Retry-After": str(_OVER_SHARE_RETRY_AFTER_S)})

    def __init__(self, *, stage: Literal["keying", "computing"], share: int) -> None:
        self.stage = stage
        self.share = share
        super().__init__(
            f"this caller already has {share} analysis requests {stage} on this instance, its "
            "share; retry once one of them ends"
        )


class RootVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str = Field(description="the version the root reads")
    base_content_version: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="the dataset version `content_version` renders, for a groupby sum or a "
        "party-totals cut; absent when the root reads the dataset version itself",
    )


class ResolvedRootBody(BaseModel):
    """A dataset a `latest: "stored"` request's roots read: the version its stored head
    names and the freshness the head GET states for it."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str
    freshness: Literal["current", "pending", "stale"]


class ExclusionCount(BaseModel):
    """The rows a result leaves out for one reason on one side
    (`dfo_client_contract.analysis_summary.exclusion_counts`)."""

    model_config = ConfigDict(extra="forbid")

    reason: str
    side: str | None
    rows: int = Field(ge=0)


class AnalysisReady(BaseModel):
    """The stored frame of a computed tree. A request without `include` and `latest:
    "stored"` receives the body it always has, `summary` included."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready"] = "ready"
    ref: dict[str, JsonValue] = Field(description="the format 2 DatasetRef naming the frame")
    frame_content_version: str = Field(pattern=r"^cv_[0-9a-f]{32}$")
    output_digest: str = Field(pattern=r"^out_[0-9a-f]{32}$")
    summary: dict[str, JsonValue] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="the facts of the tree's top step: the verb, its canonical parameters, the "
        "result's shape and exclusions, and under `bounded` the engine result's own fields, "
        "bounded by the client contract's `analysis_summary` rule: each list cut to at most "
        "`list_cap`, `named_cap` or `period_cap` entries with the count of the whole list "
        "beside it. A summary past the rule's byte ceiling states `detail_omitted` in place of "
        "`bounded`, and its minimal envelope past it again. Absent when the request states "
        "`include` without `summary`",
    )
    rows: int = Field(ge=0)
    role_keys: list[str]
    stat_var_count: int = Field(ge=0)
    exclusions: list[dict[str, JsonValue]] | None = Field(
        description="each set of rows the result leaves out, with its reason, side and the "
        "entities it names; null when `summary` is its minimal envelope, where "
        "`exclusion_counts` states them"
    )
    exclusion_counts: list[ExclusionCount] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="present when `exclusions` is null: the rows the result leaves out per "
        "reason and side, in the order each pair first appears",
    )
    time: dict[str, JsonValue]
    execution_identity: dict[str, str]
    resolved_periods: list[dict[str, JsonValue]] = Field(
        description="each period the recipe states relative to the latest, with its period"
    )
    derived_roots: list[RootVersion] = Field(
        default_factory=list,
        description="each root the tree read whose rendering is a version of its own, a groupby "
        "sum or a party-totals cut, with the dataset version it derives from, so a caller "
        "matches it to the dataset version an anchor records",
    )
    stat_vars_summed: list[StatVarsSummed] = Field(
        default_factory=list,
        description="each root read summed over its StatVars, with how many it summed; a root "
        "that states no groupby, holds several StatVars and is read under steps that name no "
        "stat_var is summed by the service itself, keeping the summable axes the steps name",
    )
    warnings: list[WarningModel] = Field(
        default_factory=list,
        description="the Datasets warnings of the frame, whatever `include` names: "
        "`reporters_summed` when a value of a step, or of a root version's own sum, adds the "
        "rows of two or more reporting organisations whose accounts overlap; empty when there "
        "are none",
    )
    resolved_roots: list[ResolvedRootBody] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='for a `latest: "stored"` request alone: each dataset its roots read, '
        "once, in the order the tree first reaches it, with the version its stored head names "
        "and that head's freshness, stated for this request",
    )
    manifest: DerivedManifest | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="for a request whose `include` names `manifest` alone: the derived manifest "
        "of the ref's member as `GET /api/datasets/derived/{spec_id}/{content_version}` "
        "answers it now",
    )


class UnavailableRootBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str
    content_version: str
    code: str = Field(description="the Datasets code a run refuses the root with")
    reason: str
    fix: dict[str, JsonValue] | None = Field(
        default=None,
        exclude_if=is_none,
        description="for a root that pins a file, the call that clears the refusal, a fetch "
        "naming its `advice`: `same_version`, a fetch of the version the pin names, with the "
        "pinned and the linked digests, when the link of the version the root posts moved; "
        "`newest`, a fetch of the dataset's newest version, when the pin held and the read "
        "failed or the root read the version its dataset resolved to",
    )


class AnalysisVerified(BaseModel):
    """A tree computed again at the versions it names, beside the frame stored under its pair
    (`analysis.Verification`)."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["verified"] = "verified"
    outcome: Literal["same", "rendering_unproven", "different", "not_stored", "roots_unavailable"]
    frame: dict[str, str] | None = Field(description="the pair the computation names")
    frame_content_version: str | None = Field(pattern=r"^cv_[0-9a-f]{32}$")
    output_digest: str | None = Field(pattern=r"^out_[0-9a-f]{32}$")
    stored: dict[str, str] | None = Field(description="the pair compared with")
    stored_frame_content_version: str | None = Field(pattern=r"^cv_[0-9a-f]{32}$")
    stored_output_digest: str | None = Field(
        pattern=r"^out_[0-9a-f]{32}$",
        description="the stored frame's output digest, read when the two cv_s differ",
    )
    stored_execution_identity: str | None = Field(
        description="the execution identity the stored frame's recipe records"
    )
    execution_identity: dict[str, str]
    refusal_code: str | None = Field(
        description="the engine's refusal code, or over_ceiling, the computation met"
    )
    refusal_reason: str | None
    unavailable_roots: list[UnavailableRootBody]
    unproven_roots: list[dict[str, str]] = Field(
        description=(
            "the dataset pair of each root an expanded recipe marks rendering_shared, whose "
            "recorded options may be another request's"
        )
    )


class AnalysisPendingBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pending"] = "pending"
    retry_after_s: float
    operations: list[str] = Field(description="the queued rebuilds the run waits on")


class LeftOutSeriesBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: int = Field(ge=0, description="the population the series belongs to, by position")
    coordinates: dict[str, str]


class AnchorAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    period: str
    rule: str
    left_out: list[LeftOutSeriesBody]
    roots: list[RootVersion] = Field(
        description="the dataset versions the period was taken over, each with the dataset "
        "version its rendering derives from"
    )


def refused_response(exc: Exception) -> JSONResponse:
    """The problem document of an analysis refusal (`classify_analysis_exception`), with its
    retry mode and fix when the route names them (`_REFUSED`). The route renders it outside
    the platform's exception handler, so it logs the line the problem names."""
    spec = classify_analysis_exception(exc)
    assert spec is not None
    log_problem(spec, exc, logger=logger, context="datasets")
    if not isinstance(exc, _REFUSED):
        return _ENVELOPE.render(spec)
    fix: object
    if isinstance(exc, AnalysisRefused):
        retry_mode, fix = exc.refusal.retry_mode.value, exc.refusal.fix
    elif isinstance(exc, AnalysisTooLarge):
        retry_mode = _CORRECT
        fix = {"ceiling_kind": exc.ceiling_kind, "count": exc.count, "cap": exc.cap}
    elif isinstance(exc, RecipeFrozen):
        retry_mode, fix = RetryMode.DO_NOT_RETRY.value, {}
    elif isinstance(exc, RecipeNotMigrated):
        # The same request answers once an operator settles the recipe, so nothing is fixed.
        retry_mode, fix = RetryMode.RETRY_AFTER_DELAY.value, {}
    elif isinstance(exc, FrameUnavailable | PinnedRootRevoked):
        retry_mode, fix = exc.retry_mode.value, exc.fix
    else:
        assert isinstance(exc, SeveralMembers)
        retry_mode, fix = _CORRECT, exc.fix
    problem = _ENVELOPE.details(
        status=spec.status, code=spec.code, detail=spec.detail, retryable=spec.retryable
    )
    return JSONResponse(
        status_code=spec.status,
        content={**problem.to_json(), "retry_mode": retry_mode, "fix": fix},
        media_type="application/problem+json",
        headers={**(spec.headers or {}), "Cache-Control": "no-store"},
    )


def pending_response(pending: AnalysisPending) -> JSONResponse:
    body = AnalysisPendingBody(
        retry_after_s=pending.retry_after_s, operations=list(pending.operations)
    )
    return JSONResponse(
        body.model_dump(mode="json"),
        status_code=202,
        headers={**NO_STORE_HEADERS, "Retry-After": str(max(1, round(pending.retry_after_s)))},
    )


def unsettled_pending(unsettled: HeadsUnsettled, *, route: str) -> AnalysisPending:
    """The pending answer of a request whose newest heads stayed unsettled after the settle
    stage, or that reached a head no stage settled, as when a registry change moved a posted
    id to another served definition in between: no operations and `_JOIN_RETRY_AFTER_S`, so a
    retry keys against the registry as it stands. Logs one line naming each served id and the
    id it was posted under."""
    logger.warning(
        "analysis heads unsettled route=%s heads=%s",
        route,
        sorted(unsettled.heads),
        extra={
            JSON_FIELDS_ATTR: {
                "event": "datasets_analysis_heads_unsettled",
                "route": route,
                "heads": dict(unsettled.heads),
            }
        },
    )
    return AnalysisPending(operations=(), retry_after_s=_JOIN_RETRY_AFTER_S)


# The share key of every caller the service cannot name.
_UNRESOLVED_CALLER = "unresolved"


def caller_share_key(request: Request, deps: Deps, *, route: str) -> str:
    """Log the caller of `request` and return the key its share counts under. A caller the
    service cannot name logs as unresolved and counts under `_UNRESOLVED_CALLER`."""
    try:
        key: str | None = resolve_caller(request, deps.settings.caller).key
    except (CallerUnresolved, CallerHeaderInvalid):
        key = None
    logger.info("analysis call", extra={JSON_FIELDS_ATTR: {"route": route, "caller": key}})
    return _UNRESOLVED_CALLER if key is None else key


def classify_analysis_exception(exc: BaseException) -> ProblemSpec | None:
    """An analysis refusal raised outside the routes' refusal handling, at its status, else the
    Datasets refusals."""
    if isinstance(exc, AnalysisRefused):
        return ProblemSpec(
            status=ANALYSIS_STATUSES[exc.refusal.code.value],
            code=exc.refusal.code.value,
            retryable=False,
            detail=exc.refusal.message,
        )
    return classify_datasets_refusal(exc)


def analysis_stores(current: Deps, *, deps: DefinitionDeps | None = None) -> AnalysisStores:
    """What a run over the surface's `Deps` stores its frame and recipe through, reading and
    writing move facts under the facts stamp of `deps`, the request's retrieval view
    (`DefinitionDeps.facts_stamp`), read here as the stores are built, else the stamp of
    `current`'s code index and the bound release. The reader is stamped here whether or not
    `current` is served (`Deps.serving`), and with `deps` the stamp is the one the run's roots
    read, so a code index read twice in a request cannot split them."""
    stamp = deps.facts_stamp if deps is not None else serving_facts_stamp(current.code_index)
    return AnalysisStores(
        snapshot_reader=stamped_reader(current.snapshot_reader, stamp),
        version_writer=current.version_writer,
        artifact_store=current.artifact_store,
        recipe_store=current.recipe_store,
        enrichment=current.enrichment,
        site=current.settings.site,
        now=current.now,
        ledger=current.materialise_ledger,
        facts_stamp=derived_facts_stamp(stamp),
    )


def analysis_bounds(current: Deps) -> AnalysisBounds:
    """The tree-size, root-row and join-row bounds the settings give a run, whether its
    inferred sums read the codes their filters keep, and whether it refuses a derived root on a
    recipe not yet at the canonical form."""
    settings = current.settings
    return AnalysisBounds(
        max_nodes=settings.analysis_max_nodes,
        max_root_rows=settings.analysis_max_root_rows,
        max_join_rows=settings.analysis_max_join_rows,
        sum_selected_codes=settings.analysis_sum_selected_codes,
        refuse_unmigrated_recipes=settings.analysis_refuse_unmigrated_recipes,
    )


def analysis_permit(current: Deps, deps: DefinitionDeps) -> Permit:
    """Reserve bytes while a run reads its root frames, computes and stores its result.
    Use the supplied price (`analysis.run_price`), which refuses past the caller's
    class cap before it gets here."""

    def permit(price: Price) -> AbstractContextManager[object]:
        return bounded_materialise_slot(
            current.materialise_ledger,
            charge=price,
            wait_seconds=current.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        )

    return permit


# The `Retry-After` of a request that joins a run already computing its key.
_JOIN_RETRY_AFTER_S = 5.0

# The most keys of failed checks one process has, the oldest leaving first.
_MOST_FAILED_CHECKS = 4_096


class RunningAnalyses:
    """The request keys this process is computing.

    One instance serves every caller that runs a keyed analysis in the process: the analysis
    door, and the live share slot check (`dfo_apis.presentation.reads.newest_frames`) when the app mounts
    both surfaces. So a key computes once, and every other caller answers pending meanwhile.
    It also has the keys whose run to check a stored answer again failed in the last
    `UNCHECKED_FOR` by `timer`, which answer as stored until then.
    """

    def __init__(self, *, timer: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.Lock()
        self._keys: set[str] = set()
        self._failed_checks: cachetools.TTLCache[str, bool] = cachetools.TTLCache(
            maxsize=_MOST_FAILED_CHECKS, ttl=UNCHECKED_FOR.total_seconds(), timer=timer
        )

    def note_failed_check(self, key: str) -> None:
        """Let the answer stored under `key` stand for `UNCHECKED_FOR` more."""
        with self._lock:
            self._failed_checks[key] = True

    def check_failed(self, key: str) -> bool:
        """Whether a run to check the answer of `key` again failed in the last `UNCHECKED_FOR`."""
        with self._lock:
            return key in self._failed_checks

    @contextmanager
    def claim(self, key: str) -> Generator[None]:
        """Have `key` while the block runs, and release it however the block ends.

        Raises:
            AnalysisPending: Another request has `key`, with no operations and
                `_JOIN_RETRY_AFTER_S`.
        """
        with self._lock:
            if key in self._keys:
                raise AnalysisPending(operations=(), retry_after_s=_JOIN_RETRY_AFTER_S)
            self._keys.add(key)
        try:
            yield
        finally:
            with self._lock:
                self._keys.discard(key)


# The analysis threads a `verify` request leaves free for runs and anchors.
VERIFY_HEADROOM = 1


def admit_verify(request: Request, settings: DatasetsBuildSettings) -> None:
    """Admit a `verify` request from the caller with the `verify` grant alone.

    Raises:
        VerifyNotPermitted: The caller lacks the grant.
    """
    Principals.resolve(settings=settings).require(Grant.verify)(request)


@dataclass(frozen=True, kw_only=True)
class Keyed:
    """A run keyed on the analysis key executor: the source that resolved its roots, which
    the run reads them through, and the prepared run, or the stored answer of its key. A run
    whose roots cannot be keyed from records has neither: `unsettled` names the newest
    datasets whose heads need settling first (`HeadsUnsettled`), and with none a root needs
    a frame read to be keyed (`RenderNeeded`), so the run is prepared on its analysis thread.
    `versions` is the dataset version each newest dataset the key read, by its served id,
    which every later stage reads in place of its head. `unchecked` is a stored answer due a new
    check (`Answered.recheck`), which answers where the run cannot start or fails."""

    body: AnalysisRequest
    source: RootSource | None
    prepared: PreparedAnalysis | None
    answer: dict[str, Any] | None
    unchecked: dict[str, Any] | None = None
    versions: Mapping[str, str] = field(default_factory=dict)
    unsettled: Mapping[str, str] = field(default_factory=dict)


def wants_summary(body: AnalysisRequest) -> bool:
    """Whether `body`'s 200 includes `summary`: always without `include`, else when named."""
    return body.include is None or "summary" in body.include


def ready(
    answer: Answered,
    *,
    body: AnalysisRequest,
    prepared: PreparedAnalysis,
    current: Deps,
    code_index: CodeIndex,
) -> dict[str, Any]:
    """The 200 of `body` from the stored or computed `answer`: `summary` only when the request
    includes it, `resolved_roots` for a `latest: "stored"` request, composed from the heads its
    roots resolved to, and the derived manifest of the answer's pair read now when `include`
    names it, stating the record of move facts the summary states (`Answered.record`), so one
    response states one record whatever a concurrent run wrote since it was read, under the
    overlap policy of `dfo_data_tools.indexes.code_index`, the code index the run's roots read, so the manifest's
    warnings follow the answer's. A request naming neither member gets `answer` as stored.

    Raises:
        SnapshotNotFound, SnapshotRevoked, ArtifactExpired: As the derived manifest route.
    """
    ready = dict(answer.body)
    if not wants_summary(body):
        ready.pop("summary", None)
    if body.latest == STORED:
        ready["resolved_roots"] = [
            {
                "spec_id": head.spec_id,
                "content_version": head.content_version,
                "freshness": head.freshness,
            }
            for head in stored_heads(prepared)
        ]
    if body.include is not None and "manifest" in body.include:
        member = ready["ref"]["members"][0]
        with phase("derived_manifest"):
            # The validated model, which `AnalysisReady` takes as it stands and dumps once.
            ready["manifest"] = derived_manifest_model(
                id=member["spec"]["spec_id"],
                content_version=member["content_version"],
                current=current,
                code_index=code_index,
                read_facts=False,
            ).model_copy(update={"move_facts": record_facts(answer.record)})
    with phase("body"):
        return AnalysisReady.model_validate(ready).model_dump(mode="json")


def keyed(
    *,
    deps: DefinitionDeps,
    current: Deps,
    body: AnalysisRequest,
    trace_id: str | None,
    settled: Mapping[str, str],
    carried: CarriedReads,
) -> Keyed:
    """`_key_job` over the stores `deps` and `current` read, marking reads in `carried`."""
    source = LiveRootSource(
        deps=deps,
        recipes=current.recipe_store,
        defer_renders=True,
        settled=settled,
        carried=carried,
    )
    try:
        prepared = prepare_analysis(
            body, source=source, bounds=analysis_bounds(current), trace_id=trace_id
        )
    except HeadsUnsettled as unsettled:
        return Keyed(
            body=body,
            source=None,
            prepared=None,
            answer=None,
            versions=source.versions,
            unsettled=unsettled.heads,
        )
    except (RenderNeeded, SlotWhileKeying):
        return Keyed(
            body=body,
            source=None,
            prepared=None,
            answer=None,
            versions=source.versions,
        )
    answer = stored_answered(
        prepared,
        stores=analysis_stores(current, deps=deps),
        summary=wants_summary(body),
        on_hit=renew_on_hit(current),
    )
    stored = (
        None
        if answer is None
        else ready(
            answer, body=body, prepared=prepared, current=current, code_index=deps.code_index
        )
    )
    recheck = answer is not None and answer.recheck
    return Keyed(
        body=body,
        source=source,
        prepared=prepared,
        versions=source.versions,
        answer=None if recheck else stored,
        unchecked=stored if recheck else None,
    )


@dataclass(frozen=True, kw_only=True)
class AnchorKeyed:
    """An anchor's roots resolved from records on the analysis key executor: `versions` and
    `unsettled` as `Keyed`'s."""

    versions: Mapping[str, str]
    unsettled: Mapping[str, str]


def reads_newest(body: AnchorRequest) -> bool:
    """Whether a root of `body` reads its dataset's newest version: a Spec root, or any root
    under `latest: true`. Under `latest: "stored"` every root reads its stored head."""
    if body.latest == STORED:
        return False
    return body.latest is True or any(isinstance(root, SpecRoot) for root in body.roots)


def anchor_key_job(
    *,
    deps: DefinitionDeps,
    current: Deps,
    body: AnchorRequest,
    trace_id: str | None,
    settled: Mapping[str, str],
    carried: CarriedReads,
) -> AnchorKeyed:
    """Resolve `body`'s roots from records, as `_key_job` resolves a run's, for the version
    each newest dataset reads and the heads that need settling first. A root that needs a
    frame read to resolve, or reaches a ledger slot (`admission.keying_holds_no_bytes`), is
    resolved on the anchor's analysis thread. Its reads are marked in the request's
    `carried`."""
    source = LiveRootSource(
        deps=deps,
        recipes=current.recipe_store,
        defer_renders=True,
        settled=settled,
        carried=carried,
    )
    try:
        with keying_holds_no_bytes():
            resolve_roots(
                [PlannedRoot(root=root) for root in body.roots],
                source=source,
                latest=body.latest,
                trace_id=trace_id,
            )
    except HeadsUnsettled as unsettled:
        return AnchorKeyed(versions=source.versions, unsettled=unsettled.heads)
    except (RenderNeeded, SlotWhileKeying):
        pass
    return AnchorKeyed(versions=source.versions, unsettled={})


def anchor_job(
    *,
    deps: DefinitionDeps,
    current: Deps,
    body: AnchorRequest,
    trace_id: str | None,
    versions: Mapping[str, str],
    carried: CarriedReads,
) -> dict[str, Any]:
    """The anchor of `body`, its newest roots reading the versions keying read (`versions`),
    so it reads no head, marking its reads in the request's `carried`."""
    anchor, roots = run_anchor(
        body,
        source=LiveRootSource(
            deps=deps, recipes=current.recipe_store, settled=versions, carried=carried
        ),
        bounds=analysis_bounds(current),
        permit=analysis_permit(current, deps),
        ledger=current.materialise_ledger,
        trace_id=trace_id,
    )
    return AnchorAnswer(
        period=anchor.period,
        rule=anchor.rule,
        left_out=[
            LeftOutSeriesBody(root=series.root, coordinates=dict(series.coordinates))
            for series in anchor.left_out
        ],
        roots=[RootVersion.model_validate(root.version()) for root in roots],
    ).model_dump(mode="json")


_REFUSED = (
    AnalysisRefused,
    SeveralMembers,
    FrameUnavailable,
    PinnedRootRevoked,
    AnalysisTooLarge,
    RecipeFrozen,
    RecipeNotMigrated,
)


async def once_more_if_unreadable(
    run: Callable[[Mapping[str, str] | None], Awaitable[dict[str, Any]]],
) -> dict[str, Any]:
    """`run(None)`, or, when it finds a newest root's stored frame unreadable
    (`HeadFrameUnreadable`), `run` again with that frame named unusable for its head, so the
    settle stage rebuilds the head. A second such refusal stands.

    Raises:
        HeadFrameUnreadable: The second run finds a stored frame unreadable.
    """
    try:
        return await run(None)
    except HeadFrameUnreadable as unreadable:
        return await run({unreadable.spec_id: unreadable.artifact_digest})


SETTLE_POLL_SECONDS = 0.02


class SettlePlaces:
    """The settle places in use on an instance. A request takes one on the event loop, and the
    executor future's done callback gives it back, on the worker thread or the event loop."""

    def __init__(self) -> None:
        self._held = 0
        self._lock = threading.Lock()

    def take(self, limit: int) -> bool:
        """Take a place if fewer than `limit` are in use. Return whether it was taken."""
        with self._lock:
            if self._held >= limit:
                return False
            self._held += 1
            return True

    def give(self) -> None:
        with self._lock:
            if self._held <= 0:
                raise ValueError("no settle place is held")
            self._held -= 1


class CallerShares:
    """The requests each caller has in one stage of the door, waiting for or with a thread.
    Read and written on the event loop alone, as the stage's count is. A caller with
    none has no entry, so the map has only callers with requests in flight."""

    def __init__(self, stage: Literal["keying", "computing"]) -> None:
        self._stage: Literal["keying", "computing"] = stage
        self._held: dict[str, int] = {}

    @contextmanager
    def hold(self, caller: str, *, share: int, timings: PhaseTimings) -> Generator[None]:
        """Count one request of `caller` while the block runs, and release it however the
        block ends.

        Raises:
            CallerOverShare: `caller` already has `share`, counted on `timings` as
                `caller_over_share`.
        """
        held = self._held.get(caller, 0)
        if held >= share:
            timings.count("caller_over_share")
            timings.label("over_share_stage", self._stage)
            raise CallerOverShare(stage=self._stage, share=share)
        self._held[caller] = held + 1
        try:
            yield
        finally:
            left = self._held[caller] - 1
            if left:
                self._held[caller] = left
            else:
                del self._held[caller]


def caller_share(setting: int | None, *, pool_size: int, queue_per_thread: int) -> int:
    """A caller's share of a stage: `setting`, else half the stage's in-flight bound, at
    least 1."""
    if setting is not None:
        return setting
    return max(1, pool_size * (1 + queue_per_thread) // 2)


class Reservations:
    """The analysis threads each waiting anchor or verification needs free, so a run waiting
    beside it leaves them free (`_AnalysisRoutes._on_analysis_thread`). Written from the event
    loop and from the job as it starts on its thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: dict[int, int] = {}
        self._next = 0

    def add(self, threads: int) -> int:
        with self._lock:
            self._next += 1
            self._held[self._next] = threads
            return self._next

    def drop(self, token: int) -> None:
        with self._lock:
            self._held.pop(token, None)

    def headroom(self) -> int:
        """The threads a run must leave free after it takes one: the most any waiting anchor
        or verification needs."""
        with self._lock:
            return max(self._held.values(), default=0)


# What a door answers with: the request's `Deps`, its retrieval view, the call's timings and the
# caller's share key in, the answer body out.
type Answering = Callable[[Deps, DefinitionDeps, PhaseTimings, str], Awaitable[dict[str, Any]]]


__all__ = [
    "AnalysisBackpressure",
    "AnalysisPendingBody",
    "AnalysisReady",
    "AnalysisVerified",
    "AnchorAnswer",
    "CallerOverShare",
    "ResolvedRootBody",
    "RunningAnalyses",
    "analysis_bounds",
    "analysis_permit",
    "analysis_stores",
    "classify_analysis_exception",
]
