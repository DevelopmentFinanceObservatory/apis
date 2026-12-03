"""The analysis door: `POST /api/datasets/analysis` and `POST /api/datasets/analysis/anchor`.

`POST /api/datasets/analysis` takes a recipe tree (`analysis.AnalysisRequest`) and answers:

- 200 `AnalysisReady`: the format 2 ref of the stored frame, its frame `cv_` and output digest,
  the top step's `summary` (`dfo_analysis_engine.calls.VerbCall.summary`) as served
  (`analysis.wire_summary`), the result's shape facts, the execution identity, and each period
  the recipe states relative to the latest. Under a summary cut to its minimal envelope the body
  states `exclusions` null and `exclusion_counts` in its place (`analysis.served_exclusions`).
  A `latest: "stored"` request adds `resolved_roots`, each dataset's stored head version and
  freshness from the roots it resolved (`analysis.stored_heads`), composed here and never
  stored. A request stating `include` receives `summary` only when it names it, reading a
  stored answer without it, and `manifest`, the derived manifest of the answer's pair read now
  (`doors.derived.derived_manifest_model`), when it names that, whose `move_facts` reads the
  record on the frame file's link the answer's summary states, so the body states one set of
  facts. A request naming neither gets the body it always has;
- 202 `AnalysisPendingBody` with `Retry-After`, when a root's dataset is still building, or
  under `latest: "stored"` has no servable head and its rebuild is queued, or a newest root's
  head is still unsettled where it is read;
- 500 `internal_error` when the pair the run computed already holds a different recipe or frame
  (`analysis.AnalysisStoreDiverges`), a fault this service logs with both identities, or when
  the recipe store refuses the recipe the run built (`analysis.AnalysisRecipeInvalid`), logged
  with its faults, or when the run's warnings break the bounds of a warning row
  (`recipe_store.RunWarningsRefused`);
- a problem document otherwise. An engine refusal, `several_members`, `over_ceiling` and a root
  the runner cannot read (`snapshot_not_found`, `artifact_expired`, `recipe_not_found`,
  `rendering_not_recorded`) carry `retry_mode` and `fix` beside the code, as the engine's
  refusal body (`dfo_analysis_engine.refusal.Refusal.as_json`) does. `snapshot_not_found` and
  `artifact_expired` name `latest: true` as their fix, except for a root that pins a file
  (`artifact_digest`), whose fix is a `fetch` naming its `advice`: `same_version` when the
  link of the version the root posts moved, `newest` when the pin held and the read failed or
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
(`analysis.AnchorRequest`) and answers the latest period, its rule and the series it leaves out,
storing nothing.

A request with `verify` set computes the tree again at the versions its roots name and
answers 200 `AnalysisVerified` (`analysis.verify_analysis`): `outcome` (`same`,
`rendering_unproven`, `different`, `not_stored` or `roots_unavailable`), the pair the computation names with its frame `cv_` and
output digest, the pair compared with and the `cv_` of the frame stored there, the stored
frame's output digest when the two `cv_`s differ, the execution identity that computed it and
the one the stored recipe records, the refusal the computation met (`refusal_code`,
`refusal_reason`), `unavailable_roots`, and `unproven_roots`. An answer reproduces when the
`cv_`s or the output digests match and no expanded recipe marks a root `rendering_shared`;
with such a root they answer `rendering_unproven`, naming its dataset pair in `unproven_roots`,
since its recorded options may be another request's and which rendering the stored frame was
computed from cannot be proved. An engine refusal or a cap the computation meets answers `different` when a
frame is stored under the pair compared with. `unavailable_roots` names every root that cannot
be read at its version, up to the root-row bound (`over_ceiling` then), with its code:
`artifact_expired` once its stored frame has aged out, `snapshot_revoked` once its version is
taken down. A root that pins a file carries its refusal's `fix` too, `newest` for a version
taken down, and is named apart from the same root unpinned. A root whose rendering's file has
aged out is rendered in memory from its stored frame, unless it pins that file, which then
refuses `artifact_expired`. A verification holds at most one ledger reservation at a time and
nothing between them:
one per `stat_var` column it reads, one for its in-memory renderings, root reads and
computation, and one for a stored frame it reads to compare with (`analysis.verify_analysis`). A
verification reads no stored answer and writes nothing: no frame, recipe, answer, version
record or rendering, and it pins nothing. It admits the caller holding the `verify`
grant (`datasets_api.principals`, `VERIFY_PRINCIPAL`) alone and refuses any other
`verify_not_permitted` (403). It takes an analysis thread only while another stays free for
runs and anchors, waiting for one as a run waits, and reserves as the outside class
(`ledger.CallerClass.outside`) without waiting the price a run of its tree would take, each
root it renders in memory at its own charge (`verification_charge`), refusing `over_ceiling`
past the class's cap before any read, else refuses retryable
`service_unavailable` (503), so verifications never hold the last analysis thread or the bytes
Studio keeps, and never take bytes ahead of a caller waiting for them. They share no cap with
background mints, which hold the background cap for a whole SDMX fetch. Settings that grant
`verify` need two analysis threads (`DatasetsBuildSettings`). It takes no thread of the
analysis key executor. It logs no `datasets.delivery` line, since it serves no frame. A
`verify` request that also sets `latest`, `true` or `"stored"`, or names a Spec root, refuses
`request_invalid` (400), since neither names a version, and so does one that sets `include`.

Both routes spend no allowance. The caller is resolved once per request
(`dfo_platform.caller.resolve_caller`), for the call's log line and for its share of the door, and
a caller this service cannot name logs as unresolved, a malformed `x-dfo-caller` of a vouched
request included. Each caller holds a share of each stage on this instance: requests waiting for
or holding a keying thread (`DATASETS_ANALYSIS_KEY_MAX_PER_CALLER`), and runs, anchors and
verifications waiting for or holding an analysis thread (`DATASETS_ANALYSIS_MAX_PER_CALLER`).
Unset, each share is half its stage's in-flight bound, at least 1: 10 of the 20 keying requests
and 5 of the 10 analysis requests at the default pool sizes, so one caller never fills a stage
and a browser's two requests at a time fit. A request past its caller's share refuses retryable
`caller_over_share` (429) with `Retry-After` 2 at once, while other callers are still admitted,
and its `Server-Timing` header and `datasets.timings` line count `caller_over_share`, the line
naming the stage as `over_share_stage`. Every caller this service cannot name shares one share.
A count is taken before the stage's own bound is checked and released when the request leaves
the stage, however it leaves it, a timeout included, so a stored answer releases its keying count
and takes no analysis count. Counts are kept per process. Every Datasets code the routes answer
goes out at the status the code registry maps on `datasets.analysis`.

A run is keyed first (`analysis.prepare_analysis`), on a thread of the analysis key executor
(`DATASETS_ANALYSIS_KEY_MAX_CONCURRENCY`). A request waits for one up to `_KEY_WAIT_SECONDS` or
its deadline, whichever comes first, and refuses retryable `service_unavailable` (503) at that
bound, when `_KEY_QUEUE_PER_THREAD` requests per thread already wait, or as soon as a swap
replaces the graph release it bound (`admission.bound_release_served`), as a request waiting for
a ledger reservation does. Keying resolves every request's roots from records alone
(`LiveRootSource(defer_renders=True)`): it renders nothing, reads no frame and no graph, and
takes no ledger reservation, so every refusal the records decide, and the pending body of a
`latest: "stored"` root still building, answers from it. A newest root (a Spec root, or a
dataset root under `latest: true`) reads the version its dataset's head records serve. When a
head's records cannot serve it, keying names every such dataset across the request's roots,
and one job on the work executor settles them all (`analysis_roots.settle_heads`): each head
judged as the definition door judges it, and the first
`DATASETS_ANALYSIS_SETTLE_INLINE_REBUILDS` stale heads rebuilt inline within the sync budget
once every other stale head's rebuild is submitted as an operation, one 202 naming every
rebuild past the budget or past that count. At most `DATASETS_ANALYSIS_SETTLE_MAX_CONCURRENCY`
settle jobs run at once on an instance; a request finding every place held waits up to
`_SETTLE_WAIT_SECONDS` for one, then refuses a retryable 503. The request is then keyed once
more over the versions settled. The caller holds one of its keying share across keying and
settling. A run or anchor that finds the stored frame of a newest root's version linked and
servable but its bytes gone (`analysis.HeadFrameUnreadable`) settles that head again with the
frame named, which rebuilds it, and runs once more; a second such refusal answers
`artifact_expired`. A run whose roots need a frame read or a render to be keyed is keyed on
its analysis thread, its newest roots reading the versions keying read, so no analysis thread
reads a head. Keying never waits on the ledger: a ledger slot entered on a keying thread
raises at once (`admission.keying_holds_no_bytes`), and the run is keyed on its analysis
thread, where the slot may wait, so a full ledger never holds a keying thread. That thread records on the
version's records the StatVars it counts from a stored frame for a trace that counts none, and
a sum the datasets door refuses, so keying reads both from records from then on. An anchor with a newest root is
resolved and settled the same way (`_anchor_key_job`) before it takes an analysis thread. A
head still unsettled where a root reads it, after the second key or on an analysis thread, as
when a registry change moves a posted id to another served definition between stages, answers
the pending body with no operations and `Retry-After` 5 and logs one
`datasets_analysis_heads_unsettled` line. A key that holds a stored answer whose frame
file is still served answers that body there (`analysis.stored_answer`), taking no analysis
thread and no ledger reservation, so stored answers keep answering while every analysis thread
computes. Any other run then waits for a thread of the analysis executor
(`DATASETS_ANALYSIS_MAX_CONCURRENCY`) as keying waits for its own, up to `_RUN_WAIT_SECONDS`
or its deadline with `_RUN_QUEUE_PER_THREAD` runs waiting per thread, refusing retryable
`service_unavailable` (503) at either bound or on a release swap, and computes the key it was
given, keying nothing again. An anchor and a verification wait for a thread under the same
bounds and queue, and while one waits every waiting run leaves free the threads it needs
(`_Reservations`), so runs queued for every thread never starve it. A key another request of
this process is computing answers the pending body, 202
with `Retry-After` 5 and no operations, so a retry after a timeout joins the one run and later
finds its answer stored. A run that holds its key reads the stored answer again before it
computes, so an answer another request stored after this one keyed answers as stored. The key is
released when the run ends, whether it succeeds or fails. The run holds one ledger reservation
for its frames, priced from its roots' records and its verbs before it reads any
(`pricing.analysis`): a price past the cap of the caller's class refuses `over_ceiling`
(`bytes`) before any wait. The request answers timeout (504) after
`DATASETS_ANALYSIS_TIMEOUT_SECONDS`, counted from admission over keying and computing together. A timeout while the run computes
leaves its thread running on to store the frame and answer. A timeout while it keys stores
nothing, since the run never reaches an analysis thread, and a retry keys it again.

A run's `Server-Timing` header and `datasets.timings` line carry phases whose sum covers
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

A `latest: "stored"` request keys through `dataset_store.snapshot.SharedVersionReads`, so the
roots' resolution, the stored answer's file check and a hit's derived manifest read each
version once for each set of revoking ids.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from code_index.query import CodeIndex
from dataset_store.snapshot import SharedVersionReads, stamped_reader
from datasets_api.admission import (
    SlotWhileKeying,
    bound_release_served,
    bounded_materialise_slot,
    keying_holds_no_bytes,
    refusing_materialise_waits,
)
from datasets_api.analysis import (
    STORED,
    UNPRICED,
    AnalysisBounds,
    AnalysisPending,
    AnalysisRecipeInvalid,
    AnalysisRequest,
    AnalysisStoreDiverges,
    AnalysisStores,
    AnalysisTooLarge,
    AnchorRequest,
    Answered,
    FrameUnavailable,
    HeadFrameUnreadable,
    HeadsUnsettled,
    Permit,
    PinnedRootRevoked,
    PlannedRoot,
    PreparedAnalysis,
    RecipeFrozen,
    RecipeNotMigrated,
    RenderNeeded,
    RootExpired,
    RootNotStored,
    RootRecipeMissing,
    RootRenderingUnreadable,
    RootSource,
    SeveralMembers,
    SpecRoot,
    VerificationCharge,
    answered_prepared,
    derived_facts_stamp,
    parsed_populations,
    prepare_analysis,
    resolve_roots,
    run_anchor,
    stored_answered,
    stored_heads,
    verify_analysis,
)
from datasets_api.analysis_roots import CarriedReads, LiveRootSource, settle_heads
from datasets_api.backpressure import Backpressure
from datasets_api.codes import CODE_CATALOG
from datasets_api.codes_analysis import ANALYSIS_STATUSES
from datasets_api.config import DatasetsBuildSettings
from datasets_api.current import DefinitionDeps
from datasets_api.delivery import record_analysis
from datasets_api.deps import Deps, DepsCell
from datasets_api.derived import record_facts
from datasets_api.doors.definition import (
    SERVING_EXCEPTION_EXEMPLARS,
    SERVING_EXCEPTION_TYPES,
    _run_retrieval,
    definition_deps,
)
from datasets_api.doors.derived import DerivedManifest, derived_manifest_model
from datasets_api.doors.mint_errors import MintBackpressure
from datasets_api.doors.refresh import RefreshRebuildFailed
from datasets_api.headers import NO_STORE_HEADERS
from datasets_api.ledger import CallerClass, admitting_as
from datasets_api.manifest_models import WarningModel
from datasets_api.move_facts import serving_facts_stamp
from datasets_api.operations.renewal import renew_on_hit
from datasets_api.operations.task_create_pool import joining_creates
from datasets_api.pricing import Price, class_cap
from datasets_api.principals import Grant, Principals, VerifyNotPermitted
from datasets_api.recipe_store import RunWarningsRefused
from datasets_api.refusals import classify_datasets_refusal
from datasets_api.replay_verdict import Frozen, FrozenReason
from datasets_api.timings import PhaseTimings, door_call, phase
from datasets_api.version import DATASETS_CAPABILITY_VERSION
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode, RetryMode
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_platform import ProblemSpec
from dfo_platform.caller import CallerHeaderInvalid, CallerUnresolved, resolve_caller
from dfo_platform.cloud_logging import JSON_FIELDS_ATTR
from dfo_platform.doors import DoorContribution, route_registry_endpoints
from dfo_platform.problem import Envelope, Refusal, log_problem
from dfo_platform.trace import get_trace_id
from dfo_platform.wire import is_none

logger = logging.getLogger(__name__)

_ANALYSIS_PATH = "/api/datasets/analysis"
_ANCHOR_PATH = "/api/datasets/analysis/anchor"
_ENVELOPE = Envelope(catalogue=CODE_CATALOG, capability_version=DATASETS_CAPABILITY_VERSION)
_CORRECT = RetryMode.CORRECT_AND_RETRY.value


class AnalysisBackpressure(Backpressure):
    """Every analysis thread is busy. Maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    def __init__(self) -> None:
        super().__init__("the analysis door is at its concurrent capacity right now; retry")


# The `Retry-After` of a request past its caller's share. A share frees as one of the caller's
# own requests ends, and a stored answer keys in well under a second.
_OVER_SHARE_RETRY_AFTER_S = 2


class CallerOverShare(Refusal):
    """The caller already holds its share of one stage of the door on this instance. Maps to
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


class StatVarsSummed(BaseModel):
    """A root whose groupby summed its StatVars into one series, the version it summed into
    and how many StatVars with data it summed (its `sum_variables` step's `summed.count`)."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(description="the dataset id of the root")
    content_version: str = Field(description="the version the root's groupby sum renders")
    count: int = Field(ge=2, description="how many StatVars with data the sum added, at least 2")


class RootVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(description="the dataset id of the root")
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

    spec_id: str = Field(description="the dataset id the roots read")
    content_version: str = Field(description="the version the dataset's stored head names")
    freshness: Literal["current", "pending", "stale"] = Field(
        description="how recently the head was confirmed: `current` inside the recheck "
        "window, `pending` past it with a check queued or running, `stale` past it with no "
        "check running"
    )


class ExclusionCount(BaseModel):
    """The rows a result leaves out for one reason on one side."""

    # The rows a result leaves out for one reason on one side
    # (`dfo_client_contract.analysis_summary.exclusion_counts`).

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(
        description="why the rows are left out, as the summary's exclusions name it"
    )
    side: str | None = Field(
        description="the input of a two-sided verb that the rows belong to. Null when the "
        "exclusion has no side"
    )
    rows: int = Field(ge=0, description="how many rows are left out for this reason")


class AnalysisReady(BaseModel):
    """The stored frame of a computed tree. A request without `include` and `latest:
    "stored"` receives the body it always has, `summary` included."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ready"] = Field(
        default="ready", description="always `ready`, which tells this body from a `pending` one"
    )
    ref: dict[str, JsonValue] = Field(description="the format 2 DatasetRef naming the frame")
    frame_content_version: str = Field(
        pattern=r"^cv_[0-9a-f]{32}$",
        description="the content version of the stored frame, `cv_` and 32 lowercase "
        "hexadecimal digits",
    )
    output_digest: str = Field(
        pattern=r"^out_[0-9a-f]{32}$",
        description="the digest of the result, `out_` and 32 lowercase hexadecimal digits. "
        "Equal results share it",
    )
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
    rows: int = Field(ge=0, description="the number of rows in the result frame")
    role_keys: list[str] = Field(
        description="the columns that name the entities of each row, such as the place or "
        "the origin and destination of a flow"
    )
    stat_var_count: int = Field(
        ge=0, description="the number of distinct StatVars the result frame holds"
    )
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
    time: dict[str, JsonValue] = Field(
        description="what the result's time period stands for: `kind` `observation` for a "
        "single observation, or `interval` with the `start` and `end` of the span the result "
        "collapsed"
    )
    execution_identity: dict[str, str] = Field(
        description="the versions that computed the frame: `engine_version`, "
        "`frame_grammar_version` and `reduction_policy_version`"
    )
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

    spec_id: str = Field(description="the dataset id of the root that cannot be read")
    content_version: str = Field(description="the version the root names")
    code: str = Field(description="the Datasets code a run refuses the root with")
    reason: str = Field(description="why the root cannot be read, in words")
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
    """A tree computed again at the versions it names, beside the frame stored under its pair."""

    # A tree computed again at the versions it names, beside the frame stored under its pair
    # (`analysis.Verification`).

    model_config = ConfigDict(extra="forbid")

    status: Literal["verified"] = Field(
        default="verified", description="always `verified`, which tells this body from a ready one"
    )
    outcome: Literal[
        "same", "rendering_unproven", "different", "not_stored", "roots_unavailable"
    ] = Field(
        description="`same` when the new frame matches the stored one; `rendering_unproven` "
        "when it matches but a root's recorded options may belong to another request, so the "
        "stored frame's rendering cannot be proved; `different` when it does not match; "
        "`not_stored` when no frame is stored under the pair; `roots_unavailable` when a root "
        "cannot be read at its version"
    )
    frame: dict[str, str] | None = Field(
        description="the dataset id and content version that the computation names. Null "
        "when the computation produced no frame"
    )
    frame_content_version: str | None = Field(
        pattern=r"^cv_[0-9a-f]{32}$",
        description="the content version of the frame the computation produced. Null when "
        "it produced none",
    )
    output_digest: str | None = Field(
        pattern=r"^out_[0-9a-f]{32}$",
        description="the digest of the computed result. Null when the computation produced none",
    )
    stored: dict[str, str] | None = Field(
        description="the dataset id and content version of the stored frame compared with. "
        "Null when no frame is stored under the pair"
    )
    stored_frame_content_version: str | None = Field(
        pattern=r"^cv_[0-9a-f]{32}$",
        description="the content version of the frame stored under that pair. Null when "
        "none is stored",
    )
    stored_output_digest: str | None = Field(
        pattern=r"^out_[0-9a-f]{32}$",
        description="the stored frame's output digest, read when the two content versions "
        "differ. Null otherwise",
    )
    stored_execution_identity: str | None = Field(
        description="the execution identity the stored frame's recipe records, as its three "
        "versions joined with `|`. Null when no frame is stored"
    )
    execution_identity: dict[str, str] = Field(
        description="the versions that computed the frame: `engine_version`, "
        "`frame_grammar_version` and `reduction_policy_version`"
    )
    refusal_code: str | None = Field(
        description="the engine's refusal code, or `over_ceiling`, that the computation met. "
        "Null when it ran to the end"
    )
    refusal_reason: str | None = Field(
        description="the reason that goes with `refusal_code`. Null when there is no refusal"
    )
    unavailable_roots: list[UnavailableRootBody] = Field(
        description="each root that cannot be read at its version, with its code. Empty "
        "when every root can be read"
    )
    unproven_roots: list[dict[str, str]] = Field(
        description=(
            "the dataset pair of each root an expanded recipe marks rendering_shared, whose "
            "recorded options may be another request's"
        )
    )


class AnalysisPendingBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pending"] = Field(
        default="pending", description="always `pending`, which tells this body from a ready one"
    )
    retry_after_s: float = Field(
        description="seconds to wait before sending the same request again"
    )
    operations: list[str] = Field(description="the queued rebuilds the run waits on")


class LeftOutSeriesBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: int = Field(ge=0, description="the population the series belongs to, by position")
    coordinates: dict[str, str] = Field(
        description="the series' coordinates, as column name to value"
    )


class AnchorAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    period: str = Field(description="the latest period, as the data writes periods")
    rule: str = Field(description="the name of the rule that chose the period")
    left_out: list[LeftOutSeriesBody] = Field(
        description="the series that do not report the period. Empty when every series does"
    )
    roots: list[RootVersion] = Field(
        description="the dataset versions the period was taken over, each with the dataset "
        "version its rendering derives from"
    )


def _refused(exc: Exception) -> JSONResponse:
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


def _pending(pending: AnalysisPending) -> JSONResponse:
    body = AnalysisPendingBody(
        retry_after_s=pending.retry_after_s, operations=list(pending.operations)
    )
    return JSONResponse(
        body.model_dump(mode="json"),
        status_code=202,
        headers={**NO_STORE_HEADERS, "Retry-After": str(max(1, round(pending.retry_after_s)))},
    )


def _unsettled(unsettled: HeadsUnsettled, *, route: str) -> AnalysisPending:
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


def _caller_share_key(request: Request, deps: Deps, *, route: str) -> str:
    """Log the caller of `request` and return the key its share counts under. A caller the
    service cannot name logs as unresolved and counts under `_UNRESOLVED_CALLER`."""
    try:
        key: str | None = resolve_caller(request, deps.settings.caller).key
    except (CallerUnresolved, CallerHeaderInvalid):
        key = None
    logger.info("analysis call", extra={JSON_FIELDS_ATTR: {"route": route, "caller": key}})
    return _UNRESOLVED_CALLER if key is None else key


def classify_analysis_exception(exc: BaseException) -> ProblemSpec | None:
    """An analysis refusal raised outside the routes' own handling, at its status, else the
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
    """The ledger reservation a run holds while it reads its root frames, computes and
    stores: the price it is given (`analysis.run_price`), which refuses past the caller's
    class cap before it gets here."""

    def permit(price: Price) -> AbstractContextManager[object]:
        return bounded_materialise_slot(
            current.materialise_ledger,
            charge=price,
            wait_seconds=current.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        )

    return permit


def verification_charge(current: Deps, deps: DefinitionDeps) -> VerificationCharge:
    """How a verification run by the caller in context reserves (`analysis.verify_analysis`):
    its price, through a run's permit (`analysis_permit`), within the cap of the caller's
    class, a background caller held to the outside class's cap (`pricing.class_cap`). The
    verification job reserves inside `admission.refusing_materialise_waits`, so it never
    waits. A background caller whose price passes its own cap declines at the reservation
    (`admission.bounded_materialise_slot`)."""
    ledger = current.materialise_ledger
    if ledger is None:
        return UNPRICED
    return VerificationCharge(cap=class_cap(ledger), reserve=analysis_permit(current, deps))


# The `Retry-After` of a request that joins a run already computing its key.
_JOIN_RETRY_AFTER_S = 5.0


class RunningAnalyses:
    """The request keys this process is computing.

    One instance serves every caller that runs a keyed analysis in the process: the analysis
    door, and the live share slot check (`presentation_api.newest_frames`) when the app mounts
    both surfaces. So a key computes once, and every other caller answers pending meanwhile.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._keys: set[str] = set()

    @contextmanager
    def claim(self, key: str) -> Iterator[None]:
        """Hold `key` while the block runs, and release it however the block ends.

        Raises:
            AnalysisPending: Another request holds `key`, with no operations and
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
_VERIFY_HEADROOM = 1


def _verify_job(
    *, deps: DefinitionDeps, current: Deps, body: AnalysisRequest, trace_id: str | None
) -> dict[str, Any]:
    """Verify `body` as the ledger's outside class (`ledger.admitting_as`), reserving every
    charge without waiting (`refusing_materialise_waits`), so it is taken within the outside
    cap and only when no ask waits ahead of it. Its source is given no settled versions, so it
    settles no head: a request validated for `verify` names no newest root, and one that did
    would raise `HeadsUnsettled` here.

    Raises:
        AnalysisBackpressure: A reservation could not be taken at once.
    """
    bounds = analysis_bounds(current)
    try:
        with admitting_as(CallerClass.outside), refusing_materialise_waits():
            verification = verify_analysis(
                body,
                source=LiveRootSource(
                    deps=deps,
                    recipes=current.recipe_store,
                    render=False,
                    defer_renders=True,
                    settled={},
                ),
                stores=analysis_stores(current, deps=deps),
                bounds=bounds,
                charge=verification_charge(current, deps),
                trace_id=trace_id,
            )
    except MintBackpressure:
        raise AnalysisBackpressure() from None
    return AnalysisVerified.model_validate(verification.body()).model_dump(mode="json")


def _admit_verify(request: Request, settings: DatasetsBuildSettings) -> None:
    """Admit a `verify` request from the caller holding the `verify` grant alone.

    Raises:
        VerifyNotPermitted: The caller lacks the grant.
    """
    Principals.resolve(settings=settings).require(Grant.verify)(request)


@dataclass(frozen=True, kw_only=True)
class _Keyed:
    """A run keyed on the analysis key executor: the source that resolved its roots, which
    the run reads them through, and the prepared run, or the stored answer of its key. A run
    whose roots cannot be keyed from records holds neither: `unsettled` names the newest
    datasets whose heads need settling first (`HeadsUnsettled`), and with none a root needs
    a frame read to be keyed (`RenderNeeded`), so the run is prepared on its analysis thread.
    `versions` is the dataset version each newest dataset the key read, by its served id,
    which every later stage reads in place of its head."""

    body: AnalysisRequest
    source: RootSource | None
    prepared: PreparedAnalysis | None
    answer: dict[str, Any] | None
    versions: Mapping[str, str] = field(default_factory=dict)
    unsettled: Mapping[str, str] = field(default_factory=dict)


def _wants_summary(body: AnalysisRequest) -> bool:
    """Whether `body`'s 200 carries `summary`: always without `include`, else when named."""
    return body.include is None or "summary" in body.include


def _ready(
    answer: Answered,
    *,
    body: AnalysisRequest,
    prepared: PreparedAnalysis,
    current: Deps,
    code_index: CodeIndex,
) -> dict[str, Any]:
    """The 200 of `body` from the stored or computed `answer`: `summary` only when the request
    asks for it, `resolved_roots` for a `latest: "stored"` request, composed from the heads its
    roots resolved to, and the derived manifest of the answer's pair read now when `include`
    names it, stating the record of move facts the summary states (`Answered.record`), so one
    response states one record whatever a concurrent run wrote since it was read, under the
    overlap policy of `code_index`, the code index the run's roots read, so the manifest's
    warnings follow the answer's. A request naming neither member gets `answer` as stored.

    Raises:
        SnapshotNotFound, SnapshotRevoked, ArtifactExpired: As the derived manifest route.
    """
    ready = dict(answer.body)
    if not _wants_summary(body):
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


def _key_job(
    *,
    deps: DefinitionDeps,
    current: Deps,
    body: AnalysisRequest,
    trace_id: str | None,
    settled: Mapping[str, str],
    carried: CarriedReads,
) -> _Keyed:
    """Key `body` (`analysis.prepare_analysis`) from records alone and read the answer stored
    under its key. Its roots resolve with renders deferred (`LiveRootSource` `defer_renders`),
    and a newest root reads the version `settled` names for its dataset, else the one its
    head's records serve, so keying renders nothing, reads no frame and no graph, takes no
    ledger reservation and writes nothing a version state holds (it writes a head read mark and
    may queue renewals and head checks). A head the records cannot serve is named in
    `_Keyed.unsettled`, every one across the roots, for the settle stage. A `latest:
    "stored"` request's reads share each version's record, state and locations
    (`SharedVersionReads`): the roots' resolution, the stored answer's file check and the
    derived manifest of a hit read each once for each set of revoking ids. The sharing ends
    with this job. The source it hands a run that misses, and that run's own reads on its
    analysis thread, read the stores as they stand then, so a version revoked or renewed since
    keying is judged anew. Any ledger slot keying reaches raises at once
    (`admission.keying_holds_no_bytes`), and the run is keyed on its analysis thread, as one
    that needs a render is."""
    with keying_holds_no_bytes():
        if body.latest != STORED:
            return _keyed(
                deps=deps,
                current=current,
                body=body,
                trace_id=trace_id,
                settled=settled,
                carried=carried,
            )
        reads = SharedVersionReads(stamped_reader(current.snapshot_reader, deps.facts_stamp))
        try:
            return _keyed(
                deps=replace(deps, snapshot_reader=reads),
                current=replace(current, snapshot_reader=reads),
                body=body,
                trace_id=trace_id,
                settled=settled,
                carried=carried,
            )
        finally:
            reads.close()


def _keyed(
    *,
    deps: DefinitionDeps,
    current: Deps,
    body: AnalysisRequest,
    trace_id: str | None,
    settled: Mapping[str, str],
    carried: CarriedReads,
) -> _Keyed:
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
        return _Keyed(
            body=body,
            source=None,
            prepared=None,
            answer=None,
            versions=source.versions,
            unsettled=unsettled.heads,
        )
    except (RenderNeeded, SlotWhileKeying):
        return _Keyed(
            body=body,
            source=None,
            prepared=None,
            answer=None,
            versions=source.versions,
        )
    answer = stored_answered(
        prepared,
        stores=analysis_stores(current, deps=deps),
        summary=_wants_summary(body),
        on_hit=renew_on_hit(current),
    )
    return _Keyed(
        body=body,
        source=source,
        prepared=prepared,
        versions=source.versions,
        answer=None
        if answer is None
        else _ready(
            answer, body=body, prepared=prepared, current=current, code_index=deps.code_index
        ),
    )


def _analysis_job(
    *,
    deps: DefinitionDeps,
    current: Deps,
    keyed: _Keyed,
    trace_id: str | None,
    running: RunningAnalyses,
    carried: CarriedReads,
) -> dict[str, Any]:
    """Compute and store the keyed run, joining a run of its key this process is computing.
    The answer stored under the key since it was keyed answers in its place. A run keying
    could not prepare from records is prepared here, rendering what its roots need, its newest
    roots reading the versions keying read (`_Keyed.versions`), so it reads no head, and
    marking its reads in the request's `carried`, so it marks no read keying marked. A run
    with a root that pins a file is prepared here again even when keying prepared it, so each
    pin is judged against the link the run reads (`LiveRootSource._pinned_link`) and a link
    replaced since keying refuses (`PinnedFileReplaced`). It reads the versions keying read
    and the StatVars any earlier source of the request read (`RequestFacts.stat_vars`), so
    its unpinned roots read no head and no stored frame again."""
    stores = analysis_stores(current, deps=deps)
    body, source, prepared = keyed.body, keyed.source, keyed.prepared
    if (
        prepared is None
        or source is None
        or any(root.pinned is not None for root in prepared.resolved)
    ):
        source = LiveRootSource(
            deps=deps, recipes=current.recipe_store, settled=keyed.versions, carried=carried
        )
        prepared = prepare_analysis(
            body, source=source, bounds=analysis_bounds(current), trace_id=trace_id
        )
    with running.claim(prepared.key):
        answer = stored_answered(
            prepared,
            stores=stores,
            summary=_wants_summary(body),
            on_hit=renew_on_hit(current),
        )
        if answer is None:
            answer = answered_prepared(
                prepared,
                source=source,
                stores=stores,
                bounds=analysis_bounds(current),
                permit=analysis_permit(current, deps),
                trace_id=trace_id,
            )
    return _ready(answer, body=body, prepared=prepared, current=current, code_index=deps.code_index)


@dataclass(frozen=True, kw_only=True)
class _AnchorKeyed:
    """An anchor's roots resolved from records on the analysis key executor: `versions` and
    `unsettled` as `_Keyed`'s."""

    versions: Mapping[str, str]
    unsettled: Mapping[str, str]


def _reads_newest(body: AnchorRequest) -> bool:
    """Whether a root of `body` reads its dataset's newest version: a Spec root, or any root
    under `latest: true`. Under `latest: "stored"` every root reads its stored head."""
    if body.latest == STORED:
        return False
    return body.latest is True or any(isinstance(root, SpecRoot) for root in body.roots)


def _anchor_key_job(
    *,
    deps: DefinitionDeps,
    current: Deps,
    body: AnchorRequest,
    trace_id: str | None,
    settled: Mapping[str, str],
    carried: CarriedReads,
) -> _AnchorKeyed:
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
        return _AnchorKeyed(versions=source.versions, unsettled=unsettled.heads)
    except (RenderNeeded, SlotWhileKeying):
        pass
    return _AnchorKeyed(versions=source.versions, unsettled={})


def _anchor_job(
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


async def _once_more_if_unreadable(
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


# The longest a request waits for a thread of the analysis key executor, as the shares door waits
# for its own. Warm keys take well under a second, so a burst of stored answers queues within it.
_KEY_WAIT_SECONDS = 5.0
# The requests that may wait for each thread of the analysis key executor. One more refuses 503
# at once, so the waits polling the executor's semaphore stay few.
_KEY_QUEUE_PER_THREAD = 4
# The longest a run with no stored answer, an anchor or a verification waits for an analysis
# thread, and the requests that may wait for each one, so two readers that miss at once both
# compute in turn within the bound.
_RUN_WAIT_SECONDS = 5.0
_RUN_QUEUE_PER_THREAD = 4
# The longest a request waits for a settle place (`analysis_settle_max_concurrency`), as long
# as it waits for a keying thread, and how often it looks for one, as an executor's admission
# polls (`door_executor.DoorExecutor.run`).
_SETTLE_WAIT_SECONDS = 5.0
_SETTLE_POLL_SECONDS = 0.02


class _SettlePlaces:
    """The settle places held on an instance. A request takes one on the event loop, and the
    executor future's done callback gives it back, on the worker thread or the event loop."""

    def __init__(self) -> None:
        self._held = 0
        self._lock = threading.Lock()

    def take(self, limit: int) -> bool:
        """Take a place while fewer than `limit` are held, and return whether it did."""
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


class _CallerShares:
    """The requests each caller has in one stage of the door, waiting for or holding a thread.
    Read and written on the event loop alone, as the stage's own count is. A caller holding
    none has no entry, so the map holds only callers with requests in flight."""

    def __init__(self, stage: Literal["keying", "computing"]) -> None:
        self._stage: Literal["keying", "computing"] = stage
        self._held: dict[str, int] = {}

    @contextmanager
    def hold(self, caller: str, *, share: int, timings: PhaseTimings) -> Iterator[None]:
        """Count one request of `caller` while the block runs, and release it however the
        block ends.

        Raises:
            CallerOverShare: `caller` already holds `share`, counted on `timings` as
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


def _share(setting: int | None, *, pool_size: int, queue_per_thread: int) -> int:
    """A caller's share of a stage: `setting`, else half the stage's in-flight bound, at
    least 1."""
    if setting is not None:
        return setting
    return max(1, pool_size * (1 + queue_per_thread) // 2)


class _Reservations:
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
type _Answering = Callable[[Deps, DefinitionDeps, PhaseTimings, str], Awaitable[dict[str, Any]]]


class _AnalysisRoutes:
    """The door's two handlers over the surface's dependency cell."""

    def __init__(self, cell: DepsCell, *, running: RunningAnalyses) -> None:
        self._cell = cell
        self._analysis_job = functools.partial(_analysis_job, running=running)
        # The requests waiting for or holding a thread of the analysis key executor, and of the
        # analysis executor for a run, an anchor or a verification. Read and written on the
        # event loop alone.
        self._keying = 0
        self._running = 0
        # The places settle jobs hold on the work executor (`analysis_settle_max_concurrency`).
        self._settling = _SettlePlaces()
        # The same requests counted by caller, each caller to its share of the stage.
        self._keying_shares = _CallerShares("keying")
        self._running_shares = _CallerShares("computing")
        self._reservations = _Reservations()

    async def _run(
        self,
        answering: _Answering,
        *,
        name: str,
        request: Request,
        record: Callable[[dict[str, Any]], None] | None = None,
    ) -> JSONResponse:
        """Answer door `name` with `answering`. A door given `record` delivers: `record`
        records its answer for the call's `datasets.delivery` line."""
        current = self._cell.get()
        caller = _caller_share_key(request, current, route=name)
        deps = definition_deps(
            current, deadline=time.monotonic() + current.settings.analysis_timeout_seconds
        )
        with door_call(name, logger=logger, delivers=record is not None) as call:
            # A `latest: "stored"` root's head check task create runs beside the rest of
            # the call.
            async with joining_creates(call.timings):
                try:
                    answer = await answering(current, deps, call.timings, caller)
                except AnalysisPending as pending:
                    outcome: JSONResponse = _pending(pending)
                except HeadsUnsettled as unsettled:
                    outcome = _pending(_unsettled(unsettled, route=name))
                except (AnalysisRefused, Refusal) as refused:
                    outcome = _refused(refused)
                else:
                    if record is not None:
                        record(answer)
                    started = time.perf_counter()
                    outcome = JSONResponse(answer, headers=dict(NO_STORE_HEADERS))
                    call.timings.record("serialise", (time.perf_counter() - started) * 1000)
        outcome.headers["Server-Timing"] = call.server_timing
        return call.delivered(outcome)

    async def _on_analysis_thread(
        self,
        job: Callable[..., Any],
        *,
        current: Deps,
        deps: DefinitionDeps,
        timings: PhaseTimings,
        caller: str,
        headroom: int = 0,
        reserve: bool = False,
        **kwargs: object,
    ) -> Any:
        """Run `job` on a thread of the analysis executor, waiting for one up to
        `_RUN_WAIT_SECONDS` or the deadline, with `_RUN_QUEUE_PER_THREAD` requests waiting per
        thread, and refusing 503 past either bound or once a swap replaces the release the
        request bound. `caller` waits or holds one of its share of the stage meanwhile. `headroom`
        is the threads that must stay free after `job` takes one. A
        `reserve` job, an anchor or a verification, holds the threads it needs while it waits,
        and a run waiting beside it leaves them free (`_Reservations`), so runs queued for
        every thread never starve it.

        Raises:
            CallerOverShare: `caller` already holds its share of the stage.
            AnalysisBackpressure: As above.
        """
        assert deps.deadline is not None
        executor = current.analysis_executor
        share = _share(
            current.settings.analysis_max_per_caller,
            pool_size=executor.pool_size,
            queue_per_thread=_RUN_QUEUE_PER_THREAD,
        )
        with self._running_shares.hold(caller, share=share, timings=timings):
            if self._running >= executor.pool_size * (1 + _RUN_QUEUE_PER_THREAD):
                raise AnalysisBackpressure()
            reservations = self._reservations
            token = reservations.add(1 + headroom) if reserve else None

            def started(**arguments: object) -> Any:
                if token is not None:
                    reservations.drop(token)
                return job(**arguments)

            self._running += 1
            try:
                return await _run_retrieval(
                    executor,
                    started,
                    deps=deps,
                    timings=timings,
                    refuse=AnalysisBackpressure,
                    wait_seconds=min(_RUN_WAIT_SECONDS, max(0.0, deps.deadline - time.monotonic())),
                    headroom=headroom if reserve else reservations.headroom,
                    keep_waiting=bound_release_served(),
                    timed_hop=True,
                    on_done=None,
                    current=current,
                    **kwargs,
                )
            finally:
                self._running -= 1
                if token is not None:
                    reservations.drop(token)

    def _on_analysis_executor(self, job: Any, *, body: BaseModel, headroom: int = 0) -> _Answering:
        """Answer with `job`, a verification, on a thread of the analysis executor
        (`_on_analysis_thread`). `headroom` is the threads that must stay free after
        `job` takes one."""

        async def answering(
            current: Deps, deps: DefinitionDeps, timings: PhaseTimings, caller: str
        ) -> dict[str, Any]:
            return await self._on_analysis_thread(
                job,
                current=current,
                deps=deps,
                timings=timings,
                caller=caller,
                headroom=headroom,
                reserve=True,
                body=body,
                trace_id=get_trace_id(),
            )

        return answering

    async def _on_key_thread[K: _Keyed | _AnchorKeyed](
        self,
        job: Callable[..., K],
        *,
        current: Deps,
        deps: DefinitionDeps,
        timings: PhaseTimings,
        body: AnalysisRequest | AnchorRequest,
        trace_id: str | None,
        settled: Mapping[str, str],
        carried: CarriedReads,
    ) -> K:
        """Key `body` on a thread of the analysis key executor (`_key_job`, or
        `_anchor_key_job` for an anchor), waiting for one as the module docstring says. The
        caller holds its keying share.

        Raises:
            AnalysisBackpressure: As above.
        """
        assert deps.deadline is not None
        executor = current.analysis_key_executor
        if self._keying >= executor.pool_size * (1 + _KEY_QUEUE_PER_THREAD):
            raise AnalysisBackpressure()
        self._keying += 1
        try:
            return await _run_retrieval(
                executor,
                job,
                deps=deps,
                timings=timings,
                refuse=AnalysisBackpressure,
                wait_seconds=min(_KEY_WAIT_SECONDS, max(0.0, deps.deadline - time.monotonic())),
                keep_waiting=bound_release_served(),
                timed_hop=True,
                current=current,
                body=body,
                trace_id=trace_id,
                settled=settled,
                carried=carried,
            )
        finally:
            self._keying -= 1

    async def _settled[K: _Keyed | _AnchorKeyed](
        self,
        job: Callable[..., K],
        *,
        current: Deps,
        deps: DefinitionDeps,
        timings: PhaseTimings,
        caller: str,
        body: AnalysisRequest | AnchorRequest,
        trace_id: str | None,
        carried: CarriedReads,
        unusable: Mapping[str, str] | None = None,
    ) -> K:
        """Key `body` with `job` on the analysis key executor, settle the newest heads it
        names in one job on the work executor (`_settle`), and key it once more over the
        versions settled. `unusable` maps a served id to a stored frame of its head's version a
        run found unreadable (`HeadFrameUnreadable`), and those heads are settled too, the
        frame named, whatever keying named. Both keyings mark their reads in the request's
        `carried`. The caller holds one of its keying share across the three stages.

        Raises:
            CallerOverShare: `caller` already holds its keying share.
            AnalysisBackpressure: An executor stays full, or the settle places do, as the
                module docstring says.
            AnalysisPending: A rebuild runs past the inline budget, every one named.
            HeadsUnsettled: The second key still names heads to settle.
        """
        share = _share(
            current.settings.analysis_key_max_per_caller,
            pool_size=current.analysis_key_executor.pool_size,
            queue_per_thread=_KEY_QUEUE_PER_THREAD,
        )
        key = functools.partial(
            self._on_key_thread,
            job,
            current=current,
            deps=deps,
            timings=timings,
            body=body,
            trace_id=trace_id,
            carried=carried,
        )
        with self._keying_shares.hold(caller, share=share, timings=timings):
            keyed = await key(settled={})
            heads = {**keyed.unsettled, **{spec_id: spec_id for spec_id in unusable or {}}}
            if not heads:
                return keyed
            settled = await self._settle(
                current=current,
                deps=deps,
                timings=timings,
                heads=heads,
                trace_id=trace_id,
                unusable=unusable or {},
            )
            keyed = await key(settled={**keyed.versions, **settled})
            if keyed.unsettled:
                raise HeadsUnsettled(keyed.unsettled)
            return keyed

    async def _settle(
        self,
        *,
        current: Deps,
        deps: DefinitionDeps,
        timings: PhaseTimings,
        heads: Mapping[str, str],
        trace_id: str | None,
        unusable: Mapping[str, str],
    ) -> dict[str, str]:
        """Settle `heads` in one job on the work executor (`analysis_roots.settle_heads`),
        holding one of the `analysis_settle_max_concurrency` settle places from before the job
        waits for a thread until it ends. The executor future's completion gives the place
        back, so a job still running after its request timed out keeps it, and a job never
        submitted gives it back at once. A request finding every place held polls for one, on
        the event loop, for at most `_SETTLE_WAIT_SECONDS` and the request's deadline.

        Raises:
            AnalysisBackpressure: No settle place, or no work-executor thread, came free.
            As `settle_heads`.
        """
        assert deps.deadline is not None
        limit = current.settings.analysis_settle_max_concurrency
        waited_by = time.monotonic() + min(
            _SETTLE_WAIT_SECONDS, max(0.0, deps.deadline - time.monotonic())
        )
        while not self._settling.take(limit):
            if time.monotonic() >= waited_by:
                raise AnalysisBackpressure()
            await asyncio.sleep(_SETTLE_POLL_SECONDS)
        return await _run_retrieval(
            current.work_executor,
            settle_heads,
            deps=deps,
            timings=timings,
            refuse=AnalysisBackpressure,
            wait_seconds=min(_KEY_WAIT_SECONDS, max(0.0, deps.deadline - time.monotonic())),
            keep_waiting=bound_release_served(),
            timed_hop=True,
            on_done=self._settling.give,
            heads=heads,
            trace_id=trace_id,
            unusable=unusable,
        )

    def _keyed_run(self, body: AnalysisRequest) -> _Answering:
        """Key `body` and read its stored answer on the analysis key executor, settling the
        newest heads keying names on the work executor in between, then compute any other run
        on the analysis executor. A run that finds a newest root's stored frame unreadable
        (`HeadFrameUnreadable`) settles that head again, the frame named, and runs once more;
        meeting it again, it refuses `artifact_expired`. The caller holds one of its keying
        share across keying and settling, and one of its computing share while it waits for or
        holds an analysis thread."""

        async def answering(
            current: Deps, deps: DefinitionDeps, timings: PhaseTimings, caller: str
        ) -> dict[str, Any]:
            trace_id = get_trace_id()
            # Every source of the request, across a run again on an unreadable frame, marks
            # each read once.
            carried = CarriedReads()

            async def run(unusable: Mapping[str, str] | None) -> dict[str, Any]:
                keyed = await self._settled(
                    _key_job,
                    current=current,
                    deps=deps,
                    timings=timings,
                    caller=caller,
                    body=body,
                    trace_id=trace_id,
                    carried=carried,
                    unusable=unusable,
                )
                if keyed.answer is not None:
                    return keyed.answer
                return await self._on_analysis_thread(
                    self._analysis_job,
                    current=current,
                    deps=deps,
                    timings=timings,
                    caller=caller,
                    keyed=keyed,
                    trace_id=trace_id,
                    carried=carried,
                )

            return await _once_more_if_unreadable(run)

        return answering

    async def post_analysis(self, body: AnalysisRequest, request: Request) -> JSONResponse:
        """Compute a recipe tree and store its frame. Answers the stored frame's format 2 ref,
        `pending` while a root builds, or the refusal with its fix. With `verify`, compute it
        again at the versions its roots name, storing nothing, for the `verify` grant's holder."""
        if body.verify:
            _admit_verify(request, self._cell.get().settings)
            return await self._run(
                self._on_analysis_executor(_verify_job, body=body, headroom=_VERIFY_HEADROOM),
                name="analysis_verify",
                request=request,
            )
        return await self._run(
            self._keyed_run(body), name="analysis", request=request, record=record_analysis
        )

    def _anchored(self, body: AnchorRequest) -> _Answering:
        """Answer the anchor `body` on a thread of the analysis executor (`_anchor_job`). Its
        populations are parsed first (`analysis.parsed_populations`), so populations that do not parse
        refuse before any root is resolved or head settled. An anchor with a newest root then
        settles its heads as a run does (`_settled`), so its analysis thread reads the versions
        keying read and settles no head, and settles a head whose frame it finds unreadable
        once more as a run does (`_keyed_run`)."""

        async def answering(
            current: Deps, deps: DefinitionDeps, timings: PhaseTimings, caller: str
        ) -> dict[str, Any]:
            trace_id = get_trace_id()
            parsed_populations(body)
            carried = CarriedReads()

            async def run(unusable: Mapping[str, str] | None) -> dict[str, Any]:
                versions: Mapping[str, str] = {}
                if _reads_newest(body):
                    keyed = await self._settled(
                        _anchor_key_job,
                        current=current,
                        deps=deps,
                        timings=timings,
                        caller=caller,
                        body=body,
                        trace_id=trace_id,
                        carried=carried,
                        unusable=unusable,
                    )
                    versions = keyed.versions
                return await self._on_analysis_thread(
                    _anchor_job,
                    current=current,
                    deps=deps,
                    timings=timings,
                    caller=caller,
                    reserve=True,
                    body=body,
                    trace_id=trace_id,
                    versions=versions,
                    carried=carried,
                )

            return await _once_more_if_unreadable(run)

        return answering

    async def post_anchor(self, body: AnchorRequest, request: Request) -> JSONResponse:
        """The latest period of the roots over the populations, and the series it leaves
        out. Stores nothing."""
        return await self._run(self._anchored(body), name="analysis_anchor", request=request)


def build_analysis_door(*, deps: DepsCell, running: RunningAnalyses) -> DoorContribution:
    """Build the analysis door over the surface's dependency cell. `running` holds the keys
    the process computes, shared with every other caller that runs a keyed analysis."""
    routes = _AnalysisRoutes(deps, running=running)
    router = APIRouter()
    router.add_api_route(
        _ANALYSIS_PATH,
        routes.post_analysis,
        methods=["POST"],
        name="post_analysis",
        # `verify` answers `AnalysisVerified`, every other request `AnalysisReady`.
        response_model=AnalysisReady | AnalysisVerified,
        responses={202: {"model": AnalysisPendingBody}},
        summary="Run an analysis",
        description=(
            "Compute a tree of analysis steps over dataset versions and return the stored "
            "result frame. A step names a `verb` (such as `aggregate`, `filter`, `growth`, "
            "`rank`, `compare`, `share_of` or `join`), its `arguments` and its `inputs`. The "
            "leaves of the tree are dataset roots. A tree holds at most 64 nodes. Each root "
            "reads the version it names. Set `latest` to `true` to read each dataset's "
            'current version, rebuilt when its head is stale, or to `"stored"` to read the '
            "version its stored head names without a rebuild. The same tree over the same "
            "versions returns the stored answer.\n\n"
            "The `200` body, `AnalysisReady`, names the frame by `ref` and `frame_content_version`, "
            "and carries a `summary` of the top step, the shape of the result, the periods the "
            "recipe states relative to the latest, and any warnings. `include` chooses the "
            "optional members: `summary` and `manifest`. Download the frame through the "
            "dataset routes under `/api/datasets/derived`.\n\n"
            "A run that must wait for a dataset still building answers `202` with "
            "`status` `pending`, the queued `operations` and `retry_after_s`; send the same "
            "request again after the `Retry-After` header's seconds. A request that "
            "another request is already computing answers the same way, so a retry joins the "
            "one run.\n\n"
            "Set `verify` to `true` to compute the tree again at the versions it names and "
            "compare the result with the stored frame. The answer is `AnalysisVerified`. "
            "Nothing is stored. A caller without the `verify` grant answers `403` "
            "with code `verify_not_permitted`. A verification reads the versions the roots "
            "name, so it cannot be combined with `latest` or `include`, which answer `400` "
            "with code `request_invalid`.\n\n"
            "Errors a client should handle: `over_ceiling` (`422`) when the tree, a root or "
            "the result passes a bound; `several_members`, `snapshot_not_found`, "
            "`artifact_expired`, `recipe_not_found` and engine refusals, which carry "
            "`retry_mode` and `fix` beside the code; `caller_over_share` (`429`) with "
            "`Retry-After` 2 when the caller already has its share of requests running on the "
            "instance; `service_unavailable` (`503`) when the service is at capacity, which "
            "a client can retry; and `504` when the request passes its 120 second default "
            "deadline, which leaves the run to finish and store its frame."
        ),
        response_description="The stored frame of the computed tree, or the result of a "
        "verification.",
    )
    router.add_api_route(
        _ANCHOR_PATH,
        routes.post_anchor,
        methods=["POST"],
        name="post_analysis_anchor",
        response_model=AnchorAnswer,
        summary="Find the latest common period",
        description=(
            "Return the latest period that a rolling step counts over the given roots and "
            "populations, the rule that chose it, and the series that leave it out. Nothing "
            "is stored. Use it to learn which period a relative bound such as "
            '`{"anchor": "latest"}` will resolve to before you run '
            "`POST /api/datasets/analysis`.\n\n"
            "`roots` lists 1 to 64 dataset or Spec roots, and `populations` the groups of "
            "series the step counts over. `latest` reads the roots as the analysis route's "
            "does. The route shares the analysis route's refusals, including `caller_over_share` "
            "(`429`) and `service_unavailable` (`503`)."
        ),
        response_description="The latest period, its rule and the series left out.",
    )
    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.analysis"),
        classify=classify_analysis_exception,
        # A Spec root's, and a dataset root's under `latest`, head is settled as the definition
        # door serves it, so its refusals reach this route too.
        exception_types=(
            *SERVING_EXCEPTION_TYPES,
            AnalysisRefused,
            SeveralMembers,
            RootNotStored,
            RootExpired,
            RootRecipeMissing,
            RootRenderingUnreadable,
            RecipeNotMigrated,
            RecipeFrozen,
            AnalysisTooLarge,
            AnalysisStoreDiverges,
            AnalysisRecipeInvalid,
            RunWarningsRefused,
            AnalysisBackpressure,
            CallerOverShare,
            # A dataset root whose queued rebuild failed (`datasets_api.analysis_roots`).
            RefreshRebuildFailed,
            # A `verify` request from a caller without the `verify` grant.
            VerifyNotPermitted,
        ),
        endpoint_exemplars={
            "datasets.analysis": (
                *SERVING_EXCEPTION_EXEMPLARS,
                # A run refuses with any engine code.
                *(
                    AnalysisRefused(EngineRefusal(code=code, message="exemplar", fix={}))
                    for code in RefusalCode
                ),
                SeveralMembers(verb="quotient_of", side="data", spec_ids=["spec_a", "spec_b"]),
                RootNotStored(
                    spec_id="spec_exemplar", content_version="cv_exemplar", reason="absent"
                ),
                RootExpired(
                    spec_id="spec_exemplar", content_version="cv_exemplar", reason="expired"
                ),
                RootRecipeMissing(
                    spec_id="ops_exemplar", content_version="ocv_exemplar", reason="none"
                ),
                RootRenderingUnreadable(
                    spec_id="spec_exemplar", content_version="cv_exemplar", reason="a groupby"
                ),
                RecipeNotMigrated(
                    spec_id="ops_exemplar", content_version="ocv_exemplar", schema_version=1
                ),
                RecipeFrozen(
                    spec_id="ops_exemplar",
                    content_version="ocv_exemplar",
                    verdict=Frozen(FrozenReason.ACCEPTED, accepted="unreproducible"),
                ),
                AnalysisTooLarge(ceiling_kind="analysis_nodes", count=65, cap=64),
                AnalysisStoreDiverges(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                AnalysisRecipeInvalid(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                RunWarningsRefused(
                    spec_id="ops_exemplar",
                    content_version="ocv_exemplar",
                    constraint="frame_run_warning_count",
                ),
                AnalysisBackpressure(),
                CallerOverShare(stage="keying", share=10),
                RefreshRebuildFailed(operation_id="op_exemplar", refusal_code="over_ceiling"),
                VerifyNotPermitted(presented=False),
            )
        },
    )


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
    "build_analysis_door",
    "classify_analysis_exception",
]
