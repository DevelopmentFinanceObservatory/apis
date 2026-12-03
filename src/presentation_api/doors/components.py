"""The components door adapts create, revise, and read requests to
`assembler.pipeline.write_component` and `get_component`. It validates component IDs, then maps
pipeline refusals to HTTP. The `cmp_` id grants read to any caller. Revising a component needs
the write token its create returned, sent as `x-dfo-write-token`, and a create into an existing
composition needs that composition's token in the same header. A create may carry its own `cmw_`
token in the body's `write_token`; a retry with the same token and request returns the first
create's reply and spends no card allowance. These routes take no session.

A create's `intent.frame_ref` may name a dataset id alone, `{"spec_id": "spec_..."}`. The create
draws the version the analysis runner reads for a Spec root of that id
(`presentation_api.newest_frames.resolve_bare_spec`) and stores that pair, which the reply's
`resolved_payload.provenance.inputs` and a read's `stored_intent.frame_ref` name. A revise
keeps its component's frame. The resolve can rebuild a dataset, so it runs first, on the
bounded executor the frames door's bare route uses, and component routes keep their permits. A
refused intent or write token then refuses after the resolve.

A create or a revise spends one unit of its caller's daily `card` allowance
(`datasets_api.allowance`, `DATASETS_CARD_DAILY_ALLOWANCE`, default 500), the caller named by
`dfo_platform.caller.resolve_caller` as the share create names it, and refuses 429
`allowance_exhausted` with `Retry-After` once it is spent. A write that fails gives its unit back
(`datasets_api.allowance.spending`), so a refused intent costs nothing. A caller whose
`x-dfo-principal` holds the `publish` grant (`datasets_api.principals`), `ai` writing cards for
its conversations, spends none. The door spends when it is given an allowance ledger or builds
its stores live.

No route pins a frame. A card's frame stays in the working tier until a share first includes
the card (`presentation_store.pin_card_frames`). A create and a read state the stored frame's
retention (`presentation_api.retention.stated_retention`): pinned, or held until 30 days after
DFO stored it, or `null` when it cannot be read, so a read answers the stored card and a create
that stored its card answers 201 whatever the retention read meets. A frame whose working copy has aged out refuses `frame_unavailable` on every route that
loads it, naming a fetch with latest=True as the way to current data.

The door also carries `presentation_api.doors.component_data`'s export route and the two render
routes of `presentation_api.doors.render`, which admit the live-refresh principal alone. All six
routes share one executor and a non-blocking semaphore. Saturation returns retryable 503. Each permit
covers the pipeline call and response encoding. A revise's `composition_id` reaches
the pipeline, which rejects composition membership on revise.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, cast

from fastapi import APIRouter, FastAPI, Header, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from assembler.catalogue import BakedReleaseRegistry
from assembler.errors import (
    AssemblerRefusal,
    BindingInvalid,
    ConstraintViolation,
    DraftNotFound,
    EditConflict,
    FrameUnavailable,
    ReleaseMismatch,
    ResourceExhausted,
    RevisionNotFound,
    SchemaInvalid,
    WriteRefused,
)
from assembler.pipeline import bare_frame_ref, get_component, write_component
from assembler.ports import (
    FrameRef,
    FrameStore,
    ReleaseRegistry,
    RevisionStore,
    VocabularySource,
)
from assembler.write_token import CreateRequestInvalid, write_token_digest
from dataset_store import LiveDatasetStore
from dataset_store import close_shared_pool as close_dataset_pool
from dataset_store import shared_pool as dataset_shared_pool
from dataset_store.snapshot import SnapshotReader
from datasets_api.allowance import (
    AllowanceExhausted,
    AllowanceKind,
    AllowanceLedger,
    LiveAllowanceLedger,
    allowance_limits,
    spending,
)
from datasets_api.config import DatasetsBuildSettings
from datasets_api.door_executor import DoorExecutor, build_door_executor
from datasets_api.live_refresh import LiveRefreshPrincipal
from datasets_api.principals import Grant, Principals
from datasets_api.recipe_store import RecipeReader
from datasets_api.shutdown import ShutdownBudget
from datasets_api.store_errors import DatasetsStoreUnavailable
from dfo_platform import Alternative, ProblemSpec, refused
from dfo_platform.caller import Caller, CallerHeaderInvalid, CallerUnresolved, resolve_caller
from dfo_platform.config import CallerSettings, PublicSiteSettings
from dfo_platform.doors import DoorContribution, combine_classifiers
from dfo_platform.store_errors import store_failure_is_permanent
from presentation_api.codes import retryable_for
from presentation_api.config import (
    PRESENTATION_COMPONENTS_MAX_CONCURRENCY,
    PRESENTATION_COMPONENTS_TIMEOUT_SECONDS,
    PresentationSettings,
)
from presentation_api.doors.component_data import (
    COMPONENT_DATA_EXCEPTION_EXEMPLARS,
    COMPONENT_DATA_EXCEPTION_TYPES,
    COMPONENT_ID_DESCRIPTION,
    add_component_data_route,
    classify_component_data_exception,
)
from presentation_api.doors.render import (
    RENDER_EXCEPTION_EXEMPLARS,
    RENDER_EXCEPTION_TYPES,
    build_render_router,
    classify_render_exception,
    replayed,
)
from presentation_api.live import build_live_frame_store
from presentation_api.models import ComponentReadResponse, CreateReplyResponse, WriteReplyResponse
from presentation_api.newest_frames import (
    NewestFrames,
    NewestNotReady,
    newest_not_ready_spec,
    resolve_bare_spec,
)
from presentation_api.path_params import PathParamInvalid, require_component_id
from presentation_api.refusals import (
    FRAME_UNAVAILABLE_EXEMPLARS,
    binding_invalid_spec,
    frame_unavailable_spec,
    retry_mode,
)
from presentation_api.reply import serialize_create_reply, serialize_write_reply
from presentation_api.retention import stated_retention
from presentation_api.routes import (
    COMPONENT_DATA_ENDPOINT,
    COMPONENT_PATH,
    COMPONENT_READ_ENDPOINT,
    COMPONENTS_PATH,
    RENDER_ENDPOINT,
    WRITE_ENDPOINT,
    door_registry_endpoints,
)
from presentation_api.stored_intent import StoredIntentRefused
from presentation_api.vocabulary import LiveVocabularySource
from presentation_store import (
    GeneratedIdCollision,
    LivePresentationStore,
    PresentationStoreUnavailable,
    frame_reads_bounded_by,
)
from presentation_store import close_shared_pool as close_presentation_pool
from presentation_store import shared_pool as presentation_shared_pool
from spec_registry.errors import SpecRegistryStoreError, SpecRegistryUnavailable

# Carries the write token a create returned; a revise, or a create into an existing
# composition, sends it back.
WRITE_TOKEN_HEADER = "x-dfo-write-token"


_WRITE_TOKEN_DESCRIPTION = (
    "the card's write token, the `write_token` its create returned, which grants revising it"
)
_CREATE_WRITE_TOKEN_DESCRIPTION = (
    "the write token of the composition named by `composition_id`, needed to add a card to an "
    "existing composition. Leave it out when the composition is `new` or the card joins none"
)


class PresentationBackpressure(Exception):
    """Raised when the shared components semaphore is full."""


# The exemplars the components and shares doors' routes share, whose refusals
# `classify_components_exception` renders.
LOOKUP_EXEMPLARS: tuple[BaseException, ...] = (
    PathParamInvalid(name="component_id", value="exemplar"),
    DraftNotFound(subject_kind="component", subject_id="cmp_exemplar"),
    RevisionNotFound(component_id="cmp_exemplar", revision=1, detail="exemplar"),
    EditConflict("exemplar"),
)
STORE_EXEMPLARS: tuple[BaseException, ...] = (
    PresentationBackpressure(),
    PresentationStoreUnavailable("exemplar"),
    PresentationStoreUnavailable("exemplar", sqlstate="42601"),
    DatasetsStoreUnavailable("exemplar"),
    DatasetsStoreUnavailable("exemplar", sqlstate="23503"),
    SpecRegistryUnavailable(),
    SpecRegistryStoreError("exemplar"),
    # The surface classifies validation errors.
    RequestValidationError(
        [{"loc": ("body", "intent"), "msg": "Field required", "type": "missing"}], body={}
    ),
)
DRAW_EXEMPLARS: tuple[BaseException, ...] = (
    SchemaInvalid(pointer="/type", detail="exemplar", legal_fields=("type", "frame_ref", "select")),
    SchemaInvalid(pointer="/select", detail="exemplar", minimal_intent={"type": "stat_card"}),
    BindingInvalid(
        pointer="/select",
        dimension="recipient",
        legal_values=("country/USA",),
        truncated=False,
        detail="exemplar",
    ),
    ConstraintViolation(
        constraint_id="log_scale_requires_positive_values",
        pointer="/scale",
        detail="exemplar",
        fix="exemplar fix",
    ),
    ResourceExhausted(pointer="/select", limit_name="MAX_SELECTORS", detail="exemplar"),
    ReleaseMismatch(catalog_version="2020.1.0", detail="exemplar"),
)


class ComponentBody(BaseModel):
    """The body of a component write: the card's intent, and the composition it joins."""

    # `extra="forbid"` refuses an undeclared field, such as `session` or `caller`, as
    # `request_invalid` through `presentation_api.refusals.request_validation_spec`. A revise's
    # `composition_id` passes straight to `write_component`, which refuses it as `binding_invalid`,
    # since composition membership is create-only; this model does not tell the two routes apart.
    model_config = ConfigDict(extra="forbid")

    intent: dict[str, object] = Field(
        description="the card's intent: a `type` (`stat_card`, `line_chart`, `bar_chart`, "
        "`table`, `note` or `source_card`) and the fields that type takes, among them a "
        "`frame_ref` of `spec_id` and `content_version` and a `select`. A create takes the "
        "whole intent, and a `frame_ref` of `spec_id` alone draws on that dataset's newest "
        "frame. A revise takes only the fields to change, and keeps the card's frame. At most "
        "65,536 bytes as JSON"
    )
    composition_id: str | None = Field(
        default=None,
        description="a create's composition: `new` starts one, and the id of an existing "
        "composition adds the card to it, which needs that composition's write token in "
        "`x-dfo-write-token`. Null leaves the card outside any composition. A revise refuses "
        "it as `binding_invalid`, since a card's composition is set when it is created",
    )


class CreateComponentBody(ComponentBody):
    """The body of a component create."""

    # `write_component` refuses a malformed `write_token`, or one sent with `composition_id`
    # "new", as `request_invalid`.

    write_token: str | None = Field(
        default=None,
        description='a cmw_ token this client minted for the new component: "cmw_" + '
        "secrets.token_urlsafe(16) or an equivalent CSPRNG, 22 url-safe base64 characters "
        "after the prefix. It becomes the component's write token and keys the create: a "
        "retry with the same write_token, intent and composition_id returns the first "
        "create's reply, and a different request with it is refused as request_invalid. Mint "
        'a new one for each create. Not allowed with composition_id "new".',
    )


def classify_components_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, StoredIntentRefused):
        # The caller replays a stored intent it cannot change.
        spec = classify_components_exception(exc.refusal)
        if spec is None:
            return None
        return spec._replace(retry_mode=retry_mode(spec, stored_intent=True))
    if isinstance(exc, PathParamInvalid):
        return refused(
            "request_invalid",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, CreateRequestInvalid):
        return refused(
            "request_invalid",
            detail=exc.detail,
            pointer=exc.pointer,
            retryable=False,
        )
    if isinstance(exc, SchemaInvalid):
        return _schema_invalid_spec(exc)
    if isinstance(exc, BindingInvalid):
        return binding_invalid_spec(exc)
    if isinstance(exc, ConstraintViolation):
        return refused(
            "constraint_violation",
            detail=f"{exc.detail} fix: {exc.fix}",
            pointer=exc.pointer,
            constraint_id=exc.constraint_id,
            retryable=retryable_for("constraint_violation"),
        )
    if isinstance(exc, EditConflict):
        return refused(
            "edit_conflict",
            detail=str(exc) or "the component or composition moved before this write committed",
            retryable=retryable_for("edit_conflict"),
        )
    if isinstance(exc, WriteRefused):
        return refused(
            "write_refused",
            detail=f"{exc.detail} fix: {exc.fix}",
            retryable=retryable_for("write_refused"),
        )
    if isinstance(exc, DraftNotFound):
        return refused(
            "not_found",
            detail=str(exc),
            retryable=retryable_for("not_found"),
        )
    if isinstance(exc, RevisionNotFound):
        return refused(
            "not_found",
            detail=exc.detail,
            retryable=retryable_for("not_found"),
        )
    if isinstance(exc, FrameUnavailable):
        return frame_unavailable_spec(exc)
    if isinstance(exc, NewestNotReady):
        return newest_not_ready_spec(exc)
    if isinstance(exc, ResourceExhausted):
        return refused(
            "resource_exhausted",
            detail=exc.detail,
            pointer=exc.pointer,
            limit_name=exc.limit_name,
            retryable=retryable_for("resource_exhausted"),
        )
    if isinstance(exc, ReleaseMismatch):
        return refused(
            "release_mismatch",
            detail=exc.detail,
            retryable=retryable_for("release_mismatch"),
        )
    if isinstance(exc, PresentationBackpressure):
        return refused(
            "service_unavailable",
            detail="the components door is at its concurrent-write capacity right now; retry",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, GeneratedIdCollision):
        return refused(
            "service_unavailable",
            log=f"Fresh presentation {exc.subject_kind} ID collision. Retry safely",
            log_level=logging.WARNING,
            detail=f"A generated presentation {exc.subject_kind} ID collided. Retry the request.",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, PresentationStoreUnavailable):
        if store_failure_is_permanent(exc.sqlstate):
            return refused(
                "internal_error",
                log=f"Presentation store call failed with a permanent cause: {exc}",
                detail="a presentation store call failed with a non-retryable cause",
                retryable=retryable_for("internal_error"),
            )
        return refused(
            "service_unavailable",
            log=f"Presentation store call failed: {exc}",
            detail="a presentation store call failed; retry",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, (SpecRegistryUnavailable, SpecRegistryStoreError)):
        # A frame load reads the registry to scope its revocation check, and fails closed.
        return refused(
            "service_unavailable",
            log=f"Spec registry read scoping a frame load's revocation check failed: {exc}",
            detail="the spec registry could not scope a frame's revocation check; retry",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, AllowanceExhausted):
        return refused(
            "allowance_exhausted",
            detail=str(exc),
            retryable=exc.retryable,
            headers=exc.headers,
        )
    if isinstance(exc, CallerHeaderInvalid):
        return refused(
            "request_invalid",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, CallerUnresolved):
        # The one Presentation mapping; the shares classifier falls through to this one.
        return refused(
            exc.code,
            log=f"Presentation cannot name a caller: {exc}",
            detail=str(exc),
            retryable=exc.retryable,
        )
    if isinstance(exc, DatasetsStoreUnavailable):
        if store_failure_is_permanent(exc.sqlstate):
            return refused(
                "internal_error",
                log=f"Datasets store call underlying a frame load failed with a permanent cause: {exc}",
                detail="a frame store call failed with a non-retryable cause",
                retryable=retryable_for("internal_error"),
            )
        return refused(
            "service_unavailable",
            log=f"Datasets store call underlying a frame load failed: {exc}",
            detail="a frame store call failed; retry",
            retryable=retryable_for("service_unavailable"),
        )
    return None


def _schema_invalid_spec(exc: SchemaInvalid) -> ProblemSpec:
    """`minimal_intent` and `legal_fields` are mutually exclusive. Minimal intents go in
    `detail`, and legal fields become `alternatives`. A missing field is fixed by changing the
    request, so `retryable` comes from `retryable_for`, as for every other refusal. An illegal
    field is never retryable.
    """
    if exc.minimal_intent is not None:
        detail = (
            f"{exc.detail} minimal legal intent: {json.dumps(exc.minimal_intent, sort_keys=True)}"
        )
        return refused(
            "schema_invalid",
            detail=detail,
            pointer=exc.pointer,
            retryable=retryable_for("schema_invalid"),
        )
    legal_fields = cast(tuple[str, ...], exc.legal_fields)
    return refused(
        "schema_invalid",
        detail=exc.detail,
        pointer=exc.pointer,
        alternatives=[Alternative(ref=field, label=field) for field in legal_fields],
        retryable=False,
    )


@dataclass(frozen=True)
class CardAllowance:
    """What a card write spends: the ledger of the `card` allowance, how its caller is named,
    and the principals whose `publish` grant spends none."""

    ledger: AllowanceLedger
    caller: CallerSettings
    principals: Principals


@dataclass
class ComponentsDeps:
    frame_store: FrameStore
    revision_store: RevisionStore
    release_registry: ReleaseRegistry
    # The public website card exports link to, read from the environment in the lifespan.
    site: PublicSiteSettings
    # What the render routes accept a target frame from, and the reader of the retention a read
    # and a render state. `None` accepts no frame by that rule and states no retention.
    snapshot_reader: SnapshotReader | None = None
    recipe_reader: RecipeReader | None = None
    # The words cards' descriptions are composed from, set in the lifespan.
    vocabulary_source: VocabularySource | None = None
    # What a create or revise spends, set in the lifespan; `None` spends nothing.
    card_allowance: CardAllowance | None = None


def build_components_door(
    *,
    frame_store: FrameStore | None = None,
    revision_store: RevisionStore | None = None,
    release_registry: ReleaseRegistry | None = None,
    snapshot_reader: SnapshotReader | None = None,
    recipe_reader: RecipeReader | None = None,
    vocabulary_source: VocabularySource | None = None,
    live_refresh: LiveRefreshPrincipal | None = None,
    allowances: AllowanceLedger | None = None,
    caller: CallerSettings | None = None,
    principals: Principals | None = None,
    newest: NewestFrames | None = None,
    bare_reads: DoorExecutor,
    pool_size: int | None = None,
    budget: ShutdownBudget | None = None,
) -> DoorContribution:
    """Build missing stores in this door's lifespan. The surface passes its resolved release
    registry. The fallback applies when this door is built alone.

    `snapshot_reader` and `recipe_reader` are what the render routes accept a target frame
    from. The lifespan builds both with the live frame store when no `frame_store` is injected.
    With an injected `frame_store` they stay as given, and a missing one accepts no frame by its
    rule. `vocabulary_source` gives the words cards' descriptions are composed from, and the
    lifespan builds a `LiveVocabularySource` when none is injected. `live_refresh` is the one
    caller the render routes admit, and `None` refuses every caller.

    A create or revise spends the caller's `card` allowance when `allowances` is given or the
    door builds its stores live (no `revision_store`). The lifespan then builds whatever is left
    out from `DatasetsBuildSettings`: the ledger over the datasets pool, `caller`, and
    `principals`, whose `publish` grant spends none. Over injected stores with no `allowances`,
    writes spend nothing.

    `newest` resolves a create intent's `frame_ref` that names a dataset id alone
    (`presentation_api.newest_frames.resolve_bare_spec`); with none, such a create refuses
    `frame_unavailable`. `bare_reads` runs that resolve.
    """
    _budget = budget if budget is not None else ShutdownBudget()
    effective_pool_size = (
        pool_size if pool_size is not None else PRESENTATION_COMPONENTS_MAX_CONCURRENCY
    )
    door_executor = build_door_executor(effective_pool_size, "components", surface="presentation")
    executor = door_executor.executor

    deps = ComponentsDeps(
        frame_store=cast(FrameStore, frame_store),
        revision_store=cast(RevisionStore, revision_store),
        release_registry=cast(ReleaseRegistry, release_registry),
        site=cast(PublicSiteSettings, None),
        snapshot_reader=snapshot_reader,
        recipe_reader=recipe_reader,
        vocabulary_source=vocabulary_source,
    )

    spends_cards = allowances is not None or revision_store is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # The live frame store and the allowance ledger each borrow the datasets pool once.
        dataset_borrows = 0
        opened_presentation_pool = False
        owned_graph = None

        def _close_live_clients_built_here() -> None:
            if owned_graph is not None:
                owned_graph.close()
            for _ in range(dataset_borrows):
                close_dataset_pool()
            if opened_presentation_pool:
                close_presentation_pool()

        try:
            deps.site = PublicSiteSettings.from_env()
            if release_registry is None:
                deps.release_registry = BakedReleaseRegistry()
            if vocabulary_source is None:
                deps.vocabulary_source = LiveVocabularySource()
            if revision_store is None:
                connections = presentation_shared_pool()
                opened_presentation_pool = True
                deps.revision_store = LivePresentationStore(
                    store=LiveDatasetStore(connections=connections)
                )
            if frame_store is None:
                settings = PresentationSettings.from_env()
                # No components route pins.
                live = build_live_frame_store(settings=settings, allowances=None)
                dataset_borrows += 1
                owned_graph = live.graph
                deps.frame_store = live.frame_store
                if snapshot_reader is None:
                    deps.snapshot_reader = live.snapshot_reader
                if recipe_reader is None:
                    deps.recipe_reader = live.recipe_reader
            if spends_cards:
                build_settings = DatasetsBuildSettings.from_env()
                ledger = allowances
                if ledger is None:
                    ledger = LiveAllowanceLedger(
                        store=LiveDatasetStore(connections=dataset_shared_pool()),
                        limits=allowance_limits(build_settings),
                    )
                    dataset_borrows += 1
                deps.card_allowance = CardAllowance(
                    ledger=ledger,
                    caller=caller if caller is not None else build_settings.caller,
                    principals=(
                        principals
                        if principals is not None
                        else Principals.resolve(settings=build_settings)
                    ),
                )
        except BaseException:
            _close_live_clients_built_here()
            raise

        try:
            yield
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            await asyncio.to_thread(door_executor.drain, _budget)
            _close_live_clients_built_here()

    def _frame_ref_retention(frame_ref: object) -> dict[str, object] | None:
        """The retention of the frame an intent's `frame_ref` names, `None` for a card that
        draws none or a frame DFO holds no version record of."""
        if frame_ref is None:
            return None
        frame = cast("Mapping[str, str]", frame_ref)
        return stated_retention(
            FrameRef(spec_id=frame["spec_id"], content_version=frame["content_version"]),
            snapshot_reader=deps.snapshot_reader,
        )

    def _card_spender(request: Request) -> Caller | None:
        """The caller a card write from `request` spends for, or `None` when it spends nothing.

        Raises:
            CallerHeaderInvalid, CallerUnresolved: The caller cannot be named.
        """
        allowance = deps.card_allowance
        if allowance is None or Grant.publish in allowance.principals.parse(request).grants:
            return None
        return resolve_caller(request, allowance.caller)

    def _spending_card(spender: Caller | None) -> AbstractContextManager[None]:
        """Spend one `card` unit of `spender` around a write, refunded when it fails."""
        if spender is None or deps.card_allowance is None:
            return nullcontext()
        return spending(deps.card_allowance.ledger, spender, AllowanceKind.card, datetime.now(UTC))

    async def _run[R](job: Callable[[], R], /, *, on: DoorExecutor = door_executor) -> R:
        with frame_reads_bounded_by(timeout_seconds=PRESENTATION_COMPONENTS_TIMEOUT_SECONDS):
            return await asyncio.wait_for(
                on.run(job, refuse=PresentationBackpressure),
                timeout=PRESENTATION_COMPONENTS_TIMEOUT_SECONDS,
            )

    router = APIRouter()

    @router.post(
        COMPONENTS_PATH,
        status_code=201,
        summary="Create a card",
        description=(
            "Create a card from an intent and return its first revision: the resolved "
            "payload, a summary of the facts it shows, and the `write_token` that grants "
            "revising it. The reply states how long the frame the card draws can still be "
            "fetched in `retention`.\n\n"
            "Use `PATCH /api/presentation/components/{component_id}` to change a card that "
            "exists, and `POST /api/presentation/shares` to publish cards.\n\n"
            "A `frame_ref` that names a `spec_id` alone draws on that dataset's newest frame. "
            "The intent is at most 65,536 bytes, and a write that takes longer than 30 seconds "
            "answers `504`. Each create spends one unit of the caller's daily card allowance, "
            "except a retry of an earlier create under the same `write_token`, which spends "
            "none. A caller holding the publish grant spends none.\n\n"
            "Errors to handle:\n\n"
            "- An intent that breaks the catalogue schema answers `400` with code "
            "`schema_invalid`, a value the frame cannot bind `400` with `binding_invalid`, and "
            "a combination the card cannot draw `400` with `constraint_violation`.\n"
            "- An intent over a limit answers `400` with code `resource_exhausted`.\n"
            "- A `composition_id` whose write token is missing or wrong answers `403` with "
            "code `write_refused`.\n"
            "- An unknown composition answers `404` with code `not_found`, and a frame DFO no "
            "longer holds `404` with `frame_unavailable`.\n"
            "- A spent allowance answers `429` with code `allowance_exhausted` and a "
            "`Retry-After` header.\n"
            "- A catalogue release this deployment lacks answers `503` with code "
            "`release_mismatch`, and a frame still being prepared `503` with "
            "`service_unavailable`; both can succeed on retry."
        ),
        response_description="The new card's first revision and its write token.",
        responses={201: {"model": CreateReplyResponse}},
    )
    async def create_component(
        body: CreateComponentBody,
        request: Request,
        write_token: str | None = Header(
            None, alias=WRITE_TOKEN_HEADER, description=_CREATE_WRITE_TOKEN_DESCRIPTION
        ),
    ) -> JSONResponse:
        spender = _card_spender(request)

        def replays() -> bool:
            """Whether this create, retried with its `cmw_` token, replays the first create's
            reply, which resolved its frame and spent the unit already."""
            return (
                body.write_token is not None
                and deps.revision_store.prior_create(
                    write_token_sha256=write_token_digest(body.write_token)
                )
                is not None
            )

        def resolve(spec_id: str) -> FrameRef | None:
            return None if replays() else resolve_bare_spec(spec_id, newest=newest)

        spec_id = bare_frame_ref(body.intent)
        frame = None if spec_id is None else await _run(lambda: resolve(spec_id), on=bare_reads)

        def job() -> JSONResponse:
            with _spending_card(None if replays() else spender):
                reply = write_component(
                    intent=body.intent,
                    component_id=None,
                    composition_id=body.composition_id,
                    write_token=write_token,
                    create_write_token=body.write_token,
                    frame_store=deps.frame_store,
                    revision_store=deps.revision_store,
                    release_registry=deps.release_registry,
                    vocabulary_source=deps.vocabulary_source,
                    resolve_spec=None if frame is None else lambda _: frame,
                )
            retention = _frame_ref_retention(reply.frame_ref)
            return JSONResponse(
                {**serialize_create_reply(reply), "retention": retention}, status_code=201
            )

        return await _run(job)

    @router.patch(
        COMPONENT_PATH,
        summary="Revise a card",
        description=(
            "Change a card's intent and return its next revision. The body's `intent` holds "
            "only the fields to change, and the card keeps its frame. A patch that changes "
            "nothing returns the current revision with `changed` empty and adds none. Needs the "
            "card's write token in `x-dfo-write-token`.\n\n"
            "Use `POST /api/presentation/components` to make a new card, and `GET "
            "/api/presentation/components/{component_id}` to read one without changing it.\n\n"
            "The intent is at most 65,536 bytes, and a write that takes longer than 30 seconds "
            "answers `504`. Each revise spends one unit of the caller's daily card allowance, "
            "and a caller holding the publish grant spends none.\n\n"
            "Errors to handle:\n\n"
            "- A missing or wrong write token answers `403` with code `write_refused`.\n"
            "- An unknown card answers `404` with code `not_found`.\n"
            "- A `composition_id` in the body answers `400` with code `binding_invalid`.\n"
            "- An intent that breaks the catalogue schema answers `400` with code "
            "`schema_invalid`, a value the frame cannot bind `400` with `binding_invalid`, and "
            "a combination the card cannot draw `400` with `constraint_violation`.\n"
            "- A card removed while the revise runs answers `409` with code `edit_conflict`. "
            "Two revises that race both succeed, the later one applied to the earlier one's "
            "result.\n"
            "- A spent allowance answers `429` with code `allowance_exhausted` and a "
            "`Retry-After` header.\n"
            "- A card minted under a newer catalogue release than this deployment holds "
            "answers `503` with code `release_mismatch`."
        ),
        response_description="The card's next revision.",
        responses={200: {"model": WriteReplyResponse}},
    )
    async def revise_component(
        component_id: Annotated[str, Path(description=COMPONENT_ID_DESCRIPTION)],
        body: ComponentBody,
        request: Request,
        write_token: str | None = Header(
            None, alias=WRITE_TOKEN_HEADER, description=_WRITE_TOKEN_DESCRIPTION
        ),
    ) -> JSONResponse:
        require_component_id(component_id)
        spender = _card_spender(request)

        def job() -> JSONResponse:
            with _spending_card(spender):
                reply = write_component(
                    intent=body.intent,
                    component_id=component_id,
                    composition_id=body.composition_id,
                    write_token=write_token,
                    frame_store=deps.frame_store,
                    revision_store=deps.revision_store,
                    release_registry=deps.release_registry,
                    vocabulary_source=deps.vocabulary_source,
                )
            return JSONResponse(serialize_write_reply(reply), status_code=200)

        return await _run(job)

    @router.get(
        COMPONENT_PATH,
        summary="Read a card",
        description=(
            "Return a card's revision as stored: the intent as minted, the resolved payload, "
            "and a summary of the facts it shows. The newest revision answers when `revision` "
            "is left out. The reply states how long the card's frame can still be fetched in "
            "`retention`.\n\n"
            "Use `GET /api/presentation/components/{component_id}/revisions/{revision}/data` "
            "for the rows behind the card. Reading changes nothing and needs no write token.\n\n"
            "Errors to handle:\n\n"
            "- An unknown card or revision answers `404` with code `not_found`.\n"
            "- A stored chart whose payload this deployment cannot read answers `503` with "
            "code `release_mismatch`."
        ),
        response_description="The card's revision as stored.",
        responses={200: {"model": ComponentReadResponse}},
    )
    async def read_component(
        component_id: Annotated[str, Path(description=COMPONENT_ID_DESCRIPTION)],
        revision: int | None = Query(
            None,
            ge=1,
            description="the revision to read, from 1. The newest revision when left out",
        ),
    ) -> JSONResponse:
        require_component_id(component_id)

        def job() -> JSONResponse:
            document = get_component(
                component_id=component_id,
                revision=revision,
                revision_store=deps.revision_store,
            )
            stored_intent = cast("Mapping[str, object]", document["stored_intent"])
            retention = _frame_ref_retention(stored_intent.get("frame_ref"))
            return JSONResponse({**document, "retention": retention}, status_code=200)

        return await _run(job)

    add_component_data_route(router, deps=deps, run=_run)
    # Extending the route list keeps each render route's own class, which admits the caller.
    router.routes.extend(build_render_router(deps=deps, run=_run, live_refresh=live_refresh).routes)

    return DoorContribution(
        router=router,
        classify=replayed(
            combine_classifiers(
                classify_components_exception,
                classify_component_data_exception,
                classify_render_exception,
            )
        ),
        registry_endpoints=door_registry_endpoints(router),
        exception_types=(
            PathParamInvalid,
            CreateRequestInvalid,
            SchemaInvalid,
            BindingInvalid,
            ConstraintViolation,
            EditConflict,
            WriteRefused,
            DraftNotFound,
            RevisionNotFound,
            FrameUnavailable,
            NewestNotReady,
            ResourceExhausted,
            ReleaseMismatch,
            PresentationBackpressure,
            GeneratedIdCollision,
            PresentationStoreUnavailable,
            DatasetsStoreUnavailable,
            SpecRegistryUnavailable,
            SpecRegistryStoreError,
            AllowanceExhausted,
            CallerHeaderInvalid,
            CallerUnresolved,
            *COMPONENT_DATA_EXCEPTION_TYPES,
            *RENDER_EXCEPTION_TYPES,
            # The surface classifies validation errors, but this door declares the type raised by
            # `ComponentBody` so platform exception discovery includes it.
            RequestValidationError,
        ),
        endpoint_exemplars={
            WRITE_ENDPOINT: (
                *LOOKUP_EXEMPLARS,
                *STORE_EXEMPLARS,
                *DRAW_EXEMPLARS,
                *FRAME_UNAVAILABLE_EXEMPLARS,
                CreateRequestInvalid(pointer="/write_token", detail="exemplar"),
                WriteRefused(
                    subject_kind="component",
                    subject_id="cmp_exemplar",
                    detail="exemplar",
                    fix="exemplar fix",
                ),
                NewestNotReady("exemplar", retry_after_s=1.0),
                GeneratedIdCollision(subject_kind="component"),
                AllowanceExhausted(
                    kind=AllowanceKind.card, limit=0, now=datetime(2026, 1, 1, tzinfo=UTC)
                ),
                CallerHeaderInvalid(),
                CallerUnresolved("exemplar"),
            ),
            COMPONENT_READ_ENDPOINT: (
                *LOOKUP_EXEMPLARS,
                *STORE_EXEMPLARS,
                ReleaseMismatch(catalog_version="2020.1.0", detail="exemplar"),
            ),
            COMPONENT_DATA_ENDPOINT: (
                *LOOKUP_EXEMPLARS,
                *STORE_EXEMPLARS,
                *FRAME_UNAVAILABLE_EXEMPLARS,
                *COMPONENT_DATA_EXCEPTION_EXEMPLARS,
                # A frame load raises it for a frame whose units read alike.
                BindingInvalid(
                    pointer="/frame_ref",
                    dimension="",
                    legal_values=(),
                    truncated=False,
                    detail="exemplar",
                ),
            ),
            RENDER_ENDPOINT: (
                *LOOKUP_EXEMPLARS,
                *STORE_EXEMPLARS,
                # The replay raises a refusal of the stored intent as `StoredIntentRefused`.
                *(
                    StoredIntentRefused(exemplar)
                    if isinstance(exemplar, AssemblerRefusal)
                    else exemplar
                    for exemplar in DRAW_EXEMPLARS
                ),
                *FRAME_UNAVAILABLE_EXEMPLARS,
                *COMPONENT_DATA_EXCEPTION_EXEMPLARS,
                *RENDER_EXCEPTION_EXEMPLARS,
            ),
        },
        lifespan=lifespan,
    )
