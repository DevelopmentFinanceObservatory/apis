"""The shares door publishes cards under one `/s/<id>` id, serves each slot's data, and replaces,
snapshots, deletes and reads shares.

`POST /api/presentation/shares` takes `{cards: [{component_id, revision}], latest, title?, kind?,
payload?, write_token?}`. `latest` has no default. True makes a live share, which follows new
data, and false a snapshot, which keeps the versions its cards drew. A create with no `kind`
makes a `card` share of one card and a `canvas` share of several. Zero cards refuse 400
`request_invalid` unless `kind` is `canvas` or `conversation`. A `card` share takes exactly one
card, a `canvas` or `conversation` share 0 to 24, and a `search` share none, and a
`conversation` share is a snapshot. A create naming `kind: card` with several cards refuses 400
`request_invalid` at `/cards`, except the exact retry of an earlier create stored with several
cards, which answers that share. A replace takes the card count the share's kind takes, except
that a replace giving a live `card` share several cards makes it a `canvas` share. A canvas
share stays one, and no other replace changes a share's kind. A live share has at most `MAX_LIVE_SHARE_DATA_CARDS` (20) data cards, those that draw a frame, on
create and on replace (the website's `LIVE_SHARE_MAX_DATA_CARDS`). More refuses 400 `request_invalid` at `/cards`.
`payload` is website-owned JSON of at most `dfo_apis.presentation.store.shares.MAX_SHARE_PAYLOAD_BYTES` (10 MiB)
as compact UTF-8, each number counted at its stored length, a plain decimal. It is stored as
given and read back on GET. A larger one refuses 413
`payload_too_large`, and one containing NaN or Infinity, which JSON lacks, 400 `request_invalid`
at `/payload`. A payload that shows withdrawn data, by the reading `GET` makes of it, refuses 404
`frame_unavailable` with cause `revoked`, before the create stores, pins or spends anything
(`withdrawn_cards.require_unwithdrawn`). The refusal has an issue for each card in `/payload/widgets` at fault,
its `pointer` the card's place in `/payload/widgets` and its `member` the card's string `id`, then
one with the pointer `/payload` when something outside those cards is at fault. A withdrawn card in
`cards` is refused first and alone, with the same code and cause and no `issues`, so a payload is
judged once every card given to a slot stands. An expired version refuses nothing. When the withdrawals cannot be read, the create answers retryable 503
`service_unavailable`. The create spends one unit of the caller's `share` limit
(`dfo_apis.datasets.admission.allowance`, caller named by `dfo_data_tools.platform.wire.caller.resolve_caller`), refusing 429
`allowance_exhausted` once it is spent. It then pins the frame each card revision draws
(`FrameStore.pin`), live or snapshot, since a share first including a card
pins it. A pin or write that then fails gives the unit back (`dfo_apis.datasets.admission.allowance.spending`),
so a retry spends one unit in all. The reply includes the share's page, embed and per-slot data
URLs under the public site, and the `shw_` write token. The store keeps its SHA-256 digest.

With `DFO_V2_ANSWER_SHARES` on when the door is built (`answer_shares_enabled`), the create
takes `CreateAnswerShareBody`, and a create of `kind: search` may name `answer`, a v2 answer's
`{query, parts: [{part_index, dataset, question, version}]}`, in place of `payload`. With it off,
the create takes `CreateShareBody`, which has no `answer`, so a body naming one refuses 400
`request_invalid` as any unknown member does, reading nothing. After the caller and write
token, the door checks the answer and reads its datasets from the database
(`search_parts.read_answer`): a
snapshot part without `version` refuses 409 `version_required`, and the rest of that module's
refusals follow. Those spend no unit. It builds nothing and calls no model. It then spends the
share unit. For a snapshot (`latest` false), it keeps the version every part names, under
`DFO_V2_KEEPING` and through the frame store the slot pass pins with (`SharesDeps.slot_pins`), for
the holder `answer_holder` names for the share's minted id. It spends as a pinned copy does. That
holder is of kind `pin`, not `share`. A `share` holder names a live slot (`share_id:slot`), which
the slot pass and `reconcile-slot-holds` settle and would log as broken for any other id. A
snapshot's keep lasts as a pin's does. A
snapshot on a door without v2 version keeping refuses `frame_unavailable` with cause `unknown`. A
keep or write that fails gives the unit back and releases the keeps made, the one whose pin
raised included. A `DELETE` releases the share's keeps once the share is down.
`datasets-maintenance reconcile-slot-holds` ends any `share:` holder's keeps whose share does not
exist or was taken down, so a release that failed is not left for good. A live share keeps
nothing. The payload is `search_parts.answer_payload`'s. `title` defaults to the query.

A create may include its `shw_` token in `write_token`, in the form the server mints
(`dfo_data_tools.assembler.core.write_token.require_client_write_token`). The token keys the create. A retry with
the same token and the same body, defaults filled, answers the share the first create made,
201 with its current URLs and revision, spending no limit, pinning nothing and reading no
withdrawal. The
same token with another body refuses 400 `request_invalid` at `/write_token`, and a token whose
share was taken down answers 404 `not_found`. A server-minted token appears only in the
create's reply.

`PUT /api/presentation/shares/{share_id}` takes `{cards}` and writes the share's next revision.
Slot n shows the nth card, and slots past the last card stay empty, so every slot keeps its URLs.
It pins the card revisions the share did not show before. `DELETE` takes the share down. Both
need the share's token in `x-dfo-write-token`, checked before anything else about the share, so
a caller without it learns nothing more: no header refuses 403 `write_token_required`, another
token 403 `write_token_invalid`, and a share stored without a token (a guest's, imported from the
website) refuses every token. A replace of a snapshot then refuses 409 `share_not_replaceable`,
also when the share became one while the replace ran, and a replace of a share replaced
meanwhile refuses 409 `edit_conflict`.
A `DELETE` of a share already taken down answers 204 to the holder of its token, so a client
whose first 204 was lost can retry it, and 404 `not_found` to any other caller.

`POST /api/presentation/shares/{share_id}/snapshot` turns a live share into a snapshot in place,
under the same URLs, with the share's token. Each slot keeps the frame it serves now (its last
newest-data check, else its card's frame). The door pins those frames, then writes the
share's next revision with them and the snapshot mode. A snapshot answers as it is, and a share
replaced meanwhile refuses 409 `edit_conflict`. No route turns a snapshot live. On a door that
stores answer shares, a live share of a v2 answer refuses 409 `share_not_convertible`, since its
parts name no version. A snapshot of the answer is a new create naming every part's version. With
the setting off, every live share converts, whatever its payload contains.

The create, replace and snapshot conversion pin as the pin door does for a caller without the
pin grant: each new pinned copy, a card's frame or a derived frame's root, spends one unit of the
daily pin budget, of the open callers' budget and of the caller's `pin` limit
(`dfo_apis.datasets.admission.retention_admission.copy_to_pinned`), and a frame pinned already spends nothing.
A spent budget refuses 503 `service_unavailable`, retryable, and a spent limit 429
`allowance_exhausted`, each with `Retry-After` naming the next UTC midnight. A copy made before
the refusal, or before any later failure of the write, keeps its units, since the pinned bytes
stay and a retry finds them pinned. With `DFO_V2_KEEPING` on, a frame whose version is a v2
version is kept instead (`dfo_apis.datasets.serving.builds.keeping.keep`, through
`dfo_apis.presentation.frames.pins`), which spends as a new pinned copy does only when it copies
the version's files. Its refusals are the
keep's outcomes: a version past its expiry, or whose objects have gone, refuses
`frame_unavailable` with cause `expired`, and a keep that did not finish refuses retryable 503
`service_unavailable`, which a retry or the `recover` task finishes.

While the live slot pass runs (`share_holds.live_slot_pass_enabled`) and the door has its deps
(`SharesDeps.slot_pass` and `SharesDeps.slot_pins`), a live share's create and replace keep each
slot over a v2 version the pass keeps (`share_holds.slot_pass_keeps`) for the slot's holder
(`share_holds.slot_holder`), under the slots' locks, held until the share's write commits, and pin
only the other cards for their components. A replace keeps a slot that shows the card it showed
before on the frame the slot serves, its check's, read under the slot's lock, which may be newer
than the card's, and on the card's frame when that one cannot be kept. The write then runs in a
dataset store transaction that holds the retention lock shared and re-reads that each kept frame
is still stored, not withdrawn and held by its slot (`slot_pass.unservable`), so no takedown
commits between that read and the write; a served frame withdrawn after its keep falls back to
the card's frame, and a card's frame withdrawn by then refuses `frame_unavailable` with cause
`revoked`. A replace stores, as each slot's check, the frame its `hold` row was placed for, so a
slot moved back to its card's frame gets a `stale` check on it, due at once. The create mints the share id for those holders
(`ShareStore.mint_share_id`) and mints again, up to `MINT_ATTEMPTS` times, while the id is taken.
A write that then fails settles those slots (`slot_pass.settle_slot`), which ends the `hold` rows of a
share that does not exist, and `reconcile-slot-holds` settles any it left. A settle ends a
slot's `hold` rows once its share is taken down, becomes a snapshot or drops the card. A snapshot
share, the snapshot conversion, and every share while the setting is off pin each card for its
component.

`PUT /api/presentation/shares/{share_id}/import` stores a website share under its id, for
the website's share migration job (`dfo_apis.presentation.store.share_import`). It admits one caller, the
value of `PRESENTATION_SHARE_IMPORT_PRINCIPAL` in the principal header, checked before the body
is read; another caller, and every caller while the principal is unset, refuses 403
`share_import_not_permitted`. The body is the share's export line less its `id`, plus
`write_token_sha256`, the hex digest of the website's write token, or null for a
guest's share. It pins the frames the share shows as an operator's import does, spending no
limit or budget, and stores a payload that shows withdrawn data as given, which every read
withholds. It answers 201 `{id, imported: true}` when it stores the share and 200 with
`imported` false when an earlier import stored it, with the same kind, `created_at` and digest,
taken down since or not; the first import wins, so other content answers 200 too. An id already used by another share or by this share under another digest, or a
digest already used by another share, returns 409
`share_id_taken`. Neither pins anything. A body that is not such a line refuses 400 `request_invalid`, a card
revision absent from this service 404 `not_found`, and a frame that cannot be pinned
`frame_unavailable`, as a create does.

`GET /api/presentation/shares/{share_id}` is public and allows any origin. It returns kind,
mode, title, revision, slots, the website's payload and created_at, and omits the token. It serves
the payload without what it shows of a version withdrawn by then, or of a frame computed from one
(`withdrawn_cards.withhold`): a stored card on that version, or of a component an operator
withdrew, is a text card saying it was withdrawn, its title and note are gone, and a payload
naming the version outside its cards answers 404 `frame_unavailable` with cause `revoked`. A
`card` share has no title once its card is withdrawn. A share that loses a card, stored or in a
slot, shows a notice in place of each text the assistant wrote. When the withdrawals cannot be read, the route answers 503
`service_unavailable`.

While `DFO_V2_LIVE_SLOT_PASS` is on, a create, replace, snapshot or delete then brings each of
the share's slots' `hold` rows in line with the share (`slot_pass.settle_slot`): a live slot
over a v2 frame keeps the version it serves, and every other slot keeps none. A settle that
fails is logged, and `datasets-maintenance reconcile-slot-holds` settles the slot later. The
door dispatches the pass job a settle inserts (`SharesDeps.dispatch_pass`). A dispatch that
fails is logged, and the `recover` task dispatches the job, as it does every such job of a door
given no dispatch.

`GET /api/presentation/shares/{share_id}/slots/{slot}/data?format=json|csv|xlsx|parquet&bundle=`
is public and allows any origin. It serves the rows behind the slot's card, JSON by default, on
the frame `dfo_apis.presentation.shares.slots` chooses. That is a snapshot's recorded frame, or a live
slot's newest data, checked again when the last check falls due: after
`newest_frames.FRESHNESS_WINDOW`, or sooner for a `pending` check, after the retry time the
refresh or the run gave. The JSON body and the `x-dfo-freshness` header state `current`, `stale`
or `pending`, and a live slot's `x-dfo-checked-at` says when the check ran. `csv`, `xlsx` and
`parquet` are the card's data file as the components door's data route serves it, unbundled by
default. `bundle=true` serves that route's zip, and with `json` refuses 400 `request_invalid`.
The reply includes a strong `ETag` over what its body is drawn from: the share, its mode and the
slot, the card revision, the frame served and its freshness, the format, and for a card drawn
on a newer frame the catalogue release. An `If-None-Match` naming it answers 304 without
drawing the body while the slot does not need any check: a snapshot, or a live slot whose last check is
not yet due. A live slot over a v2 frame, while `DFO_V2_LIVE_SLOT_PASS` is on, serves the
check the slot pass stored and runs none (`slots.kept_slot_check`). A live slot's reply is
`no-cache`, and so is a snapshot's, so a cache revalidates it before each use and a takedown
reaches it at once. A slot number the share has not had, or a slot a
replacement left empty, answers 404 `not_found`, and so does a note's slot. While
`DFO_V2_LIVE_SLOT_PASS` is on, a read during which another writer moves the slot's check off the
frame it drew twice answers retryable 503 `service_unavailable` with `Retry-After: 1`, so no
reply names a frame the slot's history lacks.

`GET /api/presentation/shares/{share_id}/slots/{slot}` is public and allows any origin. It
answers the slot's card as `GET /api/presentation/components/{component_id}` reads it, plus
`frame` and `freshness`, drawn on the frame the data route serves, chosen by the same function
(`slots.serve_on_slot_frame`), with that frame's retention. `frame` is that frame's
`{spec_id, content_version}`, the identity the history lists, and null for a note. Its
`x-dfo-freshness` and `x-dfo-checked-at` headers, strong `ETag`, 304 and caching are the data
route's, and its `ETag` also covers the frame's retention and, on a newer frame, the vocabulary
revision the read is worded in. A note's card is its stored read. A slot number the share has
not had, or an empty slot, answers 404 `not_found`. A slot whose frame was taken down answers 404
`frame_unavailable` with cause `revoked`, before a 304. Both slot routes answer 404 `not_found`
for a card, or a slot's component, that an operator or owner withdrew (`slots.shown_card`). The
takedown of a version withdraws a card for every revision, and a slot on a revision that draws
another version keeps answering.

Both slot routes take `spec_id` and `content_version`, which name a frame together, as the history's
`frame` and the card read's `frame` state it; one without the other, or either not a well-formed id,
refuses 400 `request_invalid`. Beside the frame, both routes take `component_id` and `revision`, the
card the card read states, which bind the frame to that card: all four together, the frame pair
alone, or none. A card without the frame, one of the card pair without the other, or a malformed id
refuses 400 `request_invalid`. A read naming a frame draws the slot's card on it when the history
has an entry of that card on that frame, the card is the one the read names, and the frame's
retention remains valid (`slots.named_frame`). It states `current` while that entry is the slot's
newest and `stale` once the slot has shown something since, runs no newer-data check and records no
history entry. A frame the history never recorded for the card the slot has now, its component id
and revision, refuses 404 `frame_not_served`, and so does a named card the slot does not contain,
even when a replace put a card in the slot that was served on the same frame, and a note's card on
the card route. A note's data route answers 404 `not_found`, as it does without a frame. A frame
that was withdrawn, or an analysis computed at any depth from a withdrawn version, refuses 404
`frame_unavailable` with cause `revoked`. A frame whose version record is gone, that links no stored frame, or whose `held_until` has
passed is past the share route's retention and refuses 410 `frame_expired`. When only its
`held_until` has passed, a dataset file read can renew its rows while their stored bytes exist. A
share client reads the slot without a frame for its newest version. A door with no snapshot reader
cannot read retention and refuses retryable 503 `service_unavailable`. A retention read that fails
answers its refusal, so a Datasets store that cannot answer gives 503 `service_unavailable`.
Each is checked before a 304, and the read takes the retention once for its checks, its body and its
`ETag`. The reply is `no-cache`, under a strong `ETag` hashed as a default
read's is. Its rows are always the named frame's. The share's mode, the frame's retention, the
freshness and, on a frame other than the card's frame, the catalogue release and vocabulary it is
drawn under follow the share's current state and each moves the `ETag`, so a cache revalidating
after five minutes learns of a takedown, an expiry, a pin or a newer frame. A replace that moves the
slot to another card makes the read refuse `frame_not_served`. A read that names its card keeps
refusing after the replacement is served on the same frame.

`GET /api/presentation/shares/{share_id}/history` is public and allows any origin. It returns a
timeline of what each slot showed, newest first, each frame with its retention counted from when
DFO stored it and whether it is still fetchable (`slots.history_document`). A create, replace
or snapshot conversion records the frame each slot serves in the transaction that writes its
revision, dated with the revision (`ShareStore.create_share`): a live slot whose card kept its
place serves its last check's frame. The history then lists what a share shows before any read,
in the order its writes committed, and a write that cannot record commits nothing. A slot a
replace leaves empty records an entry with `component_id`, `revision`, `frame`, `rendering` and
`retention` null and `fetchable` false, and so does a slot whose card is a note, which draws no
frame. A slot records an entry only when what it shows changes. The route answers a page of
`limit` entries (1 to `HISTORY_PAGE_MAX`, `HISTORY_PAGE_DEFAULT` when left out) and `next`, an
opaque cursor that `before` takes to continue after the page's last entry, `null` on the last
page. A `limit` out of range, or a `before` no page gave, refuses 400 `request_invalid`.

`GET /api/presentation/share-sample?limit=&created_after=&created_before=` draws up to `limit`
shares (1 to `SHARE_SAMPLE_MAX`, `SHARE_SAMPLE_DEFAULT` when left out) at random from those not
taken down, made at or after `created_after` and before `created_before` where given (ISO 8601
with an offset). Each entry states `share_id`, `kind`, `mode`, `created_at` and `slots`, the
slots of the share's latest revision that show a card, and nothing about its owner, title,
write token or payload. It reads only, and is not cacheable. It admits the caller with the
`verify` grant alone (`VERIFY_PRINCIPAL` in the principal header), checked before the query is
read; another caller, and every caller while the principal is unset, refuses 403
`verify_not_permitted`. A `limit` out of range or a timestamp without an offset refuses 400
`request_invalid`. Its path sits outside `/api/presentation/shares/`, so no public route's
pattern matches it.

Every `GET` reply of a public route allows any origin, a refusal included, even one sent before
routing, since the platform's CORS layer (`dfo_data_tools.platform.web.cors`) adds the header. A share id that
names no share, or one taken down, answers 404 `not_found` on every route. A card's frame that
is gone answers 404 `frame_unavailable`, and a frame read that fails answers retryable 503
`service_unavailable`.

Handlers are module-level functions that read `SHARES_DEPS_SLOT`, which the door's lifespan
sets. Every route runs on one executor of `PRESENTATION_COMPONENTS_MAX_CONCURRENCY` threads. A
request can wait up to `SHARES_ADMISSION_WAIT_SECONDS` for a busy executor. That
lets a page read more slots than there are workers. Requests that exhaust the
wait return a retryable 503.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Body, FastAPI, Header, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import (
    AwareDatetime,
)

from dfo_apis.datasets.admission.allowance import (
    AllowanceExhausted,
    AllowanceKind,
    SharedAllowanceLedger,
)
from dfo_apis.datasets.admission.principals import (
    Grant,
    Principal,
    Principals,
    VerifyNotPermitted,
    granted_route_class,
)
from dfo_apis.datasets.admission.retention_admission import (
    CopyClaimUnsettled,
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
    PinUnitHeld,
)
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_apis.datasets.serving.builds.share_holds import answer_holder as answer_holder
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.doors.component_data import (
    COMPONENT_DATA_EXCEPTION_EXEMPLARS,
    COMPONENT_DATA_MEDIA_TYPES,
)
from dfo_apis.presentation.doors.components import (
    DRAW_EXEMPLARS,
    LOOKUP_EXEMPLARS,
    STORE_EXEMPLARS,
)
from dfo_apis.presentation.reads.newest_frames import NewestFrames
from dfo_apis.presentation.shares import operations
from dfo_apis.presentation.shares.access import (
    WriteTokenHeader,
    WriteTokenInvalid,
    WriteTokenRequired,
)
from dfo_apis.presentation.shares.models import (
    CreateAnswerShareBody,
    CreateShareBody,
    ShareCardsBody,
)
from dfo_apis.presentation.shares.operations import (
    SHARES_DEPS_SLOT as SHARES_DEPS_SLOT,
)
from dfo_apis.presentation.shares.operations import (
    ShareDataWithdrawn,
    ShareNotConvertible,
    SharePayloadTooLarge,
    SharesDepsDep,
    SharesUnavailable,
)
from dfo_apis.presentation.shares.operations import (
    SharesDeps as SharesDeps,
)
from dfo_apis.presentation.shares.operations import (
    answer_shares_enabled as answer_shares_enabled,
)
from dfo_apis.presentation.shares.responses import (
    CardIdQuery,
    ContentVersionQuery,
    RevisionQuery,
    SpecIdQuery,
)
from dfo_apis.presentation.shares.search_parts import (
    VersionRequired,
)
from dfo_apis.presentation.shares.slots import (
    HISTORY_PAGE_DEFAULT,
    HISTORY_PAGE_MAX,
    FrameExpired,
    FrameNotServed,
    RetentionUnavailable,
    ShareSlotEmpty,
    SlotCheckMoving,
    SlotFormat,
)
from dfo_apis.presentation.store.revisions import (
    FrameCheck,
)
from dfo_apis.presentation.store.share_import import (
    ShareImport,
    SlotDrawsNoFrame,
    import_website_share,
)
from dfo_apis.presentation.store.shares import (
    MAX_SHARE_PAYLOAD_BYTES,
    ShareIdTaken,
    ShareNotFound,
    ShareNotReplaceable,
    ShareStore,
)
from dfo_apis.presentation.store.store_errors import (
    GeneratedIdCollision,
    PresentationStoreUnavailable,
)
from dfo_apis.presentation.wire.models import (
    SharedResponse,
    ShareHistoryResponse,
    ShareImportResponse,
    ShareReadResponse,
    ShareSampleResponse,
    ShareSlotCardResponse,
    ShareSlotDataResponse,
    ShareWriteResponse,
)
from dfo_apis.presentation.wire.openapi_examples import (
    BUNDLE,
    CREATE_SHARE_BODY,
    CREATED_AFTER,
    CREATED_BEFORE,
    FORMAT,
    HISTORY_LIMIT,
    REPLACE_SHARE_BODY,
    SAMPLE_LIMIT,
    SHARE_IMPORT_BODY,
    SLOT,
    ShareIdPath,
)
from dfo_apis.presentation.wire.path_params import (
    PathParamInvalid,
    require_share_id,
)
from dfo_apis.presentation.wire.refusals import (
    FRAME_UNAVAILABLE_EXEMPLARS,
)
from dfo_apis.presentation.wire.routes import (
    SHARE_HISTORY_PATH,
    SHARE_IMPORT_PATH,
    SHARE_PATH,
    SHARE_SAMPLE_PATH,
    SHARE_SLOT_DATA_PATH,
    SHARE_SLOT_PATH,
    SHARE_SNAPSHOT_PATH,
    SHARES_ENDPOINT,
    SHARES_PATH,
    door_registry_endpoints,
)
from dfo_apis.presentation.wire.stored_intent import StoredIntentRefused
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.snapshot import SnapshotReader
from dfo_apis.stores.specs.errors import SpecRegistryStoreError, SpecRegistryUnavailable
from dfo_data_tools.assembler.core.errors import (
    AssemblerRefusal,
    BindingInvalid,
    ConstraintViolation,
    ReleaseMismatch,
    ResourceExhausted,
    RevisionNotFound,
    SchemaInvalid,
)
from dfo_data_tools.assembler.core.ports import (
    DraftNotFound,
    EditConflict,
    FrameRef,
    FrameStore,
    FrameUnavailable,
    ReleaseRegistry,
    RevisionStore,
    VocabularySource,
)
from dfo_data_tools.assembler.core.write_token import (
    CreateRequestInvalid,
)
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
)
from dfo_data_tools.materialise.output.formats import ExcelIllegalCharacterError
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.web.doors import DoorContribution
from dfo_data_tools.platform.wire.caller import (
    CallerHeaderInvalid,
    CallerUnresolved,
)
from dfo_data_tools.platform.wire.problem import PROBLEM_JSON, ProblemSpec, refused

__all__ = [
    "MAX_SHARE_PAYLOAD_BYTES",
    "SHARES_DEPS_SLOT",
    "SHARE_SAMPLE_DEFAULT",
    "SHARE_SAMPLE_MAX",
    "SharesDeps",
    "build_shares_door",
    "classify_shares_exception",
]

SHARE_SAMPLE_MAX = 500
"""The most shares one sample draws."""

SHARE_SAMPLE_DEFAULT = 100
"""The shares a sample draws when its request names no `limit`."""

# The principals a door built with none admits: nobody, so the import route refuses every caller.
_NO_PRINCIPALS = Principals(header="x-dfo-principal", secrets=())

_EXEMPLAR_FRAME = FrameRef(spec_id="spec_" + "0" * 32, content_version="cv_" + "0" * 32)


class ShareImportNotPermitted(Exception):
    """The caller lacks the `share_import` grant. Maps to 403 `share_import_not_permitted`."""

    def __init__(self, *, presented: bool) -> None:
        self.presented = presented
        detail = "the share import is restricted to its first-party principal"
        if not presented:
            detail = f"no principal header was presented; {detail}"
        super().__init__(detail)


def share_import_gate(principals: Principals) -> Callable[[Request], Principal]:
    """The check the import route runs before FastAPI reads its body: the caller must have
    `share_import` under `principals`.

    Raises:
        ShareImportNotPermitted: The caller lacks the grant.
    """

    def check(request: Request) -> Principal:
        principal = principals.parse(request)
        if Grant.share_import not in principal.grants:
            raise ShareImportNotPermitted(presented=principal.presented is not None)
        return principal

    return check


def classify_shares_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, ShareImportNotPermitted):
        return refused("share_import_not_permitted", detail=str(exc), retryable=False)
    if isinstance(exc, VerifyNotPermitted):
        return refused(exc.code, detail=str(exc), retryable=False)
    return operations.classify_shares_exception(exc)


async def create_share(
    body: Annotated[CreateShareBody, Body(openapi_examples=CREATE_SHARE_BODY)],
    request: Request,
    deps: SharesDepsDep,
) -> Response:
    return await operations.create_share(body, request, deps)


async def create_answer_share(
    body: Annotated[CreateAnswerShareBody, Body(openapi_examples=CREATE_SHARE_BODY)],
    request: Request,
    deps: SharesDepsDep,
) -> Response:
    return await operations.create_answer_share(body, request, deps)


async def replace_share(
    share_id: ShareIdPath,
    body: Annotated[ShareCardsBody, Body(openapi_examples=REPLACE_SHARE_BODY)],
    request: Request,
    deps: SharesDepsDep,
    write_token: WriteTokenHeader = None,
) -> Response:
    return await operations.replace_share(share_id, body, request, deps, write_token)


async def delete_share(
    share_id: ShareIdPath, deps: SharesDepsDep, write_token: WriteTokenHeader = None
) -> Response:
    return await operations.delete_share(share_id, deps, write_token)


async def read_share(share_id: ShareIdPath, deps: SharesDepsDep) -> Response:
    return await operations.read_share(share_id, deps)


async def post_share_snapshot(
    share_id: ShareIdPath,
    request: Request,
    deps: SharesDepsDep,
    write_token: WriteTokenHeader = None,
) -> Response:
    return await operations.post_share_snapshot(share_id, request, deps, write_token)


async def read_share_history(
    share_id: ShareIdPath,
    deps: SharesDepsDep,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=HISTORY_PAGE_MAX,
            description=f"the most entries the page holds, 1 to {HISTORY_PAGE_MAX}",
            openapi_examples=HISTORY_LIMIT,
        ),
    ] = HISTORY_PAGE_DEFAULT,
    before: Annotated[
        str | None,
        Query(
            description="the `next` cursor of the previous page; the page continues after "
            "that page's last entry"
        ),
    ] = None,
) -> Response:
    return await operations.read_share_history(share_id, deps, limit, before)


async def read_share_slot_data(
    share_id: ShareIdPath,
    deps: SharesDepsDep,
    slot: Annotated[int, Path(ge=1, openapi_examples=SLOT)],
    format_: Annotated[SlotFormat, Query(alias="format", openapi_examples=FORMAT)] = "json",
    bundle: Annotated[bool, Query(openapi_examples=BUNDLE)] = False,
    spec_id: SpecIdQuery = None,
    content_version: ContentVersionQuery = None,
    component_id: CardIdQuery = None,
    revision: RevisionQuery = None,
    if_none_match: Annotated[str | None, Header()] = None,
) -> Response:
    return await operations.read_share_slot_data(
        share_id,
        deps,
        slot,
        format_,
        bundle,
        spec_id,
        content_version,
        component_id,
        revision,
        if_none_match,
    )


async def read_share_slot_card(
    share_id: ShareIdPath,
    deps: SharesDepsDep,
    slot: Annotated[int, Path(ge=1, openapi_examples=SLOT)],
    spec_id: SpecIdQuery = None,
    content_version: ContentVersionQuery = None,
    component_id: CardIdQuery = None,
    revision: RevisionQuery = None,
    if_none_match: Annotated[str | None, Header()] = None,
) -> Response:
    return await operations.read_share_slot_card(
        share_id, deps, slot, spec_id, content_version, component_id, revision, if_none_match
    )


async def put_share_import(
    share_id: ShareIdPath,
    body: Annotated[ShareImport, Body(openapi_examples=SHARE_IMPORT_BODY)],
    deps: SharesDepsDep,
) -> Response:
    require_share_id(share_id)

    def job() -> Response:
        imported = import_website_share(
            share_id,
            body,
            share_store=deps.share_store,
            revision_store=deps.revision_store,
            frame_store=deps.import_frame_store,
        )
        return JSONResponse(
            {"id": share_id, "imported": imported},
            status_code=201 if imported else 200,
            headers={"Cache-Control": "no-store"},
        )

    return await operations.run_share_job(deps, job)


async def read_share_sample(
    deps: SharesDepsDep,
    limit: Annotated[
        int,
        Query(
            ge=1,
            le=SHARE_SAMPLE_MAX,
            description=f"the most shares the sample draws, 1 to {SHARE_SAMPLE_MAX}",
            openapi_examples=SAMPLE_LIMIT,
        ),
    ] = SHARE_SAMPLE_DEFAULT,
    created_after: Annotated[
        AwareDatetime | None,
        Query(
            description="draw only shares made at or after this ISO 8601 timestamp",
            openapi_examples=CREATED_AFTER,
        ),
    ] = None,
    created_before: Annotated[
        AwareDatetime | None,
        Query(
            description="draw only shares made before this ISO 8601 timestamp",
            openapi_examples=CREATED_BEFORE,
        ),
    ] = None,
) -> Response:
    def job() -> Response:
        sampled = deps.share_store.sample_shares(
            limit=limit, created_after=created_after, created_before=created_before
        )
        document = {
            "shares": [
                {
                    "share_id": share.id,
                    "kind": share.kind,
                    "mode": share.mode,
                    "created_at": share.created_at.isoformat(),
                    "slots": share.slots,
                }
                for share in sampled
            ]
        }
        return JSONResponse(document, headers={"Cache-Control": "no-store"})

    return await operations.run_share_job(deps, job)


# The refusals of a slot read that depend on what it names or shows.
_SLOT_REFUSALS: dict[int | str, dict[str, object]] = {
    status: {
        "description": description,
        "content": {PROBLEM_JSON: {"schema": {"$ref": "#/components/schemas/ProblemDetails"}}},
    }
    for status, description in {
        404: "not_found: no such share or slot, or a slot that shows no card. frame_not_served: "
        "the slot never served its card on the frame named, or holds another card than the one "
        "named. frame_unavailable: with cause revoked, the data of the frame named or shown was "
        "withdrawn; otherwise the frame cannot be loaded, with the reason as its cause.",
        410: "frame_expired: the frame named is past the share route's retention.",
    }.items()
}


def build_shares_door(
    *,
    release_registry: ReleaseRegistry | None = None,
    share_store: ShareStore | None = None,
    revision_store: RevisionStore | None = None,
    frame_store: FrameStore | None = None,
    snapshot_reader: SnapshotReader | None = None,
    newest: NewestFrames | None = None,
    dispatch_pass: Callable[[Job], object] | None = None,
    vocabulary_source: VocabularySource | None = None,
    allowances: SharedAllowanceLedger | None = None,
    caller: CallerSettings | None = None,
    principals: Principals | None = None,
    dataset_store: DatasetStore | None = None,
    check_frame: FrameCheck | None = None,
    now: Callable[[], datetime] | None = None,
    pool_size: int | None = None,
    budget: ShutdownBudget | None = None,
) -> DoorContribution:
    """Build the shares door. The lifespan builds each store left out over the live pools: the
    share and revision stores over the presentation pool, the frame store over the datasets
    pool, and the limit ledger over the datasets pool with `DatasetsBuildSettings`' limits.
    The share unit and a frame store built here spend from one ledger, `allowances` when given.
    A frame store built here brings its snapshot reader; with one given, `snapshot_reader` is
    the history's, and left out the history states no retention. `newest` answers live slots'
    newer-data checks; left out, every live slot serves its card's frame as stale.
    `dispatch_pass` dispatches the pass job a share write's settle inserts. Left out, the job
    waits for the `recover` task. `vocabulary_source` gives the words a slot's card drawn on a newer frame is described in,
    and defaults to a `LiveVocabularySource` over the code index.
    `release_registry`, which a live slot draws its card on a newer frame under, defaults to the
    baked release. `caller` defaults to those settings' `caller`, and the public site to
    `DFO_PUBLIC_SITE_URL`. The import route admits the principal `principals` grants
    `share_import`, and with no `principals` refuses every caller. It pins through the frame
    store given, or through a store built here that spends nothing. The share sample route
    admits the principal `principals` grants `verify`, and with no `principals` refuses every
    caller. A door that builds its frame store keeps live slots' versions through that store's
    keeping deps (`SharesDeps.slot_pass`) and pins them through that store
    (`SharesDeps.slot_pins`), and a door given a frame store keeps none. A v2 answer's share
    and the withdrawals a share create or read checks read `dataset_store`, or a store over the
    datasets pool; a door given a frame store and no `dataset_store` refuses such a create, and
    the create or read of a share whose payload names a version.
    `check_frame` refuses a frame that was withdrawn, and defaults to the check of the live
    `revision_store`. The door does not start with a store that brings none and no `check_frame`.
    """
    answer_shares = answer_shares_enabled()
    lifespan = operations.build_shares_lifespan(
        release_registry=release_registry,
        share_store=share_store,
        revision_store=revision_store,
        frame_store=frame_store,
        snapshot_reader=snapshot_reader,
        newest=newest,
        dispatch_pass=dispatch_pass,
        vocabulary_source=vocabulary_source,
        allowances=allowances,
        caller=caller,
        dataset_store=dataset_store,
        check_frame=check_frame,
        now=now,
        pool_size=pool_size,
        budget=budget,
        answer_shares=answer_shares,
    )

    return share_routes(lifespan=lifespan, principals=principals, answer_shares=answer_shares)


def share_routes(
    *,
    lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]],
    principals: Principals | None,
    answer_shares: bool,
) -> DoorContribution:
    """Register public routes over the same resources as the site's share operations."""
    effective_principals = principals if principals is not None else _NO_PRINCIPALS
    router = APIRouter()
    router.add_api_route(
        SHARES_PATH,
        create_answer_share if answer_shares else create_share,
        name="create_share",
        methods=["POST"],
        status_code=201,
        response_model=SharedResponse,
        responses={
            404: {
                "description": "not_found: a card or revision that does not exist or was "
                "withdrawn, or a write_token whose share was taken down. frame_unavailable: with "
                "cause revoked and issues, a payload that shows withdrawn data; otherwise a "
                "card's frame, or an answer's dataset or version, that cannot be served or kept, "
                "with the reason as its cause.",
                "content": {
                    PROBLEM_JSON: {"schema": {"$ref": "#/components/schemas/ProblemDetails"}}
                },
            }
        },
        description="Publish cards as a share: one slot per card, a live link (latest=true) "
        "that follows new data or a snapshot (latest=false) that keeps the versions its cards "
        "draw now. Every card's frame is pinned. Spends one unit of the caller's daily share "
        "allowance, and one unit of its daily pin allowance and of the shared pin budgets for "
        "each new pinned copy. The reply's write_token grants replacing and deleting the share. A "
        "payload that shows withdrawn data refuses frame_unavailable with cause revoked, and "
        "stores, pins and spends nothing. Its issues point at each stored card at fault, with the "
        "card's id as member, and at /payload when something outside those cards is at fault.",
    )
    router.add_api_route(
        SHARE_PATH,
        read_share,
        methods=["GET"],
        response_model=ShareReadResponse,
        description="Read a share: its kind, mode, title, latest revision, slots and the "
        "website's payload. Any origin may read it. It omits the write token.",
    )
    router.add_api_route(
        SHARE_PATH,
        replace_share,
        methods=["PUT"],
        response_model=ShareWriteResponse,
        description="Give a live share new cards under the same URLs, as its next revision. "
        "Slot n shows the nth card, and slots past the last card stay empty. Needs the share's "
        "write token in x-dfo-write-token. Several cards make a card share a canvas share. A "
        "snapshot refuses share_not_replaceable. Each new "
        "pinned copy spends one unit of the caller's daily pin allowance and of the shared pin "
        "budgets.",
    )
    router.add_api_route(
        SHARE_PATH,
        delete_share,
        methods=["DELETE"],
        status_code=204,
        response_class=Response,
        description="Take a share down. Needs the share's write token in x-dfo-write-token.",
    )
    router.add_api_route(
        SHARE_SNAPSHOT_PATH,
        post_share_snapshot,
        methods=["POST"],
        response_model=ShareWriteResponse,
        description="Turn a live share into a snapshot under the same URLs. Each slot keeps "
        "the frame it serves now, pinned. Needs the share's write token in x-dfo-write-token. "
        "A snapshot answers as it is. No route turns a snapshot live. "
        + ("A live share of a v2 answer refuses share_not_convertible. " if answer_shares else "")
        + "Each new pinned copy spends one unit of the caller's daily pin allowance and of the "
        "shared pin budgets.",
    )
    router.add_api_route(
        SHARE_IMPORT_PATH,
        put_share_import,
        methods=["PUT"],
        status_code=201,
        response_model=ShareImportResponse,
        responses={
            200: {
                "description": "An earlier import stored this share, which is left as it is.",
                "model": ShareImportResponse,
            }
        },
        route_class_override=granted_route_class(share_import_gate(effective_principals)),
        description="Store one of the website's shares under its own id, for the website's "
        "share migration job. Admits the share import principal alone. The body is the "
        "share's export line less its id, plus write_token_sha256. Pins the frames the share "
        "shows, spending no allowance. 201 when stored, 200 when an earlier import stored it.",
    )
    router.add_api_route(
        SHARE_SAMPLE_PATH,
        read_share_sample,
        methods=["GET"],
        response_model=ShareSampleResponse,
        route_class_override=granted_route_class(effective_principals.require(Grant.verify)),
        description="Draw up to limit shares at random from those not taken down, optionally "
        "made within [created_after, created_before), each with its kind, mode, created_at and "
        "the number of slots showing a card. It states no owner, title, token or payload. "
        "Admits the verify principal alone.",
    )
    router.add_api_route(
        SHARE_HISTORY_PATH,
        read_share_history,
        methods=["GET"],
        response_model=ShareHistoryResponse,
        description="What each of the share's slots showed, newest first, a page of up to "
        f"limit entries (default {HISTORY_PAGE_DEFAULT}) at a time: every frame it served, "
        "with its retention counted from when DFO stored it and whether it is still "
        "fetchable, and an entry with a null card and frame from when a replace left the slot "
        "empty. next names the following page's cursor, to send as before, and is null on "
        "the last page. Any origin may read it.",
    )
    router.add_api_route(
        SHARE_SLOT_PATH,
        read_share_slot_card,
        methods=["GET"],
        response_class=Response,
        responses={
            200: {
                "description": "The slot's card as a component read states it, drawn on the "
                "frame the slot's data route serves, with that frame as frame, its retention "
                "and the freshness. x-dfo-freshness and a live slot's x-dfo-checked-at are the "
                "data route's. A strong ETag answers If-None-Match with 304. Any origin may "
                "read it.",
                "model": ShareSlotCardResponse,
            },
            304: {"description": "The If-None-Match ETag still names this card."},
            **_SLOT_REFUSALS,
        },
        description="Read the card a share's slot shows, drawn on the frame the slot serves. "
        "That is a snapshot's recorded frame, or a live slot's newest data, checked at most "
        "every 15 minutes, as the slot's data route chooses it. With spec_id and "
        "content_version, the card is drawn on that frame, current while it is the slot's "
        "newest in the history and stale after. With component_id and "
        "revision too, the frame is served only while the slot holds that card. 404 "
        "frame_not_served when the share's history never recorded the slot's current card on "
        "it or the slot no longer holds the named card, 410 "
        "frame_expired once the frame is past the share route's retention, and 404 "
        "frame_unavailable with cause revoked once the frame was withdrawn.",
    )
    router.add_api_route(
        SHARE_SLOT_DATA_PATH,
        read_share_slot_data,
        methods=["GET"],
        response_class=Response,
        responses={
            200: {
                "description": "The rows behind the slot's card. JSON (the default) states "
                "the slot, its card and frame and the freshness beside the rows; csv, xlsx and "
                "parquet are the card's data file, and bundle=true serves the components data "
                "route's zip around it. x-dfo-freshness states current, stale or "
                "pending, and a live slot's x-dfo-checked-at when DFO last checked for newer "
                "data. A strong ETag answers If-None-Match with 304. Any origin may read it.",
                "model": ShareSlotDataResponse,
                "content": {media_type: {} for media_type in COMPONENT_DATA_MEDIA_TYPES},
            },
            304: {"description": "The If-None-Match ETag still names these rows."},
            **_SLOT_REFUSALS,
        },
        description="Read the rows a share's slot serves. The frame is a snapshot's recorded "
        "frame, or a live slot's newest data, checked at most every 15 minutes. With spec_id "
        "and content_version, the rows are that frame's, current while it is the slot's newest "
        "in the history and stale after. With component_id and "
        "revision too, the rows are served only while the slot holds that card. 404 "
        "frame_not_served when the share's history never recorded the slot's current card on "
        "it or the slot no longer holds the named card, 410 frame_expired "
        "once the frame is past the share route's retention, and 404 frame_unavailable with "
        "cause revoked once the frame was withdrawn.",
    )

    return DoorContribution(
        router=router,
        registry_endpoints=door_registry_endpoints(router),
        public_paths=frozenset(
            (SHARE_PATH, SHARE_HISTORY_PATH, SHARE_SLOT_PATH, SHARE_SLOT_DATA_PATH)
        ),
        classify=classify_shares_exception,
        exception_types=(
            WriteTokenRequired,
            WriteTokenInvalid,
            ShareNotReplaceable,
            ShareNotConvertible,
            VersionRequired,
            ShareIdTaken,
            ShareImportNotPermitted,
            VerifyNotPermitted,
            SlotDrawsNoFrame,
            ShareNotFound,
            ShareSlotEmpty,
            FrameNotServed,
            FrameExpired,
            RetentionUnavailable,
            SlotCheckMoving,
            SharePayloadTooLarge,
            ComponentHoldsNoData,
            ComponentExportMismatch,
            ExcelIllegalCharacterError,
            SchemaInvalid,
            BindingInvalid,
            ConstraintViolation,
            ResourceExhausted,
            ReleaseMismatch,
            SharesUnavailable,
            AllowanceExhausted,
            PinBudgetExhausted,
            OpenPinBudgetExhausted,
            PinUnitHeld,
            CopyClaimUnsettled,
            CreateRequestInvalid,
            CallerHeaderInvalid,
            CallerUnresolved,
            PathParamInvalid,
            DraftNotFound,
            RevisionNotFound,
            EditConflict,
            FrameUnavailable,
            GeneratedIdCollision,
            PresentationStoreUnavailable,
            DatasetsStoreUnavailable,
            SpecRegistryUnavailable,
            SpecRegistryStoreError,
            RequestValidationError,
            StoredIntentRefused,
        ),
        endpoint_exemplars={
            SHARES_ENDPOINT: (
                *LOOKUP_EXEMPLARS,
                *STORE_EXEMPLARS,
                *DRAW_EXEMPLARS,
                # A slot's read raises a refusal of the card's stored intent as
                # `StoredIntentRefused`.
                *(
                    StoredIntentRefused(exemplar)
                    for exemplar in DRAW_EXEMPLARS
                    if isinstance(exemplar, AssemblerRefusal)
                ),
                *FRAME_UNAVAILABLE_EXEMPLARS,
                *COMPONENT_DATA_EXCEPTION_EXEMPLARS,
                WriteTokenRequired("Ab3dEf7h"),
                WriteTokenInvalid("Ab3dEf7h"),
                ShareNotReplaceable("Ab3dEf7h"),
                ShareNotConvertible("Ab3dEf7h"),
                VersionRequired(index=0, dataset_id="spec_" + "0" * 32),
                ShareIdTaken("Ab3dEf7h"),
                ShareImportNotPermitted(presented=False),
                VerifyNotPermitted(presented=False),
                SlotDrawsNoFrame(index=0, component_id="cmp_a", revision=1),
                ShareNotFound("Ab3dEf7h"),
                ShareSlotEmpty(share_id="Ab3dEf7h", slot=2),
                ShareDataWithdrawn({0: "w1"}, elsewhere=True),
                FrameNotServed(share_id="Ab3dEf7h", slot=1, frame=_EXEMPLAR_FRAME),
                FrameExpired(share_id="Ab3dEf7h", slot=1, frame=_EXEMPLAR_FRAME, reason="exemplar"),
                RetentionUnavailable(),
                SlotCheckMoving(share_id="Ab3dEf7h", slot=1),
                SharePayloadTooLarge("exemplar"),
                SharesUnavailable(),
                AllowanceExhausted(
                    kind=AllowanceKind.share, limit=0, now=datetime(2026, 1, 1, tzinfo=UTC)
                ),
                PinBudgetExhausted(limit=0, now=datetime(2026, 1, 1, tzinfo=UTC)),
                OpenPinBudgetExhausted(limit=0, now=datetime(2026, 1, 1, tzinfo=UTC)),
                PinUnitHeld(retry_after=1),
                CopyClaimUnsettled(),
                CreateRequestInvalid(pointer="/write_token", detail="exemplar"),
                CallerHeaderInvalid(),
                CallerUnresolved("exemplar"),
                GeneratedIdCollision(subject_kind="share"),
            )
        },
        lifespan=lifespan,
    )
