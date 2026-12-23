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

import asyncio
import contextlib
import hashlib
import json
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from typing import Annotated, Protocol, cast

from fastapi import APIRouter, Body, Depends, FastAPI, Header, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import (
    AwareDatetime,
    field_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.admission.allowance import (
    AllowanceExhausted,
    AllowanceKind,
    AllowanceLedger,
    LiveAllowanceLedger,
    SharedAllowanceLedger,
    allowance_limits,
    spending,
)
from dfo_apis.datasets.admission.class_executor import ClassExecutor, build_class_executor
from dfo_apis.datasets.admission.principals import (
    Grant,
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
from dfo_apis.datasets.runtime import v2_serving
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.shutdown import ShutdownBudget
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.share_holds import (
    answer_holder,
    live_slot_pass_enabled,
    lock_slot,
    slot_holder,
    slot_pass_keeps,
)
from dfo_apis.datasets.serving.operations.jobs import Job
from dfo_apis.datasets.serving.operations.task_create_pool import joining_creates
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.config import (
    PRESENTATION_COMPONENTS_MAX_CONCURRENCY,
    PRESENTATION_COMPONENTS_TIMEOUT_SECONDS,
    PresentationSettings,
)
from dfo_apis.presentation.doors.component_data import (
    COMPONENT_DATA_EXCEPTION_EXEMPLARS,
    COMPONENT_DATA_MEDIA_TYPES,
    classify_component_data_exception,
)
from dfo_apis.presentation.doors.components import (
    DRAW_EXEMPLARS,
    LOOKUP_EXEMPLARS,
    STORE_EXEMPLARS,
    classify_components_exception,
)
from dfo_apis.presentation.frames.frame_store import (
    frame_reads_bounded_by,
)
from dfo_apis.presentation.reads.live import build_live_frame_store
from dfo_apis.presentation.reads.newest_frames import NewestFrames
from dfo_apis.presentation.reads.retention import FrameStanding, frame_standing
from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn, withdrawn_among
from dfo_apis.presentation.shares.access import (
    ShareImportNotPermitted,
    WriteTokenHeader,
    WriteTokenInvalid,
    WriteTokenRequired,
    authorise_share_write,
    share_import_gate,
)
from dfo_apis.presentation.shares.models import (
    MAX_LIVE_SHARE_DATA_CARDS,
    CreateAnswerShareBody,
    CreateShareBody,
    SearchAnswerBody,
    ShareCardBody,
    ShareCardsBody,
    card_count_refusal,
)
from dfo_apis.presentation.shares.responses import (
    CardIdQuery,
    ContentVersionQuery,
    RevisionQuery,
    SlotState,
    SpecIdQuery,
    locations,
    matches,
    named_read,
    named_state,
    read_document,
    renderings,
    slot_headers,
    slot_response,
)
from dfo_apis.presentation.shares.search_parts import (
    AnswerRead,
    VersionRequired,
    answer_payload,
    read_answer,
)
from dfo_apis.presentation.shares.slot_pass import SlotDeps, settle_slot, unservable
from dfo_apis.presentation.shares.slots import (
    HISTORY_PAGE_DEFAULT,
    HISTORY_PAGE_MAX,
    FrameExpired,
    FrameNotServed,
    RetentionUnavailable,
    ShareSlotEmpty,
    ShownRevision,
    SlotCheckMoving,
    SlotFormat,
    history_document,
    history_position,
    kept_slot_check,
    named_frame,
    serve_slot,
    serve_slot_card,
    serving_frame,
    shown_card,
    withheld,
)
from dfo_apis.presentation.shares.withdrawn_cards import (
    PayloadWithdrawn,
    ShareWithheld,
    require_unwithdrawn,
    withhold,
)
from dfo_apis.presentation.store.provider import close_shared_pool as close_presentation_pool
from dfo_apis.presentation.store.provider import shared_pool as presentation_shared_pool
from dfo_apis.presentation.store.revisions import (
    FrameCheck,
    LivePresentationStore,
    SeesWithdrawn,
)
from dfo_apis.presentation.store.share_import import (
    ShareImport,
    SlotDrawsNoFrame,
    import_website_share,
)
from dfo_apis.presentation.store.shares import (
    MAX_SHARE_PAYLOAD_BYTES,
    MINT_ATTEMPTS,
    HeldCard,
    LiveShareStore,
    Renderings,
    ShareCard,
    ShareIdTaken,
    ShareKind,
    ShareNotFound,
    ShareNotReplaceable,
    ShareRecord,
    ShareStore,
    ShareWriteTokenInUse,
    SlotCards,
    SlotCheck,
    frame_references,
    payload_refusal,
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
    require_component_id,
    require_share_id,
)
from dfo_apis.presentation.wire.refusals import (
    FRAME_UNAVAILABLE_EXEMPLARS,
    frame_unavailable_spec,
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
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.provider import close_shared_pool as close_dataset_pool
from dfo_apis.stores.database.provider import shared_pool as dataset_shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import SnapshotReader
from dfo_apis.stores.specs.errors import SpecRegistryStoreError, SpecRegistryUnavailable
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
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
    SHARE_WRITE_TOKEN_PREFIX,
    CreateRequestInvalid,
    mint_write_token,
    require_client_write_token,
    write_token_digest,
)
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
)
from dfo_data_tools.assembler.pipeline.stored_revision import read_stored_revision
from dfo_data_tools.materialise.output.formats import ExcelIllegalCharacterError
from dfo_data_tools.platform.runtime.config import CallerSettings, PublicSiteSettings
from dfo_data_tools.platform.runtime.flags import lenient_bool
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.telemetry.timings import PhaseTimings
from dfo_data_tools.platform.web.doors import DoorContribution
from dfo_data_tools.platform.web.state import StateSlot
from dfo_data_tools.platform.wire.caller import (
    Caller,
    CallerHeaderInvalid,
    CallerUnresolved,
    resolve_caller,
)
from dfo_data_tools.platform.wire.problem import PROBLEM_JSON, ProblemIssue, ProblemSpec, refused
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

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


class SharePayloadTooLarge(Exception):
    """A create's payload is over `MAX_SHARE_PAYLOAD_BYTES`. Maps to 413 `payload_too_large`."""


class ShareDataWithdrawn(FrameUnavailable):
    """A create's payload shows withdrawn data (`withdrawn_cards.require_unwithdrawn`). `issues`
    has one entry for each card of the payload at fault, then one for the payload when something outside
    those cards is."""

    def __init__(self, cards: Mapping[int, str | None], *, elsewhere: bool) -> None:
        self.issues = [
            ProblemIssue(pointer=f"/payload/widgets/{index}", member=card_id)
            for index, card_id in cards.items()
        ]
        if elsewhere:
            self.issues.append(ProblemIssue(pointer="/payload"))
        super().__init__(reason="revoked", detail="the payload shows data that was withdrawn")


class ShareNotConvertible(Exception):
    """A snapshot conversion names a live share of a v2 answer. Maps to 409
    `share_not_convertible`."""

    def __init__(self, share_id: str) -> None:
        self.share_id = share_id
        super().__init__(
            f"share {share_id!r} is a live share of a v2 answer, whose parts keep no version; "
            "create a snapshot share of the answer, naming the version each part was drawn from"
        )


# How long a request waits for a thread of the shares executor before it answers 503.
SHARES_ADMISSION_WAIT_SECONDS = 5.0


class SharesUnavailable(Exception):
    """No executor thread came free within `SHARES_ADMISSION_WAIT_SECONDS`, or the lifespan has
    not set the door's dependencies. Maps to retryable 503 `service_unavailable`."""

    def __init__(self) -> None:
        super().__init__("the shares door cannot take this request right now; retry")


class SlotPins(Protocol):
    """A frame store whose pin keeps a v2 version for a holder other than the component
    (`dfo_apis.presentation.frames.frame_store.LiveFrameStore.pin`)."""

    def pin(
        self,
        *,
        frame_ref: FrameRef,
        component_id: str,
        caller: Caller | None = None,
        holder: Holder | None = None,
    ) -> bool | None: ...


@dataclass
class SharesDeps:
    """What the share routes read, set on the app by the door's lifespan."""

    share_store: ShareStore
    # Reads the cards an import names, and refuses a withdrawn card or frame.
    revision_store: RevisionStore
    # Reads the cards a create or replace names and refuses a withdrawn card. `check_frame`
    # answers for their frames, all at once.
    share_revisions: RevisionStore
    # Reads the card revisions a share already shows (`SlotRevisionStore`).
    slot_revisions: RevisionStore
    # Refuses a withdrawn frame, for every route that draws a slot's card or its data, and for
    # the cards a share takes in.
    check_frame: FrameCheck
    frame_store: FrameStore
    release_registry: ReleaseRegistry
    allowances: AllowanceLedger
    caller: CallerSettings
    site: PublicSiteSettings
    executor: ClassExecutor
    # The frame store the share import pins through, spending no limit or budget.
    import_frame_store: FrameStore
    # The version records history entries take their retention from. `None` states none.
    snapshot_reader: SnapshotReader | None = None
    # Where a live slot asks for newer data. `None` leaves every live slot stale.
    newest: NewestFrames | None = None
    # The words a card drawn on a newer frame is described in. `None` describes none.
    vocabulary_source: VocabularySource | None = None
    now: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
    # What the slot pass keeps a live slot's versions through. `None` keeps none, and every
    # live slot runs its check at read time.
    slot_pass: SlotDeps | None = None
    # Dispatches the pass job a settle inserts. `None` leaves it to the `recover` task.
    dispatch_pass: Callable[[Job], object] | None = None
    # What a live slot the pass keeps is kept through for the slot's holder before the share
    # commits, and a snapshot of a v2 answer keeps its versions through. `None` pins every card
    # for its component, and refuses a snapshot of a v2 answer.
    slot_pins: SlotPins | None = None
    # Where a v2 answer's share reads its datasets' definitions and versions, and a share create
    # or read the withdrawals of the versions its payload names. `None` refuses such a create, and
    # such a read, with retryable 503 `service_unavailable`.
    dataset_store: DatasetStore | None = None
    # Whether the door stores shares of a v2 answer (`answer_shares_enabled`), so a snapshot
    # conversion of a live one refuses `share_not_convertible`.
    answer_shares: bool = False


logger = logging.getLogger(__name__)

SHARES_DEPS_SLOT: StateSlot[SharesDeps] = StateSlot(
    "presentation_shares_deps", unset_exception=SharesUnavailable
)

SharesDepsDep = Annotated[SharesDeps, Depends(SHARES_DEPS_SLOT)]


class _AnswerShareSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")

    v2_answer_shares: bool = False

    @field_validator("v2_answer_shares", mode="before")
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=frozenset({"1", "true"}), strip=True)(value)


def answer_shares_enabled() -> bool:
    """Whether `DFO_V2_ANSWER_SHARES` is on, read on each call. Only `1` and `true` turn it on.
    The shares door reads it once, when it is built."""
    return _AnswerShareSettings().v2_answer_shares


def _read_cards(
    cards: Iterable[ShareCardBody], *, shown: Set[tuple[str, int]], deps: SharesDeps
) -> tuple[list[ShareCard], Renderings]:
    """The stored card revisions `cards` name, each with the frame it draws, and the rendering
    each recorded. The frames are checked together once the cards are read. A revision in
    `shown`, which the share shows already, is read from `deps.slot_revisions` and its frame is
    not checked here, so a share keeps a revision of a card withdrawn since, and its slot refuses
    each read. While the slot pass runs, the replace itself is refused (`revoked`), and none of its
    cards is stored, when the only frame a slot the pass keeps can keep is withdrawn
    (`_kept_write`).

    Raises:
        PathParamInvalid: A component id is malformed.
        DraftNotFound: No component exists at an id.
        RevisionNotFound: A component has no such revision.
        EditConflict: A component has no revision at all.
        FrameUnavailable: A card or the frame it draws is withdrawn (`revoked`), or its frame is
            an analysis whose inputs cannot be named (`unknown`).
        DatasetsStoreUnavailable: The withdrawals could not be read.
    """
    read: list[ShareCard] = []
    renderings: dict[tuple[str, int], Mapping[str, object] | None] = {}
    for card in cards:
        require_component_id(card.component_id)
        record = read_stored_revision(
            component_id=card.component_id,
            revision=card.revision,
            revision_store=(
                deps.slot_revisions
                if (card.component_id, card.revision) in shown
                else deps.share_revisions
            ),
        )
        frame = cast("Mapping[str, str] | None", record.stored_intent.get("frame_ref"))
        read.append(
            ShareCard(
                component_id=card.component_id,
                revision=card.revision,
                frame=FrameRef(**frame) if frame is not None else None,
            )
        )
        renderings[(card.component_id, card.revision)] = record.frame_rendering
    deps.check_frame(
        *dict.fromkeys(
            card.frame
            for card in read
            if card.frame is not None and (card.component_id, card.revision) not in shown
        )
    )
    return read, renderings


def _require_live_data_cards(cards: Iterable[ShareCard]) -> None:
    """Refuse more than `MAX_LIVE_SHARE_DATA_CARDS` data cards for a live share.

    Raises:
        RequestValidationError: `cards` has more data cards than a live share takes.
    """
    count = sum(1 for card in cards if card.frame is not None)
    if count > MAX_LIVE_SHARE_DATA_CARDS:
        raise RequestValidationError(
            [
                {
                    "type": "value_error",
                    "loc": ("body", "cards"),
                    "msg": f"a live share holds at most {MAX_LIVE_SHARE_DATA_CARDS} data cards, "
                    f"not {count}",
                    "input": None,
                }
            ]
        )


def _pin(cards: Iterable[ShareCard], *, caller: Caller, deps: SharesDeps) -> None:
    """Pin the frame each distinct card in `cards`, as `_read_cards` gave them, draws, with a
    derived frame's roots, each new pinned copy spending `caller`'s units. A note pins nothing."""
    for card in dict.fromkeys(cards):
        if card.frame is not None:
            deps.frame_store.pin(
                frame_ref=card.frame, component_id=card.component_id, caller=caller
            )


def _pass_kept_slots(cards: Sequence[ShareCard], *, deps: SharesDeps) -> dict[int, ShareCard]:
    """The cards of a live share's slots, by slot number from 1, that the slot pass keeps
    (`share_holds.slot_pass_keeps`), or none while the setting is off or the door lacks the
    deps."""
    if deps.slot_pass is None or deps.slot_pins is None or not live_slot_pass_enabled():
        return {}
    store = deps.slot_pass.keeping.store
    return {
        slot: card
        for slot, card in enumerate(cards, start=1)
        if card.frame is not None
        and slot_pass_keeps(
            store, dataset_id=card.frame.spec_id, version_id=card.frame.content_version
        )
    }


# The refusals of a keep of a slot's served frame that leave the slot to keep its card's frame.
_LOST_FRAME_REASONS = frozenset({"expired", "revoked"})


def _served_frames(
    current: ShareRecord | None, kept: Mapping[int, ShareCard], *, deps: SharesDeps
) -> dict[int, FrameRef]:
    """The frame each slot of `kept` serves now where `current` shows the same card in it: its
    check's frame, as `slot_pass.settle_slot` keeps it, when the slot pass keeps that frame
    (`share_holds.slot_pass_keeps`). The caller holds the slots' locks."""
    if current is None:
        return {}
    slot_pass = deps.slot_pass
    assert slot_pass is not None
    served: dict[int, FrameRef] = {}
    for slot, card in kept.items():
        if slot > len(current.slots) or current.slots[slot - 1].card != card:
            continue
        check = deps.share_store.slot_check(share_id=current.id, slot=slot, card=card)
        if (
            check is not None
            and check.frame != card.frame
            and slot_pass_keeps(
                slot_pass.keeping.store,
                dataset_id=check.frame.spec_id,
                version_id=check.frame.content_version,
            )
        ):
            served[slot] = check.frame
    return served


def _kept_write[R](
    share_id: str,
    kept: Mapping[int, ShareCard],
    write: Callable[[Mapping[int, FrameRef]], R],
    *,
    current: ShareRecord | None,
    caller: Caller,
    deps: SharesDeps,
) -> R:
    """Keep the frame of each slot in `kept` for the slot's holder in share `share_id`, each
    keep that copies spending `caller`'s units, then run `write` with the frame each slot's
    `hold` row was placed for, all under the locks of those slots, taken in slot order in one
    transaction that commits after `write` returns. A settle of one of the slots
    (`slot_pass.settle_slot`) therefore reads the share `write` committed, or the share as it
    was when `write` fails, and never ends a `hold` row kept for a write that then commits. A
    slot that `current`, the share a replace read, shows with the same card keeps the frame it
    serves, read under the locks (`_served_frames`), which may be newer than its card's. When
    that frame cannot be kept, as expired or withdrawn, the slot keeps its card's frame.

    `write` runs inside a dataset store transaction that re-reads, under the retention lock,
    that each kept frame is still servable (`slot_pass.unservable`), so no withdrawal commits
    between that read and the write. A slot whose served frame was withdrawn after its keep
    keeps its card's frame on a second try.

    Raises:
        FrameUnavailable: A card's own frame is withdrawn or gone at the write (`revoked`).
    """
    slot_pass, slot_pins = deps.slot_pass, deps.slot_pins
    assert slot_pass is not None and slot_pins is not None
    with slot_pass.locks.transaction() as lock_tx:
        for slot in sorted(kept):
            lock_slot(lock_tx, slot_holder(share_id, slot).id)
        # A delete can commit while a replace waits for its slot locks.
        if current is not None:
            deps.share_store.read_share(share_id=share_id)
        served = _served_frames(current, kept, deps=deps)
        while True:
            held = _keep_slots(share_id, kept, served, caller=caller, deps=deps)
            holders = {slot_holder(share_id, slot).id: slot for slot in held}
            with slot_pass.keeping.store.transaction() as fence_tx:
                refused = unservable(
                    fence_tx,
                    {holder: held[slot].content_version for holder, slot in holders.items()},
                )
                if not refused:
                    return write(held)
            lost = {holders[holder] for holder in refused}
            if any(held[slot] == kept[slot].frame for slot in lost):
                slot = min(slot for slot in lost if held[slot] == kept[slot].frame)
                raise FrameUnavailable(
                    reason="revoked",
                    detail=f"{held[slot]} was taken down while share {share_id!r} kept it",
                )
            served = {slot: frame for slot, frame in served.items() if slot not in lost}


def _keep_slots(
    share_id: str,
    kept: Mapping[int, ShareCard],
    served: Mapping[int, FrameRef],
    *,
    caller: Caller,
    deps: SharesDeps,
) -> dict[int, FrameRef]:
    """Keep, for each slot of `kept`, the frame `served` names, else, or when that one cannot be
    kept, the card's frame, and return the frame each slot kept. The caller holds the slots'
    locks."""
    slot_pins = deps.slot_pins
    assert slot_pins is not None
    held: dict[int, FrameRef] = {}
    for slot, card in kept.items():
        assert card.frame is not None
        holder = slot_holder(share_id, slot)
        if (frame := served.get(slot)) is not None:
            try:
                slot_pins.pin(
                    frame_ref=frame,
                    component_id=card.component_id,
                    caller=caller,
                    holder=holder,
                )
                held[slot] = frame
                continue
            except FrameUnavailable as exc:
                if exc.reason not in _LOST_FRAME_REASONS:
                    raise
                logger.warning(
                    "Share digest %s slot %s cannot keep the frame it serves, %s; it keeps "
                    "its card's frame %s",
                    key_digest("share", share_id),
                    slot,
                    frame,
                    card.frame,
                    exc_info=True,
                )
        slot_pins.pin(
            frame_ref=card.frame,
            component_id=card.component_id,
            caller=caller,
            holder=holder,
        )
        held[slot] = card.frame
    return held


def _settled_on_failure[R](
    share_id: str, slots: int, write: Callable[[], R], *, deps: SharesDeps
) -> R:
    """Run `write`, and when it raises, settle slots 1 to `slots` of share `share_id` before
    raising it, so the `hold` rows kept for a write that did not commit end."""
    try:
        return write()
    except Exception:
        _settle_slots(share_id, slots, deps=deps)
        raise


def _created_share(
    cards: Sequence[ShareCard],
    *,
    live: bool,
    caller: Caller,
    deps: SharesDeps,
    create: Callable[[str | None], ShareRecord],
) -> ShareRecord:
    """Pin `cards` and store the share through `create`, given the share id the door minted
    or `None`, by the rules of the module docstring.

    Raises:
        GeneratedIdCollision: Every id minted for a share whose slots are kept was taken.
    """
    kept = _pass_kept_slots(cards, deps=deps) if live else {}
    _pin(
        (card for slot, card in enumerate(cards, start=1) if slot not in kept),
        caller=caller,
        deps=deps,
    )
    if not kept:
        return create(None)
    for _ in range(MINT_ATTEMPTS):
        share_id = deps.share_store.mint_share_id()

        def write(share_id: str = share_id) -> ShareRecord:
            return _kept_write(
                share_id,
                kept,
                lambda held: create(share_id),
                current=None,
                caller=caller,
                deps=deps,
            )

        try:
            return _settled_on_failure(share_id, len(cards), write, deps=deps)
        except ShareIdTaken:
            continue
    raise GeneratedIdCollision(subject_kind="share")


def _release_answer_keeps(versions: Iterable[str], share_id: str, *, deps: SharesDeps) -> None:
    """End the `hold` rows the answer share `share_id` has on `versions` (`answer_holder`), for a
    create that did not commit or a share taken down. Releasing a version it has not kept
    changes nothing. A release that fails is logged, and `reconcile-slot-holds` ends the keep
    once its share is gone."""
    if deps.dataset_store is None:
        return
    holder = answer_holder(share_id)
    for version_id in versions:
        try:
            keeping.release(deps.dataset_store, version_id=version_id, holder=holder)
        except Exception:
            logger.exception(
                "releasing %s for share digest %s failed", version_id, key_digest("share", share_id)
            )


def _answer_parts(share: ShareRecord) -> list[Mapping[str, object]] | None:
    """The `version_parts` of a share of a v2 answer, `None` for any other share."""
    payload = share.payload
    if share.kind != "search" or not isinstance(payload, Mapping):
        return None
    parts = payload.get("version_parts")
    if payload.get("identity_version") != 2 or not isinstance(parts, list):
        return None
    return [part for part in parts if isinstance(part, Mapping)]


# The protection `_shown` gives. The rollback check (`stores/database/migrate.py`) refuses an
# image without this line once a version is withdrawn, so it goes when the protection does.
HONOURS = "withdrawn_versions_in_shares"

# How long a share read or create waits for a datasets connection to read the withdrawals on, so
# a stalled database keeps few of the door's threads waiting.
_WITHDRAWALS_WAIT_SECONDS = 2.0


def _withdrawn(references: Set[VersionReference], *, deps: SharesDeps) -> Set[VersionReference]:
    """The `references` that name a withdrawn version or a frame computed from one
    (`withdrawn_among`).

    Raises:
        SharesUnavailable: The door has no dataset store to read withdrawals from.
        DatasetsStoreUnavailable: The withdrawals could not be read.
    """
    if deps.dataset_store is None:
        raise SharesUnavailable
    try:
        deadline = time.monotonic() + _WITHDRAWALS_WAIT_SECONDS
        with deps.dataset_store.transaction(deadline=deadline) as tx:
            return withdrawn_among(tx, references)
    except Exception as exc:
        sqlstate = extract_sqlstate(exc)
    raise DatasetsStoreUnavailable("reading the withdrawals failed", sqlstate=sqlstate)


def _given(cards: Sequence[ShareCard]) -> SlotCards:
    """The cards a create gives the slots of its share."""
    held = [
        HeldCard(
            slot=number,
            card=(card.component_id, card.revision),
            recorded=frame_references(card.frame.spec_id, card.frame.content_version)
            if card.frame is not None
            else frozenset(),
        )
        for number, card in enumerate(cards, 1)
    ]
    return SlotCards(held=held)


def _require_unwithdrawn(
    payload: object, *, kind: ShareKind, cards: Sequence[ShareCard], deps: SharesDeps
) -> None:
    """Refuse a payload that shows withdrawn data (`withdrawn_cards.require_unwithdrawn`), for a
    share with `cards` in its slots.

    Raises:
        ShareDataWithdrawn: The payload shows withdrawn data.
        SharesUnavailable, DatasetsStoreUnavailable: As `_withdrawn`.
        PresentationStoreUnavailable: The versions its components drew could not be read.
    """
    try:
        require_unwithdrawn(
            payload,
            kind=kind,
            slots=lambda: _given(cards),
            drawn=deps.share_store.card_versions,
            withdrawn=partial(_withdrawn, deps=deps),
            removed=deps.share_store.removed_components,
            # A slot of a share not made yet has shown its card's own frame alone.
            served=lambda slots: {},
        )
    except PayloadWithdrawn as exc:
        raise ShareDataWithdrawn(exc.cards, elsewhere=exc.elsewhere) from None


def _shown(share: ShareRecord, *, deps: SharesDeps) -> ShareRecord:
    """`share` with its payload and title as a reader may see them now (`withdrawn_cards.withhold`).

    Raises:
        FrameUnavailable: The payload names a withdrawn version outside its cards (`revoked`).
        SharesUnavailable, DatasetsStoreUnavailable: As `_withdrawn`.
    """
    try:
        payload, title = withhold(
            share.payload,
            kind=share.kind,
            title=share.title,
            slots=partial(deps.share_store.slot_cards, share_id=share.id),
            drawn=deps.share_store.card_versions,
            withdrawn=partial(_withdrawn, deps=deps),
            removed=deps.share_store.removed_components,
            served=partial(deps.share_store.slot_versions, share_id=share.id),
        )
    except ShareWithheld:
        raise FrameUnavailable(
            reason="revoked", detail=f"the data share {share.id!r} shows was withdrawn"
        ) from None
    return replace(share, payload=payload, title=title)


def _answer_keeps(share: ShareRecord) -> list[str]:
    """The versions a snapshot of a v2 answer keeps, every part's `version`."""
    parts = _answer_parts(share) or []
    versions = (part.get("version") for part in parts)
    return list(dict.fromkeys(v for v in versions if isinstance(v, str)))


def _answer_share(
    answer: SearchAnswerBody,
    read: AnswerRead,
    *,
    live: bool,
    caller: Caller,
    deps: SharesDeps,
    create: Callable[[str | None, object], ShareRecord],
) -> ShareRecord:
    """Keep the version every part of `answer` names for a snapshot, and store the share through
    `create`, given the share id the door minted or `None` and the payload, by the rules of the
    module docstring. `read` is `search_parts.read_answer`'s.

    A minted id another share took (`ShareIdTaken`) releases the keeps and pins every version
    again under the next id, so that retry can spend pin budget twice for one version.

    Raises:
        SharePayloadTooLarge: The payload is over the bound, and nothing is kept or stored.
        FrameUnavailable: A snapshot cannot keep a version.
        GeneratedIdCollision: Every id minted for a snapshot was taken.
    """
    payload = answer_payload(answer, read, live=live)
    if refusal := payload_refusal(payload):
        raise SharePayloadTooLarge(refusal)
    if live:
        return create(None, payload)
    pins = deps.slot_pins
    if pins is None or not v2_serving.keeping_enabled():
        raise FrameUnavailable(
            reason="unknown",
            detail="this deployment keeps no v2 version, so it stores no snapshot of a v2 answer",
        )
    versions = list(dict.fromkeys(read.versions.values()))
    for _ in range(MINT_ATTEMPTS):
        share_id = deps.share_store.mint_share_id()
        holder = answer_holder(share_id)
        # Every version whose keep started, the one whose pin raised included.
        kept: list[str] = []
        try:
            for version in versions:
                kept.append(version.version_id)
                pins.pin(
                    frame_ref=FrameRef(
                        spec_id=version.dataset_id, content_version=version.version_id
                    ),
                    component_id=holder.id,
                    caller=caller,
                    holder=holder,
                )
            return create(share_id, payload)
        except ShareIdTaken:
            _release_answer_keeps(kept, share_id, deps=deps)
            continue
        except BaseException:
            _release_answer_keeps(kept, share_id, deps=deps)
            raise
    raise GeneratedIdCollision(subject_kind="share")


async def _run[R: Response](deps: SharesDeps, job: Callable[[], R], /) -> R:
    # A live slot's newest frame offers the refill queue of any file whose move facts are
    # unread, which runs before the response.
    async with joining_creates(PhaseTimings()):
        with frame_reads_bounded_by(timeout_seconds=PRESENTATION_COMPONENTS_TIMEOUT_SECONDS):
            return await asyncio.wait_for(
                deps.executor.run(
                    job, refuse=SharesUnavailable, wait_seconds=SHARES_ADMISSION_WAIT_SECONDS
                ),
                timeout=PRESENTATION_COMPONENTS_TIMEOUT_SECONDS,
            )


def _created(share: ShareRecord, *, token: str, deps: SharesDeps) -> Response:
    document = {**locations(share, site=deps.site.public_site_url), "write_token": token}
    return JSONResponse(document, status_code=201, headers={"Cache-Control": "no-store"})


def _replay_create(
    *, token: str, token_sha256: bytes, request_sha256: bytes, deps: SharesDeps
) -> Response | None:
    """The first share a client's token made, answered as its create was, or `None` when no
    share has the token.

    Raises:
        CreateRequestInvalid: The token's share was made from another request, or from none.
        ShareNotFound: The token's share was taken down.
    """
    prior = deps.share_store.prior_create(write_token_sha256=token_sha256)
    if prior is None:
        return None
    if prior.create_request_sha256 != request_sha256:
        raise CreateRequestInvalid(
            pointer="/write_token",
            detail="write_token already names a share created from a different request; "
            "mint a new write_token for each create",
        )
    share = deps.share_store.read_share(share_id=prior.share_id)
    return _created(share, token=token, deps=deps)


async def create_share(
    body: Annotated[CreateShareBody, Body(openapi_examples=CREATE_SHARE_BODY)],
    request: Request,
    deps: SharesDepsDep,
) -> Response:
    return await _create_share(body, None, request=request, deps=deps)


async def create_answer_share(
    body: Annotated[CreateAnswerShareBody, Body(openapi_examples=CREATE_SHARE_BODY)],
    request: Request,
    deps: SharesDepsDep,
) -> Response:
    return await _create_share(body, body.answer, request=request, deps=deps)


async def _create_share(
    body: CreateShareBody,
    answer: SearchAnswerBody | None,
    *,
    request: Request,
    deps: SharesDeps,
) -> Response:
    """Create the share `body` names, of the v2 answer `answer` when one is given."""
    caller = resolve_caller(request, deps.caller)

    def job() -> Response:
        if refusal := payload_refusal(body.payload):
            raise SharePayloadTooLarge(refusal)
        if body.write_token is not None:
            token = require_client_write_token(body.write_token, prefix=SHARE_WRITE_TOKEN_PREFIX)
            request_sha256: bytes | None = body.request_digest()
        else:
            token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
            request_sha256 = None
        token_sha256 = write_token_digest(token)
        if request_sha256 is not None and (
            replayed := _replay_create(
                token=token, token_sha256=token_sha256, request_sha256=request_sha256, deps=deps
            )
        ):
            return replayed
        if refusal := body.card_count_refusal():
            raise RequestValidationError(
                [{"type": "value_error", "loc": ("body", "cards"), "msg": refusal, "input": None}]
            )
        cards, renderings = _read_cards(body.cards, shown=frozenset(), deps=deps)
        if body.latest:
            _require_live_data_cards(cards)
        _require_unwithdrawn(body.payload, kind=body.share_kind, cards=cards, deps=deps)

        def create(share_id: str | None, payload: object, title: str | None) -> ShareRecord:
            return deps.share_store.create_share(
                kind=body.share_kind,
                mode="live" if body.latest else "snapshot",
                title=title,
                write_token_sha256=token_sha256,
                cards=cards,
                renderings=renderings,
                payload=payload,
                create_request_sha256=request_sha256,
                share_id=share_id,
            )

        read: AnswerRead | None = None
        if answer is not None:
            if deps.dataset_store is None:
                raise SharesUnavailable
            read = read_answer(deps.dataset_store, answer, live=body.latest)
        try:
            with spending(deps.allowances, caller, AllowanceKind.share, deps.now()):
                if answer is not None and read is not None:
                    title = body.title if body.title is not None else answer.query
                    share = _answer_share(
                        answer,
                        read,
                        live=body.latest,
                        caller=caller,
                        deps=deps,
                        create=lambda share_id, payload: create(share_id, payload, title),
                    )
                else:
                    share = _created_share(
                        cards,
                        live=body.latest,
                        caller=caller,
                        deps=deps,
                        create=lambda share_id: create(share_id, body.payload, body.title),
                    )
        except ShareWriteTokenInUse:
            # A create with the same token committed first, so this one replays it. A collision of
            # a server-minted token, 128 random bits, means the minter is broken. The unit went
            # back, since the first create used its allocation.
            if request_sha256 is None:
                raise GeneratedIdCollision(subject_kind="share write token") from None
            replayed = _replay_create(
                token=token, token_sha256=token_sha256, request_sha256=request_sha256, deps=deps
            )
            if replayed is None:
                raise EditConflict from None
            return replayed
        _settle_slots(share.id, len(share.slots), deps=deps)
        return _created(share, token=token, deps=deps)

    return await _run(deps, job)


async def replace_share(
    share_id: ShareIdPath,
    body: Annotated[ShareCardsBody, Body(openapi_examples=REPLACE_SHARE_BODY)],
    request: Request,
    deps: SharesDepsDep,
    write_token: WriteTokenHeader = None,
) -> Response:
    require_share_id(share_id)

    def job() -> Response:
        current = deps.share_store.read_share(share_id=share_id)
        authorise_share_write(current, presented=write_token)
        if current.mode == "snapshot":
            raise ShareNotReplaceable(share_id)
        caller = resolve_caller(request, deps.caller)
        kind = "canvas" if current.kind == "card" and len(body.cards) > 1 else current.kind
        if refusal := card_count_refusal(kind, len(body.cards)):
            raise RequestValidationError(
                [{"type": "value_error", "loc": ("body", "cards"), "msg": refusal, "input": None}]
            )
        shown = {
            (slot.card.component_id, slot.card.revision)
            for slot in current.slots
            if slot.card is not None
        }
        cards, renderings = _read_cards(body.cards, shown=shown, deps=deps)
        _require_live_data_cards(cards)
        kept = _pass_kept_slots(cards, deps=deps)
        _pin(
            (
                card
                for slot, card in enumerate(cards, start=1)
                if slot not in kept and (card.component_id, card.revision) not in shown
            ),
            caller=caller,
            deps=deps,
        )

        def replace(held: Mapping[int, FrameRef]) -> ShareRecord:
            now = deps.now()
            return deps.share_store.replace_share(
                share_id=share_id,
                revision=current.revision,
                cards=cards,
                renderings=renderings,
                held={
                    slot: SlotCheck(
                        frame=frame, freshness="stale", checked_at=now, next_check_at=now
                    )
                    for slot, frame in held.items()
                },
            )

        def write() -> ShareRecord:
            if not kept:
                return replace({})
            return _kept_write(share_id, kept, replace, current=current, caller=caller, deps=deps)

        slots = max(len(current.slots), len(cards))
        share = _settled_on_failure(share_id, slots, write, deps=deps) if kept else write()
        _settle_slots(share_id, max(len(current.slots), len(share.slots)), deps=deps)
        return JSONResponse(locations(share, site=deps.site.public_site_url))

    return await _run(deps, job)


def _settle_slots(share_id: str, slots: int, *, deps: SharesDeps) -> None:
    """Settle slots 1 to `slots` of share `share_id` (`slot_pass.settle_slot`) while the slot
    pass runs, and dispatch each pass job a settle inserts through `deps.dispatch_pass`. A failed
    settle is logged and leaves the slot to `reconcile-slot-holds`, and a failed dispatch is
    logged and leaves the job to the `recover` task."""
    if deps.slot_pass is None or not live_slot_pass_enabled():
        return
    for slot in range(1, slots + 1):
        try:
            job = settle_slot(share_id, slot, deps.slot_pass)
        except Exception:
            logger.warning(
                "Share digest %s slot %s: settling its holds failed; "
                "reconcile-slot-holds settles it",
                key_digest("share", share_id),
                slot,
                exc_info=True,
            )
            continue
        if job is None or deps.dispatch_pass is None:
            continue
        try:
            deps.dispatch_pass(job)
        except Exception:
            logger.warning(
                "Share digest %s slot %s: dispatching pass job %r failed; "
                "the recover task dispatches it",
                key_digest("share", share_id),
                slot,
                job.id,
                exc_info=True,
            )


def _holds_token(share_id: str, *, presented: str | None, deps: SharesDeps) -> bool:
    """Whether `presented` is the write token of the share `share_id`, taken down or not."""
    if presented is None:
        return False
    held = deps.share_store.prior_create(write_token_sha256=write_token_digest(presented))
    return held is not None and held.share_id == share_id


async def delete_share(
    share_id: ShareIdPath, deps: SharesDepsDep, write_token: WriteTokenHeader = None
) -> Response:
    require_share_id(share_id)

    def job() -> Response:
        try:
            current = deps.share_store.read_share(share_id=share_id)
        except ShareNotFound:
            if not _holds_token(share_id, presented=write_token, deps=deps):
                raise
            return Response(status_code=204)
        authorise_share_write(current, presented=write_token)
        # A concurrent delete by the holder took it down first, so this delete succeeded too.
        with contextlib.suppress(ShareNotFound):
            deps.share_store.delete_share(share_id=share_id)
        _settle_slots(share_id, len(current.slots), deps=deps)
        _release_answer_keeps(_answer_keeps(current), share_id, deps=deps)
        return Response(status_code=204)

    return await _run(deps, job)


async def read_share(share_id: ShareIdPath, deps: SharesDepsDep) -> Response:
    require_share_id(share_id)

    def job() -> Response:
        share = _shown(deps.share_store.read_share(share_id=share_id), deps=deps)
        return JSONResponse(read_document(share, site=deps.site.public_site_url))

    return await _run(deps, job)


async def post_share_snapshot(
    share_id: ShareIdPath,
    request: Request,
    deps: SharesDepsDep,
    write_token: WriteTokenHeader = None,
) -> Response:
    require_share_id(share_id)

    def job() -> Response:
        current = deps.share_store.read_share(share_id=share_id)
        authorise_share_write(current, presented=write_token)
        if deps.answer_shares and current.mode == "live" and _answer_parts(current) is not None:
            raise ShareNotConvertible(share_id)
        if current.mode == "live":
            caller = resolve_caller(request, deps.caller)
            frames: dict[int, FrameRef] = {}
            pins: dict[tuple[str, FrameRef], None] = {}
            for slot in current.slots:
                if slot.card is None or slot.card.frame is None:
                    continue
                frame = serving_frame(share=current, slot=slot.slot, card=slot.card, deps=deps)
                frames[slot.slot] = frame
                pins[(slot.card.component_id, frame)] = None
            for component_id, frame in pins:
                deps.frame_store.pin(frame_ref=frame, component_id=component_id, caller=caller)
            current = deps.share_store.snapshot_share(
                share_id=share_id,
                revision=current.revision,
                frames=frames,
                renderings=renderings(current, revision_store=deps.slot_revisions),
            )
            _settle_slots(share_id, len(current.slots), deps=deps)
        return JSONResponse(locations(current, site=deps.site.public_site_url))

    return await _run(deps, job)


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

    return await _run(deps, job)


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
    require_share_id(share_id)
    position = history_position(before) if before is not None else None
    if before is not None and position is None:
        raise RequestValidationError(
            [
                {
                    "type": "value_error",
                    "loc": ("query", "before"),
                    "msg": "not a cursor a history page gave as next",
                    "input": before,
                }
            ]
        )

    def job() -> Response:
        page = deps.share_store.served_frames(share_id=share_id, limit=limit, before=position)
        return JSONResponse(
            history_document(share_id=share_id, page=page, deps=deps),
            headers={"Cache-Control": "no-store"},
        )

    return await _run(deps, job)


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

    return await _run(deps, job)


def _settled_state(
    share: ShareRecord, *, slot: int, card: ShareCard, deps: SharesDeps
) -> SlotState | None:
    """What slot `slot` of `share`, showing `card`, serves now, when a read need not check for
    newer data first: a note's card, a snapshot's frame, or a live slot's last check before it
    falls due, or the check of a slot the slot pass keeps (`slots.kept_slot_check`). `None` for
    a live slot whose check is due or has never run, so the read runs it
    (`slots.serve_on_slot_frame`)."""
    if card.frame is None:
        return SlotState(frame=None, freshness="current", checked_at=None)
    if share.mode == "snapshot":
        return SlotState(frame=card.frame, freshness="current", checked_at=None)
    kept = kept_slot_check(share=share, slot=slot, card=card, deps=deps)
    if kept is not None:
        return SlotState(frame=kept.frame, freshness=kept.freshness, checked_at=kept.checked_at)
    check = deps.share_store.slot_check(share_id=share.id, slot=slot, card=card)
    if check is None or check.next_check_at <= deps.now():
        return None
    return SlotState(frame=check.frame, freshness=check.freshness, checked_at=check.checked_at)


def _redrawn_under(
    card: ShareCard, frame: FrameRef | None, *, worded: bool, deps: SharesDeps
) -> list[str | None] | None:
    """The catalogue release a card drawn on `frame` instead of its original frame, is drawn
    under, and with `worded` the vocabulary revision its read is worded in. `None` on the card's
    frame, whose export and read are stored, and for a note."""
    if frame is None or frame == card.frame:
        return None
    vocabulary = (
        deps.vocabulary_source.current().revision
        if worded and deps.vocabulary_source is not None
        else None
    )
    return [deps.release_registry.pinned().catalog_version, vocabulary]


# The shape version of a slot reply's body. A change to what a body states for the same
# inputs bumps it, so an ETag minted for a body of the old shape answers 200 with the new one.
SLOT_BODY_VERSION = 6


def _slot_etag(
    share: ShareRecord,
    *,
    slot: int,
    card: ShareCard,
    state: SlotState,
    variant: str,
    drawn_with: object,
    untitled: bool,
) -> str:
    """A slot reply's strong ETag. It hashes what the body is drawn from, so a revalidation
    answers 304 without drawing the body: the body's shape version (`SLOT_BODY_VERSION`), the
    share, its mode and the slot, the card revision, the frame served and its freshness,
    `variant` (the route and format), `drawn_with`, whatever else the body states (a card
    read's retention, a newer frame's release and vocabulary), and whether the card is drawn
    `untitled`. Equal inputs draw equal bodies,
    so they include one ETag."""
    validator = {
        "body": SLOT_BODY_VERSION,
        "share": share.id,
        "mode": share.mode,
        "slot": slot,
        "card": [card.component_id, card.revision],
        "frame": (
            [state.frame.spec_id, state.frame.content_version] if state.frame is not None else None
        ),
        "freshness": state.freshness,
        "variant": variant,
        "drawn_with": drawn_with,
        **({"untitled": True} if untitled else {}),
    }
    encoded = json.dumps(validator, sort_keys=True, separators=(",", ":")).encode()
    return f'"{hashlib.sha256(encoded).hexdigest()[:32]}"'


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
    require_share_id(share_id)
    named = named_read(spec_id, content_version, component_id, revision)
    if bundle and format_ == "json":
        raise RequestValidationError(
            [
                {
                    "type": "value_error",
                    "loc": ("query", "bundle"),
                    "msg": "a bundle holds a csv, xlsx or parquet file; json rows have none",
                    "input": "true",
                }
            ]
        )
    variant = f"data:{format_}:bundle" if bundle else f"data:{format_}"

    def etag(share: ShareRecord, shown: ShownRevision, state: SlotState) -> str:
        drawn_with = _redrawn_under(shown.card, state.frame, worded=False, deps=deps)
        return _slot_etag(
            share,
            slot=slot,
            card=shown.card,
            state=state,
            variant=variant,
            drawn_with=drawn_with,
            untitled=shown.untitled_on(state.frame),
        )

    def job() -> Response:
        share = deps.share_store.read_share(share_id=share_id)
        card = shown_card(share, slot, deps=deps)
        shown = ShownRevision(card, deps)
        # A note's slot refuses `not_found` in `serve_slot`, with a frame named or not.
        resolved = (
            named_frame(
                share=share,
                slot=slot,
                card=card,
                frame=named.frame,
                named_card=named.card,
                deps=deps,
            )
            if named is not None and card.frame is not None
            else None
        )
        # A note's slot refuses, so only a data card's slot answers 304.
        if if_none_match is not None and card.frame is not None:
            state = (
                _settled_state(share, slot=slot, card=card, deps=deps)
                if resolved is None
                else named_state(resolved)
            )
            if (
                state is not None
                and matches(if_none_match, tag := etag(share, shown, state))
                and (resolved is not None or not withheld(state.frame, deps=deps))
            ):
                headers = slot_headers(state=state, etag=tag)
                return Response(status_code=304, headers=headers)
        data = serve_slot(
            share=share,
            slot=slot,
            shown=shown,
            format=format_,
            bundle=bundle,
            deps=deps,
            named=resolved,
        )
        tag = etag(share, shown, SlotState.of(data))
        return slot_response(data, etag=tag, if_none_match=if_none_match)

    return await _run(deps, job)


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
    require_share_id(share_id)
    named = named_read(spec_id, content_version, component_id, revision)

    def etag(share: ShareRecord, shown: ShownRevision, state: SlotState, retention: object) -> str:
        drawn_with = [retention, _redrawn_under(shown.card, state.frame, worded=True, deps=deps)]
        return _slot_etag(
            share,
            slot=slot,
            card=shown.card,
            state=state,
            variant="card",
            drawn_with=drawn_with,
            untitled=shown.untitled_on(state.frame),
        )

    def job() -> Response:
        share = deps.share_store.read_share(share_id=share_id)
        card = shown_card(share, slot, deps=deps)
        shown = ShownRevision(card, deps)
        resolved = (
            named_frame(
                share=share,
                slot=slot,
                card=card,
                frame=named.frame,
                named_card=named.card,
                deps=deps,
            )
            if named is not None
            else None
        )
        if if_none_match is not None and resolved is not None:
            state = named_state(resolved)
            if matches(if_none_match, tag := etag(share, shown, state, resolved.retention)):
                headers = slot_headers(state=state, etag=tag)
                return Response(status_code=304, headers=headers)
        elif if_none_match is not None:
            state = _settled_state(share, slot=slot, card=card, deps=deps)
            if state is not None:
                standing = (
                    frame_standing(state.frame, snapshot_reader=deps.snapshot_reader)
                    if state.frame is not None
                    else FrameStanding(retention=None)
                )
                # A frame that was taken down is refused or replaced below, whatever the client
                # has cached.
                if (
                    standing.taken_down is None
                    and matches(if_none_match, tag := etag(share, shown, state, standing.retention))
                    and not withheld(state.frame, deps=deps)
                ):
                    headers = slot_headers(state=state, etag=tag)
                    return Response(status_code=304, headers=headers)
        data = serve_slot_card(share=share, slot=slot, shown=shown, deps=deps, named=resolved)
        # The read states its frame's retention as it read it, so the ETag hashes that.
        retention = json.loads(data.body)["retention"] if resolved is None else resolved.retention
        tag = etag(share, shown, SlotState.of(data), retention)
        return slot_response(data, etag=tag, if_none_match=if_none_match)

    return await _run(deps, job)


def classify_shares_exception(exc: BaseException) -> ProblemSpec | None:
    """The share refusals, then the components door's for the card, store and frame failures
    the share routes share with it, a slot read's refusal of the card's stored intent
    (`StoredIntentRefused`) included."""
    if isinstance(exc, WriteTokenRequired):
        return refused(
            "write_token_required",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, WriteTokenInvalid):
        return refused(
            "write_token_invalid",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, ShareNotReplaceable):
        return refused(
            "share_not_replaceable",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, ShareNotConvertible):
        return refused(
            "share_not_convertible",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, VersionRequired):
        return refused(
            "version_required",
            detail=str(exc),
            pointer=f"/answer/parts/{exc.index}/version",
            retryable=False,
        )
    if isinstance(exc, ShareIdTaken):
        return refused(
            "share_id_taken",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, ShareImportNotPermitted):
        return refused(
            "share_import_not_permitted",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, VerifyNotPermitted):
        return refused(exc.code, detail=str(exc), retryable=False)
    if isinstance(exc, SlotDrawsNoFrame):
        return refused(
            "request_invalid",
            detail=str(exc),
            pointer=f"/slots/{exc.index}/frame",
            retryable=False,
        )
    if isinstance(exc, ShareNotFound | ShareSlotEmpty):
        return refused("not_found", detail=str(exc), retryable=False)
    if isinstance(exc, FrameNotServed):
        return refused("frame_not_served", detail=str(exc), retryable=False)
    if isinstance(exc, FrameExpired):
        return refused("frame_expired", detail=str(exc), retryable=False)
    if isinstance(exc, RetentionUnavailable):
        return refused("service_unavailable", detail=str(exc), retryable=True)
    if isinstance(exc, SlotCheckMoving):
        return refused("service_unavailable", detail=str(exc), retryable=True, headers=exc.headers)
    if isinstance(
        exc, PinBudgetExhausted | OpenPinBudgetExhausted | PinUnitHeld | CopyClaimUnsettled
    ):
        return refused(
            "service_unavailable",
            detail=exc.detail or str(exc),
            retryable=True,
            headers=exc.headers,
        )
    if isinstance(exc, ShareDataWithdrawn):
        return frame_unavailable_spec(exc)._replace(issues=exc.issues)
    if isinstance(exc, SharePayloadTooLarge):
        return refused(
            "payload_too_large",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, SharesUnavailable):
        return refused(
            "service_unavailable",
            detail=str(exc),
            retryable=True,
        )
    return classify_components_exception(exc) or classify_component_data_exception(exc)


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
    _budget = budget if budget is not None else ShutdownBudget()
    answer_shares = answer_shares_enabled()
    executor = build_class_executor(
        pool_size if pool_size is not None else PRESENTATION_COMPONENTS_MAX_CONCURRENCY,
        "shares",
        surface="presentation",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        opened_presentation_pool = False
        # The live frame store and the limit ledger each borrow the datasets pool once.
        dataset_borrows = 0
        owned_graph = None

        def _close_live_clients_built_here() -> None:
            if owned_graph is not None:
                owned_graph.close()
            for _ in range(dataset_borrows):
                close_dataset_pool()
            if opened_presentation_pool:
                close_presentation_pool()

        try:
            site = PublicSiteSettings.from_env()
            build_settings = (
                DatasetsBuildSettings.from_env() if allowances is None or caller is None else None
            )
            presentation_db: LiveDatasetStore | None = None
            if share_store is None or revision_store is None:
                presentation_db = LiveDatasetStore(connections=presentation_shared_pool())
                opened_presentation_pool = True
            effective_allowances = allowances
            effective_caller = caller
            if effective_caller is None:
                assert build_settings is not None
                effective_caller = build_settings.caller
            if effective_allowances is None:
                assert build_settings is not None
                effective_allowances = LiveAllowanceLedger(
                    store=LiveDatasetStore(connections=dataset_shared_pool()),
                    limits=allowance_limits(build_settings),
                )
                dataset_borrows += 1
            effective_frame_store = frame_store
            import_frame_store = frame_store
            effective_snapshot_reader = snapshot_reader
            effective_share_store = (
                share_store
                if share_store is not None
                else LiveShareStore(store=cast(LiveDatasetStore, presentation_db))
            )
            effective_slot_pass: SlotDeps | None = None
            slot_pins: SlotPins | None = None
            effective_dataset_store = dataset_store
            if effective_frame_store is None:
                live = build_live_frame_store(
                    settings=PresentationSettings.from_env(), allowances=effective_allowances
                )
                dataset_borrows += 1
                owned_graph = live.graph
                effective_frame_store = live.frame_store
                import_frame_store = live.unmetered_frame_store
                effective_snapshot_reader = live.snapshot_reader
                if live.keeping is not None:
                    effective_slot_pass = SlotDeps.over(live.keeping, effective_share_store)
                    slot_pins = live.frame_store
                    if effective_dataset_store is None:
                        effective_dataset_store = live.keeping.store
                if effective_dataset_store is None:
                    effective_dataset_store = LiveDatasetStore(connections=dataset_shared_pool())
                    dataset_borrows += 1
            card_revisions = revision_store
            if card_revisions is None:
                withdrawals = effective_dataset_store
                if withdrawals is None:
                    withdrawals = LiveDatasetStore(connections=dataset_shared_pool())
                    dataset_borrows += 1
                card_revisions = LivePresentationStore(
                    store=cast(LiveDatasetStore, presentation_db),
                    check=refusing_withdrawn(withdrawals),
                )
            # Another store than the live one answers for the frames of its own revisions.
            share_revisions = slot_revisions = card_revisions
            effective_check = check_frame
            if isinstance(card_revisions, LivePresentationStore):
                share_revisions = card_revisions.for_shares()
                slot_revisions = card_revisions.for_slots()
                if effective_check is None and not isinstance(card_revisions.check, SeesWithdrawn):
                    effective_check = card_revisions.check
            if effective_check is None:
                raise TypeError("a revision_store with no withdrawal check needs a check_frame")
            deps = SharesDeps(
                share_store=effective_share_store,
                revision_store=card_revisions,
                share_revisions=share_revisions,
                slot_revisions=slot_revisions,
                check_frame=effective_check,
                frame_store=effective_frame_store,
                release_registry=(
                    release_registry if release_registry is not None else BakedReleaseRegistry()
                ),
                allowances=effective_allowances,
                caller=effective_caller,
                site=site,
                executor=executor,
                import_frame_store=cast(FrameStore, import_frame_store),
                snapshot_reader=effective_snapshot_reader,
                newest=newest,
                vocabulary_source=(
                    vocabulary_source if vocabulary_source is not None else LiveVocabularySource()
                ),
                slot_pass=effective_slot_pass,
                dispatch_pass=dispatch_pass,
                slot_pins=slot_pins,
                dataset_store=effective_dataset_store,
                answer_shares=answer_shares,
            )
            if now is not None:
                deps.now = now
        except BaseException:
            _close_live_clients_built_here()
            raise

        SHARES_DEPS_SLOT.set(app, deps)
        try:
            yield
        finally:
            SHARES_DEPS_SLOT.clear(app)
            executor.executor.shutdown(wait=False, cancel_futures=True)
            await asyncio.to_thread(executor.drain, _budget)
            _close_live_clients_built_here()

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
