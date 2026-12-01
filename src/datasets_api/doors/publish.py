"""The publish door stores derived `ops_`/`ocv_` frames from analysis-mcp so
`LiveFrameStore` can serve them through the existing version and artifact path.

The request sends grammar-independent JSON in `role_keys` and `rows`. `apis`
and `ai` pin different `spec-kit` revisions, so this door builds the frame
with `Frame.build` and stores it twice: as the version's canonical frame
(`render_and_store_canonical_frame`), which cards, replay and every later
rendering read, and as its bare frame-layout Parquet file
(`render_and_store_frame_file`), the flat file with a text `unit` a dataset
version serves for `?format=parquet&bundle=false&layout=frame`. A format 2
ref's `artifact.digest` names that file.

The `datasets.publish` registry maps `publish_conflict` (409),
`snapshot_revoked` (410), `publish_not_permitted` (403), `request_invalid`
(400), `over_ceiling` (422), `service_unavailable` (503), and
`internal_error` (500). Byte and lineage conflicts share `publish_conflict`
but have distinct `constraint_id` values.

The version stores `input_content_versions` as the derivation trace
(`dataset_store.snapshot.FrameLineage`). Derived frames use their own
reference as the sole provenance input. Beside it the version stores the
continuations of its series, derived before the write from the stored facts
of the versions its `retrieve` steps name, or without steps the versions its
`input_content_versions` name (`lineage_continuations.derived_continuations`),
so a series its roots' estimates continue is one series from the first read.
A failed read of those versions fails the publish as a store outage. A
repeat publish that fills the steps of a version published without them
replaces its stored continuations with those its retrieved versions give, in
the write that fills the steps, and its record's series facts with those
counted under them; any other repeat publish leaves them as they are.

A repeat publish succeeds with `created=False` only when the stored frame and
`input_content_versions` both match. Frames match by `frame_sha256`, the hash of
the frame's canonical frame1 bytes, which the version records with its first
publish (`StoredVersion.frame_sha256`), so the same rows match whatever PyArrow
version encoded either Parquet file, and the comparison reads no stored object.
A pair recorded without the hash is compared by the hash of its stored frame, read while the
published frame is held, or else by the digest of its frame1 document, the same hash. A pair
holding neither refuses as a different frame. Through the door the read adds what it holds to
the publish's reservation before it allocates it (`render.stored_frame_read_bytes`): a frame1
document's decode before its object is requested, and a canonical frame's object, then its
rows once its Parquet footer gives them. It never waits for those bytes: when they are not free
it refuses retryable `service_unavailable` (503), and when the two frames together pass the
caller's class cap it refuses `over_ceiling` (`bytes`).
A matching repeat links this call's canonical frame and frame file to the pair where the one
linked there has no servable location (`LiveVersionRecordWriter.record_artifact`), so republishing
a frame past working-tier retention makes it servable again, and a pair published before it stored
a frame file gains one. The response gives the digest of the frame file the pair links after that
call, which is another encoding's while the earlier file stays servable.
A different frame or lineage, or a pair recording no lineage, raises a
non-retryable `publish_conflict` (409). A lineage conflict matters because `ocv_`
identifies a computation recipe. Reporting success would discard the second
call's lineage. The op-spec identity is the row's `subject_id`, which the lookup
has already matched, so lineage is `input_content_versions` alone.
`publish_frame` checks existing records before writing and rereads after writing
to detect a concurrent winner and compare its frame and lineage.

A divergent digest under `ocv_` means the same recipe may have produced
different bytes. The door logs this reproducibility failure at error level,
while returning the client-facing 409 `publish_conflict`.

Revocation is read through `snapshot_reader` before digest comparison and
after recording. The first check makes `snapshot_revoked` (410) outrank byte or
lineage conflicts. The second runs even when this call inserted the version,
catching a concurrent publish followed by revocation. The foreign key requires
an existing version row. The first check runs for recorded pairs only.
`SnapshotRevoked` is non-retryable. Revocation rows are permanent.

Publishing requires the `publish` grant (`datasets_api.principals`), which
`DATASETS_FIRST_PARTY_PRINCIPAL` holds. No other secret holds it, and none of the
pin or live-refresh secrets opens this route.

A publish of more than 250,000 rows (`PUBLISH_MAX_ROWS`) refuses `over_ceiling` (422) once its
body has validated, and the door builds none of its rows past the ceiling. Coverage cannot estimate derived-frame size
because analysis-mcp computes the rows.
Frame grammar rejects empty strings and lone surrogates.
A frame in which a unit ref spells the key text of a converted or composed unit
(`materialise.unit_cells.shared_unit_key`) is refused `request_invalid` at `/rows`
and not stored, since Presentation refuses to open one.

`steps` are the frame's step records (`publish_models`), which the door checks for shape,
structure and the kit's bounds (`MAX_STEPS`, `MAX_STEPS_BYTES`) and refuses as `request_invalid`
(400) with a pointer into `steps` before anything is written. They go to the version's
description record (`datasets.description_record`), which the version row's transaction writes
once. A republish of a pair whose record holds `steps: null` fills them once. A republish whose
steps state other facts than the recorded ones (inputs, operations, policies, parameters, units
or counts, leaving labels aside) refuses as a lineage divergence, `publish_conflict` (409) with
pointer `/steps`, and a republish without steps changes nothing.
Other layers set row, column, and string-length limits. Accepted frames are
permanent and eligible for pinned-tier retention.

`_admit_publish_content_encoding` and `_admit_publish_body_size` run as
middleware before the door reads the body. The first refuses any
`Content-Encoding` other than `identity` (or none) and `gzip`. The second
refuses missing or unparseable lengths, before parsing chunked bodies, and
lengths past `publish_decoded_cap`: `MAX_PUBLISH_BODY_BYTES`, or fewer where the request's
caller class's ledger cap cannot hold the charge of that many (`publish_charge`). At the
defaults `MAX_PUBLISH_BODY_BYTES` binds for every class. A class whose cap cannot hold the
charge of an empty body, 128 MiB, refuses every publish the same way, whatever its length.
A length past the cap refuses `over_ceiling` (422, `ceiling_kind`
`publish_body_decoded_bytes`), an identity or a gzip body alike, since a gzip
body longer than the cap decodes to more than it. The legitimate client holds
its body in memory and can send `Content-Length`.

The route class from `_publish_route_class` serves the route with the door's own
handler, so FastAPI neither reads nor parses the body, and admits each request in
this order. On the event loop: principal, work seat, body read. The `publish`
grant check reads the principal from the headers, so an unauthorized caller gets
`publish_not_permitted` (403) without holding a seat or having its body read,
whatever the body holds. The seat is one of the work executor's for the request's
caller class (`door_executor.ClassSeats`), taken without waiting: when none is free
the door refuses with `service_unavailable` (503). The seat bounds the bodies held
in memory with nothing reserved. The door reads the body from the request's stream
into its own buffer, refuses a stream that runs past its `Content-Length` with
`request_invalid` (400), and answers a body still arriving `_PUBLISH_READ_SECONDS`
(30) after the seat was taken with retryable `service_unavailable` (503). A client
disconnect during the read returns the 400 FastAPI gives one. Every outcome from the seat on,
each of these refusals included, logs the door's `datasets.timings` line.

The rest is one job on the seat's thread (`_publish_job`). It measures a gzip body
by inflating it in steps of at most `_INFLATE_STEP_BYTES`, keeping nothing, and
refuses `over_ceiling` once the decoded size passes `publish_decoded_cap`, so a gzip
bomb inflates one step past the cap at most. It then reserves `publish_charge` of the
measured size on the byte ledger for the request's caller class
(`admission.bounded_materialise_slot`), and no more, waiting up to
`DATASETS_MATERIALISE_WAIT_SECONDS` and refusing `service_unavailable` (503) after
it, and inside the reservation inflates the body again keeping at most the measured
size, then decodes, validates and builds it a slice of rows at a time
(`publish_body.decode_publish_body`), so its peak grows with its bytes whatever its rows hold.
The members other than rows are decoded whole, and together may span at most
`publish_body.MEMBERS_MAX_CHARS` characters of JSON: a body past it refuses `over_ceiling`
(`publish_body_decoded_bytes`) before the member that passes it is decoded. A row may span at
most `publish_body.ROW_MAX_CHARS` characters, the widest row the schema admits, and a row not
shaped as the schema allows at most `publish_body.OFF_SHAPE_ROW_MAX_CHARS`: a row past its bound
refuses the same way before it is decoded.
The ledger sees only measured bytes, the reservation's grant labels the request's timings line,
and the wait counts as `permit_wait_ms`. A body whose decoding or validation fails answers what
FastAPI's own body handling answers (`_BodyReader`). The decode runs on the seat's thread, and
each member's scan and each slice's validation and build holds the GIL for its call, so other
requests can wait for one such call. Corrupt or truncated gzip data, or bytes after the gzip
member, refuse with `PublishBodyEncodingInvalid`, `request_invalid`
(400). The executor future releases the seat when the job ends, so a cancelled
request leaves the job its seat and its bytes until it returns.

A publish may carry the frame's `recipe`. `publish_frame` hands it to the
recipe store once the version row is verified, on a first publish and on a
republish alike, and never stores it on the version. A republish may
therefore add a recipe to a frame published without one, and a republish
without a recipe leaves the stored one in place. The store keeps a pair's
first recipe: a later one with a different `normal_form_hash` or `replay_key`,
or a `replay_key` another frame holds, refuses with `publish_conflict` (409)
under its own `constraint_id` (`datasets_api.recipe_store`). The frame is
recorded by then, so the caller may republish without the recipe. A
`publish_frame` call given no recipe store refuses a publish carrying a recipe
with `internal_error` (500) before it writes anything. The store keeps every
recipe it can in the canonical form, schema version 2: one sent at version 1
is brought to it as `maintenance normalise-recipes` brings a stored row
(`RecipeStore.normalised`), and one that rewrite cannot bring there is stored
as sent, at version 1, and logged. A recipe stating `schema_version` 2 outside
the canonical form, or under hashes it does not give, refuses `request_invalid`
(400) before the publish writes anything. The response's `recipe` holds the
`normal_form_hash` and `replay_key` the stored recipe holds, which for one sent
at version 1 are those of its canonical form.
"""

from __future__ import annotations

import asyncio
import contextlib
import email.message
import functools
import json
import logging
import re
import traceback
import zlib
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

from dfo_frame_grammar import (
    UNIT_COLUMN,
    Frame,
    FrameError,
    frame_sha256,
    unit_cell_to_json,
    unit_cells,
    unit_codes,
)
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi._compat import ModelField, get_missing_field_error
from fastapi.datastructures import DefaultPlaceholder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from starlette.requests import ClientDisconnect

from artifact_store import (
    ArtifactInventoryError,
    ArtifactRecordConflictError,
    ArtifactStore,
    ArtifactWriteError,
    Tier,
)
from dataset_store.snapshot import (
    FrameLineage,
    SnapshotReader,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
)
from datasets_api.admission import bounded_materialise_slot, reserve_beside_held
from datasets_api.backpressure import Backpressure
from datasets_api.config import DatasetsBuildSettings
from datasets_api.deps import Deps, DepsCell
from datasets_api.description_record import computed_inputs
from datasets_api.doors.mint_errors import MintBackpressure
from datasets_api.ledger import ByteLedger, CallerClass, caller_class
from datasets_api.lineage_continuations import derived_continuations, lineage_inputs
from datasets_api.lineage_incomplete import derived_incomplete_after
from datasets_api.principals import Grant, Principal, Principals, PublishNotPermitted
from datasets_api.publish_body import (
    MEMBERS_MAX_CHARS,
    DecodedPublish,
    PublishMembersTooLong,
    PublishRowTooLong,
    decode_publish_body,
)
from datasets_api.publish_models import (
    MAX_ECHO_CHARS,
    MAX_RECIPE_BYTES,
    MAX_STEPS_BYTES,
    PublishedFrameCoordinates,
    PublishedRecipeHashes,
    PublishFrameRequest,
    PublishFrameResponse,
    Recipe,
)
from datasets_api.recipe_store import (
    FormFault,
    RecipeDiverges,
    RecipeFormRefused,
    RecipeRecord,
    RecipeStore,
    RecipeWritten,
    ReplayKeyHeld,
)
from datasets_api.refusals import classify_datasets_refusal
from datasets_api.render import (
    linked_stored_frame,
    render_and_store_canonical_frame,
    render_and_store_frame_file,
    stored_frame_sha256,
)
from datasets_api.store_errors import DatasetsStoreUnavailable
from datasets_api.timings import door_call, phase, run_with_timings
from datasets_api.version_descriptions import publish_describer
from datasets_api.versions import DescriptionDiverges, VersionRecord, VersionRecordWriter
from description.steps import Step
from dfo_platform import ProblemSpec
from dfo_platform.config import PublicSiteSettings
from dfo_platform.doors import DoorContribution, route_registry_endpoints
from dfo_platform.problem import Refusal
from dfo_platform.trace import get_trace_id
from dfo_platform.validation import BodyParams, validation_problem
from materialise import EnrichmentLookup
from materialise.errors import OverCeilingError
from materialise.frame_build import build_frame
from materialise.unit_cells import shared_unit_key

logger = logging.getLogger(__name__)


# The publish door reads its body itself, so it needs what FastAPI keeps behind
# `fastapi._compat`: the route's body field, its validation and its missing-body error. These
# three functions are the module's only use of them, and `tests/datasets_api/
# test_publish_content_encoding.py` runs them against the installed FastAPI.
def _body_field_binding(field: ModelField) -> BodyParams:
    """The model a validation refusal's pointer walks for the route's one unembedded body
    parameter `field`, as `dfo_platform.app` binds it."""
    return BodyParams(
        by_name={field.alias: field.field_info}, fallback=field.field_info, embedded=False
    )


def _validate_body_field(field: ModelField, body: Any) -> tuple[Any, list[Any]]:
    """`body` validated against `field` at the location `body`: the value and the errors."""
    value, errors = field.validate(body, {}, loc=("body",))
    return value, list(errors) if errors else []


def _missing_body_error() -> Any:
    """The error FastAPI raises for a required body that was not sent."""
    return get_missing_field_error(loc=("body",))


# Fixed row ceiling for publish admission. Coverage cannot estimate the rows analysis-mcp
# computes, and the door builds the whole frame in memory before storing it.
PUBLISH_MAX_ROWS = 250_000

# The row ceiling's bound on the decoded bytes of one publish body. The door's memory grows with
# these bytes, so the bound comes from measured rows rather than from schema limits, which allow
# rows over 40 KiB. The 250,000-row benchmark body, with two role keys and synthetic keys, is
# 54,470,651 bytes of JSON, 218 bytes a row. Real DCIDs and StatVar names are longer, and 512
# bytes a row is about 2.3 times the measured row. The 1,000,000 bytes cover metadata and JSON
# punctuation, and are the recipe's own allowance (`MAX_RECIPE_BYTES`). Step records add
# `MAX_STEPS_BYTES` (65,536) of their own. At 250,000 rows the bound is 129,065,536 bytes, about
# 123 MiB. It is the door's ceiling for every class at the defaults (`publish_decoded_cap`). Cloud
# Run carries at most 32 MiB in an HTTP/1 request, so a body near it arrives gzipped.
_ADMISSION_ROW_BYTES = 512
MAX_PUBLISH_BODY_BYTES = (
    PUBLISH_MAX_ROWS * _ADMISSION_ROW_BYTES + MAX_RECIPE_BYTES + MAX_STEPS_BYTES
)

# Most decoded bytes one `decompress` call returns, so inflating a gzip body
# allocates at most this much past `publish_decoded_cap` before refusing.
_INFLATE_STEP_BYTES = 1 << 20

# Most compressed bytes the decompressor is handed at once, so the unread tail it copies between
# steps is at most this long.
_INFLATE_FEED_BYTES = 1 << 16

# What a publish reserves on the byte ledger: `_PUBLISH_BASE_BYTES` and
# `_PUBLISH_BYTES_PER_BODY_BYTE` times its decoded body (`publish_charge`). Measured through this
# door in a fresh process on Linux with the image's allocator settings, the larger of a publish
# whose rows each start a series and one of the same bytes in series of 50 periods peaked above
# the idle process at 26.9 MiB at 10,000 rows of 70 bytes, 88.0 MiB at 100,000 rows of 72 bytes,
# 194.9 MiB at 250,000 rows of 73 bytes, 184.7 MiB at 250,000 rows of 132 bytes, and 721.5 MiB
# at 240,000 rows of 532 bytes (121.8 MiB). Bodies past 30 MiB peak at 5.5 to 6.0 times their
# size, and smaller ones at up to 90.6 MiB beyond six times it. The base covers both. At the
# defaults `MAX_PUBLISH_BODY_BYTES` is charged 866.5 MiB, within the 960 MiB outside cap.
# Those bodies were ASCII. The decoded text takes one, two or four bytes a character, as its
# widest character needs (`_TextBytes`), and the decode of a 31,777,976-byte body peaked on macOS
# at 5.86 times its size as ASCII, 6.83 times with one euro sign and 8.65 times with one
# character past the Basic Multilingual Plane, so each byte the text takes past one a character
# is charged again (`publish_charge`'s `text_bytes_per_byte`).
_PUBLISH_BASE_BYTES = 128 * 2**20
_PUBLISH_BYTES_PER_BODY_BYTE = 6

# Longest a publish body may take to arrive once the door holds a work seat for it, so a slow
# sender holds a seat no longer than this.
_PUBLISH_READ_SECONDS = 30.0

_PUBLISH_CONTENT_ENCODINGS = frozenset({"identity", "gzip"})


class PublishFrameInvalid(Refusal):
    """Frame grammar rejected `role_keys` or `rows`, or the built frame is one no reader can
    open. Maps to non-retryable `request_invalid` (400), like schema validation failures.
    """

    code = "request_invalid"

    def __init__(self, *, category: str, message: str, pointer: str | None = None) -> None:
        self.category = category
        self.pointer = pointer
        super().__init__(message)


class PublishBodyEncodingInvalid(Refusal):
    """The body's `Content-Encoding` is neither `identity` nor `gzip`, its
    gzip data is corrupt, truncated, or followed by trailing bytes, or its stream
    runs past its `Content-Length`. Maps to non-retryable `request_invalid` (400)
    before JSON decoding.
    """

    code = "request_invalid"


class PublishContentLengthRequired(Refusal):
    """`Content-Length` is absent or unparseable, so middleware refuses to
    read an unbounded body. It maps to non-retryable `request_invalid` (400).

    Middleware classifies the exception directly. A live raise triggers
    `ServerErrorMiddleware`'s re-raise.
    """

    code = "request_invalid"

    def __init__(self, *, content_length_header: str | None) -> None:
        self.content_length_header = content_length_header
        super().__init__(
            "this door requires a Content-Length header naming the request body's size in "
            "bytes before it will read that body; "
            + (
                "none was sent"
                if content_length_header is None
                else f"the value sent ({content_length_header!r}) is not a count of bytes in digits"
            )
            + ". This door's only legitimate client posts a JSON body it already holds in "
            "memory, so send Content-Length rather than a chunked/unsized transfer"
        )


class PublishBytesDiverge(Refusal):
    """This pair already holds different frame bytes. Maps to non-retryable
    `publish_conflict` (409). The caller must use the recorded bytes or a new id.
    """

    code = "publish_conflict"
    constraint_id = "publish_requires_matching_frame1_bytes"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} already holds a "
            "stored frame whose content differs from this publish call's frame; refusing "
            "to report success for a digest that was not actually recorded under this "
            "pair. This most likely means the analysis engine that minted this "
            "content_version did not reproduce the same frame on a second run -- publish "
            "the frame already held under this id, or mint a new content_version for the "
            "corrected recipe; retrying with this same frame will refuse identically"
        )


class PublishLineageDiverge(Refusal):
    """This pair holds identical frame bytes but a different
    `input_content_versions` trace, or step records whose facts differ from the posted
    `steps` (`steps_message`, with `pointer` `/steps`). Because `ocv_` identifies a recipe,
    reporting success would discard the new lineage. Maps to non-retryable
    `publish_conflict` (409), distinguished from byte conflicts by `constraint_id`.
    """

    code = "publish_conflict"
    constraint_id = "publish_requires_matching_input_content_versions"

    def __init__(
        self,
        *,
        spec_id: str,
        content_version: str,
        steps_message: str | None = None,
        pointer: str | None = None,
    ) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        self.pointer = pointer
        if steps_message is not None:
            super().__init__(
                f"{steps_message}; refusing to report success for step records that were not "
                "recorded under this pair. Publish the steps already held under this id, or "
                "mint a new content_version for the other derivation"
            )
            return
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} already holds a "
            "stored frame with this publish call's content but a different input_content_versions "
            "derivation trace than this publish call's own; refusing to report success "
            "for a derivation trace that was not actually recorded under this pair. "
            "This most likely means this content_version was minted twice for genuinely "
            "different inputs -- mint a new content_version for the corrected derivation, "
            "or publish the input_content_versions already held under this id; retrying "
            "with these same claimed inputs will refuse identically"
        )


class PublishRecordMissing(Refusal):
    """The post-write read returned `None` for the version row. The frame
    artifact is stored. This signals a writer/reader mismatch or failed insert.
    Maps to non-retryable `internal_error` (500). Retries with the same wiring
    fail identically.
    """

    code = "internal_error"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} rendered and wrote "
            "its canonical frame to the artifact store, but no version row is readable back "
            "through this door's own snapshot_reader immediately after recording one; this "
            "publish door was composed with a version_writer that does not share "
            "snapshot_reader's own store, or that writer's insert silently failed to land -- "
            "retrying will refuse identically under the same wiring"
        )


class PublishRecipeStoreMissing(Refusal):
    """A publish carries a recipe and this door has no recipe store to hold it. Maps to
    non-retryable `internal_error` (500). The door refuses before any write, so no frame is
    published with its recipe dropped.
    """

    code = "internal_error"

    def __init__(self, *, spec_id: str, content_version: str) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        super().__init__(
            f"spec_id {spec_id!r} content_version {content_version!r} was published with a "
            "recipe, but this publish door was composed without a recipe_store; retrying "
            "will refuse identically under the same wiring"
        )


class PublishBackpressure(Backpressure):
    """Publish capacity is full. Maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    detail = "the publish door is at its concurrent-write capacity right now; retry"


class PublishBodyRejected(Exception):
    """A publish body that failed decoding or validation, carrying the refusal FastAPI's own
    body handling would give it (`dfo_platform.validation.validation_problem`), rendered on the
    work thread so the exception holds no part of the body."""

    def __init__(self, spec: ProblemSpec) -> None:
        self.spec = spec
        super().__init__(spec.detail or spec.code)


class PublishBodyReadTimedOut(PublishBackpressure):
    """The body was still arriving `_PUBLISH_READ_SECONDS` after the door took a work seat for
    it. Maps to retryable `service_unavailable` (503), so the client resends the same bytes."""

    detail = (
        f"the request body did not arrive within {_PUBLISH_READ_SECONDS:g} seconds of this "
        "door taking a work seat for it; retry"
    )


@dataclass(frozen=True)
class PublishResult:
    spec_id: str
    content_version: str
    artifact_digest: str
    created: bool
    # The recipe write's outcome, `None` when the publish carried no recipe.
    recipe: RecipeWritten | None = None


def frame_lineage(
    *, input_content_versions: Sequence[str], continuations: Sequence[Mapping[str, object]] = ()
) -> FrameLineage:
    """The facts a derived frame stores: its lineage and the continuations of its series."""
    return FrameLineage(
        input_content_versions=list(input_content_versions), continuations=list(continuations)
    )


def _stored_input_content_versions(stored: StoredVersion) -> Sequence[str] | None:
    """The lineage a stored version records, `None` for a dataset version."""
    if isinstance(stored.facts, FrameLineage):
        return stored.facts.input_content_versions
    return None


def write_frame_recipe(
    *, recipe_store: RecipeStore, spec_id: str, content_version: str, recipe: Recipe
) -> RecipeWritten:
    """Store `recipe` for the frame and index its replay key. Return whether this call creates
    the row and the hashes the row holds, which for a frame already holding a matching recipe
    are the stored row's (`RecipeStore.write_recipe`).
    """
    return recipe_store.write_recipe(
        _recipe_record(spec_id=spec_id, content_version=content_version, recipe=recipe),
        route="recipe",
    )


def _recipe_record(*, spec_id: str, content_version: str, recipe: Recipe) -> RecipeRecord:
    """The record `write_frame_recipe` stores for `recipe` under the frame's pair."""
    return RecipeRecord(
        spec_id=spec_id,
        content_version=content_version,
        normal_form_hash=recipe.normal_form_hash,
        replay_key=recipe.replay_key,
        body=recipe.stored_body(),
    )


def _rows_over_ceiling(count: int, *, ceiling: int) -> OverCeilingError:
    """The `over_ceiling` refusal of a frame of `count` rows, more than `ceiling`."""
    detail = (
        f"published frame has {count} rows, exceeding the sync materialisation ceiling of "
        f"{ceiling} rows"
    )
    return OverCeilingError(detail, detail=detail, ceiling_kind="rows", count=count, cap=ceiling)


def publish_frame(
    *,
    spec_id: str,
    content_version: str,
    role_keys: Sequence[str],
    rows: Sequence[Mapping[str, object]],
    input_content_versions: Sequence[str],
    artifact_store: ArtifactStore,
    snapshot_reader: SnapshotReader,
    version_writer: VersionRecordWriter,
    trace_id: str | None = None,
    ceiling: int = PUBLISH_MAX_ROWS,
    recipe: Recipe | None = None,
    recipe_store: RecipeStore | None = None,
    steps: Sequence[Step] | None = None,
    enrichment: EnrichmentLookup | None = None,
    file_enrichment: EnrichmentLookup,
    site: PublicSiteSettings,
    prepared_at: datetime,
    reserve_stored_read: Callable[[int], None] | None,
) -> PublishResult:
    """Publish one frame synchronously and verify the stored version.

    Reject rows over `ceiling` before frame construction. Store the canonical frame first,
    then check for an existing version. Unreferenced bytes remain in the
    working tier if recording fails. Revocation takes precedence. A matching
    frame and lineage link this call's canonical frame and frame file where the pair's have no
    servable location and return `created=False`, while divergence raises the
    matching conflict. Otherwise record the version, then reread it to verify
    the winning frame, lineage, and revocation state. `created` comes from the
    writer's insert result. Missing read-back raises `PublishRecordMissing`.
    `artifact_digest` is the digest the stored pair links as its frame file
    (`render.FRAME_FILE_OPTIONS`), the file a format 2 ref names, which is another call's
    when that call's encoding of the file is linked.

    A `recipe` goes to `recipe_store` after the version is verified, whether
    this call or an earlier one recorded it. It takes no part in the body
    comparison. A `recipe` with no `recipe_store` raises
    `PublishRecipeStoreMissing`, and one stating version 2 outside the canonical
    form raises `RecipeFormRefused`, both before any write. A version 1 recipe the sweep cannot
    bring to version 2 is stored as sent and logged (`RecipeStore.write_recipe`), or with the
    write fence on refused before any write (`RecipeStore.write_refusal`).

    `steps` go to the version's description record, written in the version row's transaction
    (`version_descriptions.publish_describer`), `None` when the publish carried none. A pair
    already recorded gets its record when it holds none, and a record holding `steps: null`
    takes the posted steps once. Posted steps whose facts differ from the recorded ones raise
    `PublishLineageDiverge` at `/steps` before anything is linked, and a publish without steps
    leaves recorded steps as they are. `enrichment` reads the labels the record names; `None`
    reads none.

    `file_enrichment`, `site` and `prepared_at` are what the frame file renders with
    (`render.render_and_store_frame_file`). None reaches the file's bytes, so the same frame
    stores the same digest whenever and wherever it is published.

    `reserve_stored_read` prices the stored frame a pair recording no frame hash is compared
    by, as `publish_built_frame` takes it.
    """
    if recipe is not None and recipe_store is None:
        raise PublishRecipeStoreMissing(spec_id=spec_id, content_version=content_version)

    if len(rows) > ceiling:
        raise _rows_over_ceiling(len(rows), ceiling=ceiling)

    try:
        with phase("build"):
            # Use the materialise frame builder for shared frame construction. A publish
            # builds its frame on a work thread inside the ledger bytes its door reserved for
            # its decoded body (`_publish_job`), so a release swap waits for it.
            frame = build_frame(role_keys=role_keys, rows=rows)
    except FrameError as exc:
        raise PublishFrameInvalid(category=exc.category, message=str(exc)) from exc
    return publish_built_frame(
        frame=frame,
        spec_id=spec_id,
        content_version=content_version,
        input_content_versions=input_content_versions,
        artifact_store=artifact_store,
        snapshot_reader=snapshot_reader,
        version_writer=version_writer,
        trace_id=trace_id,
        ceiling=ceiling,
        recipe=recipe,
        recipe_store=recipe_store,
        steps=steps,
        enrichment=enrichment,
        file_enrichment=file_enrichment,
        site=site,
        prepared_at=prepared_at,
        reserve_stored_read=reserve_stored_read,
    )


def publish_built_frame(
    *,
    frame: Frame,
    spec_id: str,
    content_version: str,
    input_content_versions: Sequence[str],
    artifact_store: ArtifactStore,
    snapshot_reader: SnapshotReader,
    version_writer: VersionRecordWriter,
    trace_id: str | None = None,
    ceiling: int = PUBLISH_MAX_ROWS,
    recipe: Recipe | None = None,
    recipe_store: RecipeStore | None = None,
    steps: Sequence[Step] | None = None,
    enrichment: EnrichmentLookup | None = None,
    file_enrichment: EnrichmentLookup,
    site: PublicSiteSettings,
    prepared_at: datetime,
    reserve_stored_read: Callable[[int], None] | None,
) -> PublishResult:
    """`publish_frame` for a frame already built, as the analysis runner holds one
    (`datasets_api.analysis`). Every check after the build is `publish_frame`'s: the row
    ceiling, the shared unit key, the recipe store, then the store, record and verify steps.
    A `recipe` stating version 2 outside the canonical form (`recipe_store.form_refusal`)
    raises `RecipeFormRefused` before the frame is stored or recorded, so a refused publish
    leaves no version behind. A version 1 `recipe` the sweep cannot bring to version 2 is
    stored as sent, or with the write fence on refused the same way
    (`RecipeStore.write_refusal`).

    A pair that records no frame hash is compared by reading its stored frame while `frame` is
    held. `reserve_stored_read` is handed the bytes that read holds before they are allocated
    (`render.linked_stored_frame`'s `reserve`), and may refuse it. It is required, so every
    caller says how the read is priced: the caller holding `frame` under a ledger reservation
    passes `admission.stored_read_reserver` of that ledger, and `None` is for a process no
    ledger bounds.

    Raises:
        StoredFrameUnreadable: The pair records no frame hash, and a copy of its stored frame,
            read to take one (`_recorded_frame_matches`), does not decode and no other copy
            reads (`render.linked_stored_frame`).
    """
    if recipe is not None and recipe_store is None:
        raise PublishRecipeStoreMissing(spec_id=spec_id, content_version=content_version)
    record: RecipeRecord | None = None
    if recipe is not None and recipe_store is not None:
        record = _recipe_record(spec_id=spec_id, content_version=content_version, recipe=recipe)
        # Refuses before anything is stored. A version 1 record is refused only while the
        # write fence is on; otherwise the write alone brings it to the canonical form.
        if (refused := recipe_store.write_refusal(record)) is not None:
            raise refused

    if frame.num_rows > ceiling:
        raise _rows_over_ceiling(frame.num_rows, ceiling=ceiling)

    unit_column = frame.table.column(UNIT_COLUMN)
    shared = shared_unit_key(
        cells=[unit_cell_to_json(cell) for cell in unit_cells(unit_column, unit_codes(unit_column))]
    )
    if shared is not None:
        # Presentation groups rows by each unit's key text and refuses a frame that shares one.
        raise PublishFrameInvalid(
            category="invalid_unit",
            message=(
                f"the unit ref {shared[:MAX_ECHO_CHARS]!r} reads as the same text as a converted or composed "
                "unit in this frame; units must read apart"
            ),
            pointer="/rows",
        )

    canonical = render_and_store_canonical_frame(
        frame_chunks=(frame,),
        subject_id=spec_id,
        content_version=content_version,
        artifact_store=artifact_store,
    )
    frame_file = render_and_store_frame_file(
        frame_chunks=lambda: iter((frame,)),
        subject_id=spec_id,
        content_version=content_version,
        prepared_at=prepared_at,
        site=site,
        artifact_store=artifact_store,
        enrichment=file_enrichment,
    )

    published_frame_sha256 = frame_sha256(frame)
    with phase("lineage"):
        inputs = lineage_inputs(
            steps_inputs=None if steps is None else computed_inputs(steps),
            lineage=FrameLineage(input_content_versions=input_content_versions),
        )
        continuations = derived_continuations(inputs, reader=snapshot_reader)
        incomplete = derived_incomplete_after(inputs, reader=snapshot_reader, frame=frame)
    requested = replace(
        frame_lineage(input_content_versions=input_content_versions, continuations=continuations),
        incomplete_after=None if incomplete is None else incomplete.entries,
        incomplete_after_built_at=None if incomplete is None else incomplete.built_at,
    )
    version = VersionRecord(
        subject_id=spec_id,
        subject_kind="spec",
        content_version=content_version,
        schema_version=1,
        facts=requested,
        artifacts=(canonical, frame_file),
        frame_sha256=published_frame_sha256,
    )
    described = replace(
        version,
        describer=publish_describer(version, steps=steps, frame=frame, enrichment=enrichment),
    )

    def _record_described(record: VersionRecord) -> bool:
        """Record `record` with its description, refusing steps the stored record
        contradicts."""
        try:
            return version_writer.record_version(record, trace_id=trace_id)
        except DescriptionDiverges as exc:
            raise PublishLineageDiverge(
                spec_id=spec_id,
                content_version=content_version,
                steps_message=str(exc),
                pointer=exc.pointer,
            ) from exc

    def _recorded_frame_matches(
        stored: StoredVersion, locations: Sequence[StoredArtifactLocation] | None = None
    ) -> bool:
        """Whether `stored` holds this call's frame, by its frame hash
        (`render.stored_frame_sha256`) over its links (`render.linked_stored_frame`). A version
        with no hash to name its frame by does not match. `locations` are the pair's when the
        caller holds them, else they are read. The read refuses `over_ceiling` when the pair's
        only copy is a frame1 document past the frame1 decode cap."""
        if stored.frame_sha256 is None and locations is None:
            locations = snapshot_reader.read_artifact_locations(spec_id, content_version)
        links = locations or ()
        recorded = stored_frame_sha256(
            lambda: linked_stored_frame(
                links, artifact_store=artifact_store, now=prepared_at, reserve=reserve_stored_read
            ),
            recorded=stored.frame_sha256,
            locations=links,
        )
        return recorded == published_frame_sha256

    def _raise_if_diverges(stored: StoredVersion) -> None:
        """Compare stored lineage after the caller confirms the frame bytes match."""
        stored_lineage = _stored_input_content_versions(stored)
        if stored_lineage is None or list(stored_lineage) != list(requested.input_content_versions):
            raise PublishLineageDiverge(spec_id=spec_id, content_version=content_version)

    def _store_recipe() -> RecipeWritten | None:
        if record is None or recipe_store is None:
            return None
        with phase("recipe"):
            return recipe_store.write_recipe(record, route="publish")

    with phase("check"):
        existing_version = snapshot_reader.read_version(spec_id, content_version)
        if existing_version is not None:
            revocation = snapshot_reader.read_revocation(spec_id, content_version)
            if revocation is not None:
                raise SnapshotRevoked(
                    id=spec_id, content_version=content_version, reason=revocation.reason
                )
            if not _recorded_frame_matches(existing_version):
                raise PublishBytesDiverge(spec_id=spec_id, content_version=content_version)
            _raise_if_diverges(existing_version)
            # The version row stands; this writes or settles its description record only.
            with phase("record"):
                _record_described(replace(described, artifacts=()))
            # Each link is kept while its file has a servable location.
            with phase("record"):
                linked = [
                    version_writer.record_artifact(
                        subject_id=spec_id,
                        content_version=content_version,
                        artifact=artifact,
                        trace_id=trace_id,
                    )
                    for artifact in (canonical, frame_file)
                ]
            linked_digest = linked[-1]
            written = _store_recipe()
            return PublishResult(
                spec_id=spec_id,
                content_version=content_version,
                artifact_digest=linked_digest,
                created=False,
                recipe=written,
            )

    with phase("record"):
        created = _record_described(described)

    with phase("verify"):
        recorded = snapshot_reader.read_version_state(spec_id, content_version)
    if recorded is None:
        raise PublishRecordMissing(spec_id=spec_id, content_version=content_version)
    if recorded.revocation is not None:
        raise SnapshotRevoked(
            id=spec_id, content_version=content_version, reason=recorded.revocation.reason
        )
    if not _recorded_frame_matches(recorded.version, recorded.locations):
        raise PublishBytesDiverge(spec_id=spec_id, content_version=content_version)
    _raise_if_diverges(recorded.version)
    # A concurrent first publish can link another encoding of the file, which the link keeps.
    linked_digest = next(
        (
            location.artifact_digest
            for location in recorded.locations
            if location.rendering == frame_file.rendering
        ),
        None,
    )
    if linked_digest is None:
        raise PublishRecordMissing(spec_id=spec_id, content_version=content_version)
    written = _store_recipe()

    return PublishResult(
        spec_id=spec_id,
        content_version=content_version,
        artifact_digest=linked_digest,
        created=created,
        recipe=written,
    )


def classify_publish_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, PublishBodyRejected):
        return exc.spec
    return classify_datasets_refusal(exc)


_PUBLISH_ROUTE = "/api/datasets/frames/publish"
"""Shared by the route decorator below and the admission checks, so their
scoping can never drift from the route they guard."""


def _publish_content_encoding(request: Request) -> str:
    """Return the request's `Content-Encoding`, lowercased, or `identity` when absent.

    Repeated headers join with commas, so they never match an accepted value.
    """
    return ", ".join(request.headers.getlist("content-encoding")).strip().lower() or "identity"


def _admit_publish_content_encoding(request: Request) -> ProblemSpec | None:
    """Refuse a publish body in any encoding other than `identity` or `gzip` before reading it."""
    if request.method != "POST" or request.url.path != _PUBLISH_ROUTE:
        return None
    content_encoding = _publish_content_encoding(request)
    if content_encoding in _PUBLISH_CONTENT_ENCODINGS:
        return None
    return classify_publish_exception(
        PublishBodyEncodingInvalid(
            f"request Content-Encoding {content_encoding!r} is not accepted; this door "
            "decodes only 'gzip' and 'identity' (or no Content-Encoding header)"
        )
    )


def publish_charge(decoded_bytes: int, *, text_bytes_per_byte: int = 1) -> int:
    """The bytes a publish of `decoded_bytes` decoded body bytes reserves on the byte ledger:
    `_PUBLISH_BASE_BYTES` and `_PUBLISH_BYTES_PER_BODY_BYTE` times its size, and the bytes its
    decoded text takes past one a body byte, when it takes `text_bytes_per_byte` a body byte
    (`_TextBytes`)."""
    per_byte = _PUBLISH_BYTES_PER_BODY_BYTE + text_bytes_per_byte - 1
    return _PUBLISH_BASE_BYTES + per_byte * decoded_bytes


# Lead bytes of UTF-8 characters past Latin-1 within the Basic Multilingual Plane (U+0100 to
# U+FFFF), and of characters past it, with the bytes no UTF-8 holds.
_UTF8_PAST_LATIN1 = re.compile(rb"[\xc4-\xef]")
_UTF8_PAST_BMP = re.compile(rb"[\xf0-\xff]")


class _TextBytes:
    """The most bytes the text `_BodyReader.decoded` decodes from a body takes a body byte, read
    from the body a piece at a time (`see`). A Python string takes one, two or four bytes a
    character, as its widest character needs. A UTF-8 body holds at least one byte a character,
    so its text takes 1 a byte within Latin-1, 2 past it within the Basic Multilingual Plane,
    and 4 past that. A UTF-16 body holds at least two bytes a character, so 2, and a UTF-32 body
    four, so 1. The encoding is `json.detect_encoding`'s, which the decode reads."""

    def __init__(self) -> None:
        self.per_byte = 1
        self._encoding: str | None = None

    def see(self, piece: bytes | bytearray) -> None:
        """Read the next `piece` of the body."""
        if not piece:
            return
        start = 0
        if self._encoding is None:
            self._encoding = json.detect_encoding(bytes(piece[:4]))
            if self._encoding.startswith("utf-16"):
                self.per_byte = 2
            # The decode drops a UTF-8 byte order mark, whose lead byte reads as one past Latin-1.
            start = 3 if self._encoding == "utf-8-sig" else 0
        if not self._encoding.startswith("utf-8") or self.per_byte == 4 or piece.isascii():
            return
        if _UTF8_PAST_BMP.search(piece, start):
            self.per_byte = 4
        elif _UTF8_PAST_LATIN1.search(piece, start):
            self.per_byte = 2


def publish_decoded_cap(ledger: ByteLedger, *, caller: CallerClass) -> int:
    """The most decoded bytes one publish of `caller`'s class may send: `MAX_PUBLISH_BODY_BYTES`,
    or fewer where `caller`'s ledger cap cannot hold the charge of that many
    (`publish_charge`), so a publish's ask stays within its class's cap. At the defaults that is
    `MAX_PUBLISH_BODY_BYTES` for Studio and outside callers, and 58.7 MiB for the background
    class.

    The `Content-Length` check, the measuring inflation and the reservation all read it.

    Raises:
        OverCeilingError: `publish_body_decoded_bytes`, when `caller`'s cap is below the charge
            of an empty body, `_PUBLISH_BASE_BYTES`, so no publish of its class can reserve.
    """
    cap = ledger.cap(caller)
    if publish_charge(0) > cap:
        detail = (
            f"the {caller} class may hold {cap} bytes on this instance, less than the "
            f"{publish_charge(0)} bytes any publish reserves; this instance admits no publish "
            "from it"
        )
        raise OverCeilingError(
            detail, detail=detail, ceiling_kind="publish_body_decoded_bytes", cap=0
        )
    room = (cap - _PUBLISH_BASE_BYTES) // _PUBLISH_BYTES_PER_BODY_BYTE
    return min(MAX_PUBLISH_BODY_BYTES, room)


def _publish_body_over_cap(*, count: int, cap: int, measured: bool) -> OverCeilingError:
    """The `over_ceiling` refusal for a body past `publish_decoded_cap`. `count` is its
    `Content-Length`, or with `measured` the decoded bytes counted when inflation stopped."""
    what = (
        f"the publish body decodes to more than {cap} bytes"
        if measured
        else f"the publish body's Content-Length is {count} bytes"
    )
    detail = f"{what}; this instance admits a publish of at most {cap} decoded bytes"
    return OverCeilingError(
        detail, detail=detail, ceiling_kind="publish_body_decoded_bytes", count=count, cap=cap
    )


def _reserve_stored_read(ledger: ByteLedger, extra: int) -> None:
    """Add `extra` bytes to the reservation the publish job holds on `ledger`, for a stored
    frame read beside the published one (`admission.reserve_beside_held`).

    Raises:
        OverCeilingError: `bytes`, when the reservation with `extra` passes its class's cap,
            so the stored frame cannot be compared on this instance.
        PublishBackpressure: The bytes are not free now, or another ask is queued.
    """
    try:
        reserve_beside_held(ledger, extra)
    except MintBackpressure:
        raise PublishBackpressure() from None


def _publish_members_too_long(chars: int) -> OverCeilingError:
    """The `over_ceiling` refusal for a body whose members other than `rows` span more than
    `publish_body.MEMBERS_MAX_CHARS` characters, `chars` (`PublishMembersTooLong.chars`)."""
    detail = (
        f"the publish body's members other than rows span more than {MEMBERS_MAX_CHARS} "
        "characters of JSON; this instance decodes at most that many"
    )
    return OverCeilingError(
        detail,
        detail=detail,
        ceiling_kind="publish_body_decoded_bytes",
        count=chars,
        cap=MEMBERS_MAX_CHARS,
    )


def _publish_row_too_long(*, row: int, chars: int, cap: int) -> OverCeilingError:
    """The `over_ceiling` refusal for a body whose row `row` spans `chars` characters of JSON,
    more than the `cap` it decodes within (`publish_body.PublishRowTooLong`)."""
    detail = (
        f"row {row} of the publish body spans more than {cap} characters of JSON; this "
        "instance decodes a row within that many"
    )
    return OverCeilingError(
        detail,
        detail=detail,
        ceiling_kind="publish_body_decoded_bytes",
        count=chars,
        cap=cap,
    )


def _admit_publish_body_size(
    deps: DepsCell,
) -> Callable[[Request], ProblemSpec | None]:
    """The middleware check that refuses an unusable or oversized `Content-Length` before the
    body is read.

    It applies to every request under the surface and returns `None` outside the publish
    route. Missing and unparseable lengths fail closed. A length past `publish_decoded_cap`
    refuses `over_ceiling`, an identity or a gzip body alike. An identity body's length is its
    decoded size, and a gzip body longer than the cap decodes to more than it. It classifies
    the exceptions it builds itself, since a raise in middleware would pass through
    `ServerErrorMiddleware`. The cap is the request's caller class's (`ledger.caller_class`,
    which reads the delivery identity the platform bound before any admission check). A request
    before the surface's lifespan has no ledger to bound it and goes on to the route, which
    refuses it as every door does.
    """

    def admit(request: Request) -> ProblemSpec | None:
        if request.method != "POST" or request.url.path != _PUBLISH_ROUTE:
            return None
        content_length_header = request.headers.get("content-length")
        if content_length_header is None:
            return classify_publish_exception(
                PublishContentLengthRequired(content_length_header=None)
            )
        # A length is ASCII digits alone (RFC 9110, section 8.6), which `int` would widen to
        # signs, spaces and underscores.
        if not (content_length_header.isascii() and content_length_header.isdigit()):
            return classify_publish_exception(
                PublishContentLengthRequired(content_length_header=content_length_header)
            )
        content_length = int(content_length_header)
        try:
            cap = publish_decoded_cap(deps.get().materialise_ledger, caller=caller_class())
        except RuntimeError:
            return None
        except OverCeilingError as exc:
            return classify_publish_exception(exc)
        if content_length <= cap:
            return None
        return classify_publish_exception(
            _publish_body_over_cap(count=content_length, cap=cap, measured=False)
        )

    return admit


async def _read_sent(request: Request, *, content_length: int) -> bytearray:
    """The body as sent, read from the request's stream into one buffer of `content_length`
    bytes, so the door holds the body once and no `Request` keeps a copy of it.

    A stream that runs past `content_length` refuses `PublishBodyEncodingInvalid`. A body still
    arriving after `_PUBLISH_READ_SECONDS` refuses with retryable `PublishBodyReadTimedOut`
    (503), so a slow sender holds its seat no longer than that. A client disconnect during the
    read answers the 400 FastAPI gives one.
    """
    buffer = bytearray(content_length)
    received = 0
    try:
        with memoryview(buffer) as view:
            async with asyncio.timeout(_PUBLISH_READ_SECONDS):
                async for piece in request.stream():
                    if received + len(piece) > content_length:
                        raise PublishBodyEncodingInvalid(
                            "the request body runs past its Content-Length of "
                            f"{content_length} bytes"
                        )
                    view[received : received + len(piece)] = piece
                    received += len(piece)
    except TimeoutError:
        raise PublishBodyReadTimedOut() from None
    except ClientDisconnect as exc:
        raise HTTPException(status_code=400, detail="There was an error parsing the body") from exc
    # A stream that ends short of its Content-Length is the body it sent.
    del buffer[received:]
    return buffer


def _inflate_gzip(
    sent: bytes | bytearray,
    *,
    limit: int,
    keep: bool = True,
    see: Callable[[bytes], None] | None = None,
) -> tuple[int, bytes]:
    """Decode a single-member gzip body to its decoded size and, with `keep`, its bytes.
    Without `keep` the bytes are counted and dropped, and the body returned is empty. `see`,
    when given, reads each decoded piece in order.

    A body that decodes past `limit` refuses `over_ceiling` (`_publish_body_over_cap`) with the
    bytes counted by then. Each `decompress` call returns at most `_INFLATE_STEP_BYTES`, so a
    body past `limit` allocates no more than `limit` plus one step before the refusal, and no
    more than one step without `keep`. Corrupt or truncated gzip data, or bytes after the
    member, refuse `PublishBodyEncodingInvalid`.
    """
    decompressor = zlib.decompressobj(wbits=31)
    pieces: list[bytes] = []
    inflated = 0

    def take(piece: bytes) -> None:
        nonlocal inflated
        inflated += len(piece)
        if inflated > limit:
            raise _publish_body_over_cap(count=inflated, cap=limit, measured=True)
        if see is not None:
            see(piece)
        if keep:
            pieces.append(piece)

    try:
        view = memoryview(sent)
        fed = 0
        pending: bytes | memoryview = b""
        # The decompressor takes the body in slices of `_INFLATE_FEED_BYTES`, so the tail it
        # keeps between steps is a copy of at most one slice. A step that leaves
        # `unconsumed_tail` has filled its output, so the loop feeds that tail again. A step that
        # reaches the member's end leaves the loop and refuses whatever remains.
        while not decompressor.eof and (pending or fed < len(view)):
            if not pending:
                pending = view[fed : fed + _INFLATE_FEED_BYTES]
                fed += len(pending)
            take(decompressor.decompress(pending, _INFLATE_STEP_BYTES))
            pending = decompressor.unconsumed_tail
        if decompressor.eof and (pending or decompressor.unused_data or fed < len(view)):
            raise PublishBodyEncodingInvalid(
                "the request body carries bytes after the end of its gzip member; this door "
                "decodes one gzip member per body"
            )
        take(decompressor.flush())
    except zlib.error as exc:
        raise PublishBodyEncodingInvalid(f"the request body is not valid gzip data: {exc}") from exc
    if not decompressor.eof:
        raise PublishBodyEncodingInvalid(
            "the request body's gzip data ends before its gzip member does; the body is truncated"
        )
    return inflated, b"".join(pieces)


@dataclass(frozen=True)
class _BodyReader:
    """How FastAPI's own body handling reads the route's declared body
    (`fastapi.routing.get_request_handler`): the route's body field and its content-type rule.
    """

    field: ModelField
    strict_content_type: bool

    @property
    def body_model(self) -> BodyParams:
        """The model a validation refusal's pointer walks, as `dfo_platform.app` binds it for a
        route with one unembedded body parameter."""
        return _body_field_binding(self.field)

    def validate(self, body: object) -> tuple[Any, list[Any]]:
        """`body` validated against the route's body field: the value and the errors, a missing
        body's error for `None`."""
        if body is None:
            return None, [_missing_body_error()]
        return _validate_body_field(self.field, body)

    def decoded(
        self, holder: list[bytes | bytearray], *, content_type: str | None, ceiling: int
    ) -> DecodedPublish:
        """Decode and validate the body `holder` holds, which this call takes out of it, as
        FastAPI would for this route, building its frame of at most `ceiling` rows
        (`publish_body.decode_publish_body`). Raises the same `RequestValidationError`
        (`json_invalid`, a missing body, or the schema's errors at `body`), or the same 400
        `HTTPException` for a body that does not decode. A body whose members other than
        `rows` span more than `publish_body.MEMBERS_MAX_CHARS` characters, or a row of which
        passes its bound (`publish_body.PublishRowTooLong`), refuses `over_ceiling` before the
        member or row that passes it is decoded. A `MemoryError` propagates as the server fault
        it is."""
        decoded = holder.pop()
        body: Any = None
        # The decoding errors hold the body (`UnicodeDecodeError.object`,
        # `JSONDecodeError.doc`), so each refusal is raised after its `except` block, where no
        # exception it chains can keep the body alive.
        json_error: tuple[int, str] | None = None
        members_chars: int | None = None
        row_too_long: tuple[int, int, int] | None = None
        undecodable = False
        try:
            if decoded:
                if content_type is None:
                    json_body = not self.strict_content_type
                else:
                    message = email.message.Message()
                    message["content-type"] = content_type
                    subtype = message.get_content_subtype()
                    json_body = message.get_content_maintype() == "application" and (
                        subtype == "json" or subtype.endswith("+json")
                    )
                if json_body:
                    # `json.loads` reads bytes as this text.
                    texts = [decoded.decode(json.detect_encoding(decoded), "surrogatepass")]
                    del decoded
                    return decode_publish_body(texts, validate=self.validate, ceiling=ceiling)
                body = bytes(decoded)
        except (MemoryError, RequestValidationError):
            raise
        except json.JSONDecodeError as exc:
            json_error = (exc.pos, exc.msg)
        except PublishMembersTooLong as exc:
            members_chars = exc.chars
        except PublishRowTooLong as exc:
            row_too_long = (exc.row, exc.chars, exc.cap)
        except Exception:
            undecodable = True
        if members_chars is not None:
            raise _publish_members_too_long(members_chars)
        if row_too_long is not None:
            row, chars, cap = row_too_long
            raise _publish_row_too_long(row=row, chars=chars, cap=cap)
        if undecodable:
            raise HTTPException(status_code=400, detail="There was an error parsing the body")
        if json_error is not None:
            position, reason = json_error
            raise RequestValidationError(
                [
                    {
                        "type": "json_invalid",
                        "loc": ("body", position),
                        "msg": "JSON decode error",
                        "input": {},
                        "ctx": {"error": reason},
                    }
                ],
                # FastAPI passes the decoded text. The refusal's pointer and detail read only the
                # error, so the door passes none.
                body=None,
            )
        _, errors = self.validate(body)
        raise RequestValidationError(errors, body=body)


@dataclass(frozen=True)
class _PublishDoorState:
    """State shared by the route and its jobs."""

    deps: DepsCell
    require_publish: Callable[[Request], Principal]
    ceiling: int


def _publish_job(
    sent: list[bytearray],
    *,
    caller: CallerClass,
    gzip: bool,
    content_type: str | None,
    reader: _BodyReader,
    deps: Deps,
    state: _PublishDoorState,
    trace_id: str | None,
) -> PublishResult:
    """Measure, reserve, then inflate, decode, validate and publish one body, on its seat's
    thread.

    A gzip body is first inflated keeping nothing, to its true size or the `over_ceiling`
    refusal at `caller`'s `publish_decoded_cap`. The bytes its text takes are read on the way
    (`_TextBytes`), and a body whose charge at them passes the class's cap refuses
    `over_ceiling` there. The job then reserves `publish_charge` of that size and text for the
    request's caller class (`admission.bounded_materialise_slot`), and no more, so a small
    publish fits beside holders that leave no build charge free. It waits up to `DATASETS_MATERIALISE_WAIT_SECONDS`, refuses
    `PublishBackpressure` after it, and holds the bytes until the work inside them ends
    (`_publish_reserved`).

    Nothing the work allocates outlives the reservation. `sent` holds the body as sent and the
    work takes it out. A body that fails decoding or validation leaves as
    `PublishBodyRejected`, which holds its rendered refusal and no body. Any other failure
    leaves with the locals of its traceback's frames cleared. So no body, rows or frame wait on
    the event loop for the refusal to render after the bytes are given back.
    """
    ledger = deps.materialise_ledger
    cap = publish_decoded_cap(ledger, caller=caller)
    text = _TextBytes()
    try:
        if gzip:
            measured = _inflate_gzip(sent[0], limit=cap, keep=False, see=text.see)[0]
        else:
            measured = len(sent[0])
            text.see(sent[0])
    except BaseException as exc:
        # The measuring inflation's frames hold the body, and the seat goes back before the
        # refusal renders.
        _clear_frames(exc)
        raise
    charge = publish_charge(measured, text_bytes_per_byte=text.per_byte)
    if charge > ledger.cap(caller):
        per_byte = publish_charge(1, text_bytes_per_byte=text.per_byte) - publish_charge(0)
        most = (ledger.cap(caller) - publish_charge(0)) // per_byte
        raise _publish_body_over_cap(count=measured, cap=most, measured=True)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(
                bounded_materialise_slot(
                    ledger,
                    charge=charge,
                    wait_seconds=deps.settings.materialise_wait_seconds,
                )
            )
        except MintBackpressure:
            raise PublishBackpressure() from None
        rejected: ProblemSpec | None = None
        try:
            return _publish_reserved(
                sent,
                gzip=gzip,
                measured=measured,
                content_type=content_type,
                reader=reader,
                deps=deps,
                state=state,
                trace_id=trace_id,
            )
        except RequestValidationError as exc:
            rejected = validation_problem(exc, model=reader.body_model)
        except BaseException as exc:
            _clear_frames(exc)
            raise
        raise PublishBodyRejected(rejected)


def _publish_reserved(
    sent: list[bytearray],
    *,
    gzip: bool,
    measured: int,
    content_type: str | None,
    reader: _BodyReader,
    deps: Deps,
    state: _PublishDoorState,
    trace_id: str | None,
) -> PublishResult:
    """Inflate (keeping at most `measured` bytes), decode, validate and publish the body `sent`
    holds, inside the job's reservation. The body's bytes go once its text is decoded, and its
    rows a slice at a time once built (`publish_body`)."""
    body: bytes | bytearray = sent.pop()
    if gzip:
        _, body = _inflate_gzip(body, limit=measured)
    holder = [body]
    del body
    with phase("build"):
        decoded = reader.decoded(holder, content_type=content_type, ceiling=state.ceiling)
    published = decoded.request
    if published.recipe is not None and deps.recipe_store is None:
        raise PublishRecipeStoreMissing(
            spec_id=published.spec_id, content_version=published.content_version
        )
    if decoded.rows > state.ceiling:
        raise _rows_over_ceiling(decoded.rows, ceiling=state.ceiling)
    if decoded.frame_error is not None:
        raise PublishFrameInvalid(
            category=decoded.frame_error.category, message=str(decoded.frame_error)
        ) from decoded.frame_error
    assert decoded.frame is not None
    return publish_built_frame(
        frame=decoded.frame,
        spec_id=published.spec_id,
        content_version=published.content_version,
        input_content_versions=published.input_content_versions,
        artifact_store=deps.artifact_store,
        snapshot_reader=deps.snapshot_reader,
        version_writer=deps.version_writer,
        trace_id=trace_id,
        ceiling=state.ceiling,
        recipe=published.recipe,
        recipe_store=deps.recipe_store,
        steps=published.steps,
        enrichment=deps.enrichment,
        file_enrichment=deps.enrichment,
        site=deps.settings.site,
        prepared_at=deps.now(),
        reserve_stored_read=(
            None
            if deps.materialise_ledger is None
            else functools.partial(_reserve_stored_read, deps.materialise_ledger)
        ),
    )


def _clear_frames(exc: BaseException) -> None:
    """Clear the locals of every finished frame in the tracebacks of `exc` and the exceptions
    it chains, keeping the tracebacks' lines for the log."""
    seen: set[int] = set()
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        pending.extend((current.__cause__, current.__context__))


async def _serve_publish(
    request: Request, *, state: _PublishDoorState, reader: _BodyReader
) -> Response:
    """Admit and serve one publish in the module docstring's order: principal, seat and body
    read on the event loop, then one job on the seat's thread (`_publish_job`). Every outcome
    past the principal, a refused seat or body read included, logs the door's
    `datasets.timings` line (`timings.door_call`).

    The seat is the work executor's for the request's caller class, taken without waiting.
    Until the job is submitted the request releases it. From then the executor future does,
    when the job ends, even if the request is cancelled first. Both paths release the seat
    apart from the ledger release, so a ledger release that raises still frees the seat.
    """
    state.require_publish(request)
    deps = state.deps.get()
    executor = deps.work_executor
    caller = caller_class()
    with door_call("publish", logger=logger) as call:
        seat = executor.take_seat(caller)
        if seat is None:
            raise PublishBackpressure()
        submitted = False
        sent: list[bytearray] = []
        try:
            content_length = int(request.headers["content-length"])
            sent.append(await _read_sent(request, content_length=content_length))
            job = functools.partial(
                _publish_job,
                sent,
                caller=caller,
                gzip=_publish_content_encoding(request) == "gzip",
                content_type=request.headers.get("content-type"),
                reader=reader,
                deps=deps,
                state=state,
                trace_id=get_trace_id(),
            )
            # `run_seated` owns the seat from here, whether or not the job is submitted.
            submitted = True
            result = await executor.run_seated(
                seat,
                functools.partial(run_with_timings, job, call.timings),
                refuse=PublishBackpressure,
            )
        except BaseException as exc:
            # A read that fails leaves the body in its frames, and a job that fails or is
            # refused leaves it in `sent`. The seat goes back before the refusal renders, so
            # the body must not outlive it. A cancelled request leaves its job running on
            # `sent`, so that one stays.
            _clear_frames(exc)
            if not isinstance(exc, asyncio.CancelledError):
                sent.clear()
            raise
        finally:
            if not submitted:
                seat.release()
    response = PublishFrameResponse(
        published=PublishedFrameCoordinates(
            spec_id=result.spec_id,
            content_version=result.content_version,
            artifact_digest=result.artifact_digest,
            created=result.created,
        ),
        recipe=None
        if result.recipe is None
        else PublishedRecipeHashes(
            normal_form_hash=result.recipe.normal_form_hash,
            replay_key=result.recipe.replay_key,
        ),
    )
    return JSONResponse(
        response.model_dump(mode="json"),
        headers={"Server-Timing": call.server_timing},
    )


def _publish_route_class(state: _PublishDoorState) -> type[APIRoute]:
    """Return the publish route class, whose handler is the door's own (`_serve_publish`), so
    FastAPI neither reads nor parses the body.

    The endpoint's declared body parameter documents the request schema and is the model a
    validation refusal's pointer walks (`dfo_platform.app`). The handler validates the body
    against that same field, as FastAPI would (`_BodyReader`).
    """

    class _PublishRoute(APIRoute):
        def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
            strict = self.strict_content_type
            reader = _BodyReader(
                field=self.dependant.body_params[0],
                strict_content_type=(
                    strict.value if isinstance(strict, DefaultPlaceholder) else strict
                ),
            )
            return functools.partial(_serve_publish, state=state, reader=reader)

    return _PublishRoute


def build_publish_door(
    *,
    deps: DepsCell,
    settings: DatasetsBuildSettings,
    principal_header: str | None = None,
    allowed_principals: frozenset[str] | None = None,
    ceiling: int = PUBLISH_MAX_ROWS,
) -> DoorContribution:
    """Build the publish door over the surface's dependency cell.

    `ceiling` defaults to 250,000 rows. The route admits the `publish` grant alone, held by
    `allowed_principals`, which defaults to `settings.first_party_principal`. An empty set
    admits nobody. Publishes run on the work executor, and the writer and reader share the
    surface's store, so each publish verifies its version row.
    """
    state = _PublishDoorState(
        deps=deps,
        require_publish=Principals.resolve(
            settings=settings, principal_header=principal_header, publish=allowed_principals
        ).require(Grant.publish),
        ceiling=ceiling,
    )

    router = APIRouter(route_class=_publish_route_class(state))

    @router.post(_PUBLISH_ROUTE, response_model=PublishFrameResponse)
    async def post_publish(body: PublishFrameRequest) -> JSONResponse:
        """Publish a derived frame. The route class serves this route with `_serve_publish`,
        so this function documents the request and response and never runs."""
        raise NotImplementedError(body)

    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.publish"),
        classify=classify_publish_exception,
        exception_types=(
            PublishFrameInvalid,
            PublishBodyRejected,
            PublishBodyEncodingInvalid,
            PublishContentLengthRequired,
            PublishBytesDiverge,
            PublishLineageDiverge,
            SnapshotRevoked,
            PublishRecordMissing,
            PublishRecipeStoreMissing,
            PublishNotPermitted,
            OverCeilingError,
            PublishBackpressure,
            ArtifactRecordConflictError,
            ArtifactInventoryError,
            ArtifactWriteError,
            RecipeDiverges,
            RecipeFormRefused,
            ReplayKeyHeld,
            # Surface-level classification handles exceptions version writes can raise.
            DatasetsStoreUnavailable,
        ),
        endpoint_exemplars={
            "datasets.publish": (
                PublishFrameInvalid(category="schema_violation", message="exemplar"),
                OverCeilingError(
                    "exemplar",
                    ceiling_kind="publish_body_decoded_bytes",
                    count=2,
                    cap=1,
                ),
                PublishBodyEncodingInvalid("exemplar"),
                PublishBodyRejected(validation_problem(RequestValidationError([]))),
                PublishContentLengthRequired(content_length_header=None),
                PublishBytesDiverge(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                PublishLineageDiverge(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                SnapshotRevoked(id="ops_exemplar", content_version="ocv_exemplar", reason=None),
                PublishRecordMissing(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                PublishRecipeStoreMissing(spec_id="ops_exemplar", content_version="ocv_exemplar"),
                PublishNotPermitted(),
                OverCeilingError("exemplar", ceiling_kind="rows", count=1, cap=1),
                PublishBackpressure(),
                ArtifactRecordConflictError(
                    digest="sha256:exemplar",
                    tier=Tier.working,
                    stored_bucket="exemplar-bucket",
                    stored_object_name="sha256:exemplar",
                    stored_size_bytes=1,
                    incoming_bucket="exemplar-bucket-2",
                    incoming_object_name="sha256:exemplar",
                    incoming_size_bytes=2,
                ),
                ArtifactInventoryError(digest="sha256:exemplar"),
                ArtifactWriteError(object_name="sha256:exemplar", digest="sha256:exemplar"),
                RecipeDiverges(
                    spec_id="ops_exemplar", content_version="ocv_exemplar", field="normal_form_hash"
                ),
                RecipeFormRefused(
                    spec_id="ops_exemplar",
                    content_version="ocv_exemplar",
                    faults=[FormFault.TREE],
                ),
                ReplayKeyHeld(
                    replay_key="rpk_exemplar",
                    spec_id="ops_exemplar",
                    content_version="ocv_exemplar",
                    holder_spec_id="ops_holder",
                    holder_content_version="ocv_holder",
                ),
                DatasetsStoreUnavailable("exemplar"),
            )
        },
        middleware=(_admit_publish_content_encoding, _admit_publish_body_size(deps)),
    )


__all__ = [
    "PublishBackpressure",
    "PublishBodyEncodingInvalid",
    "PublishBodyReadTimedOut",
    "PublishBodyRejected",
    "PublishBytesDiverge",
    "PublishContentLengthRequired",
    "PublishFrameInvalid",
    "PublishLineageDiverge",
    "PublishNotPermitted",
    "PublishRecipeStoreMissing",
    "PublishRecordMissing",
    "PublishResult",
    "build_publish_door",
    "classify_publish_exception",
    "publish_built_frame",
    "publish_charge",
    "publish_decoded_cap",
    "publish_frame",
    "write_frame_recipe",
]
