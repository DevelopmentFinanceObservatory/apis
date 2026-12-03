"""The derived door serves reads of a frame the analysis runner stored, named by its `ops_` id
and `ocv_` content version, as a format 2 ref's member names it.

- `GET /api/datasets/derived/{ops_id}/{ocv}` answers `DerivedManifest` (`derived.read_derived_manifest`):
  the frame's retention, its recipe, with the owner's `frozen` mark on a version 1 recipe
  accepted as never computed again, its roots with their renderings and the group totals
  each root's read left out (`party_totals_left_out`, absent when none), the citation of their
  sources, the periods its rolling steps resolved to, `left_out`, every series a step of
  the recipe dropped for a data gap, and `move_facts`, the record of the frame's move facts
  stored for its frame file, written by the last analysis run that computed the frame
  (`derived.read_derived_manifest`), or null.
- `GET /api/datasets/derived/{ops_id}/{ocv}/files/{digest}` serves the file a format 2 ref's
  derived member names by its `artifact.digest`, as the dataset link
  (`doors.files`) serves a dataset version's: 302 to a signed storage URL with
  `x-dfo-artifact-tier`, `snapshot_not_found` for an unknown pair, `snapshot_revoked` for one
  taken down, `artifact_not_found` for a digest the pair never linked, and `artifact_expired`
  for one a re-render replaced or whose bytes and stored frame are both gone. A location past
  working retention renews on the work executor: its object by a server-side copy when it
  survives, else the frame file rendered again from the stored frame under a ledger
  reservation, the same bytes (`derived.restore_frame_file`). The digest names the bytes, so the 302 is cacheable:
  `Cache-Control: public, max-age=<n>`, `n` the whole seconds until the signed URL expires
  less 60 (`_LINK_CACHE_MARGIN`), and for a frame in the working tier no more than the seconds
  until its `held_until`; `no-store` when `n` would be under 60, as on every refusal. A pair
  taken down thus stays reachable from a cache for at most `n` seconds.
- `GET /api/datasets/derived/{ops_id}/{ocv}/file?format=&bundle=&layout=` answers the frame's rows as
  a file (`derived.render_derived_file`), 200 with the bytes and a `Content-Disposition`
  naming the download, gzip-encoded for a client that accepts gzip when it is a CSV file of
  at least 1,024 bytes (`_HeldFileResponse`). The query is the dataset file selector's (`doors.files.selector_options`)
  with its defaults, a CSV bundle. A derived frame has one layout, the frame's, so `layout`
  takes only `frame`.

A ref's derived member gives both paths, as its `spec.spec_id` and `content_version` are the path
segments, so a client derives the paths from the ref and `POST /api/datasets/analysis` answers no
path of its own. Reading the frame on its datasets' newest versions is `POST /api/datasets/analysis` with
the derived root as the whole tree, `{"tree": {"spec_id": ops_id, "content_version": ocv},
"latest": true}`, which computes the stored recipe again under its own ids.

The manifest binds the `datasets.snapshot` registry endpoint, as a dataset version's manifest
does, and answers its codes (`snapshot_not_found`, `snapshot_revoked`, `artifact_expired`). The
file and the digest link bind `datasets.files`, whose writer refusals the file also answers
(`excel_limit`, `parquet_size_bound`). All three admit every caller. The manifest and the
link read and sign on the read executor, and a file renders on the work executor under a
ledger reservation that, once the render ends, keeps the bytes the send holds until the
file is sent, and is given back when no slice is accepted for
`DATASETS_DERIVED_SEND_STALL_SECONDS` (`_HeldFileResponse`). `POST /api/datasets/analysis` with `include: ["manifest"]` embeds the
manifest this door answers (`derived_manifest_model`).
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import zlib
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal
from urllib.parse import parse_qs, urlsplit

from fastapi import APIRouter, Path, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from starlette.types import Message, Receive, Scope, Send

from artifact_store import ArtifactSigningError, Tier
from artifact_store.inventory import InventoryBatch
from artifact_store.signing import SIGNED_URL_REUSE_WINDOW
from code_index.query import CodeIndex
from dataset_store.snapshot import (
    ArtifactNotFound,
    ServableVersion,
    SnapshotNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
    read_servable_version,
    stamped_reader,
)

# Register the route converter before building routes.
from datasets_api import (
    pricing,
    routing,  # noqa: F401
)
from datasets_api.admission import bounded_materialise_slot
from datasets_api.analysis import derived_facts_stamp, overlapping_reporters
from datasets_api.artifact_delivery import artifact_content_disposition
from datasets_api.backpressure import Backpressure
from datasets_api.codes_snapshot import ArtifactExpired, SnapshotSigningFailed
from datasets_api.config import DOWNLOAD_SIGNED_URL_TTL
from datasets_api.current import DefinitionDeps
from datasets_api.delivery import record_derived_file, record_derived_manifest, record_file
from datasets_api.deps import Deps, DepsCell
from datasets_api.derived import (
    DerivedFile,
    DerivedFrameSource,
    DerivedReads,
    link_frame_file,
    locate_derived_frame,
    manifest_body,
    read_derived_manifest,
    recipe_citation,
    render_derived_file,
    restore_frame_file,
)
from datasets_api.doors.definition import _run_retrieval, _sdmx_deadline, request_definition_deps
from datasets_api.doors.files import (
    REDIRECT_RESPONSE,
    SELECTOR_QUERY_PARAMETERS,
    ResolvedLink,
    _renew,
    classify_files_exception,
    selector_options,
    signed_download_url,
)
from datasets_api.doors.mint_errors import MintBackpressure
from datasets_api.doors.publish import PUBLISH_MAX_ROWS
from datasets_api.headers import ARTIFACT_TIER_HEADER, no_store_headers
from datasets_api.ledger import HandedBytes, hand_over_held
from datasets_api.manifest_models import (
    CitationModel,
    MoveFactsWire,
    PartyTotalsLeftOutModel,
    RetentionModel,
    WarningModel,
)
from datasets_api.mint_models import MintOptions
from datasets_api.move_facts import serving_facts_stamp
from datasets_api.publish_models import RecipeAnchor, RecipeDroppedSeries
from datasets_api.query_options import QueryOptionsInvalid
from datasets_api.recipe_store import RecipeReader
from datasets_api.refusals import classify_datasets_refusal
from datasets_api.retention import version_retention
from datasets_api.timings import door_call, run_with_timings
from datasets_api.versions import ArtifactRecord
from dfo_platform.cloud_logging import JSON_FIELDS_ATTR
from dfo_platform.compression import COMPRESS_LEVEL, MINIMUM_SIZE
from dfo_platform.doors import DoorContribution, path_registry_endpoints
from dfo_platform.static_response import accepts_gzip
from materialise.bundle_naming import bare_file_name, sources_slug
from materialise.errors import OverCeilingError
from materialise.formats import ExcelIllegalCharacterError, ExcelLimitError, ParquetSizeBoundError

logger = logging.getLogger(__name__)

MANIFEST_PATH = "/api/datasets/derived/{id:dfo_derived_id}/{content_version}"
FILE_PATH = "/api/datasets/derived/{id:dfo_derived_id}/{content_version}/file"
LINK_PATH = "/api/datasets/derived/{id:dfo_derived_id}/{content_version}/files/{digest}"
# The characters of the `ocv_` version a download name carries, as `derived` names its files.
_TAG_LENGTH = 6

# What a cached redirect keeps of its signed URL's life, so a client that follows it from a
# cache reaches storage before the URL expires. A redirect left with less carries `no-store`.
_LINK_CACHE_MARGIN = timedelta(seconds=60)


class DerivedBackpressure(Backpressure):
    """A full read or work executor maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    detail = "the derived door is at its concurrent-call capacity right now; retry"


class DerivedRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1, 2] = Field(
        description=(
            "the stored recipe's schema version: 2 for a recipe in the canonical form the "
            "analysis route stores, 1 for one in the form its writer sent"
        )
    )
    normal_form_hash: str = Field(
        description="the hash of the recipe in its canonical form; equal recipes share it"
    )
    replay_key: str = Field(
        description="the key under which the computed frame is stored; the same recipe over "
        "the same versions gives the same key"
    )
    execution_identity: str = Field(
        description="the engine, frame grammar and reduction policy versions that computed "
        "the frame, joined with `|`"
    )
    tree: dict[str, JsonValue] = Field(description="the recipe's op-spec tree")
    roots: list[JsonValue] = Field(description="how the recipe read each root dataset")
    frozen: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "on a schema version 1 recipe its owner accepted as never computed again, the "
            "reason the migration left it at that version; the analysis route then refuses to "
            "compute it again with recipe_frozen. Absent on every other recipe"
        ),
    )


class DerivedManifestRoot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(description="the dataset id of the root")
    content_version: str = Field(description="the dataset version the root read")
    rendering: dict[str, JsonValue] = Field(
        description="the options the root's frame was read with, as the recipe records them: "
        "`columns`, `groupby` and `without_party_totals`"
    )
    party_totals_left_out: list[PartyTotalsLeftOutModel] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "the group totals this root version's read left out, its manifest's "
            "`trace.party_totals_left_out` entries. Absent when the read left none out. A ref "
            "root never carries it"
        ),
    )


class DerivedManifest(BaseModel):
    """What a client builds a derived Dataset from. See the module docstring."""

    model_config = ConfigDict(extra="forbid")

    spec_id: str = Field(
        pattern=r"^ops_[0-9a-f]{32}$",
        description="the derived frame's id, `ops_` and 32 lowercase hexadecimal digits",
    )
    content_version: str = Field(
        pattern=r"^ocv_[0-9a-f]{32}$",
        description="the frame's content version, `ocv_` and 32 lowercase hexadecimal digits",
    )
    retention: RetentionModel = Field(
        description="how long the frame can still be fetched: whether it is pinned and, when "
        "it is not, when its working-tier hold ends"
    )
    citation: CitationModel = Field(description="the sources of every root, each once")
    recipe: DerivedRecipe | None = Field(description="null for a frame stored without a recipe")
    roots: list[DerivedManifestRoot] = Field(description="each root dataset version once, in order")
    resolved_periods: list[dict[str, JsonValue]] = Field(
        description="each period the recipe states relative to the latest, with its period"
    )
    anchor: RecipeAnchor | None = Field(
        description="the latest period of the rolling anchor and the series without a row at it"
    )
    left_out: list[RecipeDroppedSeries] | None = Field(
        description=(
            "every series a step of the recipe dropped for a data gap, step by step; null for a "
            "recipe stored without them"
        )
    )
    left_out_complete: bool | None = Field(
        description="false when the steps dropped more series than `left_out` lists"
    )
    move_facts: MoveFactsWire | None = Field(
        description="the facts that guard analysis calls over this frame "
        "(`manifest_models.MoveFactsModel`), stored with the frame's file by the last analysis "
        "run that computed it. Null when no run computing it under the serving code index, "
        "answer format and engine stored them, as for a frame a client published, when that "
        "run's result stated none, when the stored record is one this build cannot read, and "
        "when the pair serves no frame file"
    )
    warnings: list[WarningModel] = Field(
        default_factory=list,
        description=(
            "the warnings Analysis runs of the recipe raised (`reporters_summed`) under an "
            "overlap policy this request serves: the store keeps a run's warnings beside the "
            "recipe, which is written once, under the reporters the run's code index declared "
            "overlapping, and a stored row is read when those reporters are all among the ones "
            "this request's code index declares. Empty when no such run warned, for a frame "
            "stored without a recipe, and for a frame a client published before any run warned. "
            "The stored Analysis answer of the same request reads the same rule, so the two "
            "agree"
        ),
    )


def derived_reads(current: Deps) -> DerivedReads:
    """The stores a derived read reads, from the surface's `Deps`."""
    stamp = serving_facts_stamp(current.code_index)
    return DerivedReads(
        # Stamped here whether or not `current` is served (`Deps.serving`).
        snapshot_reader=stamped_reader(current.snapshot_reader, stamp),
        artifact_store=current.artifact_store,
        recipe_reader=current.recipe_store,
        facts_stamp=derived_facts_stamp(stamp),
        version_writer=current.version_writer,
        now=current.now,
        frame1_max_bytes=current.settings.frame1_decode_max_bytes,
    )


def derived_manifest_model(
    *,
    id: str,
    content_version: str,
    current: Deps,
    code_index: CodeIndex,
    read_facts: bool = True,
) -> DerivedManifest:
    """The `DerivedManifest` `GET /api/datasets/derived/{id}/{content_version}` answers, read
    now under the overlap policy of `code_index`, the request's code index, validated once, for
    a caller that dumps it inside its own body. With `read_facts` false its `move_facts` is
    left unread, null, for a caller that states a record it read.

    Raises:
        SnapshotNotFound, SnapshotRevoked, ArtifactExpired: As `read_derived_manifest` does.
    """
    facts = read_derived_manifest(
        spec_id=id,
        content_version=content_version,
        reads=derived_reads(current),
        site=current.settings.site,
        serving_policy=overlapping_reporters(code_index),
        read_facts=read_facts,
    )
    return DerivedManifest.model_validate(manifest_body(facts))


def derived_manifest(*, id: str, content_version: str, current: Deps) -> dict[str, Any]:
    """The body `GET /api/datasets/derived/{id}/{content_version}` answers, read now.

    Raises:
        SnapshotNotFound, SnapshotRevoked, ArtifactExpired: As `read_derived_manifest` does.
    """
    return derived_manifest_model(
        id=id, content_version=content_version, current=current, code_index=current.code_index
    ).model_dump(mode="json")


def derived_file[T](
    *,
    id: str,
    content_version: str,
    options: MintOptions,
    current: Deps,
    deadline: float,
    then: Callable[[DerivedFile], T],
) -> T:
    """What `then` makes of the derived frame's file in `options` (`derived.render_derived_file`),
    rendered and handed over under one ledger reservation priced by its format at the most rows
    a derived frame holds (`pricing.derived_render`), whose wait `deadline` bounds. The frame
    is located first (`derived.locate_derived_frame`), so the refusals its record decides and
    the reads of its recipe and citation come before the reservation, which then waits on the
    store alone. Nothing here binds the file, so the reservation is given back with
    its bytes freed once `then` keeps none. A `then` that keeps the file hands the reservation
    over with it (`ledger.hand_over_held`), and the code holding handed bytes writes no record
    (`pricing`, rule 7).

    The render stores through a deferred view of the artifact store. A render that stored the
    frame file again, its stored copy gone, drops the file and ends its reservation, so the
    file is inventoried and linked holding nothing and before any hand-over
    (`derived.link_frame_file`). The frame is then located again, now listing that file, and
    rendered again under a reservation of its own, which reads the file stored and hands it to
    `then`."""
    reads = derived_reads(current)
    source = locate_derived_frame(spec_id=id, content_version=content_version, reads=reads)
    batch = InventoryBatch()
    made = _rendered_file(
        source,
        options=options,
        current=current,
        reads=replace(reads, artifact_store=reads.artifact_store.deferred(batch)),
        deadline=deadline,
        then=functools.partial(_unless_stored_again, then=then),
    )
    if not isinstance(made, _StoredAgain):
        return made
    link_frame_file(made.record, batch, spec_id=id, content_version=content_version, reads=reads)
    source = locate_derived_frame(spec_id=id, content_version=content_version, reads=reads)
    return _rendered_file(
        source,
        options=options,
        current=current,
        reads=replace(reads, artifact_store=reads.artifact_store.deferred(InventoryBatch())),
        deadline=deadline,
        then=functools.partial(_served_unlinked, then=then),
    )


@dataclass(frozen=True)
class _StoredAgain:
    """The frame file a derived render stored again (`DerivedFile.stored_again`), to link
    once its reservation has ended."""

    record: ArtifactRecord


def _unless_stored_again[T](
    file: DerivedFile, *, then: Callable[[DerivedFile], T]
) -> T | _StoredAgain:
    """What `then` makes of `file`, or the frame file its render stored again, `file` left
    to be freed with `then` never called."""
    if file.stored_again is not None:
        return _StoredAgain(file.stored_again)
    return then(file)


def _served_unlinked[T](file: DerivedFile, *, then: Callable[[DerivedFile], T]) -> T:
    """What `then` makes of `file`, a render of a frame whose file was linked before it. A
    render that stored the file again all the same, as when that link failed, leaves it
    unlinked, since the code that hands the file over writes no record."""
    if file.stored_again is not None:
        logger.warning(
            "The frame file %s was stored again after its link and is served unlinked",
            file.stored_again.artifact_digest,
        )
    return then(file)


def _rendered_file[T](
    source: DerivedFrameSource,
    *,
    options: MintOptions,
    current: Deps,
    reads: DerivedReads,
    deadline: float,
    then: Callable[[DerivedFile], T],
) -> T:
    """What `then` makes of the file `source` renders in `options`, through `reads`, under
    one reservation (`derived_file`)."""
    with bounded_materialise_slot(
        current.materialise_ledger,
        charge=pricing.derived_render(
            format=options.format,
            bundle=options.bundle,
            max_rows=PUBLISH_MAX_ROWS,
            ledger=current.materialise_ledger,
        ),
        wait_seconds=current.settings.materialise_wait_seconds,
        deadline=deadline,
    ):
        file = render_derived_file(
            source,
            options=options,
            reads=reads,
            site=current.settings.site,
            code_index=current.code_index,
        )
        made = then(file)
        del file
    return made


def _read_link(
    *, id: str, content_version: str, digest: str, deps: Deps | DefinitionDeps
) -> ServableVersion:
    """The derived version the link names, with the digest checked linked to it in the same
    transaction. A digest it no longer links, though this deployment stored its bytes, is one a
    re-render replaced, and refuses `ArtifactExpired`.

    Raises:
        SnapshotNotFound, SnapshotRevoked, ArtifactNotFound, ArtifactExpired.
    """
    try:
        return read_servable_version(
            deps.snapshot_reader,
            subject_id=id,
            content_version=content_version,
            artifact_digest=digest,
            now=deps.now(),
        )
    except ArtifactNotFound:
        if deps.snapshot_reader.artifact_inventoried(digest):
            raise ArtifactExpired(id=id, content_version=content_version) from None
        raise


def _signed_expiry(url: str, *, now: datetime) -> datetime:
    """When the signed `url` expires: its V4 `X-Goog-Date` plus `X-Goog-Expires`, else, for a
    URL that states neither, as a local stack's, the earliest a reused signature expires."""
    query = parse_qs(urlsplit(url).query)
    signed, expires = query.get("X-Goog-Date"), query.get("X-Goog-Expires")
    if signed and expires:
        try:
            start = datetime.strptime(signed[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
            return start + timedelta(seconds=int(expires[0]))
        except ValueError:
            pass
    return now + DOWNLOAD_SIGNED_URL_TTL - SIGNED_URL_REUSE_WINDOW


def link_cache_control(url: str, *, now: datetime, held_until: datetime | None) -> str:
    """The `Cache-Control` of a derived link's redirect to `url`: `public, max-age=<n>`, `n`
    the whole seconds until the URL expires less `_LINK_CACHE_MARGIN`, no later than
    `held_until` for a working-tier frame, and `no-store` when `n` is under the margin."""
    until = _signed_expiry(url, now=now) - _LINK_CACHE_MARGIN
    if held_until is not None:
        until = min(until, held_until)
    seconds = int((until - now).total_seconds())
    if seconds < _LINK_CACHE_MARGIN.total_seconds():
        return "no-store"
    return f"public, max-age={seconds}"


def _signed_link(
    location: StoredArtifactLocation,
    *,
    stored: ServableVersion,
    deps: Deps | DefinitionDeps,
    recipes: RecipeReader,
) -> ResolvedLink:
    """The signed URL and tier of the derived version's file at `location`, recorded as the
    call's delivery (`delivery.record_file`). The download is named from the sources the
    recipe's roots cite and the date the file's location was stored, read from records alone.
    `GET .../file?format=parquet` names the same bytes from the sources in the frame's
    `provenance` column and the date the stored frame was stored, so the two names differ when
    a cited source contributes no row or the file was stored again later."""
    spec_id, content_version = stored.version.subject_id, stored.version.content_version
    record = recipes.read_recipe(spec_id=spec_id, content_version=content_version)
    citation = recipe_citation(deps.snapshot_reader, record)
    created = location.created_at
    prepared = created if created.tzinfo is not None else created.replace(tzinfo=UTC)
    file_name = bare_file_name(
        slug=sources_slug([source.label for source in citation.sources]),
        prepared=prepared.date(),
        tag=content_version.removeprefix("ocv_")[:_TAG_LENGTH],
        extension="parquet",
    )
    record_file(stored.version, location)
    return ResolvedLink(
        url=signed_download_url(
            location.artifact_digest,
            tier=Tier(location.tier),
            bucket=location.bucket,
            object_name=location.object_name,
            media_type=location.media_type,
            file_name=file_name,
            artifact_store=deps.artifact_store,
        ),
        tier=Tier(location.tier),
    )


def _cacheable(
    link: ResolvedLink, *, id: str, content_version: str, deps: Deps | DefinitionDeps
) -> tuple[ResolvedLink, str]:
    """`link` with the `Cache-Control` its redirect carries (`link_cache_control`), capped by
    the derived frame's retention (`retention.version_retention`)."""
    now = deps.now()
    retention = version_retention(
        deps.snapshot_reader, subject_id=id, content_version=content_version, now=now
    )
    held_until = None if retention.pinned else retention.held_until
    return link, link_cache_control(link.url, now=now, held_until=held_until)


def resolve_derived_link(
    *, id: str, content_version: str, digest: str, deps: Deps
) -> tuple[ResolvedLink, str] | None:
    """The signed URL, tier and `Cache-Control` a servable derived link redirects with, or
    `None` when the digest's location is past working retention and renews first
    (`renew_derived_link`).

    Raises:
        As `_read_link`, before any signing.
    """
    stored = _read_link(id=id, content_version=content_version, digest=digest, deps=deps)
    location = stored.servable_digest(digest)
    if location is None:
        return None
    link = _signed_link(location, stored=stored, deps=deps, recipes=deps.recipe_store)
    return _cacheable(link, id=id, content_version=content_version, deps=deps)


def renew_derived_link(
    *, id: str, content_version: str, digest: str, deps: DefinitionDeps, current: Deps
) -> tuple[ResolvedLink, str]:
    """Renew the digest's object, then resolve the link as `resolve_derived_link` does. The
    object renews when it survives (`files._renew`), else the frame file is rendered again from
    the stored frame (`derived.restore_frame_file`) under a ledger reservation, through a
    deferred view of the artifact store, and the same bytes are inventoried and linked once the
    reservation ends (`derived.link_frame_file`). A digest still not servable refuses
    `ArtifactExpired`.

    Raises:
        As `_read_link`; `ArtifactExpired` as above or when the stored frame is gone too.
    """
    stored = _read_link(id=id, content_version=content_version, digest=digest, deps=deps)
    if stored.servable_digest(digest) is None:
        clicked = next(loc for loc in stored.aged_out if loc.artifact_digest == digest)
        if not _renew(clicked, deps=deps):
            reads = derived_reads(current)
            source = locate_derived_frame(spec_id=id, content_version=content_version, reads=reads)
            batch = InventoryBatch()
            deferred = replace(reads, artifact_store=reads.artifact_store.deferred(batch))
            with bounded_materialise_slot(
                deps.materialise_ledger,
                charge=pricing.derived_render(
                    format="parquet",
                    bundle=False,
                    max_rows=PUBLISH_MAX_ROWS,
                    ledger=deps.materialise_ledger,
                ),
                wait_seconds=deps.settings.materialise_wait_seconds,
                deadline=deps.deadline,
            ):
                stored_again = restore_frame_file(
                    source, reads=deferred, site=current.settings.site
                )
            link_frame_file(
                stored_again, batch, spec_id=id, content_version=content_version, reads=reads
            )
        stored = _read_link(id=id, content_version=content_version, digest=digest, deps=deps)
    location = stored.servable_digest(digest)
    if location is None:
        raise ArtifactExpired(id=id, content_version=content_version)
    link = _signed_link(location, stored=stored, deps=deps, recipes=current.recipe_store)
    return _cacheable(link, id=id, content_version=content_version, deps=deps)


_ID_PATH = Path(
    description="the id of the derived frame: `ops_` and 32 lowercase hexadecimal digits"
)
_CONTENT_VERSION_PATH = Path(
    description="the frame's content version: `ocv_` and 32 lowercase hexadecimal digits"
)
_DIGEST_PATH = Path(
    description="the digest of the frame's file, as the `artifact.digest` of the frame's ref "
    "names it"
)


class _DerivedRoutes:
    """The three handlers over the surface's dependency cell."""

    def __init__(self, cell: DepsCell) -> None:
        self._cell = cell

    async def get_derived(
        self,
        id: Annotated[str, _ID_PATH],
        content_version: Annotated[str, _CONTENT_VERSION_PATH],
    ) -> JSONResponse:
        """A derived frame's retention, recipe, roots, citation, resolved periods and the
        series its steps left out for missing data."""
        current = self._cell.get()
        with door_call("derived", logger=logger, delivers=True) as call:
            body = await current.read_executor.run(
                functools.partial(
                    run_with_timings,
                    derived_manifest,
                    call.timings,
                    id=id,
                    content_version=content_version,
                    current=current,
                ),
                refuse=DerivedBackpressure,
            )
            record_derived_manifest(spec_id=id, content_version=content_version)
        return call.delivered(
            JSONResponse(body, headers=no_store_headers(server_timing=call.server_timing))
        )

    async def get_derived_link(
        self,
        id: Annotated[str, _ID_PATH],
        content_version: Annotated[str, _CONTENT_VERSION_PATH],
        digest: Annotated[str, _DIGEST_PATH],
    ) -> RedirectResponse:
        """Redirect to the derived member's file its ref names by digest, cacheable for as
        long as the signed URL and the frame's hold allow."""
        current = self._cell.get()
        with door_call("derived_files", logger=logger, delivers=True) as call:
            resolved = await current.read_executor.run(
                functools.partial(
                    run_with_timings,
                    resolve_derived_link,
                    call.timings,
                    id=id,
                    content_version=content_version,
                    digest=digest,
                    deps=current,
                ),
                refuse=DerivedBackpressure,
            )
            if resolved is None:
                resolved = await _run_retrieval(
                    current.work_executor,
                    renew_derived_link,
                    deps=request_definition_deps(current),
                    timings=call.timings,
                    refuse=DerivedBackpressure,
                    id=id,
                    content_version=content_version,
                    digest=digest,
                    current=current,
                )
        link, cache_control = resolved
        return call.delivered(
            RedirectResponse(
                link.url,
                status_code=302,
                headers={
                    **no_store_headers(server_timing=call.server_timing),
                    "cache-control": cache_control,
                    ARTIFACT_TIER_HEADER: link.tier.value,
                },
            )
        )

    async def get_derived_file(
        self,
        id: Annotated[str, _ID_PATH],
        content_version: Annotated[str, _CONTENT_VERSION_PATH],
        request: Request,
    ) -> Response:
        """The derived frame's rows as a file in the format and bundle the query names."""
        options = selector_options(request.query_params.multi_items())
        accept_encoding = ", ".join(request.headers.getlist("accept-encoding"))
        current = self._cell.get()
        with door_call("derived_file", logger=logger, delivers=True) as call:
            rendered, release = await current.work_executor.run(
                functools.partial(
                    run_with_timings,
                    derived_file,
                    call.timings,
                    id=id,
                    content_version=content_version,
                    options=options,
                    current=current,
                    deadline=_sdmx_deadline(current.settings.definition_timeout_seconds),
                    then=functools.partial(_handed_to_send, accept_encoding=accept_encoding),
                ),
                refuse=DerivedBackpressure,
            )
            try:
                record_derived_file(spec_id=id, content_version=content_version, file=rendered)
            except BaseException:
                release()
                raise
        disposition = artifact_content_disposition(rendered.file_name)
        return call.delivered(
            _HeldFileResponse(
                rendered,
                release=release,
                headers={
                    **no_store_headers(server_timing=call.server_timing),
                    "Content-Disposition": disposition,
                },
                accept_encoding=accept_encoding,
                stall_seconds=current.settings.derived_send_stall_seconds,
            )
        )


# The bytes of a derived file handed to the server at once (`_HeldFileResponse`).
_SEND_CHUNK_BYTES = 1 << 20

# The smallest derived file sent gzip-encoded, as the platform's gzip layer judges a body.
_GZIP_MINIMUM_BYTES = MINIMUM_SIZE

SEND_STALLED = "datasets_derived_send_stalled"
"""The event of the line a derived file's send logs when it is cut off for want of a slice
accepted in time (`_HeldFileResponse`)."""

SEND_CUT_OFF = "datasets_derived_send_cut_off"
"""The event of the line a derived file's send logs when a release swap cuts it off
(`_HeldFileResponse`, `ledger.HandedBytes.on_cut_off`)."""


class _SendStalled(Exception):
    """The server accepted no message of a derived file's send within its stall deadline, or a
    release swap cut the send off."""


# The most bytes a gzip-encoded send's chunks (`_chunks`) hold beside the file, measured with
# tracemalloc over incompressible 1 MiB slices at `COMPRESS_LEVEL`, the consumer keeping each
# chunk until the next arrives: 3,784,499 bytes. They are the zlib state (268,384 bytes), the
# compressed slice the consumer holds while the next is compressed, and the output blocks the
# compress call fills and joins into the next. Rounded up to 3.75 MiB.
_GZIP_STREAM_BYTES = 3_932_160

# What an identity send's chunks hold beside the file and their two slices: the generator's
# and the slice objects' own few hundred bytes, rounded up.
_STREAM_OVERHEAD_BYTES = 64 * 1024


def _stream_bytes(*, gzip: bool) -> int:
    """The most bytes `_chunks` holds beside the file: `_GZIP_STREAM_BYTES` when it
    compresses, else two slices, the one the consumer still holds and the next one cut, and
    `_STREAM_OVERHEAD_BYTES`. `test_exports` measures both again."""
    if gzip:
        return _GZIP_STREAM_BYTES
    return 2 * _SEND_CHUNK_BYTES + _STREAM_OVERHEAD_BYTES


def _send_bytes(file: DerivedFile, *, accept_encoding: str) -> int:
    """The bytes the send of `file` to a request that sent `accept_encoding` holds: the file,
    what its chunks hold beside it (`_stream_bytes`, gzip-encoded as `_gzips` decides), and one
    slice the server holds."""
    gzip = bool(_gzips(file, accept_encoding=accept_encoding))
    return len(file.data) + _stream_bytes(gzip=gzip) + _SEND_CHUNK_BYTES


def _handed_to_send(file: DerivedFile, *, accept_encoding: str) -> tuple[DerivedFile, HandedBytes]:
    """`file` and what gives back the ledger reservation its render holds, handed over to the
    send (`ledger.hand_over_held`) once the render ends: it keeps the bytes the send holds
    (`_send_bytes`) and gives the rest back now, so a client that reads slowly holds what the
    send holds and no ledger holder."""
    keep = _send_bytes(file, accept_encoding=accept_encoding)
    return file, hand_over_held(file, keep=keep)


def _gzips(file: DerivedFile, *, accept_encoding: str) -> bool | None:
    """Whether `file` leaves gzip-encoded for a request that sent `accept_encoding`: `None`
    for a file the platform's gzip layer would never encode, a zip bundle, an Excel or a
    Parquet file, else whether the client accepts gzip and the file holds at least
    `_GZIP_MINIMUM_BYTES`. A CSV file that could leave encoded names `Accept-Encoding` in
    `Vary` either way."""
    if file.media_type.split(";", 1)[0].strip().lower() != "text/csv":
        return None
    return accepts_gzip(accept_encoding) and len(file.data) >= _GZIP_MINIMUM_BYTES


async def _chunks(file: DerivedFile, *, gzip: bool) -> AsyncIterator[bytes]:
    """`file`'s bytes in slices of `_SEND_CHUNK_BYTES`, each compressed by one gzip stream
    (`COMPRESS_LEVEL`) when `gzip`, from a view of the file, so cutting a slice to compress
    copies nothing. An identity slice is a copy, so a layer that keeps a chunk keeps that slice
    and never the file. The generator holds `file` alone, so the file is freed once it ends or
    is closed."""
    data = file.data
    stream = zlib.compressobj(COMPRESS_LEVEL, zlib.DEFLATED, 31) if gzip else None
    if stream is None:
        for start in range(0, len(data), _SEND_CHUNK_BYTES):
            yield data[start : start + _SEND_CHUNK_BYTES]
        return
    view = memoryview(data)
    for start in range(0, len(view), _SEND_CHUNK_BYTES):
        if compressed := stream.compress(view[start : start + _SEND_CHUNK_BYTES]):
            yield compressed
    yield stream.flush()


class _HeldFileResponse(StreamingResponse):
    """A derived file sent in slices of `_SEND_CHUNK_BYTES` under the ledger reservation its
    render took, handed over and shrunk to what the send holds (`_send_bytes`): the file, the
    chunks being cut or compressed, and one slice the server holds. A CSV file whose client
    accepts gzip leaves gzip-encoded slice by slice (`_gzips`), with no `Content-Length`. Any
    other file leaves with its `Content-Length`. The file lives in the body's generator alone, and the
    reservation is given back as the file is freed: when the send ends, whether it completed,
    failed or the client left, and a response never sent gives it back once it is freed.

    Each message waits at most `stall_seconds` for the server to accept it. A send that waits
    longer is cut off: it logs one `SEND_STALLED` warning, stops without completing the
    response, so the server closes the connection, and gives the bytes back. A release swap
    cuts the send off at once the same way, whatever its client reads, logging `SEND_CUT_OFF`
    (`ledger.ByteLedger.exclusive`), so the swap never waits on a client."""

    def __init__(
        self,
        file: DerivedFile,
        *,
        release: HandedBytes,
        headers: dict[str, str],
        accept_encoding: str,
        stall_seconds: float,
    ) -> None:
        gzip = _gzips(file, accept_encoding=accept_encoding)
        encoding = {"content-encoding": "gzip"} if gzip else {"content-length": str(len(file.data))}
        vary = {} if gzip is None else {"vary": "Accept-Encoding"}
        super().__init__(
            _chunks(file, gzip=bool(gzip)),
            media_type=file.media_type,
            headers={**headers, **encoding, **vary},
        )
        self._release = release
        self._stall_seconds = stall_seconds
        self._file_bytes = len(file.data)

    async def stream_response(self, send: Send) -> None:
        sent = 0
        loop = asyncio.get_running_loop()
        cut = False
        waiting: asyncio.Timeout | None = None

        def cut_now() -> None:
            nonlocal cut
            cut = True
            if waiting is not None:
                waiting.reschedule(loop.time())

        def cut_off() -> None:
            # The swap's thread calls this; a loop that closed has ended the send already.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(cut_now)

        async def accepted(message: Message) -> None:
            nonlocal sent, waiting
            if cut:
                raise _SendStalled()
            try:
                async with asyncio.timeout(self._stall_seconds) as deadline:
                    waiting = deadline
                    await send(message)
            except TimeoutError:
                if deadline.expired():
                    raise _SendStalled() from None
                raise
            finally:
                waiting = None
            sent += len(message.get("body", b""))

        self._release.on_cut_off(cut_off)
        try:
            await super().stream_response(accepted)
        except _SendStalled:
            event, what = (
                (SEND_CUT_OFF, "cut off by a release swap")
                if cut
                else (
                    SEND_STALLED,
                    "stalled",
                )
            )
            logger.warning(
                "derived file send %s after %d bytes",
                what,
                sent,
                extra={
                    JSON_FIELDS_ATTR: {
                        "event": event,
                        "sent_bytes": sent,
                        "file_bytes": self._file_bytes,
                        "stall_seconds": self._stall_seconds,
                    }
                },
            )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            body = self.body_iterator
            if isinstance(body, AsyncGenerator):
                await body.aclose()
            self._release()


def build_derived_door(*, deps: DepsCell) -> DoorContribution:
    """The manifest route of a derived frame, on the `datasets.snapshot` endpoint."""
    router = APIRouter()
    router.add_api_route(
        MANIFEST_PATH,
        _DerivedRoutes(deps).get_derived,
        methods=["GET"],
        name="get_derived",
        response_model=DerivedManifest,
        summary="Get a derived frame's manifest",
        description=(
            "Return the manifest of a frame that `POST /api/datasets/analysis` stored: how "
            "long the frame is kept, the recipe that computed it, the dataset versions it "
            "read, the citation of their sources, the periods the recipe resolved, the series "
            "its steps dropped for a data gap, and the facts that guard later analysis calls "
            "over the frame. Build the path from the member of the analysis answer's `ref`: "
            "its `spec.spec_id` and `content_version`.\n\n"
            "To compute the frame again on the datasets' newest versions, send the derived "
            "root as the whole tree to `POST /api/datasets/analysis` with `latest` set to "
            "`true`. An unknown pair answers `404` with code `snapshot_not_found`, a pair "
            "taken down `410` with code `snapshot_revoked`, and a frame whose files have "
            "expired `410` with code `artifact_expired`. A full service answers `503` with "
            "code `service_unavailable`, which a client can retry."
        ),
        response_description="The derived frame's manifest.",
    )
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(router, {MANIFEST_PATH: "datasets.snapshot"}),
        classify=classify_datasets_refusal,
        exception_types=(
            SnapshotNotFound,
            SnapshotRevoked,
            ArtifactExpired,
            DerivedBackpressure,
        ),
        endpoint_exemplars={
            "datasets.snapshot": (
                SnapshotNotFound(id="ops_exemplar", content_version="ocv_exemplar"),
                SnapshotRevoked(id="ops_exemplar", content_version="ocv_exemplar", reason=None),
                ArtifactExpired(id="ops_exemplar", content_version="ocv_exemplar"),
                DerivedBackpressure(),
            )
        },
    )


_BINARY = {"type": "string", "format": "binary"}

# `OverCeilingError` is a stored frame1 document past the decode bound.
_FILE_EXCEPTION_TYPES: tuple[type[Exception], ...] = (
    ExcelLimitError,
    ExcelIllegalCharacterError,
    ParquetSizeBoundError,
    OverCeilingError,
)


def build_derived_files_door(*, deps: DepsCell) -> DoorContribution:
    """The file route and the digest link of a derived frame, on the `datasets.files`
    endpoint."""
    router = APIRouter()
    routes = _DerivedRoutes(deps)
    router.add_api_route(
        LINK_PATH,
        routes.get_derived_link,
        methods=["GET"],
        name="get_derived_link",
        status_code=302,
        response_class=RedirectResponse,
        responses={302: REDIRECT_RESPONSE},
        summary="Download a derived frame's file",
        description=(
            "Redirect to the file of a derived frame that its ref names by `artifact.digest`. "
            "The `302` answer carries a storage URL signed for at most five minutes, and "
            "`x-dfo-artifact-tier` names the file's tier. Follow the redirect to get the "
            "bytes. The digest names the bytes, so a cache may keep the redirect until shortly "
            "before the signed URL expires.\n\n"
            "Use `GET /api/datasets/derived/{id}/{content_version}/file` to ask for another "
            "format. A file past its working retention renews from the stored copy or from "
            "the stored frame when it can. `404` with code `snapshot_not_found` means the pair "
            "is unknown, `404` with code `artifact_not_found` that the pair never linked the "
            "digest, `410` with code `snapshot_revoked` that the pair is taken down, and "
            "`410` with code `artifact_expired` that a re-render replaced the file or that "
            "its bytes and frame are both gone."
        ),
        response_description="A redirect to the file's bytes.",
    )
    router.add_api_route(
        FILE_PATH,
        routes.get_derived_file,
        methods=["GET"],
        name="get_derived_file",
        response_class=Response,
        responses={
            200: {
                "description": "the file's bytes",
                "content": {"application/octet-stream": {"schema": _BINARY}},
            }
        },
        openapi_extra={"parameters": SELECTOR_QUERY_PARAMETERS},
        summary="Render a derived frame as a file",
        description=(
            "Return the rows of a derived frame as a file, in the format, bundle and layout "
            "the query names. The query keys are `format`, `bundle` and `layout`, with the "
            "defaults a CSV bundle; a derived frame has one layout, so `layout` takes only "
            "`frame`. The answer is `200` with the bytes and a `Content-Disposition` header "
            "that names the download. A CSV of 1,024 bytes or more is gzip-encoded for a "
            "client that accepts gzip.\n\n"
            "Use `GET /api/datasets/derived/{id}/{content_version}/files/{digest}` to follow "
            "the link a ref already holds. A spreadsheet over its sheet limit answers `422` "
            "with code `excel_limit`, and a Parquet file over its size bound answers `422` "
            "with code `parquet_size_bound`. An unknown pair answers `404` with code "
            "`snapshot_not_found`, and a taken-down one `410` with code `snapshot_revoked`."
        ),
        response_description="The frame's rows as a file.",
    )
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(
            router, {FILE_PATH: "datasets.files", LINK_PATH: "datasets.files"}
        ),
        classify=classify_files_exception,
        exception_types=(
            SnapshotNotFound,
            SnapshotRevoked,
            ArtifactNotFound,
            ArtifactExpired,
            QueryOptionsInvalid,
            DerivedBackpressure,
            MintBackpressure,
            SnapshotSigningFailed,
            # Wrapped before classification, but signing can raise it.
            ArtifactSigningError,
            *_FILE_EXCEPTION_TYPES,
        ),
        endpoint_exemplars={
            "datasets.files": (
                SnapshotNotFound(id="ops_exemplar", content_version="ocv_exemplar"),
                SnapshotRevoked(id="ops_exemplar", content_version="ocv_exemplar", reason=None),
                ArtifactNotFound(
                    id="ops_exemplar",
                    content_version="ocv_exemplar",
                    artifact_digest="sha256:exemplar",
                ),
                ArtifactExpired(id="ops_exemplar", content_version="ocv_exemplar"),
                SnapshotSigningFailed(
                    bucket="exemplar-bucket",
                    object_name="sha256:exemplar",
                    digest="sha256:exemplar",
                    error_class_name=None,
                    status_code=None,
                ),
                ArtifactSigningError(
                    bucket="exemplar-bucket",
                    object_name="sha256:exemplar",
                    digest="sha256:exemplar",
                ),
                QueryOptionsInvalid(pointer="/options/exemplar", detail="exemplar"),
                DerivedBackpressure(),
                MintBackpressure(),
                OverCeilingError("exemplar", ceiling_kind="bytes", count=1, cap=1),
                ExcelLimitError("exemplar"),
                ExcelIllegalCharacterError("exemplar", row=0, column=0),
                ParquetSizeBoundError("exemplar"),
            )
        },
    )


__all__ = [
    "DerivedBackpressure",
    "DerivedManifest",
    "build_derived_door",
    "build_derived_files_door",
    "derived_file",
    "derived_manifest",
    "derived_manifest_model",
    "derived_reads",
    "link_cache_control",
    "renew_derived_link",
    "resolve_derived_link",
]
