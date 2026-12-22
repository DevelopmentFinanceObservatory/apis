"""The pin door promotes an artefact to the pinned tier and records a reference
for its caller.

Any caller may pin. A caller with the `pin` grant (`dfo_apis.datasets.admission.principals`), the principal
in `DATASETS_PIN_FIRST_PARTY_PRINCIPAL` sent in the `DATASETS_PRINCIPAL_HEADER` header (default
`x-dfo-principal`), spends only the daily budget below. The website sends that value itself on
its server-side pin call, and nothing in front of this service sets or removes the header. Its
reference and the logs name it by `Principal.label`, a fingerprint of the header value, so the
secret is never stored or logged. Pinning is irreversible on this surface.

Every other caller is an open caller, named by `dfo_data_tools.platform.wire.caller.resolve_caller` before the
pin runs, and its reference names it by its caller key (`ip:<digest>`, the vouched `user:<digest>` of an account, or the vouched `conversation:<digest>` of a Studio conversation). A new pinned copy for an
open caller also spends one unit of the open callers' budget (`DATASETS_PIN_OPEN_DAILY_MAX`,
default 2,000 a UTC day), refusing the daily budget's 503 past it, so open callers
cannot spend the budget the grant's holders draw on, and one unit of the caller's `pin`
limit (`DATASETS_PIN_DAILY_ALLOWANCE`, default 100 a UTC day), refusing 429
`allowance_exhausted` once it is spent. The copy goes through `retention_admission.copy_to_pinned`,
which a share's pins go through too, so they draw on the same budgets. It spends the daily
budget, the open budget and the limit together, so a refusal by one spends none of the
others. A unit on another copy's claim refuses `PinUnitHeld`, retryable 503 with `Retry-After` of
the wait on the claim. A unit stays spent when the copy stands and the reference write then fails,
and stays on the copy's claim when the copy fails with its outcome unknown, until the sweep reads
the pinned object. A repeat pin of an artefact that already has a
pinned copy spends nothing, and a pin whose copy finds the pinned copy already made, by a
concurrent pin of the same artefact or an earlier attempt, or finds the working bytes gone, gives
its units back, so one copy spends one set of units.

The door checks the spec, then the version, its revocation and its base version's, and the
digest's link in one `read_servable_version` transaction, before copying. The path id resolves
to the served ids the registry binds to it, and a version recorded under the posted id itself
pins too (`doors.snapshot.read_under_served_id`). The references name the id the version is
recorded under. A quarantined path id, or a quarantined served id bound to it, refuses
`identity_quarantined`. The reference
write checks revocation again in the same transaction, closing the race during
the copy. Unknown specs and versions, revoked versions, unknown artefacts, and
expired working-tier artefacts retain their distinct refusals. A named artefact whose working
bytes are gone at the copy refuses `ArtifactExpired` as well.

The reference write also uses the version's link lock (`lock_version_links`)
and refuses `ArtifactNotFound` when the version does not link the digest. A
re-render may replace a link whose working copy expired while the copy ran,
before the pinned location existed. The pin then refuses, because snapshot
reads cannot list a pin the version does not link. A re-render that runs after a pin completes
sees the pinned location and keeps the link.

Pinning any artefact of a definition version also retains a frame that serves that version.
The door walks the version's serving frames (`recorded_rendering.serving_frames`) in the order a
render tries them: a raw version's frame. A derived version's (`base_content_version` set: a
groupby collapse or a party-totals cut) derived frame, then its base version's, or its base version's
alone when the record cannot say what its frame has. For each it takes the frame retention
reads (`retention.retained_frame_location`: the servable frame, else the aged one, each its
canonical frame or else its frame1 document), and stops at the first that ends up pinned. It
promotes a working-tier frame to the pinned tier and records the same principal's reference to
it, naming the version the frame is stored under, with the same revocation recheck, on every pin
call, including a repeat pin of an artefact that is already pinned, so a retry or a re-pin heals
a version whose frame is still working-tier. A frame whose bytes are gone is skipped and the walk
moves to the next serving frame. One pinned serving frame keeps the version fetchable in every
format and reporting `retention.pinned`. A version none of whose serving frames survives pins the
named artefact alone. A frame copy spends no budget.

A daily budget bounds the pinned copies this door and the share routes create. Before it copies
a named artefact, the door spends one unit of `DATASETS_PIN_DAILY_MAX` (default 2,500 a UTC day,
`dfo_apis.datasets.admission.allowance`), and refuses 503 `service_unavailable` once the day's budget is
spent, with `retryable: true` and `Retry-After` naming the reset at the next UTC midnight. Each
spend is one conditional upsert, so pins admitted together cannot pass the budget. A
serving-frame copy spends none of it. A reference to an artefact that already has a
pinned copy skips the budget, so a repeat call that repairs a missing reference, or a second
subject sharing the digest, always succeeds.

With `DFO_V2_KEEPING` on (`v2_serving.keeping_enabled`), a pin whose path `content_version` the v1
records do not have under any id the registry serves the path id under, and which is a row of
`datasets.v2_version` for one of those ids (`frame_record.resolve_frame`), keeps that version
(`keeping.keep`) instead of promoting an artefact. The registry check comes first, as for a v1
pin, so an unregistered path id refuses `SpecNotFound` and a quarantined one
`identity_quarantined`. A failed read of the row refuses retryable 503 as a failed spec read
does. The pin keeps with a `pin` holder whose id is the reference's principal: the grant
holder's `Principal.label` or the open caller's key. The website's snapshot shares keep their
version through this route, and the route knows no share id. A keep that copies the version's
files, a new holder's keep of a version with no `kept_at`, spends the units a new pinned copy
spends above (`retention_admission.spend_keep_units`) and refuses as that copy refuses, with no
`hold` placed and nothing copied. A repeat pin by the same holder, or a keep of a version kept
already, spends nothing, as a Presentation pin's keep does (`dfo_apis.presentation.frames.pins`).
A keep writes no artefact reference and walks no serving frame, since it copies every file the
version records. The body's digest must be the SHA-256 of the version's canonical Parquet, named
Parquet or CSV (`_PINNABLE_FORMATS`), else the pin refuses `ArtifactNotFound`, checked against the row the keep locks, so a build that
rewrites the version between the check and the `hold` is checked again. A withdrawn version refuses `SnapshotRevoked`, a version past
its expiry or whose objects have gone refuses `ArtifactExpired`, and a keep whose copy did not
finish refuses the retryable `CopyClaimUnsettled`, which a retry or the `recover` task finishes.
`pinned_at` is when the holder's live `hold` row was written, so a repeat pin answers the same
time. With the setting off, or for any other version, the pin takes the v1 path above.

Pin calls run on the surface's read executor (`dfo_apis.datasets.doors.deps`). Full capacity
returns retryable 503 `PinBackpressure`. Shutdown rejection maps to the same
refusal. A broken executor logs and returns a non-retryable 500.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Body, Request
from fastapi.responses import JSONResponse

from dfo_apis.datasets.admission.allowance import (
    AllowanceExhausted,
    AllowanceKind,
    SharedAllowanceLedger,
)
from dfo_apis.datasets.admission.principals import (
    Grant,
    Principal,
    Principals,
    granted_route_class,
)
from dfo_apis.datasets.admission.retention_admission import (
    CopyClaimUnsettled,
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
    PinUnitHeld,
    copy_to_pinned,
    spend_keep_units,
)
from dfo_apis.datasets.doors import routing  # noqa: F401 -- registers dfo_spec_id before route construction
from dfo_apis.datasets.doors.deps import DepsCell
from dfo_apis.datasets.doors.examples import PIN_BODY, ContentVersionPath, SpecIdPath
from dfo_apis.datasets.render.recorded_rendering import serving_frames
from dfo_apis.datasets.render.retention import retained_frame_location
from dfo_apis.datasets.runtime import v2_serving
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.runtime.timings import door_call, phase, run_with_timings
from dfo_apis.datasets.serving.builds import frame_record, keeping
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps
from dfo_apis.datasets.serving.reads.snapshots import read_under_served_id
from dfo_apis.datasets.versions.storage.reference_store import (
    ARTIFACT_REFERENCE_WRITE_FAILED_MARKER,
    PIN_REFERENCE_KIND,
)
from dfo_apis.datasets.wire.codes.snapshot import (
    ArtifactExpired,
    SpecNotFound,
)
from dfo_apis.datasets.wire.models.pin import PinnedCoordinates, PinRequest, PinResponse
from dfo_apis.datasets.wire.refusals.backpressure import Backpressure
from dfo_apis.datasets.wire.refusals.classify import classify_datasets_refusal
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.clock import Clock
from dfo_apis.stores.dataset_records.snapshot import (
    ArtifactNotFound,
    ArtifactReferenceWriter,
    SnapshotNotFound,
    SnapshotReader,
    SnapshotRevoked,
    read_servable_version,
)
from dfo_apis.stores.specs.errors import (
    IdentityQuarantined,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.stores.specs.reader import SpecReader
from dfo_data_tools.platform.web.doors import DoorContribution, route_registry_endpoints
from dfo_data_tools.platform.wire.caller import (
    Caller,
    CallerHeaderInvalid,
    CallerUnresolved,
    resolve_caller,
)
from dfo_data_tools.platform.wire.problem import ProblemSpec

logger = logging.getLogger(__name__)


class PinBackpressure(Backpressure):
    """A full pin semaphore maps to retryable `service_unavailable` (503)."""

    code = "service_unavailable"

    detail = "the pin door is at its concurrent-write capacity right now; retry"


def classify_pin_exception(exc: BaseException) -> ProblemSpec | None:
    return classify_datasets_refusal(exc)


def pin_artifact(
    *,
    id: str,
    content_version: str,
    artifact_digest: str,
    principal: str,
    spec_reader: SpecReader,
    snapshot_reader: SnapshotReader,
    artifact_store: ArtifactStore,
    reference_writer: ArtifactReferenceWriter,
    allowances: SharedAllowanceLedger,
    now: Clock,
    caller: Caller | None = None,
    keeping_deps: KeepingDeps | None = None,
) -> datetime:
    """Pin an artefact and the first serving frame of the version that ends up pinned, and return
    the named artefact's reference `created_at` as `pinned_at`.

    With `keeping_deps` given and `DFO_V2_KEEPING` on, a version the v1 records do not have
    under the served ids is looked up in `datasets.v2_version` (`frame_record.resolve_frame`)
    and kept (`keep_v2_version`), and nothing below applies to it.

    A new pinned copy first spends one unit of the day's pin budget in `allowances`, and for an
    open caller (`caller` set) one unit of the open callers' budget and one of `caller`'s `pin`
    limit, all together before any copy. A spent budget refuses `PinBudgetExhausted` or
    `OpenPinBudgetExhausted`, a spent limit `AllowanceExhausted`, and a refusal spends none
    of the others. A unit on another copy's claim refuses `PinUnitHeld`. An artefact that
    already has a pinned copy spends nothing, and a copy that finds the pinned bytes already
    stored, or the working bytes gone, gives the units back. Any other copy failure settles by
    the pinned object (`retention_admission.copy_to_pinned`).

    The refusals concern the named artefact alone. A serving frame is retained after the named
    artefact's reference is recorded. The serving frames are walked in order, each the frame the
    version's retention reads at the call's read time (`retention.retained_frame_location`),
    servable or aged, and the walk stops at the first that is pinned already, is the named
    artefact, or is copied now. A missing frame, or one whose bytes are gone, moves the walk on
    and leaves the response unchanged, and a frame whose bytes are gone logs a warning. The
    transactional revocation and link rechecks propagate unlogged. Other reference-write failures are logged and
    re-raised. Pinned copies persist, so a retry attempts only the reference writes.
    """
    read_at = now()
    # The ids the v1 read went through, which the keyed v2 read after a v1 miss matches.
    subject_ids_read: list[str] = [id]

    def read(subject_id: str, subject_ids: tuple[str, ...]):
        subject_ids_read[:] = subject_ids
        return subject_ids, read_servable_version(
            snapshot_reader,
            subject_id=subject_id,
            content_version=content_version,
            artifact_digest=artifact_digest,
            now=read_at,
            revoked_under=subject_ids,
        )

    v2_store = (
        keeping_deps.store if keeping_deps is not None and v2_serving.keeping_enabled() else None
    )
    try:
        found = frame_record.resolve_frame(
            lambda: read_under_served_id(id=id, spec_reader=spec_reader, read=read),
            v2_store,
            version_id=content_version,
            dataset_ids=subject_ids_read,
        )
    except frame_record.V2RecordUnreadable as exc:
        raise _registry_failure(exc) from None
    if isinstance(found, frame_record.V2Frame):
        assert keeping_deps is not None
        return keep_v2_version(
            keeping_deps,
            found,
            dataset_ids=tuple(subject_ids_read),
            artifact_digest=artifact_digest,
            principal=principal,
            allowances=allowances,
            caller=caller,
            now=now,
        )
    subject_ids, stored = found
    subject_id = stored.version.subject_id
    named = stored.servable_digest(artifact_digest)
    if named is None:
        raise ArtifactExpired(id=id, content_version=content_version)

    already_pinned = named.tier == "pinned"
    if not already_pinned:
        try:
            with phase("copy"):
                copy_to_pinned(
                    artifact_store,
                    artifact_digest,
                    source=(named.bucket, named.object_name),
                    allowances=allowances,
                    caller=caller,
                    clock=now,
                )
        except ArtifactNotFoundError as exc:
            # The working copy aged out between the read and the copy.
            raise ArtifactExpired(id=id, content_version=content_version) from exc

    pinned_at = record_pin_reference(
        reference_writer,
        principal=principal,
        artifact_digest=artifact_digest,
        id=subject_id,
        content_version=content_version,
        revoked_under=subject_ids,
        already_pinned=already_pinned,
        now=read_at,
    )

    own_locations = [*stored.servable, *stored.aged_out]
    renderings = [location.rendering for location in own_locations]
    for serving in serving_frames(stored.version, renderings=renderings):
        locations = (
            own_locations
            if serving.content_version == content_version
            else snapshot_reader.read_artifact_locations(subject_id, serving.content_version)
        )
        frame = retained_frame_location(locations, now=read_at)
        if frame is None:
            continue
        if frame.artifact_digest == artifact_digest:
            break
        frame_already_pinned = frame.tier == "pinned"
        if not frame_already_pinned:
            try:
                with phase("copy"):
                    artifact_store.copy(
                        frame.artifact_digest, from_tier=Tier.working, to_tier=Tier.pinned
                    )
            except ArtifactNotFoundError:
                # The aged frame's bytes are gone, so the next serving frame is tried.
                logger.warning(
                    "pin skipped a frame whose bytes are gone artifact_digest=%s subject_id=%s "
                    "content_version=%s",
                    frame.artifact_digest,
                    subject_id,
                    serving.content_version,
                )
                continue
        record_pin_reference(
            reference_writer,
            principal=principal,
            artifact_digest=frame.artifact_digest,
            id=subject_id,
            content_version=serving.content_version,
            revoked_under=subject_ids,
            already_pinned=frame_already_pinned,
            now=read_at,
        )
        break
    return pinned_at


_PINNABLE_FORMATS: frozenset[v2_versions.FileFormat] = frozenset(
    v2_versions.STORED_KEYS[public] for public in ("parquet", "frame", "csv")
)
"""The stored files whose digest a pin of a v2 version may name, the ones the v1 version page lists
(`stored_v2`)."""


# How many times a pin checks a v2 version again after a build rewrote it between the check
# and the keep, before it refuses the retryable `CopyClaimUnsettled`.
_KEEP_ATTEMPTS = 3


def _registry_failure(exc: frame_record.V2RecordUnreadable) -> Exception:
    """The refusal of a failed keyed `datasets.v2_version` read, as the spec registry reader
    answers its store failure on this door: retryable 503 either way."""
    if exc.unavailable:
        return SpecRegistryUnavailable(str(exc))
    return SpecRegistryStoreError(str(exc))


def keep_v2_version(
    deps: KeepingDeps,
    frame: frame_record.V2Frame,
    *,
    dataset_ids: Sequence[str],
    artifact_digest: str,
    principal: str,
    allowances: SharedAllowanceLedger,
    caller: Caller | None,
    now: Clock,
) -> datetime:
    """Keep the v2 version `frame` records for `principal`, and return when the principal's
    live `hold` row was written. `dataset_ids` are the ids the registry served the path id
    under, which the version's `dataset_id` must stay among. A keep that copies spends the
    units a new pinned copy spends for `caller` in `allowances`
    (`retention_admission.spend_keep_units`).

    The digest is checked against the row the keep locks: `keeping.keep` takes the row checked
    here as `built`, and when a build rewrote the version in between, the rewritten row is read
    and checked again, so the `hold` and the copy are of the files whose digest the pin named.

    Raises:
        PinBudgetExhausted, OpenPinBudgetExhausted, AllowanceExhausted, PinUnitHeld: As
            `copy_to_pinned`. Nothing is kept.
        SnapshotRevoked: The version is withdrawn.
        ArtifactNotFound: `artifact_digest` is none of the version's `_PINNABLE_FORMATS` files.
        ArtifactExpired: The version is past its expiry, or an object it names has gone.
        CopyClaimUnsettled: The keep's copy did not finish, or builds kept rewriting the
            version. A retry or `recover` finishes it.
        SpecRegistryUnavailable, SpecRegistryStoreError: The read of a rewritten row failed
            in its store, as the read that found `frame` answers it.
    """
    content_version = frame.version.version_id
    id = frame.version.dataset_id
    holder = Holder(kind="pin", id=principal)
    found: frame_record.V2Frame | None = frame
    for _ in range(_KEEP_ATTEMPTS):
        if found is None:
            raise ArtifactExpired(id=id, content_version=content_version)
        version = found.version
        digests = {
            f"sha256:{recorded.sha256}"
            for format_, recorded in version.files.items()
            if format_ in _PINNABLE_FORMATS
        }
        if artifact_digest not in digests:
            raise ArtifactNotFound(
                id=id, content_version=content_version, artifact_digest=artifact_digest
            )
        try:
            with phase("keep"):
                keeping.keep(
                    deps.store,
                    deps.copies,
                    version_id=content_version,
                    holder=holder,
                    spend=None
                    if allowances is None
                    else functools.partial(spend_keep_units, allowances, caller=caller, clock=now),
                    built=version,
                )
        except keeping.VersionRebuilt:
            try:
                found = frame_record.read_v2_frame(
                    deps.store, version_id=content_version, dataset_ids=dataset_ids
                )
            except frame_record.STORE_FAILURES as exc:
                raise _registry_failure(
                    frame_record.unreadable(exc, version_id=content_version)
                ) from None
            continue
        except keeping.VersionWithdrawn as exc:
            raise SnapshotRevoked(
                id=id, content_version=content_version, reason=exc.reason
            ) from exc
        except (keeping.VersionExpired, keeping.VersionUnknown) as exc:
            raise ArtifactExpired(id=id, content_version=content_version) from exc
        except keeping.KeepUnfinished as exc:
            raise CopyClaimUnsettled() from exc
        break
    else:
        raise CopyClaimUnsettled()
    with deps.store.transaction() as tx:
        holds = v2_versions.live_holds(tx, content_version)
    held = [h.created_at for h in holds if (h.holder_kind, h.holder_id) == holder]
    if not held:
        # The version's `hold` rows ended between the keep and this read: it expired.
        raise ArtifactExpired(id=id, content_version=content_version)
    return held[0]


def record_pin_reference(
    reference_writer: ArtifactReferenceWriter,
    *,
    principal: str,
    artifact_digest: str,
    id: str,
    content_version: str,
    revoked_under: Sequence[str],
    already_pinned: bool,
    now: datetime,
    reference_kind: str = PIN_REFERENCE_KIND,
    require_link: bool = True,
) -> datetime:
    """Record the principal's reference to a pinned copy under the transactional revocation
    recheck, which covers `id` and every id in `revoked_under`. `reference_kind` and
    `require_link` are the writer's (`ArtifactReferenceWriter.record_reference_unless_revoked`).
    """
    try:
        with phase("record"):
            return reference_writer.record_reference_unless_revoked(
                principal=principal,
                artifact_digest=artifact_digest,
                subject_id=id,
                content_version=content_version,
                reference_kind=reference_kind,
                now=now,
                revoked_under=revoked_under,
                require_link=require_link,
            )
    except (SnapshotRevoked, ArtifactNotFound):
        # The transactional rechecks catch a revocation or a replaced link during the copy.
        # The copy stays unreferenced, and reconciliation can reclaim it.
        raise
    except Exception:
        # Keep the pinned copy for retry. Log the missing reference write
        # for reconciliation.
        logger.error(
            "%s artifact_digest=%s subject_id=%s content_version=%s principal=%s already_pinned=%s",
            ARTIFACT_REFERENCE_WRITE_FAILED_MARKER,
            artifact_digest,
            id,
            content_version,
            principal,
            already_pinned,
        )
        raise


def build_pin_door(
    *,
    deps: DepsCell,
    settings: DatasetsBuildSettings,
    principal_header: str | None = None,
    allowed_principals: frozenset[str] | None = None,
) -> DoorContribution:
    """Build the pin door over the surface's dependency cell.

    The route admits every caller and reads the principal header before the body. A caller
    whose header value is in `allowed_principals` receives the `pin` grant
    (`dfo_apis.datasets.admission.principals`). The default set comes from `settings.pin_first_party_principal`
    and the default header from `settings.principal_header`. Resolve other callers
    (`resolve_caller`) and apply their limit and the open callers' ceiling.
    """
    principals = Principals.resolve(
        settings=settings, principal_header=principal_header, pin=allowed_principals
    )

    router = APIRouter(route_class=granted_route_class(principals.parse))

    @router.post(
        "/api/datasets/{id:dfo_spec_id}/{content_version}/pin",
        response_model=PinResponse,
        description=(
            "Pin an artifact of a version, and the first frame its files can render from that "
            "survives, servable or aged: the version's own frame, else, for a derived version, "
            "its base version's frame. Every format then stays fetchable and the version "
            "reports `retention.pinned`. When no such frame's bytes survive, the named artifact "
            "still pins, and `retention` keeps the frames' `held_until`. Only the named "
            "artifact's copy spends the daily pin budget, and the frame copy spends none. A caller "
            "without the pin grant also spends one unit of its daily pin allowance on a new "
            "copy, within a daily budget shared by every such caller; a repeat pin of an "
            "artifact already pinned spends nothing."
        ),
    )
    async def post_pin(
        id: SpecIdPath,
        content_version: ContentVersionPath,
        body: Annotated[PinRequest, Body(openapi_examples=PIN_BODY)],
        request: Request,
    ) -> JSONResponse:
        current = deps.get()
        granted: Principal = request.state.principal
        caller: Caller | None = None
        if Grant.pin in granted.grants:
            # A grant applies only to a presented value, so the label is set.
            assert granted.label is not None
            principal = granted.label
        else:
            caller = resolve_caller(request, current.settings.caller)
            principal = caller.key
        with door_call("pin", logger=logger) as call:
            pinned_at = await current.read_executor.run(
                functools.partial(
                    run_with_timings,
                    pin_artifact,
                    call.timings,
                    id=id,
                    content_version=content_version,
                    artifact_digest=body.artifact_digest,
                    principal=principal,
                    spec_reader=current.spec_reader,
                    snapshot_reader=current.snapshot_reader,
                    artifact_store=current.artifact_store,
                    reference_writer=current.reference_writer,
                    allowances=current.allowances,
                    now=current.now,
                    caller=caller,
                    keeping_deps=current.keeping,
                ),
                refuse=PinBackpressure,
            )
        response = PinResponse(
            pinned=PinnedCoordinates(
                id=id,
                content_version=content_version,
                artifact_digest=body.artifact_digest,
                pinned_at=pinned_at.isoformat(),
            )
        )
        return JSONResponse(
            response.model_dump(mode="json"),
            headers={"Server-Timing": call.server_timing},
        )

    return DoorContribution(
        router=router,
        registry_endpoints=route_registry_endpoints(router, "datasets.pin"),
        classify=classify_pin_exception,
        exception_types=(
            SpecNotFound,
            # The path id resolves through the spec registry, which raises it for a quarantined
            # path id or served id bound to it.
            IdentityQuarantined,
            SnapshotNotFound,
            SnapshotRevoked,
            ArtifactExpired,
            ArtifactNotFound,
            CallerHeaderInvalid,
            CallerUnresolved,
            PinBackpressure,
            PinBudgetExhausted,
            OpenPinBudgetExhausted,
            PinUnitHeld,
            CopyClaimUnsettled,
            AllowanceExhausted,
            # Surface-level classification handles errors reference writes can raise.
            DatasetsStoreUnavailable,
        ),
        endpoint_exemplars={
            "datasets.pin": (
                SpecNotFound(id="spec_exemplar"),
                IdentityQuarantined(subject_id="spec_exemplar", id_kind="spec"),
                SnapshotNotFound(id="spec_exemplar", content_version="cv_exemplar"),
                SnapshotRevoked(id="spec_exemplar", content_version="cv_exemplar", reason=None),
                ArtifactExpired(id="spec_exemplar", content_version="cv_exemplar"),
                ArtifactNotFound(
                    id="spec_exemplar",
                    content_version="cv_exemplar",
                    artifact_digest="sha256:exemplar",
                ),
                CallerHeaderInvalid(),
                CallerUnresolved("exemplar"),
                PinBackpressure(),
                PinBudgetExhausted(limit=0, now=datetime(2026, 1, 1, tzinfo=UTC)),
                OpenPinBudgetExhausted(limit=0, now=datetime(2026, 1, 1, tzinfo=UTC)),
                PinUnitHeld(retry_after=1),
                CopyClaimUnsettled(),
                AllowanceExhausted(
                    kind=AllowanceKind.pin, limit=0, now=datetime(2026, 1, 1, tzinfo=UTC)
                ),
                DatasetsStoreUnavailable("exemplar"),
            )
        },
    )
