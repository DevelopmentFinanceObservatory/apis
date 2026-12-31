"""The pins a presentation component's frame takes, and the roots its recipe names, for
`dfo_apis.presentation.frames.frame_store.LiveFrameStore.pin` and `release_pin`.

`pin()` records a presentation reference and promotes working artefacts to pinned. A derived
frame pins with the root versions its recipe names, and theirs in turn, by the rule
`pin` states: the frame itself must pin, and each root pins while it is still available. A
derived frame with no recipe that a reference already names pins alone, and once a recipe
is written for it a pin names the roots again (`recipe_roots`).
Each new pinned copy, the frame's or a root's, is admitted by
`dfo_apis.datasets.admission.retention_admission.copy_to_pinned` against the store's limit ledger, and a
copy skipped because its frame is pinned already spends nothing.

With `DFO_V2_KEEPING` on (`v2_serving.keeping_enabled`), a frame ref v1 does not record whose
version is a row of `datasets.v2_version` for its `spec_id` is kept instead (`keeping.keep`), with
the `holder` the pin names as its holder: the component by default, or a live share's slot
(`share_holds.slot_holder`) when the shares door pins a slot the slot pass keeps. A v1 pin is
always the component's reference. A keep that copies the version's files, a new holder's keep of
a version with no `kept_at`, spends what a new pinned copy spends
(`retention_admission.spend_keep_units`) and refuses as `copy_to_pinned` does, and a repeat by the
same holder, or a keep of a version kept already, spends nothing. A keep writes no presentation reference. A version
past its expiry, or whose objects have gone, refuses `expired`, and a keep that did not finish
refuses `io`, which a retry or the `recover` task finishes. With the setting off, or for any
other version, every pin takes the v1 path above.

Whether a ref is a v1 or a v2 version is decided by `frame_record.resolve_frame` through
`locate.resolve`: the v1 records first, then the `datasets.v2_version` row by key.
`release_pin` of a frame ref whose version is a `datasets.v2_version` row ends the component's
`hold` row (`keeping.release`) whatever the setting says, so `hold` rows placed while it was on are
released after it is turned off. Any other release takes the v1 path,
and when the pinned map (`pinned_map`, the pin migration's map from a v1 pair to the version
it kept) has the ref's pair, it also ends the component's `hold` row on that version.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping, Sequence
from typing import cast

from dfo_apis.datasets.admission.allowance import AllowanceExhausted
from dfo_apis.datasets.admission.retention_admission import (
    CopyClaimUnsettled,
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
    PinUnitHeld,
    copy_to_pinned,
    spend_keep_units,
)
from dfo_apis.datasets.runtime import v2_serving
from dfo_apis.datasets.serving.builds import frame_record, keeping
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps
from dfo_apis.datasets.versions.storage.reference_store import LIVE_SHARE_REFERENCE_KIND
from dfo_apis.presentation.frames import locate
from dfo_apis.presentation.frames.admission import io_failure
from dfo_apis.presentation.frames.refs import DERIVED_SPEC_PREFIX
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import pinned_map
from dfo_apis.stores.dataset_records.snapshot import (
    ArtifactNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
)
from dfo_data_tools.assembler.core.ports import TRANSIENT_FRAME_REASONS, FrameRef, FrameUnavailable
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.wire.caller import Caller

__all__ = [
    "PRESENTATION_PIN_REFERENCE_KIND",
    "PRESENTATION_PRINCIPAL_PREFIX",
    "keep_shown",
    "pin",
    "pin_frame",
    "recipe_roots",
    "release_pin",
    "root_closure",
]

logger = logging.getLogger(__name__)


PRESENTATION_PIN_REFERENCE_KIND = "presentation_draft"
"""This store's own `reference_kind` for `datasets.artifact_reference`
(migration `0007_artifact_references.sql`) -- that column is free text (its
own migration comment: "regardless of which reference_kind"), so this needs
no datasets-series migration to admit it, unlike the pin door's own `"pin"`
(`datasets_api.reference_store.PIN_REFERENCE_KIND`), a distinct kind: a
presentation component referencing a frame is a different fact from a
first-party principal pinning an artifact for its own retention."""


_SHOWN_PRINCIPAL = "maintenance:cited-frames"

PRESENTATION_PRINCIPAL_PREFIX = "presentation:"
"""`pin()`'s own `datasets.artifact_reference.principal` prefix for a
`PRESENTATION_PIN_REFERENCE_KIND` reference -- the full principal is
`f"{PRESENTATION_PRINCIPAL_PREFIX}{component_id}"`. Named so a reader of
the reference table (e.g. `LivePresentationStore
.list_orphaned_presentation_references`'s own caller) can invert it back to
a `component_id` without duplicating the literal."""


def pin(
    deps,
    *,
    frame_ref: FrameRef,
    component_id: str,
    caller: Caller | None = None,
    holder: Holder | None = None,
) -> bool:
    """Pin `frame_ref` for `component_id`, and, for a derived frame, each root version its
    recipe names, through every derived root down to the datasets. Returns whether any
    reference was created or reactivated. A v2 version is kept for `holder`, the component
    when `None`.

    Each frame or root not pinned yet is copied through
    `retention_admission.copy_to_pinned`, spending the pin budget and, for an open `caller`,
    the open callers' budget and its `pin` limit. A spent budget or limit refuses
    the call at the copy it stops, and the copies made before it stand with their units.

    The frame `frame_ref` names is what the card draws, so it must pin or the call refuses.
    Its roots pin so the data it was computed from stays fetchable, and the frame is stored
    without them. The recipes are read first, so a refusal over them pins nothing. A
    derived frame, or a derived root, whose recipe is not written yet refuses
    `recipe_pending`, since the recipe a publish writes after its frame, or a later recipe
    write, makes a retry pin the roots. A derived frame with no recipe that a reference
    already names pins with no roots (`recipe_roots`). A store with no recipe reader, and
    a recipe root that names no dataset version, refuse `recipe_unreadable`, a server
    fault no retry clears (`dfo_apis.presentation.wire.refusals`). Then the frame pins,
    and a refusal there pins nothing either. Then each root pins while it is still available: a
    root that aged out of the working tier, was revoked, or cannot be read is left unpinned
    and logged. A root whose pin fails transiently (`TRANSIENT_FRAME_REASONS`) raises it, and
    a retry pins what is left.

    Raises:
        FrameUnavailable: The frame cannot be pinned, its roots cannot be named, or a
            root's pin failed transiently.
        PinBudgetExhausted: The day's pin budget is spent.
        OpenPinBudgetExhausted: The open callers' pin budget is spent.
        PinUnitHeld: A claim has the last unit of a limit.
        CopyClaimUnsettled: The copy ran out of lease before it began.
        AllowanceExhausted: `caller`'s `pin` limit is spent.
    """
    roots = root_closure(deps, frame_ref)
    changed = pin_frame(deps, frame_ref, component_id=component_id, caller=caller, holder=holder)
    for root in roots:
        try:
            changed = (
                pin_frame(deps, root, component_id=component_id, caller=caller, holder=holder)
                or changed
            )
        except FrameUnavailable as exc:
            if exc.reason in TRANSIENT_FRAME_REASONS:
                raise
            logger.warning(
                "root %s at %s of %s at %s left unpinned for component_digest=%s: %s %s",
                root.spec_id,
                root.content_version,
                frame_ref.spec_id,
                frame_ref.content_version,
                key_digest("component", component_id),
                exc.reason,
                exc.detail,
            )
    return changed


def root_closure(deps, frame_ref: FrameRef) -> list[FrameRef]:
    """Every root version below `frame_ref`, through the recipes of its derived roots, each
    once, in the order they are first named. None for a dataset frame."""
    roots: list[FrameRef] = []
    pending, seen = [frame_ref], {frame_ref}
    while pending:
        for root in recipe_roots(deps, pending.pop()):
            if root not in seen:
                seen.add(root)
                roots.append(root)
                pending.append(root)
    return roots


def recipe_roots(deps, frame_ref: FrameRef) -> list[FrameRef]:
    """The root versions a derived frame's recipe names (each root's `dataset`), none for a
    dataset frame.

    A derived frame with no recipe that a reference row already names, live or removed
    (`ArtifactReferenceWriter.holds_reference`), has none either. Every pin reads a derived
    frame's recipe before it writes a reference, and the datasets pin door names `spec_`
    ids alone, so only a pin made before recipes were stored references a derived frame
    with no recipe. A share of it draws the frame's stored rows. The recipe is read again
    after the reference is found, so a recipe written between the two reads names the
    roots, and one written later (the recipe write route, `dfo_apis.datasets.doors.computed.recipe`)
    makes the next pin name them.

    Raises:
        FrameUnavailable: `recipe_pending` for a derived frame with no recipe yet, and
            `recipe_unreadable` for a store with no recipe reader or a root naming no
            dataset version.
    """
    if not frame_ref.spec_id.startswith(DERIVED_SPEC_PREFIX):
        return []
    if deps.recipe_reader is None:
        raise FrameUnavailable(
            reason="recipe_unreadable",
            detail=(
                f"derived frame {frame_ref.spec_id!r} cannot be pinned with its roots: "
                "this store reads no recipes"
            ),
        )
    recipe = deps.recipe_reader.read_recipe(
        spec_id=frame_ref.spec_id, content_version=frame_ref.content_version
    )
    if recipe is None and deps.reference_writer.holds_reference(
        subject_id=frame_ref.spec_id, content_version=frame_ref.content_version
    ):
        # A recipe written after the first read names the roots after all.
        recipe = deps.recipe_reader.read_recipe(
            spec_id=frame_ref.spec_id, content_version=frame_ref.content_version
        )
        if recipe is None:
            logger.info(
                "derived frame %s at %s holds no recipe and a reference already names it, "
                "so it pins with no roots",
                frame_ref.spec_id,
                frame_ref.content_version,
            )
            return []
    if recipe is None:
        raise FrameUnavailable(
            reason="recipe_pending",
            detail=(
                f"derived frame {frame_ref.spec_id!r} at content_version "
                f"{frame_ref.content_version!r} holds no recipe yet, so its roots cannot be "
                "named; retry once its recipe is written"
            ),
        )
    roots: list[FrameRef] = []
    for root in cast("Sequence[Mapping[str, object]]", recipe.body.get("roots") or ()):
        dataset = root.get("dataset")
        pair = cast("Mapping[str, object]", dataset) if isinstance(dataset, Mapping) else {}
        spec_id, content_version = pair.get("spec_id"), pair.get("content_version")
        if not (isinstance(spec_id, str) and isinstance(content_version, str)):
            raise FrameUnavailable(
                reason="recipe_unreadable",
                detail=(
                    f"a root of derived frame {frame_ref.spec_id!r} at content_version "
                    f"{frame_ref.content_version!r} names no dataset version, so its roots "
                    "cannot be pinned with it"
                ),
            )
        roots.append(FrameRef(spec_id=spec_id, content_version=content_version))
    return roots


def pin_frame(
    deps,
    frame_ref: FrameRef,
    *,
    component_id: str,
    caller: Caller | None,
    holder: Holder | None = None,
) -> bool:
    """Pin one frame for `component_id`: keep a v2 version for `holder` (the component when
    `None`) under `DFO_V2_KEEPING`, else copy it to pinned and record the component's
    reference."""
    # The read and the write-time recheck honour revocations under the same ids.
    revoked_under = locate.revoked_ids(deps, frame_ref.spec_id)
    if v2_serving.keeping_enabled():
        now = deps.now()
        found = locate.resolve(deps, frame_ref, revoked_under=revoked_under, now=now)
        if isinstance(found, frame_record.V2Frame):
            kept: KeepingDeps = deps.keeping
            return _keep(
                kept,
                frame_ref,
                holder=holder or Holder(kind="component", id=component_id),
                deps=deps,
                caller=caller,
            )
        canonical = locate.drawable_frame(found, now=now)
    else:
        _, canonical = locate.v1_location(deps, frame_ref, revoked_under=revoked_under)
    _copy(deps, canonical, caller=caller)
    principal = f"{PRESENTATION_PRINCIPAL_PREFIX}{component_id}"
    try:
        claim = getattr(deps.reference_writer, "claim_reference_unless_revoked", None)
        if claim is None:
            deps.reference_writer.record_reference_unless_revoked(
                principal=principal,
                artifact_digest=canonical.artifact_digest,
                subject_id=frame_ref.spec_id,
                content_version=frame_ref.content_version,
                reference_kind=PRESENTATION_PIN_REFERENCE_KIND,
                now=deps.now(),
                revoked_under=revoked_under,
            )
            return True
        write = claim(
            principal=principal,
            artifact_digest=canonical.artifact_digest,
            subject_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            reference_kind=PRESENTATION_PIN_REFERENCE_KIND,
            now=deps.now(),
            revoked_under=revoked_under,
        )
    except SnapshotRevoked as exc:
        raise FrameUnavailable(reason="revoked", detail=str(exc)) from exc
    except ArtifactNotFound as exc:
        # A re-render replaced the link after its working copy aged out during the copy.
        raise FrameUnavailable(reason="expired", detail=str(exc)) from exc
    return write.changed


def keep_shown(deps, frame_ref: FrameRef) -> None:
    """Pin the v1 frame a live share slot shows, for no component and without its recipe's roots.
    The reference is written first, so a pinned copy always has one."""
    revoked_under = locate.revoked_ids(deps, frame_ref.spec_id)
    _, canonical = locate.v1_location(deps, frame_ref, revoked_under=revoked_under)
    deps.reference_writer.record_reference_unless_revoked(
        principal=_SHOWN_PRINCIPAL,
        artifact_digest=canonical.artifact_digest,
        subject_id=frame_ref.spec_id,
        content_version=frame_ref.content_version,
        reference_kind=LIVE_SHARE_REFERENCE_KIND,
        now=deps.now(),
        revoked_under=revoked_under,
    )
    _copy(deps, canonical, caller=None)


def _copy(deps, canonical: StoredArtifactLocation, *, caller: Caller | None) -> None:
    """Copy the frame at `canonical` to pinned, unless it is there."""
    if canonical.tier != Tier.pinned.value:
        try:
            copy_to_pinned(
                deps.artifacts,
                canonical.artifact_digest,
                source=(canonical.bucket, canonical.object_name),
                allowances=deps.allowances,
                caller=caller,
                clock=deps.now,
            )
        except (
            PinBudgetExhausted,
            OpenPinBudgetExhausted,
            PinUnitHeld,
            CopyClaimUnsettled,
            AllowanceExhausted,
        ):
            raise
        except ArtifactNotFoundError as exc:
            raise FrameUnavailable(
                reason="expired",
                detail=(
                    f"artifact_digest {canonical.artifact_digest!r} aged out of the working "
                    "tier before it could be pinned"
                ),
            ) from exc
        except Exception as exc:
            # Ledger, copy-side write or inventory failure -- see `io_failure`.
            raise io_failure(action="pinning", digest=canonical.artifact_digest, exc=exc) from None


def release_pin(deps, *, frame_ref: FrameRef, component_id: str) -> None:
    """Remove this component's reference after resolving the artefact digest. The pinned
    copy stays available for other references or inventory sweeps. A v2 version ends the
    component's `hold` row instead (`keeping.release`), with `DFO_V2_KEEPING` on or off. A v1
    pair the pinned map has ends the component's `hold` row on the version it maps to as well
    as the v1 reference (`_release_migrated`). That `hold` row ends before the ref
    is resolved, so it ends even when the old `cv_` is revoked or no store records it, and the
    release then refuses as the ref's resolution does.
    """
    _release_migrated(deps, frame_ref, component_id=component_id)
    now = deps.now()
    found = locate.resolve(
        deps, frame_ref, revoked_under=locate.revoked_ids(deps, frame_ref.spec_id), now=now
    )
    if isinstance(found, frame_record.V2Frame):
        kept: KeepingDeps = deps.keeping
        try:
            keeping.release(
                kept.store,
                version_id=frame_ref.content_version,
                holder=Holder(kind="component", id=component_id),
            )
        except Exception as exc:
            raise _keeping_failure(frame_ref, exc) from None
        return
    canonical = locate.drawable_frame(found, now=now)
    principal = f"{PRESENTATION_PRINCIPAL_PREFIX}{component_id}"
    deps.reference_writer.remove_reference(
        principal=principal,
        artifact_digest=canonical.artifact_digest,
        subject_id=frame_ref.spec_id,
        content_version=frame_ref.content_version,
        reference_kind=PRESENTATION_PIN_REFERENCE_KIND,
        now=deps.now(),
    )


def _release_migrated(deps, frame_ref: FrameRef, *, component_id: str) -> None:
    """End the component's `hold` row on the version the pinned map maps the ref's pair
    (`spec_id`, `content_version`) to, the version `admin migrate-pins` kept for the v1 pin.
    Another v1 dataset's pin of the same rows keeps its `hold` row. A ref with no such row, and a store with no keeping deps, change nothing. A store
    that cannot answer refuses `io` while a v2 setting is on
    (`v2_serving.v2_serving_enabled`), and with both off the release goes on as a v1 release,
    with a warning, as it did before any pin was migrated."""
    kept: KeepingDeps | None = deps.keeping
    if kept is None:
        return
    try:
        with kept.store.transaction() as tx:
            mapping = pinned_map.get_pinned_mapping(
                tx, frame_ref.spec_id, frame_ref.content_version
            )
    except Exception as exc:
        if v2_serving.v2_serving_enabled():
            raise _keeping_failure(frame_ref, exc) from None
        logger.warning(
            "reading the id map for %s at %s failed; releasing it as a v1 pin",
            frame_ref.spec_id,
            frame_ref.content_version,
            exc_info=True,
        )
        return
    if mapping is None:
        return
    try:
        keeping.release(
            kept.store,
            version_id=mapping.new_version,
            holder=Holder(kind="component", id=component_id),
        )
    except Exception as exc:
        raise _keeping_failure(frame_ref, exc) from None


def _keep(
    kept: KeepingDeps, frame_ref: FrameRef, *, holder: Holder, deps, caller: Caller | None
) -> bool:
    """Keep the frame's v2 version for `holder`, spending for a keep that copies as
    `copy_to_pinned` spends in `deps.allowances`, and return whether this call wrote its `hold`
    row."""
    try:
        result = keeping.keep(
            kept.store,
            kept.copies,
            version_id=frame_ref.content_version,
            holder=holder,
            spend=None
            if deps.allowances is None
            else functools.partial(
                spend_keep_units, deps.allowances, caller=caller, clock=deps.now
            ),
        )
    except (
        PinBudgetExhausted,
        OpenPinBudgetExhausted,
        PinUnitHeld,
        AllowanceExhausted,
    ):
        raise
    except keeping.VersionWithdrawn as exc:
        detail = (
            f"{frame_ref.spec_id!r} at content_version {frame_ref.content_version!r} was taken down"
        )
        if exc.reason is not None:
            detail += f": {exc.reason}"
        if exc.replaced_by is not None:
            detail += f"; replaced by {exc.replaced_by}"
        raise FrameUnavailable(reason="revoked", detail=detail) from exc
    except (keeping.VersionExpired, keeping.VersionUnknown) as exc:
        raise FrameUnavailable(reason="expired", detail=str(exc)) from exc
    except Exception as exc:
        raise _keeping_failure(frame_ref, exc) from None
    return result.placed


def _keeping_failure(frame_ref: FrameRef, exc: Exception) -> FrameUnavailable:
    """A retryable refusal naming only the exception class, as `io_failure` builds one."""
    return FrameUnavailable(
        reason="io",
        detail=(
            f"keeping {frame_ref.spec_id!r} at content_version {frame_ref.content_version!r} "
            f"raised {type(exc).__name__}"
        ),
    )
