"""The pins a component's frame takes, and the roots its recipe names.

A v1 ref is pinned as a presentation reference with its artefacts promoted. A v2 version is kept for
a holder instead and writes no reference.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Mapping, Sequence
from typing import cast

from dfo_apis.datasets.admission.allowance import AllowanceExhausted
from dfo_apis.datasets.admission.retention_admission import (
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
    PinUnitHeld,
    copy_to_pinned,
    spend_keep_units,
)
from dfo_apis.datasets.serving.builds import frame_record, keeping
from dfo_apis.datasets.serving.builds.keeping import Holder, KeepingDeps
from dfo_apis.presentation.frames import locate
from dfo_apis.presentation.frames.admission import io_failure
from dfo_apis.presentation.frames.refs import DERIVED_SPEC_PREFIX
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.v2_versions import LIVE_SHARE_REFERENCE_KIND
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
    "root_closure",
]

logger = logging.getLogger(__name__)


PRESENTATION_PIN_REFERENCE_KIND = "presentation_draft"
"""Distinct from the pin door's `"pin"`: a component referencing a frame is not a principal
retaining an artefact. The column is free text.
"""


_SHOWN_PRINCIPAL = "maintenance:cited-frames"

PRESENTATION_PRINCIPAL_PREFIX = "presentation:"
"""The principal is this prefix then the `component_id`, which readers invert."""


def pin(
    deps,
    *,
    frame_ref: FrameRef,
    component_id: str,
    caller: Caller | None = None,
    holder: Holder | None = None,
) -> bool:
    """Pin `frame_ref` for `component_id` and every root a derived recipe names.

    The frame must pin or the call refuses, and recipes are read first so a refusal over them pins
    nothing. Roots pin while still available; a transient root failure raises and a retry pins the
    rest. Copies made before a spent budget stand.

    Raises:
        FrameUnavailable, PinBudgetExhausted, OpenPinBudgetExhausted, PinUnitHeld,
        AllowanceExhausted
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
    """The root versions a derived frame's recipe names.

    A derived frame with no recipe that a reference already names has none: only a pin made before
    recipes were stored can reference one.

    Raises:
        FrameUnavailable: `recipe_missing` or `recipe_unreadable`.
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
    if recipe is None:
        if not deps.reference_writer.holds_reference(
            subject_id=frame_ref.spec_id, content_version=frame_ref.content_version
        ):
            raise FrameUnavailable(
                reason="recipe_missing",
                detail=(
                    f"derived frame {frame_ref.spec_id!r} at content_version "
                    f"{frame_ref.content_version!r} holds no recipe, so its roots cannot be named"
                ),
            )
        logger.info(
            "derived frame %s at %s holds no recipe and a reference already names it, "
            "so it pins with no roots",
            frame_ref.spec_id,
            frame_ref.content_version,
        )
        return []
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
    # The read and the write-time recheck honour revocations under the same ids.
    revoked_under = locate.revoked_ids(deps, frame_ref.spec_id)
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
    _copy(deps, canonical, caller=caller)
    principal = f"{PRESENTATION_PRINCIPAL_PREFIX}{component_id}"
    try:
        write = deps.reference_writer.claim_reference_unless_revoked(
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
    """Pins for no component and without roots. The reference is written first, so a pinned copy
    always has one.
    """
    revoked_under = locate.revoked_ids(deps, frame_ref.spec_id)
    _, canonical = locate.v1_location(deps, frame_ref, revoked_under=revoked_under)
    deps.reference_writer.claim_reference_unless_revoked(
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
            raise io_failure(action="pinning", digest=canonical.artifact_digest, exc=exc) from None


def _keep(
    kept: KeepingDeps, frame_ref: FrameRef, *, holder: Holder, deps, caller: Caller | None
) -> bool:
    """Returns whether this call wrote the `hold` row. A keep that copies spends as a new pinned
    copy does.
    """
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
    """Names only the exception class."""
    return FrameUnavailable(
        reason="io",
        detail=(
            f"keeping {frame_ref.spec_id!r} at content_version {frame_ref.content_version!r} "
            f"raised {type(exc).__name__}"
        ),
    )
