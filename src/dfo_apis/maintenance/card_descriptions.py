"""Revise saved cards so their descriptions carry the words today's composer writes. A card revision
otherwise keeps the description it was issued with.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text, failure_trace, key_digest
from dfo_data_tools.release.serving.service import get_release_service

if TYPE_CHECKING:
    from dfo_data_tools.assembler.core.ports import (
        FrameStore,
        ReleaseRegistry,
        RevisionStore,
        VocabularySource,
    )


def run_remint_card_descriptions(
    *,
    presentation: DatasetStore,
    revision_store: RevisionStore,
    frame_store: FrameStore,
    release_registry: ReleaseRegistry,
    vocabulary_source: VocabularySource,
    apply: bool = False,
) -> int:
    """Revise each described card through the write path of an owner's revise, and return how many
    failed. Without `apply` nothing is appended.
    """
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store.revisions import described_heads
    from dfo_data_tools.assembler.core.ports import DraftNotFound, EditConflict, FrameUnavailable
    from dfo_data_tools.assembler.pipeline.write import changed_members, remint_component

    selected = revised = unchanged = skipped = failed = 0
    for head in described_heads(presentation):
        selected += 1
        try:
            old = revision_store.read_revision(
                component_id=head.component_id, revision=head.revision
            )
            reply = remint_component(
                component_id=head.component_id,
                frame_store=frame_store,
                revision_store=revision_store,
                release_registry=release_registry,
                vocabulary_source=vocabulary_source,
                apply=apply,
            )
        except EditConflict:
            # The components door answers this error's message, which names the card by its id.
            failed += 1
            emit(
                "presentation_card_remint_failed",
                severity="ERROR",
                component_digest=key_digest("component", head.component_id),
                revision=head.revision,
                error="EditConflict",
            )
            continue
        except Exception as exc:
            # The head was read from the store, so the card exists, and its component or version is
            # withdrawn.
            if isinstance(exc, DraftNotFound) or (
                isinstance(exc, FrameUnavailable) and exc.reason == "revoked"
            ):
                skipped += 1
                emit(
                    "presentation_card_remint_skipped",
                    component_digest=key_digest("component", head.component_id),
                    revision=head.revision,
                    reason="withdrawn",
                )
                continue
            failed += 1
            emit(
                "presentation_card_remint_failed",
                severity="ERROR",
                component_digest=key_digest("component", head.component_id),
                revision=head.revision,
                error=failure_text(exc),
                traceback=failure_trace(exc),
            )
            continue
        if reply.revision == head.revision:
            unchanged += 1
            emit(
                "presentation_card_remint_unchanged",
                component_digest=key_digest("component", head.component_id),
                revision=head.revision,
            )
            continue
        revised += 1
        old_payload = old.resolved_payload if old is not None else {}
        old_words = _card_words(old_payload)
        new_words = _card_words(reply.resolved_payload)
        emit(
            "presentation_card_reminted" if apply else "presentation_card_remint_planned",
            component_digest=key_digest("component", head.component_id),
            revision=head.revision,
            new_revision=reply.revision,
            changed=list(changed_members(reply.resolved_payload, old_payload)),
            **{f"old_{name}": word for name, word in old_words.items()},
            **{f"new_{name}": word for name, word in new_words.items()},
        )
    emit(
        "presentation_card_descriptions_reminted",
        severity="ERROR" if failed else "INFO",
        applied=apply,
        selected=selected,
        revised=revised,
        unchanged=unchanged,
        skipped=skipped,
        failed=failed,
    )
    return failed


def _card_words(payload: Mapping[str, object]) -> dict[str, str | None]:
    description = cast("Mapping[str, Any]", payload.get("description") or {})
    measure = (description.get("about") or {}).get("measure") or {}
    return {
        "title": description.get("title"),
        "cite": (description.get("cite") or {}).get("text"),
        "measure": measure.get("label"),
    }


def remint_card_descriptions(apply: bool) -> int:
    from dfo_apis.presentation.config import PresentationSettings
    from dfo_apis.presentation.reads.live import build_live_frame_store
    from dfo_apis.presentation.reads.vocabulary import LiveVocabularySource
    from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry

    # Each frame loads as the Presentation service loads it, under one catalogue snapshot and graph
    # release.
    with (
        bound_catalogue(get_catalogue_service().snapshot()),
        bound_served_release(get_release_service()),
    ):
        # The datasets pool is borrowed twice, so each borrow has a `close_shared_pool()`.
        live = build_live_frame_store(settings=PresentationSettings.from_env(), allowances=None)
        try:
            datasets = LiveDatasetStore(connections=shared_pool())
            presentation = LiveDatasetStore(connections=presentation_provider.shared_pool())
            try:
                failed = run_remint_card_descriptions(
                    presentation=presentation,
                    revision_store=LivePresentationStore(
                        store=presentation, check=refusing_withdrawn(datasets)
                    ),
                    frame_store=live.frame_store,
                    release_registry=BakedReleaseRegistry(),
                    vocabulary_source=LiveVocabularySource(),
                    apply=apply,
                )
            finally:
                presentation_provider.close_shared_pool()
                close_shared_pool()
        finally:
            live.graph.close()
            close_shared_pool()
    return 1 if failed else 0
