"""Store a v1 component for a test to read, render or revise.

No route creates one, and stored ones are still read and revised. `create_component` mints
revision 1 of a component from an intent, through `build_candidate`, and stores it.
`store_component` stores a revision as given.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping

from dfo_apis.presentation.store.ids import new_ulid
from dfo_apis.presentation.store.revisions import LivePresentationStore
from dfo_data_tools.assembler.core.ports import (
    CompositionAppend,
    FrameStore,
    ReleaseRegistry,
    RevisionRecord,
    RevisionStore,
    VocabularySource,
)
from dfo_data_tools.assembler.intents.reply import WriteReply, build_reply
from dfo_data_tools.assembler.mint.card_description import DescribedRevision
from dfo_data_tools.assembler.mint.dispatch import stamp_envelope
from dfo_data_tools.assembler.pipeline.candidate import build_candidate
from dfo_data_tools.assembler.pipeline.write import series_coordinates_for_storage, utc_now
from dfo_data_tools.assembler.testing.fakes import FakeRevisionStore


def mint_component_id() -> str:
    return f"cmp_{new_ulid()}"


def mint_composition_id() -> str:
    return f"cps_{new_ulid()}"


def add_component(
    revision_store: RevisionStore, *, component_id: str, composition_id: str | None = None
) -> None:
    """Insert a component with no revision, and its composition when it is not stored yet."""
    if isinstance(revision_store, FakeRevisionStore):
        revision_store.add_component(component_id=component_id, composition_id=composition_id)
        return
    assert isinstance(revision_store, LivePresentationStore)
    with revision_store._store.transaction() as tx:
        if composition_id is not None:
            tx.execute(
                "INSERT INTO presentation.composition (composition_id) VALUES (%s) "
                "ON CONFLICT (composition_id) DO NOTHING",
                (composition_id,),
            )
        tx.execute(
            "INSERT INTO presentation.component (component_id, composition_id) VALUES (%s, %s)",
            (component_id, composition_id),
        )


def store_component(
    revision_store: RevisionStore, *, record: RevisionRecord, composition_id: str | None = None
) -> int | None:
    """Store `record` as its component's first revision. Returns the revision this writes of
    `composition_id`, or `None` without one."""
    add_component(revision_store, component_id=record.component_id, composition_id=composition_id)
    with revision_store.begin_write(component_id=record.component_id) as ctx:
        return ctx.append(
            record=record,
            composition_entry=(
                CompositionAppend(composition_id=composition_id, actor="model")
                if composition_id is not None
                else None
            ),
        )


def create_component(
    *,
    intent: Mapping[str, object],
    composition_id: str | None = None,
    frame_store: FrameStore,
    revision_store: RevisionStore,
    release_registry: ReleaseRegistry,
    vocabulary_source: VocabularySource | None = None,
    clock: Callable[[], datetime.datetime] = utc_now,
) -> WriteReply:
    """Mint `intent` as revision 1 of a new component and store it."""
    release = release_registry.pinned()
    component_id = mint_component_id()
    candidate = build_candidate(
        patch=intent,
        current=None,
        is_create=True,
        release=release,
        frame_store=frame_store,
        clock=clock,
        described=(
            DescribedRevision(
                vocabulary_source=vocabulary_source, component_id=component_id, revision=1
            )
            if vocabulary_source is not None
            else None
        ),
    )
    envelope = stamp_envelope(
        minted=candidate.minted, component_id=component_id, revision=1, release=release
    )
    series_coordinates = series_coordinates_for_storage(series=candidate.series)
    frame = candidate.resolved_frame
    composition_revision = store_component(
        revision_store,
        record=RevisionRecord(
            component_id=component_id,
            revision=1,
            stored_intent=candidate.stored_intent,
            resolved_payload=envelope,
            catalog_version=release.catalog_version,
            schema_version=release.schema_version,
            formatter_profile=release.formatter_profile,
            series_coordinates=series_coordinates,
            frame_rendering=frame.rendering if frame is not None else None,
        ),
        composition_id=composition_id,
    )
    return build_reply(
        composition_id=composition_id,
        composition_revision=composition_revision,
        changed=(),
        stored_intent=candidate.stored_intent,
        resolved_payload=envelope,
        series_coordinates=series_coordinates,
        formatter_profile=release.formatter_profile,
    )
