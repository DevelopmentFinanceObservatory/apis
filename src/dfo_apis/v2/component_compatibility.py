"""Read an allowlisted projection of a mapped legacy drawing."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import Any, cast

from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator

from dfo_apis.presentation.components.mapping import current_alias, current_card_projection
from dfo_apis.presentation.shares.mapped_titles import closed_with_card
from dfo_apis.presentation.store import v2_component_reads
from dfo_apis.presentation.store.revisions import read_revision_under
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    component_revision,
    mapped_revision,
)
from dfo_apis.stores.database import saved_frames
from dfo_apis.stores.database.pinned_map import pinned_version_under
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.v2.component_access import missing, withdrawn
from dfo_apis.v2.versions import available_version
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.errors import ReleaseMismatch
from dfo_data_tools.assembler.core.ports import RevisionRecord
from dfo_data_tools.assembler.mint.validate import component_registry
from dfo_data_tools.assembler.pipeline.describe_component import describe_revision
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline


@cache
def _envelope_validator() -> Validator:
    release = BakedReleaseRegistry().pinned()
    return Draft202012Validator(release.envelope_schema, registry=component_registry(release))


def _same_frame(datasets: DatasetStore, selected: ComponentRevision, stored_frame: object) -> bool:
    """Whether `selected` draws `stored_frame`, and that frame is not withdrawn."""
    state = selected.editing_state
    spec_id, version_id = (
        state.get("legacy_frame_spec_id"),
        state.get("legacy_frame_content_version"),
    )
    drawn = selected.drawn_on if selected.current else selected.drawn_version
    source = state.get("source")
    if spec_id is None and version_id is None:
        return selected.kind == "note" and stored_frame is None and drawn is None and source is None
    if not isinstance(spec_id, str) or not isinstance(version_id, str):
        return False
    if stored_frame != {"spec_id": spec_id, "content_version": version_id}:
        return False
    if source is None and drawn is None and selected.drawn_version is None:
        # A card on a v1 calculation, which has no version, is drawn from the frame itself.
        with datasets.transaction(deadline=bounded_deadline(None)) as tx:
            return saved_frames.drawing_refusal(tx, (spec_id, version_id)) is None
    if not isinstance(source, Mapping):
        return False
    with datasets.transaction(deadline=bounded_deadline(None)) as tx:
        pin = pinned_version_under(tx, spec_id, version_id)
        dataset, version = (pin.dataset_id, pin.new_version) if pin else (spec_id, version_id)
        if (
            drawn != version
            or selected.drawn_version != version
            or source.get("dataset") != dataset
            or source.get("version", version) != version
        ):
            return False
        if saved_frames.drawing_refusal(tx, (spec_id, version_id), mapped=dataset):
            return False
        available_version(tx, dataset_id=dataset, version_id=version)
        return True


def saved_card_record(
    tx: Transaction, component_id: str, revision: int | None
) -> tuple[ComponentRevision | None, RevisionRecord]:
    """Resolve the public mapping, or require an exact revision of a card that has none.

    A v1 card can't be deleted or change hands, so its mapping is behind only while the card has a
    later revision. A move maps a card up to the revision its share shows, and the later ones may
    never map. Each exact revision of such a card is then read from v1, unless its component was
    withdrawn.

    Read the mapping and revision together. The caller must still check the
    stored frame against the datasets store before showing the data.
    """
    if component_id.startswith("cmp_"):
        canonical = current_alias(tx, component_id)
        if canonical is None:
            if revision is None:
                raise missing()
            behind = tx.fetch_one(
                f"SELECT c.id, {v2_component_reads.withdrawn_or_closed('c')} AS withdrawn "
                "FROM presentation.v2_component_map m "
                "JOIN presentation.v2_component c ON c.id = m.comp_id WHERE m.old_id = %s",
                (component_id,),
            )
            if behind is not None and behind["withdrawn"]:
                raise withdrawn(cast(str, behind["id"]))
            original = read_revision_under(tx, component_id=component_id, revision=revision)
            if original is None:
                raise missing()
            return None, original
        if revision is not None:
            revision = mapped_revision(tx, canonical, component_id, revision)
            if revision is None:
                raise missing()
        component_id = canonical

    selected = component_revision(tx, component_id, revision=revision)
    if selected is None or not selected.public or not current_card_projection(tx, selected.id):
        raise missing()
    if selected.withdrawn:
        raise withdrawn(selected.id)
    if closed_with_card(tx, [selected]):
        raise missing()
    state = selected.editing_state
    card_id, saved_revision = state.get("legacy_component_id"), state.get("legacy_revision")
    if not isinstance(card_id, str) or type(saved_revision) is not int:
        raise missing()
    record = read_revision_under(tx, component_id=card_id, revision=saved_revision)
    if record is None:
        raise missing()
    return selected, record


def legacy_card_projection(
    datasets: DatasetStore, selected: ComponentRevision, record: RevisionRecord
) -> dict[str, object] | None:
    """Expose the original public card only while its mapped drawing is exact."""
    state = selected.editing_state
    stored = record.stored_intent
    if (
        state.get("legacy_payload") != record.resolved_payload
        or state.get("title") != stored.get("title")
        or state.get("text") != stored.get("text")
        or state.get("view", selected.kind) != selected.kind
        or not _same_frame(datasets, selected, stored.get("frame_ref"))
    ):
        return None
    return original_card_projection(record)


def original_card_projection(record: RevisionRecord) -> dict[str, object] | None:
    """Return only the public fields of an original revision after checking its envelope."""
    card_id, revision = record.component_id, record.revision
    stored = record.stored_intent
    frame = stored.get("frame_ref")
    envelope = record.resolved_payload
    if (
        envelope.get("component_id") != card_id
        or envelope.get("revision") != revision
        or envelope.get("catalog_version") != record.catalog_version
        or not _envelope_validator().is_valid(envelope)
    ):
        return None
    resolved = cast("Mapping[str, Any]", envelope["component"])
    provenance = cast("Mapping[str, Any]", envelope["provenance"])
    inputs = provenance["inputs"]
    if resolved["type"] != stored.get("type") or (inputs[0] if inputs else None) != frame:
        return None
    rendered = envelope.get("description")
    if isinstance(rendered, Mapping) and rendered.get("frame", frame) != frame:
        return None
    try:
        description = describe_revision(record)
    except ReleaseMismatch:
        return None
    payload = {
        key: envelope[key]
        for key in ("component_id", "revision", "component", "description")
        if key in envelope
    }
    payload["provenance"] = {
        key: provenance[key]
        for key in ("inputs", "sources", "freshness", "warnings")
        if key in provenance
    }
    intent = {"type": resolved["type"]}
    if isinstance(title := stored.get("title"), str):
        intent["title"] = title
    if frame is not None:
        intent["frame_ref"] = frame
    return {
        "component_id": card_id,
        "revision": revision,
        "catalog_version": record.catalog_version,
        "stored_intent": intent,
        "resolved_payload": payload,
        **description,
    }
