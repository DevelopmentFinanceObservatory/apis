"""Read an allowlisted projection of a mapped legacy drawing."""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import Any, cast

from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator

from dfo_apis.presentation.reads.withdrawn import draws_withdrawn
from dfo_apis.presentation.store.revisions import read_revision_under
from dfo_apis.presentation.store.v2_component_reads import ComponentRevision
from dfo_apis.stores.database.pinned_map import pinned_version_under
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.v2.versions import available_version
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.errors import ReleaseMismatch
from dfo_data_tools.assembler.core.ports import FrameRef, RevisionRecord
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
        available_version(tx, dataset_id=dataset, version_id=version)
        return not draws_withdrawn(tx, FrameRef(spec_id, version_id))


def read_legacy_card_record(tx: Transaction, selected: ComponentRevision) -> RevisionRecord | None:
    """Fetch the immutable legacy card alongside the mapped component's visibility."""
    state = selected.editing_state
    card_id, revision = state.get("legacy_component_id"), state.get("legacy_revision")
    if not selected.public or not isinstance(card_id, str) or type(revision) is not int:
        return None
    return read_revision_under(tx, component_id=card_id, revision=revision)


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
