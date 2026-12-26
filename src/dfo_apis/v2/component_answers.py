"""An answer page stores references, never a copy of the figures or a public child card."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from dfo_apis.presentation.store.v2_component_reads import ComponentRevision
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.v2.known import dataset_unknown
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.versions import version_states
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline


def prepare_answer(
    store: DatasetStore, answer: dict[str, Any]
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Validate all parts together and attach the digest of each snapshot's CSV.

    The component writer rechecks and keeps the distinct source versions under its
    retention fence. A live answer follows its datasets and keeps no current version.
    """
    parts = answer["parts"]
    if len({part["part_index"] for part in parts}) != len(parts):
        raise ProblemError(
            "request_invalid",
            detail="Each answer position must be distinct.",
            pointer="/answer/parts",
        )
    fixed = "version" in parts[0]
    if any(("version" in part) != fixed for part in parts):
        raise ProblemError(
            "request_invalid",
            detail="Name a version for every part of a snapshot and none for a live answer.",
            pointer="/answer/parts",
        )
    datasets = list(dict.fromkeys(part["dataset"] for part in parts))
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        quarantined, definitions = read_stored_definitions(tx, datasets)
        for dataset in datasets:
            if dataset in quarantined or dataset not in definitions:
                raise dataset_unknown(dataset)
        if not fixed:
            heads = v2_versions.get_heads(tx, datasets)
            current = [
                head.dataset.latest_version
                for head in heads.values()
                if head.dataset.latest_version
            ]
            if v2_versions.withdrawals_of(tx, current):
                raise ProblemError("version_withdrawn")
            return answer, ()
        versions = tuple(sorted({part["version"] for part in parts}))
        states = version_states(tx, versions)
        captured = []
        for part in parts:
            version = states.available(dataset_id=part["dataset"], version_id=part["version"])
            if (csv := version.files.get("csv")) is None:
                raise ProblemError("version_expired", detail="The version has no CSV to share.")
            captured.append({**part, "artifact_digest": f"sha256:{csv.sha256}"})
        return {**answer, "parts": captured}, versions


def withdrawn_answers(store: DatasetStore, revisions: Sequence[ComponentRevision]) -> set[str]:
    """Check all the answers on a listing in one batch, or the one being opened."""
    parts = {
        revision.id: answer["parts"]
        for revision in revisions
        if (answer := revision.editing_state.get("answer"))
    }
    if not parts:
        return set()
    live = {part["dataset"] for group in parts.values() for part in group if "version" not in part}
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        current = {
            dataset: head.dataset.latest_version
            for dataset, head in v2_versions.get_heads(tx, live).items()
        }
        shown = {
            page: {
                version
                for part in group
                if (version := part.get("version") or current.get(part["dataset"]))
            }
            for page, group in parts.items()
        }
        versions = set().union(*shown.values())
        withdrawn = {row.version_id for row in v2_versions.withdrawals_of(tx, sorted(versions))}
    return {page for page, named in shown.items() if not named.isdisjoint(withdrawn)}
