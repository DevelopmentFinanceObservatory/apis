"""Read identifiers actually present in a native Search answer."""

from __future__ import annotations

from collections.abc import Mapping

from search.eval.checks.base import PartView


def dataset_ids(part: PartView) -> list[str] | None:
    """Return every named dataset only when the candidate projection is complete."""
    if part.status == "candidates":
        candidates = part.body.get("candidates")
        if not isinstance(candidates, list) or part.body.get("candidates_total") != len(candidates):
            return None
        if not all(isinstance(candidate, Mapping) for candidate in candidates):
            return None
        refs = [candidate.get("dataset") for candidate in candidates]
    else:
        refs = [part.body.get("dataset")]
    if not refs:
        return None
    ids = []
    for ref in refs:
        if not isinstance(ref, Mapping):
            return None
        dataset_id = ref.get("id")
        if not isinstance(dataset_id, str) or not dataset_id:
            return None
        ids.append(dataset_id)
    return ids if len(ids) == len(set(ids)) else None
