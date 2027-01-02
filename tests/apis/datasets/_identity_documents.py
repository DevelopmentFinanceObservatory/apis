from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_spec_kit.identity import IDENTITY_VERSION


def identity_document(
    stat_var: str,
    *,
    entities: Mapping[str, Sequence[str]] | None = None,
    facets: Mapping[str, str] | None = None,
    window: Mapping[str, object] | None = None,
) -> dict[str, object]:
    document: dict[str, object] = {
        "identity_version": IDENTITY_VERSION,
        "shape": {"kind": "stat_var", "id": stat_var.removeprefix("dcid:")},
        "slots": [],
        "entities": {role: list(refs) for role, refs in (entities or {}).items()},
        "requested_window": dict(window or {"kind": "all"}),
    }
    if facets:
        document["facets"] = {axis: {"state": "value", "ref": ref} for axis, ref in facets.items()}
    return document
