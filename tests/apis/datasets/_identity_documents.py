"""Version 1 identity documents, whose `spec_` ids the registry holds and `/v2` reads."""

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
    """The identity of `stat_var` at `entities`, pinned to the ref each facet of `facets`
    names, over every year unless `window` is given."""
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
