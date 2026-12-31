"""What a public base definition counts of a provider's aid, in the words of an answer's options."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.scope_conventions import PROVIDER_SCOPE_LABELS
from dfo_data_tools.indexes.code_index.views.provider_scope import counted_provider_scope


def provider_scope_words(definition: Mapping[str, Any]) -> str | None:
    """What the figures of the public base `definition` count of a provider's aid, such as
    "bilateral flows only". `None` for a dataset that declares nothing of it."""
    table, _, _ = str(definition.get("family") or "").partition("@")
    roles = definition.get("roles") or {}
    shape = definition.get("shape") or {}
    pinned = (definition.get("facets") or {}).get("provenance")
    codes = {
        slot: code
        for slot, binding in (shape.get("slots") or {}).items()
        if isinstance(
            code := binding.get("exact") if isinstance(binding, Mapping) else binding, str
        )
    }
    scope = counted_provider_scope(
        table,
        provenance=pinned if isinstance(pinned, str) else None,
        measure=shape.get("measure"),
        codes=codes,
        providers=roles.get("provider") or (),
        recipients=roles.get("recipient") or (),
        index=current_release().views.code_index,
    )
    return PROVIDER_SCOPE_LABELS[scope] if scope is not None else None
