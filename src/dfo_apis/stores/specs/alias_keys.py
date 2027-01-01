"""The stored names an image's alias table would rename.

A first name never changes: an alias row keyed by a name that a stored definition or definition row
contains would move the id an answer computes away from the stored one. A match in JSON text is
confirmed by parsing, so only rows that contain the key are named.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator, Mapping
from typing import Any, cast

from dfo_apis.stores.database.definition_rows import KIND as DEFINITION_ROW_KIND
from dfo_apis.stores.database.store import Transaction


def held_alias_keys(tx: Transaction, keys: Collection[str]) -> dict[str, list[str]]:
    """Each key that a stored document contains, with those documents' ids."""
    if not keys:
        return {}
    patterns = [f"%{_like_escaped(json.dumps(key, ensure_ascii=False))}%" for key in keys]
    registry = tx.fetch_all(
        "SELECT spec_id AS id, convert_from(identity_bytes, 'UTF8') AS document "
        "FROM datasets.spec_registry "
        "WHERE convert_from(identity_bytes, 'UTF8') LIKE ANY(%s)",
        (patterns,),
    )
    definition_rows = tx.fetch_all(
        "SELECT key_hash AS id, convert_from(payload, 'UTF8') AS document "
        "FROM datasets.memo WHERE kind = %s AND convert_from(payload, 'UTF8') LIKE ANY(%s)",
        (DEFINITION_ROW_KIND, patterns),
    )
    documents = [
        *((row["id"], json.loads(cast(str, row["document"]))) for row in registry),
        *(
            (row["id"], json.loads(cast(str, row["document"])).get("definition"))
            for row in definition_rows
        ),
    ]
    held: dict[str, set[str]] = {}
    for document_id, document in documents:
        names = set(_strings(document))
        for key in keys:
            if key in names:
                held.setdefault(key, set()).add(cast(str, document_id))
    return {key: sorted(ids) for key, ids in sorted(held.items())}


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _like_escaped(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
