"""The stored names an image's alias table would rename.

A first name never changes. An alias row of the identity rules
(`taxonomy/aliases.json`, `IdentityRules.aliases`) maps a new name to a name already in use,
and no name a stored definition contains is ever an alias key. Canonicalisation applies the
table to every identity it reads, so a row keyed by a stored name would rename that
definition's refs and move the id an answer computes for it away from its stored id.

`held_alias_keys` finds every alias key a stored document contains. The stored documents
with names are the registry's definitions (`datasets.spec_registry.identity_bytes`, every
identity version, bases and derives, since a version 1 definition is imported through the
table) and the definition rows answers write (`datasets.memo` rows of kind `definition`). A
name sits in a document as a JSON string, an object key or a value, so a row is a candidate
when its JSON text contains the key's quoted JSON encoding. A candidate is confirmed by
parsing it and comparing every key and string value with the key, so the check names exactly
the rows that contain the key. A key equal to a member name of the schema, such as `shape`,
would be found in every row. No node name is one.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator, Mapping
from typing import Any, cast

from dfo_apis.stores.database.definition_rows import KIND as DEFINITION_ROW_KIND
from dfo_apis.stores.database.store import Transaction


def held_alias_keys(tx: Transaction, keys: Collection[str]) -> dict[str, list[str]]:
    """Each of the alias keys `keys` a stored document contains, with the sorted ids of the
    documents that contain it, read in `tx`. Empty `keys` reads nothing."""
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
    """Every object key and string value in the JSON value `value`."""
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
    """`text` as a literal in a `LIKE` pattern, whose escape character is the backslash."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
