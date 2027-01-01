from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel


def _contract(schema: type[BaseModel]) -> type[BaseModel]:
    """`bind_schema(size)` subclasses under the same name, and the menu is in the hashed prompt, so
    every size shares one fingerprint.
    """
    return next(
        base
        for base in reversed(schema.__mro__)
        if issubclass(base, BaseModel) and base.__name__ == schema.__name__
    )


def schema_fingerprint(schema: type[BaseModel]) -> str:
    canonical = json.dumps(
        _contract(schema).model_json_schema(), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha1(canonical.encode()).hexdigest()[:12]


def fixture_key(schema: type[BaseModel], system: str, prompt: str) -> str:
    """`Name@fingerprint:sha1(system + chr(1) + prompt)`. The fingerprint moves when the contract's
    fields change, so a response never replays into another schema.
    """
    digest = hashlib.sha1((system + "\x01" + prompt).encode()).hexdigest()
    return f"{schema.__name__}@{schema_fingerprint(schema)}:{digest}"
