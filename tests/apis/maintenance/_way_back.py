"""A store that answers one read, the count of its version 2 definitions."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace


def store_of_version_2_definitions(count: int) -> SimpleNamespace:
    def fetch_one(sql: str) -> dict[str, int]:
        assert "spec_registry" in sql
        return {"count": count}

    return SimpleNamespace(transaction=lambda: nullcontext(SimpleNamespace(fetch_one=fetch_one)))
