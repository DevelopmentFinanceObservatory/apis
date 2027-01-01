"""The citation link of a v2 version is `{site}/v/{cv}`, outside the API major, so a citation
outlives `/v2`.
"""

from __future__ import annotations

CITE_PREFIX = "/v"


def cite_path(version_id: str) -> str:
    return f"{CITE_PREFIX}/{version_id}"


def cite_as(version_id: str, *, site: str) -> str:
    return site.rstrip("/") + cite_path(version_id)


__all__ = ["CITE_PREFIX", "cite_as", "cite_path"]
