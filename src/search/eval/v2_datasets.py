"""Read public dataset definitions for native answer scoring."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import httpx

from search.eval.apis_auth import apis_auth


class DatasetUnknown(httpx.HTTPStatusError):
    """The public dataset route confirms that this exact dataset does not exist."""


def dataset_reader(
    url: str, *, client: httpx.Client | None = None
) -> Callable[[str], dict[str, Any]]:
    """Read each named dataset once; never substitute a redirect or a different identity."""
    cached: dict[str, dict[str, Any]] = {}

    def read(dataset_id: str) -> dict[str, Any]:
        if dataset_id not in cached:
            path = f"{url.rstrip('/')}/v2/datasets/{quote(dataset_id, safe='')}"
            if client is None:
                response = httpx.get(path, auth=apis_auth(), timeout=90, follow_redirects=False)
            else:
                response = client.get(path, follow_redirects=False)
            if response.status_code == 404:
                try:
                    problem = response.json()
                except ValueError:
                    problem = None
                if (
                    isinstance(problem, dict)
                    and isinstance(problem.get("type"), str)
                    and bool(problem["type"])
                    and type(problem.get("status")) is int
                    and problem["status"] == 404
                    and problem.get("code") == "dataset_unknown"
                    and problem.get("action") == "fix"
                ):
                    raise DatasetUnknown(
                        "dataset unknown", request=response.request, response=response
                    )
            response.raise_for_status()
            try:
                body = response.json()
                if not isinstance(body, dict) or body.get("id") != dataset_id:
                    raise ValueError("dataset identity does not match the answer")
                if body.get("kind") not in ("base", "derived"):
                    raise ValueError("unknown dataset kind")
            except (ValueError, TypeError) as error:
                raise httpx.RemoteProtocolError(
                    f"invalid dataset response: {error}", request=response.request
                ) from error
            cached[dataset_id] = body
        return cached[dataset_id]

    return read
