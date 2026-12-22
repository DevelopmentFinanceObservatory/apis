"""Purge the website's dataset-file tags after a takedown commits."""

from __future__ import annotations

import re
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import batched

import httpx
from pydantic import SecretStr
from pydantic_settings import BaseSettings

_TAG_LIMIT = 100
_ZONE = re.compile(r"[0-9a-f]{32}", re.IGNORECASE)


class EdgePurgeFailed(RuntimeError):
    """The edge purge is unconfigured or did not succeed."""

    message_quotes_no_row = True


class _EdgeSettings(BaseSettings):
    dfo_edge_purge_dataset_files: bool = True
    cloudflare_zone_id: str | None = None
    cloudflare_purge_api_token: SecretStr | None = None


@dataclass(frozen=True, slots=True)
class EdgePurge:
    """Credentials for a single zone's tag purge operation."""

    zone_id: str
    token: SecretStr


def configured_purge() -> EdgePurge | None:
    """Check the purge credentials before writing any takedown state."""
    settings = _EdgeSettings()
    if not settings.dfo_edge_purge_dataset_files:
        return None
    zone_id = settings.cloudflare_zone_id
    token = settings.cloudflare_purge_api_token
    if zone_id is None or _ZONE.fullmatch(zone_id) is None:
        raise EdgePurgeFailed("CLOUDFLARE_ZONE_ID must name the website's cache zone")
    if token is None or not token.get_secret_value().strip():
        raise EdgePurgeFailed("CLOUDFLARE_PURGE_API_TOKEN is required to purge dataset files")
    return EdgePurge(zone_id=zone_id, token=token)


def purge_dataset_files(
    content_versions: Iterable[str], *, config: EdgePurge, client: httpx.Client | None = None
) -> int:
    """Remove only the requested dataset version tags, in Cloudflare's bounded batches."""
    tags = sorted(set(content_versions))
    if not tags:
        return 0
    endpoint = f"https://api.cloudflare.com/client/v4/zones/{config.zone_id}/purge_cache"
    headers = {"Authorization": f"Bearer {config.token.get_secret_value()}"}
    transport = nullcontext(client) if client is not None else httpx.Client(timeout=10.0)
    with transport as http:
        for group in batched(tags, _TAG_LIMIT):
            try:
                response = http.post(endpoint, headers=headers, json={"tags": list(group)})
                response.raise_for_status()
                body = response.json()
            except httpx.HTTPStatusError as exc:
                raise EdgePurgeFailed(
                    f"dataset tag purge returned HTTP {exc.response.status_code}"
                ) from exc
            except (httpx.RequestError, ValueError) as exc:
                raise EdgePurgeFailed("dataset tag purge did not return a confirmation") from exc
            if not isinstance(body, dict) or body.get("success") is not True:
                raise EdgePurgeFailed("Cloudflare did not acknowledge the dataset tag purge")
    return len(tags)
