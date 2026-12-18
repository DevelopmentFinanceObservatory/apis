"""The citation link of a v2 version: `{site}/v/{cv}`, outside the API major, so a citation
outlives `/v2`. `site` is the public site origin (`PublicSiteSettings.public_site_url`,
`DFO_PUBLIC_SITE_URL`), so an environment prints links to its own site; production's reads
`https://developmentfinance.org/v/cv_...`. `v2.citation_links` serves the path."""

from __future__ import annotations

CITE_PREFIX = "/v"


def cite_path(version_id: str) -> str:
    """The path of `version_id`'s citation link."""
    return f"{CITE_PREFIX}/{version_id}"


def cite_as(version_id: str, *, site: str) -> str:
    """The citation link of `version_id` under the public site origin `site`."""
    return site.rstrip("/") + cite_path(version_id)


__all__ = ["CITE_PREFIX", "cite_as", "cite_path"]
