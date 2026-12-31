"""`GET /v/{cv}` and `GET /v/{cv}/data`, the citation link of a v2 version.

- `GET /v/{cv}` answers a request whose `Accept` prefers `text/html` (`prefers_html`) with the
  version's landing page (`landing_page`), and any other request `303` to the version under
  its dataset (`/v2/datasets/{id}/versions/{cv}`).
- `GET /v/{cv}/data?format=` answers `303` to the version's data link in that format.

A withdrawn version answers `410 version_withdrawn`, or `version_replaced` when a successor
replaced it (`versions.withdrawal_problem`), an id with no version row `404 version_unknown`,
and an id outside the `cv_` grammar `404 not_found`.
The `200` and the `303` are served in the `short` class, and the problems `no-store`. Each of
these answers varies on `Accept`. A `format` outside `CitedFormat` answers `400
request_invalid` naming the parameter. Neither route reads `If-None-Match` or sends an `ETag`.
"""

from __future__ import annotations

import html
import re
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request, Response

from dfo_apis.citations import CITE_PREFIX, cite_as
from dfo_apis.datasets.versions.manifests.description_facts import reader_warnings
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import RuntimeCell
from dfo_apis.v2.versions import (
    data_href,
    version_href,
    version_unknown,
    wire_time,
    withdrawal_problem,
)
from dfo_apis.v2.work import page_handler
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

_VERSION_ID = re.compile(r"cv_[0-9a-f]{32}")

CitedFormat = Literal["csv", "parquet", "frame", "xlsx", "bundle", "json"]


def prefers_html(accept: str | None) -> bool:
    """Whether the `Accept` value `accept` ranks `text/html` at a quality above zero and at
    least as high as every other media range it names, a browser's navigation among them. No
    header, `*/*` alone or a JSON client is no."""
    best_html = 0.0
    best_other = 0.0
    for part in (accept or "").split(","):
        media, *params = (item.strip() for item in part.split(";"))
        if not media:
            continue
        quality = 1.0
        for param in params:
            name, _, value = param.partition("=")
            if name.strip() == "q":
                try:
                    quality = float(value)
                except ValueError:
                    quality = 0.0
        if media.lower() in ("text/html", "application/xhtml+xml"):
            best_html = max(best_html, quality)
        elif media != "*/*":
            best_other = max(best_other, quality)
    return best_html > 0 and best_html >= best_other


def cited_version(cell: RuntimeCell, version_id: str) -> tuple[Version, datetime | None]:
    """The version row of `version_id`, and when its data were
    built (`v2_versions.data_built_at`).

    Raises:
        ProblemError: `410` for a withdrawn or replaced version, `404 version_unknown` for
            an id with no row, and `404 not_found` for one outside the `cv_` grammar, each
            with `Vary: Accept`.
    """
    try:
        return _cited_version(cell, version_id)
    except ProblemError as problem:
        problem.headers = {**(problem.headers or {}), "Vary": "Accept"}
        raise


def _cited_version(cell: RuntimeCell, version_id: str) -> tuple[Version, datetime | None]:
    if not _VERSION_ID.fullmatch(version_id):
        raise ProblemError("not_found", detail=f"No version {version_id}.")
    with cell.get().store.transaction(deadline=bounded_deadline(None)) as tx:
        withdrawal = v2_versions.get_withdrawal(tx, version_id)
        if withdrawal is not None:
            raise withdrawal_problem(tx, withdrawal)
        version = v2_versions.get_version(tx, version_id)
        if version is None:
            raise version_unknown(version_id)
        return version, v2_versions.data_built_at(tx, version)


def landing_page(version: Version, *, data_built_at: datetime | None, site: str) -> str:
    """The HTML landing page of `version`: its title, sentence, dataset, build time, for a
    calculation when its data were built (`v2_versions.data_built_at`) where that is known, what a
    reader of its figures should know (`reader_warnings`), citation link with the date until which
    the version is kept, and the links of its CSV and Parquet files."""
    title = v2_versions.version_title(version.facts) or version.version_id
    sentence = version.facts.get("sentence")
    says = f"<p>{html.escape(str(sentence))}</p>" if sentence and sentence != title else ""
    notes = "".join(
        f"<li>{html.escape(str(warning['detail']))}</li>"
        for warning in reader_warnings(version.facts)
    )
    kept = (
        f"<p>This version is kept until {wire_time(version.expires_at)}, unless saved work uses it. "
        "Download the files to keep the figures for longer.</p>"
        if version.expires_at is not None
        else ""
    )
    link = cite_as(version.version_id, site=site)
    data_of = (
        f" from data of {wire_time(data_built_at)}" if version.inputs and data_built_at else ""
    )
    files = "".join(
        f'<li><a href="{html.escape(data_href(version.dataset_id, version.version_id, name))}">'
        f"{name.upper()}</a></li>"
        for name in ("csv", "parquet")
    )
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title></head><body>"
        f"<h1>{html.escape(title)}</h1>{says}"
        f"<p>Version {html.escape(version.version_id)} of dataset "
        f"{html.escape(version.dataset_id)}, built {wire_time(version.built_at)}{data_of}.</p>"
        f"{f'<h2>About these figures</h2><ul>{notes}</ul>' if notes else ''}"
        f'<p>Cite as <a href="{html.escape(link)}">{html.escape(link)}</a></p>{kept}'
        f'<p><a href="{html.escape(version_href(version.dataset_id, version.version_id))}">'
        "Version facts</a></p>"
        f"<ul>{files}</ul></body></html>\n"
    )


def _headers(**extra: str) -> dict[str, str]:
    return {"Cache-Control": CacheClass.SHORT.cache_control, "Vary": "Accept", **extra}


def citation_router(cell: RuntimeCell, *, site: str) -> APIRouter:
    """`GET /v/{cv}` and `GET /v/{cv}/data`, reading versions through the runtime in `cell`,
    with landing pages that cite under the public site origin `site`."""
    router = APIRouter()

    @router.get(CITE_PREFIX + "/{version_id}")
    @page_handler
    def cited(version_id: str, request: Request) -> Response:
        version, data_built_at = cited_version(cell, version_id)
        if prefers_html(request.headers.get("accept")):
            return Response(
                landing_page(version, data_built_at=data_built_at, site=site),
                media_type="text/html",
                headers=_headers(),
            )
        location = version_href(version.dataset_id, version.version_id)
        return Response(status_code=303, headers=_headers(Location=location))

    @router.get(CITE_PREFIX + "/{version_id}/data")
    @page_handler
    def cited_data(version_id: str, format: Annotated[CitedFormat, Query()] = "csv") -> Response:
        version, _ = cited_version(cell, version_id)
        location = data_href(version.dataset_id, version.version_id, format)
        return Response(status_code=303, headers=_headers(Location=location))

    return router


__all__ = ["citation_router", "cited_version", "landing_page", "prefers_html"]
