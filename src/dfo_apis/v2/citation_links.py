"""`GET /v/{cv}` and `GET /v/{cv}/data`, the citation link of a v2 version.

- `GET /v/{cv}` answers a request whose `Accept` prefers `text/html` (`prefers_html`) with the
  version's landing page (`landing_page`), which for an expired version gives the expiry date and
  the request that rebuilds it in place of its links, and any other request `303` to the version
  under its dataset (`/v2/datasets/{id}/versions/{cv}`).
- `GET /v/{cv}/data?format=` answers `303` to the version's data link in that format.

A withdrawn version answers `410 version_withdrawn`, or `version_replaced` when a successor
replaced it (`versions.withdrawal_problem`), and `GET /v/{cv}` gives a request that prefers
`text/html` a page that says so (`withdrawn_page`) with the same status. An id with no version row `404 version_unknown`,
and one outside the `cv_` grammar `404 not_found`.
The `200` and the `303` are served in the `short` class, and the `410` page and the problems
`no-store`. Each of
these answers varies on `Accept`. A `format` outside `CitedFormat` answers `400
request_invalid` naming the parameter. Neither route reads `If-None-Match` or sends an `ETag`.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Query, Request, Response

from dfo_apis.citations import CITE_PREFIX, cite_as
from dfo_apis.datasets.versions.manifests.description_facts import reader_warnings
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import RuntimeCell
from dfo_apis.v2.versions import (
    cite_text,
    data_href,
    rebuild_request,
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


@dataclass(frozen=True)
class CitedVersion:
    """The version row a citation link names, when its data were built
    (`v2_versions.data_built_at`), and whether it has expired on the database clock."""

    version: Version
    data_built_at: datetime | None
    expired: bool


def cited_version(cell: RuntimeCell, version_id: str) -> CitedVersion:
    """The version of `version_id`, expired or not.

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


def _cited_version(cell: RuntimeCell, version_id: str) -> CitedVersion:
    if not _VERSION_ID.fullmatch(version_id):
        raise ProblemError("not_found", detail=f"No version {version_id}.")
    with cell.get().store.transaction(deadline=bounded_deadline(None)) as tx:
        withdrawal = v2_versions.get_withdrawal(tx, version_id)
        if withdrawal is not None:
            raise withdrawal_problem(tx, withdrawal)
        version = v2_versions.get_version(tx, version_id)
        if version is None:
            raise version_unknown(version_id)
        return CitedVersion(
            version=version,
            data_built_at=v2_versions.data_built_at(tx, version),
            expired=version.expires_at is not None
            and version.expires_at <= v2_versions.database_now(tx),
        )


def _sources(facts: Mapping[str, object]) -> str:
    """Each source the `facts` cite, with its page, publisher, the text the publisher asks to be
    cited by, and licence. Empty where they cite none."""
    items: list[str] = []
    for entry in cast("Sequence[Mapping[str, str]]", facts.get("citation") or ()):
        name, url = html.escape(entry["source"]), entry.get("url", "")
        if url.startswith(("https://", "http://")):
            name = f'<a href="{html.escape(url)}">{name}</a>'
        said = [name]
        if publisher := entry.get("publisher"):
            said.append(f"Publisher: {html.escape(publisher)}")
        if attribution := entry.get("attribution"):
            said.append(f"Cite the publisher as: {html.escape(attribution)}")
        if licence := entry.get("licence"):
            said.append(f"Licence: {html.escape(licence)}")
        items.append(f"<li>{'<br>'.join(said)}</li>")
    if not items:
        return ""
    return f"<h2>Sources</h2><ul>{''.join(dict.fromkeys(items))}</ul>"


def landing_page(cited: CitedVersion, *, site: str) -> str:
    """The HTML landing page of the version `cited`: its title, sentence, dataset, build time, for
    a calculation when its data were built where that is known, what a reader of its figures should
    know (`reader_warnings`), citation, sources (`_sources`), the date until which it is kept and the
    links of its facts and its CSV and Parquet files. An expired version's page has the date it expired and the
    request that rebuilds it instead of those links, which answer `410`."""
    version, data_built_at = cited.version, cited.data_built_at
    title = v2_versions.version_title(version.facts) or version.version_id
    sentence = version.facts.get("sentence")
    says = f"<p>{html.escape(str(sentence))}</p>" if sentence and sentence != title else ""
    notes = "".join(
        f"<li>{html.escape(str(warning['detail']))}</li>"
        for warning in reader_warnings(version.facts)
    )
    link = cite_as(version.version_id, site=site)
    text = cite_text(version, data_built_at=data_built_at)
    data_of = (
        f" from data of {wire_time(data_built_at)}" if version.inputs and data_built_at else ""
    )
    if cited.expired and version.expires_at is not None:
        rebuild = rebuild_request(version.dataset_id, version.version_id)
        access = (
            f"<p>This version expired on {wire_time(version.expires_at)}, so its facts and files "
            "can no longer be read. To build it again, send "
            f"<code>{rebuild['method']} {html.escape(site.rstrip('/') + rebuild['href'])}</code> "
            f"with the JSON body <code>{html.escape(json.dumps(rebuild['body']))}</code>.</p>"
        )
    else:
        files = "".join(
            f'<li><a href="{html.escape(data_href(version.dataset_id, version.version_id, name))}">'
            f"{name.upper()}</a></li>"
            for name in ("csv", "parquet")
        )
        kept = (
            f"<p>This version is kept until {wire_time(version.expires_at)}, unless saved work uses it. "
            "Download the files to keep the figures for longer.</p>"
            if version.expires_at is not None
            else ""
        )
        facts = html.escape(version_href(version.dataset_id, version.version_id))
        access = f'{kept}<p><a href="{facts}">Version facts</a></p><ul>{files}</ul>'
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title></head><body>"
        f"<h1>{html.escape(title)}</h1>{says}"
        f"<p>Version {html.escape(version.version_id)} of dataset "
        f"{html.escape(version.dataset_id)}, built {wire_time(version.built_at)}{data_of}.</p>"
        f"{f'<h2>About these figures</h2><ul>{notes}</ul>' if notes else ''}"
        f"<p>Cite as {html.escape(text + ', ' if text else '')}"
        f'<a href="{html.escape(link)}">{html.escape(link)}</a></p>'
        f"{_sources(version.facts)}{access}</body></html>\n"
    )


def withdrawn_page(version_id: str, problem: ProblemError) -> str:
    """The HTML page of the withdrawn or replaced `version_id`, from the `410` its JSON reader gets:
    what that says, and a link to the facts of the version that replaced it where one can be read."""
    title = "Version replaced" if problem.code == "version_replaced" else "Version withdrawn"
    following = "".join(
        f'<p><a href="{html.escape(item["href"])}">Facts of the version that replaced it</a></p>'
        for item in problem.next_requests or ()
    )
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        f"<title>{title}</title></head><body><h1>{title}</h1>"
        f"<p>{html.escape(problem.detail or version_id)}"
        f" Its figures can no longer be read.</p>{following}</body></html>\n"
    )


def _headers(**extra: str) -> dict[str, str]:
    return {"Cache-Control": CacheClass.SHORT.cache_control, "Vary": "Accept", **extra}


def citation_router(cell: RuntimeCell, *, site: str) -> APIRouter:
    """`GET /v/{cv}` and `GET /v/{cv}/data`, reading versions through the runtime in `cell`,
    with landing pages that cite under the public site origin `site`."""
    router = APIRouter()

    @router.get(CITE_PREFIX + "/{version_id}")
    @page_handler
    def cited_page(version_id: str, request: Request) -> Response:
        page = prefers_html(request.headers.get("accept"))
        try:
            cited = cited_version(cell, version_id)
        except ProblemError as problem:
            if not page or problem.code not in ("version_withdrawn", "version_replaced"):
                raise
            return Response(
                withdrawn_page(version_id, problem),
                status_code=410,
                media_type="text/html",
                headers=_headers(**{"Cache-Control": CacheClass.NO_STORE.cache_control}),
            )
        if page:
            return Response(
                landing_page(cited, site=site),
                media_type="text/html",
                headers=_headers(),
            )
        location = version_href(cited.version.dataset_id, cited.version.version_id)
        return Response(status_code=303, headers=_headers(Location=location))

    @router.get(CITE_PREFIX + "/{version_id}/data")
    @page_handler
    def cited_data(version_id: str, format: Annotated[CitedFormat, Query()] = "csv") -> Response:
        version = cited_version(cell, version_id).version
        location = data_href(version.dataset_id, version.version_id, format)
        return Response(status_code=303, headers=_headers(Location=location))

    return router


__all__ = [
    "CitedVersion",
    "citation_router",
    "cited_version",
    "landing_page",
    "prefers_html",
    "withdrawn_page",
]
