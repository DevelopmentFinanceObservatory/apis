"""List the Classes and Properties the UN System Data Commons declares.

The UN front door answers HTTP 429 when busy, and the graph sometimes repeats a page token it has
already given. Both are retried on the page they hit, one request at a time.

A term is kept when any provenance outside base Data Commons declares it, so a base-named Class the
UN declares again is kept. The others are base terms, which the default list serves.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Collection, Iterator
from typing import Final, Protocol

from dfo_apis.graph.schema.schema_document import (
    TERM_LISTING_CAP,
    SchemaListingTruncatedError,
    TermKind,
    declared_by,
    fold_listings,
    schema_term,
)
from dfo_apis.graph.schema.schema_models import SchemaTerms
from dfo_data_tools.datacommons.graph.errors import GraphNotAdvancingError, GraphReadError
from dfo_data_tools.datacommons.graph.wire.records import ArcSubject
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.node_reads import (
    MAX_PAGES,
    REPEATED_PAGE_WAITS_SECONDS,
    STALLED_PAGE_LIMIT,
)

logger = logging.getLogger(__name__)

UN_TERMS_RATE_LIMIT_WAITS_SECONDS: Final[tuple[float, ...]] = (5.0, 15.0)
"""One budget for the whole build."""

UN_TERMS_MIN_READ_SECONDS: Final[float] = 5.0
"""The time a wait must leave before the deadline for the read that follows it."""

_NODE_PATH: Final[str] = "/v2/node"
_RATE_LIMITED: Final[int] = 429
_KINDS: Final[tuple[TermKind, ...]] = ("Class", "Property")
_LOGGED_DCIDS: Final[int] = 10


class UnTermsRateLimitedError(GraphReadError):
    """The UN front door still answered 429 when the waits were spent or the next would not fit
    before the deadline. `retry_after` is the last response's, in seconds."""

    def __init__(self, *args: object, retry_after: float | None = None) -> None:
        super().__init__(*args, upstream_status=_RATE_LIMITED)
        self.retry_after = retry_after


class UnTermsListingEmptyError(GraphReadError):
    """A listing named no term the UN declares, which a deployment mid-reload answers."""

    def __init__(self, kind: TermKind) -> None:
        super().__init__(f"the UN deployment's {kind} <-typeOf lists no term the UN declares")
        self.kind = kind


class UnTermsReader(Protocol):
    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict: ...


class Pages:
    """The page requests of one build, with its shared 429 budget, deadline and stop event."""

    def __init__(self, reader: UnTermsReader, *, deadline: float, stop: threading.Event) -> None:
        self._reader = reader
        self._deadline = deadline
        self._stop = stop
        self._rate_limit_waits: Iterator[float] = iter(UN_TERMS_RATE_LIMIT_WAITS_SECONDS)

    def page(self, kind: str, token: str | None, given: set[str]) -> dict:
        """One page of `kind <-typeOf` whose next token, if any, is not in `given`."""
        payload: dict = {"nodes": [kind], "property": "<-typeOf"}
        if token is not None:
            payload["nextToken"] = token
        repeat_waits = iter(REPEATED_PAGE_WAITS_SECONDS)
        while True:
            body = self._post(kind, payload)
            if body.get("nextToken") not in given:
                return body
            wait = next(repeat_waits, None)
            if wait is None or not self._fits(wait):
                raise GraphNotAdvancingError(
                    f"the UN deployment repeated a nextToken paging {kind} <-typeOf",
                    dcid=kind,
                    property="typeOf",
                )
            logger.info("UN terms: %s listing repeated a page token, waiting %.0f s", kind, wait)
            self._sleep(wait)

    def _post(self, kind: str, payload: dict) -> dict:
        while True:
            if self._stop.is_set():
                raise GraphReadError("the UN terms build stopped for shutdown")
            try:
                return self._reader.post(_NODE_PATH, payload, deadline=self._deadline)
            except GraphReadError as exc:
                if exc.upstream_status != _RATE_LIMITED:
                    raise
                budget = next(self._rate_limit_waits, None)
                wait = max(budget, exc.retry_after or 0.0) if budget is not None else None
                if wait is None or not self._fits(wait):
                    raise UnTermsRateLimitedError(
                        f"the UN deployment answered 429 paging {kind} <-typeOf",
                        retry_after=exc.retry_after,
                    ) from exc
                logger.info("UN terms: %s listing answered 429, waiting %.0f s", kind, wait)
            self._sleep(wait)

    def _fits(self, wait: float) -> bool:
        return time.monotonic() + wait + UN_TERMS_MIN_READ_SECONDS < self._deadline

    def _sleep(self, wait: float) -> None:
        if self._stop.wait(wait):
            raise GraphReadError("the UN terms build stopped for shutdown")


def build_un_terms(
    *,
    reader: UnTermsReader,
    catalogue: Catalogue,
    deadline: float,
    stop: threading.Event | None = None,
) -> SchemaTerms:
    """Every Class and Property the UN declares, sorted by `ref`. `generation` is `None`, since the
    UN deployment serves no token. `stop` ends any wait and fails the build.

    Raises `GraphReadError` for a failed or stalled listing, and its subclasses
    `SchemaListingTruncatedError`, `UnTermsListingEmptyError` and `UnTermsRateLimitedError`.
    """
    pages = Pages(reader, deadline=deadline, stop=stop if stop is not None else threading.Event())
    listings = [(kind, _list(pages, kind)) for kind in _KINDS]
    for kind, subjects in listings:
        if not any(_declared_by_un(subject.provenances, catalogue) for subject in subjects):
            raise UnTermsListingEmptyError(kind)
    listed = fold_listings(listings)
    unsourced = sorted(dcid for dcid, term in listed.items() if not term.provenances)
    if unsourced:
        logger.warning(
            "UN terms left out %d terms with no listed provenance, among them %s",
            len(unsourced),
            unsourced[:_LOGGED_DCIDS],
        )
    terms = [
        schema_term(dcid, term, declared_by="un_system")
        for dcid, term in sorted(listed.items())
        if _declared_by_un(term.provenances, catalogue)
    ]
    return SchemaTerms(generation=None, terms=terms)


def _declared_by_un(provenances: Collection[str], catalogue: Catalogue) -> bool:
    return bool(provenances) and declared_by(provenances, catalogue=catalogue) != "base"


def _list(pages: Pages, kind: TermKind) -> list[ArcSubject]:
    """The distinct subjects of `kind <-typeOf`, each merged over its entries."""
    names: dict[str, set[str]] = {}
    provenances: dict[str, set[str]] = {}
    given: set[str] = set()
    token: str | None = None
    idle_pages = 0
    for _ in range(MAX_PAGES):
        body = pages.page(kind, token, given)
        advanced = False
        node = (body.get("data") or {}).get(kind) or {}
        for entry in ((node.get("arcs") or {}).get("typeOf") or {}).get("nodes", []):
            if not (dcid := entry.get("dcid")):
                continue
            if dcid not in names:
                names[dcid] = set()
                provenances[dcid] = set()
                advanced = True
            if name := entry.get("name"):
                names[dcid].add(name)
            provenance = entry.get("provenanceId")
            if provenance and provenance not in provenances[dcid]:
                provenances[dcid].add(provenance)
                advanced = True
        if len(names) > TERM_LISTING_CAP:
            raise SchemaListingTruncatedError(
                f"the UN deployment's {kind} <-typeOf lists more than {TERM_LISTING_CAP} subjects"
            )
        token = body.get("nextToken")
        if token is None:
            return [
                ArcSubject(
                    dcid=dcid,
                    names=tuple(sorted(names[dcid])),
                    provenances=tuple(sorted(provenances[dcid])),
                )
                for dcid in names
            ]
        idle_pages = 0 if advanced else idle_pages + 1
        if idle_pages >= STALLED_PAGE_LIMIT:
            break
        given.add(token)
    raise GraphNotAdvancingError(
        f"the UN deployment's {kind} <-typeOf stopped advancing",
        dcid=kind,
        property="typeOf",
    )
