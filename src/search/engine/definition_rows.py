"""Store a definition row for every dataset an answer names, before any event names it.

`definitions_first` sits between `resolve_events` and the transport while
`DFO_V2_DEFINITION_ROWS` is on. It opens `spec_id.collecting_definitions` for the run, so the
function that hashes each `spec_` id (`spec_id.identity_spec_id`) hands it the canonical bytes
it hashed, which become the row's definition: a Spec's identity, a scope's base and compiled
identity, a composite's components, and the part of a derived whole (`PartScope.derived.part`),
whose definition no event contains. At identity version 2 those bytes are the public form
`/v2` reads. Before it passes an event on, it lists the `spec_` ids in the event's `DatasetRef`
fields (`dataset_ref.dataset_refs`) that the request has not settled yet, and writes the
definitions the run minted for them in one statement. Free text, such as the question the
answer echoes, names no dataset.

An id the run named without minting it, such as one a cached answer or a posted entry
contains, passes one batched read (`DefinitionWriter.confirm`): registered, or with an
unexpired row, which the read renews. A registered identity version 2 id whose dataset the
daily delete removed gets its row back from the registry's bytes, since the answer is a use.
An id with neither ends the request with
`DefinitionRowsUnavailable` before the event is sent, and so does a failed write or read: a
retryable 503 `service_unavailable`, since a client would otherwise have an id that `/v2`
cannot build.

A `sentence` event names its part's Spec before the `response` event, so sentence events
wait for the next event and go out with it, as they already do
(`region.sentence_events.answer_events`).
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator, Collection, Iterable, Mapping
from contextlib import aclosing
from typing import TYPE_CHECKING, Protocol

from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    PartOrigin,
    ResolveRequest,
    ResubmitIdentityEntry,
    ResubmitPlaceholderEntry,
)
from dfo_apis.search.models.spec.spec_id import Minted, collecting_definitions
from dfo_apis.search.models.terms.dataset_ref import dataset_refs
from dfo_apis.search.runtime.errors import EngineInfraError
from search.engine.events import Event, SentenceEvent

if TYPE_CHECKING:
    from dfo_apis.stores.database.definition_rows import DefinitionRow

logger = logging.getLogger(__name__)


class _Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")
    v2_definition_rows: bool = False


def definition_rows_enabled() -> bool:
    """Whether `DFO_V2_DEFINITION_ROWS` is on, read on each call."""
    return _Settings().v2_definition_rows


class DefinitionWriter(Protocol):
    async def write(self, rows: Mapping[str, DefinitionRow]) -> None: ...

    async def confirm(self, dataset_ids: Collection[str]) -> set[str]: ...


class DefinitionRowsUnavailable(EngineInfraError):
    """The definition rows of an answer could not be stored, so the answer is not sent."""


def _row(minted: Minted) -> DefinitionRow:
    # Imported here so that Search loads the Datasets store only while the setting is on.
    from dfo_apis.stores.database.definition_rows import DefinitionRow

    return DefinitionRow(
        identity_version=minted.identity_version, definition=json.loads(minted.canonical)
    )


async def _store(
    events: Iterable[Event],
    writer: DefinitionWriter,
    minted: Mapping[str, Minted],
    settled: set[str],
) -> None:
    named: set[str] = set()
    for event in events:
        named |= dataset_refs(event)
    pending = named - settled
    if not pending:
        return
    rows = {spec_id: _row(minted[spec_id]) for spec_id in sorted(pending) if spec_id in minted}
    unminted = pending - rows.keys()
    try:
        if rows:
            await writer.write(rows)
        confirmed = await writer.confirm(unminted) if unminted else set()
    except Exception as exc:
        raise DefinitionRowsUnavailable("storing the answer's definition rows failed") from exc
    if unknown := sorted(unminted - confirmed):
        logger.error("definition_row_missing spec_ids=%s", ",".join(unknown))
        raise DefinitionRowsUnavailable("the answer names a dataset with no definition")
    settled |= pending


async def vetted_offers(request: ResolveRequest, writer: DefinitionWriter | None) -> ResolveRequest:
    """`request` with each posted origin's offers (`PartOrigin.offers`) cut to the ids that have a
    definition row, read in one batch (`DefinitionWriter.confirm`). A posted id is untrusted:
    one with no row, such as a client's own or one whose row expired, would be named by the
    answer with nothing to build it from, so it is left out and the count logged. Without a
    writer, or for a request that is not a dataset_resubmit, `request` is returned as it is.

    Raises:
        DefinitionRowsUnavailable: The read failed.
    """
    if writer is None or not isinstance(request.input, DatasetResubmitInput):
        return request
    entries = request.input.entries
    origins = [
        entry.origin
        for entry in entries
        if isinstance(entry, ResubmitIdentityEntry | ResubmitPlaceholderEntry)
        and entry.origin is not None
    ]
    posted = {offer for origin in origins for offer in origin.offers}
    if not posted:
        return request
    try:
        confirmed = await writer.confirm(posted)
    except Exception as exc:
        raise DefinitionRowsUnavailable(
            "reading the definition rows of posted offers failed"
        ) from exc
    if dropped := posted - confirmed:
        logger.warning("posted_offers_without_definition count=%d", len(dropped))
    else:
        return request

    def cut(origin: PartOrigin) -> PartOrigin:
        return origin.model_copy(
            update={"offers": [offer for offer in origin.offers if offer in confirmed]}
        )

    cut_entries = [
        entry.model_copy(update={"origin": cut(entry.origin)})
        if isinstance(entry, ResubmitIdentityEntry | ResubmitPlaceholderEntry)
        and entry.origin is not None
        else entry
        for entry in entries
    ]
    return request.model_copy(
        update={"input": request.input.model_copy(update={"entries": cut_entries})}
    )


async def definitions_first(
    events: AsyncGenerator[Event], writer: DefinitionWriter
) -> AsyncGenerator[Event]:
    """Pass `events` on, each after the definitions of the ids it names are stored."""
    settled: set[str] = set()
    held: list[Event] = []
    with collecting_definitions() as minted:
        async with aclosing(events) as stream:
            async for event in stream:
                if isinstance(event, SentenceEvent):
                    held.append(event)
                    continue
                batch, held = [*held, event], []
                await _store(batch, writer, minted, settled)
                for item in batch:
                    yield item
        if held:
            await _store(held, writer, minted, settled)
            for item in held:
                yield item
