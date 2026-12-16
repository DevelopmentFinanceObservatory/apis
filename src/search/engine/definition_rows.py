"""Store a definition row for every dataset an answer names, before any event names it.

`definitions_first` sits between `resolve_events` and the transport while
`DFO_V2_DEFINITION_ROWS` is on. It opens `spec_id.collecting_definitions` for the run, so the
function that hashes each `spec_` id (`spec_id.identity_spec_id`) hands it the definition it
hashed: a Spec's identity, a scope's base and compiled identity, a composite's components,
and the part of a derived whole (`PartScope.derived.part`), whose definition no event
contains. Before it passes an event on, it lists the `spec_` ids the event names that
the request has not settled yet and writes the definitions the run minted for them in one
statement.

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

import logging
import re
from collections.abc import AsyncGenerator, Collection, Iterable, Mapping
from contextlib import aclosing
from typing import TYPE_CHECKING, Protocol

from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.search.models.spec.spec_id import collecting_definitions
from dfo_apis.search.runtime.errors import EngineInfraError
from search.engine.events import Event, SentenceEvent

if TYPE_CHECKING:
    from dfo_apis.search.models.terms.identity import BaseIdentity
    from dfo_apis.stores.database.definition_rows import DefinitionRow

logger = logging.getLogger(__name__)

_SPEC_ID = re.compile(r"spec_[0-9a-f]{32}")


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


def named_ids(value: object) -> set[str]:
    """The `spec_` ids `value` names, at any depth."""
    named: set[str] = set()

    def visit(item: object) -> None:
        if isinstance(item, dict):
            for member in item.values():
                visit(member)
        elif isinstance(item, list):
            for member in item:
                visit(member)
        elif isinstance(item, str) and _SPEC_ID.fullmatch(item):
            named.add(item)

    visit(value)
    return named


def _row(definition: BaseIdentity) -> DefinitionRow:
    # Imported here so that Search loads the Datasets store only while the setting is on.
    from dfo_apis.stores.database.definition_rows import DefinitionRow

    return DefinitionRow(
        identity_version=definition.identity_version,
        definition=definition.model_dump(mode="json", exclude_none=True),
    )


async def _store(
    events: Iterable[Event],
    writer: DefinitionWriter,
    minted: Mapping[str, BaseIdentity],
    settled: set[str],
) -> None:
    named: set[str] = set()
    for event in events:
        named |= named_ids(event.model_dump(mode="json", exclude_none=True))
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
