"""Store a definition row for every dataset an answer names, before any event names it.

`definitions_first` sits between `resolve_events` and the transport while
`DFO_V2_DEFINITION_ROWS` is on. Before it passes an event on, it writes in one statement the
definitions of the `spec_` ids the event names that this request has not stored yet. A
definition is every `{spec_id, identity}` pair in the event: a Spec's `definition`, a scope's
`base` and `compiled`. A `sentence` event names its part's Spec before the `response` event
contains that Spec's definition, so sentence events wait for the next event and go out with
it, as they already do (`region.sentence_events.answer_events`).

An id an event names without its definition beside it, such as the part of a derived whole
(`PartScope.derived.part`), is logged once as a warning and has no row until a later event of
the request carries its definition. A failed write ends the request with
`DefinitionRowsUnavailable`, a retryable 503 `service_unavailable`, since a client would
otherwise have an id that `/v2` cannot build.
"""

from __future__ import annotations

import logging
import re
from collections.abc import AsyncGenerator, Iterable, Mapping
from contextlib import aclosing
from typing import TYPE_CHECKING, Protocol

from dfo_spec_kit.identity import IDENTITY_VERSION as SPEC1
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.search.runtime.errors import EngineInfraError
from search.engine.events import Event, SentenceEvent

if TYPE_CHECKING:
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


class DefinitionRowsUnavailable(EngineInfraError):
    """The definition rows of an answer could not be stored, so the answer is not sent."""


def named_definitions(value: object) -> tuple[set[str], dict[str, DefinitionRow]]:
    """The `spec_` ids `value` names, and the definition of each that a `{spec_id, identity}`
    pair in `value` contains."""
    # Imported here so that Search loads the Datasets store only while the setting is on.
    from dfo_apis.stores.database.definition_rows import DefinitionRow

    named: set[str] = set()
    definitions: dict[str, DefinitionRow] = {}

    def visit(item: object) -> None:
        if isinstance(item, dict):
            spec_id = item.get("spec_id")
            identity = item.get("identity")
            if (
                isinstance(spec_id, str)
                and _SPEC_ID.fullmatch(spec_id)
                and isinstance(identity, dict)
            ):
                # A document without the member was hashed as `spec1` (`recompute_identity`).
                definitions[spec_id] = DefinitionRow(
                    identity_version=identity.get("identity_version", SPEC1), definition=identity
                )
            for member in item.values():
                visit(member)
        elif isinstance(item, list):
            for member in item:
                visit(member)
        elif isinstance(item, str) and _SPEC_ID.fullmatch(item):
            named.add(item)

    visit(value)
    return named, definitions


async def _store(
    events: Iterable[Event], writer: DefinitionWriter, stored: set[str], warned: set[str]
) -> None:
    named: set[str] = set()
    definitions: dict[str, DefinitionRow] = {}
    for event in events:
        ids, found = named_definitions(event.model_dump(mode="json", exclude_none=True))
        named |= ids
        definitions |= found
    pending = named - stored
    if not pending:
        return
    rows = {spec_id: definitions[spec_id] for spec_id in sorted(pending) if spec_id in definitions}
    if missing := sorted(pending - rows.keys() - warned):
        logger.warning("definition_row_missing spec_ids=%s", ",".join(missing))
        warned.update(missing)
    if rows:
        try:
            await writer.write(rows)
        except Exception as exc:
            raise DefinitionRowsUnavailable("storing the answer's definition rows failed") from exc
    stored |= rows.keys()


async def definitions_first(
    events: AsyncGenerator[Event], writer: DefinitionWriter
) -> AsyncGenerator[Event]:
    """Pass `events` on, each after the definitions of the ids it names are stored."""
    stored: set[str] = set()
    warned: set[str] = set()
    held: list[Event] = []
    async with aclosing(events) as stream:
        async for event in stream:
            if isinstance(event, SentenceEvent):
                held.append(event)
                continue
            batch, held = [*held, event], []
            await _store(batch, writer, stored, warned)
            for item in batch:
                yield item
    if held:
        await _store(held, writer, stored, warned)
        for item in held:
            yield item
