from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from dfo_data_tools.assembler.intents.reply import WriteReply
from dfo_data_tools.assembler.intents.rolling import period_fields


def serialize_read_reply(
    reply: WriteReply, *, stored_intent: Mapping[str, object]
) -> dict[str, object]:
    """A rendering of a stored revision in the shape of a component read, less its `retention`."""
    component = cast("Mapping[str, object]", reply.resolved_payload["component"])
    return {
        "component_id": reply.component_id,
        "revision": reply.revision,
        "catalog_version": reply.catalog_version,
        "composition_id": reply.composition_id,
        "composition_revision": reply.composition_revision,
        "stored_intent": stored_intent,
        "fact_summary": reply.fact_summary,
        "resolved_payload": reply.resolved_payload,
        **period_fields(intent=stored_intent, component=component),
    }
