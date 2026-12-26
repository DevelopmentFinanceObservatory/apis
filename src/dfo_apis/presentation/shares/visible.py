"""The public fields of a saved share after checking the data it has shown."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime
from functools import partial

from dfo_apis.presentation.shares.withdrawn_cards import WithdrawnVersions, withhold
from dfo_apis.presentation.store.shares import ShareRecord, ShareStore

# Rollback must preserve the withdrawal check even after the public share routes retire.
HONOURS = "withdrawn_versions_in_shares"


def visible_share(
    share: ShareRecord, *, store: ShareStore, withdrawn: WithdrawnVersions
) -> ShareRecord:
    payload, title = withhold(
        share.payload,
        kind=share.kind,
        title=share.title,
        slots=partial(store.slot_cards, share_id=share.id),
        drawn=store.card_versions,
        withdrawn=withdrawn,
        removed=store.removed_components,
        served=partial(store.slot_versions, share_id=share.id),
    )
    return replace(share, payload=payload, title=title)


def share_document(
    share: ShareRecord,
    *,
    data_url: Callable[[int], str] | None = None,
    served: Mapping[int, datetime] | None = None,
) -> dict[str, object]:
    return {
        "id": share.id,
        "kind": share.kind,
        "mode": share.mode,
        "title": share.title,
        "revision": share.revision,
        "slots": [
            {
                "slot": slot.slot,
                "card": (
                    {
                        "component_id": slot.card.component_id,
                        "revision": slot.card.revision,
                        "frame": (
                            {
                                "spec_id": slot.card.frame.spec_id,
                                "content_version": slot.card.frame.content_version,
                            }
                            if slot.card.frame is not None
                            else None
                        ),
                    }
                    if slot.card is not None
                    else None
                ),
                **(
                    {"served_since": served[slot.slot].isoformat() if slot.slot in served else None}
                    if served is not None
                    else {}
                ),
                **({"data_url": data_url(slot.slot)} if data_url else {}),
            }
            for slot in share.slots
        ],
        "payload": share.payload,
        "created_at": share.created_at.isoformat(),
    }
