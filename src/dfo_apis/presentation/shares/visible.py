"""The public fields of a saved share after checking the data it has shown."""

from dataclasses import replace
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
