"""Commit one withdrawal and deliver its release to Datasets."""

from __future__ import annotations

from typing import cast

from dfo_apis.datasets.serving.builds import component_retention
from dfo_apis.presentation.store import v2_components
from dfo_apis.stores.database.store import DatasetStore


def release_withdrawal(
    *, presentation: DatasetStore, datasets: DatasetStore, component_id: str
) -> bool:
    """Deliver an unacknowledged release and mark it delivered."""
    with presentation.transaction() as tx:
        pending = tx.fetch_one(
            "SELECT state_seq FROM presentation.component_withdrawal "
            "WHERE component_id = %s AND released_at IS NULL",
            (component_id,),
        )
    if pending is None:
        return False

    component_retention.release_withdrawn(
        datasets, component_id=component_id, state_seq=cast(int, pending["state_seq"])
    )
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.component_withdrawal SET released_at = now() "
            "WHERE component_id = %s AND released_at IS NULL",
            (component_id,),
        )
    return True


def withdraw_component(
    *, presentation: DatasetStore, datasets: DatasetStore, component_id: str, cause: str, by: str
) -> bool:
    """Withdraw one component. A retry finishes a release that did not acknowledge."""
    with presentation.transaction() as tx:
        component = v2_components.lock_components(tx, [component_id]).get(component_id)
        if component is None:
            return False
        changed = component["withdrawn_at"] is None
        if changed:
            v2_components.record_withdrawal(
                tx,
                component_id=component_id,
                state_seq=cast(int, component["state_seq"]) + 1,
                cause=cause,
                by=by,
            )
    release_withdrawal(presentation=presentation, datasets=datasets, component_id=component_id)
    return changed
