"""The line a command writes when its store has version 2 definitions, beside which no image from
before `/v2` runs.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from contextlib import contextmanager
from typing import cast

from dfo_apis.stores.database.migrate import V2_STATE
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.platform.publication.jobs import emit

logger = logging.getLogger(__name__)

_CODE = "v2_definitions_present"
(_CHECK,) = [check for checks in V2_STATE.values() for check in checks if check.code == _CODE]


@contextmanager
def stating_the_way_back(store: DatasetStore, *, task: str) -> Generator[None]:
    """A body that raises can have registered some, so it writes the line too, and raises its error."""
    try:
        yield
    except Exception:
        try:
            _state(store, task)
        except Exception:
            logger.exception("counting the version 2 definitions failed")
        raise
    _state(store, task)


def _state(store: DatasetStore, task: str) -> None:
    """`code` is the one a rollback to an image from before `/v2` is refused with."""
    with store.transaction() as tx:
        row = tx.fetch_one(_CHECK.sql)
    if row is not None and (count := cast(int, row["count"])):
        emit(
            "datasets_way_back_ended",
            severity="WARNING",
            task=task,
            code=_CHECK.code,
            definitions=count,
            detail="The store holds version 2 definitions, so a rollback to an image from before "
            "/v2 is refused for good.",
        )
