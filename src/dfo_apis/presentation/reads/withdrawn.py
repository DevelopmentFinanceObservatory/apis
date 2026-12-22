"""Whether the frame a stored card revision draws was taken down, for every reader that gives out
what the revision stores.

A card revision keeps the numbers, the title and the text it was drawn with, so a takedown of its
version leaves them in the row. `LivePresentationStore` asks here after it loads a revision, and
the legacy drawing of a mapped component (`v2/component_compatibility.py`) asks in the transaction
it already has. A frame counts as withdrawn when its version is, when a v1 pair it names is
revoked or mapped to a withdrawn version (`pinned_map.withdrawn_references`), and, for an
analysis frame, when any version its recipe reads at any depth is.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.ops_proofs import recipe_roots_of
from dfo_apis.stores.database.pinned_map import VersionReference, withdrawn_references
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

# The protection this module gives. The rollback check (`stores/database/migrate.py`) refuses an
# image without this line once a version is withdrawn, so it goes when the protection does.
HONOURS = "withdrawn_versions_in_components"

# How long a card read waits for a datasets connection to read the withdrawals on.
_WITHDRAWALS_WAIT_SECONDS = 2.0


def draws_withdrawn(tx: Transaction, frame: FrameRef) -> bool:
    """Whether `frame` is withdrawn, read in a datasets transaction."""
    named = (frame.spec_id, frame.content_version)
    pairs = {named}
    if frame.content_version.startswith("ocv_"):
        pairs |= recipe_roots_of(tx, named)
    references: set[VersionReference] = {*pairs, *(version for _, version in pairs)}
    return bool(withdrawn_references(tx, references))


def refusing_withdrawn(datasets: DatasetStore) -> Callable[[FrameRef], None]:
    """The check of each frame a card is drawn on, over `datasets`. `LivePresentationStore` runs
    it on the frame of a revision it loads, and a share's slot on the frame it serves.

    The check raises:
        FrameUnavailable: The frame is withdrawn (`revoked`).
        DatasetsStoreUnavailable: The withdrawals could not be read, so nothing is served.
    """

    def check(frame: FrameRef) -> None:
        try:
            with datasets.transaction(deadline=time.monotonic() + _WITHDRAWALS_WAIT_SECONDS) as tx:
                withdrawn = draws_withdrawn(tx, frame)
        except Exception as exc:
            sqlstate = extract_sqlstate(exc)
        else:
            if withdrawn:
                raise FrameUnavailable(
                    reason="revoked",
                    detail=(
                        f"the data of {frame.spec_id!r} at {frame.content_version!r}, which "
                        "this card shows, was withdrawn"
                    ),
                )
            return
        raise DatasetsStoreUnavailable("reading the withdrawals failed", sqlstate=sqlstate)

    return check


__all__ = ["HONOURS", "draws_withdrawn", "refusing_withdrawn"]
