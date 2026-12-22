"""Whether the frame a stored card revision draws was taken down, for every reader that gives out
what the revision stores.

A card revision keeps the numbers, the title and the text it was drawn with, so a takedown of its
version leaves them in the row. `LivePresentationStore` asks here after it loads a revision, and
the legacy drawing of a mapped component (`v2/component_compatibility.py`) asks in the transaction
it already has. `ops_proofs.withdrawn_frame` decides. A frame counts as withdrawn when its version
is, when a v1 pair it names is revoked or mapped to a withdrawn version
(`pinned_map.withdrawn_references`), and, for an analysis frame, when any version it was computed
from at any depth is (`recipe_roots_of`). An analysis frame whose inputs the store cannot name is
refused too, since none of them can be checked (`frames_without_inputs`).
"""

from __future__ import annotations

import time

from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.store.revisions import FrameCheck
from dfo_apis.stores.database.definition_rows import bound_statement
from dfo_apis.stores.database.ops_proofs import withdrawn_frame
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

# The protection this module gives. The rollback check (`stores/database/migrate.py`) refuses an
# image without this line once a version is withdrawn, so it goes when the protection does.
HONOURS = "withdrawn_versions_in_components"

# How long a card read waits for a datasets connection, and at most how long each statement that
# reads the withdrawals on it then runs. One that stalls would hold a thread of the door.
_WITHDRAWALS_WAIT_SECONDS = 2.0


def draws_withdrawn(tx: Transaction, frame: FrameRef) -> bool:
    """Whether `frame` is withdrawn, or is an analysis whose inputs cannot be named, read in a
    datasets transaction."""
    return withdrawn_frame(tx, [(frame.spec_id, frame.content_version)]) is not None


def refusing_withdrawn(datasets: DatasetStore) -> FrameCheck:
    """The check of each frame a card is drawn on, over `datasets`. `LivePresentationStore` runs
    it on the frame of a revision it loads, a share's slot on the frame it serves, and a share's
    create on the frames of all its cards. It opens one transaction however many frames it is
    given, and none for no frame.

    The check raises:
        FrameUnavailable: A frame is withdrawn (`revoked`), or is an analysis whose inputs
            cannot be named (`unknown`).
        DatasetsStoreUnavailable: The withdrawals could not be read, so nothing is served.
    """

    def check(*frames: FrameRef) -> None:
        if not frames:
            return
        try:
            deadline = time.monotonic() + _WITHDRAWALS_WAIT_SECONDS
            with datasets.transaction(deadline=deadline) as tx:
                bound_statement(tx, deadline)
                refusal = withdrawn_frame(
                    tx, [(frame.spec_id, frame.content_version) for frame in frames]
                )
        except Exception as exc:
            sqlstate = extract_sqlstate(exc)
        else:
            if refusal is None:
                return
            (spec_id, content_version), reason = refusal
            standing = (
                "was withdrawn"
                if reason == "revoked"
                else "has no record of what it was computed from"
            )
            raise FrameUnavailable(
                reason=reason,
                detail=(
                    f"the data of {spec_id!r} at {content_version!r}, which "
                    f"this card shows, {standing}"
                ),
            )
        raise DatasetsStoreUnavailable("reading the withdrawals failed", sqlstate=sqlstate)

    return check


__all__ = ["HONOURS", "draws_withdrawn", "refusing_withdrawn"]
