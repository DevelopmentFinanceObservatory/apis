"""Whether the frame a stored card revision draws was taken down, for every reader that gives out
what the revision stores.

A card revision keeps the numbers, the title and the text it was drawn with, so a takedown of its
version leaves them in the row. `LivePresentationStore` asks here after it loads a revision, and
the legacy drawing of a mapped component (`v2/component_compatibility.py`) asks in the transaction
it already has. A frame counts as withdrawn when its version is, when a v1 pair it names is
revoked or mapped to a withdrawn version (`pinned_map.withdrawn_references`), and, for an
analysis frame, when any version it was computed from at any depth is (`recipe_roots_of`). An
analysis frame whose inputs the store cannot name is refused too, since none of them can be
checked (`frames_without_inputs`).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Literal

from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.ops_proofs import frames_without_inputs, recipe_roots_of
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
    """Whether `frame` is withdrawn, or is an analysis whose inputs cannot be named, read in a
    datasets transaction."""
    return _refusal_of(tx, frame) is not None


def _refusal_of(tx: Transaction, frame: FrameRef) -> Literal["revoked", "unknown"] | None:
    """Why `frame` may not be shown, as a `FrameUnavailable` reason: `revoked` when it is
    withdrawn, `unknown` when the store cannot name what an analysis was computed from."""
    named = (frame.spec_id, frame.content_version)
    pairs = {named}
    if frame.content_version.startswith("ocv_"):
        pairs |= recipe_roots_of(tx, named)
    references: set[VersionReference] = {*pairs, *(version for _, version in pairs)}
    if withdrawn_references(tx, references):
        return "revoked"
    analyses = {pair for pair in pairs if pair[1].startswith("ocv_")}
    return "unknown" if frames_without_inputs(tx, analyses) else None


def refusing_withdrawn(datasets: DatasetStore) -> Callable[[FrameRef], None]:
    """The check of each frame a card is drawn on, over `datasets`. `LivePresentationStore` runs
    it on the frame of a revision it loads, and a share's slot on the frame it serves.

    The check raises:
        FrameUnavailable: The frame is withdrawn (`revoked`), or is an analysis whose inputs
            cannot be named (`unknown`).
        DatasetsStoreUnavailable: The withdrawals could not be read, so nothing is served.
    """

    def check(frame: FrameRef) -> None:
        try:
            with datasets.transaction(deadline=time.monotonic() + _WITHDRAWALS_WAIT_SECONDS) as tx:
                reason = _refusal_of(tx, frame)
        except Exception as exc:
            sqlstate = extract_sqlstate(exc)
        else:
            if reason is None:
                return
            standing = (
                "was withdrawn"
                if reason == "revoked"
                else "has no record of what it was computed from"
            )
            raise FrameUnavailable(
                reason=reason,
                detail=(
                    f"the data of {frame.spec_id!r} at {frame.content_version!r}, which "
                    f"this card shows, {standing}"
                ),
            )
        raise DatasetsStoreUnavailable("reading the withdrawals failed", sqlstate=sqlstate)

    return check


__all__ = ["HONOURS", "draws_withdrawn", "refusing_withdrawn"]
