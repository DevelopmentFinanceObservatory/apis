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
from collections.abc import Sequence
from typing import Literal

from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.store.revisions import FrameCheck
from dfo_apis.stores.database.definition_rows import bound_statement
from dfo_apis.stores.database.ops_proofs import frames_without_inputs, recipe_roots_of
from dfo_apis.stores.database.pinned_map import VersionReference, withdrawn_references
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
    return _refusal_of(tx, [frame]) is not None


def _refusal_of(
    tx: Transaction, frames: Sequence[FrameRef]
) -> tuple[FrameRef, Literal["revoked", "unknown"]] | None:
    """The first of `frames` that may not be shown, and why, as a `FrameUnavailable` reason:
    `revoked` when it is withdrawn, `unknown` when the store cannot name what an analysis was
    computed from. A withdrawn frame comes before one of unknown inputs. The withdrawals of every
    frame are read together, and the inputs of each analysis on their own."""
    drawn: dict[FrameRef, set[tuple[str, str]]] = {}
    for frame in frames:
        named = (frame.spec_id, frame.content_version)
        analysis = frame.content_version.startswith("ocv_")
        drawn[frame] = {named} | (recipe_roots_of(tx, named) if analysis else set())
    references = {
        frame: {*pairs, *(version for _, version in pairs)} for frame, pairs in drawn.items()
    }
    asked: set[VersionReference] = set().union(*references.values())
    if withdrawn := withdrawn_references(tx, asked):
        return next(frame for frame, named in references.items() if named & withdrawn), "revoked"
    analyses = {pair for pairs in drawn.values() for pair in pairs if pair[1].startswith("ocv_")}
    if unnamed := frames_without_inputs(tx, analyses):
        return next(frame for frame, pairs in drawn.items() if pairs & unnamed), "unknown"
    return None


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
                refusal = _refusal_of(tx, frames)
        except Exception as exc:
            sqlstate = extract_sqlstate(exc)
        else:
            if refusal is None:
                return
            frame, reason = refusal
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
