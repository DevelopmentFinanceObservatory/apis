"""Whether the frame a stored card revision draws was taken down.

A revision keeps the numbers and text it was drawn with, so every reader that gives them out must
ask. A frame is withdrawn when its version or a pair it names is, and an analysis frame when any
version it was computed from is, or when its inputs cannot be named.
"""

from __future__ import annotations

import time
from collections.abc import Set
from typing import cast

from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.store.revisions import FrameCheck
from dfo_apis.stores.database.definition_rows import bound_statement
from dfo_apis.stores.database.ops_proofs import recipe_roots_of, withdrawn_frame
from dfo_apis.stores.database.pinned_map import VersionReference, withdrawn_references
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

# The rollback check (`stores/database/migrate.py`) refuses an image without this line once a
# version is withdrawn, so it goes when the protection does.
HONOURS = "withdrawn_versions_in_components"

# Bounds the connection wait and each statement, since a stalled one ties up a door thread.
_WITHDRAWALS_WAIT_SECONDS = 2.0


def withdrawn_among(tx: Transaction, references: Set[VersionReference]) -> set[VersionReference]:
    """References with no analysis frame cost no read of the recipes."""
    analysed = {ref for ref in references if not isinstance(ref, str) and ref[1].startswith("ocv_")}
    named: dict[tuple[str, str], set[VersionReference]] = {
        frame: {*roots, *(version for _, version in roots)}
        for frame, roots in recipe_roots_of(tx, analysed).items()
    }
    gone = withdrawn_references(tx, set(references).union(*named.values()))
    return {
        reference
        for reference in references
        if reference in gone or named.get(cast("tuple[str, str]", reference), set()) & gone
    }


def draws_withdrawn(tx: Transaction, frame: FrameRef) -> bool:
    """Read in a datasets transaction. Unnameable analysis inputs count as withdrawn."""
    return withdrawn_frame(tx, [(frame.spec_id, frame.content_version)]) is not None


def withheld_frames(tx: Transaction, frames: Set[FrameRef]) -> set[FrameRef]:
    named = [(frame.spec_id, frame.content_version) for frame in frames]
    if not named or withdrawn_frame(tx, named) is None:
        return set()
    return {frame for frame in frames if draws_withdrawn(tx, frame)}


def refusing_withdrawn(datasets: DatasetStore) -> FrameCheck:
    """The check of each frame a card is drawn on, in one transaction.

    The check raises:
        FrameUnavailable: `revoked` for a withdrawn frame, `unknown` for unnameable inputs.
        DatasetsStoreUnavailable: Withdrawals could not be read, so nothing is served.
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


__all__ = ["HONOURS", "draws_withdrawn", "refusing_withdrawn", "withdrawn_among", "withheld_frames"]
