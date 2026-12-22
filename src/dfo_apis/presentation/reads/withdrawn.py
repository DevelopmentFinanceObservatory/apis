"""Whether the frame a stored card revision draws was taken down, for every reader that gives out
what the revision stores, and which of the frames a share's payload names were.

A card revision keeps the numbers, the title and the text it was drawn with, so a takedown of its
version leaves them in the row. `LivePresentationStore` asks here after it loads a revision, and
the legacy drawing of a mapped component (`v2/component_compatibility.py`) asks in the transaction
it already has. A share read asks for every frame its payload names at once
(`withdrawn_among`). A frame counts as withdrawn when its version is, when a v1 pair it names is
revoked or mapped to a withdrawn version (`pinned_map.withdrawn_references`), and, for an
analysis frame, when any version its recipe reads at any depth is.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Set
from typing import cast

from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.database.ops_proofs import recipe_roots_of
from dfo_apis.stores.database.pinned_map import VersionReference, withdrawn_references
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.assembler.core.ports import FrameUnavailable, RevisionRecord
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

# The protection this module gives. The rollback check (`stores/database/migrate.py`) refuses an
# image without this line once a version is withdrawn, so it goes when the protection does.
HONOURS = "withdrawn_versions_in_components"

# How long a card read waits for a datasets connection to read the withdrawals on.
_WITHDRAWALS_WAIT_SECONDS = 2.0


def withdrawn_among(tx: Transaction, references: Set[VersionReference]) -> set[VersionReference]:
    """The `references` that name a withdrawn version, or an analysis frame, as a pair, computed
    at any depth from one. References with no such frame cost no read of the recipes."""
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


def draws_withdrawn(tx: Transaction, record: RevisionRecord) -> bool:
    """Whether the frame `record` draws is withdrawn, read in a datasets transaction. A note
    draws none."""
    body = cast("Mapping[str, str] | None", record.stored_intent.get("frame_ref"))
    if body is None:
        return False
    frame = (body["spec_id"], body["content_version"])
    return bool(withdrawn_among(tx, {frame, frame[1]}))


def refusing_withdrawn(datasets: DatasetStore) -> Callable[[RevisionRecord], None]:
    """The check `LivePresentationStore` runs on each revision it loads, over `datasets`.

    The check raises:
        FrameUnavailable: The frame the revision draws is withdrawn (`revoked`).
        DatasetsStoreUnavailable: The withdrawals could not be read, so the revision is not
            served.
    """

    def check(record: RevisionRecord) -> None:
        if record.stored_intent.get("frame_ref") is None:
            return
        try:
            with datasets.transaction(deadline=time.monotonic() + _WITHDRAWALS_WAIT_SECONDS) as tx:
                withdrawn = draws_withdrawn(tx, record)
        except Exception as exc:
            sqlstate = extract_sqlstate(exc)
        else:
            if withdrawn:
                raise FrameUnavailable(
                    reason="revoked",
                    detail=(
                        f"the data that revision {record.revision} of component "
                        f"{record.component_id!r} shows was withdrawn"
                    ),
                )
            return
        raise DatasetsStoreUnavailable("reading the withdrawals failed", sqlstate=sqlstate)

    return check


__all__ = ["HONOURS", "draws_withdrawn", "refusing_withdrawn", "withdrawn_among"]
