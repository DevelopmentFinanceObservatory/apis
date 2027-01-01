"""What a live root source learns of a dataset version besides its records (`VersionFacts`):
the statistical variables its sums count.

A root whose groupby summed statistical variables names them (`ResolvedRoot.stat_vars_summed`). A
version's records may have the statistical variables of a version whose trace counts no observations
(`VersionLister.read_frame_stat_vars`), which are read before any rendering is made or frame read.
Nothing is written.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dfo_frame_grammar.grammar import STAT_VAR_COLUMN

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.render.renditions import (
    refuse_frame1_past_decode_bound,
    servable_frame_location,
)
from dfo_apis.datasets.render.reshape import refuse_past_fold_ceiling
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.store_errors import (
    stored_frame_distinct,
    stored_frame_row_count,
)
from dfo_apis.datasets.versions.manifests.contributors import (
    recorded_contributors,
)
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation

_DCID = "dcid:"


def _resolved_stat_vars(trace: Mapping[str, Any]) -> list[str]:
    return [
        str(entry["ref"]).removeprefix(_DCID) for entry in trace.get("resolved_stat_vars") or ()
    ]


def distinct_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, fold_max_rows: int
) -> list[object] | None:
    """The distinct `stat_var` cells of a stored frame, or `None` when its bytes are gone. The bytes
    do not outlive the call, so a ledger reservation around it returns them.

    Raises:
        FoldPastCeiling: A canonical frame past `fold_max_rows`, before any cell is decoded.
    """
    try:
        data = artifact_store.get(
            artifact_digest=location.artifact_digest, tier=Tier(location.tier)
        )
    except ArtifactNotFoundError:
        return None
    rows = stored_frame_row_count(
        data, media_type=location.media_type, digest=location.artifact_digest
    )
    if rows is not None:
        refuse_past_fold_ceiling(rows, cap=fold_max_rows)
    return stored_frame_distinct(
        data,
        media_type=location.media_type,
        digest=location.artifact_digest,
        column=STAT_VAR_COLUMN,
    )


def _bare_stat_vars(cells: Sequence[object]) -> list[str]:
    return sorted({str(cell).removeprefix(_DCID) for cell in cells if cell is not None})


class VersionFacts:
    """What one source learns of a dataset version besides its records, kept
    by it alone: the statistical variables a version's sums count. It records none on the
    version's records."""

    def __init__(self, *, deps: DefinitionDeps) -> None:
        self._deps = deps
        self._stat_vars: dict[tuple[str, str], list[str]] = {}

    def keep_stat_vars(self, spec_id: str, content_version: str, stat_vars: list[str]) -> None:
        self._stat_vars[(spec_id, content_version)] = stat_vars

    def contributing(
        self, spec_id: str, content_version: str, trace: Mapping[str, Any]
    ) -> list[str] | None:
        """The version's statistical variables with data, as bare dcids, from records. `None` when
        only the stored frame names them.

        Raises:
            OverCeilingError: As `stat_vars_frame`.
        """
        if (recorded := recorded_contributors(trace)) is not None:
            return recorded
        key = (spec_id, content_version)
        if key in self._stat_vars:
            return self._stat_vars[key]
        lister = self._deps.version_lister
        recorded = None if lister is None else lister.read_frame_stat_vars(spec_id, content_version)
        if recorded is None:
            if self.stat_vars_frame(spec_id, content_version) is not None:
                return None
            # With no stored frame to read, the trace's resolved statistical variables are all there
            # is.
            recorded = _resolved_stat_vars(trace)
        self._stat_vars[key] = recorded
        return recorded

    def stat_vars_frame(self, spec_id: str, content_version: str) -> StoredArtifactLocation | None:
        """The servable stored frame, if any. A frame1 document past its decode bound is refused
        here, as the sum's fold would refuse it.

        Raises:
            OverCeilingError: A frame1 document past its bound.
        """
        locations = self._deps.snapshot_reader.read_artifact_locations(spec_id, content_version)
        location = servable_frame_location(locations, now=self._deps.now())
        if location is not None:
            refuse_frame1_past_decode_bound(
                location, max_bytes=self._deps.settings.frame1_decode_max_bytes
            )
        return location

    def stored_stat_vars(
        self, spec_id: str, content_version: str, trace: Mapping[str, Any], *, rows: int
    ) -> list[str]:
        """The distinct `stat_var` cells of the stored frame, read under the same bounds as the
        sum's fold and inside a separate ledger reservation. With no stored file, every `StatVar`
        the trace resolved: the read that needs the frame then refuses as `RootExpired`.

        Raises:
            Frame1PastDecodeBound: A frame1 document past its bound.
            FoldPastCeiling: A canonical frame past the fold's row ceiling.
            CapacityOverCeiling: The read's price passes the caller's class cap.
            MintBackpressure, MintBackgroundDeclined: No reservation could be taken.
        """
        resolved = _resolved_stat_vars(trace)
        location = self.stat_vars_frame(spec_id, content_version)
        if location is None:
            return resolved
        deps = self._deps
        fold_max_rows = deps.settings.groupby_fold_max_rows
        with bounded_materialise_slot(
            deps.materialise_ledger,
            charge=pricing.stat_var_read(location, rows=rows, ledger=deps.materialise_ledger),
            wait_seconds=deps.settings.materialise_wait_seconds,
            deadline=deps.deadline,
        ):
            cells = distinct_stat_vars(
                location, artifact_store=deps.artifact_store, fold_max_rows=fold_max_rows
            )
        if cells is None:
            return resolved
        return _bare_stat_vars(cells)
