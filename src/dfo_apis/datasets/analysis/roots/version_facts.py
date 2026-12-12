"""What a live root source learns of a dataset version besides its records (`VersionFacts`):
the statistical variables its sums count and the sums the fold refused.

When the sum a root is read with refuses
`rollup_not_summable` the root is read unsummed and records the refusal
(`ResolvedRoot.sum_refused`), and a source that renders logs one
`datasets_analysis_root_sum_refused` line when it locates the root. A root whose groupby summed
statistical variables names them (`ResolvedRoot.stat_vars_summed`). The first read that folds a refused sum
records it on the version's records (`VersionLister.record_sum_refused`), keyed by the root's
mint options, the code index and render format it was folded under, the version of the fold
(`dfo_data_tools.materialise.output.reshape.SUM_FOLD_VERSION`) and the measurement-method classification the fold
reads (`dfo_data_tools.indexes.source_facts.method_status.method_status_classes_digest`), and the first read that
counts the statistical variables of a version whose trace counts no observations from its stored frame
records them (`VersionLister.record_frame_stat_vars`). Every later read, in every mode, takes
those statistical variables from the records, reading no frame, and reads a recorded refusal before any
rendering is made or sum folded, so the root is read unsummed with no fold. A version read
before either was recorded has it recorded by its first read on an analysis thread.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import rfc8785
from dfo_frame_grammar.grammar import STAT_VAR_COLUMN

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.analysis.roots.plans import RequestFacts, _RefusalKey, logger
from dfo_apis.datasets.render.renditions import (
    refuse_frame1_past_decode_bound,
    servable_frame_location,
)
from dfo_apis.datasets.render.reshape import refuse_past_fold_ceiling
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.versions.manifests.contributors import (
    _counts_recorded,
    recorded_contributors,
)
from dfo_apis.datasets.wire.records.versions import rendering_stamp
from dfo_apis.datasets.wire.refusals.store_errors import (
    DatasetsStoreUnavailable,
    stored_frame_distinct,
    stored_frame_row_count,
)
from dfo_apis.stores.artifacts.errors import ArtifactNotFoundError
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.indexes.source_facts.method_status import method_status_classes_digest
from dfo_data_tools.materialise.output.reshape import SUM_FOLD_VERSION, RollupNotSummableError

__all__ = [
    "frame_stat_vars",
    "stat_vars_frame",
]


def _sum_refused(refused: RollupNotSummableError) -> dict[str, str]:
    return {"axis": refused.axis, "precondition": refused.precondition}


_DCID = "dcid:"


def _resolved_stat_vars(trace: Mapping[str, Any]) -> list[str]:
    """Every `StatVar` `trace` resolved, as bare dcids."""
    return [
        str(entry["ref"]).removeprefix(_DCID) for entry in trace.get("resolved_stat_vars") or ()
    ]


def _distinct_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, fold_max_rows: int
) -> list[object] | None:
    """The distinct `stat_var` cells of the stored frame at `location`, or `None` when its
    bytes are gone. A canonical frame of more rows than `fold_max_rows` refuses on its Parquet
    row count before any cell is decoded. The bytes live only in this call, so a caller with
    a ledger reservation around it gives the bytes back with the frame freed.

    Raises:
        FoldPastCeiling: `rows`, for a canonical frame past `fold_max_rows`.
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
    """The distinct statistical variables of `stat_var` cells, as sorted bare dcids, the form a version's
    statistical variables are recorded in (`VersionLister.record_frame_stat_vars`)."""
    return sorted({str(cell).removeprefix(_DCID) for cell in cells if cell is not None})


def stat_vars_frame(
    trace: Mapping[str, Any], locations: Sequence[StoredArtifactLocation], *, now: datetime
) -> StoredArtifactLocation | None:
    """The stored frame an analysis read counts a version's statistical variables from when no read has
    recorded them (`VersionFacts.contributing`): its servable stored frame
    (`render.servable_frame_location` of its `locations`) when its `trace` counts no
    observations, else `None`, as it then counts nothing from a frame."""
    if _counts_recorded(trace):
        return None
    return servable_frame_location(locations, now=now)


def frame_stat_vars(
    location: StoredArtifactLocation, *, artifact_store: ArtifactStore, max_rows: int
) -> list[str] | None:
    """The statistical variables with rows in the stored frame at `location`, as an analysis read records
    them (`VersionFacts.stored_stat_vars`): its distinct `stat_var` cells as sorted bare
    dcids, a canonical frame read for that column alone. `None` when its bytes are gone.

    Raises:
        FoldPastCeiling: `rows`, for a canonical frame of more rows than `max_rows`, on its
            Parquet row count before any cell is decoded.
    """
    cells = _distinct_stat_vars(location, artifact_store=artifact_store, fold_max_rows=max_rows)
    return None if cells is None else _bare_stat_vars(cells)


class VersionFacts:
    """What one source learns of a dataset version besides its records, kept for the request
    in the `RequestFacts` every source of it shares (`facts`): the StatVars a version's sums
    count, and the sums the fold refused. A verification (`render` false) records neither on
    the version's records."""

    def __init__(self, *, deps: DefinitionDeps, facts: RequestFacts, render: bool) -> None:
        self._deps = deps
        self._facts = facts
        self._render = render

    def contributing(
        self, spec_id: str, content_version: str, trace: Mapping[str, Any]
    ) -> list[str] | None:
        """The statistical variables with data in the dataset version `content_version`, as bare dcids,
        from records: those its `trace` counts observations for (`summed_refs`), or, for a
        trace that counts none, as a version minted before traces counted them records, those
        a source of this request (`RequestFacts.stat_vars`) or an earlier read recorded, else,
        with no servable stored frame, every `StatVar` the trace resolved. `None` when only the
        stored frame names them, after the refusal the frame's records decide
        (`stat_vars_frame`): the caller reads them (`stored_stat_vars`) where it may read a
        frame.

        Raises:
            OverCeilingError: As `stat_vars_frame`.
        """
        if (recorded := recorded_contributors(trace)) is not None:
            return recorded
        key = (spec_id, content_version)
        if key in self._facts.stat_vars:
            return self._facts.stat_vars[key]
        lister = self._deps.version_lister
        recorded = None if lister is None else lister.read_frame_stat_vars(spec_id, content_version)
        if recorded is None:
            if self.stat_vars_frame(spec_id, content_version) is not None:
                return None
            # No stored frame to read, so no read records any: the trace's statistical variables are all
            # there is, as `stored_stat_vars` answers.
            recorded = _resolved_stat_vars(trace)
        self._facts.stat_vars[key] = recorded
        return recorded

    def stat_vars_frame(self, spec_id: str, content_version: str) -> StoredArtifactLocation | None:
        """The servable stored frame of `content_version` its statistical variables are read from, `None`
        when it has none, with a frame1 document past its decode bound refused on its recorded
        size (`refuse_frame1_past_decode_bound`), as the sum's fold would refuse it.

        Raises:
            OverCeilingError: `bytes`, for a frame1 document past its bound.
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
        """The distinct `stat_var` cells of the stored frame of `content_version`, under the
        bounds of the sum that reads the same frame: a frame1 document past its decode bound
        refuses on its recorded size (`stat_vars_frame`), and a canonical frame of more rows
        than `groupby_fold_max_rows` refuses on its Parquet row count
        (`refuse_past_fold_ceiling`), before any cell is decoded, as the sum's fold would. The
        frame is fetched and read inside a separate ledger reservation, priced from its
        `rows` recorded rows (`pricing.stat_var_read`) and taken with nothing, and a
        canonical frame is read for its `stat_var` column alone (`_distinct_stat_vars`). The
        cells read are recorded on the version's records (`VersionLister.record_frame_stat_vars`),
        except by a verification (`render` false).
        A version with no servable stored frame, or whose file is gone, names every `StatVar` its
        trace resolved, recording nothing: the read that needs the frame then refuses as
        `RootExpired`.

        Raises:
            Frame1PastDecodeBound: `bytes`, for a frame1 document past its bound.
            FoldPastCeiling: `rows`, for a canonical frame past the fold's.
            CapacityOverCeiling: `bytes`, the read's price passes the caller's class cap
                (`pricing.stat_var_read`).
            MintBackpressure, MintBackgroundDeclined: The reservation could not be taken
                (`admission.bounded_materialise_slot`).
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
            cells = _distinct_stat_vars(
                location, artifact_store=deps.artifact_store, fold_max_rows=fold_max_rows
            )
        if cells is None:
            return resolved
        stat_vars = _bare_stat_vars(cells)
        lister = deps.version_lister
        if lister is not None and self._render:
            try:
                lister.record_frame_stat_vars(
                    spec_id, content_version, stat_vars=stat_vars, recorded_at=deps.now()
                )
            except DatasetsStoreUnavailable:
                logger.warning(
                    "Datasets: recording the StatVars of %r at %r failed; the read goes on",
                    spec_id,
                    content_version,
                    exc_info=True,
                )
        return stat_vars

    def refusal_key(self, options: Mapping[str, Any]) -> _RefusalKey:
        """What a refused sum of `options` is recorded under: the SHA-256 of the options'
        RFC 8785 JSON, the serving code index and render format
        (`versions.rendering_stamp`), which the summable axes follow, the version of the
        sum's fold (`SUM_FOLD_VERSION`), which its preconditions follow, and the digest of the
        measurement-method classification the fold reads
        (`method_status.method_status_classes_digest`), which decides which methods a total
        may mix."""
        return _RefusalKey(
            options_sha256=hashlib.sha256(rfc8785.dumps(dict(options))).hexdigest(),
            rendered_under=rendering_stamp(self._deps.code_index.stamp.content_hash),
            fold_version=SUM_FOLD_VERSION,
            method_status=method_status_classes_digest(),
        )

    def recorded_refusal(
        self, spec_id: str, content_version: str, options: Mapping[str, Any]
    ) -> dict[str, str] | None:
        """The `rollup_not_summable` an earlier read of the version `content_version` with
        `options` met under the serving stamp and fold: the one a source of this request met
        (`RequestFacts.sum_refused`), else the one the version's records have, else `None`. It
        is read before any rendering is looked up, so a refused sum is never folded again under
        the same fold."""
        refusal = self.refusal_key(options)
        key = (spec_id, content_version, refusal)
        if key in self._facts.sum_refused:
            return self._facts.sum_refused[key]
        lister = self._deps.version_lister
        if lister is None:
            return None
        refused = lister.read_sum_refused(
            spec_id,
            content_version,
            options_sha256=refusal.options_sha256,
            rendered_under=refusal.rendered_under,
            fold_version=refusal.fold_version,
            method_status=refusal.method_status,
        )
        if refused is not None:
            self._facts.sum_refused[key] = refused
        return refused

    def record_refusal(
        self,
        spec_id: str,
        content_version: str,
        options: Mapping[str, Any],
        refused: Mapping[str, str],
    ) -> None:
        """Keep for the request (`RequestFacts.sum_refused`), and record on the version's
        records, that its read with `options` met `refused`, so the next plan, a later root and
        the request's other sources read it unsummed with no fold. A verification (`render`
        false) and a failed write record nothing. The request still keeps it."""
        refusal = self.refusal_key(options)
        self._facts.sum_refused[(spec_id, content_version, refusal)] = dict(refused)
        lister = self._deps.version_lister
        if lister is None or not self._render:
            return
        try:
            lister.record_sum_refused(
                spec_id,
                content_version,
                options_sha256=refusal.options_sha256,
                rendered_under=refusal.rendered_under,
                fold_version=refusal.fold_version,
                method_status=refusal.method_status,
                refused=refused,
                recorded_at=self._deps.now(),
            )
        except DatasetsStoreUnavailable:
            logger.warning(
                "Datasets: recording the refusal of a read of %r at %r failed; the read goes on",
                spec_id,
                content_version,
                exc_info=True,
            )
