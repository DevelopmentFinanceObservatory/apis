"""The writes a live root source's reads make once a request (`ReadEffects`).

Each read of a rendering, rendered or recorded, records when the rendering was last read from
that dataset version (`render_ahead.mark_root_read`), which chooses what a new head renders
before a reader asks (`render_ahead.render_ahead`). A read of a recorded version whose stored
frame or read file ends working-tier retention within the renewal margin queues its renewal
for the worker (`operations.renewal`).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

from dfo_apis.datasets.analysis.roots.plans import _Effect
from dfo_apis.datasets.render.bundle import states_rendered_move_facts
from dfo_apis.datasets.serving.heads.render_ahead import mark_recorded_read, mark_root_read
from dfo_apis.datasets.serving.operations.renewal import renew_if_expiring
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.serving.reads.move_facts_refill import (
    offer_listed_reads,
    offer_served_refills,
    refill_due,
)
from dfo_apis.datasets.wire.models.manifest import ArtifactEntryModel, Manifest
from dfo_apis.datasets.wire.records.versions import HeadVersion
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation


class ReadEffects:
    """The writes one source's reads make, each an `_Effect` the request applies once
    (`CarriedReads`): a root read marked for render ahead, a recorded read whose rendering is
    not served, a file renewed, a move facts refill offered, and the read of listed files
    offered. A verification (`render` false) writes nothing."""

    def __init__(self, *, deps: DefinitionDeps, render: bool) -> None:
        self._deps = deps
        self._render = render

    def read_marked(
        self, spec_id: str, content_version: str, manifest: Manifest | None
    ) -> tuple[_Effect, ...]:
        """The record of a read of the rendering `manifest` lists as made from the dataset
        version `content_version`, which a render ahead reads (`render_ahead.mark_root_read`).
        A rendering that minted no separate version, and none at all, record nothing, and a
        verification (`render` false) writes nothing."""
        lister = self._deps.version_lister
        if lister is None or manifest is None or not self._render:
            return ()
        deps = self._deps
        return (
            _Effect(
                key=(
                    "read",
                    spec_id,
                    content_version,
                    manifest.content_version,
                    tuple(sorted(artifact.artifact_digest for artifact in manifest.artifacts)),
                ),
                run=lambda: mark_root_read(
                    lister,
                    subject_id=spec_id,
                    head_content_version=content_version,
                    manifest=manifest,
                    enrichment_digest=deps.code_index.enrichment_digest,
                    now=deps.now(),
                ),
            ),
        )

    def unserved_marked(
        self,
        spec_id: str,
        content_version: str,
        recorded: HeadVersion,
        keys: Sequence[str],
    ) -> tuple[_Effect, ...]:
        """The record of the read from `content_version` of `recorded`, whose rendering keyed
        by `keys` is not served (`_Unserved`), from the links in hand
        (`render_ahead.mark_recorded_read`), so render ahead keeps rendering what stored
        answers still read. A verification (`render` false) writes nothing."""
        lister = self._deps.version_lister
        if lister is None or not self._render:
            return ()
        deps = self._deps
        return (
            _Effect(
                key=("unserved", spec_id, content_version, recorded.content_version, tuple(keys)),
                run=lambda: mark_recorded_read(
                    lister,
                    subject_id=spec_id,
                    recorded=recorded,
                    head_content_version=content_version,
                    rendering_keys=keys,
                    enrichment_digest=deps.code_index.enrichment_digest,
                    now=deps.now(),
                ),
            ),
        )

    def renewals(
        self, spec_id: str, content_version: str, *locations: StoredArtifactLocation
    ) -> tuple[_Effect, ...]:
        """The renewal of each of `locations`, linked under `{spec_id, content_version}`, queued
        when its working-tier retention ends within the renewal margin
        (`operations.renewal.renew_if_expiring`). A verification (`render` false) queues
        nothing."""
        if not self._render:
            return ()
        deps = self._deps
        return tuple(
            _Effect(
                # A location renewed since, with a later `stored_at`, is judged again.
                key=(
                    "renew",
                    spec_id,
                    content_version,
                    location.artifact_digest,
                    (location.tier, location.stored_at.isoformat()),
                ),
                run=partial(
                    renew_if_expiring,
                    deps,
                    location,
                    subject_id=spec_id,
                    content_version=content_version,
                ),
            )
            for location in locations
        )

    def refills(
        self, spec_id: str, content_version: str, artifacts: Sequence[ArtifactEntryModel]
    ) -> tuple[_Effect, ...]:
        """The refill queue of `artifacts`, files of `{spec_id, content_version}`, offered
        (`offer_refills`) once a request when one of them `refill_due` names, and the write of
        the read of each bare frame-layout Parquet file among them, offered (`offer_reads`)
        once a request when there is one. A verification (`render` false) queues and records
        nothing."""
        if not self._render:
            return ()
        digests = tuple(sorted(artifact.artifact_digest for artifact in artifacts))
        effects: list[_Effect] = []
        if any(refill_due(entry) for entry in artifacts):
            effects.append(
                _Effect(
                    key=("refill", spec_id, content_version, "", digests),
                    run=partial(self.offer_refills, spec_id, content_version, artifacts),
                )
            )
        if any(states_rendered_move_facts(entry.rendering) for entry in artifacts):
            effects.append(
                _Effect(
                    key=("file_read", spec_id, content_version, "", digests),
                    run=partial(self.offer_reads, spec_id, content_version, artifacts),
                )
            )
        return tuple(effects)

    def offer_refills(
        self, spec_id: str, content_version: str, artifacts: Sequence[ArtifactEntryModel]
    ) -> None:
        """Hand the refill queue of `artifacts`, files of `{spec_id, content_version}` one of
        which `refill_due` names, to `deps.task_creates` (`offer_served_refills`), so its
        links read, operation row and task create run beside the request on the surface's
        pool. Every door that reads a root joins it before it answers, for at most
        `move_facts_refill.REFILL_OFFER_JOIN_SECONDS`: the analysis door, the export door and
        the Presentation frames, components and shares doors. A read with no join open refuses
        (`move_facts_refill.OfferedOutsideJoin`). A create that outlives the join, or
        one the full pool refuses, may queue nothing, and a later request's read of the root
        queues it again. It is offered once a request (`refills`)."""
        offer_served_refills(
            self._deps,
            task_creates=self._deps.task_creates,
            subject_id=spec_id,
            content_version=content_version,
            artifacts=artifacts,
        )

    def offer_reads(
        self, spec_id: str, content_version: str, artifacts: Sequence[ArtifactEntryModel]
    ) -> None:
        """Hand the write of the read of each bare frame-layout Parquet file of `artifacts` to
        `deps.task_creates` (`offer_listed_reads`), as a pool job no door joins. It is offered
        once a request (`refills`)."""
        offer_listed_reads(
            self._deps,
            task_creates=self._deps.task_creates,
            subject_id=spec_id,
            content_version=content_version,
            artifacts=artifacts,
        )
