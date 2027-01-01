"""Checks `LiveFrameStore` with in-memory snapshot, artifact, graph, and reference fakes."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import random
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Final, Never, cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame, canonical_frame_bytes
from dfo_frame_grammar.grammar import FrameError, derive_columns
from pydantic import MISSING

from dfo_apis.datasets.admission.allowance import (
    BUDGET_KEY,
    AllowanceExhausted,
    AllowanceKind,
    LiveAllowanceLedger,
)
from dfo_apis.datasets.admission.retention_admission import (
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
)
from dfo_apis.datasets.analysis.recipes.forms import RecipeRecord
from dfo_apis.datasets.analysis.recipes.store import RunWarnings
from dfo_apis.datasets.analysis.runner.requests import overlap_policy_key
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES
from dfo_apis.datasets.serving.builds.keeping import KeepingDeps
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.datasets.versions.manifests.description_record import collapse_steps, served_record
from dfo_apis.datasets.versions.manifests.manifest import version_document
from dfo_apis.datasets.versions.storage.reference_store import ReferenceWrite
from dfo_apis.presentation.frames import cache as frames_cache
from dfo_apis.presentation.frames import citations as frames_citations
from dfo_apis.presentation.frames import decode, frame_store, refs
from dfo_apis.presentation.frames import labels as frames_labels
from dfo_apis.presentation.frames.cache import (
    CachedFrame,
)
from dfo_apis.presentation.frames.frame_store import (
    FRAME1_MEDIA_TYPE,
    LiveFrameStore,
    frame_reads_bounded_by,
)
from dfo_apis.presentation.frames.pins import (
    PRESENTATION_PIN_REFERENCE_KIND,
)
from dfo_apis.stores.artifacts.errors import (
    ArtifactIntegrityError,
    ArtifactInventoryError,
    ArtifactNotFoundError,
    ArtifactWriteError,
)
from dfo_apis.stores.artifacts.inventory import ArtifactLocation
from dfo_apis.stores.artifacts.store import ArtifactSink, CopyBounds, StoredArtifact, Tier
from dfo_apis.stores.database.errors import DatasetStoreConnectionError
from dfo_apis.stores.database.v2_versions import LIVE_SHARE_REFERENCE_KIND
from dfo_apis.stores.dataset_records.snapshot import (
    ArtifactNotFound,
    Revocation,
    SnapshotRevoked,
    StoredArtifactLocation,
    StoredVersion,
    VersionState,
)
from dfo_apis.stores.dataset_records.version_facts import FrameLineage, ManifestFacts, VersionFacts
from dfo_apis.stores.specs.errors import (
    IdentityQuarantined,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX
from dfo_data_tools.assembler.core.ports import (
    Continuation,
    FrameRef,
    FrameUnavailable,
    LeftOutSeries,
    ResolvedFrame,
    RollingAnchor,
)
from dfo_data_tools.assembler.intents.bind import series_label
from dfo_data_tools.assembler.intents.resolve import resolve_selectors
from dfo_data_tools.assembler.mint.provenance import partial_period
from dfo_data_tools.assembler.pipeline.write import write_component
from dfo_data_tools.assembler.testing.fakes import FakeReleaseRegistry, FakeRevisionStore
from dfo_data_tools.assembler.testing.frames import (
    build_frame_doc,
    malaria_ethiopia_frame_ref,
    malaria_ethiopia_rows,
)
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.read_tally import note_unread
from dfo_data_tools.description.records.facts import (
    Builds,
    CaveatFact,
    ComposedVariable,
    ComputedFacts,
    DescriptionRecord,
    Evidence,
    FixedValue,
    InputVersion,
    SeriesFacts,
    StatusCounts,
    VariableFacts,
)
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.description.text.citation import citation_line
from dfo_data_tools.description.words.vocabulary import SourceDocumentFacts
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A_BILATERAL
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow, IndexStamp
from dfo_data_tools.indexes.code_index.views.members import canonical_identity
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE, read_frame1
from dfo_data_tools.materialise.reads import provenance_doc
from dfo_data_tools.materialise.reads.provenance_doc import (
    PROVENANCE_NAME_PROPERTIES,
    SourceDocumentNotFound,
)
from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.generation.stamp import GenerationStamp
from dfo_data_tools.platform.telemetry.timings import PhaseTimings, collecting
from dfo_data_tools.platform.vocabulary.roles import FlowFamily
from dfo_data_tools.platform.wire.caller import Caller
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.data_tools.datacommons.graph.lone_name_mixer import lone_name_client
from tests.data_tools.indexes.code_index.aid_identity import (
    IMPUTED_PROVENANCE,
    imputed_education_aid_identity,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    documenting,
    provenance_row,
)
from tests.data_tools.indexes.origin_catalogue.serving import test_graph as origin_graph
from tests.data_tools.materialise._canonical_frame import (
    canonical_frame_parquet,
    stored_canonical_frame_959f8bc,
)
from tests.data_tools.release.support import release_at_revision
from tests.fixtures.provenance import arc_targets

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


# -- Fakes ------------------------------------------------------------------


@dataclass
class _FakeSnapshotReader:
    versions: dict[tuple[str, str], StoredVersion] = field(default_factory=dict)
    locations: dict[tuple[str, str], list[StoredArtifactLocation]] = field(default_factory=dict)
    revocations: dict[tuple[str, str], Revocation] = field(default_factory=dict)
    calls: list[str] = field(default_factory=list)

    def read_version(self, subject_id: str, content_version: str) -> StoredVersion | None:
        self.calls.append("read_version")
        return self.versions.get((subject_id, content_version))

    def read_artifact_locations(
        self, subject_id: str, content_version: str
    ) -> list[StoredArtifactLocation]:
        self.calls.append("read_artifact_locations")
        return list(self.locations.get((subject_id, content_version), []))

    def read_revocation(self, subject_id: str, content_version: str) -> Revocation | None:
        self.calls.append("read_revocation")
        return self.revocations.get((subject_id, content_version))

    def read_version_state(
        self, subject_id: str, content_version: str, *, revoked_under: Sequence[str] = ()
    ) -> VersionState | None:
        self.calls.append("read_version_state")
        version = self.versions.get((subject_id, content_version))
        if version is None:
            return None
        revocation = next(
            (
                revoked
                for cv in (content_version, version.base_content_version)
                if cv is not None
                for subject in dict.fromkeys((subject_id, *revoked_under))
                if (revoked := self.revocations.get((subject, cv))) is not None
            ),
            None,
        )
        return VersionState(
            version=version,
            revocation=revocation,
            locations=list(self.locations.get((subject_id, content_version), [])),
        )


class _BufferedSink(io.BytesIO):
    """An in-memory sink that stores the result when `open_put` commits."""

    def __init__(self) -> None:
        super().__init__()
        self._result: StoredArtifact | None = None

    def _set_result(self, result: StoredArtifact) -> None:
        self._result = result

    def result(self) -> StoredArtifact:
        if self._result is None:
            raise RuntimeError("ArtifactSink.result() called before open_put committed")
        return self._result


class _FakeArtifactStore:
    """Implement the artifact operations used by `LiveFrameStore`."""

    def __init__(
        self,
        *,
        corrupt: frozenset[str] = frozenset(),
        copy_raises: Exception | None = None,
    ) -> None:
        self.objects: dict[tuple[Tier, str], bytes] = {}
        self.calls: list[tuple[str, Tier, str]] = []
        self._corrupt = corrupt
        self.copy_raises = copy_raises

    def seed(self, *, tier: Tier, data: bytes) -> str:
        """Test setup helper, not part of the `ArtifactStore` Protocol:
        stores `data` under its own digest, returns the digest."""
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        self.objects[(tier, digest)] = data
        return digest

    def put(self, data: bytes, *, tier: Tier) -> StoredArtifact:
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        key = (tier, digest)
        deduplicated = key in self.objects
        self.objects[key] = data
        return StoredArtifact(
            digest=digest,
            tier=tier,
            bucket="fake-bucket",
            object_name=digest,
            size_bytes=len(data),
            deduplicated=deduplicated,
        )

    @contextmanager
    def open_put(self, *, tier: Tier) -> Generator[ArtifactSink, None, None]:
        sink = _BufferedSink()
        yield sink
        sink._set_result(self.put(sink.getvalue(), tier=tier))

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        self.calls.append(("get", tier, artifact_digest))
        if artifact_digest in self._corrupt:
            raise ArtifactIntegrityError(
                digest=artifact_digest, tier=tier, computed_digest="sha256:corrupted"
            )
        key = (tier, artifact_digest)
        if key not in self.objects:
            raise ArtifactNotFoundError(digest=artifact_digest, tier=tier)
        return self.objects[key]

    def signed_location_url(
        self,
        digest: str,
        *,
        tier: Tier,
        bucket: str,
        object_name: str,
        ttl: timedelta,
        response_type: str,
        response_disposition: str,
    ) -> str:
        raise NotImplementedError("not exercised by LiveFrameStore")

    copy_lands_within = CopyBounds().lands_within

    def location(self, digest: str, *, tier: Tier) -> ArtifactLocation | None:
        if (tier, digest) not in self.objects:
            return None
        return ArtifactLocation(
            bucket="fake-bucket", object_name=digest, stored_at=datetime.min, renewal=0
        )

    def exists(self, digest: str, *, tier: Tier, read: object = None) -> bool:
        return (tier, digest) in self.objects

    def copy(
        self,
        digest: str,
        *,
        from_tier: Tier,
        to_tier: Tier,
        source: tuple[str, str] | None = None,
    ) -> StoredArtifact:
        self.calls.append(("copy", from_tier, digest))
        if self.copy_raises is not None:
            raise self.copy_raises
        source = (from_tier, digest)
        if source not in self.objects:
            raise ArtifactNotFoundError(digest=digest, tier=from_tier)
        data = self.objects[source]
        dest = (to_tier, digest)
        deduplicated = dest in self.objects
        self.objects[dest] = data
        return StoredArtifact(
            digest=digest,
            tier=to_tier,
            bucket="fake-bucket",
            object_name=digest,
            size_bytes=len(data),
            deduplicated=deduplicated,
        )

    def list(self, *, tier: Tier) -> frozenset[str]:
        return frozenset(digest for (t, digest) in self.objects if t == tier)


class FakeGraphReader:
    """Record batched node reads and optionally fail the whole batch: one holding a dcid in
    `raise_for`, or one asking for exactly `raise_for_properties`. A dcid in `arcs` answers
    with those arcs, any other with its `labels` entry as its `name`. A dcid in `unread`
    answers `None` and is held as unread on the bound read tally, as the graph client leaves a
    dcid it answers empty past its probe budget. With `probes_within_budget`, a batch read
    given a probe budget holds as unread each dcid it answers empty past that budget. Its
    generation stamp is `generation`'s, unknown by default."""

    def __init__(
        self,
        *,
        labels: dict[str, str] | None = None,
        arcs: dict[str, dict[str, tuple[str, ...]]] | None = None,
        raise_for: frozenset[str] = frozenset(),
        raise_for_properties: tuple[str, ...] | None = None,
        generation: FakeGeneration | None = None,
    ) -> None:
        self._labels = labels or {}
        self._arcs = arcs or {}
        self._generation = generation if generation is not None else FakeGeneration()
        self.raise_for = raise_for
        self.raise_for_properties = raise_for_properties
        self.unread: frozenset[str] = frozenset()
        self.probes_within_budget = False
        self.calls = 0
        self.node_arcs_many_calls: list[tuple[str, ...]] = []
        self.probe_budgets: list[int | None] = []
        self.node_arcs_many_requests: list[
            tuple[tuple[str, ...], tuple[str, ...], float | None]
        ] = []
        self.node_arc_targets_many_requests: list[
            tuple[tuple[str, ...], tuple[str, ...], float | None]
        ] = []

    def generation_stamp(self) -> GenerationStamp:
        return self._generation.stamp()

    def source_key(self) -> str:
        return "frame-store-graph"

    def node_label(self, dcid: str) -> str | None:
        raise NotImplementedError("not exercised by LiveFrameStore")

    def observation_facets_batch(self, *, stat_var: str, entities, deadline: float | None = None):
        raise NotImplementedError("not exercised by LiveFrameStore")

    def default_facet_policy(self, *, stat_var: str, axis: str):
        raise NotImplementedError("not exercised by LiveFrameStore")

    def node_arcs(self, dcid: str, *, properties):
        raise NotImplementedError("not exercised by LiveFrameStore")

    def node_subjects(self, dcid: str, *, property, filters=None, max_results: int):
        raise NotImplementedError("not exercised by LiveFrameStore")

    def node_arcs_many(
        self,
        dcids,
        *,
        properties,
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ):
        self.calls += 1
        dcids = tuple(dcids)
        self.probe_budgets.append(individual_probe_budget)
        self.node_arcs_many_calls.append(dcids)
        self.node_arcs_many_requests.append((dcids, tuple(properties), deadline))
        unread = [dcid for dcid in dcids if dcid in self.unread]
        note_unread(unread)
        answered = {**self._read(dcids, properties), **dict.fromkeys(unread)}
        if self.probes_within_budget and individual_probe_budget is not None and len(dcids) > 1:
            # The empty answers past the budget are left unprobed, as the graph client leaves
            # them; those within it are confirmed.
            empty = [dcid for dcid in dcids if answered[dcid] is None and dcid not in unread]
            note_unread(empty[individual_probe_budget:])
        return answered

    def node_arc_targets_many(self, dcids, *, properties, deadline: float | None = None):
        """The arcs `node_arcs_many` answers, each target carrying the name and type this
        double holds, recorded apart from `node_arcs_many`'s."""
        self.calls += 1
        dcids = tuple(dcids)
        self.node_arc_targets_many_requests.append((dcids, tuple(properties), deadline))
        nodes = {
            **{dcid: {"name": (label,)} for dcid, label in self._labels.items()},
            **self._arcs,
        }
        return arc_targets(self._read(dcids, properties), nodes)

    def _read(
        self, dcids: tuple[str, ...], properties
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        if any(dcid in self.raise_for for dcid in dcids) or (
            tuple(properties) == self.raise_for_properties
        ):
            raise GraphReadError(f"transport error looking up batch {dcids!r}")
        result: dict[str, dict[str, tuple[str, ...]] | None] = {}
        for dcid in dcids:
            if dcid in self._arcs:
                result[dcid] = self._arcs[dcid]
                continue
            label = self._labels.get(dcid)
            result[dcid] = {"name": (label,)} if label is not None else None
        return result

    def node_names_many(
        self,
        dcids,
        *,
        deadline: float | None = None,
    ) -> dict[str, tuple[str, ...]]:
        return {
            dcid: ((label,) if (label := self._labels.get(dcid)) is not None else ())
            for dcid in dict.fromkeys(dcids)
        }


@dataclass
class FakeReferenceWriter:
    records: dict[tuple[str, str, str, str, str], datetime] = field(default_factory=dict)
    revoked: set[tuple[str, str]] = field(default_factory=set)
    # (subject_id, content_version) pairs whose link a re-render replaced.
    unlinked: set[tuple[str, str]] = field(default_factory=set)
    calls: list[dict[str, object]] = field(default_factory=list)

    def record_reference(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
    ) -> datetime:
        key = (principal, artifact_digest, subject_id, content_version, reference_kind)
        self.calls.append({"method": "record_reference", "key": key, "now": now})
        if key not in self.records:
            self.records[key] = now
        return self.records[key]

    def record_reference_unless_revoked(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
        revoked_under: Sequence[str] = (),
    ) -> datetime:
        self.calls.append(
            {
                "method": "record_reference_unless_revoked",
                "key": (principal, artifact_digest, subject_id, content_version, reference_kind),
                "now": now,
            }
        )
        if any(
            (subject, content_version) in self.revoked for subject in (subject_id, *revoked_under)
        ):
            raise SnapshotRevoked(id=subject_id, content_version=content_version, reason="test")
        if (subject_id, content_version) in self.unlinked:
            raise ArtifactNotFound(
                id=subject_id, content_version=content_version, artifact_digest=artifact_digest
            )
        return self.record_reference(
            principal=principal,
            artifact_digest=artifact_digest,
            subject_id=subject_id,
            content_version=content_version,
            reference_kind=reference_kind,
            now=now,
        )

    def claim_reference_unless_revoked(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
        revoked_under: Sequence[str] = (),
    ) -> ReferenceWrite:
        key = (principal, artifact_digest, subject_id, content_version, reference_kind)
        changed = key not in self.records
        created_at = self.record_reference_unless_revoked(
            principal=principal,
            artifact_digest=artifact_digest,
            subject_id=subject_id,
            content_version=content_version,
            reference_kind=reference_kind,
            now=now,
            revoked_under=revoked_under,
        )
        return ReferenceWrite(created_at=created_at, changed=changed)

    def remove_reference(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
    ) -> None:
        key = (principal, artifact_digest, subject_id, content_version, reference_kind)
        self.calls.append({"method": "remove_reference", "key": key, "now": now})
        # A no-op, not an error, when no live row matches -- mirrors the
        # live store's own soft-delete contract (a plain `UPDATE ...
        # WHERE removed_at IS NULL` that matches zero rows commits fine).
        self.records.pop(key, None)

    def holds_reference(self, *, subject_id: str, content_version: str) -> bool:
        return any(
            key[2:4] == (subject_id, content_version) and key[4] != LIVE_SHARE_REFERENCE_KIND
            for key in self.records
        )


class _LegacyReferenceWriter:
    """Writer with `record_reference_unless_revoked` but no claim method."""

    def __init__(self) -> None:
        self.inner = FakeReferenceWriter()

    def record_reference_unless_revoked(self, **kwargs) -> datetime:
        return self.inner.record_reference_unless_revoked(**kwargs)

    def remove_reference(self, **kwargs) -> None:
        self.inner.remove_reference(**kwargs)


# -- Fixtures -----------------------------------------------------------


def _record_stub() -> DescriptionRecord:
    """A dataset version's record holding no variables, steps, caveats or source-unit counts,
    for a test that needs a record held and none of its words."""
    return DescriptionRecord.model_construct(
        computed=None,
        variables=None,
        caveats=[],
        steps=[],
        series=SeriesFacts.model_construct(by_source_unit=None),
    )


def _frame1_with(**members: object) -> bytes:
    """The malaria frame1 document with `members` replaced; a `None` member is left out."""
    doc = build_frame_doc(role_keys=("recipient",), rows=malaria_ethiopia_rows())
    doc.update(members)
    return json.dumps({key: value for key, value in doc.items() if value is not None}).encode()


def _frame1_with_repeated_row() -> bytes:
    """The malaria document with its first row stored twice."""
    doc = build_frame_doc(role_keys=("recipient",), rows=malaria_ethiopia_rows())
    rows = cast("list[list[object]]", doc["rows"])
    rows.insert(1, list(rows[0]))
    return json.dumps(doc).encode()


def _frame1_without(column: str) -> bytes:
    """The malaria frame1 document without `column`."""
    doc = build_frame_doc(role_keys=("recipient",), rows=malaria_ethiopia_rows())
    columns = cast("list[str]", doc["columns"])
    index = columns.index(column)
    doc["columns"] = [name for name in columns if name != column]
    doc["rows"] = [
        [cell for position, cell in enumerate(row) if position != index]
        for row in cast("list[list[object]]", doc["rows"])
    ]
    return json.dumps(doc).encode()


def _frame_bytes() -> bytes:
    doc = build_frame_doc(role_keys=("recipient",), rows=malaria_ethiopia_rows())
    return json.dumps(doc).encode("utf-8")


def _frame_bytes_with_converted_unit() -> bytes:
    """Build frame bytes with a converted unit cell as a JSON object."""
    doc = {
        "frame_version": "frame1",
        "columns": [
            "stat_var",
            "recipient",
            "time_period",
            "value",
            "unit",
            "measurementMethod",
            "provenance",
            "status",
        ],
        "rows": [
            [
                "dcid:MalariaGrantDisbursements",
                "country/ETH",
                period,
                value,
                {"currency": "USD", "prices": "constant", "base_year": 2015},
                None,
                "src_oecd_dac",
                None,
            ]
            for period, value in {"2015": 412.3, "2016": 455.1}.items()
        ],
    }
    return json.dumps(doc).encode("utf-8")


def _location(
    *,
    digest: str,
    tier: str,
    media_type: str = FRAME1_MEDIA_TYPE,
    stored_at: datetime = _NOW,
    created_at: datetime = _NOW,
    rendering_key: str = "frame1",
    rendering: dict[str, object] | None = None,
) -> StoredArtifactLocation:
    return StoredArtifactLocation(
        artifact_digest=digest,
        rendering_key=rendering_key,
        rendering=rendering if rendering is not None else {},
        media_type=media_type,
        size_bytes=0,
        created_at=created_at,
        stored_at=stored_at,
        tier=tier,
        bucket="fake-bucket",
        object_name=digest,
    )


def _facts(frame_ref: FrameRef) -> VersionFacts:
    """A published frame's lineage, or a dataset version's facts with no cited source."""
    if frame_ref.spec_id.startswith("ops_"):
        return FrameLineage(input_content_versions=[])
    return ManifestFacts(
        prepared_at=datetime(2026, 1, 1, tzinfo=UTC),
        definition={"schema_version": 1, "spec_id": frame_ref.spec_id, "identity": {}},
        coverage={"rows": 0, "dimensions": []},
        citation={"text": "", "sources": []},
        trace={},
        warnings=[],
    )


def _version(frame_ref: FrameRef) -> StoredVersion:
    return StoredVersion(
        subject_id=frame_ref.spec_id,
        subject_kind="spec",
        content_version=frame_ref.content_version,
        schema_version=1,
        facts=_facts(frame_ref),
    )


def _collapsed_version(frame_ref: FrameRef, *, base_content_version: str) -> StoredVersion:
    """Build a stored version that names its source content version."""
    return StoredVersion(
        subject_id=frame_ref.spec_id,
        subject_kind="spec",
        content_version=frame_ref.content_version,
        schema_version=1,
        facts=_facts(frame_ref),
        base_content_version=base_content_version,
    )


@dataclass
class Clock:
    """A store's clock, which a test moves past the wait before a description record that is
    not final is read again."""

    now: datetime = _NOW

    def __call__(self) -> datetime:
        return self.now

    def pass_recheck(self) -> None:
        self.now += frame_store.RECHECK


def build_store(
    *,
    snapshots: _FakeSnapshotReader | None = None,
    artifacts: _FakeArtifactStore | None = None,
    graph=None,
    reference_writer: FakeReferenceWriter | None = None,
    allowances: LiveAllowanceLedger | None = None,
    now: Callable[[], datetime] = lambda: _NOW,
    **kwargs,
) -> LiveFrameStore:
    return LiveFrameStore(
        snapshots=snapshots if snapshots is not None else _FakeSnapshotReader(),
        artifacts=artifacts if artifacts is not None else _FakeArtifactStore(),
        graph=graph,
        reference_writer=reference_writer
        if reference_writer is not None
        else FakeReferenceWriter(),
        allowances=allowances,
        now=now,
        **kwargs,
    )


def happy_path_fixture() -> tuple[_FakeSnapshotReader, _FakeArtifactStore, FrameRef, str]:
    frame_ref = malaria_ethiopia_frame_ref()
    data = _frame_bytes()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    return snapshots, artifacts, frame_ref, digest


def _published_ops_frame_ref() -> FrameRef:
    """Return the identifier pair used by a published derived frame."""
    return FrameRef(spec_id="ops_" + "c" * 32, content_version="ocv_" + "d" * 32)


def ops_happy_path_fixture() -> tuple[_FakeSnapshotReader, _FakeArtifactStore, FrameRef, str]:
    """Build a working-tier frame fixture with a published `ops_`/`ocv_` pair."""
    frame_ref = _published_ops_frame_ref()
    data = _frame_bytes()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    return snapshots, artifacts, frame_ref, digest


# -- load(): happy path + cache -------------------------------------------


def test_load_reads_a_version_s_canonical_frame_ahead_of_its_frame1_document():
    """The canonical frame loads as the parsed frame1 document of its frame, and a frame1
    document beside it is never read."""
    frame_ref = malaria_ethiopia_frame_ref()
    frame = Frame.build(role_keys=("recipient",), rows=malaria_ethiopia_rows())
    artifacts = _FakeArtifactStore()
    canonical = artifacts.seed(tier=Tier.working, data=canonical_frame_parquet((frame,)))
    frame1 = artifacts.seed(tier=Tier.working, data=b"never read")
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=frame1, tier=Tier.working.value),
                _location(
                    digest=canonical,
                    tier=Tier.working.value,
                    media_type=CANONICAL_FRAME_MEDIA_TYPE,
                    rendering_key="frame",
                    rendering={"format": "frame"},
                ),
            ]
        },
    )

    resolved = build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    assert resolved.frame == json.loads(canonical_frame_bytes(frame))
    assert [call for call in artifacts.calls if call[0] == "get"] == [
        ("get", Tier.working, canonical)
    ]


def _canonical_frame_fixture() -> tuple[_FakeSnapshotReader, _FakeArtifactStore, FrameRef, Frame]:
    """A version whose only stored frame is the canonical frame of the malaria rows."""
    frame = Frame.build(role_keys=("recipient",), rows=malaria_ethiopia_rows())
    snapshots, artifacts, frame_ref = _canonical_frame_version(canonical_frame_parquet((frame,)))
    return snapshots, artifacts, frame_ref, frame


def _canonical_frame_version(
    data: bytes,
) -> tuple[_FakeSnapshotReader, _FakeArtifactStore, FrameRef]:
    """A version whose only stored frame is the canonical frame `data`."""
    frame_ref = malaria_ethiopia_frame_ref()
    artifacts = _FakeArtifactStore()
    canonical = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(
                    digest=canonical,
                    tier=Tier.working.value,
                    media_type=CANONICAL_FRAME_MEDIA_TYPE,
                    rendering_key="frame",
                    rendering={"format": "frame"},
                )
            ]
        },
    )
    return snapshots, artifacts, frame_ref


def test_load_refuses_a_canonical_frame_over_the_row_bound_from_its_footer(monkeypatch):
    """A canonical frame with more rows than `frame_max_rows` refuses `missing_rendering` on
    its Parquet footer's row count, and its rows are never decoded."""
    snapshots, artifacts, frame_ref, frame = _canonical_frame_fixture()

    def never_decoded(*_args, **_kwargs):
        raise AssertionError("an oversized frame's rows were decoded")

    monkeypatch.setattr(decode, "read_canonical_frame_table", never_decoded)
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, frame_max_rows=frame.table.num_rows - 1
    )

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "missing_rendering"


def test_load_refuses_a_canonical_frame_over_the_row_bound_before_fetching_it():
    """A version whose facts record more rows than `frame_max_rows` refuses
    `missing_rendering` on the stored count, and the artifact store is never asked for the
    frame."""
    snapshots, artifacts, frame_ref, frame = _canonical_frame_fixture()
    key = (frame_ref.spec_id, frame_ref.content_version)
    version = snapshots.versions[key]
    facts = cast(ManifestFacts, version.facts)
    snapshots.versions[key] = replace(
        version,
        facts=replace(facts, coverage={**facts.coverage, "rows": frame.table.num_rows}),
    )
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, frame_max_rows=frame.table.num_rows - 1
    )

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "missing_rendering"
    assert [call for call in artifacts.calls if call[0] == "get"] == []


@pytest.mark.parametrize(
    ("size_bytes", "loads"),
    [
        pytest.param(DEFAULT_FRAME1_DECODE_MAX_BYTES, True, id="at-the-cap"),
        pytest.param(DEFAULT_FRAME1_DECODE_MAX_BYTES + 1, False, id="past"),
    ],
)
def test_load_bounds_a_frame1_document_by_its_recorded_size_as_datasets_does(
    size_bytes: int, loads: bool
):
    """A frame1 document recorded one byte past the default `frame1_decode_max_bytes` refuses
    `missing_rendering` before its object is fetched, as the Datasets observations door refuses
    it `over_ceiling` (`tests/apis/datasets/doors/stored/test_observations_door.py`). One at the cap loads."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    key = (frame_ref.spec_id, frame_ref.content_version)
    snapshots.locations[key] = [
        replace(location, size_bytes=size_bytes) for location in snapshots.locations[key]
    ]
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    if loads:
        assert store.load(frame_ref=frame_ref)
        return
    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "missing_rendering"
    assert [call for call in artifacts.calls if call[0] == "get"] == []


def _parquet_bytes() -> bytes:
    sink = io.BytesIO()
    table = pa.table({"name": [f"row {index}" for index in range(5000)]})
    pq.write_table(table, sink, compression="snappy")
    return sink.getvalue()


def _footer_zeroed(data: bytes) -> bytes:
    footer = int.from_bytes(data[-8:-4], "little")
    return data[: -8 - footer] + bytes(footer) + data[-8:]


def _pages_flipped(data: bytes) -> bytes:
    flipped = bytearray(data)
    for index in range(40, 2000, 3):
        flipped[index] ^= 0xFF
    return bytes(flipped)


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(lambda _: b"not a parquet file", id="not-parquet"),
        pytest.param(lambda _: b"", id="empty"),
        pytest.param(_footer_zeroed, id="footer-zeroed"),
        pytest.param(_pages_flipped, id="pages-flipped"),
        pytest.param(lambda data: data[: len(data) // 2], id="body-truncated"),
        pytest.param(lambda data: data[:4] + data[len(data) // 2 :], id="tail-kept"),
    ],
)
def test_load_refuses_a_canonical_frame_whose_bytes_do_not_decode(corrupt):
    """Stored bytes that match their digest and do not decode as a frame never load, so the
    load refuses `missing_rendering`."""
    snapshots, artifacts, frame_ref = _canonical_frame_version(corrupt(_parquet_bytes()))
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "missing_rendering"


def test_load_refuses_a_frame_of_another_schema():
    """A Parquet file that is no canonical frame decodes, and the grammar refuses its schema."""
    snapshots, artifacts, frame_ref = _canonical_frame_version(_parquet_bytes())

    with pytest.raises(FrameUnavailable) as excinfo:
        build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    assert excinfo.value.reason == "missing_rendering"


def _frame_of_every_unit() -> Frame:
    """The malaria rows, holding every form a `unit` cell stores in turn."""
    units = (
        None,
        "USDollar",
        {"currency": "USD", "prices": "current"},
        {"currency": "EUR", "prices": "constant", "base_year": 2020},
        {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
        {
            "numerator": {"currency": "USD", "prices": "current"},
            "denominator": {"currency": "EUR", "prices": "current"},
        },
    )
    rows = (
        {**row, "unit": units[index % len(units)]}
        for index, row in enumerate(malaria_ethiopia_rows())
    )
    return Frame.build(role_keys=("recipient",), rows=rows)


def test_every_bit_flip_of_a_canonical_frame_loads_or_refuses_missing_rendering():
    """A stored frame's bytes can break anywhere, and each break is a permanent refusal."""
    data = canonical_frame_parquet((_frame_of_every_unit(),))
    rng = random.Random(7)
    for _ in range(1000):
        mutant = bytearray(data)
        mutant[rng.randrange(len(mutant))] ^= 1 << rng.randrange(8)
        snapshots, artifacts, frame_ref = _canonical_frame_version(bytes(mutant))
        store = build_store(snapshots=snapshots, artifacts=artifacts)
        try:
            store.load(frame_ref=frame_ref)
        except FrameUnavailable as refused:
            assert refused.reason == "missing_rendering"


DECODE_FAILURES = [
    pytest.param(FrameError("schema_violation", "exemplar"), id="frame-error"),
    pytest.param(pa.ArrowInvalid("exemplar"), id="arrow-invalid"),
    pytest.param(OSError("exemplar"), id="os-error"),
    pytest.param(
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"), id="unicode-decode-error"
    ),
]
"""A failure of each kind a reader of stored frame bytes raises for bytes that do not decode,
which Datasets refuses alike (`tests/apis/datasets/wire/refusals/test_stored_frame1.py`)."""


@pytest.mark.parametrize("raised", DECODE_FAILURES)
def test_a_stored_frame_that_does_not_decode_refuses_missing_rendering(
    monkeypatch: pytest.MonkeyPatch, raised: Exception
):
    snapshots, artifacts, frame_ref, _ = _canonical_frame_fixture()
    monkeypatch.setattr(decode, "read_canonical_frame_table", raises(raised))

    with pytest.raises(FrameUnavailable) as excinfo:
        build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    assert excinfo.value.reason == "missing_rendering"


@pytest.mark.parametrize(
    "raised",
    [
        pytest.param(MemoryError(), id="python-out-of-memory"),
        pytest.param(pa.ArrowMemoryError("exemplar"), id="arrow-out-of-memory"),
    ],
)
def test_load_refuses_io_when_decoding_runs_out_of_memory(
    monkeypatch: pytest.MonkeyPatch, raised: Exception
):
    def fail(_data: bytes, *, columns: object = None) -> Never:
        raise raised

    snapshots, artifacts, frame_ref, _ = _canonical_frame_fixture()
    monkeypatch.setattr(decode, "read_canonical_frame_table", fail)

    with pytest.raises(FrameUnavailable) as excinfo:
        build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    assert excinfo.value.reason == "io"
    assert excinfo.value.retry_after_s == decode.DECODE_RETRY_AFTER_S


def raises(raised: Exception) -> Callable[..., Never]:
    def fail(*_args: object, **_kwargs: object) -> Never:
        raise raised

    return fail


def _logged_traceback_names(exc: BaseException, digest: str) -> bool:
    """Whether the traceback the platform logs for `exc` names `digest`."""
    return digest in logging.Formatter().formatException((type(exc), exc, exc.__traceback__))


@pytest.mark.parametrize(
    "site", ["read_canonical_frame_table", "canonical_frame_document", "compute_structural_view"]
)
@pytest.mark.parametrize(
    "raised", [pytest.param(TypeError, id="type"), pytest.param(KeyError, id="key")]
)
def test_a_defect_reading_a_stored_frame_reaches_internal_error_naming_its_digest(
    monkeypatch: pytest.MonkeyPatch, site: str, raised: type[Exception]
):
    """A refusal comes only from a check of the stored content, so a raised defect stays one
    whatever its type."""
    snapshots, artifacts, frame_ref, _ = _canonical_frame_fixture()
    monkeypatch.setattr(decode, site, raises(raised("exemplar")))

    with pytest.raises(raised) as excinfo:
        build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    ((location,),) = snapshots.locations.values()
    assert _logged_traceback_names(excinfo.value, location.artifact_digest)


def test_a_structural_view_out_of_memory_refuses_io(monkeypatch: pytest.MonkeyPatch):
    snapshots, artifacts, frame_ref, _ = _canonical_frame_fixture()
    monkeypatch.setattr(decode, "compute_structural_view", raises(MemoryError()))

    with pytest.raises(FrameUnavailable) as excinfo:
        build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    assert excinfo.value.reason == "io"


def _with_column(data: bytes, name: str, array: pa.Array) -> bytes:
    """The canonical frame `data` with column `name` replaced, as a damaged artifact holds it."""
    table = pq.read_table(pa.BufferReader(data))
    sink = io.BytesIO()
    pq.write_table(table.set_column(table.column_names.index(name), name, array), sink)
    return sink.getvalue()


def _stored_cell(data: bytes, name: str, cell: object) -> bytes:
    """`data` with column `name` holding `cell` in every row."""
    table = pq.read_table(pa.BufferReader(data))
    return _with_column(
        data, name, pa.array([cell] * table.num_rows, table.schema.field(name).type)
    )


@pytest.mark.parametrize(
    ("name", "cell"),
    [
        pytest.param("unit", {"ref": None, "request": None, "composed": None}, id="no-variant"),
        pytest.param("unit", {"ref": "USD", "composed": '{"a":1}'}, id="two-variants"),
        pytest.param("unit", {"ref": ""}, id="empty-ref"),
        pytest.param("unit", {"request": {"currency": None, "prices": None}}, id="empty-request"),
        pytest.param(
            "unit", {"request": {"currency": "USD", "prices": "constant"}}, id="no-base-year"
        ),
        pytest.param("unit", {"composed": "not json"}, id="composed-not-json"),
        pytest.param("unit", {"composed": "[" * 100_000}, id="composed-past-the-parser"),
        pytest.param(
            "unit",
            {"composed": '{"numerator":' + "9" * 5000 + ',"denominator":"USD"}'},
            id="composed-past-the-digit-limit",
        ),
        pytest.param(
            "unit",
            {"composed": '{"numerator":"a","numerator":"b","denominator":"USD"}'},
            id="composed-repeats-a-member",
        ),
        pytest.param("unit", {"composed": '"USD"'}, id="composed-a-ref"),
        pytest.param("unit", {"composed": "null"}, id="composed-null"),
        pytest.param("unit", {"composed": '{"numerator":"USD"}'}, id="composed-one-side"),
        pytest.param(
            "unit",
            {"composed": '{"numerator":"USD","denominator":{"stat_var":3}}'},
            id="composed-bad-side",
        ),
        pytest.param("time_period", None, id="null-period"),
        pytest.param("time_period", "20:0", id="unparseable-period"),
        pytest.param("stat_var", None, id="null-stat-var"),
        pytest.param("recipient", None, id="null-role"),
        pytest.param("value", None, id="null-value"),
    ],
)
def test_a_malformed_stored_cell_refuses_missing_rendering_naming_its_digest(
    caplog: pytest.LogCaptureFixture, name: str, cell: object
):
    data = canonical_frame_parquet((_frame_of_every_unit(),))
    snapshots, artifacts, frame_ref = _canonical_frame_version(data)
    assert build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    snapshots, artifacts, frame_ref = _canonical_frame_version(_stored_cell(data, name, cell))
    with caplog.at_level(logging.ERROR), pytest.raises(FrameUnavailable) as excinfo:
        build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    assert excinfo.value.reason == "missing_rendering"
    ((location,),) = snapshots.locations.values()
    (record,) = caplog.records
    assert record.args[0] == location.artifact_digest
    assert record.exc_info[0] is FrameError


@pytest.mark.parametrize(
    ("column", "cell"),
    [
        pytest.param("unit", ["USD"], id="unit-a-list"),
        pytest.param("unit", {"currency": "USD"}, id="unit-no-prices"),
        pytest.param("unit", {"numerator": "USD"}, id="unit-one-side"),
        pytest.param("time_period", None, id="period-null"),
        pytest.param("time_period", 2020, id="period-a-number"),
        pytest.param("time_period", ["2020"], id="period-a-list"),
        pytest.param("time_period", "20:0", id="period-unparseable"),
        pytest.param("recipient", None, id="role-null"),
        pytest.param("recipient", "country/\ud800", id="role-a-lone-surrogate"),
        pytest.param("unit", "\ud800", id="unit-ref-a-lone-surrogate"),
        pytest.param("value", None, id="value-null"),
        pytest.param("value", "1.5", id="value-a-numeric-string"),
        pytest.param("value", "abc", id="value-a-string"),
        pytest.param("value", [1], id="value-a-list"),
        pytest.param("value", 10**400, id="value-past-the-double-range"),
        pytest.param("value", True, id="value-a-boolean"),
    ],
)
def test_a_malformed_frame1_cell_refuses_missing_rendering(column: str, cell: object):
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    document = json.loads(artifacts.objects[(Tier.working, digest)])
    index = document["columns"].index(column)
    document["rows"][0][index] = cell
    artifacts.objects[(Tier.working, digest)] = json.dumps(document).encode()

    with pytest.raises(FrameUnavailable) as excinfo:
        build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    assert excinfo.value.reason == "missing_rendering"


def test_a_stored_frame_that_does_not_decode_logs_its_digest_and_cause(
    caplog: pytest.LogCaptureFixture,
):
    snapshots, artifacts, frame_ref = _canonical_frame_version(b"not a parquet file")

    with caplog.at_level(logging.ERROR), pytest.raises(FrameUnavailable):
        build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)

    (record,) = caplog.records
    (digest, cause, _) = record.args
    ((location,),) = snapshots.locations.values()
    assert digest == location.artifact_digest
    assert cause == "ArrowInvalid"
    assert record.exc_info[0] is pa.ArrowInvalid


def _a_defect(**_: object) -> Never:
    raise ValueError("a defect in the reading code")


def test_a_value_error_in_the_structural_view_is_a_defect(monkeypatch: pytest.MonkeyPatch):
    """A bare `ValueError` is a defect in the reading code, not malformed content
    (`dfo_data_tools.materialise.output.formats.STORED_FRAME_DECODE_ERRORS`). Raised in the structural view, it
    propagates, so the door answers `internal_error` (500) and no share reads the frame as
    gone."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    monkeypatch.setattr(decode, "compute_structural_view", _a_defect)

    with pytest.raises(ValueError, match="a defect"):
        build_store(snapshots=snapshots, artifacts=artifacts).load(frame_ref=frame_ref)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"not json", id="not-json"),
        pytest.param(b"\xff\xfe", id="not-utf8"),
        pytest.param(b"[" * 100_000, id="nested-past-the-parser"),
        pytest.param(b"null", id="null"),
        pytest.param(b"[]", id="list"),
        pytest.param(b"{}", id="no-columns"),
        pytest.param(b'{"columns": 3, "rows": []}', id="columns-not-a-list"),
        pytest.param(b'{"columns": ["a", "b"], "rows": [[1]]}', id="short-row"),
        pytest.param(b"[" + b"9" * 5000 + b"]", id="integer-past-the-digit-limit"),
        pytest.param(_frame1_with(frame_version="frame2"), id="another-version"),
        pytest.param(_frame1_with(frame_version=None), id="no-version"),
        pytest.param(_frame1_with(columns=["stat_var", 3], rows=[]), id="a-column-not-a-name"),
        pytest.param(
            json.dumps(
                {"frame_version": "frame1", "columns": ["stat_var", "\ud800"], "rows": []}
            ).encode(),
            id="a-column-name-with-a-lone-surrogate",
        ),
        pytest.param(_frame1_with(rows=[["dcid:X"]]), id="a-short-row"),
        pytest.param(_frame1_with_repeated_row(), id="a-repeated-grain"),
        pytest.param(_frame1_without("provenance"), id="no-provenance-column"),
        pytest.param(
            _frame1_with(columns=["stat_var", "stat_var", "time_period", "value", "unit"], rows=[]),
            id="a-repeated-column",
        ),
    ],
)
def test_a_frame1_document_that_is_not_a_frame_refuses_missing_rendering(data: bytes):
    with pytest.raises(FrameUnavailable) as excinfo:
        decode.decode_frame(data, location=_location(digest="d", tier="working"), max_rows=9)

    assert excinfo.value.reason == "missing_rendering"


def _frame1_with_value(value: int) -> bytes:
    """The malaria document with `value` in its first row, as `write_frame1` writes a whole
    number: a JSON integer."""
    doc = build_frame_doc(role_keys=("recipient",), rows=malaria_ethiopia_rows())
    columns = cast("list[str]", doc["columns"])
    cast("list[list[object]]", doc["rows"])[0][columns.index("value")] = value
    return json.dumps(doc).encode()


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(_frame1_with(), id="whole"),
        pytest.param(_frame1_without("measurementMethod"), id="before-measurementMethod"),
        pytest.param(_frame1_without("status"), id="before-status"),
        pytest.param(_frame1_with_value(20_900_000_000_000_000), id="a-value-past-2-to-the-53"),
    ],
)
def test_a_frame1_document_decodes_as_the_canonical_frame_of_its_rows(data: bytes):
    """A frame1 document, of any age and past the row bound, decodes to the document of the
    canonical frame of its rows, with its unit cells shared, and counts in the cache at that
    frame's measure whatever its byte length. The malaria document holds 9 rows."""
    doc, size = decode.decode_frame(
        data, location=_location(digest="d", tier="working"), max_rows=1
    )
    canonical = canonical_frame_parquet((read_frame1(data),))
    canonical_doc, canonical_size = decode.decode_frame(
        canonical,
        location=_location(digest="c", tier="working", media_type=CANONICAL_FRAME_MEDIA_TYPE),
        max_rows=9,
    )

    rows, columns = cast("list[list[object]]", doc["rows"]), cast("list[str]", doc["columns"])
    unit = columns.index("unit")
    assert doc == canonical_doc
    assert all(row[unit] is rows[0][unit] for row in rows)
    assert size == canonical_size == decode.document_bytes(rows=9, columns=len(columns))
    assert size != len(data)


def test_load_decodes_a_canonical_frame_at_the_row_bound():
    snapshots, artifacts, frame_ref, frame = _canonical_frame_fixture()
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, frame_max_rows=frame.table.num_rows
    )

    assert store.load(frame_ref=frame_ref).frame == json.loads(canonical_frame_bytes(frame))


def test_load_reads_a_canonical_frame_stored_before_unit_recipes():
    """A canonical frame stored under frame grammar kit 959f8bc, whose unit `request` has no
    `recipe`, loads as the frame1 document its release read from it."""
    data, _frame_sha256, document = stored_canonical_frame_959f8bc()
    snapshots, artifacts, frame_ref = _canonical_frame_version(data)

    assert build_store(snapshots=snapshots, artifacts=artifacts).load(
        frame_ref=frame_ref
    ).frame == (document)


def test_load_resolves_a_frame_with_view_manifest_and_labels(bind_catalogue):
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    graph = FakeGraphReader(
        labels={
            "MalariaGrantDisbursements": "Malaria Grant Disbursements",
            "country/ETH": "Ethiopia",
            "src_oecd_dac": "OECD DAC",
        },
        generation=FakeGeneration(token="gen-1"),
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)
    bind_catalogue(FakeCatalogue(build_id="build-1"))

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.frame_ref == frame_ref
    assert resolved.frame["frame_version"] == "frame1"
    assert resolved.structural_view.series_count == 1
    assert resolved.manifest == version_document(_version(frame_ref))
    assert resolved.labels["dcid:MalariaGrantDisbursements"] == "Malaria Grant Disbursements"
    assert resolved.labels["country/ETH"] == "Ethiopia"
    assert resolved.labels["src_oecd_dac"] == "OECD DAC"
    # One batched label read covers every ref but the unlisted provenance, which its name read
    # covers.
    assert sorted(graph.node_arcs_many_calls) == [("MalariaGrantDisbursements", "country/ETH")]
    assert [dcids for dcids, _, _ in graph.node_arc_targets_many_requests] == [("src_oecd_dac",)]
    assert (resolved.graph_generation, resolved.catalogue_build) == (
        "gen-1",
        f"build-1@{current_release().release_id}",
    )


def test_load_labels_a_breakdown_cell_from_the_code_index_with_no_graph_read(bind_catalogue):
    """A decoded `stat_var_<code_system>` cell holds a code dcid. The load names it by the
    code index's label, keeps it out of the graph label read, and a card's series label reads
    that name. A label one code of the code system carries maps to its dcid for stored
    selects; a label two codes carry, one of them outside the frame, maps to none."""
    frame_ref = malaria_ethiopia_frame_ref()
    shared = [
        CodeRow(
            dcid=f"CRSPurposeCode1222{last}",
            code_system="crsPurpose",
            code=f"1222{last}",
            label="Basic health",
            synonyms=(),
            parent=None,
        )
        for last in "01"
    ]
    rows = [
        {**row, "stat_var_crsPurpose": code.dcid}
        for code in (_EDUCATION_ROW, shared[0])
        for row in malaria_ethiopia_rows()
    ]
    doc = build_frame_doc(role_keys=("recipient", "stat_var_crsPurpose"), rows=rows)
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=json.dumps(doc).encode("utf-8"))
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    graph = FakeGraphReader(
        labels={"MalariaGrantDisbursements": "Malaria", "country/ETH": "Ethiopia"}
    )
    index = CodeIndex(
        stamp=_code_index([]).stamp,
        declarations=(get_index().declarations["crsPurpose"],),
        codes=(_EDUCATION_ROW, *shared),
        statvars=(),
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph, code_index=index)
    bind_catalogue(FakeCatalogue(build_id="build-1"))

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels[_EDUCATION_ROW.dcid] == "Education"
    assert resolved.codes_by_label == {"stat_var_crsPurpose": {"Education": _EDUCATION_ROW.dcid}}
    assert all(_EDUCATION_ROW.dcid not in call for call in graph.node_arcs_many_calls)
    columns = cast("Sequence[str]", resolved.frame["columns"])
    coordinates = {"recipient": "country/ETH", "stat_var_crsPurpose": _EDUCATION_ROW.dcid}
    assert series_label(coordinates=coordinates, columns=columns, labels=resolved.labels) == (
        "Ethiopia / Education"
    )


def test_load_finds_its_unlisted_provenances_once_and_starts_no_pool(monkeypatch, bind_catalogue):
    """A load beside whose label read a provenance name read runs finds the provenances the
    catalogue does not list once, and runs the name read on the shared pool."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    graph = FakeGraphReader(
        labels={"MalariaGrantDisbursements": "Malaria", "src_oecd_dac": "OECD DAC"}
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)
    bind_catalogue(FakeCatalogue(build_id="build-1"))
    finds: list[list[str]] = []
    unnamed = provenance_doc.unnamed_provenances

    def finding(dcids, *, catalogue):
        finds.append(list(dcids))
        return unnamed(dcids, catalogue=catalogue)

    def no_pool(*_args, **_kwargs):
        raise AssertionError("a load starts no thread pool")

    monkeypatch.setattr(provenance_doc, "unnamed_provenances", finding)
    monkeypatch.setattr(frames_labels, "unnamed_provenances", finding)
    monkeypatch.setattr(frames_labels, "ThreadPoolExecutor", no_pool)

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels["src_oecd_dac"] == "OECD DAC"
    assert finds == [["src_oecd_dac"]]


@pytest.mark.parametrize(
    "names",
    [
        ("Ethiopia", "Federal Democratic Republic of Ethiopia"),
        ("Federal Democratic Republic of Ethiopia", "Ethiopia"),
    ],
)
def test_load_labels_a_node_of_several_names_as_the_node_door_does(bind_catalogue, names):
    """A card's label is the node's `display_name`, whatever order the graph gives its names."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    graph = FakeGraphReader(labels={}, arcs={"country/ETH": {"name": names}})
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)
    bind_catalogue(FakeCatalogue(build_id="build-1"))

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels["country/ETH"] == "Federal Democratic Republic of Ethiopia"


def test_load_labels_a_place_the_mixer_names_only_in_a_batch(bind_catalogue):
    """The dev mixer answers a one-dcid `->name` read empty for some named places; a card still
    labels each place by its name when the graph client reads every dcid alone."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    names = {"country/ETH": "Ethiopia", "MalariaGrantDisbursements": "Malaria grants"}
    graph = lone_name_client(names, node_arc_chunk_size=1)
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)
    bind_catalogue(FakeCatalogue(build_id="build-1"))

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels["country/ETH"] == "Ethiopia"
    assert resolved.labels["dcid:MalariaGrantDisbursements"] == "Malaria grants"


def test_load_labels_the_entities_and_members_a_coverage_warning_counts():
    """An entity or member that served nothing holds no row, so the refs a
    `coverage_below_scope` warning carries join the frame's one label batch."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    version = snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)]
    warning = {
        "code": "coverage_below_scope",
        "severity": "warn",
        "message": "Short of scope.",
        "unserved_entities": {"count": 1, "refs": ["dcid:country/SEN"]},
        "member_count": 3,
        "off_cadence_members": {"count": 1, "refs": ["dcid:YouthRate"]},
        "out_of_window_members": {"count": 1, "refs": ["dcid:AdultRate"]},
    }
    snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)] = replace(
        version, facts=replace(version.facts, warnings=[warning])
    )
    graph = FakeGraphReader(
        labels={
            "MalariaGrantDisbursements": "Malaria Grant Disbursements",
            "YouthRate": "Youth rate",
            "AdultRate": "Adult rate",
            "country/SEN": "Senegal",
        }
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    resolved = store.load(frame_ref=frame_ref)

    assert (
        resolved.labels["dcid:country/SEN"],
        resolved.labels["dcid:YouthRate"],
        resolved.labels["dcid:AdultRate"],
    ) == ("Senegal", "Youth rate", "Adult rate")
    (label_read,) = graph.node_arcs_many_calls
    assert {"country/SEN", "YouthRate", "AdultRate"} <= set(label_read)


def test_load_names_row_and_withheld_provenances_by_their_dataset_in_the_label_read():
    """A base provenance node is named for its import, so the row's provenance and a withheld
    one take the name of their parent Dataset, as a source citation does. Both ride one name
    read, which carries their parents' names and is timed as `provenance_names`, and the
    frame's other refs ride its label read."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    _with_withheld_provenance(snapshots, frame_ref)
    graph = FakeGraphReader(
        labels={
            "MalariaGrantDisbursements": "Malaria Grant Disbursements",
            "YouthRate": "Youth rate",
        },
        arcs={
            **_WHO_PROVENANCE_ARCS,
            "src_oecd_dac": {
                "typeOf": ("Provenance",),
                "name": ("OECD_DAC",),
                "isPartOf": ("dc/d/OECD_DAC",),
            },
            "dc/d/OECD_DAC": {"typeOf": ("Dataset",), "name": ("OECD DAC",)},
        },
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)
    timings = PhaseTimings()

    with collecting(timings):
        resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels["src_oecd_dac"] == "OECD DAC"
    assert resolved.labels["dcid:dc/base/WHO_GHO"] == "WHO Global Health Observatory"
    assert resolved.labels["dcid:YouthRate"] == "Youth rate"
    assert [
        (set(dcids), properties) for dcids, properties, _ in graph.node_arc_targets_many_requests
    ] == [({"src_oecd_dac", "dc/base/WHO_GHO"}, PROVENANCE_NAME_PROPERTIES)]
    (label_read,) = graph.node_arcs_many_calls
    assert "YouthRate" in label_read
    assert not {"src_oecd_dac", "dc/base/WHO_GHO", "dc/d/WHO_GHO"} & set(label_read)
    assert "provenance_names" in timings.snapshot()


def test_load_names_a_listed_row_provenance_from_the_catalogue_and_leaves_the_graph_read(
    bind_catalogue,
):
    """The catalogue names a provenance it lists, so the row's provenance ref takes that name
    and is left out of the graph batch, whose `name` for it is the import's."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    row = provenance_row("src_oecd_dac", BASE)
    bind_catalogue(
        FakeCatalogue(build_id="build-1", provenances={row.id: replace(row, name="OECD DAC")})
    )
    graph = FakeGraphReader(
        labels={
            "MalariaGrantDisbursements": "Malaria Grant Disbursements",
            "src_oecd_dac": "OECD_DAC",
        }
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels["src_oecd_dac"] == "OECD DAC"
    assert "src_oecd_dac" not in graph.node_arcs_many_calls[0]
    assert graph.node_arc_targets_many_requests == []


def test_load_keeps_the_catalogue_name_of_a_withheld_provenance_when_the_graph_read_fails(
    bind_catalogue,
):
    """The catalogue names a provenance it lists with no graph read, so a failed read of the
    unlisted ones leaves that name, and the load is not cached as resolved."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    version = snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)]
    warning = {
        "code": "withheld_by_registry",
        "severity": "warn",
        "message": "Withheld.",
        "withheld_provenances": {
            "count": 2,
            "refs": ["dcid:dc/base/WorldDevelopmentIndicators", "dcid:dc/base/WHO_GHO"],
        },
    }
    snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)] = replace(
        version, facts=replace(version.facts, warnings=[warning])
    )
    row = provenance_row("dc/base/WorldDevelopmentIndicators", BASE)
    bind_catalogue(
        FakeCatalogue(
            build_id="build-1",
            provenances={row.id: replace(row, name="World Development Indicators")},
        )
    )
    graph = FakeGraphReader(arcs=_WHO_PROVENANCE_ARCS, raise_for=frozenset({"dc/base/WHO_GHO"}))
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels["dcid:dc/base/WorldDevelopmentIndicators"] == (
        "World Development Indicators"
    )
    assert "dcid:dc/base/WHO_GHO" not in resolved.labels


_WDI_GDP = "worldBank/NY_GDP_MKTP_CD"


def _world_bank_fixture(
    variable: str = _WDI_GDP,
) -> tuple[_FakeSnapshotReader, _FakeArtifactStore, FrameRef]:
    """`happy_path_fixture` over a frame whose rows hold one `variable`, a World Development
    Indicators one by default."""
    snapshots, artifacts, frame_ref, _digest = happy_path_fixture()
    rows = [{**row, "stat_var": f"dcid:{variable}"} for row in malaria_ethiopia_rows()]
    digest = artifacts.seed(
        tier=Tier.working,
        data=json.dumps(build_frame_doc(role_keys=("recipient",), rows=rows)).encode("utf-8"),
    )
    snapshots.locations[(frame_ref.spec_id, frame_ref.content_version)] = [
        _location(digest=digest, tier=Tier.working.value)
    ]
    return snapshots, artifacts, frame_ref


def _world_bank_record(frame_ref: FrameRef, *, variable: str | None) -> RecordReader:
    """A reader answering a dataset version's record whose definition resolved to
    `variable`, or to several variables when it is `None`."""
    record = _input_record(
        (frame_ref.spec_id, frame_ref.content_version), variable=_WDI_GDP, recipient="country/ETH"
    )
    assert record.variables is not None
    return RecordReader(
        record.model_copy(
            update={"variables": record.variables.model_copy(update={"variable": variable})}
        )
    )


def test_load_labels_a_un_variable_from_the_tables_beside_an_unlisted_provenance(
    bind_catalogue,
):
    """The origin client answers a UN variable's label from the catalogue's UN tables with no
    request, so a frame naming a provenance the catalogue does not list reads only that
    provenance's name and its other refs' labels."""
    snapshots, artifacts, frame_ref = _world_bank_fixture(origin_graph.UN_MORTALITY)
    graph = origin_graph.Graph(
        labels={
            origin_graph.UN_MORTALITY: "Under-five mortality (live)",
            "country/ETH": "Ethiopia",
            "src_oecd_dac": "OECD DAC",
        }
    )
    bind_catalogue(origin_graph.origin_catalogue())
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=origin_graph.origin_graph_client(graph)
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels[f"dcid:{origin_graph.UN_MORTALITY}"] == "Under-five mortality"
    assert resolved.labels["src_oecd_dac"] == "OECD DAC"
    assert graph.on(origin_graph.UN_HOST) == []
    assert origin_graph.UN_MORTALITY not in graph.dcids_sent(origin_graph.OURS_HOST)


def test_load_reads_the_description_of_the_versions_one_world_bank_variable():
    """The description of the World Development Indicators variable a version resolved to
    defines its measure, so the load reads that one variable's description, by bare dcid."""
    snapshots, artifacts, frame_ref = _world_bank_fixture()
    graph = FakeGraphReader(
        arcs={_WDI_GDP: {"name": ("GDP (current US$)",), "description": ("GDP is output.",)}}
    )
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=_world_bank_record(frame_ref, variable=_WDI_GDP),
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.descriptions == {_WDI_GDP: "GDP is output."}
    assert [(dcids, properties) for dcids, properties, _ in graph.node_arcs_many_requests][-1] == (
        (_WDI_GDP,),
        ("description",),
    )


@pytest.mark.parametrize(
    "variable",
    [
        pytest.param(None, id="version-of-several-variables"),
        pytest.param("Amount_Oda", id="version-of-another-variable"),
    ],
)
def test_load_reads_no_description_unless_the_version_resolved_to_one_world_bank_variable(
    variable: str | None,
):
    """A frame holding a World Development Indicators variable reads no description when its
    version's measure is not that one variable."""
    snapshots, artifacts, frame_ref = _world_bank_fixture()
    graph = FakeGraphReader(arcs={_WDI_GDP: {"name": ("GDP",), "description": ("GDP.",)}})
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=_world_bank_record(frame_ref, variable=variable),
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.descriptions == {}
    # The frame's provenance is one the catalogue does not list, so a name read beside the
    # label read names it. A version of another variable names it in its description, which
    # the frame's rows do not hold, so a description label read of it runs beside them.
    assert sorted(
        (dcids, properties) for dcids, properties, _ in graph.node_arcs_many_requests
    ) == sorted(
        [
            ((_WDI_GDP, "country/ETH"), ("name",)),
            *([((variable,), ("name",))] if variable else []),
        ]
    )
    assert [properties for _, properties, _ in graph.node_arc_targets_many_requests] == [
        PROVENANCE_NAME_PROPERTIES
    ]


def test_a_failed_description_read_is_logged_not_cached_and_read_again(caplog):
    """Only the description read fails. The labels resolve, the failure is logged with the
    variable, and the next load reads the frame and its description again."""
    snapshots, artifacts, frame_ref = _world_bank_fixture()
    graph = FakeGraphReader(
        arcs={_WDI_GDP: {"name": ("GDP",), "description": ("GDP is output.",)}},
        raise_for_properties=("description",),
    )
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=_world_bank_record(frame_ref, variable=_WDI_GDP),
    )

    with caplog.at_level(logging.WARNING, logger="dfo_apis.presentation.frames"):
        first = store.load(frame_ref=frame_ref)
    graph.raise_for_properties = None
    second = store.load(frame_ref=frame_ref)

    [logged] = [r for r in caplog.records if r.name.startswith("dfo_apis.presentation.frames.")]
    assert _WDI_GDP in logged.getMessage()
    assert first.labels[f"dcid:{_WDI_GDP}"] == "GDP"
    assert first.descriptions == {}
    assert second is not first
    assert second.descriptions == {_WDI_GDP: "GDP is output."}


@pytest.mark.parametrize(
    ("change", "reread"),
    [
        pytest.param("none", False, id="same-stamps-within-a-day"),
        pytest.param("catalogue", True, id="catalogue-build-changed"),
        pytest.param("generation", True, id="graph-generation-changed"),
        pytest.param("release", True, id="release-changed-under-the-origin-flag"),
        pytest.param("age", True, id="a-day-old"),
    ],
)
def test_a_cached_frame_rereads_its_words_once_its_stamps_change_or_age(
    bind_catalogue, request, change, reread
):
    """A cached frame serves its labels, citation and source documents while the graph
    generation and catalogue build they were read under hold and they are younger than that
    generation's cache lifetime. A new build, a new generation, a new release or a day's age
    re-reads them from the cached bytes, so a card composed after a source's refresh dates
    change shows the new dates, under the stamps of the read they came from."""
    first_release, second_release = release_at_revision("rev-1"), release_at_revision("rev-2")
    stack = ExitStack()
    request.addfinalizer(stack.close)
    stack.enter_context(bound_release(first_release))
    snapshots, artifacts, frame_ref, digest = _full_spec_fixture()
    generation = FakeGeneration(token="gen-1")
    graph = documenting_graph()
    graph._generation = generation
    clock = Clock()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=RecordReader(_record_stub()),
        now=clock,
    )
    bind_catalogue(FakeCatalogue(build_id="build-1"))
    first = store.load(frame_ref=frame_ref)
    graph._arcs["src_oecd_dac"] |= {
        "lastDataRefreshDate": ("2026-11-02",),
        "nextDataRefreshDate": ("2027-03",),
    }
    if change == "catalogue":
        bind_catalogue(FakeCatalogue(build_id="build-2"))
    elif change == "generation":
        generation.advance("gen-2")
    elif change == "release":
        stack.enter_context(bound_release(second_release))
    elif change == "age":
        clock.now += timedelta(days=1)
    calls = graph.calls

    second = store.load(frame_ref=frame_ref)

    dates = second.source_documents["src_oecd_dac"]
    assert first.source_documents["src_oecd_dac"].next_release == "2026-12"
    assert (dates.last_downloaded, dates.next_release) == (
        ("2026-11-02", "2027-03") if reread else ("2026-10-08", "2026-12")
    )
    assert (second is first) is not reread
    assert (graph.calls > calls) is reread
    assert (second.graph_generation, second.catalogue_build) == {
        "none": ("gen-1", f"build-1@{first_release.release_id}"),
        "catalogue": ("gen-1", f"build-2@{first_release.release_id}"),
        "generation": ("gen-2", f"build-1@{first_release.release_id}"),
        "release": ("gen-1", f"build-1@{second_release.release_id}"),
        "age": ("gen-1", f"build-1@{first_release.release_id}"),
    }[change]
    assert artifacts.calls.count(("get", Tier.working, digest)) == 1


@pytest.mark.parametrize("failing", ["label-read", "documentation-read"])
def test_a_failed_refresh_of_stale_words_keeps_the_cached_words_until_a_later_retry(
    monkeypatch: pytest.MonkeyPatch, failing: str
):
    """After a generation change, a refresh whose label or documentation read fails serves the
    cached labels, source dates and stamps, and caches no fallback. A load within the retry
    wait reads nothing; the first load past it, once the reads recover, takes the new words."""
    snapshots, artifacts, frame_ref, digest = _full_spec_fixture()
    generation = FakeGeneration(token="gen-1")
    graph = documenting_graph()
    graph._generation = generation
    graph._labels["country/ETH"] = "Ethiopia"
    clock = Clock()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=RecordReader(_record_stub()),
        now=clock,
    )
    first = store.load(frame_ref=frame_ref)
    graph._labels["country/ETH"] = "Federal Democratic Republic of Ethiopia"
    graph._arcs["src_oecd_dac"] |= {"nextDataRefreshDate": ("2027-03",)}
    generation.advance("gen-2")
    if failing == "label-read":
        graph.raise_for = frozenset({"country/ETH"})
    else:

        def read(*_args, **_kwargs):
            raise GraphReadError("transport")

        monkeypatch.setattr(provenance_doc, "read_provenance_doc", read)

    failed = store.load(frame_ref=frame_ref)
    graph.raise_for = frozenset()
    monkeypatch.undo()
    calls = graph.calls
    within = store.load(frame_ref=frame_ref)
    calls_within = graph.calls - calls
    clock.pass_recheck()
    recovered = store.load(frame_ref=frame_ref)

    assert failed is first
    assert failed.labels["country/ETH"] == "Ethiopia"
    assert failed.source_documents["src_oecd_dac"].next_release == "2026-12"
    assert failed.graph_generation == "gen-1"
    assert within is first
    assert calls_within == 0
    assert recovered.labels["country/ETH"] == "Federal Democratic Republic of Ethiopia"
    assert recovered.source_documents["src_oecd_dac"].next_release == "2027-03"
    assert recovered.graph_generation == "gen-2"
    assert artifacts.calls.count(("get", Tier.working, digest)) == 1


def test_a_failed_refresh_keeps_its_retry_wait_through_a_citation_retry(
    monkeypatch: pytest.MonkeyPatch,
):
    """A frame whose documentation read failed retries its citation on each load. After a
    generation change during a graph outage, the failed label refresh is not run again by the
    loads that retry only the citation before the retry wait passes."""
    snapshots, artifacts, frame_ref, _ = _full_spec_fixture()
    generation = FakeGeneration(token="gen-1")
    graph = documenting_graph()
    graph._generation = generation
    graph._labels["country/ETH"] = "Ethiopia"
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=RecordReader(_record_stub()),
        now=Clock(),
    )

    def read(*_args, **_kwargs):
        raise GraphReadError("transport")

    monkeypatch.setattr(provenance_doc, "read_provenance_doc", read)
    first = store.load(frame_ref=frame_ref)
    generation.advance("gen-2")
    graph.raise_for = frozenset({"country/ETH"})

    def label_reads() -> int:
        return sum(properties == ("name",) for _, properties, _ in graph.node_arcs_many_requests)

    before = label_reads()
    loads = [store.load(frame_ref=frame_ref) for _ in range(4)]

    assert label_reads() - before == 1
    assert all(load.labels["country/ETH"] == "Ethiopia" for load in loads)
    assert first.graph_generation == "gen-1"


def _stale_words_store(
    *, failing: bool
) -> tuple[LiveFrameStore, FrameRef, FakeGraphReader, ResolvedFrame]:
    """A store holding a frame loaded under generation `gen-1`, whose words the generation's
    move to `gen-2` leaves stale, and whose label read fails from then on when `failing`."""
    snapshots, artifacts, frame_ref, _ = _full_spec_fixture()
    generation = FakeGeneration(token="gen-1")
    graph = documenting_graph()
    graph._generation = generation
    graph._labels["country/ETH"] = "Ethiopia"
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=RecordReader(_record_stub()),
        now=Clock(),
    )
    first = store.load(frame_ref=frame_ref)
    generation.advance("gen-2")
    if failing:
        graph.raise_for = frozenset({"country/ETH"})
    return store, frame_ref, graph, first


_READER: ContextVar[str] = ContextVar("frame_store_test_reader", default="unattributed")


def _gate_graph_reads(
    graph: FakeGraphReader,
) -> tuple[threading.Event, threading.Event, list[str]]:
    """Hold every graph read of `graph` until the returned release event is set. The entered
    event is set once a read is held, and the list names each read's `_READER` value as the
    read starts, so a test tells a waiting load's reads from the refresh's, whichever thread
    of the load runs them."""
    entered, release = threading.Event(), threading.Event()
    readers: list[str] = []

    def gate(read):
        def gated(*args, **kwargs):
            readers.append(_READER.get())
            entered.set()
            release.wait(5)
            return read(*args, **kwargs)

        return gated

    graph.node_arcs_many = gate(graph.node_arcs_many)
    graph.node_arc_targets_many = gate(graph.node_arc_targets_many)
    return entered, release, readers


@pytest.mark.parametrize("failing", [False, True], ids=["refresh-succeeds", "refresh-fails"])
def test_concurrent_loads_of_a_stale_frame_refresh_it_once(failing: bool):
    """Four loads that find a frame's words stale at once refresh it once: the first refreshes
    while the others wait, then serve what it cached, so they read the graph as often as one
    load does. A refresh that fails leaves every load the cached words and their stamps, and
    a refresh that succeeds leaves the cache its words, never the words it replaced. The test
    waits a fifth of a second for the waiting loads to reach the refresh."""
    single, frame_ref, graph, _ = _stale_words_store(failing=failing)
    calls = graph.calls
    single.load(frame_ref=frame_ref)
    one_refresh = graph.calls - calls

    store, frame_ref, graph, first = _stale_words_store(failing=failing)
    entered, release, _ = _gate_graph_reads(graph)
    calls = graph.calls
    with ThreadPoolExecutor(max_workers=4) as pool:
        loads = [pool.submit(copy_context().run, store.load, frame_ref=frame_ref) for _ in range(4)]
        assert entered.wait(5)
        time.sleep(0.2)
        release.set()
        served = [load.result(timeout=5) for load in loads]
    after = store.load(frame_ref=frame_ref)

    assert graph.calls - calls == one_refresh
    assert all(frame is served[0] for frame in served)
    assert after is served[0]
    assert (served[0] is first) is failing
    assert after.graph_generation == ("gen-1" if failing else "gen-2")


def test_a_load_waiting_on_a_refresh_past_its_deadline_serves_the_cached_words():
    """A load that waits on another load's refresh of the same frame until its door deadline
    passes serves the cached words, reading nothing."""
    store, frame_ref, graph, first = _stale_words_store(failing=False)
    entered, release, readers = _gate_graph_reads(graph)
    refresh_context = copy_context()
    refresh_context.run(_READER.set, "refresh")
    with ThreadPoolExecutor(max_workers=1) as pool:
        refresh = pool.submit(refresh_context.run, store.load, frame_ref=frame_ref)
        assert entered.wait(5)
        token = _READER.set("waiter")
        try:
            with frame_reads_bounded_by(timeout_seconds=0.2):
                waited = store.load(frame_ref=frame_ref)
        finally:
            _READER.reset(token)
        release.set()
        refreshed = refresh.result(timeout=5)

    assert waited is first
    assert set(readers) == {"refresh"}
    assert refreshed.graph_generation == "gen-2"
    assert store.load(frame_ref=frame_ref) is refreshed


def test_a_load_caches_its_frame_only_over_the_entry_it_read():
    """A first load whose frame bytes arrive after another load cached the frame, and a refresh
    re-read its words, leaves the cache the refreshed entry."""
    snapshots, artifacts, frame_ref, _ = _full_spec_fixture()
    generation = FakeGeneration(token="gen-1")
    graph = documenting_graph()
    graph._generation = generation
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=RecordReader(_record_stub()),
        now=Clock(),
    )
    entered, release = threading.Event(), threading.Event()
    get = artifacts.get

    def gated(**kwargs):
        if not entered.is_set():
            entered.set()
            release.wait(5)
        return get(**kwargs)

    artifacts.get = gated
    with ThreadPoolExecutor(max_workers=1) as pool:
        late = pool.submit(copy_context().run, store.load, frame_ref=frame_ref)
        assert entered.wait(5)
        store.load(frame_ref=frame_ref)
        generation.advance("gen-2")
        refreshed = store.load(frame_ref=frame_ref)
        release.set()
        late_frame = late.result(timeout=5)

    assert late_frame is not refreshed
    assert store.load(frame_ref=frame_ref) is refreshed


def test_load_dates_the_frame_by_its_canonical_artifact_s_first_storage_in_utc():
    """Convert the canonical artifact creation time to a UTC date."""
    frame_ref = malaria_ethiopia_frame_ref()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=_frame_bytes())
    created_at = datetime(2026, 3, 4, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value, created_at=created_at)
            ]
        },
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=None)

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.retrieved_on == date(2026, 3, 5)


def test_load_resolves_a_frame_whose_unit_column_carries_a_converted_unit():
    """A converted unit dictionary survives frame loading and structural-view construction.

    `compute_structural_view` once raised `TypeError: unhashable type: 'dict'` on such a frame.
    """
    frame_ref = malaria_ethiopia_frame_ref()
    data = _frame_bytes_with_converted_unit()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    resolved = store.load(frame_ref=frame_ref)

    unit = next(d for d in resolved.structural_view.dimensions if d.name == "unit")
    assert unit.values == ("USD/constant/2015",)
    assert unit.plural is False
    assert resolved.structural_view.series_count == 1


def test_load_cache_hit_skips_the_byte_fetch_but_still_rechecks_state():
    """A cache hit skips immutable bytes but rechecks revocation and tier state."""
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    first = store.load(frame_ref=frame_ref)
    assert snapshots.calls  # something ran on the first, real resolution
    assert artifacts.calls
    snapshot_calls_after_first = len(snapshots.calls)
    artifact_calls_after_first = len(artifacts.calls)

    second = store.load(frame_ref=frame_ref)

    assert second is first
    assert len(snapshots.calls) == 2 * snapshot_calls_after_first
    assert len(artifacts.calls) == artifact_calls_after_first


def test_load_states_the_rendering_the_versions_linked_files_record_at_each_load():
    """A cut file alone makes the version that rendering. A plain file linked later makes it
    ambiguous, and the next load says so though the frame is cached."""
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    key = (frame_ref.spec_id, frame_ref.content_version)
    (stored_frame,) = snapshots.locations[key]
    snapshots.locations[key] = [replace(stored_frame, rendering={"format": "frame1"})]
    csv = {"format": "csv", "bundle": False}
    snapshots.locations[key].append(
        _location(
            digest=digest,
            tier=Tier.working.value,
            media_type="text/csv",
            rendering_key="cut",
            rendering={**csv, "without_party_totals": True},
        )
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    cut = store.load(frame_ref=frame_ref).rendering
    snapshots.locations[key].append(
        _location(
            digest=digest,
            tier=Tier.working.value,
            media_type="text/csv",
            rendering_key="plain",
            rendering=csv,
        )
    )
    ambiguous = store.load(frame_ref=frame_ref).rendering

    minting = {"groupby": None, "without_party_totals": True}
    assert cut == {
        "base_content_version": frame_ref.content_version,
        "minting": minting,
        "ambiguous": False,
        "collapsed": False,
        "mintings": [minting],
        "plain": False,
    }
    assert ambiguous == {**cut, "ambiguous": True, "plain": True}


def test_load_cache_hit_refuses_once_the_frame_is_revoked_after_the_first_load():
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    first = store.load(frame_ref=frame_ref)
    assert first is not None

    snapshots.revocations[(frame_ref.spec_id, frame_ref.content_version)] = Revocation(
        reason="takedown", revoked_at=_NOW
    )

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)
    assert excinfo.value.reason == "revoked"


def test_load_with_no_graph_returns_no_labels():
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=None)

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels == {}
    assert (resolved.graph_generation, resolved.catalogue_build) == (None, None)


type _LabelFailure = tuple[LiveFrameStore, FrameRef, Callable[[], None], dict[str, str]]


def _graph_label_failure() -> _LabelFailure:
    """A store whose graph label batch fails until `recover` runs."""
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    graph = FakeGraphReader(
        labels={"country/ETH": "Ethiopia"},
        raise_for=frozenset({"MalariaGrantDisbursements"}),
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    def recover() -> None:
        graph.raise_for = frozenset()

    return store, frame_ref, recover, {"country/ETH": "Ethiopia"}


_WHO_PROVENANCE_ARCS = {
    "dc/base/WHO_GHO": {
        "typeOf": ("Provenance",),
        "name": ("WHO_GHO",),
        "isPartOf": ("dc/d/WHO_GHO",),
    },
    "dc/d/WHO_GHO": {"typeOf": ("Dataset",), "name": ("WHO Global Health Observatory",)},
}


def _with_withheld_provenance(snapshots: _FakeSnapshotReader, frame_ref: FrameRef) -> None:
    """Give the fixture version a `withheld_by_registry` warning over `dc/base/WHO_GHO`."""
    version = snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)]
    warning = {
        "code": "withheld_by_registry",
        "severity": "warn",
        "message": "Withheld.",
        "withheld_members": {"count": 1, "refs": ["dcid:YouthRate"]},
        "withheld_provenances": {"count": 1, "refs": ["dcid:dc/base/WHO_GHO"]},
    }
    snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)] = replace(
        version, facts=replace(version.facts, warnings=[warning])
    )


def _provenance_name_failure() -> _LabelFailure:
    """A store whose read of a withheld provenance's citation fails until `recover` runs."""
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    _with_withheld_provenance(snapshots, frame_ref)
    graph = FakeGraphReader(arcs=_WHO_PROVENANCE_ARCS, raise_for=frozenset({"dc/base/WHO_GHO"}))
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    def recover() -> None:
        graph.raise_for = frozenset()

    return store, frame_ref, recover, {"dcid:dc/base/WHO_GHO": "WHO Global Health Observatory"}


def _family_label_failure() -> _LabelFailure:
    """A store whose spec registry is unavailable until `recover` runs."""
    family_spec_id = "spec_" + "c" * 32
    frame_ref = _family_ref_frame_ref()
    data = json.dumps(
        build_frame_doc(role_keys=(), rows=_family_ref_rows(family_spec_id=family_spec_id))
    ).encode()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    spec_reader = FakeSpecReader(
        definitions={
            family_spec_id: _stored_definition(
                spec_id=family_spec_id,
                slots=[
                    {
                        "property": "crsPurpose",
                        "binding": {"state": "value", "ref": "CRSPurposeCode11220"},
                    }
                ],
            )
        },
        unavailable=True,
    )
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        spec_reader=spec_reader,
        code_index=_code_index([_EDUCATION_ROW]),
    )

    def recover() -> None:
        spec_reader.unavailable = False

    return store, frame_ref, recover, {f"dcid:{family_spec_id}": "Education"}


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(_graph_label_failure, id="graph-label-batch"),
        pytest.param(_provenance_name_failure, id="withheld-provenance-citation"),
        pytest.param(_family_label_failure, id="spec-registry-unavailable"),
    ],
)
def test_load_tolerates_a_label_batch_failure_and_reads_labels_again_next_load(
    failure: Callable[[], _LabelFailure],
):
    """A failed label read omits those labels while the frame still loads, and is not cached
    in place of them."""
    store, frame_ref, recover, labels = failure()

    first = store.load(frame_ref=frame_ref)
    recover()
    second = store.load(frame_ref=frame_ref)

    assert first.labels == {}
    assert second.labels == labels


def test_load_caps_the_distinct_refs_it_batches_for_labels(monkeypatch):
    """Label lookup sends only the first capped distinct refs in row order."""
    monkeypatch.setattr(refs, "LABEL_RESOLUTION_CAP", 1)
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    graph = FakeGraphReader(
        labels={
            "MalariaGrantDisbursements": "Malaria Grant Disbursements",
            "country/ETH": "Ethiopia",
            "src_oecd_dac": "OECD DAC",
        }
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    resolved = store.load(frame_ref=frame_ref)

    assert len(resolved.labels) == 1
    assert len(graph.node_arcs_many_calls[0]) == 1


def test_load_labels_unit_refs_under_their_own_cap_after_the_dimension_refs(monkeypatch):
    """Unit dcid refs join the label batch after the capped dimension refs, so they cannot
    crowd those out. A structured unit is skipped, and units past their cap stay raw."""
    monkeypatch.setattr(refs, "LABEL_RESOLUTION_CAP", 1)
    monkeypatch.setattr(refs, "UNIT_LABEL_CAP", 1)
    frame_ref = malaria_ethiopia_frame_ref()
    units = {
        "2015": {"currency": "USD", "prices": "constant", "base_year": 2015},
        "2016": "CurrencyUSD",
        "2017": "USDollar",
    }
    doc = {
        "frame_version": "frame1",
        "columns": list(derive_columns(["recipient"])),
        "rows": [
            [
                "dcid:MalariaGrantDisbursements",
                "country/ETH",
                period,
                1.0,
                unit,
                None,
                "src_oecd_dac",
                None,
            ]
            for period, unit in units.items()
        ],
    }
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=json.dumps(doc).encode("utf-8"))
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    graph = FakeGraphReader(
        labels={
            "MalariaGrantDisbursements": "Malaria Grant Disbursements",
            "country/ETH": "Ethiopia",
            "CurrencyUSD": "US Dollar",
            "USDollar": "US Dollar (legacy)",
        }
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    resolved = store.load(frame_ref=frame_ref)

    assert graph.node_arcs_many_calls == [("MalariaGrantDisbursements", "CurrencyUSD")]
    assert resolved.labels == {
        "dcid:MalariaGrantDisbursements": "Malaria Grant Disbursements",
        "CurrencyUSD": "US Dollar",
    }


@pytest.mark.parametrize(
    ("caps", "graph_refs", "expected_labels"),
    [
        pytest.param(
            {},
            (
                "Count_Person",
                "MalariaGrantDisbursements",
                "country/ETH",
                "USDollar",
                "CurrencyEUR",
            ),
            {
                "dcid:MalariaGrantDisbursements": "Malaria Grant Disbursements",
                "dcid:Count_Person": "Total population",
                "dcid:spec_" + "c" * 32: "Education",
                "USDollar": "US Dollar",
            },
            id="every-side-labelled",
        ),
        pytest.param(
            {"LABEL_RESOLUTION_CAP": 3, "UNIT_LABEL_CAP": 1},
            ("Count_Person", "MalariaGrantDisbursements", "USDollar"),
            {
                "dcid:Count_Person": "Total population",
                "dcid:spec_" + "c" * 32: "Education",
                "dcid:MalariaGrantDisbursements": "Malaria Grant Disbursements",
                "USDollar": "US Dollar",
            },
            id="stat-var-sides-precede-column-refs-under-the-cap",
        ),
        pytest.param(
            {"LABEL_RESOLUTION_CAP": 1, "UNIT_LABEL_CAP": 1},
            ("Count_Person", "USDollar"),
            {"dcid:Count_Person": "Total population", "USDollar": "US Dollar"},
            id="sides-past-each-cap-stay-raw",
        ),
    ],
)
def test_load_labels_each_side_of_a_composed_unit(monkeypatch, caps, graph_refs, expected_labels):
    """A StatVar side joins the stat_var refs ahead of the columns' refs, so a family ref
    takes its stored definition and column refs cannot crowd a side out. A string side joins
    the unit refs. A side the graph does not name stays unlabelled."""
    for name, cap in caps.items():
        monkeypatch.setattr(refs, name, cap)
    family_spec_id = "spec_" + "c" * 32
    frame_ref = malaria_ethiopia_frame_ref()
    units = {
        "2015": {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
        "2016": {
            "numerator": "CurrencyEUR",
            "denominator": {"stat_var": f"dcid:{family_spec_id}"},
        },
    }
    doc = {
        "frame_version": "frame1",
        "columns": list(derive_columns(["recipient"])),
        "rows": [
            [
                "dcid:MalariaGrantDisbursements",
                "country/ETH",
                period,
                1.0,
                unit,
                None,
                "src_oecd_dac",
                None,
            ]
            for period, unit in units.items()
        ],
    }
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=json.dumps(doc).encode("utf-8"))
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    graph = FakeGraphReader(
        labels={
            "MalariaGrantDisbursements": "Malaria Grant Disbursements",
            "Count_Person": "Total population",
            "USDollar": "US Dollar",
        }
    )
    spec_reader = FakeSpecReader(
        definitions={
            family_spec_id: _stored_definition(
                spec_id=family_spec_id,
                slots=[
                    {
                        "property": "crsPurpose",
                        "binding": {"state": "value", "ref": "CRSPurposeCode11220"},
                    }
                ],
            )
        }
    )
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        spec_reader=spec_reader,
        code_index=_code_index([_EDUCATION_ROW]),
    )

    resolved = store.load(frame_ref=frame_ref)

    assert graph.node_arcs_many_calls == [graph_refs]
    assert resolved.labels == expected_labels


_FAMILY_ON_A_SIDE = "spec_" + "c" * 32
SUM_ENTRY = ComposedVariable(
    variable="ops_sum", relation="sum", first=[_FAMILY_ON_A_SIDE], second=["Count_Person"]
)
QUOTIENT_ENTRY = ComposedVariable(
    variable="ops_quotient", relation="quotient", first=["ops_sum"], second=["Count_Person"]
)
_SUM_LABEL = "Education plus Total population"
QUOTIENT_LABEL = f"{_SUM_LABEL} per Total population"


def _computed_record(
    frame_ref: FrameRef,
    *,
    composed: list[ComposedVariable] | None = None,
    steps: list[dict[str, object]] | None = None,
) -> DescriptionRecord:
    """A computed version's record holding `composed` and `steps`."""
    return DescriptionRecord(
        id=frame_ref.spec_id,
        content_version=frame_ref.content_version,
        schema_version=1,
        basis="publish",
        index_stamp=None,
        variables=None,
        computed=ComputedFacts(
            inputs=[InputVersion(id=None, content_version="cv_" + "d" * 32)], composed=composed
        ),
        series=SeriesFacts(
            series=1,
            rows=1,
            periods=1,
            span=None,
            grain="year",
            latest_period="2015",
            series_reaching_latest=1,
            entities_by_role=None,
            by_source_unit=None,
            status=StatusCounts(estimated=None, provisional=None),
        ),
        steps=None if steps is None else [Step.model_validate(step) for step in steps],
        caveats=[],
        evidence=Evidence(
            prepared=date(2026, 9, 28),
            title=None,
            sources=[],
            source_release=None,
            labels=[],
            membership=None,
            builds=Builds(
                origin_catalogue=None, code_index=None, coverage=None, method_status=None
            ),
        ),
        late_fields=[],
    )


class RecordReader:
    """Returns one record for every version, and `inputs` for a batched read, which it notes
    in `batches` and fails with `DatasetsStoreUnavailable` while `failing_batches` is above 0."""

    def __init__(self, record: DescriptionRecord | None) -> None:
        self.record = record
        self.inputs: dict[tuple[str, str], DescriptionRecord] = {}
        self.batches: list[list[tuple[str, str]]] = []
        self.failing_batches = 0

    def read_description(self, *, id: str, content_version: str) -> DescriptionRecord | None:
        return self.record

    def read_descriptions(
        self, *, versions: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], DescriptionRecord]:
        self.batches.append(list(versions))
        if self.failing_batches:
            self.failing_batches -= 1
            raise DatasetsStoreUnavailable("reading descriptions failed", sqlstate="08006")
        return {version: self.inputs[version] for version in versions if version in self.inputs}


_COMPUTED_COLUMNS = ["stat_var", "recipient", "time_period", "value", "unit", "provenance"]

# The columns every frame holds, beside its role columns.
_FRAME_COLUMNS = frozenset(derive_columns(()))


def computed_frame_store(
    *,
    rows: list[list[object]],
    columns: list[str] = _COMPUTED_COLUMNS,
    composed: list[ComposedVariable] | None = None,
    steps: list[dict[str, object]] | None = None,
    raise_for: frozenset[str] = frozenset(),
    graph_labels: Mapping[str, str] | None = None,
    generation: FakeGeneration | None = None,
    clock: Clock | None = None,
    stored_composed: list[object] | None = None,
    continuations: list[dict[str, object]] | None = None,
    recipe_reader: _FakeRecipeReader | None = None,
) -> tuple[LiveFrameStore, FrameRef, FakeGraphReader, RecordReader]:
    """A store over one computed frame of `rows` under `columns`, whose version's record holds
    `composed` and `steps` and whose stored lineage holds `stored_composed` and
    `continuations`, over a graph that also names `graph_labels` and stamps `generation`'s
    token, on `clock`."""
    frame_ref = FrameRef(spec_id="ops_" + "a" * 32, content_version="ocv_" + "b" * 32)
    # The stored document holds the derived column order, each column `columns` leaves out null.
    derived = derive_columns([column for column in columns if column not in _FRAME_COLUMNS])
    doc = {
        "frame_version": "frame1",
        "columns": list(derived),
        "rows": [
            [dict(zip(columns, row, strict=True)).get(column) for column in derived] for row in rows
        ],
    }
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=json.dumps(doc).encode("utf-8"))
    version = dataclasses.replace(
        _version(frame_ref),
        facts=FrameLineage(
            input_content_versions=["cv_" + "d" * 32],
            composed_stat_vars=cast("list[Mapping[str, object]] | None", stored_composed),
            continuations=continuations,
        ),
    )
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): version},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    graph = FakeGraphReader(
        labels={
            "Count_Person": "Total population",
            "country/ETH": "Ethiopia",
            **(graph_labels or {}),
        },
        raise_for=raise_for,
        generation=generation,
    )
    spec_reader = FakeSpecReader(
        definitions={
            spec_id: _stored_definition(
                spec_id=spec_id,
                slots=[
                    {
                        "property": "crsPurpose",
                        "binding": {"state": "value", "ref": "CRSPurposeCode11220"},
                    }
                ],
            )
            for spec_id in (_FAMILY_ON_A_SIDE, _AID_VERSION[0], _INCOME_VERSION[0])
        }
    )
    reader = RecordReader(_computed_record(frame_ref, composed=composed, steps=steps))
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        spec_reader=spec_reader,
        code_index=_code_index([_EDUCATION_ROW]),
        description_reader=reader,
        now=clock if clock is not None else Clock(),
        recipe_reader=recipe_reader,
    )
    return store, frame_ref, graph, reader


COMPOSED_ROWS: list[list[object]] = [
    [
        "dcid:ops_quotient",
        "country/ETH",
        "2015",
        1.0,
        {"numerator": "USDollar", "denominator": {"stat_var": "dcid:ops_sum"}},
        "src_oecd_dac",
    ]
]


def _version_input(label: str, digit: str) -> dict[str, object]:
    return {"id": "spec_" + digit * 32, "content_version": "cv_" + digit * 32, "label": label}


_RETRIEVE_AID = {
    "id": "s1",
    "op": "retrieve",
    "input": _version_input("Gross ODA disbursements", "1"),
}
_RETRIEVE_INCOME = {
    "id": "s2",
    "op": "retrieve",
    "input": _version_input("Gross national income", "2"),
}
_RETRIEVE_POPULATION = {"id": "s4", "op": "retrieve", "input": _version_input("Population", "4")}


_AID_VERSION = ("spec_" + "1" * 32, "cv_" + "1" * 32)
_INCOME_VERSION = ("spec_" + "2" * 32, "cv_" + "2" * 32)


def _input_record(
    version: tuple[str, str],
    *,
    variable: str | None,
    recipient: str,
    family: FlowFamily | None = None,
) -> DescriptionRecord:
    """A dataset version's record whose title names `variable` and the fixed `recipient`."""
    return DescriptionRecord(
        id=version[0],
        content_version=version[1],
        schema_version=1,
        basis="mint",
        index_stamp=None,
        variables=VariableFacts(
            shape=[],
            variable=variable,
            fixed=[FixedValue(property="financingRecipient", value=recipient)],
            dimensions=None,
            admitted_at_mint=1,
            admitted_from="resolved_variables",
            with_data=1,
            family=family,
        ),
        computed=None,
        series=SeriesFacts(
            series=1,
            rows=1,
            periods=1,
            span=None,
            grain="year",
            latest_period="2015",
            series_reaching_latest=1,
            entities_by_role=None,
            by_source_unit=None,
            status=StatusCounts(estimated=None, provisional=None),
        ),
        steps=[],
        caveats=[],
        evidence=Evidence(
            prepared=date(2026, 9, 28),
            title=None,
            sources=[],
            source_release=None,
            labels=[],
            membership=None,
            builds=Builds(
                origin_catalogue=None, code_index=None, coverage=None, method_status=None
            ),
        ),
        late_fields=[],
    )


def _quotient_of_inputs_store(
    *, failing_batches: int = 0, clock: Clock | None = None
) -> tuple[LiveFrameStore, FrameRef, FakeGraphReader, RecordReader, tuple[DescriptionRecord, ...]]:
    """A store over a quotient of the aid and income versions, whose records the reader holds
    and whose title refs the graph names; its first `failing_batches` input reads fail."""
    steps: list[dict[str, object]] = [
        _RETRIEVE_AID,
        _RETRIEVE_INCOME,
        {
            "id": "s3",
            "op": "quotient",
            "inputs": {"numerator": "s1", "denominator": "s2"},
            "stat_var": "ops_quotient",
        },
    ]
    store, frame_ref, graph, reader = computed_frame_store(
        rows=[["dcid:ops_quotient", "country/ETH", "2015", 1.0, None, "src_oecd_dac"]],
        steps=steps,
        graph_labels={"Amount_Oda": "Gross ODA", "GNI": "Gross national income"},
        clock=clock,
    )
    record = reader.record
    assert record is not None and record.computed is not None
    reader.record = record.model_copy(
        update={
            "computed": record.computed.model_copy(
                update={
                    "inputs": [
                        InputVersion(id=_AID_VERSION[0], content_version=_AID_VERSION[1]),
                        InputVersion(id=_INCOME_VERSION[0], content_version=_INCOME_VERSION[1]),
                    ]
                }
            )
        }
    )
    inputs = (
        _input_record(_AID_VERSION, variable="Amount_Oda", recipient="country/ETH"),
        _input_record(_INCOME_VERSION, variable="GNI", recipient="country/ETH"),
    )
    reader.inputs = {(held.id, held.content_version): held for held in inputs}
    reader.failing_batches = failing_batches
    return store, frame_ref, graph, reader, inputs


@pytest.mark.parametrize(
    ("cap", "label_read", "quotient_label"),
    [
        pytest.param(
            None,
            ("Amount_Oda", "GNI", "country/ETH"),
            "Gross ODA to Ethiopia per gross national income to Ethiopia",
            id="every-ref-labelled",
        ),
        pytest.param(
            2,
            ("Amount_Oda", "GNI"),
            "Gross ODA disbursements per gross national income",
            id="title-refs-count-under-the-cap",
        ),
    ],
)
def test_load_reads_a_computed_versions_inputs_in_one_batch_with_their_title_labels(
    monkeypatch, cap, label_read, quotient_label
):
    """The load that reads a computed version's record reads its inputs' records in one batch,
    and the refs their titles name lead the frame's one label read, within its cap. The
    variable a step writes is named from the inputs' titles, as the card's description names
    them; an input whose title today's words cannot compose keeps the label stored with its
    step. A cache hit reads neither again."""
    if cap is not None:
        monkeypatch.setattr(refs, "LABEL_RESOLUTION_CAP", cap)
    store, frame_ref, graph, reader, inputs = _quotient_of_inputs_store()

    first = store.load(frame_ref=frame_ref)
    graph_reads = list(graph.node_arcs_many_calls)
    second = store.load(frame_ref=frame_ref)

    assert first.input_records == inputs
    assert reader.batches == [[_AID_VERSION, _INCOME_VERSION]]
    assert graph_reads[0] == label_read
    assert first.labels["Amount_Oda"] == "Gross ODA"
    assert first.labels["GNI"] == "Gross national income"
    assert first.labels["dcid:ops_quotient"] == quotient_label
    assert second is first
    assert reader.batches == [[_AID_VERSION, _INCOME_VERSION]]
    assert graph.node_arcs_many_calls == graph_reads


def test_a_failed_input_read_fails_the_load_and_the_next_load_reads_again():
    """A failed input read raises, so no frame loads naming its inputs by id; the next load
    reads the inputs and labels their titles, and the load after is a hit."""
    store, frame_ref, _, reader, inputs = _quotient_of_inputs_store(failing_batches=1)

    with pytest.raises(DatasetsStoreUnavailable):
        store.load(frame_ref=frame_ref)
    retried = store.load(frame_ref=frame_ref)
    cached = store.load(frame_ref=frame_ref)

    assert retried.input_records == inputs
    assert retried.labels["Amount_Oda"] == "Gross ODA"
    assert len(reader.batches) == 2
    assert cached is retried


def test_a_failed_input_read_on_a_cached_frame_fails_the_load_and_keeps_the_cache():
    """A failed input read on the re-read of a cached frame whose record is not final raises,
    spends no graph read and leaves the cached frame, which the next load reads again."""
    clock = Clock()
    store, frame_ref, graph, reader, inputs = _quotient_of_inputs_store(clock=clock)
    assert reader.record is not None
    reader.record = reader.record.model_copy(update={"steps": None})

    first = store.load(frame_ref=frame_ref)
    graph_reads = list(graph.node_arcs_many_calls)
    clock.pass_recheck()
    reader.failing_batches = 1
    with pytest.raises(DatasetsStoreUnavailable):
        store.load(frame_ref=frame_ref)
    retried = store.load(frame_ref=frame_ref)

    assert first.input_records == inputs
    assert retried is first
    assert graph.node_arcs_many_calls == graph_reads
    assert len(reader.batches) == 3


@pytest.mark.parametrize("late", ["no-record", "steps-null"])
def test_an_input_not_final_yet_is_read_again(late: str):
    """An input whose record is not written yet, or a computed input whose record holds
    `steps: null`, leaves the frame's record not final, so a load past the recheck wait reads
    the inputs again and takes the late record; the load after is a hit."""
    clock = Clock()
    store, frame_ref, _, reader, inputs = _quotient_of_inputs_store(clock=clock)
    aid, income = inputs
    unsettled = income.model_copy(
        update={
            "computed": ComputedFacts(
                inputs=[InputVersion(id=None, content_version="cv_" + "e" * 32)], composed=None
            ),
            "steps": None,
        }
    )
    reader.inputs = (
        {_AID_VERSION: aid}
        if late == "no-record"
        else {_AID_VERSION: aid, _INCOME_VERSION: unsettled}
    )

    first = store.load(frame_ref=frame_ref)
    reader.inputs = {_AID_VERSION: aid, _INCOME_VERSION: income}
    clock.pass_recheck()
    second = store.load(frame_ref=frame_ref)
    third = store.load(frame_ref=frame_ref)

    assert first.input_records == ((aid,) if late == "no-record" else (aid, unsettled))
    if late == "no-record":
        assert "GNI" not in first.labels
    assert second.input_records == inputs
    assert second.labels["GNI"] == "Gross national income"
    assert len(reader.batches) == 2
    assert third is second


_ZAMBIA_VERSION = ("spec_" + "5" * 32, "cv_" + "5" * 32)
# Growth of IMF WEO gross national saving in Zambia: the root reports 2015-2024 under a null
# method and its source's estimates continue it for 2025-2026, so the growth rows keep the
# root rows' methods.
_ZAMBIA_GROWTH_ROWS: list[list[object]] = [
    [
        "dcid:ops_growth",
        "country/ZMB",
        str(year),
        float(year - 2015),
        "Percent",
        "Estimated" if year >= 2025 else None,
        "provenance/IMFWorldEconomicOutlook",
    ]
    for year in range(2016, 2027)
]


# The continuation the Zambia growth version stores, inherited from its root: the null-method
# series of IMF WEO continued by its estimates.
_ZAMBIA_CONTINUATION = ContinuedSeries(
    method="Estimated", continues=None, provenance="provenance/IMFWorldEconomicOutlook"
)


def _zambia_growth_store(
    *, clock: Clock, continuations: list[dict[str, object]] | None
) -> tuple[LiveFrameStore, FrameRef, RecordReader]:
    store, frame_ref, _, reader = computed_frame_store(
        rows=_ZAMBIA_GROWTH_ROWS,
        columns=[
            "stat_var",
            "observationAbout",
            "time_period",
            "value",
            "unit",
            "measurementMethod",
            "provenance",
        ],
        steps=[
            {"id": "s1", "op": "retrieve", "input": _version_input("Gross saving", "5")},
            {"id": "s2", "op": "growth", "input": "s1", "stat_var": "ops_growth"},
        ],
        clock=clock,
        continuations=continuations,
    )
    record = reader.record
    assert record is not None and record.computed is not None
    reader.record = record.model_copy(
        update={
            "computed": record.computed.model_copy(
                update={
                    "inputs": [
                        InputVersion(id=_ZAMBIA_VERSION[0], content_version=_ZAMBIA_VERSION[1])
                    ]
                }
            )
        }
    )
    return store, frame_ref, reader


def _zambia_root(params: object) -> DescriptionRecord:
    """The root's record, holding a `continue_series` step with `params`, built unvalidated
    as a record stored before the publish door checked them."""
    root = _input_record(_ZAMBIA_VERSION, variable="GrossSaving", recipient="country/ZMB")
    step = Step.model_validate(
        {"id": "s1", "op": "continue_series", "policy": "continue_with_source_estimates"}
    )
    return root.model_copy(update={"steps": [step.model_copy(update={"params": params})]})


@pytest.mark.parametrize(
    "root_params",
    [
        pytest.param({"method": "Estimated", "periods": ["2025", "2026"]}, id="well-formed"),
        pytest.param({}, id="params-without-method"),
        pytest.param({"method": []}, id="a-method-that-is-no-string"),
    ],
)
def test_a_derived_frame_over_a_continued_series_groups_it_as_its_root_does(
    root_params: object,
) -> None:
    """A derived frame keeps its root's method cells and stores the continuation it inherited,
    so it holds one series from its first load, the view leaves `measurementMethod` not
    plural, and an unbound select draws every year. The root's record arriving later, whatever
    its `continue_series` step holds, changes nothing. Issue: the Zambia chart that drew only
    2025-2026."""
    clock = Clock()
    store, frame_ref, reader = _zambia_growth_store(
        clock=clock, continuations=[_ZAMBIA_CONTINUATION.as_entry()]
    )
    select = [{"bindings": [{"dimension": "observationAbout", "values": ["country/ZMB"]}]}]

    first = store.load(frame_ref=frame_ref)
    reader.inputs = {_ZAMBIA_VERSION: _zambia_root(root_params)}
    clock.pass_recheck()
    after = store.load(frame_ref=frame_ref)

    for frame in (first, after):
        assert frame.continuation == Continuation(series=(_ZAMBIA_CONTINUATION,))
        assert frame.structural_view.series_count == 1
        (method,) = (
            one for one in frame.structural_view.dimensions if one.name == "measurementMethod"
        )
        assert (method.values, method.plural) == (("Estimated",), False)
        (series,) = resolve_selectors(resolved_frame=frame, selectors=select, window=None)
        assert [row["time_period"] for row in series.rows] == [
            str(year) for year in range(2016, 2027)
        ]
    assert after.input_records == (reader.inputs[_ZAMBIA_VERSION],)


@pytest.mark.parametrize(
    ("stored", "steps_late"),
    [
        # A version published without steps stores the continuations its lineage gives, here
        # none; the publish filling its steps replaces them with its root's.
        pytest.param([], True, id="late-steps"),
        # A version recorded before versions stored continuations, whose record is final,
        # holds them as unknown until the backfill fills them.
        pytest.param(None, False, id="backfilled"),
    ],
)
def test_a_cached_frame_regroups_once_its_stored_continuations_arrive(
    stored: list[dict[str, object]] | None, steps_late: bool
) -> None:
    """A computed frame whose stored continuations are none yet or unknown loads ungrouped and
    is not final; once its root's continuation is stored, the next load past the recheck wait
    groups the cached frame as one series."""
    clock = Clock()
    store, frame_ref, reader = _zambia_growth_store(clock=clock, continuations=stored)
    reader.inputs = {
        _ZAMBIA_VERSION: _input_record(_ZAMBIA_VERSION, variable="GrossSaving", recipient="ZMB")
    }
    filled = reader.record
    assert filled is not None
    if steps_late:
        reader.record = filled.model_copy(update={"steps": None})
    snapshots = cast("_FakeSnapshotReader", store._deps.snapshots)
    key = (frame_ref.spec_id, frame_ref.content_version)

    first = store.load(frame_ref=frame_ref)
    version = snapshots.versions[key]
    assert isinstance(version.facts, FrameLineage)
    snapshots.versions[key] = dataclasses.replace(
        version,
        facts=dataclasses.replace(version.facts, continuations=[_ZAMBIA_CONTINUATION.as_entry()]),
    )
    reader.record = filled
    clock.pass_recheck()
    after = store.load(frame_ref=frame_ref)

    assert (first.continuation, first.structural_view.series_count) == (None, 2)
    assert after.continuation == Continuation(series=(_ZAMBIA_CONTINUATION,))
    assert after.structural_view.series_count == 1


@pytest.mark.parametrize(
    ("raised", "failure"),
    [
        pytest.param(MemoryError(), FrameUnavailable, id="out-of-memory"),
        pytest.param(TypeError("exemplar"), TypeError, id="defect"),
    ],
)
def test_a_cached_frame_regroups_under_the_read_of_its_stored_cells(
    monkeypatch: pytest.MonkeyPatch, raised: Exception, failure: type[Exception]
) -> None:
    clock = Clock()
    store, frame_ref, _reader = _zambia_growth_store(clock=clock, continuations=None)
    snapshots = cast("_FakeSnapshotReader", store._deps.snapshots)
    key = (frame_ref.spec_id, frame_ref.content_version)
    store.load(frame_ref=frame_ref)
    version = snapshots.versions[key]
    assert isinstance(version.facts, FrameLineage)
    snapshots.versions[key] = dataclasses.replace(
        version,
        facts=dataclasses.replace(version.facts, continuations=[_ZAMBIA_CONTINUATION.as_entry()]),
    )
    clock.pass_recheck()
    monkeypatch.setattr(decode, "compute_structural_view", raises(raised))

    with pytest.raises(failure) as excinfo:
        store.load(frame_ref=frame_ref)

    (location, *_) = snapshots.locations[key]
    if failure is FrameUnavailable:
        assert excinfo.value.reason == "io"
    else:
        assert _logged_traceback_names(excinfo.value, location.artifact_digest)


@pytest.mark.parametrize(
    ("continuations", "series_count"),
    [
        pytest.param(None, 2, id="recorded-before-continuations"),
        pytest.param([], 2, id="nothing-continues"),
        pytest.param(
            [
                ContinuedSeries(
                    method="Estimated", continues=None, provenance="provenance/OtherSource"
                ).as_entry()
            ],
            2,
            id="another-sources-continuation",
        ),
        pytest.param(
            [ContinuedSeries(method="Estimated", continues="Reported", provenance=None).as_entry()],
            2,
            id="a-continuation-of-another-method",
        ),
        pytest.param([_ZAMBIA_CONTINUATION.as_entry()], 1, id="its-roots-continuation"),
    ],
)
def test_a_derived_frame_groups_only_the_series_its_stored_continuation_names(
    continuations: list[dict[str, object]] | None, series_count: int
) -> None:
    """A stored continuation joins the estimates only to the series of the method and source
    it continued in its root; a version storing none splits on method."""
    store, frame_ref, _ = _zambia_growth_store(clock=Clock(), continuations=continuations)

    frame = store.load(frame_ref=frame_ref)

    assert frame.structural_view.series_count == series_count


def test_load_names_each_variable_of_a_join_of_two_quotients_from_the_step_that_wrote_it():
    """Each quotient's variable takes the name of that quotient's output, and the graph read
    leaves both out."""
    rows: list[list[object]] = [
        [stat_var, "country/ETH", "2015", 1.0, None, "src_oecd_dac"]
        for stat_var in ("dcid:ops_per_income", "dcid:ops_per_person")
    ]
    steps: list[dict[str, object]] = [
        _RETRIEVE_AID,
        _RETRIEVE_INCOME,
        {
            "id": "s3",
            "op": "quotient",
            "inputs": {"numerator": "s1", "denominator": "s2"},
            "stat_var": "ops_per_income",
        },
        _RETRIEVE_POPULATION,
        {
            "id": "s5",
            "op": "quotient",
            "inputs": {"numerator": "s1", "denominator": "s4"},
            "stat_var": "ops_per_person",
        },
        {"id": "s6", "op": "join", "inputs": {"left": "s3", "right": "s5"}},
    ]
    store, frame_ref, graph, _ = computed_frame_store(rows=rows, steps=steps)

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels == {
        "dcid:ops_per_income": "Gross ODA disbursements per gross national income",
        "dcid:ops_per_person": "Gross ODA disbursements per population",
        "country/ETH": "Ethiopia",
    }
    assert graph.node_arcs_many_calls[0] == ("country/ETH",)


@pytest.mark.parametrize("joined", [False, True])
def test_load_says_which_member_a_sum_of_an_inputs_variable_leaves_out(joined: bool):
    """A sum keeps its input's variable, so the frame's label for it says who is left out, on the
    side of a join that leaves them out alone. The bare dcid keeps the variable's own label, by
    which the card names the version the sum read."""
    version = {"id": _AID_VERSION[0], "content_version": _AID_VERSION[1]}
    income = {"id": _INCOME_VERSION[0], "content_version": _INCOME_VERSION[1]}
    steps: list[dict[str, object]] = [
        {"id": "s1", "op": "retrieve", "input": version},
        {
            "id": "s2",
            "op": "aggregate",
            "input": "s1",
            "params": {"leave_out": [{"column": "financingProvider", "values": ["country/GBR"]}]},
        },
    ]
    if joined:
        steps += [
            {"id": "s3", "op": "retrieve", "input": income},
            {"id": "s4", "op": "join", "inputs": {"left": "s2", "right": "s3"}},
        ]
    variables = ("Amount_Oda", "GNI") if joined else ("Amount_Oda",)
    store, frame_ref, _, reader = computed_frame_store(
        rows=[
            [f"dcid:{variable}", "country/ETH", "2015", 1.0, None, "src_oecd_dac"]
            for variable in variables
        ],
        steps=steps,
        graph_labels={
            "Amount_Oda": "Gross ODA",
            "GNI": "Gross national income",
            "country/GBR": "United Kingdom",
        },
    )
    held = [
        _input_record(_AID_VERSION, variable="Amount_Oda", recipient="country/ETH", family="aid"),
        _input_record(_INCOME_VERSION, variable="GNI", recipient="country/ETH"),
    ][: len(variables)]
    _read_from(reader, *held)

    labels = store.load(frame_ref=frame_ref).labels

    assert labels["dcid:Amount_Oda"] == "Gross ODA from providers other than United Kingdom"
    assert labels["Amount_Oda"] == "Gross ODA"
    assert labels.get("dcid:GNI") == ("Gross national income" if joined else None)


def _read_from(reader: RecordReader, *held: DescriptionRecord) -> None:
    """Give `reader`'s computed record `held` as the versions it was computed from."""
    record = reader.record
    assert record is not None and record.computed is not None
    versions = [InputVersion(id=one.id, content_version=one.content_version) for one in held]
    reader.record = record.model_copy(
        update={"computed": record.computed.model_copy(update={"inputs": versions})}
    )
    reader.inputs = {(one.id, one.content_version): one for one in held}


def _sum_without(step_id: str, source: str, *members: str) -> dict[str, object]:
    return {
        "id": step_id,
        "op": "aggregate",
        "input": source,
        "params": {"leave_out": [{"column": "financingProvider", "values": list(members)}]},
    }


def test_load_says_who_a_read_summed_over_several_variables_leaves_out_beside_another():
    """A read summed over several variables resolves to none, and its cells name its definition.
    Joined with income, its label still says who is left out, and keeps room for the place a
    chart adds to it."""
    version = (_FAMILY_ON_A_SIDE, "cv_" + "1" * 32)
    income = {"id": _INCOME_VERSION[0], "content_version": _INCOME_VERSION[1]}
    members = [f"country/A{number}" for number in range(9)]
    store, frame_ref, _, reader = computed_frame_store(
        rows=[
            [f"dcid:{variable}", "country/ETH", "2015", 1.0, None, "src_oecd_dac"]
            for variable in (_FAMILY_ON_A_SIDE, "GNI")
        ],
        steps=[
            {
                "id": "s1",
                "op": "retrieve",
                "input": {"id": version[0], "content_version": version[1]},
            },
            _sum_without("s2", "s1", *members),
            {"id": "s3", "op": "retrieve", "input": income},
            {"id": "s4", "op": "join", "inputs": {"left": "s2", "right": "s3"}},
        ],
        graph_labels={"GNI": "Gross national income", **dict.fromkeys(members, "L" * 45)},
    )
    _read_from(
        reader,
        _input_record(version, variable=None, recipient="country/ETH", family="aid"),
        _input_record(_INCOME_VERSION, variable="GNI", recipient="country/ETH"),
    )

    labels = store.load(frame_ref=frame_ref).labels

    named = " from providers other than "
    assert labels[f"dcid:{_FAMILY_ON_A_SIDE}"].startswith(f"Education{named}{'L' * 45}")
    assert labels[f"dcid:{_FAMILY_ON_A_SIDE}"].endswith(" others")
    assert len(labels[f"dcid:{_FAMILY_ON_A_SIDE}"]) <= LABEL_MAX - 40
    assert labels["dcid:GNI"] == "Gross national income"


_LONG_TITLE = (
    "Gross ODA disbursements for health in constant 2023 US dollars from all donors to "
    "Sub-Saharan Africa"
)
_US_OUT = "from providers other than United States"


@pytest.mark.parametrize(
    ("last", "expected"),
    [
        pytest.param(
            {"op": "compare", "inputs": {"left": "s1", "right": "s2"}},
            f"{_LONG_TITLE[:76]} {_US_OUT} minus g{_LONG_TITLE[1:77]}",
            id="the-whole-from-the-sum-without",
        ),
        pytest.param(
            {"op": "compare", "inputs": {"left": "s2", "right": "s1"}},
            f"{_LONG_TITLE[:76]} minus g{_LONG_TITLE[1:77]} {_US_OUT}",
            id="the-sum-without-from-the-whole",
        ),
        pytest.param(
            {"op": "share", "inputs": {"numerator": "s2", "denominator": "s1"}},
            f"{_LONG_TITLE[:71]} {_US_OUT} as a share of g{_LONG_TITLE[1:73]}",
            id="a-share",
        ),
        pytest.param(
            {"op": "growth", "input": "s2"},
            f"Change in g{_LONG_TITLE[1:]} {_US_OUT}",
            id="a-change",
        ),
    ],
)
def test_load_names_who_is_left_out_in_every_name_built_from_a_sum(
    last: dict[str, object], expected: str
):
    """Only the title of the version read is shortened, on either side, so the name always says
    which side leaves whom out."""
    store, frame_ref, _, reader = computed_frame_store(
        rows=[["dcid:ops_a", "country/ETH", "2015", 1.0, None, None]],
        steps=[
            {"id": "s1", "op": "retrieve", "input": _version_input(_LONG_TITLE, "1")},
            _sum_without("s2", "s1", "country/USA"),
            {"id": "s3", "stat_var": "ops_a", **last},
        ],
        graph_labels={"country/USA": "United States"},
    )
    _read_from(
        reader,
        _input_record(_AID_VERSION, variable="Unnamed", recipient="country/ETH", family="aid"),
    )

    label = store.load(frame_ref=frame_ref).labels["dcid:ops_a"]

    assert label == expected
    assert len(label) <= LABEL_MAX


@pytest.mark.parametrize("two_inputs", [True, False], ids=["a-sum-of-two", "a-change"])
def test_load_says_who_a_later_sum_leaves_out_of_a_variable_a_step_made(two_inputs: bool):
    """The sum keeps the variable the step before it made. A step of two inputs reads no one
    flow family, so its members have no side."""
    made = (
        {"op": "sum", "inputs": {"left": "s1", "right": "s2"}}
        if two_inputs
        else {"op": "growth", "input": "s1"}
    )
    store, frame_ref, _, reader = computed_frame_store(
        rows=[["dcid:ops_a", "country/ETH", "2015", 1.0, None, None]],
        steps=[
            {"id": "s1", "op": "retrieve", "input": _version_input("Gross ODA", "1")},
            {"id": "s2", "op": "retrieve", "input": _version_input("Gross grants", "2")},
            {"id": "s3", "stat_var": "ops_a", **made},
            _sum_without("s4", "s3", "country/USA"),
        ],
        graph_labels={"country/USA": "United States"},
    )
    _read_from(
        reader,
        _input_record(_AID_VERSION, variable="Unnamed", recipient="country/ETH", family="aid"),
    )

    assert store.load(frame_ref=frame_ref).labels["dcid:ops_a"] == (
        "Gross ODA plus gross grants excluding United States"
        if two_inputs
        else f"Change in gross ODA {_US_OUT}"
    )


def test_load_names_a_comparison_of_one_variable_by_the_entities_its_sides_hold():
    """A compare frame holds no entity column, so the label read takes the entities from the
    step's sides, and the variable reads in the order compare subtracts."""
    rows: list[list[object]] = [["dcid:ops_difference", "2015", 1.0, None, "src_oecd_dac"]]
    steps: list[dict[str, object]] = [
        _RETRIEVE_AID,
        {**_RETRIEVE_AID, "id": "s2"},
        {
            "id": "s3",
            "op": "compare",
            "inputs": {"left": "s1", "right": "s2"},
            "sides": {
                "left": {"donor": "dcid:country/GBR"},
                "right": {"donor": "dcid:country/FRA"},
            },
            "stat_var": "ops_difference",
        },
    ]
    store, frame_ref, _, _ = computed_frame_store(
        rows=rows,
        columns=["stat_var", "time_period", "value", "unit", "provenance"],
        steps=steps,
        graph_labels={"country/GBR": "United Kingdom", "country/FRA": "France"},
    )

    assert store.load(frame_ref=frame_ref).labels["dcid:ops_difference"] == (
        "Gross ODA disbursements, France minus United Kingdom"
    )


_RANKS = {"op": "rank", "params": {"per_period": True, "order": "descending"}}


@pytest.mark.parametrize(
    ("steps", "lead"),
    [
        pytest.param([{**_RANKS, "id": "s2", "input": "s1"}], "Rank by", id="ranks"),
        pytest.param(
            [
                {**_RANKS, "id": "s2", "input": "s1"},
                {"id": "s3", "op": "growth", "input": "s2", "params": {"change": "absolute"}},
            ],
            "Change in rank by",
            id="places-moved",
        ),
        pytest.param(
            [{**_RANKS, "id": "s2", "input": "s1", "params": {"per_period": True, "limit": 3}}],
            None,
            id="amounts-of-the-first",
        ),
        pytest.param(
            [
                {**_RANKS, "id": "s2", "input": "s1"},
                {"id": "s3", "op": "join", "inputs": {"left": "s2", "right": "s1"}},
            ],
            None,
            id="ranks-beside-the-amounts",
        ),
    ],
)
def test_load_says_that_the_rows_of_a_variable_are_ranks_by_it(steps, lead):
    """The bare dcid keeps the variable's own name, which the sentences about the input use."""
    rows: list[list[object]] = [["dcid:Count_Person", "country/ETH", "2015", 1.0, None, None]]
    store, frame_ref, _, _ = computed_frame_store(rows=rows, steps=[_RETRIEVE_AID, *steps])

    labels = store.load(frame_ref=frame_ref).labels

    if lead is None:
        assert labels["dcid:Count_Person"] == "Total population"
        return
    assert labels["dcid:Count_Person"] == f"{lead} total population"
    assert labels["Count_Person"] == "Total population"


def _joined_labels(variable, held, *, right):
    """The labels of a frame whose rows are under `variable`: the ranks of the first version joined
    with the step `right`. `held` has the one variable of each version's record, `None` for several,
    and leaves out a version without a record."""
    rows: list[list[object]] = [[variable, "country/ETH", "2015", 1.0, None, None]]
    steps = [
        _RETRIEVE_AID,
        _RETRIEVE_INCOME,
        {**_RANKS, "id": "s3", "input": "s1"},
        {"id": "s4", "op": "join", "inputs": {"left": "s3", "right": right}},
    ]
    store, frame_ref, _, reader = computed_frame_store(rows=rows, steps=steps)
    assert reader.record is not None and reader.record.computed is not None
    read = [
        InputVersion(id=id, content_version=version)
        for id, version in (_AID_VERSION, _INCOME_VERSION)
    ]
    computed = reader.record.computed.model_copy(update={"inputs": read})
    reader.record = reader.record.model_copy(update={"computed": computed})
    reader.inputs = {
        version: _input_record(version, variable=one, recipient="country/ETH")
        for version, one in held.items()
    }
    return store.load(frame_ref=frame_ref).labels


@pytest.mark.parametrize(
    ("right", "other", "label"),
    [
        pytest.param(
            "s2", {_INCOME_VERSION: "GNI"}, "Rank by total population", id="beside-another-dataset"
        ),
        pytest.param(
            "s1", {_INCOME_VERSION: "GNI"}, "Total population", id="beside-its-own-amounts"
        ),
        pytest.param(
            "s2",
            {_INCOME_VERSION: None},
            "Total population",
            id="beside-a-dataset-of-several-variables",
        ),
        pytest.param("s2", {}, "Total population", id="beside-a-dataset-without-a-record"),
    ],
)
def test_load_words_a_joined_variable_as_the_side_that_has_it(right, other, label):
    held = {_AID_VERSION: "Count_Person", **other}
    assert _joined_labels("dcid:Count_Person", held, right=right)["dcid:Count_Person"] == label


@pytest.mark.parametrize(
    ("owner", "held", "label"),
    [
        pytest.param(
            _AID_VERSION,
            {_AID_VERSION: None, _INCOME_VERSION: None},
            "Rank by education",
            id="ranks",
        ),
        # A sum that keeps a code column is under the dataset's id though it has one variable.
        pytest.param(
            _INCOME_VERSION, {_AID_VERSION: None, _INCOME_VERSION: "GNI"}, "Education", id="amounts"
        ),
    ],
)
def test_load_words_a_joined_sum_as_the_dataset_it_is_of(owner, held, label):
    variable = f"dcid:{owner[0]}"
    assert _joined_labels(variable, held, right="s2")[variable] == label


def test_load_tells_two_variables_apart_after_the_words_of_a_rank():
    long = "Aid to " + "the least developed countries and " * 6
    names = {"Aid_One": f"{long[:195]}one", "Aid_Two": f"{long[:195]}two"}
    rows: list[list[object]] = [
        [f"dcid:{variable}", "country/ETH", "2015", 1.0, None, None] for variable in names
    ]
    steps = [_RETRIEVE_AID, {**_RANKS, "id": "s2", "input": "s1"}]
    store, frame_ref, _, _ = computed_frame_store(rows=rows, steps=steps, graph_labels=names)

    labels = store.load(frame_ref=frame_ref).labels

    first, second = (labels[f"dcid:{variable}"] for variable in names)
    assert first != second
    assert {first[:8], second[:8]} == {"Rank by "}


def test_load_names_the_ranks_of_a_share_after_the_share():
    rows: list[list[object]] = [["dcid:ops_share", "country/ETH", "2015", 1.0, None, None]]
    share: dict[str, object] = {
        "id": "s3",
        "op": "share",
        "inputs": {"numerator": "s1", "denominator": "s2"},
        "stat_var": "ops_share",
    }
    steps = [_RETRIEVE_AID, _RETRIEVE_INCOME, share, {**_RANKS, "id": "s4", "input": "s3"}]
    store, frame_ref, _, _ = computed_frame_store(rows=rows, steps=steps)

    assert store.load(frame_ref=frame_ref).labels["dcid:ops_share"] == (
        "Rank by gross ODA disbursements as a share of gross national income"
    )


_SUMMED_AID = tuple(f"dc/summed/aid{n:02d}" for n in range(64))
_SUMMED_GRANTS = tuple(f"dc/summed/grants{n:02d}" for n in range(64))


def _joined_sums_steps() -> list[dict[str, object]]:
    """A join of two summed versions as its publish posts it: each side's sum of 64 members
    (`collapse_steps`) and its retrieve, then the join, so the sums are `s1` and `s3`."""
    steps = collapse_steps([], trace={}, variables=_SUMMED_AID)
    steps = collapse_steps(
        [*steps, Step.model_validate(_RETRIEVE_AID | {"id": "s2"})],
        trace={},
        variables=_SUMMED_GRANTS,
    )
    return [
        *(step.model_dump(mode="json") for step in steps),
        _RETRIEVE_INCOME | {"id": "s4"},
        {"id": "s5", "op": "join", "inputs": {"left": "s2", "right": "s4"}},
    ]


def _summed_rows(countries: Sequence[str]) -> list[list[object]]:
    return [
        ["dcid:ops_joined", country, "2015", 1.0, "USDollar", "src_oecd_dac"]
        for country in countries
    ]


@pytest.mark.parametrize(
    "recipients", [1, refs.LABEL_RESOLUTION_CAP - 2], ids=["one-row", "at-cap"]
)
def test_load_reads_the_variables_a_step_summed_in_their_own_read(recipients: int):
    """The variables each sum step of a computed version's record names are read in a label
    read of their own, so a frame whose rows fill the first cap (its recipients, variable and
    provenance) still reads every row ref in the frame's read, which names no summed variable,
    and every summed variable is labelled."""
    countries = [f"country/R{n:03d}" for n in range(recipients)]
    summed = (*_SUMMED_AID, *_SUMMED_GRANTS)
    store, frame_ref, graph, _ = computed_frame_store(
        rows=_summed_rows(countries),
        steps=_joined_sums_steps(),
        graph_labels={ref: f"Member {ref}" for ref in (*summed, *countries)},
    )

    resolved = store.load(frame_ref=frame_ref)

    (rows_read,) = [call for call in graph.node_arcs_many_calls if countries[0] in call]
    (described_read,) = [call for call in graph.node_arcs_many_calls if summed[0] in call]
    # The provenance cell is the cap's last row ref, named by its own read.
    assert {*countries, "ops_joined"} <= set(rows_read)
    assert set(rows_read).isdisjoint(summed)
    assert described_read == summed
    assert {ref: resolved.labels.get(ref) for ref in summed} == {
        ref: f"Member {ref}" for ref in summed
    }


def test_load_reads_the_variables_steps_summed_in_step_order_up_to_their_cap():
    """Past `_DESCRIPTION_LABEL_CAP` described refs, the description read keeps the refs in
    step order and, within a step, in the step's own order, which is how a step's sentence
    names them: the first sum steps' variables are read whole and the last step's are cut,
    whatever their dcids' alphabetical order."""
    # Each step's variables sort before the previous step's, and within a step in reverse.
    members = [[f"dc/summed/{letter}{n:02d}" for n in reversed(range(64))] for letter in "edcba"]
    steps: list[Step] = []
    for variables in members:
        steps = collapse_steps(steps, trace={}, variables=variables)
    in_step_order = [ref for variables in members for ref in variables]
    assert len(in_step_order) > refs.DESCRIPTION_LABEL_CAP
    store, frame_ref, graph, _ = computed_frame_store(
        rows=_summed_rows(["country/ETH"]),
        steps=[step.model_dump(mode="json") for step in steps],
        graph_labels={ref: f"Member {ref}" for ref in in_step_order},
    )

    resolved = store.load(frame_ref=frame_ref)

    (described_read,) = [call for call in graph.node_arcs_many_calls if "dc/summed/e63" in call]
    assert list(described_read) == in_step_order[: refs.DESCRIPTION_LABEL_CAP]
    assert resolved.labels.get("dc/summed/e63") == "Member dc/summed/e63"
    assert "dc/summed/a00" not in resolved.labels


@pytest.mark.parametrize("failure", ["raised", "left-unread", "left-unread-beside-a-nameless-ref"])
def test_a_failed_description_label_read_keeps_the_row_labels_and_reads_them_again(failure: str):
    """A graph failure in the read of the refs a card's description labels, or an answer that
    leaves some of them unread past its probe budget, costs only the refs it left unread: the
    frame's row refs keep the labels their own read gave, and the frame is cached, so a load
    within `_RECHECK` reads the graph no more. A load once `_RECHECK` has passed reads those
    refs again in one read, and nothing else, and labels them. A ref the read confirmed has no
    name is not read again."""
    summed = (*_SUMMED_AID, *_SUMMED_GRANTS)
    unread = summed if failure == "raised" else (_SUMMED_AID[5], _SUMMED_GRANTS[7])
    nameless = (_SUMMED_AID[9],) if failure == "left-unread-beside-a-nameless-ref" else ()
    clock = Clock()
    store, frame_ref, graph, _ = computed_frame_store(
        rows=_summed_rows(["country/ETH"]),
        steps=_joined_sums_steps(),
        raise_for=frozenset({_SUMMED_AID[0]}) if failure == "raised" else frozenset(),
        graph_labels={ref: f"Member {ref}" for ref in summed if ref not in nameless},
        clock=clock,
    )
    graph.unread = frozenset(unread) if failure != "raised" else frozenset()

    first = store.load(frame_ref=frame_ref)
    reads_after_first_load = graph.calls
    second = store.load(frame_ref=frame_ref)
    reads_within_recheck = graph.calls - reads_after_first_load
    graph.raise_for, graph.unread = frozenset(), frozenset()
    clock.pass_recheck()
    retry_calls = len(graph.node_arcs_many_calls)
    third = store.load(frame_ref=frame_ref)

    assert first.labels.get("country/ETH") == "Ethiopia"
    assert not set(unread) & first.labels.keys()
    assert reads_within_recheck == 0
    assert second.labels == first.labels
    assert graph.calls - reads_after_first_load == 1
    assert graph.node_arcs_many_calls[retry_calls:] == [unread]
    assert {ref: third.labels.get(ref) for ref in summed} == {
        ref: None if ref in nameless else f"Member {ref}" for ref in summed
    }


def test_a_retry_of_more_nameless_refs_than_its_probe_budget_ends(monkeypatch):
    """Ten refs the graph names nothing for, beside named ones, outnumber a description read's
    probe budget of four: each read confirms four of them and leaves the rest unread, so each
    retry reads only those still unread, and once every one is confirmed the frame is cached
    with no retry due, so a load once `_RECHECK` has passed reads the graph no more."""
    monkeypatch.setattr(
        frames_labels,
        "DESCRIPTION_PROBES",
        frames_labels.ProbeSlots(frames_labels.DESCRIPTION_PROBE_SLOTS),
    )
    summed = (*_SUMMED_AID, *_SUMMED_GRANTS)
    nameless = _SUMMED_AID[:10]
    clock = Clock()
    store, frame_ref, graph, _ = computed_frame_store(
        rows=_summed_rows(["country/ETH"]),
        steps=_joined_sums_steps(),
        graph_labels={ref: f"Member {ref}" for ref in summed if ref not in nameless},
        clock=clock,
    )
    graph.probes_within_budget = True

    store.load(frame_ref=frame_ref)
    described_reads = [call for call in graph.node_arcs_many_calls if nameless[-1] in call]
    for _ in range(4):
        clock.pass_recheck()
        last = store.load(frame_ref=frame_ref)
    retries = [call for call in graph.node_arcs_many_calls if nameless[-1] in call]

    assert described_reads == [summed]
    assert retries[1:] == [nameless[4:], nameless[8:]]
    assert {ref: last.labels.get(ref) for ref in summed} == {
        ref: None if ref in nameless else f"Member {ref}" for ref in summed
    }
    cached = store._cache.get((frame_ref.spec_id, frame_ref.content_version))
    assert cached is not None and cached.described_retry_at is None


def test_a_refresh_whose_description_label_read_fails_keeps_the_cached_labels():
    """A refresh of words gone stale on a new graph generation whose description label read
    fails keeps the labels the cached frame's good read gave those refs, and only those, and
    reads them again once `_RECHECK` has passed."""
    summed = (*_SUMMED_AID, *_SUMMED_GRANTS)
    clock = Clock()
    generation = FakeGeneration(token="gen-1")
    store, frame_ref, graph, _ = computed_frame_store(
        rows=_summed_rows(["country/ETH"]),
        steps=_joined_sums_steps(),
        graph_labels={ref: f"Member {ref}" for ref in summed},
        generation=generation,
        clock=clock,
    )
    first = store.load(frame_ref=frame_ref)
    generation.advance("gen-2")
    graph._labels.update({ref: f"Renamed {ref}" for ref in summed})
    # The new generation names no row ref the failed read did not read.
    del graph._labels["country/ETH"]
    graph.raise_for = frozenset({_SUMMED_AID[0]})

    refreshed = store.load(frame_ref=frame_ref)
    reads_after_refresh = graph.calls
    store.load(frame_ref=frame_ref)
    reads_within_recheck = graph.calls - reads_after_refresh
    graph.raise_for = frozenset()
    clock.pass_recheck()
    reread = store.load(frame_ref=frame_ref)

    assert {ref: first.labels.get(ref) for ref in summed} == {
        ref: f"Member {ref}" for ref in summed
    }
    assert {ref: refreshed.labels.get(ref) for ref in summed} == {
        ref: f"Member {ref}" for ref in summed
    }
    assert first.labels.get("country/ETH") == "Ethiopia"
    assert "country/ETH" not in refreshed.labels
    assert reads_within_recheck == 0
    assert {ref: reread.labels.get(ref) for ref in summed} == {
        ref: f"Renamed {ref}" for ref in summed
    }


def _summed_store_on_generations(
    *, clock: Clock
) -> tuple[LiveFrameStore, FrameRef, FakeGraphReader, FakeGeneration]:
    """A store over a join of two sums whose members the graph names, on graph generation
    `gen-1`, and on `clock`."""
    generation = FakeGeneration(token="gen-1")
    store, frame_ref, graph, _ = computed_frame_store(
        rows=_summed_rows(["country/ETH"]),
        steps=_joined_sums_steps(),
        graph_labels={ref: f"Member {ref}" for ref in (*_SUMMED_AID, *_SUMMED_GRANTS)},
        generation=generation,
        clock=clock,
    )
    return store, frame_ref, graph, generation


def test_a_retry_that_finds_a_ref_has_no_name_drops_the_label_a_refresh_kept():
    """A refresh on a new graph generation that leaves a ref unread keeps the label the cached
    frame held for it; the retry that then finds the graph names nothing for the ref drops
    that label."""
    clock = Clock()
    store, frame_ref, graph, generation = _summed_store_on_generations(clock=clock)
    ref = _SUMMED_AID[3]
    first = store.load(frame_ref=frame_ref)
    generation.advance("gen-2")
    graph.unread = frozenset({ref})
    refreshed = store.load(frame_ref=frame_ref)
    graph.unread = frozenset()
    del graph._labels[ref]
    clock.pass_recheck()
    retried = store.load(frame_ref=frame_ref)

    assert first.labels.get(ref) == f"Member {ref}"
    assert refreshed.labels.get(ref) == f"Member {ref}"
    assert ref not in retried.labels
    assert retried.graph_generation == "gen-2"


def test_a_retry_after_a_failed_refresh_waits_for_the_refresh_retry():
    """A refresh on a new graph generation that fails puts off a retry of unread description
    refs already due with its own, so no load reads those refs under the new generation into a
    frame stamped with the old one."""
    clock = Clock()
    store, frame_ref, graph, generation = _summed_store_on_generations(clock=clock)
    graph.unread = frozenset({_SUMMED_AID[3]})
    store.load(frame_ref=frame_ref)
    graph.unread = frozenset()
    generation.advance("gen-2")
    graph.raise_for = frozenset({"country/ETH"})
    clock.pass_recheck()
    failed = store.load(frame_ref=frame_ref)
    reads_after_failed_refresh = graph.calls
    after = store.load(frame_ref=frame_ref)

    assert failed.graph_generation == "gen-1"
    assert graph.calls == reads_after_failed_refresh
    assert after.graph_generation == "gen-1"
    assert _SUMMED_AID[3] not in after.labels


def test_a_retry_names_the_computed_variables_from_the_refs_it_read():
    """A computed variable named from an input version that a caveat's family series labels
    is named from the version's stored label while the family definition read fails, and
    from the family's label once a retry reads it."""
    steps: list[dict[str, object]] = [
        {
            "id": "s1",
            "op": "retrieve",
            "input": {
                "id": _FAMILY_ON_A_SIDE,
                "content_version": "cv_" + "1" * 32,
                "label": "Gross ODA disbursements",
            },
        },
        _RETRIEVE_INCOME,
        {
            "id": "s3",
            "op": "quotient",
            "inputs": {"numerator": "s1", "denominator": "s2"},
            "stat_var": "ops_quotient",
        },
    ]
    clock = Clock()
    store, frame_ref, _, reader = computed_frame_store(
        rows=[["dcid:ops_quotient", "country/ETH", "2015", 1.0, None, "src_oecd_dac"]],
        steps=steps,
        clock=clock,
    )
    assert reader.record is not None
    reader.record = reader.record.model_copy(
        update={"caveats": [CaveatFact(kind="coverage_gap", series=[_FAMILY_ON_A_SIDE])]}
    )
    spec_reader = cast("FakeSpecReader", store._deps.spec_reader)
    spec_reader.unavailable = True
    first = store.load(frame_ref=frame_ref)
    spec_reader.unavailable = False
    clock.pass_recheck()
    retried = store.load(frame_ref=frame_ref)

    assert first.labels["dcid:ops_quotient"] == "Gross ODA disbursements per gross national income"
    assert retried.labels["dcid:ops_quotient"] == "Education per gross national income"


class _HeldDescriptionGraph(FakeGraphReader):
    """A graph whose read of a summed variable waits until the test sets `release`, then
    fails, and which records the deadline each read is given."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.deadlines: list[tuple[tuple[str, ...], float]] = []

    def node_arcs_many(self, dcids, *, properties, individual_probe_budget=None, deadline=None):
        dcids = tuple(dcids)
        assert deadline is not None
        self.deadlines.append((dcids, deadline))
        if _SUMMED_AID[0] in dcids:
            self.entered.set()
            # A bound past the tests' 30 s joins, so a store that waits for this read fails
            # its test instead of hanging the worker.
            self.release.wait(timeout=60)
            self.finished.set()
            raise GraphReadError("the description read ran out of time")
        return super().node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )

    def node_arc_targets_many(self, dcids, *, properties, deadline: float | None = None):
        assert deadline is not None
        self.deadlines.append((tuple(dcids), deadline))
        return super().node_arc_targets_many(dcids, properties=properties, deadline=deadline)


def _load_on_a_thread(
    store: LiveFrameStore, frame_ref: FrameRef, *, timeout_seconds: float
) -> tuple[threading.Thread, list[ResolvedFrame]]:
    """Start `store.load` of `frame_ref` on a thread, its reads bounded to `timeout_seconds`,
    and return the thread and the list its frame is appended to."""
    loaded: list[ResolvedFrame] = []

    def load() -> None:
        with frame_reads_bounded_by(timeout_seconds=timeout_seconds):
            loaded.append(store.load(frame_ref=frame_ref))

    # The load runs in a copy of the test's context, which binds its catalogue and indexes.
    thread = threading.Thread(target=copy_context().run, args=(load,), daemon=True)
    thread.start()
    return thread, loaded


def test_a_slow_description_label_read_leaves_the_later_reads_their_time():
    """The description label read stops at a share of the load's time, so the anchor's
    left-out label read and the citation read after it are given the load's deadline, two
    thirds of a 30 s load later than the description read's, however long that read runs."""
    recipes = _FakeRecipeReader()
    store, frame_ref, _, _ = computed_frame_store(
        rows=_summed_rows(["country/ETH"]),
        steps=_joined_sums_steps(),
        recipe_reader=recipes,
    )
    recipes.put(frame_ref, anchor=cast("dict[str, object]", _ANCHOR))
    graph = _HeldDescriptionGraph(labels={"country/ETH": "Ethiopia", "country/TCD": "Chad"})
    store._deps.graph = cast("Any", graph)

    thread, loaded = _load_on_a_thread(store, frame_ref, timeout_seconds=30)
    assert graph.entered.wait(timeout=30)
    graph.release.set()
    thread.join(timeout=30)

    assert not thread.is_alive()
    (described,) = [deadline for dcids, deadline in graph.deadlines if _SUMMED_AID[0] in dcids]
    later = [deadline for dcids, deadline in graph.deadlines if _SUMMED_AID[0] not in dcids]
    anchor = [deadline for dcids, deadline in graph.deadlines if "country/TCD" in dcids]
    assert anchor
    assert len(later) > len(anchor)
    # The load's 29 s after its grace: the description read takes a third, at most 10 s.
    assert min(later) - described > 15
    assert (resolved := loaded[0]).anchor is not None
    assert [one.label for one in resolved.anchor.left_out] == ["Chad", "country/MLI"]


def test_a_load_whose_frame_label_read_fails_does_not_wait_for_its_description_read(
    monkeypatch,
):
    """When the frame's own label read fails, the load is not cached, so it returns while its
    description label read is still held, and that read's end later changes nothing."""
    store, frame_ref, _, _ = computed_frame_store(
        rows=_summed_rows(["country/ETH"]), steps=_joined_sums_steps()
    )
    graph = _HeldDescriptionGraph(raise_for=frozenset({"country/ETH"}))
    store._deps.graph = cast("Any", graph)
    # A pool and probe slots of the test's own, so the held read ends within the test, whether
    # it was cancelled, ran or is still starting, and holds no slot past it.
    pool = ThreadPoolExecutor(max_workers=8)
    monkeypatch.setattr(frames_labels, "DESCRIPTION_LABEL_POOL", pool)
    monkeypatch.setattr(
        frames_labels,
        "DESCRIPTION_PROBES",
        frames_labels.ProbeSlots(frames_labels.DESCRIPTION_PROBE_SLOTS),
    )

    thread, loaded = _load_on_a_thread(store, frame_ref, timeout_seconds=30)
    thread.join(timeout=30)
    returned_while_held = not thread.is_alive() and not graph.release.is_set()
    reads = list(graph.deadlines)
    graph.release.set()
    pool.shutdown(wait=True)

    assert returned_while_held
    assert "country/ETH" not in loaded[0].labels
    assert graph.deadlines == reads
    assert store._cache.get((frame_ref.spec_id, frame_ref.content_version)) is None


class _SlowRowReadGraph(FakeGraphReader):
    """A graph whose first read of the frame's rows moves the store's clock on (`advance`),
    and which records each read's dcids, its deadline and the store's clock once it answers."""

    def __init__(self, *, clock: Callable[[], float], advance: Callable[[], None], **kwargs):
        super().__init__(**kwargs)
        self._clock = clock
        self._advance = advance
        self.sent: list[tuple[tuple[str, ...], float, float]] = []

    def node_arcs_many(self, dcids, *, properties, individual_probe_budget=None, deadline=None):
        dcids = tuple(dcids)
        assert deadline is not None
        if "country/ETH" in dcids and not any("country/ETH" in sent for sent, _, _ in self.sent):
            self._advance()
        self.sent.append((dcids, deadline, self._clock()))
        return super().node_arcs_many(
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )


def test_a_description_label_read_run_on_the_loads_thread_takes_its_share_when_it_starts(
    monkeypatch,
):
    """A description label read still queued when the frame's row read ends runs on the load's
    thread, and its deadline is a share of the time left then: a row read that took 15 s of a
    29 s load leaves it a third of the 14 s that remain, where a deadline taken when the load
    began would already have passed."""
    offset = [0.0]

    def clock() -> float:
        return time.monotonic() + offset[0]

    def advance() -> None:
        offset[0] += 15.0

    monkeypatch.setattr(frame_store, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(frames_labels, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(frames_cache, "time", SimpleNamespace(monotonic=clock))
    # A pool whose one worker is held, so the description read stays queued.
    busy = ThreadPoolExecutor(max_workers=1)
    held = threading.Event()
    busy.submit(held.wait, 30)
    monkeypatch.setattr(frames_labels, "DESCRIPTION_LABEL_POOL", busy)
    store, frame_ref, _, _ = computed_frame_store(
        rows=_summed_rows(["country/ETH"]), steps=_joined_sums_steps()
    )
    graph = _SlowRowReadGraph(clock=clock, advance=advance, labels={"country/ETH": "Ethiopia"})
    store._deps.graph = cast("Any", graph)

    try:
        with frame_reads_bounded_by(timeout_seconds=30):
            store.load(frame_ref=frame_ref)
    finally:
        held.set()
        busy.shutdown(wait=True)

    (rows,) = [(deadline, sent) for dcids, deadline, sent in graph.sent if "country/ETH" in dcids]
    (described,) = [
        (deadline, sent) for dcids, deadline, sent in graph.sent if _SUMMED_AID[0] in dcids
    ]
    load_deadline, rows_answered = rows
    deadline, sent = described
    assert sent >= rows_answered
    assert load_deadline - rows_answered == pytest.approx(14, abs=0.5)
    assert deadline == pytest.approx(sent + (load_deadline - sent) / 3, abs=0.5)


def test_a_described_provenance_past_the_row_cap_is_named_by_the_frame_read():
    """A provenance cell a card's description names that falls past the frame's label cap is
    named with the frame's provenances."""
    countries = [f"country/R{n:03d}" for n in range(refs.LABEL_RESOLUTION_CAP)]
    rows = _summed_rows(countries)
    rows.append(["dcid:ops_joined", "country/ETH", "2015", 1.0, "USDollar", "provenance/Late"])
    store, frame_ref, _, reader = computed_frame_store(
        rows=rows,
        steps=_joined_sums_steps(),
        graph_labels={"provenance/Late": "Late source"},
    )
    assert reader.record is not None
    reader.record = reader.record.model_copy(
        update={"caveats": [CaveatFact(kind="coverage_gap", entities=["provenance/Late"])]}
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels.get("provenance/Late") == "Late source"


@pytest.mark.parametrize(
    ("raise_for", "unread", "logged"),
    [
        (frozenset({"dc/a"}), frozenset(), 3),
        (frozenset(), frozenset({"dc/b"}), 1),
        (frozenset(), frozenset(), 0),
    ],
    ids=["raised", "left-unread", "answered"],
)
def test_a_description_label_read_logs_the_refs_it_leaves_unread(
    caplog, raise_for: frozenset[str], unread: frozenset[str], logged: int
):
    """The description label read logs as `label_unread` the number of refs it returns as
    unread: every ref when the read raises, else those the graph left unconfirmed."""
    fake = FakeGraphReader(labels={"dc/a": "A", "dc/b": "B", "dc/c": "C"}, raise_for=raise_for)
    fake.unread = unread

    with caplog.at_level(logging.INFO, logger="dfo_apis.presentation.frames"):
        _, returned = frames_labels.described_labels(
            cast("Any", fake), ["dc/a", "dc/b", "dc/c"], time.monotonic() + 5
        )

    [record] = [r for r in caplog.records if r.name.startswith("dfo_apis.presentation.frames.")]
    assert len(returned) == logged
    assert record.__dict__["label_unread"] == logged


def test_a_description_label_read_probes_within_its_share_of_the_probe_pool(monkeypatch):
    """A description label read takes the probe slots free when it starts, two slots for each
    probe its budget allows, one per backend, so description reads never hold more than
    `_DESCRIPTION_PROBE_SLOTS` of the graph client's probe pool however many run at once: a
    read while another holds every slot sends no probe."""
    monkeypatch.setattr(
        frames_labels,
        "DESCRIPTION_PROBES",
        frames_labels.ProbeSlots(frames_labels.DESCRIPTION_PROBE_SLOTS),
    )
    fake = FakeGraphReader()
    graph = cast("Any", fake)

    frames_labels.described_labels(graph, ["dc/a"], time.monotonic() + 5)
    with frames_labels.DESCRIPTION_PROBES.budget():
        frames_labels.described_labels(graph, ["dc/a"], time.monotonic() + 5)
    frames_labels.described_labels(graph, ["dc/a"], time.monotonic() + 5)

    full = frames_labels.DESCRIPTION_PROBE_SLOTS // frames_labels.GRAPH_BACKENDS
    assert fake.probe_budgets == [full, 0, full]


STEPS_WITHOUT_STAT_VAR: list[dict[str, object]] = [
    _RETRIEVE_AID,
    _RETRIEVE_INCOME,
    {"id": "s3", "op": "quotient", "inputs": {"numerator": "s1", "denominator": "s2"}},
]


@pytest.mark.parametrize(
    ("cap", "graph_refs", "expected_labels"),
    [
        pytest.param(
            None,
            ("Count_Person", "country/ETH", "USDollar"),
            {
                "dcid:Count_Person": "Total population",
                f"dcid:{_FAMILY_ON_A_SIDE}": "Education",
                "country/ETH": "Ethiopia",
                "dcid:ops_sum": _SUM_LABEL,
                "dcid:ops_quotient": QUOTIENT_LABEL,
            },
            id="every-side-labelled",
        ),
        pytest.param(
            2,
            ("Count_Person", "USDollar"),
            {
                "dcid:Count_Person": "Total population",
                f"dcid:{_FAMILY_ON_A_SIDE}": "Education",
                "dcid:ops_sum": _SUM_LABEL,
                "dcid:ops_quotient": QUOTIENT_LABEL,
            },
            id="side-refs-precede-column-refs-under-the-cap",
        ),
    ],
)
@pytest.mark.parametrize(
    "steps",
    [None, STEPS_WITHOUT_STAT_VAR],
    ids=["no-steps", "steps-naming-no-variable"],
)
def test_load_words_a_variable_no_step_names_from_its_composed_entry(
    monkeypatch, cap, graph_refs, expected_labels, steps
):
    """A record whose steps name no variable, or that holds none, words each composed entry
    from its sides. The sides join the label read ahead of the column refs, a family ref on a
    side takes its stored definition, and a variable an entry names is left out of the read."""
    if cap is not None:
        monkeypatch.setattr(refs, "LABEL_RESOLUTION_CAP", cap)
    store, frame_ref, graph, _ = computed_frame_store(
        rows=COMPOSED_ROWS, composed=[SUM_ENTRY, QUOTIENT_ENTRY], steps=steps
    )

    resolved = store.load(frame_ref=frame_ref)

    assert graph.node_arcs_many_calls[0] == graph_refs
    assert resolved.labels == expected_labels


_STORED_COMPOSED: list[object] = [
    {
        "stat_var": "dcid:ops_sum",
        "relation": "sum",
        "first": [f"dcid:{_FAMILY_ON_A_SIDE}"],
        "second": ["dcid:Count_Person"],
    },
    {
        "stat_var": "dcid:ops_quotient",
        "relation": "quotient",
        "first": ["dcid:ops_sum"],
        "second": ["dcid:Count_Person"],
    },
]


@pytest.mark.parametrize(
    ("stored_composed", "expected"),
    [
        pytest.param(
            _STORED_COMPOSED,
            {"dcid:ops_sum": _SUM_LABEL, "dcid:ops_quotient": QUOTIENT_LABEL},
            id="stored-lineage-names-them",
        ),
        pytest.param([{"stat_var": "dcid:ops_sum"}], {}, id="unreadable-lineage-keeps-refs"),
    ],
)
def test_a_version_with_no_record_names_its_composed_variables_from_its_stored_lineage(
    stored_composed, expected
):
    """A computed version that holds no record yet, as before the backfill describes it or
    after its publish could not, words its composed variables from the list its stored lineage
    holds, as its record would. A list that does not read keeps the refs and loads."""
    store, frame_ref, _, reader = computed_frame_store(
        rows=COMPOSED_ROWS, stored_composed=stored_composed
    )
    reader.record = None

    labels = store.load(frame_ref=frame_ref).labels

    assert {ref: labels[ref] for ref in ("dcid:ops_sum", "dcid:ops_quotient") if ref in labels} == (
        expected
    )


def test_load_words_a_composed_entry_from_bare_refs_when_the_graph_read_fails():
    """A failed graph read leaves the graph side as its bare dcid and the load uncached, so
    the next load reads again."""
    store, frame_ref, graph, _ = computed_frame_store(
        rows=COMPOSED_ROWS, composed=[SUM_ENTRY], raise_for=frozenset({"Count_Person"})
    )

    labels = store.load(frame_ref=frame_ref).labels
    store.load(frame_ref=frame_ref)

    assert labels["dcid:ops_sum"] == "Education plus Count_Person"
    assert sum("Count_Person" in call for call in graph.node_arcs_many_calls) == 2


def test_load_leaves_a_variable_no_step_and_no_entry_names_with_its_ref():
    """An entry whose relation has no wording, and a variable the record does not name, keep
    their refs."""
    store, frame_ref, _, _ = computed_frame_store(
        rows=COMPOSED_ROWS,
        composed=[SUM_ENTRY.model_copy(update={"relation": "product"})],
        steps=STEPS_WITHOUT_STAT_VAR,
    )

    labels = store.load(frame_ref=frame_ref).labels

    assert "dcid:ops_sum" not in labels
    assert "dcid:ops_quotient" not in labels


_LONG_LABELS = {"LongA": "A" * 150, "LongB": "B" * 150, "GDP": "Nominal GDP", "Longer": "B" * 250}


@pytest.mark.parametrize(
    ("composed", "steps", "expected"),
    [
        pytest.param(
            [
                ComposedVariable(
                    variable="ops_a", relation="quotient", first=["LongA"], second=["LongB"]
                )
            ],
            None,
            "A" * 97 + " per " + "B" * 98,
            id="two-long-sides-take-half-each",
        ),
        pytest.param(
            [
                ComposedVariable(
                    variable="ops_a", relation="quotient", first=["GDP"], second=["Longer"]
                )
            ],
            None,
            "Nominal GDP per " + "B" * 184,
            id="a-short-side-keeps-its-text",
        ),
        pytest.param(
            None,
            [
                {"id": "s1", "op": "retrieve", "input": _version_input("A" * 150, "1")},
                {"id": "s2", "op": "retrieve", "input": _version_input("B" * 150, "2")},
                {
                    "id": "s3",
                    "op": "quotient",
                    "inputs": {"numerator": "s1", "denominator": "s2"},
                    "stat_var": "ops_a",
                },
            ],
            "A" * 97 + " per " + "B" * 98,
            id="a-step-name-of-two-long-sides-takes-half-each",
        ),
    ],
)
def test_load_keeps_both_sides_of_a_long_name_within_label_max(composed, steps, expected):
    """A name of two sides shortens the longer sides to fit `LABEL_MAX`, so both sides and the
    word between them stay."""
    rows: list[list[object]] = [["dcid:ops_a", "country/ETH", "2015", 1.0, None, None]]
    store, frame_ref, _, _ = computed_frame_store(
        rows=rows, composed=composed, steps=steps, graph_labels=_LONG_LABELS
    )

    label = store.load(frame_ref=frame_ref).labels["dcid:ops_a"]

    assert label == expected
    assert len(label) <= LABEL_MAX


def test_load_names_a_variable_once_a_record_written_after_the_first_load_arrives(
    bind_catalogue,
):
    """A frame cached before its record existed takes the step names on the load that reads
    the record. That load alone re-reads the frame's labels, in one read stamped with the
    generation and build it runs under; a cache hit around it reads no labels."""
    rows: list[list[object]] = [["dcid:ops_per_income", "country/ETH", "2015", 1.0, None, None]]
    steps: list[dict[str, object]] = [
        *STEPS_WITHOUT_STAT_VAR[:2],
        {**STEPS_WITHOUT_STAT_VAR[2], "stat_var": "ops_per_income"},
    ]
    generation = FakeGeneration(token="gen-1")
    clock = Clock()
    store, frame_ref, graph, reader = computed_frame_store(
        rows=rows, steps=steps, generation=generation, clock=clock
    )
    record, reader.record = reader.record, None

    def label_reads() -> int:
        return sum(properties == ("name",) for _, properties, _ in graph.node_arcs_many_requests)

    bind_catalogue(FakeCatalogue(build_id="build-1"))
    first = store.load(frame_ref=frame_ref)
    before_record = label_reads()
    store.load(frame_ref=frame_ref)
    reads_without_record = label_reads() - before_record

    generation.advance("gen-2")
    bind_catalogue(FakeCatalogue(build_id="build-2"))
    reader.record = record
    clock.pass_recheck()
    second = store.load(frame_ref=frame_ref)
    reads_on_arrival = label_reads() - before_record

    cached = store.load(frame_ref=frame_ref)

    assert "dcid:ops_per_income" not in first.labels
    release_id = current_release().release_id
    assert (first.graph_generation, first.catalogue_build) == ("gen-1", f"build-1@{release_id}")
    assert second.labels["dcid:ops_per_income"] == (
        "Gross ODA disbursements per gross national income"
    )
    assert second.labels["country/ETH"] == "Ethiopia"
    assert (second.graph_generation, second.catalogue_build) == ("gen-2", f"build-2@{release_id}")
    assert (reads_without_record, reads_on_arrival) == (0, 1)
    assert label_reads() - before_record == 1
    assert cached == second


# -- load(): family-ref labels ----------------------------------------------


def _family_ref_frame_ref(*, spec_id: str = "spec_" + "e" * 32) -> FrameRef:
    return FrameRef(spec_id=spec_id, content_version="cv_" + "f" * 32)


def _family_ref_rows(*, family_spec_id: str) -> tuple[dict[str, object], ...]:
    """Build a collapsed row with no role column."""
    return (
        {
            "stat_var": f"dcid:{family_spec_id}",
            "time_period": "2020",
            "value": 1_361_983_900.0,
            "provenance": "src_oecd_dac",
        },
    )


@dataclass
class FakeSpecReader:
    """Record batched definition reads, the label read, and optionally raise for quarantined
    IDs or an unavailable registry. `served` holds the served ids bound to a posted id, newest
    first. `unavailable` fails the batched read, and `definition_error` is raised by the single
    reads, the served-id read the revocation scope makes among them."""

    definitions: dict[str, StoredDefinition] = field(default_factory=dict)
    served: dict[str, tuple[str, ...]] = field(default_factory=dict)
    quarantined: frozenset[str] = frozenset()
    unavailable: bool = False
    definition_error: Exception | None = None
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def read_definition(
        self, spec_id: str, *, schema_version: int | None = None
    ) -> StoredDefinition | None:
        if self.definition_error is not None:
            raise self.definition_error
        if spec_id in self.quarantined:
            raise IdentityQuarantined(subject_id=spec_id, id_kind="spec")
        return self.definitions.get(spec_id)

    def read_served_spec_ids(self, spec_id: str) -> tuple[str, ...] | None:
        if self.definition_error is not None:
            raise self.definition_error
        served = self.served.get(spec_id, ())
        hit = self.quarantined.intersection((spec_id, *served))
        if hit:
            raise IdentityQuarantined(subject_id=sorted(hit)[0], id_kind="spec")
        return served if spec_id in self.definitions else None

    def read_definitions(self, spec_ids) -> dict[str, StoredDefinition]:
        spec_ids = tuple(spec_ids)
        self.calls.append(spec_ids)
        if self.unavailable:
            raise SpecRegistryUnavailable("spec registry pool borrow timed out")
        hit = self.quarantined.intersection(spec_ids)
        if hit:
            raise IdentityQuarantined(subject_id=sorted(hit)[0], id_kind="spec")
        return {
            spec_id: definition
            for spec_id, definition in self.definitions.items()
            if spec_id in spec_ids
        }


def _stored_definition(*, spec_id: str, slots: list[dict[str, object]]) -> StoredDefinition:
    return StoredDefinition(
        spec_id=spec_id,
        schema_version=1,
        identity={
            "identity_version": "spec1",
            "shape": {"kind": "statvar_schema", "population_type": "developmentFinanceFlow"},
            "slots": slots,
            "entities": {"recipient": ["country/FRA"]},
            "requested_window": {"kind": "all"},
        },
        identity_bytes=b"{}",
        identity_digest="a" * 64,
    )


def _code_index(rows: Sequence[CodeRow]) -> CodeIndex:
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="test",
            code_counts={},
            statvar_shape_counts={},
            content_hash="test",
        ),
        declarations=(),
        codes=rows,
        statvars=(),
    )


_EDUCATION_ROW = CodeRow(
    dcid="CRSPurposeCode11220",
    code_system="crsPurpose",
    code="11220",
    label="Education",
    synonyms=(),
    parent=None,
)
_ODA_GRANTS_ROW = CodeRow(
    dcid="CRSTypeOfFlow10",
    code_system="crsTypeOfFlow",
    code="10",
    label="ODA Grants",
    synonyms=(),
    parent=None,
)


def test_load_labels_a_family_ref_from_the_stored_definition_through_the_code_index():
    """A collapsed family label joins the bound slot labels from the code index."""
    family_spec_id = "spec_" + "c" * 32
    frame_ref = _family_ref_frame_ref()
    data = json.dumps(
        build_frame_doc(role_keys=(), rows=_family_ref_rows(family_spec_id=family_spec_id))
    ).encode()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    spec_reader = FakeSpecReader(
        definitions={
            family_spec_id: _stored_definition(
                spec_id=family_spec_id,
                slots=[
                    {
                        "property": "crsPurpose",
                        "binding": {"state": "value", "ref": "CRSPurposeCode11220"},
                    },
                    {
                        "property": "crsTypeOfFlow",
                        "binding": {"state": "value", "ref": "CRSTypeOfFlow10"},
                    },
                ],
            )
        }
    )
    graph = FakeGraphReader()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        spec_reader=spec_reader,
        code_index=_code_index([_EDUCATION_ROW, _ODA_GRANTS_ROW]),
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels == {f"dcid:{family_spec_id}": "Education, ODA Grants"}
    assert spec_reader.calls == [(family_spec_id,)]
    # No graph node names a family, so the graph reads only the frame's other ref, its
    # provenance column, which the name read names.
    assert graph.node_arcs_many_calls == []
    assert [dcids for dcids, _, _ in graph.node_arc_targets_many_requests] == [("src_oecd_dac",)]


def test_load_labels_a_family_ref_on_a_published_ops_frame():
    """Family labels do not depend on the frame ID prefix."""
    family_spec_id = "spec_" + "d" * 32
    frame_ref = _published_ops_frame_ref()
    data = json.dumps(
        build_frame_doc(role_keys=(), rows=_family_ref_rows(family_spec_id=family_spec_id))
    ).encode()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    spec_reader = FakeSpecReader(
        definitions={
            family_spec_id: _stored_definition(
                spec_id=family_spec_id,
                slots=[
                    {
                        "property": "crsPurpose",
                        "binding": {"state": "value", "ref": "CRSPurposeCode11220"},
                    }
                ],
            )
        }
    )
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        spec_reader=spec_reader,
        code_index=_code_index([_EDUCATION_ROW]),
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels == {f"dcid:{family_spec_id}": "Education"}


def test_load_family_ref_falls_back_to_the_raw_ref_when_the_spec_id_is_unknown():
    """An unknown family ID stays unlabeled without failing the load."""
    family_spec_id = "spec_" + "9" * 32
    frame_ref = _family_ref_frame_ref()
    data = json.dumps(
        build_frame_doc(role_keys=(), rows=_family_ref_rows(family_spec_id=family_spec_id))
    ).encode()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        spec_reader=FakeSpecReader(),
        code_index=_code_index([_EDUCATION_ROW]),
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels == {}


def test_load_family_ref_falls_back_when_no_spec_reader_is_configured():
    """Without a spec reader, family refs remain unlabeled."""
    family_spec_id = "spec_" + "8" * 32
    frame_ref = _family_ref_frame_ref()
    data = json.dumps(
        build_frame_doc(role_keys=(), rows=_family_ref_rows(family_spec_id=family_spec_id))
    ).encode()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels == {}


def test_load_family_ref_falls_back_when_the_spec_id_is_quarantined():
    family_spec_id = "spec_" + "7" * 32
    frame_ref = _family_ref_frame_ref()
    data = json.dumps(
        build_frame_doc(role_keys=(), rows=_family_ref_rows(family_spec_id=family_spec_id))
    ).encode()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        spec_reader=FakeSpecReader(quarantined=frozenset({family_spec_id})),
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels == {}


def test_load_labels_a_family_ref_and_a_graph_ref_from_the_same_frame_independently():
    """A graph batch failure does not affect separately resolved family labels."""
    family_spec_id = "spec_" + "6" * 32
    frame_ref = _family_ref_frame_ref()
    rows = (
        {
            "stat_var": f"dcid:{family_spec_id}",
            "recipient": "country/FRA",
            "time_period": "2020",
            "value": 1_361_983_900.0,
            "provenance": "src_oecd_dac",
        },
    )
    data = json.dumps(build_frame_doc(role_keys=("recipient",), rows=rows)).encode()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    spec_reader = FakeSpecReader(
        definitions={
            family_spec_id: _stored_definition(
                spec_id=family_spec_id,
                slots=[
                    {
                        "property": "crsPurpose",
                        "binding": {"state": "value", "ref": "CRSPurposeCode11220"},
                    }
                ],
            )
        }
    )
    graph = FakeGraphReader(raise_for=frozenset({"country/FRA"}))
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        spec_reader=spec_reader,
        code_index=_code_index([_EDUCATION_ROW]),
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.labels == {f"dcid:{family_spec_id}": "Education"}


# -- load(): refusals -----------------------------------------------------


def test_load_resolves_a_published_ops_frame():
    """A published `ops_`/`ocv_` frame resolves through the normal load path."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.frame_ref == frame_ref
    assert resolved.frame["frame_version"] == "frame1"


def _citing_graph() -> FakeGraphReader:
    """A graph holding the fixture frame's `src_oecd_dac` provenance and its licence."""
    return FakeGraphReader(
        arcs={
            "src_oecd_dac": {
                "typeOf": ("Provenance",),
                "name": ("OECD Creditor Reporting System",),
                "url": ("https://example.org/crs",),
                "licenseType": ("license/cc_by_4",),
            },
            "license/cc_by_4": {"name": ("CC BY 4.0",)},
        }
    )


_OECD_CITATION = {
    "text": citation_line(retrieved=_NOW.date(), sources=["OECD Creditor Reporting System"]),
    "sources": [
        {
            "ref": "src_oecd_dac",
            "label": "OECD Creditor Reporting System",
            "processing_level": None,
            "license": "CC BY 4.0",
            "license_type": "license/cc_by_4",
            "license_url": None,
            "url": "https://example.org/crs",
            "source": None,
            "data_commons": None,
            "documentation": {
                "publisher": None,
                "description": None,
                "source_data_url": None,
                "attribution": None,
                "update_cadence": None,
                "last_update": None,
                "years_covered": None,
                "granularity": None,
                "currencies": [],
                "transformation_log": [],
                "version_history": [],
            },
        }
    ],
}


def _served(citation: Mapping[str, Any]) -> dict[str, Any]:
    """`citation` as a served manifest carries it: each source's `licence`, `licence_type` and
    `licence_url` beside the stored `license*` members, with the same values."""
    return {
        **citation,
        "sources": [
            {
                **source,
                "licence": source["license"],
                "licence_type": source["license_type"],
                "licence_url": source["license_url"],
            }
            for source in citation["sources"]
        ],
    }


_OPS_CITATION = {
    **_OECD_CITATION,
    "text": citation_line(
        retrieved=_NOW.date(), sources=["OECD Creditor Reporting System"], processed=True
    ),
}
"""`_OECD_CITATION` as a computed version cites it, as processed by the DFO."""


def test_load_cites_the_distinct_upstream_provenances_of_a_published_ops_frame():
    """Nine rows sharing one provenance ref give one cited source, beside the lineage body."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=_citing_graph())

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.manifest == {
        **version_document(_version(frame_ref)),
        "citation": _served(_OPS_CITATION),
    }


def test_load_cites_a_composite_ops_frame_by_its_component_tables():
    """An ops frame keeping a composite's provenance cites the composite's component table,
    as a version of the composite does, and reads no node for the composite, which the graph
    does not hold."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    rows = [{**row, "provenance": DAC2A_BILATERAL} for row in malaria_ethiopia_rows()]
    data = json.dumps(build_frame_doc(role_keys=("recipient",), rows=rows)).encode("utf-8")
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots.locations[(frame_ref.spec_id, frame_ref.content_version)] = [
        _location(digest=digest, tier=Tier.working.value)
    ]
    (table,) = {recipe.dataset for recipe in DECLARED_COMPOSITES[DAC2A_BILATERAL].components}
    graph = FakeGraphReader(arcs={table: {"typeOf": ("Provenance",), "name": ("OECD DAC2a",)}})

    resolved = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph).load(
        frame_ref=frame_ref
    )

    citation = cast("Mapping[str, Any]", resolved.manifest["citation"])
    assert [(source["ref"], source["label"]) for source in citation["sources"]] == [
        (table, "OECD DAC2a")
    ]


def test_load_caches_an_ops_frame_s_citation_with_the_frame():
    """A cache hit serves the citation without reading the graph again."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    graph = _citing_graph()
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)
    store.load(frame_ref=frame_ref)
    reads_after_first_load = graph.calls

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.manifest["citation"] == _served(_OPS_CITATION)
    assert graph.calls == reads_after_first_load


def test_load_leaves_an_ops_citation_out_when_the_graph_fails_and_reads_it_next_load(caplog):
    """A failed citation read is logged, still loads the frame, and is not cached in place of one."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    graph = _citing_graph()
    graph.raise_for = frozenset({"src_oecd_dac"})
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    with caplog.at_level(logging.WARNING, logger="dfo_apis.presentation.frames"):
        first = store.load(frame_ref=frame_ref)
    graph.raise_for = frozenset()
    second = store.load(frame_ref=frame_ref)

    [record] = [r for r in caplog.records if r.name.startswith("dfo_apis.presentation.frames.")]
    assert record.levelno == logging.WARNING
    assert record.exc_info is not None
    assert frame_ref.spec_id in record.getMessage()
    assert frame_ref.content_version in record.getMessage()
    assert "citation" not in first.manifest
    assert second.manifest["citation"] == _served(_OPS_CITATION)


class _FailingOnceDescriptionReader:
    """Raises `raise_first()` on its first read and returns `record` after."""

    def __init__(self, record: DescriptionRecord, *, raise_first: Callable[[], None]) -> None:
        self.record = record
        self.raise_first = raise_first
        self.reads = 0

    def read_description(self, *, id: str, content_version: str) -> DescriptionRecord | None:
        self.reads += 1
        if self.reads == 1:
            self.raise_first()
        return self.record


def _store_unavailable() -> None:
    raise DatasetsStoreUnavailable("reading description failed", sqlstate="08006")


def _invalid_stored_record() -> None:
    DescriptionRecord.model_validate({"schema_version": 2})


_LEDGER = "provenance/Ledger"


# A code index whose one dataset, the ledger, declares overlapping accounts among its members.
class _LedgerIndex:
    """The shared code index, with `_LEDGER` as its one dataset, whose members report
    overlapping accounts from the North and South provenances."""

    datasets: Final = {_LEDGER: SimpleNamespace(members_report_overlapping_accounts=True)}

    @staticmethod
    def provenances_of(dataset: str) -> tuple[str, ...]:
        return ("provenance/North", "provenance/South") if dataset == _LEDGER else ()

    def __getattr__(self, name: str) -> object:
        return getattr(get_index(), name)


_LEDGER_INDEX = cast("CodeIndex", _LedgerIndex())


_COMBINED_TWO = {
    "code": "reporters_combined",
    "severity": "warn",
    "message": "x",
    "reporting_organisation_count": 2,
}


@pytest.mark.parametrize(
    ("warnings", "caveats"),
    [
        pytest.param(
            [_COMBINED_TWO], [CaveatFact(kind="reporters_combined", count=2)], id="combined"
        ),
        pytest.param(
            [{"code": "reporters_summed", "severity": "warn", "message": "x"}],
            [],
            id="summed",
        ),
        pytest.param([], [], id="none"),
    ],
)
def test_a_dataset_record_s_combined_caveat_is_the_one_its_stored_warnings_give(
    warnings: list[dict], caveats: list[CaveatFact]
):
    """The version record beside a card's frame states the `reporters_combined` caveat its
    version's stored warnings give, as the description door does
    (`description_record.served_record`), whatever the frame's cells name. A card counts its
    drawn rows under the code index's overlap policy whatever the version's trace names
    (`ResolvedFrame.overlapping_reporters`)."""
    frame_ref = malaria_ethiopia_frame_ref()
    rows = [
        {**row, "reporting_organisation": reporter}
        for row, reporter in zip(
            malaria_ethiopia_rows(),
            ["provenance/North", "provenance/South", "provenance/Elsewhere"] * 3,
            strict=True,
        )
    ]
    artifacts = _FakeArtifactStore()
    data = json.dumps(build_frame_doc(role_keys=("recipient",), rows=rows)).encode("utf-8")
    digest = artifacts.seed(tier=Tier.working, data=data)
    version = _version(frame_ref)
    version = replace(version, facts=replace(version.facts, trace={}, warnings=warnings))
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): version},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    stored = _computed_record(_published_ops_frame_ref()).model_copy(
        update={
            "id": frame_ref.spec_id,
            "content_version": frame_ref.content_version,
            "computed": None,
            "basis": "mint",
            "caveats": [],
        }
    )
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=FakeGraphReader(labels={}),
        description_reader=RecordReader(stored),
        code_index=_LEDGER_INDEX,
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.description_record is not None
    assert resolved.description_record.caveats == caveats
    assert resolved.overlapping_reporters == {"provenance/North", "provenance/South"}


@pytest.mark.parametrize(
    ("first", "then", "caveats"),
    [
        pytest.param(
            [], [_COMBINED_TWO], [CaveatFact(kind="reporters_combined", count=2)], id="added"
        ),
        pytest.param([_COMBINED_TWO], [], [], id="removed"),
    ],
)
def test_a_cached_frame_s_record_follows_its_version_s_stored_warnings(
    first: list[dict], then: list[dict], caveats: list[CaveatFact]
):
    """A backfill writes a version's warnings after a card loaded and cached its frame. The
    next load states the caveat the version's warnings give now, from the cached record and
    with no frame fetched again."""
    frame_ref = malaria_ethiopia_frame_ref()
    artifacts = _FakeArtifactStore()
    data = json.dumps(
        build_frame_doc(role_keys=("recipient",), rows=malaria_ethiopia_rows())
    ).encode("utf-8")
    digest = artifacts.seed(tier=Tier.working, data=data)
    key = (frame_ref.spec_id, frame_ref.content_version)
    version = _version(frame_ref)
    snapshots = _FakeSnapshotReader(
        versions={key: replace(version, facts=replace(version.facts, warnings=first))},
        locations={key: [_location(digest=digest, tier=Tier.working.value)]},
    )
    stored = _computed_record(_published_ops_frame_ref()).model_copy(
        update={
            "id": frame_ref.spec_id,
            "content_version": frame_ref.content_version,
            "computed": None,
            "basis": "mint",
            "caveats": [],
        }
    )
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=FakeGraphReader(labels={}),
        description_reader=RecordReader(stored),
        code_index=_LEDGER_INDEX,
    )
    store.load(frame_ref=frame_ref)
    snapshots.versions[key] = replace(version, facts=replace(version.facts, warnings=then))

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.description_record is not None
    assert resolved.description_record.caveats == caveats
    assert artifacts.calls.count(("get", Tier.working, digest)) == 1


def test_a_cached_computed_frame_s_record_follows_its_serving_run_row():
    """A run writes a warning row for a computed frame after a card loaded and cached it. The
    next load states the `reporters_combined` caveat and the last step's count the row gives,
    from the cached record, with no frame fetched again. It reads the pair's run warning rows
    alone, never the recipe body, which a cache hit holds no use for."""
    recipes = _FakeRecipeReader()
    store, frame_ref, _, _ = computed_frame_store(
        rows=_ZAMBIA_GROWTH_ROWS,
        columns=[
            "stat_var",
            "observationAbout",
            "time_period",
            "value",
            "unit",
            "measurementMethod",
            "provenance",
        ],
        steps=[
            {"id": "s1", "op": "retrieve", "input": _version_input("Gross saving", "5")},
            {"id": "s2", "op": "growth", "input": "s1", "stat_var": "ops_growth"},
        ],
        recipe_reader=recipes,
    )
    recipes.put(frame_ref, anchor=None)
    first = store.load(frame_ref=frame_ref)
    assert first.description_record is not None
    assert first.description_record.caveats == []
    recipes.run_warnings[(frame_ref.spec_id, frame_ref.content_version)] = [
        RunWarnings(
            policy_key=overlap_policy_key(frozenset()),
            overlapping_reporters=frozenset(),
            summed_reporters=frozenset(),
            warnings=(_COMBINED_TWO,),
        )
    ]
    recipe_reads, warning_reads = recipes.reads, recipes.warning_reads

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.description_record is not None
    assert resolved.description_record.caveats == [CaveatFact(kind="reporters_combined", count=2)]
    assert [step.reporters_combined for step in resolved.description_record.steps or []] == [
        MISSING,
        2,
    ]
    assert (recipes.reads, recipes.warning_reads) == (recipe_reads, warning_reads + 1)


def test_an_unsettled_card_with_a_reporter_warning_keeps_its_words_through_a_recheck():
    """A computed frame whose record holds `steps: null` is read again once the recheck wait
    passes. Its run row warns `reporters_combined`, which the load states on the way out; the
    cache holds the stored record, so the record read again is unchanged and the load re-reads
    no label, citation or anchor."""
    clock = Clock()
    recipes = _FakeRecipeReader()
    store, frame_ref, graph, _ = computed_frame_store(
        rows=_ZAMBIA_GROWTH_ROWS,
        columns=[
            "stat_var",
            "observationAbout",
            "time_period",
            "value",
            "unit",
            "measurementMethod",
            "provenance",
        ],
        steps=None,
        clock=clock,
        recipe_reader=recipes,
    )
    recipes.put(frame_ref, anchor=None)
    recipes.run_warnings[(frame_ref.spec_id, frame_ref.content_version)] = [
        RunWarnings(
            policy_key=overlap_policy_key(frozenset()),
            overlapping_reporters=frozenset(),
            summed_reporters=frozenset(),
            warnings=(_COMBINED_TWO,),
        )
    ]
    first = store.load(frame_ref=frame_ref)
    reads = (graph.calls, list(graph.node_arcs_many_calls), recipes.warning_reads)
    clock.pass_recheck()

    again = store.load(frame_ref=frame_ref)

    assert first.description_record is not None and again.description_record is not None
    assert again.description_record.caveats == [CaveatFact(kind="reporters_combined", count=2)]
    assert (graph.calls, graph.node_arcs_many_calls) == reads[:2]
    assert recipes.warning_reads > reads[2]


_SUMMED_WARNING = {"code": "reporters_summed", "severity": "warn", "message": "summed"}


def test_a_computed_record_keeps_the_step_its_run_flagged_summed():
    """A share of a filter over a root whose version summed reporters: the run flagged the
    retrieve step, and the warning names no step, so a read keeps that flag and its caveat
    rather than moving them to the last step."""
    record = _computed_record(_published_ops_frame_ref()).model_copy(
        update={
            "schema_version": 4,
            "steps": _steps(
                {
                    "id": "s1",
                    "op": "retrieve",
                    "input": _version_input("Gross saving", "5"),
                    "reporters_summed": True,
                },
                {"id": "s2", "op": "filter", "input": "s1"},
                {"id": "s3", "op": "share_of", "input": "s2"},
            ),
            "caveats": [CaveatFact(kind="reporters_summed", step="s1")],
        }
    )

    served = served_record(record, warnings=[_SUMMED_WARNING])

    assert [step.reporters_summed for step in served.steps or []] == [True, MISSING, MISSING]
    assert served.caveats == [CaveatFact(kind="reporters_summed", step="s1")]


def _steps(*steps: dict[str, object]) -> list[Step]:
    return [Step.model_validate(step) for step in steps]


def _dataset_record(*, steps: list[dict[str, object]], caveats: list[CaveatFact]):
    """A dataset version's record, of schema version 4, holding `steps` and `caveats`."""
    return _computed_record(_published_ops_frame_ref()).model_copy(
        update={
            "computed": None,
            "basis": "mint",
            "schema_version": 4,
            "steps": _steps(*steps),
            "caveats": caveats,
        }
    )


def test_a_record_whose_reporter_caveat_stands_is_served_as_stored():
    """The stored `reporters_summed` caveat leads a projected one, and the warnings hold
    `reporters_summed`, so the read changes nothing and keeps their order."""
    caveats = [
        CaveatFact(kind="reporters_summed", step="s2"),
        CaveatFact(kind="estimated", periods=["2024"]),
    ]
    record = _dataset_record(
        steps=[
            {"id": "s1", "op": "retrieve", "input": _version_input("Gross saving", "5")},
            {"id": "s2", "op": "sum_variables", "input": "s1", "reporters_summed": True},
        ],
        caveats=caveats,
    )

    served = served_record(record, warnings=[_SUMMED_WARNING])

    assert served is record
    assert [caveat.kind for caveat in served.caveats or []] == ["reporters_summed", "estimated"]


def test_a_summed_dataset_record_with_no_sum_step_keeps_its_stored_caveat():
    """No step of the record can carry the flag, so the `reporters_summed` caveat it stores
    stands while the warnings hold that code."""
    caveat = CaveatFact(kind="reporters_summed", step="s1")
    record = _dataset_record(
        steps=[{"id": "s1", "op": "retrieve", "input": _version_input("Gross saving", "5")}],
        caveats=[caveat],
    )

    served = served_record(record, warnings=[_SUMMED_WARNING])

    assert served.caveats == [caveat]


def test_a_computed_record_whose_caveats_are_unknown_still_states_its_step_count():
    """The record's caveats are unknown, so they stay unknown, and its last step states the
    count the warnings give."""
    record = _computed_record(
        _published_ops_frame_ref(),
        steps=[
            {"id": "s1", "op": "retrieve", "input": _version_input("Gross saving", "5")},
            {"id": "s2", "op": "growth", "input": "s1", "stat_var": "ops_growth"},
        ],
    ).model_copy(update={"caveats": None})

    served = served_record(record, warnings=[_COMBINED_TWO])

    assert served.caveats is None
    assert [step.reporters_combined for step in served.steps or []] == [MISSING, 2]


def test_a_failed_record_read_fails_the_load_before_the_frame_is_fetched():
    """A store outage on the record read raises, so no frame loads without the record its
    version holds; the next load reads the record and fetches the frame once."""
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    record = _record_stub()
    reader = _FailingOnceDescriptionReader(record, raise_first=_store_unavailable)
    store = build_store(snapshots=snapshots, artifacts=artifacts, description_reader=reader)

    with pytest.raises(DatasetsStoreUnavailable):
        store.load(frame_ref=frame_ref)
    second = store.load(frame_ref=frame_ref)

    assert second.description_record is record
    assert reader.reads == 2
    assert artifacts.calls.count(("get", Tier.working, digest)) == 1


def test_load_caches_a_frame_with_no_record_when_its_stored_record_fails_validation(caplog):
    """A stored record that fails validation is logged once as an error, and the frame loads
    and is cached with none, since reading it again returns the same record."""
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    record = _record_stub()
    reader = _FailingOnceDescriptionReader(record, raise_first=_invalid_stored_record)
    store = build_store(snapshots=snapshots, artifacts=artifacts, description_reader=reader)

    with caplog.at_level(logging.WARNING, logger="dfo_apis.presentation.frames"):
        first = store.load(frame_ref=frame_ref)
    second = store.load(frame_ref=frame_ref)

    [logged] = [r for r in caplog.records if r.name.startswith("dfo_apis.presentation.frames.")]
    assert logged.levelno == logging.ERROR
    assert frame_ref.spec_id in logged.getMessage()
    assert frame_ref.content_version in logged.getMessage()
    assert first.description_record is None
    assert second is first
    assert reader.reads == 1


def test_a_failed_record_read_on_a_cached_unsettled_frame_fails_the_load_and_keeps_the_cache():
    """A computed record holding `steps: null` is read again once the recheck wait passes. A
    store outage on that read raises without a label read and leaves the cached frame, so the
    next load reads the record again and serves the cached record and composed labels."""
    clock = Clock()
    store, frame_ref, graph, reader = computed_frame_store(
        rows=COMPOSED_ROWS, composed=[SUM_ENTRY, QUOTIENT_ENTRY], clock=clock
    )
    first = store.load(frame_ref=frame_ref)
    label_reads = len(graph.node_arcs_many_calls)
    record = reader.record
    assert record is not None
    failing = _FailingOnceDescriptionReader(record, raise_first=_store_unavailable)
    reader.read_description = failing.read_description

    clock.pass_recheck()
    with pytest.raises(DatasetsStoreUnavailable):
        store.load(frame_ref=frame_ref)
    retried = store.load(frame_ref=frame_ref)

    assert retried is first
    assert retried.labels["dcid:ops_quotient"] == QUOTIENT_LABEL
    assert len(graph.node_arcs_many_calls) == label_reads
    assert failing.reads == 2


@pytest.mark.parametrize(
    ("raised", "cached"),
    [(SourceDocumentNotFound("src_oecd_dac"), True), (GraphReadError("transport"), False)],
    ids=["nothing-to-document", "documentation-read-failed"],
)
def test_load_caches_an_ops_frame_unless_a_documentation_read_failed(
    monkeypatch: pytest.MonkeyPatch, raised: Exception, cached: bool
):
    """A source the graph documents nothing for is a lasting answer and caches; a failed
    documentation read is read again on the first load past the retry wait."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    graph = _citing_graph()
    clock = Clock()
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph, now=clock)

    def read(*_args, **_kwargs):
        raise raised

    monkeypatch.setattr(provenance_doc, "read_provenance_doc", read)
    first = store.load(frame_ref=frame_ref)
    monkeypatch.undo()
    clock.pass_recheck()
    reads_after_first_load = graph.calls
    second = store.load(frame_ref=frame_ref)

    undocumented = json.loads(json.dumps(_OPS_CITATION))
    undocumented["sources"][0]["documentation"] = None
    assert first.manifest["citation"] == _served(undocumented)
    assert (graph.calls == reads_after_first_load) is cached
    assert second.manifest["citation"] == _served(undocumented if cached else _OPS_CITATION)


def thin_spec_fixture() -> tuple[_FakeSnapshotReader, _FakeArtifactStore, FrameRef, dict]:
    """A root frame whose stored citation predates licence types, licence URLs and
    documentation: those three fields are null and its label is the stored one."""
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    thin = json.loads(json.dumps(_OECD_CITATION))
    thin["sources"][0].update(
        label="Stored label", license_type=None, license_url=None, documentation=None
    )
    version = _version(frame_ref)
    snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)] = replace(
        version, facts=replace(version.facts, citation=thin)
    )
    return snapshots, artifacts, frame_ref, thin


_HEALED_THIN_CITATION = {
    **_OECD_CITATION,
    "sources": [{**_OECD_CITATION["sources"][0], "label": "Stored label"}],
}


def documenting_graph() -> FakeGraphReader:
    """`_citing_graph`, with the pipeline's last and next refresh dates on `src_oecd_dac`."""
    graph = _citing_graph()
    graph._arcs["src_oecd_dac"] |= {
        "lastDataRefreshDate": ("2026-10-08",),
        "nextDataRefreshDate": ("2026-12",),
    }
    return graph


@pytest.mark.parametrize(
    "fixture",
    [
        pytest.param(thin_spec_fixture, id="dataset-version"),
        pytest.param(ops_happy_path_fixture, id="computed-version"),
    ],
)
def test_load_carries_what_each_cited_source_s_document_says_and_caches_it(fixture):
    """The citation read documents each source once, and the frame carries the source's last
    download and next release with its cached citation."""
    snapshots, artifacts, frame_ref, _ = fixture()
    graph = documenting_graph()
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    first = store.load(frame_ref=frame_ref)
    reads_after_first_load = graph.calls
    second = store.load(frame_ref=frame_ref)

    assert first.source_documents == {
        "src_oecd_dac": SourceDocumentFacts(
            publisher=None, last_downloaded="2026-10-08", next_release="2026-12"
        )
    }
    assert second is first
    assert graph.calls == reads_after_first_load


def test_load_fills_a_root_frame_s_empty_citation_fields_from_the_graph():
    """A card export cites the stored citation with its null licence type and documentation
    filled live; the stored label stands, and the filled citation caches with the frame."""
    snapshots, artifacts, frame_ref, thin = thin_spec_fixture()
    graph = _citing_graph()
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    first = store.load(frame_ref=frame_ref)
    reads_after_first_load = graph.calls
    second = store.load(frame_ref=frame_ref)

    assert first.manifest["citation"] == _served(_HEALED_THIN_CITATION)
    assert second.manifest["citation"] == _served(_HEALED_THIN_CITATION)
    assert graph.calls == reads_after_first_load
    stored = snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)]
    assert stored.facts.citation == thin


def _full_spec_fixture() -> tuple[_FakeSnapshotReader, _FakeArtifactStore, FrameRef, str]:
    """A root frame whose stored citation sets every field a live read fills, and cites its one
    source at two processing levels."""
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    full = json.loads(json.dumps(_OECD_CITATION))
    source = full["sources"][0]
    source.update(
        license_url="https://example.org/licence",
        source={"ref": "src_oecd", "label": "OECD"},
        data_commons={"id": "dfo", "label": "DFO"},
    )
    full["sources"].append({**source, "processing_level": "derived"})
    version = _version(frame_ref)
    snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)] = replace(
        version, facts=replace(version.facts, citation=full)
    )
    return snapshots, artifacts, frame_ref, digest


def test_a_root_frame_s_full_citation_is_read_only_once_the_frame_holds_a_record():
    """A stored citation with every field set reads nothing while the frame holds no record.
    A record arriving on the cached frame re-runs the citation read, which documents each
    distinct source once, under the call's `citation` phase, so a described card words what
    its document says."""
    snapshots, artifacts, frame_ref, _ = _full_spec_fixture()
    graph = documenting_graph()
    reader = RecordReader(None)
    clock = Clock()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=graph,
        description_reader=reader,
        now=clock,
    )

    undescribed = store.load(frame_ref=frame_ref)
    reads_undescribed = list(_citation_requests(graph))
    reader.record = _record_stub()
    clock.pass_recheck()
    timings = PhaseTimings()
    with collecting(timings):
        described = store.load(frame_ref=frame_ref)

    assert reads_undescribed == []
    assert undescribed.source_documents == {}
    assert {dcids for dcids, _ in _citation_requests(graph)} == {("src_oecd_dac",)}
    assert "citation" in timings.snapshot()
    assert described.source_documents["src_oecd_dac"].next_release == "2026-12"


def test_load_keeps_a_root_frame_s_stored_citation_when_the_read_fails_and_reads_it_next_load():
    snapshots, artifacts, frame_ref, thin = thin_spec_fixture()
    graph = _citing_graph()
    graph.raise_for = frozenset({"src_oecd_dac"})
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    first = store.load(frame_ref=frame_ref)
    graph.raise_for = frozenset()
    second = store.load(frame_ref=frame_ref)

    assert first.manifest["citation"] == _served(thin)
    assert second.manifest["citation"] == _served(_HEALED_THIN_CITATION)


def test_a_failed_documentation_read_caches_the_frame_and_retries_only_the_fill(
    monkeypatch: pytest.MonkeyPatch,
):
    """The labels answer but the documentation read fails: the frame caches with the citation
    that read left, and loads within the retry wait serve it with no citation read. Each load
    past the wait retries only the citation fill, fetching no artifact, until one answers and
    the frame serves from the cache."""
    snapshots, artifacts, frame_ref, _ = thin_spec_fixture()
    graph = _citing_graph()
    clock = Clock()
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph, now=clock)
    read_documentation = provenance_doc.read_provenance_doc
    attempts: list[str] = []

    def failing(*_args, **_kwargs):
        attempts.append("documentation")
        raise GraphReadError("transport")

    monkeypatch.setattr(provenance_doc, "read_provenance_doc", failing)
    first = store.load(frame_ref=frame_ref)
    graph_calls_after_first = graph.calls
    within = [store.load(frame_ref=frame_ref) for _ in range(3)]
    graph_calls_within = graph.calls - graph_calls_after_first
    clock.pass_recheck()
    second = store.load(frame_ref=frame_ref)
    failed_attempts = len(attempts)
    monkeypatch.setattr(provenance_doc, "read_provenance_doc", read_documentation)
    clock.pass_recheck()
    third = store.load(frame_ref=frame_ref)
    graph_calls_after_third = graph.calls
    fourth = store.load(frame_ref=frame_ref)

    assert all(load is first for load in within)
    assert graph_calls_within == 0
    assert first.manifest["citation"] == second.manifest["citation"]
    assert first.manifest["citation"] != _served(_HEALED_THIN_CITATION)
    assert third.manifest["citation"] == fourth.manifest["citation"]
    assert fourth.manifest["citation"] == _served(_HEALED_THIN_CITATION)
    assert failed_attempts == 2
    assert [call for call in artifacts.calls if call[0] == "get"] == artifacts.calls[:1]
    assert graph.calls == graph_calls_after_third


def _two_source_ops_fixture() -> tuple[_FakeSnapshotReader, _FakeArtifactStore, FrameRef]:
    """A published `ops_` frame whose rows carry `src_oecd_dac`, then `src_imf`."""
    frame_ref = _published_ops_frame_ref()
    rows = [
        *malaria_ethiopia_rows(),
        {**malaria_ethiopia_rows()[0], "recipient": "country/KEN", "provenance": "src_imf"},
    ]
    data = json.dumps(build_frame_doc(role_keys=("recipient",), rows=rows)).encode("utf-8")
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    return snapshots, artifacts, frame_ref


def _citation_requests(graph: FakeGraphReader) -> list[tuple[tuple[str, ...], float | None]]:
    """The citation reads `load` sent, told apart from the label read by asking for licences."""
    return [
        (dcids, deadline)
        for dcids, properties, deadline in graph.node_arcs_many_requests
        if "licenseType" in properties
    ]


def test_load_reads_citations_for_capped_refs_and_cites_the_rest_by_ref(monkeypatch):
    """Refs past the cap are never sent to the graph and are cited by their ref alone."""

    monkeypatch.setattr(frames_citations, "CITATION_READ_CAP", 1)
    snapshots, artifacts, frame_ref = _two_source_ops_fixture()
    graph = _citing_graph()
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    resolved = store.load(frame_ref=frame_ref)

    requested = {dcid for dcids, _ in _citation_requests(graph) for dcid in dcids}
    assert "src_oecd_dac" in requested
    assert "src_imf" not in requested
    assert resolved.manifest["citation"] == _served(
        {
            "text": citation_line(
                retrieved=_NOW.date(),
                sources=["OECD Creditor Reporting System", "src_imf"],
                processed=True,
            ),
            "sources": [
                *_OECD_CITATION["sources"],
                {
                    "ref": "src_imf",
                    "label": "src_imf",
                    "processing_level": None,
                    "license": None,
                    "license_type": None,
                    "license_url": None,
                    "url": None,
                    "source": None,
                    "data_commons": None,
                    "documentation": None,
                },
            ],
        }
    )


def test_load_reads_a_root_frame_s_capped_sources_and_keeps_the_rest_as_stored(monkeypatch):
    """A root frame's stored sources past the cap are never read, neither their citation nor
    their documentation, and stand as stored; the sources within it are filled."""

    monkeypatch.setattr(frames_citations, "CITATION_READ_CAP", 1)
    snapshots, artifacts, frame_ref, thin = thin_spec_fixture()
    imf = {**thin["sources"][0], "ref": "src_imf", "label": "src_imf"}
    thin["sources"].append(imf)
    version = snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)]
    snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)] = replace(
        version, facts=replace(version.facts, citation=thin)
    )
    read_documentation = provenance_doc.read_provenance_doc
    documented: list[str] = []

    def recording(graph, dcid, **kwargs):
        documented.append(dcid)
        return read_documentation(graph, dcid, **kwargs)

    monkeypatch.setattr(provenance_doc, "read_provenance_doc", recording)
    graph = _citing_graph()
    store = build_store(snapshots=snapshots, artifacts=artifacts, graph=graph)

    resolved = store.load(frame_ref=frame_ref)

    requested = {dcid for dcids, _ in _citation_requests(graph) for dcid in dcids}
    assert requested == {"src_oecd_dac"}
    assert documented == ["src_oecd_dac"]
    assert resolved.manifest["citation"] == _served(
        {**_HEALED_THIN_CITATION, "sources": [*_HEALED_THIN_CITATION["sources"], imf]}
    )


def test_load_bounds_its_label_and_citation_reads_by_its_read_budget_less_grace():
    """The label read and every citation read carry one absolute deadline, the load's budget
    less its grace."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    graph = _citing_graph()
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=graph, read_budget_seconds=5.0
    )

    before = time.monotonic()
    store.load(frame_ref=frame_ref)
    after = time.monotonic()

    assert _citation_requests(graph)
    assert len(graph.node_arcs_many_requests) > len(_citation_requests(graph))
    deadlines = {deadline for _, _, deadline in graph.node_arcs_many_requests}
    assert len(deadlines) == 1
    [deadline] = deadlines
    assert deadline is not None
    assert before + 4.5 <= deadline <= after + 4.5


def test_load_bounds_its_graph_reads_by_an_earlier_door_deadline():
    """A door deadline earlier than the store's own budget is the one the graph reads carry."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    graph = _citing_graph()
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=graph, read_budget_seconds=30.0
    )

    before = time.monotonic()
    with frame_reads_bounded_by(timeout_seconds=5.0):
        after = time.monotonic()
        store.load(frame_ref=frame_ref)

    deadlines = {deadline for _, _, deadline in graph.node_arcs_many_requests}
    assert len(deadlines) == 1
    [deadline] = deadlines
    assert deadline is not None
    assert before + 4.5 <= deadline <= after + 4.5


def test_load_refuses_an_unpublished_ops_prefixed_spec_id_as_ops_unsupported():
    """An unpublished `ops_` pair returns `ops_unsupported` after one version lookup."""
    snapshots = _FakeSnapshotReader()
    artifacts = _FakeArtifactStore()
    store = build_store(snapshots=snapshots, artifacts=artifacts)
    frame_ref = FrameRef(spec_id="ops_deadbeef", content_version="ocv_deadbeef")

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "ops_unsupported"
    assert "not published" in excinfo.value.detail
    assert snapshots.calls == ["read_version_state"]
    assert artifacts.calls == []


def test_load_refuses_unknown_when_no_version_record_exists():
    store = build_store()
    frame_ref = FrameRef(spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "unknown"


@pytest.mark.parametrize(
    "frame_ref_factory",
    [
        pytest.param(malaria_ethiopia_frame_ref, id="ordinary-frame"),
        pytest.param(
            _published_ops_frame_ref,
            id="published-ops-frame",
        ),
    ],
)
def test_load_refuses_a_revoked_version(frame_ref_factory):
    """A revocation blocks ordinary and published `ops_` frames."""
    frame_ref = frame_ref_factory()
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        revocations={
            (frame_ref.spec_id, frame_ref.content_version): Revocation(
                reason="takedown", revoked_at=_NOW
            )
        },
    )
    store = build_store(snapshots=snapshots)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "revoked"
    assert "takedown" in excinfo.value.detail


def test_load_refuses_a_collapsed_frame_whose_base_version_is_revoked():
    """Revoking the base version also blocks a collapsed version."""
    frame_ref = malaria_ethiopia_frame_ref()
    snapshots = _FakeSnapshotReader(
        versions={
            (frame_ref.spec_id, frame_ref.content_version): _collapsed_version(
                frame_ref, base_content_version="cv_base"
            )
        },
        revocations={
            (frame_ref.spec_id, "cv_base"): Revocation(reason="base-takedown", revoked_at=_NOW)
        },
    )
    store = build_store(snapshots=snapshots)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "revoked"
    assert "base-takedown" in excinfo.value.detail
    # Names the ref the caller actually asked for, not the base version.
    assert repr(frame_ref.content_version) in excinfo.value.detail


def test_load_resolves_a_collapsed_frame_whose_base_version_is_not_revoked():
    """A non-revoked base version remains available."""
    frame_ref = malaria_ethiopia_frame_ref()
    data = _frame_bytes()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={
            (frame_ref.spec_id, frame_ref.content_version): _collapsed_version(
                frame_ref, base_content_version="cv_base"
            )
        },
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.frame_ref == frame_ref


def test_load_refuses_when_no_location_is_servable():
    frame_ref = malaria_ethiopia_frame_ref()
    long_ago = _NOW - timedelta(days=365)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest="sha256:aged-out", tier=Tier.working.value, stored_at=long_ago)
            ]
        },
    )
    store = build_store(snapshots=snapshots)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "expired"


def test_load_refuses_a_published_ops_frame_aged_out_of_the_working_tier():
    """An expired working-tier `ops_` frame returns `expired` when no pinned copy exists."""
    frame_ref = _published_ops_frame_ref()
    long_ago = _NOW - timedelta(days=365)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest="sha256:aged-out", tier=Tier.working.value, stored_at=long_ago)
            ]
        },
    )
    store = build_store(snapshots=snapshots)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "expired"


@pytest.mark.parametrize(
    ("media_type", "rendering"),
    [
        ("text/csv", {"format": "csv"}),
        (CANONICAL_FRAME_MEDIA_TYPE, {"format": "parquet", "bundle": False, "layout": "frame"}),
    ],
    ids=["csv", "requested-parquet"],
)
def test_load_refuses_a_version_holding_no_stored_frame(
    media_type: str, rendering: dict[str, object]
):
    """A requested Parquet file shares the canonical frame's media type and is no frame."""
    frame_ref = malaria_ethiopia_frame_ref()
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(
                    digest="sha256:requested-only",
                    tier=Tier.working.value,
                    media_type=media_type,
                    rendering_key="requested",
                    rendering=rendering,
                )
            ]
        },
    )
    store = build_store(snapshots=snapshots)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "missing_rendering"


def test_load_refuses_on_digest_mismatch():
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    corrupt_artifacts = _FakeArtifactStore(corrupt=frozenset({digest}))
    corrupt_artifacts.objects.update(artifacts.objects)
    store = build_store(snapshots=snapshots, artifacts=corrupt_artifacts)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "digest_mismatch"


def test_load_refuses_expired_when_artifact_bytes_are_gone():
    frame_ref = malaria_ethiopia_frame_ref()
    artifacts = _FakeArtifactStore()  # nothing ever `seed`ed
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest="sha256:never-stored", tier=Tier.working.value)
            ]
        },
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)

    assert excinfo.value.reason == "expired"


# -- Cache: byte-bound eviction --------------------------------------------


def _seed_frame_ref(
    *, snapshots: _FakeSnapshotReader, artifacts: _FakeArtifactStore, spec_suffix: str
) -> FrameRef:
    frame_ref = FrameRef(spec_id=f"spec_{spec_suffix * 32}", content_version="cv_" + "1" * 32)
    digest = artifacts.seed(tier=Tier.working, data=_frame_bytes())
    snapshots.versions[(frame_ref.spec_id, frame_ref.content_version)] = _version(frame_ref)
    snapshots.locations[(frame_ref.spec_id, frame_ref.content_version)] = [
        _location(digest=digest, tier=Tier.working.value)
    ]
    return frame_ref


def test_cache_evicts_oldest_insertion_once_over_the_byte_budget():
    entry_bytes = len(_frame_bytes())
    snapshots = _FakeSnapshotReader()
    artifacts = _FakeArtifactStore()
    ref_a = _seed_frame_ref(snapshots=snapshots, artifacts=artifacts, spec_suffix="a")
    ref_b = _seed_frame_ref(snapshots=snapshots, artifacts=artifacts, spec_suffix="b")

    # A budget under two full entries: loading a second frame must evict
    # the first (oldest-inserted).
    store = LiveFrameStore(
        snapshots=snapshots,
        artifacts=artifacts,
        graph=None,
        reference_writer=FakeReferenceWriter(),
        allowances=None,
        now=lambda: _NOW,
        cache_max_bytes=entry_bytes + entry_bytes // 2,
    )

    store.load(frame_ref=ref_a)
    store.load(frame_ref=ref_b)
    snapshot_calls_before_a_reload = len(snapshots.calls)

    # `ref_a` is evicted, so reloading it reads the version again.
    store.load(frame_ref=ref_a)
    assert len(snapshots.calls) > snapshot_calls_before_a_reload


def test_cache_put_does_not_double_count_bytes_on_a_same_key_overwrite():
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    store = build_store(snapshots=snapshots, artifacts=artifacts)
    cache_key = (frame_ref.spec_id, frame_ref.content_version)
    resolved = store.load(frame_ref=frame_ref)

    # A forced same-key double-put -- e.g. two concurrent resolves of the
    # same frame racing this store's own cache -- must not leave
    # `store._cache._bytes` counting the evicted-by-overwrite prior entry too.
    store._cache.put(
        cache_key,
        CachedFrame(
            size_bytes=1_000,
            resolved=resolved,
            citation_retry_at=None,
            anchor_final=True,
            description_recheck_at=None,
            words_read_at=_NOW,
        ),
        expected=store._cache.get(cache_key),
    )

    assert store._cache._bytes == sum(entry.size_bytes for entry in store._cache._entries.values())


# -- load(): a derived frame's rolling anchor -------------------------------


class _FakeRecipeReader:
    """Holds recipes by frame pair and counts reads, of a recipe in `reads` and of run warning
    rows alone in `warning_reads`."""

    def __init__(self) -> None:
        self.recipes: dict[tuple[str, str], RecipeRecord] = {}
        self.run_warnings: dict[tuple[str, str], list[RunWarnings]] = {}
        self.reads = 0
        self.warning_reads = 0

    def put(
        self,
        frame_ref: FrameRef,
        *,
        anchor: dict[str, object] | None,
        roots: list[dict[str, object]] | None = None,
    ) -> None:
        self.recipes[(frame_ref.spec_id, frame_ref.content_version)] = RecipeRecord(
            spec_id=frame_ref.spec_id,
            content_version=frame_ref.content_version,
            normal_form_hash="rnf_" + "1" * 32,
            replay_key="rpk_" + "2" * 32,
            body={"schema_version": 1, "tree": {}, "roots": roots or [], "anchor": anchor},
        )

    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None:
        self.reads += 1
        return self.recipes.get((spec_id, content_version))

    def read_recipe_with_warnings(
        self, *, spec_id: str, content_version: str
    ) -> tuple[RecipeRecord, list[RunWarnings]] | None:
        recipe = self.read_recipe(spec_id=spec_id, content_version=content_version)
        if recipe is None:
            return None
        return recipe, list(self.run_warnings.get((spec_id, content_version), []))

    def read_run_warnings(self, *, spec_id: str, content_version: str) -> list[RunWarnings]:
        self.warning_reads += 1
        return list(self.run_warnings.get((spec_id, content_version), []))


_CHAD = {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/TCD"}
_MALI = {"stat_var": "dcid:MalariaGrantDisbursements", "recipient": "country/MLI"}
_ANCHOR = {
    "period": "2024",
    "rule": "half1",
    "left_out": [{"root": 0, "coordinates": _CHAD}, {"root": 1, "coordinates": _MALI}],
}


def test_load_attaches_a_derived_frame_s_recipe_anchor_and_labels_its_left_out_series():
    """Chad and Mali are in no row of the frame. The graph names Chad and holds no Mali."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    recipes = _FakeRecipeReader()
    recipes.put(frame_ref, anchor=_ANCHOR)
    graph = FakeGraphReader(labels={"country/ETH": "Ethiopia", "country/TCD": "Chad"})
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=graph, recipe_reader=recipes
    )

    resolved = store.load(frame_ref=frame_ref)

    assert resolved.anchor == RollingAnchor(
        period="2024",
        rule="half1",
        left_out=(
            LeftOutSeries(root=0, coordinates=_CHAD, label="Chad"),
            LeftOutSeries(root=1, coordinates=_MALI, label="country/MLI"),
        ),
    )
    assert "country/TCD" not in resolved.labels


def test_load_keeps_a_label_the_recipe_states_for_a_left_out_series():
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    recipes = _FakeRecipeReader()
    stated = {"root": 0, "coordinates": _CHAD, "label": "Tchad"}
    recipes.put(frame_ref, anchor={**_ANCHOR, "left_out": [stated]})
    graph = FakeGraphReader(labels={"country/TCD": "Chad"})
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=graph, recipe_reader=recipes
    )

    resolved = store.load(frame_ref=frame_ref)

    assert [one.label for one in resolved.anchor.left_out] == ["Tchad"]


@pytest.mark.parametrize(
    ("left_out", "label"),
    [
        pytest.param({"root": 0, "coordinates": _CHAD, "label": None}, "Chad", id="null-label"),
        pytest.param(
            {"root": 0, "coordinates": {"stat_var": "dcid:MalariaGrantDisbursements"}},
            "dcid:MalariaGrantDisbursements",
            id="stat-var-alone",
        ),
        pytest.param({"root": 0, "coordinates": {}}, "", id="empty-coordinates"),
        pytest.param(
            {"root": 0, "coordinates": {"unit": "USD", "provenance": "src_oecd"}},
            "unit=USD, provenance=src_oecd",
            id="coordinates-naming-no-series",
        ),
    ],
)
def test_load_labels_every_stored_left_out_series_whatever_its_coordinates_hold(
    left_out: dict[str, object], label: str
):
    """The recipe store keeps a pair's first recipe, so a load labels what is stored. The
    write routes refuse the last two shapes."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    recipes = _FakeRecipeReader()
    recipes.put(frame_ref, anchor={**_ANCHOR, "left_out": [left_out]})
    graph = FakeGraphReader(labels={"country/TCD": "Chad"})
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=graph, recipe_reader=recipes
    )

    resolved = store.load(frame_ref=frame_ref)

    assert [one.label for one in resolved.anchor.left_out] == [label]


def test_load_caches_the_anchor_with_the_frame():
    """A pair keeps its first recipe, so a cache hit reads neither the recipe nor the graph."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    recipes = _FakeRecipeReader()
    recipes.put(frame_ref, anchor=_ANCHOR)
    graph = FakeGraphReader(labels={"country/TCD": "Chad"})
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=graph, recipe_reader=recipes
    )
    first = store.load(frame_ref=frame_ref)
    recipe_reads, graph_reads = recipes.reads, graph.calls

    second = store.load(frame_ref=frame_ref)

    assert second.anchor == first.anchor
    assert (recipes.reads, graph.calls) == (recipe_reads, graph_reads)


def test_load_reads_the_left_out_labels_again_after_a_failed_graph_read():
    """The frame's own refs are labelled by the first batch, and the anchor's by a second
    batch that fails, so the load serves raw refs and is not cached."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    recipes = _FakeRecipeReader()
    recipes.put(frame_ref, anchor=_ANCHOR)
    graph = FakeGraphReader(labels={"country/TCD": "Chad"}, raise_for=frozenset({"country/TCD"}))
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=graph, recipe_reader=recipes
    )

    failed = store.load(frame_ref=frame_ref)
    graph.raise_for = frozenset()
    retried = store.load(frame_ref=frame_ref)

    assert [one.label for one in failed.anchor.left_out] == ["country/TCD", "country/MLI"]
    assert [one.label for one in retried.anchor.left_out] == ["Chad", "country/MLI"]


@pytest.mark.parametrize(
    ("anchor_recorded", "replay_key"),
    [(True, "rpk_" + "2" * 32), (False, None)],
    ids=["null-anchor", "no-recipe"],
)
def test_a_derived_frame_without_an_anchor_loads_as_it_does_with_no_recipe_reader(
    anchor_recorded, replay_key
):
    """A recipe with a null anchor still names the frame's replay key. A derived frame states
    no rendering, since its recipe row holds its identity."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    recipes = _FakeRecipeReader()
    if anchor_recorded:
        recipes.put(frame_ref, anchor=None)
    plain = build_store(snapshots=snapshots, artifacts=artifacts, graph=_citing_graph())
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=_citing_graph(), recipe_reader=recipes
    )

    loaded = store.load(frame_ref=frame_ref)

    assert loaded == replace(plain.load(frame_ref=frame_ref), replay_key=replay_key)
    assert loaded.rendering is None


def test_a_frame_cached_before_its_recipe_was_written_gains_the_anchor_without_a_refetch():
    """A recipe can be written after its frame is published. The cached bytes are kept."""
    snapshots, artifacts, frame_ref, digest = ops_happy_path_fixture()
    recipes = _FakeRecipeReader()
    store = build_store(snapshots=snapshots, artifacts=artifacts, recipe_reader=recipes)
    before = store.load(frame_ref=frame_ref)
    fetches = artifacts.calls.count(("get", Tier.working, digest))

    recipes.put(frame_ref, anchor={**_ANCHOR, "left_out": []})
    after = store.load(frame_ref=frame_ref)

    assert (before.anchor, after.anchor) == (None, RollingAnchor(period="2024", rule="half1"))
    assert artifacts.calls.count(("get", Tier.working, digest)) == fetches == 1


_WDI_SOURCE = {
    **_OECD_CITATION["sources"][0],
    "ref": "dc/base/WorldDevelopmentIndicators",
    "label": "World Development Indicators",
    "url": "https://example.org/wdi",
}


def _derived_over_cited_roots() -> tuple[
    _FakeSnapshotReader, _FakeArtifactStore, FrameRef, _FakeRecipeReader
]:
    """`_derived_over_a_root`, whose root version cites the frame's `src_oecd_dac` with its
    licence type unset and a WDI source no row of the frame names, and a recipe reader that
    holds no recipe yet."""
    snapshots, artifacts, frame_ref, _, root_ref, _ = _derived_over_a_root()
    oecd = {**_OECD_CITATION["sources"][0], "label": "Stored label", "license_type": None}
    root = snapshots.versions[(root_ref.spec_id, root_ref.content_version)]
    snapshots.versions[(root_ref.spec_id, root_ref.content_version)] = replace(
        root,
        facts=replace(root.facts, citation={"text": "Root text.", "sources": [oecd, _WDI_SOURCE]}),
    )
    return snapshots, artifacts, frame_ref, _FakeRecipeReader()


def _put_recipe_over_the_root(recipes: _FakeRecipeReader, frame_ref: FrameRef) -> None:
    root_ref = malaria_ethiopia_frame_ref()
    pair = {"spec_id": root_ref.spec_id, "content_version": root_ref.content_version}
    recipes.put(frame_ref, anchor=None, roots=[{"dataset": pair, "options": {}}])


def _cited(manifest: Mapping[str, object]) -> list[tuple[str, str, str | None]]:
    citation = cast("Mapping[str, Any]", manifest["citation"])
    return [
        (source["ref"], source["label"], source["license_type"]) for source in citation["sources"]
    ]


def test_load_cites_a_derived_frame_with_its_recipe_roots_sources_filled_from_the_graph():
    """The frame cites its root's two sources, as the derived manifest does, the root's WDI
    source among them though no row names it; the stored label stands and the empty licence
    type is filled from the graph."""
    snapshots, artifacts, frame_ref, recipes = _derived_over_cited_roots()
    _put_recipe_over_the_root(recipes, frame_ref)
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=_citing_graph(), recipe_reader=recipes
    )

    resolved = store.load(frame_ref=frame_ref)

    assert _cited(resolved.manifest) == [
        ("src_oecd_dac", "Stored label", "license/cc_by_4"),
        (_WDI_SOURCE["ref"], "World Development Indicators", "license/cc_by_4"),
    ]
    assert cast("Mapping[str, Any]", resolved.manifest["citation"])["text"] == "Root text."


def test_a_derived_frame_cached_before_its_recipe_was_written_cites_its_roots_once_it_is():
    """Before its recipe, the frame cites its provenance refs from the graph; the load that
    first reads the recipe cites the roots' sources instead."""
    snapshots, artifacts, frame_ref, recipes = _derived_over_cited_roots()
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=_citing_graph(), recipe_reader=recipes
    )
    before = store.load(frame_ref=frame_ref)

    _put_recipe_over_the_root(recipes, frame_ref)
    after = store.load(frame_ref=frame_ref)

    assert _cited(before.manifest) == [
        ("src_oecd_dac", "OECD Creditor Reporting System", "license/cc_by_4")
    ]
    assert [ref for ref, _, _ in _cited(after.manifest)] == ["src_oecd_dac", _WDI_SOURCE["ref"]]


def test_a_rolling_card_on_a_derived_frame_is_created_at_the_recipe_s_anchor():
    """The frame's newest period is 2024 and its recipe anchors `latest` at 2023, so the create
    reads the anchor through `load`: the card's period is 2023 and it names Chad as left out.
    The select names only the StatVar, so it admits Chad's series. Its provenance names the
    recipe's replay key as `execution_ref`."""
    snapshots, artifacts, frame_ref, _ = ops_happy_path_fixture()
    recipes = _FakeRecipeReader()
    recipes.put(
        frame_ref,
        anchor={"period": "2023", "rule": "half1", "left_out": [{"root": 0, "coordinates": _CHAD}]},
    )
    graph = FakeGraphReader(labels={"country/ETH": "Ethiopia", "country/TCD": "Chad"})
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, graph=graph, recipe_reader=recipes
    )

    created = write_component(
        intent={
            "type": "stat_card",
            "frame_ref": {
                "spec_id": frame_ref.spec_id,
                "content_version": frame_ref.content_version,
            },
            "select": {"stat_var": "dcid:MalariaGrantDisbursements"},
            "window": {
                "start": {"anchor": "latest", "offset": -1},
                "end": {"anchor": "latest", "offset": 0},
            },
        },
        frame_store=store,
        revision_store=FakeRevisionStore(),
        release_registry=FakeReleaseRegistry(),
    )

    payload = created.resolved_payload
    assert payload["component"]["period"] == "2023"
    assert payload["provenance"]["execution_ref"] == "rpk_" + "2" * 32
    assert payload["provenance"]["warnings"][0] == {
        "kind": "coverage_gap",
        "detail": "1 series has no 2023 value: Chad",
    }


def test_a_dataset_frame_never_reads_a_recipe():
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    recipes = _FakeRecipeReader()
    store = build_store(snapshots=snapshots, artifacts=artifacts, recipe_reader=recipes)

    resolved = store.load(frame_ref=frame_ref)

    assert (resolved.anchor, recipes.reads) == (None, 0)


# -- pin() ------------------------------------------------------------------


def test_pin_promotes_working_and_writes_a_reference():
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    reference_writer = FakeReferenceWriter()
    store = build_store(snapshots=snapshots, artifacts=artifacts, reference_writer=reference_writer)

    store.pin(frame_ref=frame_ref, component_id="cmp_test")

    assert ("copy", Tier.working, digest) in artifacts.calls
    assert (Tier.pinned, digest) in artifacts.objects
    key = (
        "presentation:cmp_test",
        digest,
        frame_ref.spec_id,
        frame_ref.content_version,
        PRESENTATION_PIN_REFERENCE_KIND,
    )
    assert key in reference_writer.records


def _derived_over_a_root() -> tuple[
    _FakeSnapshotReader, _FakeArtifactStore, FrameRef, str, FrameRef, str
]:
    """A published `ops_` frame and the dataset frame its recipe's one root names, each with
    its own working-tier artifact."""
    snapshots, artifacts, frame_ref, digest = ops_happy_path_fixture()
    root_ref = malaria_ethiopia_frame_ref()
    root_digest = artifacts.seed(tier=Tier.working, data=_frame_bytes() + b"\n")
    snapshots.versions[(root_ref.spec_id, root_ref.content_version)] = _version(root_ref)
    snapshots.locations[(root_ref.spec_id, root_ref.content_version)] = [
        _location(digest=root_digest, tier=Tier.working.value)
    ]
    return snapshots, artifacts, frame_ref, digest, root_ref, root_digest


def test_pin_of_a_derived_frame_pins_the_root_versions_its_recipe_names():
    snapshots, artifacts, frame_ref, digest, root_ref, root_digest = _derived_over_a_root()
    recipes = _FakeRecipeReader()
    recipes.put(
        frame_ref,
        anchor=None,
        roots=[
            {
                "frame": {"spec_id": "spec_analysis_side", "content_version": "cv_other"},
                "dataset": {
                    "spec_id": root_ref.spec_id,
                    "content_version": root_ref.content_version,
                },
            }
        ],
    )
    reference_writer = FakeReferenceWriter()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        reference_writer=reference_writer,
        recipe_reader=recipes,
    )

    assert store.pin(frame_ref=frame_ref, component_id="cmp_test") is True

    assert {(Tier.pinned, digest), (Tier.pinned, root_digest)} <= set(artifacts.objects)
    assert {
        (key[2], key[3]) for key in reference_writer.records if key[0] == "presentation:cmp_test"
    } == {
        (frame_ref.spec_id, frame_ref.content_version),
        (root_ref.spec_id, root_ref.content_version),
    }


def _recipe_naming(root_ref: FrameRef) -> list[dict[str, object]]:
    return [
        {
            "frame": {"spec_id": "spec_analysis_side", "content_version": "cv_other"},
            "dataset": {"spec_id": root_ref.spec_id, "content_version": root_ref.content_version},
        }
    ]


@pytest.mark.parametrize(
    ("recipe_roots", "reason"),
    [
        (None, "recipe_unreadable"),
        ([{"frame": {"spec_id": "spec_x", "content_version": "cv_x"}}], "recipe_unreadable"),
        ([], "recipe_pending"),
    ],
    ids=["no-recipe-reader", "root-without-dataset", "no-recipe-yet"],
)
def test_pin_of_a_derived_frame_whose_roots_cannot_be_named_refuses_and_pins_nothing(
    recipe_roots, reason
):
    snapshots, artifacts, frame_ref, digest, _, _ = _derived_over_a_root()
    recipes = None
    if recipe_roots is not None:
        recipes = _FakeRecipeReader()
        if recipe_roots:
            recipes.put(frame_ref, anchor=None, roots=recipe_roots)
    reference_writer = FakeReferenceWriter()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        reference_writer=reference_writer,
        recipe_reader=recipes,
    )

    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_test")

    assert excinfo.value.reason == reason
    assert (Tier.pinned, digest) not in artifacts.objects
    assert reference_writer.records == {}


def test_a_shown_frame_is_pinned_alone_and_a_later_pin_still_waits_for_its_recipe():
    snapshots, artifacts, frame_ref, digest, _, root_digest = _derived_over_a_root()
    reference_writer = FakeReferenceWriter()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        reference_writer=reference_writer,
        recipe_reader=_FakeRecipeReader(),
    )

    store.keep_shown(frame_ref=frame_ref)
    store.keep_shown(frame_ref=frame_ref)

    assert (Tier.pinned, digest) in artifacts.objects
    assert (Tier.pinned, root_digest) not in artifacts.objects
    assert [key[2:] for key in reference_writer.records] == [
        (frame_ref.spec_id, frame_ref.content_version, LIVE_SHARE_REFERENCE_KIND)
    ]
    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_test")
    assert excinfo.value.reason == "recipe_pending"


def test_pin_of_a_derived_frame_with_no_recipe_whose_bytes_are_pinned_still_refuses():
    """Another pair holding the same bytes pinned them, and no reference names this pair, so
    its recipe may still be on its way."""
    snapshots, artifacts, frame_ref, digest, _, _ = _derived_over_a_root()
    artifacts.seed(tier=Tier.pinned, data=artifacts.objects[(Tier.working, digest)])
    key = (frame_ref.spec_id, frame_ref.content_version)
    snapshots.locations[key] = [_location(digest=digest, tier=Tier.pinned.value)]
    reference_writer = FakeReferenceWriter()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        reference_writer=reference_writer,
        recipe_reader=_FakeRecipeReader(),
    )

    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_test")

    assert excinfo.value.reason == "recipe_pending"
    assert reference_writer.records == {}


class _RecipeWrittenAfterFirstRead(_FakeRecipeReader):
    """Answers no recipe on its first read and the stored one after, as a recipe write
    landing between two reads would."""

    def read_recipe(self, *, spec_id: str, content_version: str) -> RecipeRecord | None:
        first = self.reads == 0
        recipe = super().read_recipe(spec_id=spec_id, content_version=content_version)
        return None if first else recipe


def test_pin_of_a_referenced_derived_frame_whose_recipe_lands_meanwhile_pins_its_roots():
    """A reference names the frame, and its recipe is written after the first read, so the
    second read names the root."""
    snapshots, artifacts, frame_ref, digest, root_ref, root_digest = _derived_over_a_root()
    recipes = _RecipeWrittenAfterFirstRead()
    recipes.put(frame_ref, anchor=None, roots=_recipe_naming(root_ref))
    reference_writer = FakeReferenceWriter()
    reference_writer.records[
        (
            "presentation:cmp_earlier",
            digest,
            frame_ref.spec_id,
            frame_ref.content_version,
            PRESENTATION_PIN_REFERENCE_KIND,
        )
    ] = _NOW
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        reference_writer=reference_writer,
        recipe_reader=recipes,
    )

    store.pin(frame_ref=frame_ref, component_id="cmp_test")

    assert (Tier.pinned, root_digest) in artifacts.objects


def _root_aged_out(snapshots: _FakeSnapshotReader, root_ref: FrameRef) -> None:
    key = (root_ref.spec_id, root_ref.content_version)
    snapshots.locations[key] = [
        dataclasses.replace(location, stored_at=_NOW - timedelta(days=31))
        for location in snapshots.locations[key]
    ]


def _root_revoked(snapshots: _FakeSnapshotReader, root_ref: FrameRef) -> None:
    snapshots.revocations[(root_ref.spec_id, root_ref.content_version)] = Revocation(
        reason="takedown", revoked_at=_NOW
    )


@pytest.mark.parametrize("lapse", [_root_aged_out, _root_revoked], ids=["expired", "revoked"])
def test_pin_of_a_derived_frame_pins_the_frame_when_a_root_is_no_longer_held(lapse):
    snapshots, artifacts, frame_ref, digest, root_ref, root_digest = _derived_over_a_root()
    lapse(snapshots, root_ref)
    recipes = _FakeRecipeReader()
    recipes.put(frame_ref, anchor=None, roots=_recipe_naming(root_ref))
    reference_writer = FakeReferenceWriter()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        reference_writer=reference_writer,
        recipe_reader=recipes,
    )

    assert store.pin(frame_ref=frame_ref, component_id="cmp_test") is True

    assert (Tier.pinned, digest) in artifacts.objects
    assert (Tier.pinned, root_digest) not in artifacts.objects
    assert {(key[2], key[3]) for key in reference_writer.records} == {
        (frame_ref.spec_id, frame_ref.content_version)
    }


def test_pin_maps_a_copy_write_failure_to_frame_unavailable_io():
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    artifacts.copy_raises = ArtifactWriteError(object_name=digest, digest=digest)
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_test")

    assert excinfo.value.reason == "io"


def test_pin_maps_a_copy_inventory_failure_to_frame_unavailable_io():
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    artifacts.copy_raises = ArtifactInventoryError(digest=digest)
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_test")

    assert excinfo.value.reason == "io"


def test_pin_skips_the_copy_when_already_pinned():
    frame_ref = malaria_ethiopia_frame_ref()
    data = _frame_bytes()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.pinned, data=data)
    snapshots = _FakeSnapshotReader(
        versions={(frame_ref.spec_id, frame_ref.content_version): _version(frame_ref)},
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.pinned.value)
            ]
        },
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    store.pin(frame_ref=frame_ref, component_id="cmp_test")

    assert all(call[0] != "copy" for call in artifacts.calls)


def test_pin_is_idempotent_on_repeat_calls():
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    reference_writer = FakeReferenceWriter()
    store = build_store(snapshots=snapshots, artifacts=artifacts, reference_writer=reference_writer)

    assert store.pin(frame_ref=frame_ref, component_id="cmp_test") is True
    key = (
        "presentation:cmp_test",
        digest,
        frame_ref.spec_id,
        frame_ref.content_version,
        PRESENTATION_PIN_REFERENCE_KIND,
    )
    first_created_at = reference_writer.records[key]

    assert store.pin(frame_ref=frame_ref, component_id="cmp_test") is False

    assert len(reference_writer.records) == 1
    assert reference_writer.records[key] == first_created_at  # unchanged, not re-stamped


def test_pin_uses_record_reference_when_claim_reference_is_unavailable():
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    reference_writer = _LegacyReferenceWriter()
    store = build_store(snapshots=snapshots, artifacts=artifacts, reference_writer=reference_writer)

    assert store.pin(frame_ref=frame_ref, component_id="cmp_test") is True
    key = (
        "presentation:cmp_test",
        digest,
        frame_ref.spec_id,
        frame_ref.content_version,
        PRESENTATION_PIN_REFERENCE_KIND,
    )
    assert key in reference_writer.inner.records


@pytest.mark.parametrize(
    ("refusing_writer", "reason"),
    [
        (lambda pair: FakeReferenceWriter(revoked=pair), "revoked"),
        (lambda pair: FakeReferenceWriter(unlinked=pair), "expired"),
    ],
    ids=["revocation", "link-replaced-by-a-re-render"],
)
def test_pin_maps_a_write_time_refusal_to_frame_unavailable(
    refusing_writer: Callable[[set[tuple[str, str]]], FakeReferenceWriter], reason: str
):
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    reference_writer = refusing_writer({(frame_ref.spec_id, frame_ref.content_version)})
    store = build_store(snapshots=snapshots, artifacts=artifacts, reference_writer=reference_writer)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_test")

    assert excinfo.value.reason == reason
    assert reference_writer.records == {}


_OPEN_CALLER = Caller(kind="address", key="ip:" + "0" * 32)


def _ledger(**limits: int) -> LiveAllowanceLedger:
    """A ledger over a fresh store, 500 of each pin kind unless `limits` names it."""
    return LiveAllowanceLedger(
        store=FakeVersionRecordDatasetStore(),
        limits={
            kind: limits.get(kind.value, 500)
            for kind in (AllowanceKind.pin_budget, AllowanceKind.open_pin_budget, AllowanceKind.pin)
        },
    )


def _units(ledger: LiveAllowanceLedger) -> dict[tuple[str, str], int]:
    """Each `(key, kind)` the ledger holds a count for, with the count."""
    with ledger._store.transaction() as tx:
        rows = tx.fetch_all("SELECT caller_key, kind, count FROM datasets.caller_allowance")
    return {
        (cast(str, row["caller_key"]), cast(str, row["kind"])): cast(int, row["count"])
        for row in rows
    }


def _derived_store(ledger: LiveAllowanceLedger):
    """A store spending from `ledger` over a derived frame and its one root, both working-tier,
    with `_derived_over_a_root`'s fixtures."""
    snapshots, artifacts, frame_ref, digest, root_ref, root_digest = _derived_over_a_root()
    recipes = _FakeRecipeReader()
    recipes.put(frame_ref, anchor=None, roots=_recipe_naming(root_ref))
    store = build_store(
        snapshots=snapshots, artifacts=artifacts, recipe_reader=recipes, allowances=ledger
    )
    return store, snapshots, artifacts, frame_ref, digest, root_ref, root_digest


def _set_of_units(caller: Caller | None, count: int) -> dict[tuple[str, str], int]:
    units = {(BUDGET_KEY, AllowanceKind.pin_budget.value): count}
    if caller is not None:
        units[(BUDGET_KEY, AllowanceKind.open_pin_budget.value)] = count
        units[(caller.key, AllowanceKind.pin.value)] = count
    return units


@pytest.mark.parametrize("caller", [_OPEN_CALLER, None], ids=["open-caller", "no-caller"])
@pytest.mark.parametrize("reads_pinned", [True, False], ids=["reads-pinned", "races-to-a-copy"])
def test_pin_spends_one_set_of_units_per_new_copy_and_none_for_a_frame_already_pinned(
    caller: Caller | None, reads_pinned: bool
):
    """The derived frame and its root are two new copies. A second pin spends nothing, whether
    it reads both pinned or still reads them working and finds the pinned bytes made."""
    ledger = _ledger()
    store, snapshots, _, frame_ref, _, root_ref, _ = _derived_store(ledger)

    store.pin(frame_ref=frame_ref, component_id="cmp_a", caller=caller)
    assert _units(ledger) == _set_of_units(caller, 2)
    if reads_pinned:
        for ref in (frame_ref, root_ref):
            key = (ref.spec_id, ref.content_version)
            snapshots.locations[key] = [
                dataclasses.replace(location, tier=Tier.pinned.value)
                for location in snapshots.locations[key]
            ]
    store.pin(frame_ref=frame_ref, component_id="cmp_b", caller=caller)

    assert _units(ledger) == _set_of_units(caller, 2)


@pytest.mark.parametrize(
    ("limit", "refusal"),
    [
        ("pin", AllowanceExhausted),
        ("open_pin_budget", OpenPinBudgetExhausted),
        ("pin_budget", PinBudgetExhausted),
    ],
)
def test_pin_refuses_at_the_root_a_spent_budget_stops_and_the_frames_copy_keeps_its_units(
    limit: str, refusal: type[Exception]
):
    ledger = _ledger(**{limit: 1})
    store, _, artifacts, frame_ref, digest, _, root_digest = _derived_store(ledger)

    with pytest.raises(refusal):
        store.pin(frame_ref=frame_ref, component_id="cmp_a", caller=_OPEN_CALLER)

    assert (Tier.pinned, digest) in artifacts.objects
    assert (Tier.pinned, root_digest) not in artifacts.objects
    assert _units(ledger) == _set_of_units(_OPEN_CALLER, 1)


def test_pin_keeps_the_units_of_a_copy_whose_reference_write_then_fails():
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    ledger = _ledger()
    reference_writer = FakeReferenceWriter(revoked={(frame_ref.spec_id, frame_ref.content_version)})
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        reference_writer=reference_writer,
        allowances=ledger,
    )

    with pytest.raises(FrameUnavailable):
        store.pin(frame_ref=frame_ref, component_id="cmp_a", caller=_OPEN_CALLER)

    assert (Tier.pinned, digest) in artifacts.objects
    assert _units(ledger) == _set_of_units(_OPEN_CALLER, 1)


def test_pin_keeps_one_set_of_units_when_a_copy_lands_and_raises():
    """The first attempt's bytes stand, so it keeps its units, and the retry gives its own back."""
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    copy = artifacts.copy
    left = [ArtifactInventoryError(digest=digest)]

    def landed_and_raised(*args, **kwargs):
        copied = copy(*args, **kwargs)
        if left:
            raise left.pop()
        return copied

    artifacts.copy = landed_and_raised
    ledger = _ledger()
    store = build_store(snapshots=snapshots, artifacts=artifacts, allowances=ledger)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_a", caller=_OPEN_CALLER)
    assert excinfo.value.reason == "io"

    store.pin(frame_ref=frame_ref, component_id="cmp_a", caller=_OPEN_CALLER)

    assert _units(ledger) == _set_of_units(_OPEN_CALLER, 1)


def test_pin_gives_back_the_units_of_a_copy_whose_working_bytes_are_gone():
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    del artifacts.objects[(Tier.working, digest)]
    ledger = _ledger()
    store = build_store(snapshots=snapshots, artifacts=artifacts, allowances=ledger)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_a", caller=_OPEN_CALLER)

    assert excinfo.value.reason == "expired"
    assert _units(ledger) == {}


def test_pin_refuses_a_collapsed_frame_whose_base_version_is_revoked():
    """Same base-revocation check as `load()`'s own -- `_resolve_canonical
    _location` is shared by both."""
    frame_ref = malaria_ethiopia_frame_ref()
    snapshots = _FakeSnapshotReader(
        versions={
            (frame_ref.spec_id, frame_ref.content_version): _collapsed_version(
                frame_ref, base_content_version="cv_base"
            )
        },
        revocations={
            (frame_ref.spec_id, "cv_base"): Revocation(reason="base-takedown", revoked_at=_NOW)
        },
    )
    store = build_store(snapshots=snapshots)

    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_test")

    assert excinfo.value.reason == "revoked"
    assert "base-takedown" in excinfo.value.detail


def test_pin_promotes_a_collapsed_frame_whose_base_version_is_not_revoked():
    """A non-revoked base version remains available."""
    frame_ref = malaria_ethiopia_frame_ref()
    data = _frame_bytes()
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=data)
    snapshots = _FakeSnapshotReader(
        versions={
            (frame_ref.spec_id, frame_ref.content_version): _collapsed_version(
                frame_ref, base_content_version="cv_base"
            )
        },
        locations={
            (frame_ref.spec_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
        },
    )
    store = build_store(snapshots=snapshots, artifacts=artifacts)

    assert store.pin(frame_ref=frame_ref, component_id="cmp_test") is True


# -- release_pin() ------------------------------------------------------------


def test_release_pin_removes_the_reference_row_and_a_repeat_call_is_a_no_op():
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    reference_writer = FakeReferenceWriter()
    store = build_store(snapshots=snapshots, artifacts=artifacts, reference_writer=reference_writer)
    store.pin(frame_ref=frame_ref, component_id="cmp_test")
    key = (
        "presentation:cmp_test",
        digest,
        frame_ref.spec_id,
        frame_ref.content_version,
        PRESENTATION_PIN_REFERENCE_KIND,
    )
    assert key in reference_writer.records

    store.release_pin(frame_ref=frame_ref, component_id="cmp_test")

    assert key not in reference_writer.records

    store.release_pin(frame_ref=frame_ref, component_id="cmp_test")

    assert key not in reference_writer.records


def test_release_pin_leaves_the_pinned_copy_in_place():
    """`release_pin` removes only the reference row -- the pinned artifact
    copy stays, the same shape `dfo_apis.maintenance.reconciliation`'s own
    unreferenced-pinned-digest leg already exists to catch."""
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    store = build_store(snapshots=snapshots, artifacts=artifacts)
    store.pin(frame_ref=frame_ref, component_id="cmp_test")

    store.release_pin(frame_ref=frame_ref, component_id="cmp_test")

    assert (Tier.pinned, digest) in artifacts.objects


class _UnavailableV2Store:
    """A dataset store whose every transaction fails, as the v2 store's does while it is down."""

    def transaction(self, *, deadline: float | None = None):
        raise DatasetStoreConnectionError("the v2 store is down")


@pytest.mark.parametrize("setting", ["true", None])
def test_a_v1_pin_and_load_reach_no_v2_store_and_a_release_refuses_on_its_failure_only_when_on(
    monkeypatch, setting
):
    if setting is None:
        monkeypatch.delenv("DFO_V2_KEEPING", raising=False)
    else:
        monkeypatch.setenv("DFO_V2_KEEPING", setting)
    monkeypatch.delenv("DFO_V2_MOUNT_DATASETS", raising=False)
    snapshots, artifacts, frame_ref, digest = happy_path_fixture()
    reference_writer = FakeReferenceWriter()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        reference_writer=reference_writer,
        # A v1 hit reaches no copy or bucket, and the store fails every transaction.
        keeping=KeepingDeps(store=_UnavailableV2Store(), copies=None, objects={}),
    )

    key = (
        "presentation:cmp_test",
        digest,
        frame_ref.spec_id,
        frame_ref.content_version,
        PRESENTATION_PIN_REFERENCE_KIND,
    )

    assert store.pin(frame_ref=frame_ref, component_id="cmp_test") is True
    assert key in reference_writer.records
    assert store.load(frame_ref=frame_ref).frame
    if setting is None:
        # With both settings off a v1 release reads the id map and goes on as v1 did.
        store.release_pin(frame_ref=frame_ref, component_id="cmp_test")
        assert key not in reference_writer.records
    else:
        with pytest.raises(FrameUnavailable) as raised:
            store.release_pin(frame_ref=frame_ref, component_id="cmp_test")
        assert raised.value.reason == "io"


def posted_frame_fixture():
    """A frame recorded under a posted, non-canonical id and under its served id, with a spec
    reader registering the posted definition and binding the served id to it. Returns the
    snapshots, artifacts, the frame ref naming the posted id, the served id and the spec
    reader."""
    identity = imputed_education_aid_identity(source=IMPUTED_PROVENANCE)
    for slot in identity["slots"]:
        if slot["property"] in ("crsTypeOfFlow", "dac2aAidType"):
            slot["binding"] = {"state": "unbound"}
    posted = recompute_identity(identity)
    served_id = recompute_identity(canonical_identity(get_index(), posted.identity)).spec_id
    posted_id = posted.spec_id
    assert served_id != posted_id
    spec_reader = FakeSpecReader(
        definitions={
            posted_id: StoredDefinition(
                spec_id=posted_id,
                schema_version=1,
                identity=posted.identity,
                identity_bytes=b"",
                identity_digest="",
            )
        },
        served={posted_id: (served_id,)},
    )
    frame_ref = FrameRef(spec_id=posted_id, content_version="cv_" + "e" * 32)
    artifacts = _FakeArtifactStore()
    digest = artifacts.seed(tier=Tier.working, data=_frame_bytes())
    snapshots = _FakeSnapshotReader(
        versions={
            (subject_id, frame_ref.content_version): replace(
                _version(frame_ref), subject_id=subject_id
            )
            for subject_id in (served_id, posted_id)
        },
        locations={
            (subject_id, frame_ref.content_version): [
                _location(digest=digest, tier=Tier.working.value)
            ]
            for subject_id in (served_id, posted_id)
        },
    )
    return snapshots, artifacts, frame_ref, served_id, spec_reader


def _load_or_pin(store: LiveFrameStore, call: str, frame_ref: FrameRef) -> object:
    if call == "load":
        return store.load(frame_ref=frame_ref)
    return store.pin(frame_ref=frame_ref, component_id="cmp_test")


@pytest.mark.parametrize("revoked_under", ["served", "posted", None])
def test_a_frame_ref_naming_a_posted_id_honours_a_revocation_under_its_served_id(revoked_under):
    """A frame ref naming a posted id honours revocations under the posted and the served id,
    as a Datasets request naming it does, so a takedown under the served id stops a frame
    recorded under the posted id."""
    snapshots, artifacts, frame_ref, served_id, spec_reader = posted_frame_fixture()
    if revoked_under is not None:
        subject_id = served_id if revoked_under == "served" else frame_ref.spec_id
        snapshots.revocations[(subject_id, frame_ref.content_version)] = Revocation(
            reason="takedown", revoked_at=_NOW
        )
    store = build_store(snapshots=snapshots, artifacts=artifacts, spec_reader=spec_reader)

    if revoked_under is None:
        assert store.load(frame_ref=frame_ref) is not None
        return
    with pytest.raises(FrameUnavailable) as excinfo:
        store.load(frame_ref=frame_ref)
    assert excinfo.value.reason == "revoked"


@pytest.mark.parametrize(
    "error",
    [
        SpecRegistryUnavailable("spec registry pool borrow timed out"),
        SpecRegistryStoreError("spec registry read failed"),
    ],
    ids=["unavailable", "store-error"],
)
@pytest.mark.parametrize("call", ["load", "pin"])
def test_a_frame_read_refuses_when_the_registry_cannot_scope_its_revocation_check(call, error):
    """The served id comes from the registry. A registry that cannot answer fails the load and
    the pin rather than check revocation under the ref's own id alone."""
    snapshots, artifacts, frame_ref, _served_id, spec_reader = posted_frame_fixture()
    spec_reader.definition_error = error
    references = FakeReferenceWriter()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        spec_reader=spec_reader,
        reference_writer=references,
    )

    with pytest.raises(type(error)):
        _load_or_pin(store, call, frame_ref)
    assert references.records == {}


@pytest.mark.parametrize("quarantined", ["posted", "served"])
@pytest.mark.parametrize("call", ["load", "pin"])
def test_a_frame_ref_naming_a_quarantined_id_is_unavailable(call, quarantined):
    """A frame ref naming a quarantined id, or a posted id bound to a quarantined served id,
    refuses `quarantined` rather than load or pin."""
    snapshots, artifacts, frame_ref, served_id, spec_reader = posted_frame_fixture()
    spec_reader.quarantined = frozenset(
        {frame_ref.spec_id if quarantined == "posted" else served_id}
    )
    references = FakeReferenceWriter()
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        spec_reader=spec_reader,
        reference_writer=references,
    )

    with pytest.raises(FrameUnavailable) as excinfo:
        _load_or_pin(store, call, frame_ref)
    assert excinfo.value.reason == "quarantined"
    assert references.records == {}


def test_a_pin_of_a_posted_frame_rechecks_a_served_id_revocation_at_the_write():
    """A revocation under the served id that lands after the read refuses the pin's reference
    write, as the Datasets pin does."""
    snapshots, artifacts, frame_ref, served_id, spec_reader = posted_frame_fixture()
    references = FakeReferenceWriter(revoked={(served_id, frame_ref.content_version)})
    store = build_store(
        snapshots=snapshots,
        artifacts=artifacts,
        spec_reader=spec_reader,
        reference_writer=references,
    )

    with pytest.raises(FrameUnavailable) as excinfo:
        store.pin(frame_ref=frame_ref, component_id="cmp_test")
    assert excinfo.value.reason == "revoked"
    assert references.records == {}


def _malaria_incomplete_after(year: int) -> list[dict[str, object]]:
    """The record of a version whose `src_oecd_dac` malaria rows are complete through `year`."""
    return [
        {
            "provenance": "src_oecd_dac",
            "stat_vars": ["dcid:MalariaGrantDisbursements"],
            "source": "src_oecd_dac",
            "status": "partial",
            "partial_period": str(year + 1),
        }
    ]


class _RaisingReader:
    """A store reader that raises on any call, so a test proves a step reads nothing."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"read {name} after the frame was loaded")


@pytest.mark.unbound_release
@pytest.mark.parametrize(
    ("fixture", "recorded", "partial"),
    [
        pytest.param(
            happy_path_fixture, _malaria_incomplete_after(2023), True, id="control-dataset"
        ),
        pytest.param(
            happy_path_fixture, _malaria_incomplete_after(2024), False, id="dataset-complete"
        ),
        pytest.param(happy_path_fixture, None, False, id="dataset-recorded-before-the-member"),
        pytest.param(
            ops_happy_path_fixture,
            _malaria_incomplete_after(2023),
            True,
            id="derived-with-no-recipe",
        ),
        pytest.param(ops_happy_path_fixture, None, False, id="derived-recorded-before-it"),
    ],
)
def test_a_frame_s_partial_flag_needs_no_read_beyond_its_stored_record(fixture, recorded, partial):
    """The flag comes from the record the version stored, through the frame's manifest. With
    the snapshot and recipe readers raising, no graph release bound and a catalogue marking
    every year of the source partial, the loaded frame's flag stands. A version recorded
    before versions stored the member reads as unknown, so its 2024 rows are not flagged
    whatever the catalogue marks."""
    snapshots, artifacts, frame_ref, _ = fixture()
    key = (frame_ref.spec_id, frame_ref.content_version)
    version = snapshots.versions[key]
    facts = version.facts
    snapshots.versions[key] = replace(version, facts=replace(facts, incomplete_after=recorded))
    store = build_store(snapshots=snapshots, artifacts=artifacts)
    loaded = store.load(frame_ref=frame_ref)

    store._deps.snapshots = _RaisingReader()
    store._deps.recipe_reader = _RaisingReader()
    marking = documenting(
        {"src_oecd_dac": {"typeOf": ("Provenance",), "partialObservationDate": ("2000",)}}
    )
    with bound_catalogue(marking):
        assert partial_period(resolved_frame=loaded, rows=None) is partial


def test_a_cached_frame_takes_the_record_a_later_mint_stores():
    """A later mint of the same version replaces its record, and the next load of the cached
    frame carries it, so a card drawn after the full release reads complete."""
    snapshots, artifacts, frame_ref, _ = happy_path_fixture()
    key = (frame_ref.spec_id, frame_ref.content_version)
    version = snapshots.versions[key]
    partial = replace(version.facts, incomplete_after=_malaria_incomplete_after(2023))
    snapshots.versions[key] = replace(version, facts=partial)
    store = build_store(snapshots=snapshots, artifacts=artifacts)
    first = store.load(frame_ref=frame_ref)
    assert partial_period(resolved_frame=first, rows=None)
    assert store.load(frame_ref=frame_ref) is first

    snapshots.versions[key] = replace(version, facts=replace(partial, incomplete_after=[]))
    later = store.load(frame_ref=frame_ref)

    assert not partial_period(resolved_frame=later, rows=None)
    assert store.load(frame_ref=frame_ref) is later
