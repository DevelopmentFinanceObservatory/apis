"""Build canonical frame mint fixtures for the version-record artifact tests.
Includes one 2015 CSV row, matching coverage metadata, and artifact-row readers.
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping, Sequence

import httpx
import pytest
from dfo_frame_grammar import STATUS_COLUMN

from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter, rendering_key
from dfo_apis.datasets.wire.records.versions import ArtifactRecord
from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.output.formats import (
    FRAME1_MEDIA_TYPE,
    read_canonical_frame,
    write_frame1,
)
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._snapshot_doubles import link_artifact
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_STAT_VAR = "MalariaGrantDisbursements"
_STAT_VAR_REF = f"dcid:{_STAT_VAR}"
_BASE_URL = "https://datacommons.one.org/core/api"

_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)
_CSV_BODY = (
    _CSV_HEADER + f"dataflow,DC:DF_OBS(1.0.0),I,{_STAT_VAR},country/KEN,USD,GrantEquivalent,"
    "NotApplicable,OECD_DAC2A,2015,1000,,facet1\r\n"
)

_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=1,
    earliest_date="2015",
    latest_date="2015",
)

_SCOPE = {
    "entities": {"recipient": ["country/KEN"]},
    "facets": {
        "provenance": {"ref": "OECD_DAC2A"},
        "measurementMethod": {"ref": "GrantEquivalent"},
        "unit": {"ref": "USD"},
    },
}


def _graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={
            _STAT_VAR: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            }
        },
        facets={(_STAT_VAR, "country/KEN"): [_FACET]},
        labels={"OECD_DAC2A": "OECD DAC2a", "country/KEN": "Kenya"},
    )


def _coverage_service() -> FakeCoverageService:
    """Build coverage matching `_FACET`'s role, facet, provenance, method, and unit.

    The single 2015 CSV row supplies its observation count and latest year.
    """
    index = build_coverage_index(
        [(_STAT_VAR, "facet1", ABSENT_ENTITY, "country/KEN", [2015])],
        role_names={_STAT_VAR: RoleNames(donor=None, recipient="recipient")},
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    return FakeCoverageService(index)


def _sdmx_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=_CSV_BODY,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


def _body(*, format: str, bundle: bool) -> dict:
    return {
        "schema_version": 1,
        "input": {"kind": "statvar_set", "statvars": [_STAT_VAR_REF], "scope": _SCOPE},
        "options": {"format": format, "bundle": bundle},
    }


def _version_artifact_rows(
    version_store: FakeVersionRecordDatasetStore, *, subject_id: str, content_version: str
) -> list[Mapping[str, object]]:
    with version_store.transaction() as tx:
        return tx.fetch_all(
            "SELECT artifact_digest, rendering, media_type FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )


def _canonical_frame_row(rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    matches = [row for row in rows if row["rendering"] == {"format": "frame"}]
    assert len(matches) == 1
    return matches[0]


def canonical_frame_digest(
    version_store: FakeVersionRecordDatasetStore, *, subject_id: str, content_version: str
) -> str:
    """The digest of the canonical frame the version links, its only stored frame."""
    rows = _version_artifact_rows(
        version_store, subject_id=subject_id, content_version=content_version
    )
    assert all(row["media_type"] != FRAME1_MEDIA_TYPE for row in rows)
    return str(_canonical_frame_row(rows)["artifact_digest"])


def partial_frame1_document(data: bytes) -> bytes:
    """The frame1 document `data` without its `status` column, as one written before frames
    held it: it reads as the same frame, and its digest is not that frame's hash."""
    whole = json.loads(data)
    kept = [index for index, name in enumerate(whole["columns"]) if name != STATUS_COLUMN]
    assert len(kept) < len(whole["columns"])
    return json.dumps(
        {
            **whole,
            "columns": [whole["columns"][index] for index in kept],
            "rows": [[row[index] for index in kept] for row in whole["rows"]],
        }
    ).encode()


def link_frame1_only(
    version_store: FakeVersionRecordDatasetStore,
    artifact_store: ArtifactStore,
    *,
    subject_id: str,
    content_version: str,
    partial: bool = False,
) -> str:
    """Replaces the version's canonical frame link with a link to the frame1 document of the
    same rows, as a version minted before canonical frames records it. Returns the document's
    digest. A `partial` document is `partial_frame1_document`'s."""
    canonical = canonical_frame_digest(
        version_store, subject_id=subject_id, content_version=content_version
    )
    frame = read_canonical_frame(artifact_store.get(artifact_digest=canonical, tier=Tier.working))
    document = io.BytesIO()
    write_frame1((frame,), sink=document)
    data = document.getvalue()
    if partial:
        data = partial_frame1_document(data)
    stored = artifact_store.put(data, tier=Tier.working)
    link_artifact(
        LiveVersionRecordWriter(store=version_store),
        subject_id=subject_id,
        content_version=content_version,
        artifact=ArtifactRecord(
            artifact_digest=stored.digest,
            rendering={"format": "frame1"},
            media_type=FRAME1_MEDIA_TYPE,
        ),
    )
    with version_store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.version_artifact "
            "WHERE subject_id = %s AND content_version = %s AND rendering_key = %s",
            (subject_id, content_version, rendering_key(CANONICAL_FRAME_RENDERING)),
        )
    return stored.digest


FRAME1_PAST_DECODE_CAP = DEFAULT_FRAME1_DECODE_MAX_BYTES + 1
"""A frame1 document's recorded size one byte past the default serving decode cap."""


def record_frame1_size(
    version_store: FakeVersionRecordDatasetStore, *, digest: str, size_bytes: int
) -> None:
    """Records `size_bytes` as the size of the stored object `digest`."""
    with version_store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.artifact_inventory SET size_bytes = %s WHERE artifact_digest = %s",
            (size_bytes, digest),
        )


def spy_on_requests(
    monkeypatch: pytest.MonkeyPatch, artifact_store: ArtifactStore, *, digest: str
) -> list[Tier]:
    """The tiers `artifact_store.get` is asked to read `digest` from, one per request, taken
    as the request is made, before any byte is read."""
    requested: list[Tier] = []
    get = artifact_store.get

    def spy(*, artifact_digest: str, tier: Tier) -> bytes:
        if artifact_digest == digest:
            requested.append(tier)
        return get(artifact_digest=artifact_digest, tier=tier)

    monkeypatch.setattr(artifact_store, "get", spy)
    return requested


def _statistics_row(rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    matches = [row for row in rows if row["rendering"] == {"statistics": "series"}]
    assert len(matches) == 1
    return matches[0]
