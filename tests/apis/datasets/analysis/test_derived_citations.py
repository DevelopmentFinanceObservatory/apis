"""The citations of roots read by computed frames."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from dfo_apis.datasets.analysis.derived import roots_citation
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
from tests.apis.datasets._analysis_doubles import (
    AID,
    AID_V1,
    POPULATION,
    POPULATION_V1,
)


def _version(
    subject_id: str,
    content_version: str,
    *,
    citation: dict[str, Any],
    trace: dict[str, Any] | None = None,
) -> StoredVersion:
    return StoredVersion(
        subject_id=subject_id,
        subject_kind="spec",
        content_version=content_version,
        schema_version=1,
        facts=ManifestFacts(
            prepared_at=datetime(2026, 1, 1, tzinfo=UTC),
            definition={},
            coverage={},
            citation=citation,
            trace=trace or {},
            warnings=(),
        ),
    )


class _Versions:
    """Root versions holding one citation each, and the traces `traces` names."""

    def __init__(
        self,
        citations: dict[tuple[str, str], dict[str, Any]],
        traces: dict[tuple[str, str], dict[str, Any]] | None = None,
    ) -> None:
        self.citations = citations
        self.traces = traces or {}

    def read_version(self, subject_id: str, content_version: str) -> StoredVersion | None:
        citation = self.citations.get((subject_id, content_version))
        if citation is None:
            return None
        return _version(
            subject_id,
            content_version,
            citation=citation,
            trace=self.traces.get((subject_id, content_version)),
        )


def test_the_citation_names_each_roots_sources_once() -> None:
    crs = {"ref": "dcid:dc/base/OECD_CRS", "label": "OECD CRS"}
    wdi = {"ref": "dcid:dc/base/WorldBank_WDI", "label": "World Bank WDI"}
    reader = _Versions(
        {
            (AID, AID_V1): {"text": "OECD.", "sources": [crs]},
            (POPULATION, POPULATION_V1): {"text": "World Bank.", "sources": [wdi, crs]},
        }
    )
    roots = [
        {"spec_id": AID, "content_version": AID_V1},
        {"spec_id": POPULATION, "content_version": POPULATION_V1},
        {"spec_id": "spec_" + "f" * 32, "content_version": "cv_" + "f" * 32},
    ]

    citation = roots_citation(reader, roots)  # ty: ignore[invalid-argument-type] -- a reader double

    assert citation.text == "OECD.\n\nWorld Bank."
    assert [source.ref for source in citation.sources] == [crs["ref"], wdi["ref"]]
    assert json.loads(citation.model_dump_json())["sources"][1]["label"] == "World Bank WDI"
