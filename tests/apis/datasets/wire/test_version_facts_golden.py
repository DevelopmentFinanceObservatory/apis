"""A stored version's facts assemble the wire that its stored body in `version_facts_golden.json`
rendered, each body projected onto facts as migration 0031 backfills them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime

import pytest

from dfo_apis.datasets.models.manifest import Manifest, WarningModel
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.manifests.manifest import (
    assemble_manifest,
    definition_version_record,
    stored_manifest,
    stored_output_profile,
    stored_series_conversions,
    version_document,
)
from dfo_apis.datasets.wire.records.versions import VersionRecord
from dfo_apis.stores.database.version_facts import (
    FrameLineage,
    ManifestFacts,
    manifest_facts_document,
    manifest_facts_from_document,
)
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import IndexStamp
from dfo_data_tools.materialise.conversion.series_conversion import encode_series_conversions
from dfo_data_tools.release.serving.service import Release
from tests.apis.datasets._legacy_conversion_trace import MIGRATED_CONVERSION
from tests.apis.datasets._version_facts import facts_from_body, golden_cases
from tests.apis.datasets.test_manifest_assembly import (
    _PREPARED_AT,
    _SERIES_CONVERSIONS,
    _fixture_stored_definition,
    _statistics_fixture_frame,
    _statistics_fixture_result,
)

_CASES = golden_cases()
_MANIFEST_CASES = [name for name, case in _CASES.items() if "manifest" in case["expected"]]
_FRAME_CASES = [name for name in _CASES if name not in _MANIFEST_CASES]

# The stamp the golden bodies have. The cases mint against an index that has it, so a re-export of
# the fixture code index cannot move a body.
_GOLDEN_CODE_INDEX = CodeIndex(
    stamp=IndexStamp(
        graph_endpoint="https://dfo-dev-dc-datacommons-service-zms5lj4zhq-nn.a.run.app",
        code_counts={},
        statvar_shape_counts={},
        content_hash="6db7833665fc20424b76038fc7d741079f0a9d055373532a59ce62a6267a7226",
    ),
    declarations=[],
    codes=[],
    statvars=[],
)
_CALL_WARNINGS = [
    WarningModel(code="enrichment_unavailable", severity="info", message="call warning"),
]


def _as_json(value: object) -> object:
    return json.loads(json.dumps(value, default=str))


def _stored(name: str) -> StoredVersion:
    case = _CASES[name]
    return StoredVersion(
        subject_id=case["subject_id"],
        subject_kind="spec",
        content_version=case["content_version"],
        schema_version=1,
        facts=facts_from_body(case["body"]),
        base_content_version=case["base_content_version"],
    )


@pytest.mark.parametrize("name", _MANIFEST_CASES)
def test_a_dataset_version_assembles_the_wire_its_body_rendered(name: str) -> None:
    expected = _CASES[name]["expected"]
    stored = _stored(name)
    facts = stored.facts
    assert isinstance(facts, ManifestFacts)

    manifest = stored_manifest(stored)
    assert manifest.model_dump(mode="json") == expected["manifest"]
    profile = stored_output_profile(facts)
    assert (
        _as_json(profile.to_json() if profile is not None else None) == (expected["output_profile"])
    )
    assert (
        _as_json(encode_series_conversions(stored_series_conversions(facts)))
        == expected["series_conversions"]
    )
    assert facts.default_scope_plural == expected["default_scope_plural"]

    document = version_document(stored)
    for key in ("citation", "coverage", "warnings"):
        assert document[key] == expected["presentation_manifest"][key]


@pytest.mark.parametrize("name", _MANIFEST_CASES)
def test_a_v2_version_s_manifest_document_reads_back_the_facts_v1_stores(name: str) -> None:
    facts = _stored(name).facts
    assert isinstance(facts, ManifestFacts)
    facts = replace(facts, incomplete_after_built_at=datetime(2026, 11, 2, 8, tzinfo=UTC))

    stored = json.loads(json.dumps(manifest_facts_document(facts)))
    read = manifest_facts_from_document(stored, subject_id="spec_x", content_version="cv_x")

    assert read == facts


@pytest.mark.parametrize("name", _FRAME_CASES)
def test_a_published_frame_carries_its_lineage(name: str) -> None:
    body = _CASES[name]["body"]
    stored = _stored(name)
    assert isinstance(stored.facts, FrameLineage)
    assert stored.facts.composed_stat_vars == body.get("composed_stat_vars")
    # A body stored before versions stored continuations leaves them unknown.
    assert version_document(stored) == {
        **{key: value for key, value in body.items() if key != "composed_stat_vars"},
        "continuations": None,
    }


def _manifest(result, *, coverage_stamp: str | None = "sha256:coverage") -> Manifest:
    """The golden bodies were stored before `citation_line` wrote the citation text, and keep both
    it and the coverage stamp.
    """
    minted = assemble_manifest(
        stored=_fixture_stored_definition(spec_id="spec_golden", identity_digest="sha256:golden"),
        materialisation=result,
        provenance_refs=["OECD_DAC2A"],
        source_citations={},
        prepared_at=_PREPARED_AT,
        capability_version="dset_test",
        materialiser_build="test-build",
        code_index=_GOLDEN_CODE_INDEX,
        settings=DatasetsBuildSettings(),
    )
    return minted.model_copy(
        update={
            "citation": minted.citation.model_copy(update={"text": "OECD_DAC2A"}),
            "series_coverage_stamp": coverage_stamp,
        }
    )


def _definition_record(result, manifest: Manifest) -> VersionRecord:
    return definition_version_record(
        manifest=manifest,
        stored=_fixture_stored_definition(spec_id="spec_golden", identity_digest="sha256:golden"),
        materialisation=result,
    )


_GOLDEN_READ_AT = "2026-10-09T13:55:13+00:00"


def _golden_release() -> Release:
    release = current_release()
    manifest = replace(release.manifest, read_timestamp=_GOLDEN_READ_AT)
    return replace(release, loaded=replace(release.loaded, manifest=manifest), service=None)


def _written_records() -> dict[str, VersionRecord]:
    with bound_release(_golden_release()):
        return _golden_records()


def _golden_records() -> dict[str, VersionRecord]:
    frame = _statistics_fixture_frame()
    result = replace(
        _statistics_fixture_result(frame), default_scope=("country/KEN", "country/GHA")
    )
    manifest = _manifest(result)
    warned_result = replace(
        _statistics_fixture_result(frame), content_version="cv_golden_warned", default_scope=()
    )
    warned = _manifest(warned_result, coverage_stamp=None).model_copy(
        update={
            "warnings": [
                # Written as a mint wrote it before collapses reported their sum as a step.
                WarningModel.model_validate(_CASES["warnings"]["body"]["warnings"][0]),
                WarningModel(
                    code="origin_catalogue_stale", severity="warning", message="stored stale"
                ),
                WarningModel(
                    code="facet_default_selected", severity="info", message="facet axis 'unit'"
                ),
                *_CALL_WARNINGS,
            ]
        }
    )
    converted_result = replace(
        _statistics_fixture_result(frame),
        content_version="cv_golden_converted",
        series_conversions=_SERIES_CONVERSIONS,
        default_scope=("Earth",),
    )
    converted = _manifest(converted_result)
    converted = converted.model_copy(
        update={"trace": {**converted.trace, "conversion": MIGRATED_CONVERSION}}
    )
    return {
        "definition": _definition_record(result, manifest),
        "warnings": _definition_record(warned_result, warned),
        "conversions": _definition_record(converted_result, converted),
    }


def _as_written(body: dict) -> dict:
    """A citation's `processing_level_undeclared` is a manifest diagnostic, which a version does not
    store.
    """
    return {
        **body,
        "warnings": [
            warning
            for warning in body["warnings"]
            if warning["code"] != "processing_level_undeclared"
        ],
    }


@pytest.mark.parametrize("name", ["definition", "warnings", "conversions"])
def test_a_writer_stores_the_facts_its_body_held(name: str) -> None:
    record = _written_records()[name]
    case = _CASES[name]
    assert (record.subject_id, record.content_version) == (
        case["subject_id"],
        case["content_version"],
    )
    expected = facts_from_body(_as_written(case["body"]))
    assert isinstance(expected, ManifestFacts)
    assert _as_json(asdict(record.facts)) == _as_json(asdict(expected))
