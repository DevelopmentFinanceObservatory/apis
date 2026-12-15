"""Validates fully populated runtime manifests against the published schema.
This catches runtime fields such as `series_count` missing from `/api/datasets/json-schema`.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator, ValidationError

from dfo_apis.datasets.wire import schema as published_schema
from dfo_apis.datasets.wire.models import manifest as manifest_models

_PREPARED_AT = datetime(2026, 10, 4, 12, 0, tzinfo=UTC)


def _fully_populated_coverage() -> manifest_models.CoverageModel:
    return manifest_models.CoverageModel(
        rows=2,
        dimensions=[manifest_models.CoverageDimension(label="recipient", count=1)],
        window={"kind": "range", "start_year": 2015, "end_year": 2016, "origin": "query"},
    )


def _fully_populated_citation() -> manifest_models.CitationModel:
    return manifest_models.CitationModel(
        text="OECD DAC2a",
        sources=[
            manifest_models.CitationSource(
                ref="OECD_DAC2A",
                label="OECD DAC2a",
                processing_level="minor",
                license="Creative Commons Attribution License",
                license_type="CreativeCommonsAttributionLicense",
                license_url="https://creativecommons.org/licenses/by/4.0/",
                url="https://data-explorer.oecd.org/",
                documentation=manifest_models.CitedDocumentation(
                    publisher="OECD",
                    description="Official development assistance by recipient.",
                    source_data_url="https://example.org/dac2a.csv",
                    attribution="OECD (2026), DAC2a",
                    update_cadence="Annual",
                    last_update="2026-10-02",
                    years_covered="1960-2024",
                    granularity="Annual, by provider and recipient",
                    currencies=["USD"],
                    transformation_log=[
                        manifest_models.TransformationStepModel(
                            transformation="Download", description="The file is downloaded."
                        )
                    ],
                    version_history=[
                        manifest_models.ReleaseModel(
                            date="2026-10-02",
                            title="First release",
                            changes=[manifest_models.ChangeModel(kind="added", note="DAC2a.")],
                        )
                    ],
                ),
            )
        ],
    )


def _fully_populated_artifacts() -> list[manifest_models.ArtifactEntryModel]:
    return [
        manifest_models.ArtifactEntryModel(
            artifact_digest="sha256:aaa",
            # A bare frame-layout Parquet file, the one file whose link states move facts.
            rendering={"format": "parquet", "bundle": False, "layout": "frame"},
            bytes=10,
            media_type="application/vnd.apache.parquet",
            created_at="2026-01-01T00:00:00+00:00",
            tier="working",
            url="/api/datasets/spec_a/cv1/files/sha256:aaa",
            enrichment_stamp="3f5e0c1a" * 8,
            move_facts=_fully_populated_move_facts(),
        )
    ]


def _fully_populated_move_facts() -> manifest_models.MoveFactsModel:
    return manifest_models.MoveFactsModel(
        version=2,
        rows=6,
        periods=manifest_models.PeriodFactsModel(
            count=3, first="2021", last="2023", complete_through="2022"
        ),
        units=1,
        stat_vars=2,
        facets_uniform=True,
        additive_across_entities=True,
        dimensionless=False,
        ordinal=False,
        composed_unit=False,
        summed_read=manifest_models.SummedReadModel(refusal="no_summable_axis", stat_vars=2),
        sum_all="place_levels_mixed",
        roles=[
            manifest_models.RoleMoveFactsModel(
                column="recipient", count=2, sum_over="place_levels_mixed"
            )
        ],
        calls=[
            manifest_models.StatedCallModel(
                verb="rank",
                arguments={
                    "rank_by": ["recipient"],
                    "aggregation": "sum",
                    "window_start": "2022",
                    "window_end": "2022",
                },
                code="place_levels_mixed",
            ),
            manifest_models.StatedCallModel(
                verb="growth",
                arguments={
                    "window_start": "2021",
                    "window_end": "2022",
                    "entity_by": ["recipient"],
                    "change": "relative",
                },
                code=None,
            ),
        ],
    )


def _fully_populated_warnings() -> list[manifest_models.WarningModel]:
    return [manifest_models.WarningModel(code="revision_unavailable", severity="info", message="m")]


def _fully_populated_output_options() -> manifest_models.OutputOptionsModel:
    return manifest_models.OutputOptionsModel(
        capability_version="cap-v1",
        columns=[
            manifest_models.ColumnOptionModel(
                name="recipient", kind="role", droppable=False, distinct=54
            )
        ],
        formats=[manifest_models.FormatOptionModel(name="csv", state="available")],
        bundle=manifest_models.BundleOptionModel(state="available"),
        enrichments=[
            manifest_models.EnrichmentOptionModel(
                column="recipient",
                field="iso3",
                token="recipient_iso3",
                state="partial",
                reason="enrichment_unavailable",
                coverage=manifest_models.EnrichmentCoverageCountsModel(entities=54, covered=51),
                missing=[manifest_models.MissingEntityModel(ref="dcid:africa", label="Africa")],
                truncated=False,
                in_long_layout=False,
            )
        ],
        long_layout_defaults=["recipient_label", "recipient_kind"],
        long_layout_totals=["recipient"],
        pivots=[
            manifest_models.PivotOptionModel(
                index="recipient",
                columns="time_period",
                state="unavailable",
                reason="pivot_not_unique",
                varying=[manifest_models.VaryingColumnModel(column="provider", distinct=30)],
            )
        ],
        groupby=manifest_models.GroupbyOptionsModel(
            state="unavailable", reason="capability_unavailable", axes=[]
        ),
    )


def test_published_manifest_admits_every_field_a_fully_populated_definition_manifest_emits():
    runtime_manifest = manifest_models.Manifest(
        definition=manifest_models.DefinitionModel(
            schema_version=1, spec_id="spec_a", identity={"identity_version": "spec1"}
        ),
        content_version="cv_aaaaaaaaaaaaaaaa",
        prepared_at=_PREPARED_AT,
        coverage=_fully_populated_coverage(),
        citation=_fully_populated_citation(),
        trace={"graph_revision": "rev1", "resolved_stat_vars": [], "facets": []},
        warnings=_fully_populated_warnings(),
        artifacts=_fully_populated_artifacts(),
        series_count=1,
        output_options=_fully_populated_output_options(),
        series_coverage_stamp="ff2ac3045785c9df092841c4ef3f166b",
        retention=manifest_models.RetentionModel(pinned=False, held_until=_PREPARED_AT),
    )

    dumped = runtime_manifest.model_dump(mode="json")
    assert dumped["move_facts"]["summed_read"] == {"refusal": "no_summable_axis", "stat_vars": 2}
    published_schema.Manifest.model_validate(dumped)


def test_a_served_citation_names_each_licence_member_in_both_spellings_and_stores_one():
    citation = _fully_populated_citation()

    [served] = citation.model_dump(mode="json")["sources"]
    [stored] = citation.stored_json()["sources"]

    for preferred, deprecated in manifest_models.LICENCE_SPELLINGS.items():
        assert served[preferred] == served[deprecated] == stored[deprecated] is not None
        assert preferred not in stored
    # A served body validates back to the citation it was dumped from.
    assert (
        manifest_models.CitationModel.model_validate(citation.model_dump(mode="json")) == citation
    )


def _served_body(*, with_facts: bool, file_facts: bool) -> dict[str, object]:
    """A manifest of one file, its facts stated or not, as a door dumps it: the snapshot door
    with each entry's own facts (`FILE_FACTS_CONTEXT`), and with `exclude_none`, which leaves
    out `move_facts` when it is None."""
    [artifact] = _fully_populated_artifacts()
    if not with_facts:
        artifact = artifact.model_copy(update={"move_facts": None})
    manifest = manifest_models.Manifest(
        definition=manifest_models.DefinitionModel(
            schema_version=1, spec_id="spec_a", identity={"identity_version": "spec1"}
        ),
        content_version="cv_aaaaaaaaaaaaaaaa",
        prepared_at=_PREPARED_AT,
        coverage=_fully_populated_coverage(),
        citation=_fully_populated_citation(),
        trace={},
        artifacts=[artifact],
        retention=manifest_models.RetentionModel(pinned=False, held_until=_PREPARED_AT),
    )
    return manifest.model_dump(
        mode="json",
        exclude_none=True,
        context={manifest_models.FILE_FACTS_CONTEXT: file_facts},
    )


@pytest.mark.parametrize(
    "schema",
    [
        manifest_models.Manifest.model_json_schema(mode="serialization"),
        published_schema.Manifest.model_json_schema(mode="serialization"),
    ],
    ids=["runtime", "published"],
)
@pytest.mark.parametrize("with_facts", [True, False], ids=["with-facts", "without-facts"])
@pytest.mark.parametrize("file_facts", [False, True], ids=["manifest", "snapshot"])
def test_a_manifest_with_or_without_move_facts_fits_each_manifest_schema(
    schema: dict[str, object], with_facts: bool, file_facts: bool
) -> None:
    """The snapshot door dumps each entry's own facts too (`FILE_FACTS_CONTEXT`)."""
    body = _served_body(with_facts=with_facts, file_facts=file_facts)

    assert ("move_facts" in body) is with_facts
    artifacts = cast("list[dict[str, object]]", body["artifacts"])
    assert ("move_facts" in artifacts[0]) is (with_facts and file_facts)
    Draft202012Validator(schema).validate(body)


def test_the_published_manifest_holds_each_entrys_move_facts_to_their_model() -> None:
    """The published schema types an entry's `move_facts` as the manifest's own, so an entry
    whose facts lack `rows` fails it."""
    schema = published_schema.Manifest.model_json_schema(mode="serialization")
    body = _served_body(with_facts=True, file_facts=True)
    artifacts = cast("list[dict[str, Any]]", body["artifacts"])
    del artifacts[0]["move_facts"]["rows"]

    with pytest.raises(ValidationError) as refused:
        Draft202012Validator(schema).validate(body)

    assert list(refused.value.absolute_path) == ["artifacts", 0, "move_facts"]
