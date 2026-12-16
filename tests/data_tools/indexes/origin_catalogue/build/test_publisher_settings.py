"""Reject an unusable Cloud Run identity before building the catalogue."""

import pytest
from pydantic import ValidationError

from dfo_data_tools.indexes.origin_catalogue.build import job


@pytest.mark.parametrize("service", [None, "", " ", "unqualified"])
def test_invalid_publisher_service_stops_before_clients(monkeypatch, service):
    monkeypatch.setenv("DFO_PUBLISH_DOCUMENTS", "true")
    monkeypatch.setenv("ORIGIN_CATALOGUE_URI", "gs://catalogue/")
    monkeypatch.setenv("ORIGIN_CATALOGUE_BQ_CONNECTION", "project.region.connection")
    monkeypatch.setenv("DATASETS_GRAPH_BASE_URL", "https://graph.invalid")
    monkeypatch.delenv("DATACOMMONS_SERVICE_NAME", raising=False)
    if service is not None:
        monkeypatch.setenv("DATACOMMONS_SERVICE_NAME", service)
    monkeypatch.setattr(job, "LiveBigQuery", lambda **kw: pytest.fail("opened BigQuery"))
    with pytest.raises(ValidationError, match="DATACOMMONS_SERVICE_NAME"):
        job.main([])


def test_service_is_required_only_for_publication(monkeypatch):
    env = dict(
        artifact_uri="gs://catalogue/",
        bq_connection="project.region.connection",
        graph_base_url="https://graph.invalid",
    )
    monkeypatch.delenv("DATACOMMONS_SERVICE_NAME", raising=False)
    assert job.JobSettings(**env, publish_documents=False).datacommons_service is None
    name = "projects/project/locations/region/services/dc"
    monkeypatch.setenv("DATACOMMONS_SERVICE_NAME", name)
    settings = job.JobSettings(**env, publish_documents=True)
    monkeypatch.delenv("DATACOMMONS_SERVICE_NAME")
    assert settings.datacommons_service == name


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("GRAPH_RELEASE_URI", "  "),
        ("GRAPH_DCP_BASE_URL", "https://other.invalid"),
    ],
)
def test_incomplete_graph_inputs_stop_before_clients(variable, value, monkeypatch):
    monkeypatch.setenv("DFO_PUBLISH_DOCUMENTS", "true")
    monkeypatch.setenv("ORIGIN_CATALOGUE_URI", "gs://catalogue/")
    monkeypatch.setenv("ORIGIN_CATALOGUE_BQ_CONNECTION", "project.region.connection")
    monkeypatch.setenv("DATASETS_GRAPH_BASE_URL", "https://graph.invalid")
    monkeypatch.setenv("DATACOMMONS_SERVICE_NAME", "projects/p/locations/r/services/dc")
    monkeypatch.setenv("GRAPH_RELEASE_URI", "gs://release/")
    monkeypatch.setenv("GRAPH_DCP_BASE_URL", "https://graph.invalid/")
    job.JobSettings().check_document_inputs()
    monkeypatch.setenv(variable, value)
    monkeypatch.setattr(job, "LiveBigQuery", lambda **kw: pytest.fail("opened BigQuery"))
    with pytest.raises(ValueError, match=variable):
        job.main([])
