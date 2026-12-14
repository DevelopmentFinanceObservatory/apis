"""Losing the live UN terms cache cannot block an otherwise publishable catalogue."""

import pytest

from dfo_apis.graph.doors import release_documents as documents
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.origin_catalogue.build import job
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import candidate_catalogue
from tests.apis.graph.test_catalogue_staging import producer as producer
from tests.apis.graph.test_release_documents import release as release
from tests.data_tools.indexes.origin_catalogue.support import encode_sample


def test_catalogue_can_publish_with_cold_un_terms(producer, monkeypatch):
    root, settings = producer
    monkeypatch.setenv("ORIGIN_CATALOGUE_UN_SYSTEM_ENABLED", "true")

    def outage(**kwargs):
        raise GraphReadError("UN unavailable")

    monkeypatch.setattr(documents, "build_un_terms", outage)
    build = encode_sample()
    assert job._publish(settings, build, expected_generation=None)
    with bound_catalogue(candidate_catalogue(build, un_system_enabled=True)):
        bundle = documents._read(root)
        assert bundle.un_terms is None and bundle.un_stamp is None
        assert "un_system" in bundle.origins
        with pytest.raises(GraphReadError):
            documents._prepare(root, current_release().loaded, documents.current_catalogue())
