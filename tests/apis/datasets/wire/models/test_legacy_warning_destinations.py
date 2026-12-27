"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import pytest

from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from tests.apis.datasets._description_doubles import GROUPBY_OPTIONS
from tests.apis.datasets._legacy_description_doubles import (
    datasets_client,
    mint_definition,
    mint_family,
)
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.test_remint_returns_persisted_version import _StaleCatalogue
from tests.apis.datasets.versions.manifests import test_manifest_facet_warnings as facet_fixture
from tests.apis.datasets.wire.models.test_warning_destinations import (
    _codes,
    _require_diagnostics,
)


def _client(store: FakeVersionRecordDatasetStore, **kwargs):
    _require_diagnostics()
    return datasets_client(store, with_description_store=False, **kwargs)


def test_a_new_mint_reports_an_undeclared_processing_level_as_a_diagnostic() -> None:
    manifest = mint_definition(_client(FakeVersionRecordDatasetStore()))

    assert "processing_level_undeclared" not in _codes(manifest, "warnings")
    assert "processing_level_undeclared" in _codes(manifest, "diagnostics")


def test_a_new_mint_reports_a_stale_origin_catalogue_as_a_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client(FakeVersionRecordDatasetStore())
    monkeypatch.setattr(get_catalogue_service(), "snapshot", lambda: _StaleCatalogue())

    manifest = mint_definition(client)

    assert "origin_catalogue_stale" not in _codes(manifest, "warnings")
    assert "origin_catalogue_stale" in _codes(manifest, "diagnostics")


def test_a_new_collapse_reports_its_sum_as_a_step_and_not_a_warning() -> None:
    store = FakeVersionRecordDatasetStore()
    client = _client(store, fixture="family")

    manifest = mint_family(client, options=GROUPBY_OPTIONS)
    snapshot = client.get(
        f"/api/datasets/{manifest['definition']['spec_id']}/{manifest['content_version']}"
    )

    assert snapshot.status_code == 200, snapshot.text
    for served in (manifest, snapshot.json()):
        assert "stat_vars_summed" not in _codes(served, "warnings")
        assert "stat_vars_summed" not in _codes(served, "diagnostics")


def test_a_new_mint_reports_its_choice_of_source_as_a_step_and_not_a_warning() -> None:
    _require_diagnostics()
    facets = {
        facet_fixture._STAT_VAR_A: [facet_fixture._WINNING_FACET, facet_fixture._DISAGREEING_FACET]
    }
    client = facet_fixture._client(
        graph=facet_fixture._graph(facets),
        csv_by_stat_var=facet_fixture._csv_by_stat_var(facets),
        coverage=facet_fixture._coverage_service(facets),
    )

    response = client.post(
        "/api/datasets", json=facet_fixture._body(statvars=[facet_fixture._REF_A])
    )

    assert response.status_code == 200, response.text
    manifest = response.json()
    assert facet_fixture._facet_entry(manifest, "provenance")["basis"] == "deployment_fallback"
    assert "facet_default_selected" not in _codes(manifest, "warnings")
    assert "facet_default_selected" not in _codes(manifest, "diagnostics")
