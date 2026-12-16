"""Deployment verification compares Terraform's preflight with the candidate image."""

import json

import pytest

from dfo_data_tools.indexes.origin_catalogue.tables.schema import CATALOGUE_FORMAT_VERSION
from dfo_data_tools.release.format import FORMAT
from dfo_data_tools.release.jobs import verify


@pytest.mark.parametrize("change", ["release", "catalogue", None])
def test_candidate_checks_reader_pins_before_opening_pointer(tmp_path, monkeypatch, capsys, change):
    versions = {"release": FORMAT, "catalogue": CATALOGUE_FORMAT_VERSION}
    if change:
        versions[change] += 1
    monkeypatch.setenv("DFO_GRAPH_READER_FORMATS", json.dumps(versions))
    monkeypatch.setenv("GRAPH_RELEASE_URI", tmp_path.as_uri())
    assert verify.main() == (verify.REFUSED if change else verify.NO_POINTER)
    if change:
        assert "graph_reader_formats" in capsys.readouterr().out
