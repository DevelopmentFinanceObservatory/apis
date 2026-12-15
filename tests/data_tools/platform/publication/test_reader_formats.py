"""Both producers must agree on both reader formats before touching a pointer."""

import json

import pytest

from dfo_data_tools.indexes.origin_catalogue.build import job as catalogue
from dfo_data_tools.indexes.origin_catalogue.build import verify as verify_catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.schema import CATALOGUE_FORMAT_VERSION
from dfo_data_tools.platform.publication.reader_formats import check_reader_formats
from dfo_data_tools.release.format import FORMAT
from dfo_data_tools.release.jobs import job as release


@pytest.fixture(params=["release", "catalogue"])
def stale_pins(monkeypatch, request):
    deployed = {"release": FORMAT, "catalogue": CATALOGUE_FORMAT_VERSION}
    deployed[request.param] += 1
    monkeypatch.setenv("DFO_GRAPH_READER_FORMATS", json.dumps(deployed))


@pytest.mark.parametrize("producer", [catalogue, release])
def test_both_producers_refuse_stale_formats_before_initialising_clients(stale_pins, producer):
    with pytest.raises(ValueError, match="graph_reader_formats"):
        producer.main([])


def test_catalogue_candidate_checks_pins_before_opening_pointer(stale_pins, tmp_path, capsys):
    assert verify_catalogue.main([tmp_path.as_uri()]) == 1
    assert "graph_reader_formats" in capsys.readouterr().err


def test_pins_are_optional_and_match_both_actual_readers(monkeypatch):
    monkeypatch.delenv("DFO_GRAPH_READER_FORMATS", raising=False)
    check_reader_formats()
    monkeypatch.setenv(
        "DFO_GRAPH_READER_FORMATS",
        json.dumps({"release": FORMAT, "catalogue": CATALOGUE_FORMAT_VERSION}),
    )
    check_reader_formats()
