"""`check-families` fails when a source with data is in no family of the identity taxonomy."""

import json
from types import SimpleNamespace

import pytest

from dfo_apis.maintenance import cli, family_coverage
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    BASE,
    UN_SYSTEM,
    ProvenanceRow,
    SourceRef,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import restrictive_catalogue


def _row(ref: str, *, segment: str | None = None) -> ProvenanceRow:
    return ProvenanceRow(
        id=ref,
        data_commons=UN_SYSTEM if segment else BASE,
        source=SourceRef(ref=ref, label=ref),
        name=ref,
        url="https://example.org",
        segment=segment,
    )


@pytest.mark.parametrize(
    ("observing", "unplaced"),
    [
        (("dc/base/WHO_COVID19",), ["undata/p/New"]),
        (("dc/base/WHO_COVID19", "dc/base/New"), ["dc/base/New", "undata/p/New"]),
    ],
)
def test_a_source_with_data_and_no_family_fails(
    observing, unplaced, monkeypatch: pytest.MonkeyPatch, capsys
):
    """`dc/base/New` counts only where it has a variable."""
    catalogue = restrictive_catalogue(
        provenances=[
            _row("dc/base/WHO_COVID19"),
            _row("dc/base/New"),
            _row("undata/p/New", segment="new"),
        ],
        base_variables={"Count_Person": (observing, ("country/POL",))},
        scan_places=["country/POL"],
    )
    monkeypatch.setattr(
        family_coverage,
        "get_catalogue_service",
        lambda: SimpleNamespace(snapshot=lambda: catalogue),
    )

    assert cli.main(["check-families"]) == 1
    line = json.loads(capsys.readouterr().out)
    assert (line["severity"], line["unplaced"]) == ("ERROR", unplaced)


def test_every_source_placed_passes(monkeypatch: pytest.MonkeyPatch, capsys):
    catalogue = restrictive_catalogue(provenances=[_row("dc/base/New")])
    monkeypatch.setattr(
        family_coverage,
        "get_catalogue_service",
        lambda: SimpleNamespace(snapshot=lambda: catalogue),
    )

    assert cli.main(["check-families"]) == 0
    assert json.loads(capsys.readouterr().out)["severity"] == "INFO"
