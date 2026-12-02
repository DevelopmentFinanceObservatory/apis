"""The code index serves the declared measure equivalences
(`code_index.types.MeasureEquivalence`) with the datasets it declares, and refuses malformed
ones."""

from __future__ import annotations

import gzip
import json

import pytest

from code_index import IndexFormatError
from code_index.declarations import MEASURE_EQUIVALENCES
from code_index.loader import parse_index
from code_index.types import MeasureEquivalence
from tests.code_index.support import INDEX_FIXTURE

_CRS = "provenance/OECDCreditorReportingSystem"
_DAC1 = "provenance/OECDDAC1"
_DAC2A = "provenance/OECDDAC2A"
_IATI = "dataset/InternationalAidTransparencyInitiative"


def _document() -> dict:
    with gzip.open(INDEX_FIXTURE) as handle:
        return json.load(handle)


def test_the_fixture_index_serves_the_declared_equivalences():
    index = parse_index(_document(), source="fixture")

    assert index.measure_equivalences == MEASURE_EQUIVALENCES
    assert _IATI in index.equivalent_datasets(_DAC2A)
    assert _DAC2A not in index.equivalent_datasets(_DAC2A)


def test_the_loader_serves_the_declared_datasets_of_a_group():
    """A dataset the index does not declare is left out of its group, and a group left with
    fewer than two is not served."""
    index = parse_index(
        _document(),
        source="fixture",
        equivalences=(
            MeasureEquivalence(id="flows", datasets=(_CRS, "provenance/Unknown", _IATI)),
            MeasureEquivalence(id="lonely", datasets=(_DAC2A, "provenance/Missing")),
        ),
    )

    assert index.measure_equivalences == (MeasureEquivalence(id="flows", datasets=(_CRS, _IATI)),)
    assert index.equivalent_datasets(_CRS) == {_IATI}
    assert index.equivalent_datasets(_DAC2A) == frozenset()


@pytest.mark.parametrize(
    "equivalences",
    [
        (MeasureEquivalence(id="one", datasets=(_CRS,)),),
        (MeasureEquivalence(id="twice", datasets=(_CRS, _CRS)),),
        (
            MeasureEquivalence(id="same", datasets=(_CRS, _IATI)),
            MeasureEquivalence(id="same", datasets=(_DAC2A, _DAC1)),
        ),
        (
            MeasureEquivalence(id="a", datasets=(_CRS, _IATI)),
            MeasureEquivalence(id="b", datasets=(_DAC2A, _IATI)),
        ),
    ],
    ids=["one-dataset", "repeated-dataset", "repeated-id", "shared-dataset"],
)
def test_the_loader_refuses_a_malformed_group(equivalences: tuple[MeasureEquivalence, ...]):
    with pytest.raises(IndexFormatError):
        parse_index(_document(), source="fixture", equivalences=equivalences)
