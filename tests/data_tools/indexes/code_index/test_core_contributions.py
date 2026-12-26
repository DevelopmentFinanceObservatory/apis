"""Which reads leave a provider's core contributions out of its own figure."""

from __future__ import annotations

import pytest

from dfo_data_tools.indexes.code_index.model.scope_conventions import BILATERAL_SOURCES
from dfo_data_tools.indexes.code_index.views.core_contributions import (
    counts_bilateral_flows_alone,
)
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_INDEX = load_index(INDEX_FIXTURE)
_KENYA = frozenset({"country/KEN"})
_UNICEF = "UnitedNationsChildrensFund"


@pytest.mark.parametrize(
    ("dataset", "code", "destinations", "composite", "alone"),
    [
        pytest.param("provenance/OECDCreditorReportingSystem", None, None, False, True, id="crs"),
        pytest.param("provenance/OECDDAC1", "DAC1AidType1010", None, False, False, id="dac1-total"),
        pytest.param(
            "provenance/OECDDAC1", "DAC1AidType1015", None, False, True, id="dac1-bilateral"
        ),
        pytest.param(
            "provenance/OECDDAC2A", "DAC2aAidType206", _KENYA, False, True, id="dac2a-to-a-country"
        ),
        pytest.param(
            "provenance/OECDDAC2A", "DAC2aAidType206", None, False, False, id="dac2a-to-everyone"
        ),
        pytest.param(
            "provenance/OECDDAC2A",
            "DAC2aAidType206",
            _KENYA | {_UNICEF},
            False,
            False,
            id="dac2a-to-an-agency-too",
        ),
        pytest.param(
            "provenance/OECDDAC2A", "DAC2aAidType206", None, True, True, id="dac2a-bilateral-side"
        ),
        pytest.param(
            "provenance/ONEImputedMultilateralSectors",
            "DAC2aAidType106",
            _KENYA,
            False,
            False,
            id="imputed",
        ),
        pytest.param(
            "dataset/InternationalAidTransparencyInitiative",
            None,
            _KENYA,
            False,
            False,
            id="iati",
        ),
    ],
)
def test_a_read_leaves_core_contributions_out_where_its_dataset_or_total_says_so(
    dataset: str,
    code: str | None,
    destinations: frozenset[str] | None,
    composite: bool,
    alone: bool,
) -> None:
    variables = [
        row.dcid
        for row in _INDEX.statvars
        if row.datasets == (dataset,)
        and (code is None or code in row.constraint_properties.values())
    ]
    datasets = {dataset, *(source.composite for source in BILATERAL_SOURCES if composite)}

    def read(stat_vars: list[str]) -> bool:
        return counts_bilateral_flows_alone(
            _INDEX, stat_vars=stat_vars, datasets=datasets, destinations=destinations
        )

    assert variables
    assert read(variables[:5]) is alone
    assert read([*variables[:5], "Unlisted"]) is False
