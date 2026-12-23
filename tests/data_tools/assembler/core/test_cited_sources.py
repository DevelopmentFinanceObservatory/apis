"""The refs a version cites a composite's rows by, where a card test does not reach."""

from __future__ import annotations

import pytest

from dfo_data_tools.assembler.core.cited_sources import cited_sources
from dfo_data_tools.indexes.code_index.model.declarations import CRS, CRS_INCLUSIVE

_IMPUTED = "provenance/ONEImputedMultilateralSectors"


@pytest.mark.parametrize(
    ("manifest", "cited"),
    [
        pytest.param({}, (CRS, _IMPUTED), id="computed-version-citing-nothing"),
        pytest.param(
            {"citation": {"sources": [{"ref": _IMPUTED}, {"ref": "provenance/Other"}]}},
            (_IMPUTED,),
            id="computed-version-citing-one-table",
        ),
        pytest.param(
            {
                "trace": {
                    "components": [
                        {"provenance": CRS, "stat_vars": ["dcid:A"]},
                        {"provenance": None, "stat_vars": ["dcid:B"]},
                    ]
                }
            },
            (CRS,),
            id="a-component-that-found-no-source",
        ),
    ],
)
def test_a_composite_s_rows_are_cited_by_the_tables_its_version_has(manifest, cited):
    assert cited_sources(manifest, provenance=CRS_INCLUSIVE, stat_var="dcid:B") == cited
