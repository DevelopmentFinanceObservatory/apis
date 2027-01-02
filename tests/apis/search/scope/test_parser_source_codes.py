"""Every name search-ft's `SOURCE_NAMES` gives resolves to a source that serves data, or a live
query refuses `source_not_resolved`. The contract copy has no closed list of the names.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.scope.sources import (
    SourceCollection,
    build_source_dictionary,
    match_source_words,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from tests.apis.search.scope.test_source_scope import catalogue  # noqa: F401  # the fixture

_RESOLVED = (
    "BEA", "BIS", "BLS", "CRS", "CSO", "DAC", "DAC1", "DAC2a", "DAC2b",
    "Department of Statistics Singapore", "DTM", "FAO", "HDRO", "IDS", "ILO", "ITU",
    "Imputed Multilateral Sectors", "KOSA", "MOSPI", "National Statistical Institute of Poland",
    "OCHA", "RBI", "SDG Global Database", "Statistics Canada", "UN", "WDI", "WEO",
)  # fmt: skip
# Aliased to a provenance the code index declares, which this fixture catalogue does not list.
_NOT_IN_FIXTURE = ("BTR", "Climate-related Development Finance", "ONE Data Climate Finance")
# TOSSD's series sit in the UN SDG database, which publishes much else.
_NO_SOURCE = ("TOSSD",)


@pytest.mark.parametrize(
    "name",
    [
        *_RESOLVED,
        *(
            pytest.param(
                name,
                marks=pytest.mark.xfail(strict=True, reason="not in the fixture catalogue"),
            )
            for name in _NOT_IN_FIXTURE
        ),
        *(
            pytest.param(
                name, marks=pytest.mark.xfail(strict=True, reason="no source stands for it")
            )
            for name in _NO_SOURCE
        ),
    ],
)
def test_a_parser_source_name_resolves_to_a_source_serving_data(
    catalogue: CatalogueSnapshot,  # noqa: F811  # the imported fixture
    name: str,
) -> None:
    dictionary = build_source_dictionary(catalogue.provenance_rows())
    named = match_source_words(dictionary, name)
    references = named.members if isinstance(named, SourceCollection) else named
    assert any(dictionary.provenances.get(reference.ref) for reference in references), name
