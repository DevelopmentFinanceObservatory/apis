"""Every source name the parser gives resolves to a source that serves data.

The parser gives a source one name, not the query's words for it (`TargetSource.name`):
search-ft's `parser.conventions.SOURCE_NAMES` maps each written form to that name, so
"DAC Table 2a" and "OECD DAC2a" both read "DAC2a". A name the source dictionary cannot
resolve (`scope.sources.match_source_words`) refuses `source_not_resolved` and reports
the query's words as not applied, so a name the registry has no alias for fails here, in
CI, before a live query meets it. The names are listed here because the contract copy
carries no closed list of them: its schema types `name` as free text.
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

# The names search-ft's `SOURCE_NAMES` gives, its distinct values.
_RESOLVED = (
    "BEA", "BIS", "BLS", "CRS", "CSO", "DAC", "DAC1", "DAC2a", "DAC2b",
    "Department of Statistics Singapore", "FAO", "IDS", "ILO", "ITU",
    "Imputed Multilateral Sectors", "National Statistical Institute of Poland",
    "SDG Global Database", "Statistics Canada", "UN", "WDI", "WEO",
)  # fmt: skip
# Those the catalogue and the registry do not resolve today.
_UNRESOLVED = (
    "BTR", "Climate-related Development Finance", "DTM", "HDRO", "KOSA", "MOSPI", "OCHA",
    "ONE Data Climate Finance", "RBI", "TOSSD",
)  # fmt: skip


@pytest.mark.parametrize(
    "name",
    [
        *_RESOLVED,
        *(
            pytest.param(
                name,
                marks=pytest.mark.xfail(strict=True, reason="no catalogue name or alias"),
            )
            for name in _UNRESOLVED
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
