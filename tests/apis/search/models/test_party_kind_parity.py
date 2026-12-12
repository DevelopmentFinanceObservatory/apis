"""The search vocabulary's `PartyKind` and `PartyClass` mirror the code index's, one value for
one."""

from __future__ import annotations

from typing import get_args

import pytest

from dfo_apis.search.models.terms.vocab import PartyClass as SearchPartyClass
from dfo_apis.search.models.terms.vocab import PartyKind as SearchPartyKind
from dfo_data_tools.indexes.code_index.model.types import PartyClass as IndexPartyClass
from dfo_data_tools.indexes.code_index.model.types import PartyKind as IndexPartyKind


@pytest.mark.parametrize(
    ("search", "index"),
    [
        pytest.param(SearchPartyKind, IndexPartyKind, id="party-kind"),
        pytest.param(SearchPartyClass, IndexPartyClass, id="party-class"),
    ],
)
def test_search_vocabulary_equals_the_code_index_vocabulary(search: object, index: object):
    assert set(get_args(search)) == set(get_args(index))
