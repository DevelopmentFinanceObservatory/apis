"""A stored identity keeps its selected options across independent compilations."""

import pytest

from dfo_apis.search.models.spec.scope import PartScope
from dfo_apis.search.scope.stored_scope import read_stored_scope
from tests.apis.search.scope import test_whole_option as fixture
from tests.apis.search.scope._axes import switch


def test_repeated_edits_start_from_the_stored_identity(monkeypatch: pytest.MonkeyPatch):
    total, _ = fixture._total_base(monkeypatch)
    coverage = fixture._facts().coverage
    bilateral = fixture._switched(total, "provider:bilateral").compiled.identity
    stored = read_stored_scope(bilateral, identity_version="spec1", coverage=coverage)

    changed = stored.compile([switch("provider:multilateral")])
    assert isinstance(changed, PartScope)
    assert (
        changed.compiled.identity
        == fixture._switched(total, "provider:multilateral").compiled.identity
    )

    original = stored.compile()
    assert isinstance(original, PartScope)
    assert original.compiled.identity == bilateral
