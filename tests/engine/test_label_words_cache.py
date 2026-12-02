"""`_label_words` is a cached pure function, and `_member_names` reads through the cache."""

from typing import cast

import pytest

from search.engine.region import phase_rank_bind
from search.engine.region.phase_rank_bind import ShapeDraft

SHAPE: ShapeDraft = cast(ShapeDraft, object())  # the patched arc reader ignores it
LABELS = [
    "Nominal gross domestic product",
    "Official Development Assistance",
    "Population, female",
    "Refugees by country of asylum",
    "Aid given",
    "",
    "  ",
]


@pytest.mark.parametrize("label", LABELS)
def test_label_words_matches_uncached(label):
    cached = phase_rank_bind._label_words
    assert cached(label) == cached.__wrapped__(label)
    assert isinstance(cached(label), frozenset)


def test_member_names_hits_cache(monkeypatch):
    arcs = {f"m{i}": {} for i in range(3)}
    monkeypatch.setattr(phase_rank_bind, "shape_population_arcs", lambda shape: arcs)
    monkeypatch.setattr(
        phase_rank_bind, "read_name", lambda _arcs, dcid: "Unique cache probe label"
    )
    phase_rank_bind._member_names(SHAPE)
    hits = phase_rank_bind._label_words.cache_info().hits
    phase_rank_bind._member_names(SHAPE)
    assert phase_rank_bind._label_words.cache_info().hits == hits + len(arcs)
