"""`_label_words` is a cached pure function, and `_member_names` reads through the cache."""

from typing import cast

import pytest

from dfo_apis.search.resolve.election.rank_bind import phase as phase_rank_bind
from dfo_apis.search.resolve.election.rank_bind.phase import ShapeDraft

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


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
def test_label_words_returns_a_frozenset(label):
    assert isinstance(phase_rank_bind._label_words(label), frozenset)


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
