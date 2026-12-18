"""The stretches of a query that no reading of it claims (`source_spans.unclaimed_stretches`)."""

from __future__ import annotations

import pytest

from dfo_apis.search.reading.matches.source_spans import unclaimed_stretches

_COMPARE = "compare aid to health and education"


@pytest.mark.parametrize(
    ("query", "claimed", "read", "stretches"),
    [
        pytest.param(_COMPARE, ["health aid", "education aid"], {0}, (), id="all-claimed"),
        pytest.param(
            _COMPARE,
            ["health aid", "education aid"],
            set(),
            ("compare",),
            id="connective-unread",
        ),
        pytest.param(
            "maternal health ODA to Kenya in 2020",
            ["health ODA", "Kenya", "2020"],
            set(),
            ("maternal",),
            id="modifier",
        ),
        pytest.param(
            "Germany attributed climate finance commitments 2022",
            ["climate finance commitments", "Germany", "2022"],
            set(),
            ("attributed",),
            id="a-measure-word-outside-the-variable",
        ),
        pytest.param(
            "aid attributed to donors from Japan, in real terms",
            ["aid", "Japan"],
            set(),
            ("attributed to donors", "real terms"),
            id="a-function-word-joins-a-stretch",
        ),
    ],
)
def test_unclaimed_stretches_are_the_runs_of_words_nothing_claims(query, claimed, read, stretches):
    """A claimed word or a read connective ends a stretch, and a function word joins the
    words around it."""
    read_connectives = frozenset(read)
    assert (
        unclaimed_stretches(query, claimed=claimed, read_connectives=read_connectives) == stretches
    )
