"""`index_family` must return, over a grid of identities, what the index rows decide
(`family_grid.asked_family`).
"""

from __future__ import annotations

import pytest

from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.members import (
    MemberQuery,
    SourceNotInFamily,
    deciding_query,
    index_family,
)
from tests.data_tools.indexes.code_index.family_grid import (
    asked_family,
    five_tuple_rows,
    grid_identities,
    role_class_rows,
    shared_five_tuples,
)
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index
from tests.data_tools.indexes.code_index.views.test_elect_dataset import (
    CHANNEL,
    PLAIN,
    TABLES,
    code_index_of,
    dataset,
    not_declared,
    split_index,
    statvar_row,
)


def _disjoint_split_index() -> CodeIndex:
    return code_index_of(
        statvar_row("plain_health_ngo", {"sector": "Health", CHANNEL: "NGO"}, PLAIN),
        statvar_row("tables_health", {"sector": "Health"}, TABLES),
        datasets=(dataset(PLAIN, rank=0), dataset(TABLES, rank=1)),
        declarations=(not_declared("sector"), not_declared(CHANNEL)),
    )


_INDEXES = {
    "fixture": lambda: load_index(INDEX_FIXTURE),
    "one-family": lambda: split_index(sparse=False),
    "split": lambda: split_index(sparse=True),
    "disjoint-split": _disjoint_split_index,
}


def _resolved(index: CodeIndex, query) -> tuple:
    try:
        family = index_family(index, query)
    except SourceNotInFamily as refusal:
        return ("refused", frozenset(refusal.candidates))
    if family is None:
        return ("undecided",)
    return ("family", family.provenance, frozenset(row.dcid for row in family.rows))


@pytest.mark.parametrize("name", _INDEXES)
def test_the_index_rows_decide_the_family_of_every_grid_identity(name: str):
    """DAC1 and DAC2a share the five-tuple of net disbursements as a share of GNI until DAC2a's
    recipient denominators land, so the grid has a shared five-tuple with a denominator.
    """
    index = _INDEXES[name]()
    rows = {
        five_tuple: five_tuple_rows(index, five_tuple) for five_tuple in shared_five_tuples(index)
    }
    outcomes = dict.fromkeys(("refused", "undecided", "family", "no row", "fewer slots"), 0)
    disagreements = []

    for identity in grid_identities(index):
        query = MemberQuery(identity).family_query(index)
        asked = asked_family(rows[query.five_tuple], query)
        resolved = _resolved(index, query)
        if asked.refused is not None:
            expected = [("refused", asked.refused)]
        elif not asked.decided:
            expected = [("undecided",)]
        else:
            # A query naming no dataset elects one its keys select.
            expected = [
                ("family", dataset, role_class_rows(index, found, query.role_keys))
                for dataset, found in asked.rows.items()
                if found
            ] or [("family", None, frozenset())]
        outcomes["no row" if resolved[1:] == (None, frozenset()) else resolved[0]] += 1
        outcomes["fewer slots"] += deciding_query(index, query) is not query
        if resolved not in expected:
            disagreements.append((identity, resolved[:2], [found[:2] for found in expected]))
        elif (deciding := deciding_query(index, query)) is not query and (
            _resolved(index, deciding) != resolved
        ):
            disagreements.append((identity, "the deciding query resolves another family"))

    assert not disagreements, f"{len(disagreements)} disagree; first: {disagreements[0]!r}"
    # The one-family index cannot produce a refusal.
    if name == "one-family":
        assert outcomes.pop("refused") == 0
    assert all(outcomes.values()), outcomes
