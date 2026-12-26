"""Whether the values of a version are ranks, read from the steps that made it."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from dfo_apis.datasets.analysis.builds import ranks
from dfo_apis.stores.database.stored_facts import BuildFacts
from tests.apis.v2.support import facts_of

_POSITIONS = {"op": "rank", "input": "aid", "output": "position"}
_AMOUNTS = {"op": "rank", "input": "aid", "output": "amount"}


def _store(monkeypatch, datasets):
    """A store of `datasets`, each the steps of `spec_<name>` and the inputs of its one version
    `cv_<name>`, that lists the definitions it reads."""
    read = []

    def definitions(tx, ids):
        read.extend(ids)
        found = {f"spec_{name}": steps for name, (steps, _) in datasets.items()}
        documents = {each: {"steps": found[each]} if found[each] else {} for each in ids}
        return set(), {
            each: SimpleNamespace(identity_bytes=json.dumps(document))
            for each, document in documents.items()
        }

    def namings(tx, ids):
        return {
            each: SimpleNamespace(
                dataset_id=each.replace("cv_", "spec_"), inputs=datasets[each[3:]][1]
            )
            for each in ids
        }

    monkeypatch.setattr(ranks, "read_stored_definitions", definitions)
    monkeypatch.setattr(ranks, "get_namings", namings)
    return SimpleNamespace(transaction=lambda deadline=None: nullcontext()), read


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([_POSITIONS], True),
        ([_AMOUNTS], False),
        ([_POSITIONS, {"op": "filter", "input": "s0"}], True),
        ([_POSITIONS, {"op": "aggregate", "input": "s0", "operation": "min"}], True),
        ([_POSITIONS, {"op": "growth", "input": "s0", "operation": "difference"}], False),
        ([_POSITIONS, {"op": "compare", "input": "s0", "of": "s0"}], False),
        ([_POSITIONS, {"op": "join", "input": "s0", "of": "aid"}], False),
        ([_POSITIONS, _POSITIONS, {"op": "join", "input": "s0", "of": "s1"}], True),
        ([{"op": "filter", "input": "placed"}], True),
        ([{"op": "filter", "input": "aid"}], False),
        ([], False),
    ],
)
def test_the_values_are_ranks_where_every_side_gives_positions(monkeypatch, steps, expected):
    inputs = {"aid": "cv_aid", "placed": "cv_placed"}
    named = [{**step, "as": f"s{index}"} for index, step in enumerate(steps)]
    placed = [{**_POSITIONS, "as": "top"}]
    store, _ = _store(
        monkeypatch,
        {"made": (named, inputs), "placed": (placed, {"aid": "cv_aid"}), "aid": ([], {})},
    )
    version = SimpleNamespace(dataset_id="spec_made", inputs=inputs, facts=facts_of())

    assert ranks.holds_ranks(version, datasets=store) is expected


@pytest.mark.parametrize(
    ("inputs", "facts"),
    [({}, facts_of()), ({"aid": "cv_aid"}, facts_of(build=BuildFacts(keeps_amounts=True)))],
)
def test_a_version_of_amounts_is_known_without_a_read(inputs, facts):
    version = SimpleNamespace(dataset_id="spec_made", inputs=inputs, facts=facts)

    assert not ranks.holds_ranks(version, datasets=None)
