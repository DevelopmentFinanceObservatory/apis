"""Puts `tools/` on the import path, where `capture_client_contract.py`
imports `validate_client_contract` from when it runs as a script.

`TOOLS_TESTS_SHARD=k/N` runs the k-th of N shards, the collected tests whose
index modulo N is k - 1. The other tests are reported as deselected, so each
shard's summary counts the whole suite, and the N shards together run every
test once. CI runs the shards in parallel, with N taken from the size of the
job matrix, because most of the suite's time goes to the cases of
`test_a_broken_contract_is_reported`, each a full validation of the client
contract."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_SHARD_VARIABLE = "TOOLS_TESTS_SHARD"


def _shard() -> tuple[int, int] | None:
    """The 1-based shard and the shard count, or None when the variable is
    unset or empty."""
    value = os.environ.get(_SHARD_VARIABLE, "")
    if not value:
        return None
    index, slash, total = value.partition("/")
    if slash and index.isdigit() and total.isdigit():
        shard, count = int(index), int(total)
        if 1 <= shard <= count:
            return shard, count
    raise pytest.UsageError(
        f"{_SHARD_VARIABLE}={value!r}: expected k/N with 1 <= k <= N, such as 1/8"
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Runs after every other hook has filtered or reordered the tests, so
    the shards partition the list that would otherwise run."""
    shard = _shard()
    if shard is None:
        return
    index, count = shard
    kept = [item for at, item in enumerate(items) if at % count == index - 1]
    dropped = [item for at, item in enumerate(items) if at % count != index - 1]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = kept


def _family(population: str) -> dict:
    """A family with no variables, members or bindings, of the five-tuple `population`'s."""
    five_tuple = f"{population}|count|measuredValue||"
    return {
        "composite_sources": [],
        "dataset_invariants": {},
        "datasets": [],
        "five_tuple": five_tuple,
        "id": f"@{five_tuple}",
        "invariants": {},
        "key_sets": [["age"]],
        "members": {},
        "opt_in": False,
        "properties": ["age"],
    }


@pytest.fixture
def small_taxonomy() -> dict:
    """A two-family identity taxonomy, as `scripts/identity_taxonomy.py` writes one, for the
    identity rules checks, which would otherwise read the packaged file of several thousand
    families."""
    return {
        "catalogue_build": "build",
        "content_hash": "0" * 64,
        "expansions": {},
        "exporter_commit": "0" * 40,
        "families": [_family("Person"), _family("Household")],
        "release": "0" * 64,
        "variables": [],
    }
