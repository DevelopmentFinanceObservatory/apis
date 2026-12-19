"""Puts `tools/` on the import path, where `capture_client_contract.py`
imports `validate_client_contract` from when it runs as a script."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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
