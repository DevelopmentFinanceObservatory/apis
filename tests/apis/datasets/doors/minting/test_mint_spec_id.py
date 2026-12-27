"""Tests `spec_id` registry hits and misses, sidecar checks, member
reproducibility, scope surgery, and wide-member enumeration. Registry and
materialisation are real; graph, SDMX, and artifact storage are faked.
"""

from __future__ import annotations

import pytest

from dfo_apis.datasets.identities.surgery import apply_scope_surgery
from dfo_apis.datasets.models.options import Scope
from dfo_apis.stores.specs.identity import recompute_identity

# Defaults apply when scope surgery clears the `facets` member.


@pytest.mark.parametrize(
    ("scope_entities", "open_roles"),
    [
        ({"creditor": ["country/CHN"]}, None),
        ({"origin": ["country/CHN"], "destination": ["country/GHA"]}, None),
        ({"destination": ["country/GHA"]}, ["origin"]),
        ({"debtor": ["country/GHA"]}, ["origin"]),
        ({}, ["origin"]),
    ],
)
def test_apply_scope_surgery_closes_an_open_role_the_scope_binds(scope_entities, open_roles):
    """A role the scope binds leaves `open_roles`, matched by axis whatever the key's
    spelling, and every other open role stays."""
    identity = {
        "identity_version": "spec1",
        "shape": {"kind": "statvar_schema", "measured_property": "amount"},
        "slots": [],
        "entities": {"destination": ["country/NGA"]},
        "open_roles": ["origin"],
        "requested_window": {"kind": "all"},
    }

    surgered = apply_scope_surgery(identity, scope=Scope(entities=scope_entities))

    assert surgered["entities"] == scope_entities
    assert surgered.get("open_roles") == open_roles
    recompute_identity(surgered)


def test_apply_scope_surgery_clears_facets_by_deleting_the_key():
    """Clearing `facets` deletes the key, matching fresh identity documents.

    An empty object hashes to the same spec id but differs from the fresh document's sparse shape.
    """
    identity = {
        "identity_version": "spec1",
        "shape": {"kind": "stat_var", "id": "TestStatVar"},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
        "facets": {"unit": {"state": "value", "ref": "USD"}},
    }

    surgered = apply_scope_surgery(identity, scope=Scope(facets={}))

    assert "facets" not in surgered
    cleared_by_delete = recompute_identity(surgered)
    cleared_by_empty_dict = recompute_identity({**surgered, "facets": {}})
    assert cleared_by_delete.spec_id == cleared_by_empty_dict.spec_id


# More than the 4,000-candidate cap, with a set-bound slot that prevents the
# truncated reverse-arc page from proving completeness, so the walk reads the whole set.
