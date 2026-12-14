"""`apply_edit` over the contract's edit cases.

The base is the R01 fixture's roles dataset, aid from Germany to Kenya, the dataset the
contract's conformance cases edit (`contract/v2/test_trial_conformance.py`).
"""

import copy
import json
from pathlib import Path

import pytest

from dfo_apis.datasets.identities.edit import EditRefused, apply_edit

_R01 = json.loads(
    (Path(__file__).parents[4] / "contract" / "v2" / "fixtures" / "R01.json").read_text()
)
BASE = _R01["datasets"][_R01["ids"]["roles"]]["definition"]


@pytest.mark.parametrize(
    ("edit", "roles"),
    [
        pytest.param(
            {"clear": ["roles.provider"]}, {"recipient": ["country/KEN"]}, id="clear-alone"
        ),
        pytest.param(
            {
                "set": {"roles": {"recipient": ["country/KEN", "country/UGA"]}},
                "clear": ["roles.provider"],
            },
            {"recipient": ["country/KEN", "country/UGA"]},
            id="set-with-clear",
        ),
        pytest.param(
            {"set": {"roles": {"recipient": ["country/KEN", "country/UGA"]}}},
            {"provider": ["country/DEU"], "recipient": ["country/KEN", "country/UGA"]},
            id="role-merge-keeps-germany",
        ),
        pytest.param(
            {"set": {"roles": {"provider": ["country/DEU", "country/FRA"]}}},
            {"provider": ["country/DEU", "country/FRA"], "recipient": ["country/KEN"]},
            id="provider-merge-keeps-recipient",
        ),
    ],
)
def test_set_merges_roles_by_key_and_clear_unstates(edit, roles):
    before = copy.deepcopy(BASE)
    edited = apply_edit(BASE, set=edit.get("set"), clear=edit.get("clear"))
    assert edited["roles"] == roles
    assert {k: v for k, v in edited.items() if k != "roles"} == {
        k: v for k, v in BASE.items() if k != "roles"
    }
    assert before == BASE


def test_whole_members_replace_and_facets_merge_with_null_kept():
    edited = apply_edit(
        BASE,
        set={
            "window": {"kind": "latest"},
            "unit": {"currency": "EUR", "prices": "constant", "base_year": 2020},
            "facets": {"measurement_method": None},
            "shape": BASE["shape"],
        },
    )
    assert edited["window"] == {"kind": "latest"}
    assert edited["unit"] == {"currency": "EUR", "prices": "constant", "base_year": 2020}
    assert edited["facets"] == {"provenance": "dc/s/OECD_DAC2a", "measurement_method": None}


def test_clearing_the_last_member_of_a_group_drops_the_group():
    opened = apply_edit(BASE, set={"open_roles": ["provider"]}, clear=["roles.provider"])
    assert opened["open_roles"] == ["provider"]
    closed = apply_edit(opened, clear=["open_roles.provider", "facets.provenance"])
    assert "open_roles" not in closed
    assert "facets" not in closed


@pytest.mark.parametrize(
    ("edit", "code", "pointer"),
    [
        pytest.param({}, "request_invalid", None, id="neither-member"),
        pytest.param({"clear": []}, "request_invalid", "/clear", id="empty-clear"),
        pytest.param({"clear": ["bogus"]}, "request_invalid", "/clear/0", id="bad-path"),
        pytest.param(
            {"set": {"roles": {"mars": ["x"]}}}, "request_invalid", "/set/roles/mars", id="role"
        ),
        pytest.param(
            {"set": {"roles": {"recipient": []}}},
            "request_invalid",
            "/set/roles/recipient",
            id="empty-role",
        ),
        pytest.param({"set": {"family": "crs"}}, "request_invalid", "/set/family", id="set-member"),
        pytest.param(
            {"set": {"shape": {"measure": "dc/topic/Debt"}}},
            "edit_changes_shape",
            "/set/shape",
            id="shape",
        ),
        pytest.param(
            {"set": {"roles": {"recipient": ["country/UGA"]}}, "clear": ["roles.recipient"]},
            "conflicting_requested_options",
            "/clear/0",
            id="set-and-clear-one-path",
        ),
        pytest.param(
            {"set": {"open_roles": ["recipient"]}},
            "conflicting_requested_options",
            "/set",
            id="bound-and-open",
        ),
    ],
)
def test_an_edit_the_merge_cannot_apply_refuses(edit, code, pointer):
    with pytest.raises(EditRefused) as refused:
        apply_edit(BASE, set=edit.get("set"), clear=edit.get("clear"))
    assert (refused.value.code, refused.value.pointer) == (code, pointer)


def test_a_derived_base_refuses_request_invalid():
    derived = {"identity_version": 2, "inputs": {"aid": "spec_" + "0" * 32}, "steps": []}
    with pytest.raises(EditRefused) as refused:
        apply_edit(derived, clear=["roles.provider"])
    assert (refused.value.code, refused.value.pointer) == ("request_invalid", "/base")
