"""The edit form's pure rules (`dfo_apis.v2.edits`): how `set` and `clear` change a canonical
base definition, when a set shape changes the measure, the definition a spec1 base gives an
edit, and the id route 5 stores an edit under."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unicodedata import normalize

import pytest
from dfo_spec_kit.identity import mint_spec_id

from dfo_apis.stores.specs.v2 import IdentityRules, Taxonomy, prepare_definition
from dfo_apis.v2.edits import (
    apply_edit,
    changes_shape,
    edited_definition,
    public_base,
    without_declared_unit,
)
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.scope_edit import checked_options
from tests.apis.v2.support import schema_errors

_CONTRACT = Path(__file__).parents[3] / "contract"
_TAXONOMY = _CONTRACT / "identity-v2" / "taxonomy.fixture.json"
_MEASURE = {"measure": "amount", "population_type": "FinancialFlow", "stat_type": "measuredValue"}
_BASE: dict[str, Any] = {
    "identity_version": 2,
    "family": "test-flow",
    "shape": {**_MEASURE, "slots": {"sector": "Health"}},
    "roles": {"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    "open_roles": ["sector_owner"],
    "window": {"kind": "range", "from": 2000, "to": 2010, "include": ["partial"]},
    "unit": {"currency": "EUR", "prices": "constant", "base_year": 2020},
    "facets": {"provenance": "OECD_CRS", "measurement_method": "GrantEquivalent"},
}


def _rules() -> IdentityRules:
    taxonomy = Taxonomy.model_validate_json(_TAXONOMY.read_bytes())
    return IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})


@pytest.mark.parametrize(
    ("edit", "changed"),
    [
        (
            {"set": {"roles": {"recipient": ["country/GTM"]}}},
            {"roles": {"provider": ["country/FRA"], "recipient": ["country/GTM"]}},
        ),
        (
            {"set": {"facets": {"provenance": None}}},
            {"facets": {"provenance": None, "measurement_method": "GrantEquivalent"}},
        ),
        (
            {"set": {"window": {"kind": "range", "from": 2024}}},
            {"window": {"kind": "range", "from": 2024}},
        ),
        (
            {"set": {"unit": {"currency": "USD", "prices": "current"}}},
            {"unit": {"currency": "USD", "prices": "current"}},
        ),
        ({"set": {"open_roles": ["provider"]}}, {"open_roles": ["provider"]}),
        (
            {"set": {"shape": {**_MEASURE, "slots": {"nettingBasis": "Gross"}}}},
            {"shape": {**_MEASURE, "slots": {"nettingBasis": "Gross"}}},
        ),
        ({"set": {"party_totals": "kept"}}, {"party_totals": "kept"}),
        ({"set": {}}, {}),
        ({"clear": ["roles.provider"]}, {"roles": {"recipient": ["country/KEN"]}}),
        ({"clear": ["roles.provider", "roles.recipient"]}, {"roles": None}),
        ({"clear": ["open_roles.sector_owner"]}, {"open_roles": None}),
        (
            {"clear": ["facets.provenance"]},
            {"facets": {"measurement_method": "GrantEquivalent"}},
        ),
        ({"clear": ["roles.place", "facets.unit"]}, {"unit": None}),
        (
            {"set": {"window": {"kind": "all"}}, "clear": ["roles.provider"]},
            {"window": {"kind": "all"}, "roles": {"recipient": ["country/KEN"]}},
        ),
    ],
    ids=[
        "roles-merge-by-key",
        "facets-merge-and-keep-null",
        "window-replaced-whole",
        "unit-replaced-whole",
        "open-roles-replaced-whole",
        "shape-replaced-whole",
        "party-totals-replaced",
        "empty-set",
        "clear-a-role",
        "clear-every-role",
        "clear-the-last-open-role",
        "clear-a-facet",
        "clear-the-unit-facet-and-an-unstated-role",
        "set-and-clear",
    ],
)
def test_set_and_clear_change_only_what_they_name(edit: dict, changed: dict[str, Any]):
    expected = {**_BASE, **changed}
    expected = {key: value for key, value in expected.items() if value is not None}
    before = copy.deepcopy(_BASE)

    assert apply_edit(_BASE, edit) == expected
    assert before == _BASE


def test_setting_one_unit_member_replaces_the_other():
    """`unit` and `facets.unit` state the one unit facet."""
    by_node = apply_edit(_BASE, {"set": {"facets": {"unit": "USD"}}})
    assert "unit" not in by_node
    assert by_node["facets"]["unit"] == "USD"

    converted = apply_edit(by_node, {"set": {"unit": {"currency": "EUR", "prices": "current"}}})
    assert "unit" not in converted["facets"]
    assert converted["unit"] == {"currency": "EUR", "prices": "current"}

    cleared = apply_edit({**_BASE, "facets": {"unit": "USD"}}, {"clear": ["facets.unit"]})
    assert "facets" not in cleared


@pytest.mark.parametrize(
    "role", ["dc/sector-owner", "foo-bar", "lead.agency", "Agence_fran\u00e7aise"]
)
def test_a_clear_names_any_role_a_definition_can_bind(role: str):
    base = {**_BASE, "roles": {**_BASE["roles"], role: ["country/FRA"]}, "open_roles": [role]}

    clear = [f"roles.{role}", f"open_roles.{role}"]

    cleared = apply_edit(base, {"clear": clear})

    assert cleared["roles"] == _BASE["roles"]
    assert "open_roles" not in cleared
    assert not schema_errors("EditClear", clear)


def test_a_clear_matches_a_role_in_its_canonical_form():
    composed = "Agence_fran\u00e7aise"
    decomposed = normalize("NFD", composed)
    assert decomposed != composed
    base = {**_BASE, "roles": {**_BASE["roles"], composed: ["country/FRA"]}}

    assert apply_edit(base, {"clear": [f"roles.{decomposed}"]})["roles"] == _BASE["roles"]


def test_a_decomposed_role_key_replaces_the_composed_one():
    composed = "Agence_fran\u00e7aise"
    decomposed = normalize("NFD", composed)
    base = {**_BASE, "roles": {**_BASE["roles"], composed: ["country/FRA"]}}

    edited = apply_edit(base, {"set": {"roles": {decomposed: ["country/GTM"]}}})

    assert edited["roles"] == {**_BASE["roles"], composed: ["country/GTM"]}


@pytest.mark.parametrize(
    ("edit", "pointer"),
    [
        ({}, ""),
        ({"set": []}, "/set"),
        ({"set": {"family": "other"}}, "/set/family"),
        ({"set": {"roles": ["country/KEN"]}}, "/set/roles"),
        ({"clear": []}, "/clear"),
        ({"clear": ["window"]}, "/clear/0"),
        ({"clear": ["roles.a b"]}, "/clear/0"),
        ({"clear": ["roles.dc:sector"]}, "/clear/0"),
        ({"clear": ["roles."]}, "/clear/0"),
        ({"clear": ["facets.measurement-method"]}, "/clear/0"),
        ({"clear": ["roles.provider", 5]}, "/clear/1"),
        ({"set": {"roles": {"provider": []}}, "clear": ["roles.provider"]}, "/clear/0"),
        ({"set": {"unit": {}}, "clear": ["facets.unit"]}, "/clear/0"),
        (
            {
                "set": {"roles": {normalize("NFD", "Agence_fran\u00e7aise"): []}},
                "clear": ["roles.Agence_fran\u00e7aise"],
            },
            "/clear/0",
        ),
        ({"set": {"open_roles": []}, "clear": ["open_roles.provider"]}, "/clear/0"),
        (
            {
                "set": {
                    "roles": {
                        "dc/Agence_fran\u00e7aise": [],
                        normalize("NFD", "dc/Agence_fran\u00e7aise"): [],
                    }
                }
            },
            "/set/roles/dc~1" + normalize("NFD", "Agence_fran\u00e7aise"),
        ),
        ({"set": {"slots": {}}}, "/set/slots"),
        ({"set": {"slots": {f"p{i}": "c" for i in range(65)}}}, "/set/slots"),
        ({"set": {"slots": {"sector": ""}}}, "/set/slots"),
    ],
    ids=[
        "neither",
        "set-not-object",
        "set-member-unknown",
        "roles-not-object",
        "clear-empty",
        "clear-path-grammar",
        "clear-role-with-space",
        "clear-role-with-colon",
        "clear-role-empty",
        "clear-facet-axis-hyphen",
        "clear-path-not-string",
        "role-set-and-cleared",
        "unit-set-and-cleared",
        "role-set-decomposed-and-cleared-composed",
        "open-roles-set-and-cleared",
        "role-set-twice-in-two-forms",
        "slots-empty",
        "slots-past-64",
        "slot-code-empty",
    ],
)
def test_an_edit_of_the_wrong_form_is_refused_at_its_member(edit: dict, pointer: str):
    with pytest.raises(ProblemError) as refused:
        apply_edit(_BASE, edit)

    assert (refused.value.code, refused.value.pointer) == ("request_invalid", pointer)


@pytest.mark.parametrize(
    ("shape", "changes"),
    [
        ({**_MEASURE, "slots": {"nettingBasis": "Gross"}}, False),
        (dict(reversed(_MEASURE.items())), False),
        ({**_MEASURE, "measurement_qualifier": "Nominal"}, True),
        ({**_MEASURE, "measure": "count"}, True),
        ({"variable": "MalariaGrantDisbursements"}, True),
    ],
    ids=["slots-only", "same-measure", "qualifier-added", "measure-changed", "pinned-variable"],
)
def test_a_set_shape_changes_the_shape_when_its_measure_differs(shape: dict, changes: bool):
    assert changes_shape(_BASE, shape, rules=_rules()) is changes


def test_a_set_shape_the_canonicaliser_refuses_is_invalid_at_the_shape():
    with pytest.raises(ProblemError) as refused:
        changes_shape(_BASE, {"measure": 5}, rules=_rules())

    assert (refused.value.code, refused.value.pointer) == ("request_invalid", "/set/shape")


def _v1_vector(name: str) -> dict[str, Any]:
    """The identity version 1 definition of the contract's identity vector `name`."""
    return json.loads((_CONTRACT / "vectors" / "identity" / f"{name}.json").read_bytes())["input"]


def test_a_spec1_base_is_the_definition_its_import_stores():
    """The id the importer gives each recorded version 1 definition (`legacy.json`)."""
    legacy = json.loads((_CONTRACT / "identity-v2" / "legacy.json").read_bytes())

    base = public_base(_v1_vector("binding-states-exact"), rules=_rules())

    assert base["identity_version"] == 2
    assert (
        mint_spec_id(json.dumps(base, separators=(",", ":"), sort_keys=True).encode())
        == (legacy["binding-states-exact"])
    )


def test_a_spec1_base_the_importer_holds_refuses_with_its_reason():
    no_family = {
        **_v1_vector("binding-states-exact"),
        "shape": {"kind": "statvar_schema", "measured_property": "unplacedMeasure"},
    }

    with pytest.raises(ProblemError) as refused:
        public_base(no_family, rules=_rules())

    assert refused.value.code == "no_family"


def test_an_edit_stores_as_a_new_definition_of_its_result():
    edit = {"set": {"roles": {"recipient": ["country/GTM"]}}, "clear": ["roles.provider"]}

    stored = edited_definition(_BASE, edit, base_id="spec_base", rules=_rules())

    assert stored == prepare_definition(apply_edit(_BASE, edit), rules=_rules())


def _constant(year: int, currency: str = "USD") -> dict[str, Any]:
    return {"currency": currency, "prices": "constant", "base_year": year}


_CURRENT_DOLLARS = {"currency": "USD", "prices": "current"}


@pytest.mark.parametrize(
    ("shape", "unit", "kept"),
    [
        ({"measure": "worldBank/NY_GDP_MKTP_KD"}, _constant(2015), False),
        ({"measure": "worldBank/NY_GDP_MKTP_KD"}, _constant(2020), True),
        ({"measure": "worldBank/NY_GDP_MKTP_KD"}, _constant(2015, "EUR"), True),
        ({"measure": "worldBank/NY_GDP_MKTP_KD"}, _CURRENT_DOLLARS, True),
        ({"variable": "worldBank/NY_GDP_PCAP_KD"}, _constant(2015), False),
        (
            {"measure": "value", "population_type": "undata/unido/SERIES-NA_GDPCOD"},
            _constant(2020),
            False,
        ),
        # Purchasing-power dollars are not US dollars.
        ({"measure": "worldBank/NY_GDP_MKTP_PP_KD"}, _constant(2021), True),
        ({"measure": "worldBank/NY_GDP_MKTP_PP_KD"}, _constant(2021, "international"), True),
        # A conversion gives current US dollars, and a definition that asks for them keeps its id.
        ({"measure": "worldBank/NY_GDP_MKTP_CD"}, _CURRENT_DOLLARS, True),
        (_MEASURE, _constant(2015), True),
    ],
)
def test_the_unit_that_a_series_is_declared_in_is_not_stored(shape, unit, kept):
    asked = {"identity_version": 2, "shape": shape, "unit": unit}

    stored = without_declared_unit(asked)

    assert stored == (asked if kept else {"identity_version": 2, "shape": shape})


@pytest.mark.parametrize("stored_with", [{}, {"unit": _constant(2015)}], ids=["none", "its-unit"])
def test_an_edit_into_the_unit_of_the_series_leaves_the_dataset_it_is_of(stored_with):
    shape = {"measure": "worldBank/NY_GDP_MKTP_KD", "population_type": "EconomicActivity"}
    base = {"identity_version": 2, "shape": {**shape, "stat_type": "measuredValue"}, **stored_with}
    base_id, canonical = prepare_definition(base, rules=_rules())

    edit = {"set": {"unit": _constant(2015)}}

    stored = edited_definition(json.loads(canonical), edit, base_id=base_id, rules=_rules())
    assert stored == (base_id, canonical)


@pytest.mark.parametrize(
    ("edit", "code", "pointer"),
    [
        ({"set": {"open_roles": ["provider"]}}, "request_invalid", "/set"),
        (
            {"clear": ["roles.provider"], "set": {"window": {"kind": "range"}}},
            "request_invalid",
            "/set",
        ),
        ({"set": {"shape": {**_MEASURE, "measure": "count"}}}, "edit_changes_shape", "/set/shape"),
        ({"clear": ["window"]}, "request_invalid", "/clear/0"),
        (
            {"set": {"unit": {"currency": "EUR", "prices": "constant"}}},
            "request_invalid",
            "/set",
        ),
    ],
    ids=[
        "role-bound-and-open",
        "window-of-no-years",
        "measure-changed",
        "clear-path-grammar",
        "constant-prices-without-base-year",
    ],
)
def test_an_edit_route_5_cannot_store_is_refused_at_its_member(edit, code, pointer):
    with pytest.raises(ProblemError) as refused:
        edited_definition(_BASE, edit, base_id="spec_base", rules=_rules())

    assert (refused.value.code, refused.value.pointer) == (code, pointer)


@pytest.mark.parametrize(
    ("options", "pointer"),
    [
        ([], "/options"),
        (["flow_scope:inclusive"] * 7, "/options"),
        (["provider:inclusive"], "/options/0"),
        (["flow_scope:inclusive", "flow_scope:" + "a" * 200], "/options/1"),
        (["provider inclusive"], "/options/0"),
    ],
    ids=["empty", "too-many", "engine-name", "overlong-id", "malformed-id"],
)
def test_options_the_edit_form_cannot_hold_are_a_request_invalid(options: list, pointer: str):
    with pytest.raises(ProblemError) as refused:
        checked_options(options)

    assert (refused.value.code, refused.value.pointer) == ("request_invalid", pointer)
