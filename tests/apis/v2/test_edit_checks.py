"""Route 5's graph check (`edit_checks.check_graph_refs`) reads each ref through its name set:
its first name and every later name the node aliases map to it."""

from __future__ import annotations

import pytest

from dfo_apis.stores.specs.v2 import Family, IdentityRules, Taxonomy
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from tests.fixtures import FakeGraph

_FIRST = "country/NOWHERE"
_LATER = "country/NOWHERE_RENAMED"
"""A node no code index party or membership group names, so the check reads its node, under
its first name and the later name the graph renamed it to."""
_UNIT_FIRST, _UNIT_LATER = "unit/TEST_FIRST", "unit/TEST_LATER"
_ALIASES = {_LATER: _FIRST, _UNIT_LATER: _UNIT_FIRST}
_PARTY = "country/KEN"
"""A party the recorded code index lists."""


def _check(
    nodes: dict,
    *,
    roles: dict | None = None,
    facets: dict | None = None,
    aliases: dict[str, str] = _ALIASES,
) -> None:
    checks = edit_checks.edit_checks(code_index=get_index(), graph=FakeGraph(nodes=nodes, obs={}))
    edit_checks.check_graph_refs(
        checks, roles=roles, facets=facets, pointer="/definition", aliases=aliases
    )


def test_the_names_read_are_all_the_check_reads(monkeypatch: pytest.MonkeyPatch):
    """A caller that primes `names_read` leaves `check_graph_refs` nothing to read, a party the
    code index lists on the other axis than its role's and a member under an alias included."""
    index, policy = get_index(), shared_membership_policy()
    recipient_only = next(
        dcid
        for dcid, party in sorted(index.parties.items())
        if {axis for _dataset, axis in party.published} == {"destination"}
        and policy.kind_of(dcid) is None
    )
    nodes = {
        recipient_only: {"type": "Country"},
        _LATER: {"type": "Country"},
        _UNIT_LATER: {"type": "UnitOfMeasure"},
        "dc/base/Undeclared": {"type": "Provenance"},
    }
    graph = FakeGraph(nodes=nodes, obs={})
    reads: list[list[str]] = []
    answer = graph.node_arcs_many

    def recorded(dcids, **kwargs):
        reads.append(list(dcids))
        return answer(dcids, **kwargs)

    monkeypatch.setattr(graph, "node_arcs_many", recorded)
    checks = edit_checks.edit_checks(code_index=index, graph=graph)
    refs = {
        "roles": {"provider": [_FIRST, recipient_only], "recipient": [_PARTY]},
        "facets": {"unit": _UNIT_FIRST, "provenance": "dc/base/Undeclared"},
    }
    names = edit_checks.names_read(checks, **refs, aliases=_ALIASES)
    assert set(names) == {_FIRST, _UNIT_FIRST, *nodes}
    checks.prime(names, aliases=_ALIASES)
    edit_checks.check_graph_refs(checks, **refs, pointer="/definition", aliases=_ALIASES)
    assert len(reads) == 1


@pytest.mark.parametrize("ref", [_FIRST, _LATER])
@pytest.mark.parametrize("held", [_FIRST, _LATER])
def test_a_member_is_found_under_whichever_name_of_its_set_the_graph_holds(ref: str, held: str):
    _check({held: {"type": "Country"}}, roles={"provider": [ref]})


@pytest.mark.parametrize("ref", [_UNIT_FIRST, _UNIT_LATER])
def test_a_facet_value_is_found_under_the_later_name_the_graph_holds(ref: str):
    _check({_UNIT_LATER: {"type": "UnitOfMeasure"}}, facets={"unit": ref})


@pytest.mark.parametrize(
    ("roles", "facets", "code", "pointer"),
    [
        ({"provider": [_LATER]}, None, "invalid_role_ref", "/definition/roles/provider/0"),
        (None, {"unit": _UNIT_LATER}, "requested_option_unavailable", "/definition/facets/unit"),
    ],
    ids=["member", "facet"],
)
def test_a_ref_none_of_whose_names_is_a_node_is_refused(
    roles: dict | None, facets: dict | None, code: str, pointer: str
):
    with pytest.raises(ProblemError) as refused:
        _check({}, roles=roles, facets=facets)
    assert (refused.value.code, refused.value.pointer) == (code, pointer)
    assert refused.value.detail.startswith(f"{_LATER if roles else _UNIT_LATER} ")


@pytest.mark.parametrize(
    ("nodes", "roles", "facets"),
    [
        (
            {_FIRST: {"type": "Country"}, _LATER: {"type": "Country"}},
            {"provider": [_FIRST]},
            None,
        ),
        (
            {_UNIT_FIRST: {"type": "UnitOfMeasure"}, _UNIT_LATER: {"type": "UnitOfMeasure"}},
            None,
            {"unit": _UNIT_LATER},
        ),
    ],
    ids=["member", "facet"],
)
def test_a_ref_two_of_whose_names_are_nodes_is_a_graph_fault(
    nodes: dict, roles: dict | None, facets: dict | None
):
    with pytest.raises(edit_checks.NodeNamesConflict):
        _check(nodes, roles=roles, facets=facets)


@pytest.mark.parametrize(
    ("aliases", "held"),
    [
        ({f"{_PARTY}_RENAMED": _PARTY}, f"{_PARTY}_RENAMED"),
        ({_PARTY: f"{_PARTY}_FIRST"}, f"{_PARTY}_FIRST"),
    ],
    ids=["index-lists-first", "index-lists-later"],
)
def test_a_listed_party_of_several_names_resolves_to_the_name_the_graph_holds(
    aliases: dict[str, str], held: str
):
    _check({held: {"type": "Country"}}, roles={"recipient": [_PARTY]}, aliases=aliases)


@pytest.mark.parametrize(
    "aliases",
    [
        pytest.param({f"{_PARTY}_RENAMED": _PARTY}, id="listed-first-name"),
        pytest.param({_PARTY: f"{_PARTY}_FIRST"}, id="listed-later-name"),
    ],
)
def test_a_listed_party_of_several_names_none_of_which_the_graph_holds_stands(
    aliases: dict[str, str],
):
    """An alias row leaves the verdict on a listed party with no graph node: the listed name
    stands, as it does when it is the set's one name."""
    _check({}, roles={"recipient": [_PARTY]}, aliases=aliases)


@pytest.mark.parametrize(
    ("nodes", "roles", "facets", "code"),
    [
        ({}, {"recipient": [_PARTY]}, None, None),
        ({_PARTY: {"type": "Country"}}, None, {"unit": _PARTY}, None),
        ({}, None, {"unit": _PARTY}, "requested_option_unavailable"),
    ],
    ids=["listed-member-unread", "listed-facet-value-read", "listed-facet-value-absent"],
)
def test_with_no_alias_rows_a_listed_member_counts_unread_and_a_facet_value_is_read(
    nodes: dict, roles: dict | None, facets: dict | None, code: str | None
):
    if code is None:
        _check(nodes, roles=roles, facets=facets, aliases={})
        return
    with pytest.raises(ProblemError) as refused:
        _check(nodes, roles=roles, facets=facets, aliases={})
    assert refused.value.code == code


def _rules(aliases: dict[str, str], *, recorded: str) -> IdentityRules:
    family = Family(
        id="aid",
        five_tuple="aid||||",
        properties=frozenset({"crsPurpose"}),
        datasets=frozenset(),
        variables=({"crsPurpose": recorded},),
    )
    taxonomy = Taxonomy(families=(family,))
    return IdentityRules(baseline=taxonomy, working=taxonomy, aliases=aliases)


_CODE, _RETIRED = "CRSPurposeCode15220", "CRSPurposeCode_RETIRED"


@pytest.mark.parametrize(
    ("binding", "kept", "refused"),
    [
        (_CODE, None, None),
        ({"set": [_CODE, _RETIRED]}, None, _RETIRED),
        ({"exact": _RETIRED}, None, _RETIRED),
        # A code the edit base binds stays valid for an edit of something else.
        ({"set": [_CODE, _RETIRED]}, {"crsPurpose": {"set": [_RETIRED]}}, None),
        # A later name of a code the index holds under its first name.
        ("CRSPurposeCode_LATER", None, None),
        # A code a variable carries and no code list has.
        ({"set": [_CODE, "CRSPurposeCode_RECORDED"]}, None, None),
        (None, None, None),
    ],
)
def test_every_code_a_slot_binds_is_a_code_of_its_system(binding, kept, refused):
    checks = edit_checks.edit_checks(code_index=get_index(), graph=FakeGraph(nodes={}, obs={}))

    def check() -> None:
        edit_checks.check_slot_codes(
            checks,
            {"crsPurpose": binding},
            pointer="/definition/shape/slots",
            rules=_rules({"CRSPurposeCode_LATER": _CODE}, recorded="CRSPurposeCode_RECORDED"),
            kept=kept,
        )

    if refused is None:
        check()
        return
    with pytest.raises(ProblemError) as problem:
        check()
    assert problem.value.code == "requested_option_unavailable"
    assert problem.value.pointer == "/definition/shape/slots/crsPurpose"
    assert (problem.value.detail or "").startswith(refused)
