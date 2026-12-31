"""The region axis rule over the packaged code index: a summed recipient region offers its
residual buckets beside its members, a ranking offers them unavailable, and a switch round
trips to the base spec_id."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dfo_apis.search.models.request import Operation
from dfo_apis.search.models.spec.scope import PartScope
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.scope.axes import region
from dfo_apis.search.scope.axes.region import (
    is_residual,
    policy_members,
    published_residuals,
    stored_region_groups,
    without_residuals,
)
from dfo_apis.search.scope.build import build_part_scope
from dfo_apis.search.scope.compile import Refusal
from dfo_apis.search.scope.stored_scope import stored_groups
from dfo_apis.search.scope.tables import PartFacts, ScopeFacts
from dfo_data_tools.indexes.code_index.model.scope_conventions import (
    OPTION_LABELS,
    REGION_READINGS,
    RegionReading,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from tests.apis.search.scope._axes import explicit, switch
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.fixtures import declare_regions

_CRS = "provenance/OECDCreditorReportingSystem"
_DONOR_TABLE = "provenance/DonorTable"
_ALL = "region:members_and_residuals"
_MEMBERS = "region:members_only"
_AFRICA_MEMBERS = sorted(policy_members("africa"))
_AFRICA_RESIDUALS = [
    "DACAfricaUnallocated",
    "DACEasternAfricaUnallocated",
    "DACMiddleAfricaUnallocated",
    "DACNorthOfSaharaUnallocated",
    "DACSouthOfSaharaUnallocated",
    "DACSouthernAfricaUnallocated",
    "DACWesternAfricaUnallocated",
]
_AFRICA = EntityGroup(ref="africa", label="Africa", entity_type="Continent")
_RANK = Operation(verb="rank", phrase="top recipients", over="destination")


def _identity(destination: list[str]) -> BaseIdentity:
    return BaseIdentity.model_validate(
        {
            "identity_version": "spec1",
            "shape": {
                "kind": "statvar_schema",
                "population_type": "FinancialFlow",
                "measured_property": "amount",
            },
            "slots": [
                {
                    "property": "crsPurpose",
                    "binding": {"state": "value", "ref": "CRSPurposeCode120"},
                }
            ],
            "entities": {"origin": ["country/FRA"], "destination": sorted(destination)},
            "requested_window": {"kind": "all"},
        }
    )


_SUMMED = _identity([*_AFRICA_MEMBERS, *_AFRICA_RESIDUALS])
_LISTED = _identity(_AFRICA_MEMBERS)


def _facts(
    *,
    operations: tuple[Operation, ...] = (),
    group: EntityGroup | None = _AFRICA,
    regions_by_members: bool = False,
) -> ScopeFacts:
    return ScopeFacts(
        identity_version="spec1",
        index=get_index(),
        coverage=empty_coverage_snapshot(),
        part=PartFacts(
            operations=operations,
            entity_groups={} if group is None else {"destination": group},
            datasets=(_CRS,),
            regions_by_members=regions_by_members,
        ),
    )


def _scope(base: BaseIdentity, entries=(), **facts) -> PartScope:
    scope = build_part_scope(base=base, entries=list(entries), records={}, facts=_facts(**facts))
    assert isinstance(scope, PartScope), scope
    return scope


def _region(scope: PartScope):
    (choice,) = [c for c in scope.choices if c.axis == "region"]
    return choice


def test_residuals_are_kept_out_of_member_lists_by_party_kind():
    index = get_index()

    assert all(is_residual(dcid, index, axis="destination") for dcid in _AFRICA_RESIDUALS)
    assert not any(
        is_residual(dcid, index, axis="destination") for dcid in (*_AFRICA_MEMBERS, "DACAfrica")
    )
    assert (
        without_residuals(_SUMMED.entities["destination"], index, axis="destination")
        == _AFRICA_MEMBERS
    )


@pytest.mark.parametrize(
    ("published", "dataset_kinds", "axis", "residual"),
    [
        pytest.param(
            ((_CRS, "destination"), (_DONOR_TABLE, "origin")),
            ((_DONOR_TABLE, "party"),),
            "destination",
            True,
            id="recipient-residual-read-as-a-recipient",
        ),
        pytest.param(
            ((_CRS, "destination"), (_DONOR_TABLE, "origin")),
            ((_DONOR_TABLE, "party"),),
            "origin",
            False,
            id="recipient-residual-read-as-a-donor",
        ),
        pytest.param(
            ((_DONOR_TABLE, "origin"),), (), "origin", True, id="donor-residual-read-as-a-donor"
        ),
        pytest.param(((_DONOR_TABLE, "origin"),), (), None, False, id="role-on-no-flow-axis"),
    ],
)
def test_a_residual_is_read_on_the_axis_of_the_role_that_binds_it(
    published, dataset_kinds, axis, residual
):
    """A party is a residual on an axis where every dataset that publishes it there lists it
    as one: a recipient-side residual such as "Africa, unallocated by country" on a recipient
    role, and a donor-side one such as IDS's unidentified creditors on a creditor role. A
    role on no flow axis holds none."""
    party = PartyRow(
        dcid="Unallocated", kind="residual", published=published, dataset_kinds=dataset_kinds
    )

    assert (
        is_residual(party.dcid, SimpleNamespace(parties={party.dcid: party}), axis=axis) is residual
    )


@pytest.mark.parametrize("group", [_AFRICA, None], ids=["by-group", "by-residuals-held"])
def test_a_summed_region_holds_its_residuals_by_default(group):
    """A recipient role holding Africa's members and residuals takes the residual option by
    default, found by the role's group or, with none posted, by the residuals it holds."""
    scope = _scope(_SUMMED, group=group)

    choice = _region(scope)
    assert (choice.active, choice.provenance, choice.rule) == (_ALL, "default", "region_residuals")
    assert [(o.option_id, o.availability.status) for o in choice.options] == [
        (_ALL, "available"),
        (_MEMBERS, "available"),
    ]
    assert choice.options[0].binding.model_dump() == {
        "kind": "entities",
        "role": "destination",
        "add": _AFRICA_RESIDUALS,
    }
    assert scope.compiled.spec_id == scope.id == identity_spec_id(_SUMMED)


def test_a_switch_to_the_members_round_trips_to_the_base_spec_id():
    """Switching a summed region to its members drops the residuals; switching back from
    the same base returns the base's own spec_id."""
    base_id = identity_spec_id(_SUMMED)

    members = _scope(_SUMMED, [switch(_MEMBERS)])
    back = _scope(_SUMMED, [switch(_ALL)])

    assert members.compiled.identity.entities["destination"] == _AFRICA_MEMBERS
    assert members.compiled.spec_id == identity_spec_id(_LISTED)
    assert _region(members).provenance == "explicit"
    assert back.compiled.spec_id == base_id


def test_a_stored_definition_names_its_region_by_its_members():
    """With no group and no residual held, exactly a region's members name it for a stored
    definition, and nowhere else. A list short of one member or holding one more names
    none."""
    africa = _members("africa")
    lists = [africa, africa[1:], [*africa, "country/IND"]]

    unnamed = _scope(_identity(africa), group=None)
    stored = [_scope(_identity(listed), group=None, regions_by_members=True) for listed in lists]
    groups = [stored_region_groups(_identity(listed), index=get_index()) for listed in lists]

    assert "region" not in [c.axis for c in unnamed.choices]
    assert ["region" in [c.axis for c in s.choices] for s in stored] == [
        True,
        False,
        False,
    ]
    assert groups == [
        {"destination": EntityGroup(ref="africa", label="Africa")},
        {},
        {},
    ]


@pytest.mark.parametrize(
    ("ref", "without", "group"),
    [
        ("GroupOfSeven", 0, EntityGroup(ref="GroupOfSeven", label="Group of Seven")),
        # The post-Brexit list with no graph node has the same members.
        ("EuropeanUnion", 0, EntityGroup(ref="EuropeanUnion", label="European Union")),
        ("groups/BRICS", 0, EntityGroup(group_id="groups/BRICS", label="BRICS")),
        ("GroupOfSeven", 1, None),
        # A few places are named one by one.
        ("groups/OECD.DAC.Region.NorthernAmerica", 0, None),
    ],
)
def test_a_stored_definition_names_the_group_its_places_are(ref, without, group) -> None:
    places = sorted(region.policy_members(ref))[without:]
    identity = BaseIdentity.model_construct(entities={"origin": places})
    named = stored_groups(identity, index=get_index())
    assert named == ({"origin": group} if group else {})


def test_two_regions_with_the_same_members_name_neither(monkeypatch: pytest.MonkeyPatch):
    total = SimpleNamespace(sums_members=True, residuals=("R",))
    index = SimpleNamespace(parties={}, totals_by_group={"one": total, "two": total})
    monkeypatch.setattr(region, "policy_members", lambda ref: frozenset("ab"))
    monkeypatch.setattr(region, "REGION_READINGS", ())

    def named():
        return region.region_total(["a", "b"], group_refs=[], index=index, by_members=True)

    assert named() is None
    del index.totals_by_group["two"]
    assert named() is total


def test_every_region_named_by_its_members_switches_there_and_back_twice():
    """Each summing region the source publishes residuals for offers both options on its
    members alone. Switching to the option not active, four times, alternates between the
    same two datasets."""
    stored = {"group": None, "regions_by_members": True}

    def switched(base: BaseIdentity) -> BaseIdentity:
        choice = _region(_scope(base, **stored))
        (other,) = [o for o in choice.options if o.option_id != choice.active]
        return _scope(base, [switch(other.option_id)], **stored).compiled.identity

    offered = []
    for group, total in get_index().totals_by_group.items():
        if not (total.sums_members and total.residuals):
            continue
        listed = _identity(_members(group))
        if "region" not in [c.axis for c in _scope(listed, **stored).choices]:
            continue
        offered.append(group)
        there = switched(listed)
        back = switched(there)
        again = switched(back)
        assert identity_spec_id(again) == identity_spec_id(there), group
        assert identity_spec_id(switched(again)) == identity_spec_id(back), group

    assert "africa" in offered


def test_a_ranking_offers_the_residuals_unavailable():
    """A ranking over the recipients reads Africa's members alone. The residual option is
    unavailable, `residuals_need_summed_region`, and a switch to it refuses."""
    scope = _scope(_LISTED, operations=(_RANK,))
    refused = build_part_scope(
        base=_LISTED, entries=[switch(_ALL)], records={}, facts=_facts(operations=(_RANK,))
    )

    choice = _region(scope)
    assert (choice.active, choice.provenance) == (_MEMBERS, "default")
    residuals = choice.options[0].availability
    assert (residuals.status, residuals.code) == ("unavailable", "residuals_need_summed_region")
    assert scope.compiled.spec_id == identity_spec_id(_LISTED)
    assert refused == Refusal(
        code="requested_option_unavailable", entry=0, cause="residuals_need_summed_region"
    )


def test_members_asked_for_by_name_keep_them_and_can_switch_to_the_sum():
    """ "African countries" summed: the explicit members-only entry holds the members; a
    switch to the residuals from the same base adds those the served dataset publishes."""
    words = explicit(_MEMBERS)

    kept = _scope(_LISTED, [words])
    summed = _scope(_LISTED, [switch(_ALL)])

    assert (_region(kept).active, _region(kept).provenance) == (_MEMBERS, "explicit")
    assert kept.compiled.spec_id == identity_spec_id(_LISTED)
    assert summed.compiled.spec_id == identity_spec_id(_SUMMED)


@pytest.mark.parametrize(
    "destination",
    [["DACAfrica"], ["country/GHA"], list(_AFRICA_RESIDUALS)],
    ids=["the-total-itself", "one-country", "residuals-alone"],
)
def test_no_region_axis_where_the_role_reads_no_summed_members(destination):
    """A role binding the region's total, a lone country, or only residuals settles no
    region axis."""
    scope = _scope(_identity(destination), group=None)

    assert "region" not in [c.axis for c in scope.choices]


def test_a_resolver_group_finds_its_total_by_registry_id():
    """Asia (DAC), a registry group with no graph node, finds its total by group id."""
    asia = EntityGroup(label="Asia (DAC)", group_id="groups/OECD.DAC.Region.Asia")
    base = _identity(_members("groups/OECD.DAC.Region.Asia"))

    scope = _scope(base, group=asia)

    add = _region(scope).options[0].binding.model_dump()["add"]
    assert "DACAsiaUnallocated" in add
    assert all(is_residual(dcid, get_index(), axis="destination") for dcid in add)


def test_a_regions_members_are_those_of_the_policy_in_force(monkeypatch: pytest.MonkeyPatch):
    """Members read while another policy is in force do not stay once it is undone."""
    with monkeypatch.context() as patch:
        declare_regions(patch, {"SubSaharanAfrica": ["country/GHA"]})
        assert policy_members("SubSaharanAfrica") == {"country/GHA"}

    assert policy_members("SubSaharanAfrica") == set(_members("SubSaharanAfrica"))


# A graph region the OECD counts with other members reads both ways.


def _members(ref: str) -> list[str]:
    held = shared_membership_policy().places(ref)
    return sorted(held)


def _oecd_case(row: RegionReading) -> tuple[BaseIdentity, BaseIdentity, EntityGroup]:
    """The part summed as the OECD counts `row`'s region on the CRS, its group as the answer
    names it, and the part holding the graph region's members."""
    total = get_index().parties[row.total]
    assert total.totals is not None
    residuals = published_residuals(total, datasets=(_CRS,), index=get_index())
    summed = _identity([*_members(total.totals), *residuals])
    group = EntityGroup(label=row.name, group_id=total.totals)
    return summed, _identity(_members(row.region)), group


@pytest.mark.parametrize("row", REGION_READINGS, ids=[row.region for row in REGION_READINGS])
def test_a_region_the_oecd_counts_otherwise_offers_both_readings_and_round_trips(row):
    """Summed on the CRS, a graph region the OECD counts with other members holds the OECD's
    region by default, labelled with the OECD's member count. The other option is the graph
    region's member countries; a switch to it binds them and a switch back returns the base
    spec_id. A region whose members the two count alike differs by its residuals alone."""
    summed, listed, group = _oecd_case(row)
    total = get_index().parties[row.total]
    assert total.totals is not None

    scope = _scope(summed, group=group)
    choice = _region(scope)
    to_members = _scope(summed, [switch(_MEMBERS)], group=group)
    back = _scope(summed, [switch(_ALL)], group=group)

    assert (choice.active, choice.provenance) == (_ALL, "default")
    assert [o.label for o in choice.options] == [
        OPTION_LABELS.region_as_oecd_counts.format(
            region=row.name,
            count=len(_members(total.totals)),
            places=shared_membership_policy().get(total.totals).places_noun,
        ),
        OPTION_LABELS.region_place_members.format(
            region_of=f"{row.name}'s",
            count=len(_members(row.region)),
            places=shared_membership_policy().get(row.region).places_noun,
        ),
    ]
    assert to_members.compiled.identity.entities["destination"] == _members(row.region)
    assert to_members.compiled.spec_id == identity_spec_id(listed)
    assert back.compiled.spec_id == identity_spec_id(summed)


def test_a_region_beside_another_country_keeps_its_axis():
    """Africa and India summed hold all of Africa's places, so the reader can leave the regional
    amounts out."""
    base = _identity([*_AFRICA_MEMBERS, *_AFRICA_RESIDUALS, "country/IND"])

    members = _scope(base, [switch(_MEMBERS)])

    assert _region(_scope(base)).active == _ALL
    assert members.compiled.identity.entities["destination"] == sorted(
        [*_AFRICA_MEMBERS, "country/IND"]
    )


@pytest.mark.parametrize("entries", [[], [switch(_ALL)]], ids=["read", "switched"])
def test_a_list_short_of_a_place_in_the_region_has_no_region_axis(entries):
    """A definition stored with the Middle East's UN members alone leaves out Palestine, so
    neither option describes it: it reads no region, and a switch to one is refused."""
    group = "groups/OECD.DAC.Region.MiddleEast"
    held = [dcid for dcid in _members(group) if dcid != "country/PSE"]
    assert len(held) == len(_members(group)) - 1

    scope = build_part_scope(
        base=_identity(held),
        entries=entries,
        records={},
        facts=_facts(group=EntityGroup(label="Middle East", group_id=group)),
    )

    if entries:
        assert isinstance(scope, Refusal) and scope.cause == "axis_absent"
    else:
        assert isinstance(scope, PartScope)
        assert "region" not in [c.axis for c in scope.choices]


def test_sub_saharan_africa_as_the_oecd_counts_it_adds_sudan_and_the_residuals():
    """The OECD's sub-Saharan Africa holds Sudan, which the graph region does not. The graph
    region holds territories the DAC lists no aid for, such as Réunion."""
    row = next(r for r in REGION_READINGS if r.region == "SubSaharanAfrica")
    summed, _listed, group = _oecd_case(row)

    choice = _region(_scope(summed, group=group))

    assert choice.options[0].binding.model_dump()["add"][0] == "country/SDN"
    assert choice.options[1].binding.model_dump()["add"] == [
        "country/ATF",
        "country/IOT",
        "country/REU",
    ]


@pytest.mark.parametrize("row", REGION_READINGS, ids=[row.region for row in REGION_READINGS])
def test_a_ranking_over_a_region_the_oecd_counts_otherwise_reads_the_graphs_members(row):
    """Ranked, the part holds the graph region's members, named by the graph node, and the
    OECD's region is unavailable."""
    _summed, listed, _group = _oecd_case(row)
    node = EntityGroup(ref=row.region, label=row.name)

    choice = _region(_scope(listed, operations=(_RANK,), group=node))

    assert (choice.active, choice.provenance) == (_MEMBERS, "default")
    assert choice.options[0].availability.code == "residuals_need_summed_region"


def test_a_region_the_oecd_counts_otherwise_has_no_axis_off_dac_data():
    """A dataset counting no DAC region leaves the graph region as it is: no region axis."""
    row = next(r for r in REGION_READINGS if r.region == "SubSaharanAfrica")
    _summed, listed, _group = _oecd_case(row)
    facts = ScopeFacts(
        identity_version="spec1",
        index=get_index(),
        coverage=empty_coverage_snapshot(),
        part=PartFacts(
            entity_groups={"destination": EntityGroup(ref=row.region, label=row.name)},
            datasets=("provenance/WorldBankWDI",),
        ),
    )

    scope = build_part_scope(base=listed, entries=[], records={}, facts=facts)

    assert isinstance(scope, PartScope)
    assert "region" not in [c.axis for c in scope.choices]


def test_every_region_reading_names_a_summing_dac_total_and_a_graph_region():
    """Each declared reading pairs a graph region the membership policy holds with a DAC
    total that sums the registry group it holds (`TOTAL_GROUPS`), and no graph region
    already keys a total of its own."""
    index = get_index()
    policy = shared_membership_policy()
    for row in REGION_READINGS:
        total = index.parties[row.total]
        assert total.sums_members and total.residuals and total.totals is not None, row
        assert total.totals in policy and policy.get(total.totals).kind == "group", row
        assert policy.holds_region(row.region), row
        assert row.region not in index.totals_by_group, row
