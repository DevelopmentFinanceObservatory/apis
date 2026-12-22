"""The `query_qualifier_dropped` warning an open role the answer binds raises
(`region.result.with_dropped_open_roles`)."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.reading.words.role_text import RoleSet, named_sides
from search.engine.region.result import RegionResult, with_dropped_open_roles
from tests.apis.search.support._assemble_fixtures import make_spec

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_DAC_MEMBERS = ["country/FRA", "country/USA"]


def _donor_region(donors: list[str], group: EntityGroup | None) -> RegionResult:
    """A definite region whose one Spec binds `donors` on the origin, read as `group`."""
    spec = make_spec(sv_dcid="Count_Person", purpose_dcid="DAC/Health", place_dcid="country/ETH")
    identity = spec.definition.identity.model_copy(update={"entities": {"origin": donors}})
    groups = None if group is None else {"origin": group}
    spec = spec.model_copy(
        update={
            "definition": spec.definition.model_copy(update={"identity": identity}),
            "resolved": spec.resolved.model_copy(update={"entity_groups": groups}),
        }
    )
    return RegionResult(
        variable_text="ODA",
        status="definite",
        specs=(spec,),
        no_data_reason=None,
        warnings=(),
        timing_by_step={},
        answered_roles=("donor",),
    )


@pytest.mark.parametrize(
    ("donors", "group", "warns"),
    [
        pytest.param(
            _DAC_MEMBERS,
            EntityGroup(ref="groups/OECD.DAC", label="DAC members"),
            False,
            id="a-group-read-as-its-members",
        ),
        pytest.param(["country/USA"], None, True, id="a-single-party"),
        pytest.param(
            ["DACCountriesTotal"],
            EntityGroup(ref="groups/OECD.DAC", label="DAC", total="DACCountriesTotal"),
            True,
            id="a-group-read-as-its-total",
        ),
    ],
)
def test_an_open_donor_the_answer_binds_warns_unless_a_group_reads_each_member(
    donors, group, warns
):
    """The DAC's members beside an open donor role answer one series per member, so nothing
    the open role asked for is dropped. A single donor, or a group read as its published
    total, answers one series, so the breakdown over every donor is dropped."""
    region = with_dropped_open_roles(_donor_region(donors, group), {"origin"})

    assert [w.code for w in region.warnings] == ([QUERY_QUALIFIER_DROPPED] if warns else [])


@pytest.mark.parametrize("axis", ["origin", "destination"])
@pytest.mark.parametrize(
    ("places", "no_side"),
    [({}, "every_place"), ({"observationAbout": ["country/KEN"]}, "named_places")],
)
@pytest.mark.parametrize("word", ["donor", None])
def test_an_open_role_a_series_has_no_side_for_warns_and_departs(axis, places, no_side, word):
    """A series that declares no role drops the open role whichever side it is on, whether or
    not the answer names a place, and the departure states the request's word for it."""
    region = _donor_region(["country/USA"], None)
    (spec,) = region.specs
    identity = spec.definition.identity.model_copy(update={"entities": places})
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"identity": identity})}
    )
    region = dataclasses.replace(region, specs=(spec,), answered_roles=("observationAbout",))
    named = () if word is None else (RoleSet(word=word, axis=axis),)

    dropped = with_dropped_open_roles(region, {axis}, named=named)

    assert [w.code for w in dropped.warnings] == [QUERY_QUALIFIER_DROPPED]
    (fact,) = dropped.departure_facts.values()
    assert (fact.code, fact.over, fact.asked, fact.no_side) == (
        "breakdown_not_applied",
        axis,
        word,
        no_side,
    )


def test_a_side_the_question_names_by_its_own_word_raises_nothing():
    """ "International migrants by destination" opens the destination side and names no set
    of places by a party word, so a series over destination countries answers it whole."""
    region = dataclasses.replace(
        _donor_region(["country/USA"], None), answered_roles=("observationAbout",)
    )
    (spec,) = region.specs
    identity = spec.definition.identity.model_copy(update={"entities": {}})
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"identity": identity})}
    )
    region = dataclasses.replace(region, specs=(spec,))

    named = named_sides("international migrants by destination")
    dropped = with_dropped_open_roles(region, {"destination"}, named=named)

    assert [named_side.axis for named_side in named] == ["destination"]
    assert dropped.warnings == ()
    assert dropped.departure_facts == {}
