"""The `query_qualifier_dropped` warning an open role the answer binds raises
(`region.result.with_dropped_open_roles`), and the refusal of a part that asks for donors or
creditors alone of a series that marks none."""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.reading.words.role_sets import giving_role as giving_role_of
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


def _country_region(places: dict[str, list[str]]) -> RegionResult:
    """A definite answer over `places`, or every place, on a series that declares no role."""
    region = _donor_region(["country/USA"], None)
    (spec,) = region.specs
    identity = spec.definition.identity.model_copy(update={"entities": places})
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"identity": identity})}
    )
    return dataclasses.replace(region, specs=(spec,), answered_roles=("observationAbout",))


@pytest.mark.parametrize(
    ("places", "count"),
    [(["country/KEN"], "one"), (["country/KEN", "country/UGA"], "many")],
)
def test_a_giving_role_a_series_does_not_record_warns_and_departs_once(places, count):
    """ "Government debt of Kenya by creditor" keeps its answer. No edit clears the note, since
    the place is the request's own."""
    region = _country_region({"observationAbout": places})
    region = with_dropped_open_roles(region, {"origin"}, giving_role="creditor")
    assert region.status == "definite"

    assert [w.code for w in region.warnings] == [QUERY_QUALIFIER_DROPPED]
    (fact,) = region.departure_facts.values()
    assert (fact.code, fact.asked, fact.places, fact.binding_ref) == (
        "breakdown_not_applied",
        "creditors",
        count,
        None,
    )


@pytest.mark.parametrize("word", ["donor", "creditor"])
def test_a_part_that_asks_for_givers_alone_refuses_where_none_are_marked(word):
    """ "Every donor's GDP" names no place, so the answer would cover every place."""
    region = with_dropped_open_roles(_country_region({}), {"origin"}, giving_role=word)
    assert (region.status, region.no_data_reason, region.unmarked_givers, region.specs) == (
        "no_data",
        "entity_role_not_admitted",
        f"{word}s",
        (),
    )


@pytest.mark.parametrize(
    "query",
    [
        "ODA to Kenya from each donor, 2020 to 2024",
        "ODA to Kenya by donor in 2022",
        "net ODA received by Kenya from all donors in 2022",
        "ODA to Kenya from every donor in 2022",
        "Nigeria debt service for PPG debt by creditor, 2024",
        "official development assistance to Ethiopia from all donors, 2021",
        "official development assistance received, to Kenya, total from all donors, 2015 to 2022",
    ],
)
def test_a_question_for_givers_a_series_marks_keeps_its_answer(query):
    """The corpus questions that name donors or creditors, each answered by data with sides."""
    word = giving_role_of(query)
    assert word is not None
    sides = ("recipient", "creditor" if word == "creditor" else "financingProvider")
    region = dataclasses.replace(_country_region({}), answered_roles=sides)
    assert with_dropped_open_roles(region, {"origin"}, giving_role=word) == region


@pytest.mark.parametrize(
    ("candidates", "axis", "giving_role"),
    [
        # "Which countries receive the most remittances" asks for the places the series covers.
        (None, "destination", None),
        # One candidate records the role, so the note would be false of it.
        ((("observationAbout",), ("financingProvider",)), "origin", "donor"),
    ],
)
def test_a_role_no_note_is_true_of_raises_nothing(candidates, axis, giving_role):
    region = dataclasses.replace(_country_region({}), candidate_answered_roles=candidates)
    dropped = with_dropped_open_roles(region, {axis}, giving_role=giving_role)
    assert (dropped.warnings, dropped.departure_facts) == ((), {})
