"""The `query_qualifier_dropped` warning an open role the answer binds raises
(`region.result.with_dropped_open_roles`), and the refusal of a part that asks for donors or
creditors alone of a series that marks none."""

from __future__ import annotations

import dataclasses
from typing import cast

import pytest

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    QUERY_QUALIFIER_DROPPED,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.spec.resolved_facts import ResolvedScope
from dfo_apis.search.models.terms.entity import EntityGroup, ResolvedEntity
from dfo_apis.search.reading.words.role_sets import giver_word
from dfo_data_tools.indexes.code_index.model.declarations import DAC1
from dfo_data_tools.indexes.code_index.model.shared import get_index
from search.engine.region import result
from search.engine.region.grounding import membership_unverified_warning
from search.engine.region.result import RegionResult, with_dropped_open_roles
from tests.apis.search.support._assemble_fixtures import make_spec

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "subjects_declared",
)


_OTHER = "provenance/WorldBankInternationalDebtStatistics"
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
    region = with_dropped_open_roles(
        _country_region({}), {"origin"}, giving_role=word, each_giver=True
    )
    assert (region.status, region.no_data_reason, region.unmarked_givers, region.specs) == (
        "no_data",
        "entity_role_not_admitted",
        f"{word}s",
        (),
    )


def test_an_index_that_declares_no_subjects_refuses_no_givers(monkeypatch):
    """An older export cannot say that DAC1's places give, so the answer stands with its note."""
    datasets = get_index().datasets
    for dataset, row in list(datasets.items()):
        monkeypatch.setitem(
            cast(dict, datasets), dataset, dataclasses.replace(row, subject_axis=None)
        )
    region = with_dropped_open_roles(
        _country_region({}), {"origin"}, giving_role="donor", each_giver=True
    )
    assert (region.status, region.unmarked_givers) == ("definite", None)
    assert [w.code for w in region.warnings] == [QUERY_QUALIFIER_DROPPED]


_UNFINISHED = Warning(
    code=UN_SYSTEM_UNAVAILABLE,
    severity="degraded",
    message="unread",
    spec_id="s",
    params={"variables": ["undata/x"]},
)


def test_a_refusal_for_givers_keeps_the_facts_of_a_read_that_did_not_finish():
    """The withdrawn answer's own warnings leave with it, and so do the words of a kept one
    that speak of that answer."""
    membership = membership_unverified_warning()
    region = dataclasses.replace(
        _country_region({}),
        warnings=(
            _UNFINISHED,
            membership,
            Warning(code=QUERY_QUALIFIER_DROPPED, severity="degraded", message="other"),
        ),
        search_unfinished=True,
        source_unsearched=True,
        admitted_qualifier_phrases=frozenset({"current prices"}),
    )
    refusal = with_dropped_open_roles(region, {"origin"}, giving_role="donor", each_giver=True)
    assert refusal.unmarked_givers == "donors"
    unread, unconfirmed = refusal.warnings
    assert unread == _UNFINISHED.model_copy(update={"spec_id": None})
    assert unconfirmed.code == membership.code
    assert "this answer" not in unconfirmed.message
    assert (refusal.search_unfinished, refusal.source_unsearched, refusal.degraded) == (True,) * 3
    assert refusal.admitted_qualifier_phrases == {"current prices"}


@pytest.mark.parametrize(
    ("subject_axis", "group", "outcome"),
    [
        # DAC1's GNI is about each provider.
        ("origin", None, "definite"),
        # IDS's GNI is about each debtor, and an undeclared table says nothing.
        ("destination", None, "no_data"),
        (None, None, "no_data"),
        # The DAC's total is a provider of the aid tables, so its members give. Africa's receives.
        (None, "groups/OECD.DAC", "definite"),
        # Its published total is one figure for them all.
        (None, "DACCountriesTotal", "one total"),
        (None, "africa", "noted"),
    ],
)
def test_places_that_are_the_givers_answer_with_no_note(monkeypatch, subject_axis, group, outcome):
    region = _country_region({"observationAbout": _DAC_MEMBERS} if group else {})
    (spec,) = region.specs
    if group:
        total = group if outcome == "one total" else None
        groups = {"observationAbout": EntityGroup(ref="groups/OECD.DAC", label=group, total=total)}
        if total is None:
            groups = {"observationAbout": EntityGroup(ref=group, label=group)}
        resolved = spec.resolved.model_copy(update={"entity_groups": groups})
        spec = spec.model_copy(update={"resolved": resolved})
        region = dataclasses.replace(region, specs=(spec,))
    dataset, declared = next(iter(get_index().datasets.items()))
    declared = dataclasses.replace(declared, subject_axis=subject_axis)
    monkeypatch.setitem(cast(dict, get_index().datasets), dataset, declared)
    monkeypatch.setattr(result, "served_datasets", lambda _spec: frozenset({dataset}))

    answer = with_dropped_open_roles(
        region, {"origin"}, giving_role="donor", each_giver=True, by_giver=True
    )
    assert (answer.status, bool(answer.warnings)) == (
        "no_data" if outcome == "no_data" else "definite",
        outcome in ("noted", "one total"),
    )
    assert "one total" not in outcome or [f.places for f in answer.departure_facts.values()] == [
        None
    ]


@pytest.mark.parametrize(
    ("series", "query", "status"),
    [
        # The registry declares the places of the first the providers, of the second the
        # recipients.
        ("DC_FIN_CLIMT", "climate finance provided by donor", "definite"),
        ("DC_OSSD_MPF", "mobilised private finance by donor", "no_data"),
        ("DC_FIN_CLIMT", "climate finance by creditor", "no_data"),
    ],
)
def test_a_un_series_whose_places_provide_answers_for_donors(series, query, status):
    region = _country_region({})
    (spec,) = region.specs
    identity = spec.definition.identity
    shape = identity.shape.model_copy(update={"population_type": f"undata/sdg/SERIES-{series}"})
    identity = identity.model_copy(update={"shape": shape})
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"identity": identity})}
    )
    region = dataclasses.replace(region, specs=(spec,))
    answer = with_dropped_open_roles(
        region, {"origin"}, giving_role=giver_word(query), each_giver=True
    )
    assert (answer.status, answer.warnings) == (status, ())


@pytest.mark.parametrize(
    ("members", "by_giver", "departs"),
    [(["Earth"], True, True), (["Earth"], False, False), (_DAC_MEMBERS, True, False)],
    ids=["by-giver", "total-asked", "several-places"],
)
def test_one_figure_for_the_world_departs_where_it_was_asked_by_giver(members, by_giver, departs):
    """ "Climate finance from every donor": the series' places provide, and it answers with the
    World alone."""
    (spec,) = _country_region({}).specs
    shape = spec.definition.identity.shape.model_copy(
        update={"population_type": "undata/sdg/SERIES-DC_FIN_CLIMT"}
    )
    identity = spec.definition.identity.model_copy(update={"shape": shape})
    places = [ResolvedEntity(ref=member, role="observationAbout") for member in members]
    spec = spec.model_copy(
        update={
            "definition": spec.definition.model_copy(update={"identity": identity}),
            "resolved": spec.resolved.model_copy(
                update={"scope": ResolvedScope(axis="observationAbout", members=places)}
            ),
        }
    )
    region = dataclasses.replace(_country_region({}), specs=(spec,))
    answer = with_dropped_open_roles(region, {"origin"}, giving_role="donor", by_giver=by_giver)
    assert answer.status == "definite"
    assert [
        (fact.code, fact.over, fact.places, fact.binding_ref)
        for fact in answer.departure_facts.values()
    ] == ([("breakdown_not_applied", "origin", None, None)] if departs else [])


_PROVIDED, _RECEIVED = "DC_FIN_CLIMT", "DC_OSSD_MPF"


@pytest.mark.parametrize(
    ("series", "places", "asked", "opened", "clears"),
    [
        (_PROVIDED, "World", "recipient", set(), [None]),
        (_RECEIVED, "World", "recipient", set(), [None]),
        # "Country" names the recipients where the part opens their side or the places receive.
        (_PROVIDED, "World", "country", {"destination"}, [None]),
        (_RECEIVED, "World", "country", set(), [None]),
        (_PROVIDED, "World", "country", set(), []),
        # The total of a group of recipients has them to name, and one of providers has not.
        (_RECEIVED, "total", "recipient", set(), ["where:"]),
        (_PROVIDED, "total", "recipient", set(), [None]),
        # The places are the recipients asked for, or a total was.
        (_RECEIVED, "members", "recipient", {"destination"}, []),
        (_PROVIDED, "World", None, {"destination"}, []),
    ],
)
def test_one_total_departs_where_it_was_asked_receiver_by_receiver(
    series, places, asked, opened, clears
):
    """ "Climate finance by recipient" is answered with the World alone. The departure offers a
    named recipient only where the series has one."""
    region = _country_region({} if places == "World" else {"observationAbout": _DAC_MEMBERS})
    (spec,) = region.specs
    identity = spec.definition.identity
    shape = identity.shape.model_copy(update={"population_type": f"undata/sdg/SERIES-{series}"})
    world = ResolvedEntity(ref="Earth", role="observationAbout")
    group = EntityGroup(ref="africa", label="Africa", total="africa")
    resolved = {
        "World": {"scope": ResolvedScope(axis="observationAbout", members=[world])},
        "total": {"entity_groups": {"observationAbout": group}},
        "members": {},
    }[places]
    spec = spec.model_copy(
        update={
            "definition": spec.definition.model_copy(
                update={"identity": identity.model_copy(update={"shape": shape})}
            ),
            "resolved": spec.resolved.model_copy(update=resolved),
        }
    )
    region = dataclasses.replace(region, specs=(spec,))
    answer = with_dropped_open_roles(region, opened, by_receiver=asked)
    assert answer.status == "definite"
    assert [(f.over, f.binding_ref) for f in answer.departure_facts.values()] == [
        ("destination", ref) for ref in clears
    ]
    assert ["needs a named" in w.message for w in answer.warnings] == [
        ref is not None for ref in clears
    ]


@pytest.mark.parametrize("role", ["donor", "provider", "origin"])
@pytest.mark.parametrize(("series", "marked"), [(_PROVIDED, True), (_RECEIVED, False)])
def test_each_word_for_the_giving_side_reads_the_places_of_a_series_alike(series, marked, role):
    """`/v2` posts a side opened for providers as "origin"."""
    region = _country_region({})
    (spec,) = region.specs
    identity = spec.definition.identity
    shape = identity.shape.model_copy(update={"population_type": f"undata/sdg/SERIES-{series}"})
    definition = spec.definition.model_copy(
        update={"identity": identity.model_copy(update={"shape": shape})}
    )
    region = dataclasses.replace(
        region, specs=(spec.model_copy(update={"definition": definition}),)
    )
    answer = with_dropped_open_roles(region, {"origin"}, giving_role=role)
    assert any("mark which places" in w.message for w in answer.warnings) is not marked


@pytest.mark.parametrize(
    ("served", "query", "status", "noted"),
    [
        ([{DAC1}], "GNI of every donor", "definite", False),
        ([{DAC1}], "GNI of every creditor", "no_data", False),
        # One reading served from both tables, and one reading beside another.
        ([{DAC1, _OTHER}], "GNI of every donor", "definite", True),
        ([{DAC1}, {_OTHER}], "GNI of every donor", "definite", True),
        ([{_OTHER}, {_OTHER}], "GNI of every donor", "no_data", False),
    ],
)
def test_a_part_refuses_only_where_no_reading_is_about_the_givers(
    monkeypatch, served, query, status, noted
):
    datasets = iter(served)
    monkeypatch.setattr(result, "served_datasets", lambda _spec: frozenset(next(datasets)))
    region = _country_region({})
    region = dataclasses.replace(region, specs=region.specs * len(served))
    answer = with_dropped_open_roles(
        region, {"origin"}, giving_role=giver_word(query), each_giver=True
    )
    assert (answer.status, bool(answer.warnings)) == (status, noted)


@pytest.mark.parametrize(
    "query",
    [
        "ODA to Kenya from each donor, 2020 to 2024",
        "ODA to Kenya by donor in 2022",
        "ODA to Kenya from every donor in 2022",
        "Nigeria debt service for PPG debt by creditor, 2024",
    ],
)
def test_a_question_for_givers_a_series_marks_keeps_its_answer(query):
    """The corpus questions that name donors or creditors, each answered by data with sides."""
    word = giver_word(query)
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
