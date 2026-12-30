"""Tests of a described dataset end to end (`entry.dataset_resubmit`), and of described
datasets answered together. Requests use offline fixtures and fake model clients.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from dfo_apis.search.models.spec.scope import Option, OptionAvailability, SlotBinding
from dfo_apis.search.models.spec.spec_id import build_spec_identity
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.grammar import RequestedWindow, Slot, TimeWindow
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.render.plan import render_sentence
from dfo_apis.search.scope import rules as scope_rules
from dfo_apis.search.scope.axes.region import region_groups
from dfo_apis.search.scope.tables import AxisTable
from dfo_data_tools.indexes.code_index.model.scope_conventions import REGION_READINGS
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from search.engine.entry import dataset_resubmit
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.resubmit_request import ResubmitIdentityPayload
from tests.apis.search.support._base_identity import (
    GDP_SHAPE,
    PERSON_COUNT_SHAPE,
    make_identity,
    subject_entity,
    where_slots_for,
)
from tests.apis.search.support._binders import BIRTH_RATE_CANDIDATES, KeyedBindReplyLLM
from tests.apis.search.support._builders import sv_arcs as _sv_arcs
from tests.apis.search.support._builders import value_slot as _value_slot
from tests.apis.search.support._described import describe_request, described
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, offline_resolve, walk_options
from tests.apis.search.support._merged import answered_together
from tests.apis.search.test_parts_shape import (
    MIDDLE_FAILS_QUERY,
    MIDDLE_FAILS_VARIABLES,
    llm_with_reading,
)
from tests.data_tools.indexes.code_index.aid_identity import education_aid_identity
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing
from tests.fixtures import FakeGraph, fixture_provenance_names

# Some answers here read several parts concurrently, so the parts' reads interleave and
# repeat in an order that varies between runs; the distinct reads are compared.
pytestmark = [
    pytest.mark.usefixtures(
        "_held_families_read_off_the_loop",
        "_label_reads_inline",
        "_pin_extract_date",
        "_related_reads_inline",
        "_reset_trace_id",
        "_listed_catalogue",
        "request_log",
    ),
    pytest.mark.unordered_requests,
]

_INDIA = "country/IND"
_USA = "country/USA"

_ACTIVITY_SOURCE_SLOT = Slot.model_validate(
    {
        "key": {
            "axis": "how",
            "property": {"ref": "activitySource", "label": "activity source"},
            "label": "activity source",
        },
        "binding": {"kind": "unbound"},
    }
)


@pytest.fixture
def _listed_catalogue(bind_catalogue, serve_catalogue) -> None:
    catalogue = listing(fixture_provenance_names("dc/base/IndiaCensus"))
    bind_catalogue(catalogue)
    serve_catalogue(catalogue)


def gdp_identity(entity_dcid: str) -> BaseIdentity:
    """The identity of one place's GDP; its StatVar declares `activitySource`."""
    return make_identity(GDP_SHAPE, [_ACTIVITY_SOURCE_SLOT], entities=[subject_entity(entity_dcid)])


def test_a_mixed_answer_composes_one_sentence_over_every_part():
    """A definite part, a part with no data and a candidates part state one sentence, each
    token under its part."""
    result = offline_resolve(
        make_request(MIDDLE_FAILS_QUERY),
        llm=KeyedBindReplyLLM(
            BIRTH_RATE_CANDIDATES,
            delegate=llm_with_reading(MIDDLE_FAILS_VARIABLES, ["Ethiopia"]),
        ),
    )

    assert result.status == "mixed"
    assert [p.status for p in result.parts] == ["definite", "no_data", "candidates"]
    assert result.rendered_sentence
    assert result.sentence_plan
    assert {0, 1, 2} <= {t.part_index for t in result.sentence_plan}


def test_a_resubmit_drops_a_label_only_group():
    """A group naming no graph node drops from the Spec, since nothing ties its label to the
    role's entities."""
    graph = FakeGraph()
    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(
            identity=gdp_identity(_INDIA),
            entity_groups={
                "observationAbout": EntityGroup(ref=None, label="South Asia's largest economy")
            },
        ),
        graph=graph,
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )
    assert region.status == "definite"
    assert region.spec.resolved.entity_groups is None


def test_a_described_dataset_states_a_spec_sentence_without_departures():
    """The spec sentence holds heading and byline tokens only, the same sentence a fresh
    render of the spec states, and the answer's sentence opens with it."""
    result = offline_resolve(describe_request(gdp_identity(_INDIA)))

    (part,) = result.parts
    assert part.status == "definite"
    plan = part.spec.resolved.sentence_plan
    assert plan
    assert {token.segment for token in plan} <= {"heading", "byline"}
    assert part.spec.resolved.rendered_sentence == render_sentence(part.spec)
    assert result.rendered_sentence is not None
    assert result.rendered_sentence.startswith(part.spec.resolved.rendered_sentence)


# Two identities sharing one shape and differing in gender, a single "value" slot, fold where
# their windows agree and stand apart where they do not.
_GENDER_ENTITY = "country/IND"
FEMALE_SV = "Count_Person_Female"
MALE_SV = "Count_Person_Male"


def gender_fold_graph() -> FakeGraph:
    """Build female and synthetic male population nodes.
    Both carry India observations for 2001-2021.
    """
    fixtures_dir = Path(__file__).parents[2] / "fixtures"
    nodes = json.loads((fixtures_dir / "graph_nodes.json").read_text())
    obs = json.loads((fixtures_dir / "graph_obs.json").read_text())
    nodes[MALE_SV] = {
        "label": "Male population",
        "type": "StatisticalVariable",
        "arcs": _sv_arcs(
            pop_type="Person",
            meas_prop="count",
            stat_type="measuredValue",
            label="Male population",
            gender="Male",
        ),
    }
    fixed_obs = [
        {
            "earliestDate": "2001",
            "latestDate": "2021",
            "obsCount": 3,
            "provenanceId": "dc/base/IndiaCensus",
        }
    ]
    obs[f"{FEMALE_SV}|{_GENDER_ENTITY}"] = fixed_obs
    obs[f"{MALE_SV}|{_GENDER_ENTITY}"] = fixed_obs
    return FakeGraph(nodes=nodes, obs=obs)


def gender_identity(
    gender: str,
    *,
    window: RequestedWindow | None,
    places: Sequence[str] = (_GENDER_ENTITY,),
) -> BaseIdentity:
    entities = [subject_entity(place) for place in places]
    gender_slot = _value_slot("how", "gender", "gender", gender, gender)
    _, identity = build_spec_identity(
        PERSON_COUNT_SHAPE,
        [gender_slot, *where_slots_for(entities)],
        identity_version="spec1",
        entities=entities,
        requested_window=window,
        open_roles=(),
    )
    return identity


def test_window_disagreement_blocks_fold_editing_to_agree_enables_it():
    graph = gender_fold_graph()
    sdmx = FakeSdmxClient(observations={}, availability={})
    female = gender_identity("Female", window=None)

    misaligned_male = gender_identity("Male", window=TimeWindow(start_year=2001, end_year=2010))
    unfolded = answered_together(
        [female, misaligned_male],
        graph=graph,
        sdmx=sdmx,
    )
    assert [p.status for p in unfolded.parts] == ["definite", "definite"]
    assert unfolded.parts[0].spec.spec_id != unfolded.parts[1].spec.spec_id
    assert not any(w.code == "binding_folded" for p in unfolded.parts for w in p.warnings)

    aligned_male = gender_identity("Male", window=None)
    folded = answered_together(
        [female, aligned_male],
        graph=graph,
        sdmx=sdmx,
    )
    assert [p.status for p in folded.parts] == ["definite", "definite"]
    first, second = folded.parts
    assert first.spec.spec_id == second.spec.spec_id
    assert not any(w.code == "binding_folded" for w in first.warnings)
    assert any(w.code == "binding_folded" for w in second.warnings)
    gender_slot = next(
        s
        for s in first.spec.resolved.slots
        if s.key.property is not None and s.key.property.ref == "gender"
    )
    assert gender_slot.binding.kind == "set"
    assert {v.ref.ref for v in gender_slot.binding.values if v.ref is not None} == {
        "Female",
        "Male",
    }


def test_a_described_dataset_resolves_definite():
    result = offline_resolve(describe_request(gdp_identity(_INDIA)))
    assert result.status == "definite"
    assert result.parts[0].status == "definite"


def test_an_outcome_leaves_the_other_parts_unaffected():
    """A valid place with no GDP observations answers no_data, and the part beside it stays
    definite."""
    result = answered_together([gdp_identity(_INDIA), gdp_identity(_USA)])
    assert result.status == "mixed"
    india_part, usa_part = result.parts
    assert india_part.status == "definite"
    assert usa_part.status == "no_data"
    assert usa_part.no_data.reason == "no_observations"


def test_a_describe_answers_the_spec_its_identity_resolves_to():
    identity = gdp_identity(_INDIA)
    part = described(identity)
    assert part.status == "definite"

    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(identity=identity),
        graph=FakeGraph(),
        sdmx=FakeSdmxClient(),
        coverage=empty_coverage_snapshot(),
        options=walk_options(FakeGraph()),
    )
    assert region.status == "definite"
    assert part.spec.spec_id == region.specs[0].spec_id


SOURCE_A = "sector:1"
SOURCE_B = "sector:2"


def activity_source_rule(base, record, facts) -> AxisTable:
    """A synthetic axis over the GDP identity's activitySource slot, which the base holds
    on its first option."""
    return AxisTable(
        axis="sector",
        options=tuple(
            Option(
                option_id=option_id,
                label=option_id,
                binding=SlotBinding(slot="activitySource", state="value", refs=[ref]),
                availability=OptionAvailability(status="available"),
            )
            for option_id, ref in ((SOURCE_A, "SourceA"), (SOURCE_B, "SourceB"))
        ),
        preference=(SOURCE_A, SOURCE_B),
        held=SOURCE_A,
        rules={SOURCE_A: "test_activity_source"},
    )


@pytest.mark.parametrize("live_axis", [False, True], ids=["no-live-axis", "synthetic-axis"])
def test_a_described_dataset_states_its_own_scope_under_its_own_id(live_axis, monkeypatch):
    """A describe compiles its identity with no entry: the scope's base and compiled ids are
    the dataset's own, and each live axis reads the option the definition selects."""
    if live_axis:
        monkeypatch.setattr(scope_rules, "AXIS_RULES", {"sector": activity_source_rule})
    identity = gdp_identity(_INDIA)
    part = described(identity)

    scope = part.spec.resolved.scope_choices
    assert scope is not None
    assert (scope.id, scope.base.spec_id, scope.compiled.spec_id) == (part.spec.spec_id,) * 3
    assert [(c.axis, c.active) for c in scope.choices] == (
        [("sector", SOURCE_A)] if live_axis else []
    )
    assert scope.entries == []


class _Captured(Exception):
    """Stops a describe at its resolve, once the payload it posts is captured."""


@pytest.mark.parametrize("composite", [True, False], ids=["composite", "table"])
def test_a_region_s_members_are_posted_as_the_graph_region(monkeypatch, composite):
    """A definition listing a graph region's members is resolved with the region as its group,
    whether it is a provider-inclusive composite, read as its bilateral table identity, or the
    table itself. A group naming the OECD's registry group over those members is restated as
    the graph region alike."""
    row = next(row for row in REGION_READINGS if row.region == "SubSaharanAfrica")
    total = get_index().parties[row.total]
    assert total.totals is not None
    held = shared_membership_policy().members(row.region).members
    assert isinstance(held, tuple)
    document = education_aid_identity(
        source="provenance/ONEBilateralAndImputedMultilateral" if composite else None
    )
    document["entities"] = {"origin": ["country/FRA"], "destination": sorted(held)}
    identity = BaseIdentity.model_validate(document)
    seen = []

    def _capture(*, inp, **_kwargs):
        seen.append(inp)
        raise _Captured

    monkeypatch.setattr(dataset_resubmit, "resolve_spec_resubmit", _capture)

    with pytest.raises(_Captured):
        described(identity)

    (payload,) = seen
    region = {"destination": EntityGroup(ref=row.region, label=row.name)}
    assert payload.entity_groups == region
    assert (payload.identity.facets or {}).get("provenance") is None
    posted = {"destination": EntityGroup(label=row.name, group_id=total.totals)}
    assert region_groups(posted, identity, index=get_index()) == region
