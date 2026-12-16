"""A part a question answered records what the question gave its departures
(`PartAsked.question`), and a part the dataset_resubmit door rebuilds from an entry states
them again against the identity it then answers (`asked.restored_question`).

The parts are answered over `test_whole_total_bind_e2e`'s DAC2a, CRS and DAC1 ODA through
the parsed door: Ethiopia's receipts from France, the official and the private donors'
totals, France's to every recipient, and Korea's ODA as a donor and, until 1999, as a
recipient. The replay property also runs over every first answer
`test_first_answer_place_scenarios` records.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from dfo_apis.search.models.doors.request import (
    DatasetResubmitInput,
    ParsedInput,
    ResolveOptions,
    ResolveRequest,
    ResubmitCandidate,
    ResubmitCandidatesEntry,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.doors.response import (
    DefinitePart,
    Part,
    Resolution,
)
from dfo_apis.search.models.parts.asked import (
    MAX_ASKED_NAMES,
    AskedReading,
    AskedSet,
)
from dfo_apis.search.models.parts.warning_codes import SLOT_DEFAULTED
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.identity import (
    IdentityWindowRange,
)
from dfo_apis.search.resolve.answer.asked import QuestionInputs, asked_question
from dfo_apis.search.resolve.resubmit import promote as resubmit_promote
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.service.entry import dataset_entries, dataset_resubmit
from dfo_data_tools.indexes.entity_resolution.shared import shared_memberships
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from tests.apis.search.resolve.parts import test_first_answer_place_scenarios as scenarios
from tests.apis.search.resolve.parts.test_same_shape import role_bound_region
from tests.apis.search.service.entry import test_whole_total_bind_e2e as world
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.data_tools.indexes.code_index.aid_identity import CRS_PROVENANCE
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import listing

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# The departures a rebuilt part does not state again from its question record: a phrase,
# unit or exclusion the question left unapplied, a place named on a side the measure lacks,
# an organisation's reading, the dataset a part defaulted to, the election's closest match,
# and an open role the answer drops.
_DROPPED = frozenset(
    {
        "measure_not_applied",
        "direction_discarded",
        "organisation_read_as_source",
        "organisation_read_as_party",
        "dataset_defaulted",
        "closest_match",
        "breakdown_not_applied",
    }
)
_KOREA_MEMBERS = (*world.DAC2A_PAIR, *world.DAC1_ODA)

type Departures = list[tuple[str, str | None, str | None, str | None, str]]


def _departures(part: Part) -> Departures:
    """Every departure `part` states that a rebuilt part states again, field by field."""
    return [
        (d.code, d.binding_ref, d.asked, d.shown, d.text)
        for d in getattr(part, "departures", ())
        if d.code not in _DROPPED
    ]


def _post(entries: list[Any], *, members: tuple[str, ...] | None = None) -> list[Part]:
    """The parts the dataset_resubmit door answers for `entries` over the world's graph."""
    response = offline_resolve(
        ResolveRequest(
            input=DatasetResubmitInput(entries=entries), response_options=ResolveOptions()
        ),
        graph=world.whole_total_graph(members=members),
        llm=world.ScriptedLLM(world.VARIABLE),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return list(response.parts)


def _ask(*parts: dict[str, Any], members: tuple[str, ...] | None = None) -> list[Part]:
    """The parts the parsed door answers for `parts`, in the world's part form."""
    request = ResolveRequest(
        input=ParsedInput(parts=[part for spec in parts for part in world.parsed(spec).input.parts])
    )
    response = offline_resolve(
        request,
        graph=world.whole_total_graph(members=members),
        llm=world.ScriptedLLM(world.VARIABLE),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return list(response.parts)


def _oda(*entities: dict[str, str], time: str = "2021") -> dict[str, Any]:
    return {"entities": list(entities), "time": time, "variable": world.VARIABLE}


_UNDIRECTED_ETHIOPIA = {"text": "Ethiopia"}
_KOREA = {"text": "Korea"}
_NAMED_SIDE = {"role": "from", "text": "official donors"}
_ALL_DONORS = {"role": "from", "text": "all donors"}
_AGGREGATE = {
    **_oda(world.TO_ETHIOPIA),
    "operations": [{"phrase": "total aid from all donors", "verb": "aggregate"}],
}

type Coverage = Callable[[pytest.MonkeyPatch], None]
_ETHIOPIA: Coverage = world.coverage
_KOREA_COVERAGE: Coverage = world.korea_coverage

_QUESTIONS = [
    pytest.param(_ETHIOPIA, _oda(world.TO_ETHIOPIA), None, id="no-donor-named"),
    pytest.param(_ETHIOPIA, _oda(world.TO_ETHIOPIA, _NAMED_SIDE), None, id="official-donors-named"),
    pytest.param(_ETHIOPIA, _AGGREGATE, None, id="aggregate"),
    pytest.param(_ETHIOPIA, _oda(_UNDIRECTED_ETHIOPIA), None, id="undirected-by-coverage"),
    pytest.param(
        _ETHIOPIA,
        _oda(_UNDIRECTED_ETHIOPIA, world.FROM_FRANCE),
        None,
        id="undirected-by-complement",
    ),
    pytest.param(
        _KOREA_COVERAGE, _oda(_KOREA, time="1995"), _KOREA_MEMBERS, id="undirected-by-declaration"
    ),
    pytest.param(
        _KOREA_COVERAGE, _oda(_KOREA, time="2005"), _KOREA_MEMBERS, id="undirected-korea-2005"
    ),
    pytest.param(
        _ETHIOPIA,
        _oda(world.TO_ETHIOPIA, _ALL_DONORS),
        world.CRS_ONLY,
        id="all-donors-unpublished",
    ),
]


@pytest.mark.parametrize(("coverage", "question", "members"), _QUESTIONS)
def test_a_verbatim_replay_states_the_first_answers_departures(
    coverage: Coverage,
    question: dict[str, Any],
    members: tuple[str, ...] | None,
    monkeypatch: pytest.MonkeyPatch,
):
    """Posting each part's entry back verbatim states the departures the first answer
    stated, field by field, less those a rebuilt part does not state again (`_DROPPED`):
    the donors read whole where the question named none, the words of a side it named, a
    place it named without a direction, under each rule, and a whole population the
    dataset publishes no total of."""
    coverage(monkeypatch)
    first = _ask(question, members=members)
    assert any(_departures(part) for part in first)

    replayed = _post([part.entry for part in first], members=members)

    assert [_departures(part) for part in replayed] == [_departures(part) for part in first]


# The scenarios whose first answer states a departure a rebuilt part does not state again,
# by code, with the issue that tracks it: a direction the question discarded (apis#635),
# and a no_data part's sources the origin registry withholds, which a placeholder entry
# states only from a read it does not make (apis#637).
_UNRESTORED: dict[str, tuple[frozenset[str], str]] = {
    "income-alternate-role-cannot-take-the-place": (
        frozenset({"direction_discarded"}),
        "apis#635",
    ),
    "named-directed-reelect": (frozenset({"direction_discarded"}), "apis#635"),
    "named-withheld-unlisted-source": (frozenset({"entity_unavailable"}), "apis#637"),
}


@pytest.fixture
def _scenario_world(bind_catalogue, declare_regions, monkeypatch: pytest.MonkeyPatch) -> None:
    """What `test_first_answer_place_scenarios` binds for each scenario: its catalogue
    listing, Africa's members and no wall-clock budget on the reads."""
    bind_catalogue(
        listing(
            {
                scenarios.SOURCE: "Scenario fixture",
                scenarios.FIXTURE_PROVENANCE: "Coverage fixture",
            }
        )
    )
    declare_regions({scenarios.AFRICA: scenarios.CHILDREN[scenarios.AFRICA]["Country"]})
    monkeypatch.setattr(scenarios.bound_values, "ROLE_CLASS_WALK_BUDGET_S", 1e6)
    monkeypatch.setattr(scenarios.default_presence, "EVERY_PLACE_SECONDS", 1e6)


def _stated(part: Part, *, without: frozenset[str] = frozenset()) -> tuple[Departures, list[str]]:
    """Every departure `part` states whose code is not in `without`, field by field, and
    each dataset note it states."""
    departures = [
        (d.code, d.binding_ref, d.asked, d.shown, d.text)
        for d in getattr(part, "departures", ())
        if d.code not in without
    ]
    return departures, [w.message for w in part.warnings if w.code == SLOT_DEFAULTED]


def _scenario_first(
    scenario_id: str, monkeypatch: pytest.MonkeyPatch, search_settings: Any
) -> list[Part]:
    """The parts `scenario_id`'s first answer gives, each carrying its entry, with the
    scenario's settings and coverage bound for a resubmit."""
    scenario = scenarios.SCENARIOS[scenario_id]
    scenarios.patch_settings(scenario, search_settings)
    first = list(scenarios.assembled_response(scenarios.resolve(scenario), scenario.query).parts)
    assert all(part.entry is not None for part in first)
    patch_coverage(monkeypatch, list(scenario.coverage_rows), role_names=scenarios.ROLE_NAMES)
    return first


def _scenario_post(scenario_id: str, entries: list[Any]) -> list[Part]:
    """The parts the dataset_resubmit door answers for `entries` over `scenario_id`'s graph."""
    scenario = scenarios.SCENARIOS[scenario_id]
    graph = scenarios.scenario_graph(scenario)
    with scenarios.index_sourced(scenario.index_sourced):
        response = offline_resolve(
            ResolveRequest(input=DatasetResubmitInput(entries=entries)),
            graph=graph,
            sdmx=FakeSdmxClient(
                observations={}, availability={}, scope_availability=graph.scope_availability
            ),
            materialise_graph=scenarios.materialise_graph(graph, scenario),
        )
    assert isinstance(response, Resolution), response
    return list(response.parts)


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_scenario_world",
)
@pytest.mark.parametrize("scenario_id", sorted(json.loads(scenarios.SNAPSHOT.read_text())))
def test_a_verbatim_replay_of_a_recorded_first_answer_states_its_departures_and_notes(
    scenario_id: str, monkeypatch: pytest.MonkeyPatch, search_settings
):
    """Each first answer `tests/fixtures/first_answer_place_scenarios.json` records, posted
    back as its part's entry over the scenario's graph and coverage, states the departures
    and dataset notes the first answer stated, field by field: a definite part's from its
    question record, a refusal's from the outcome its placeholder entry restates. A
    scenario `_UNRESTORED` lists states every other departure again and drops those codes,
    which the issue it names tracks."""
    first = _scenario_first(scenario_id, monkeypatch, search_settings)
    unrestored, issue = _UNRESTORED.get(scenario_id, (frozenset(), ""))
    replayed = _scenario_post(scenario_id, [part.entry for part in first])
    assert [_stated(part, without=unrestored) for part in replayed] == [
        _stated(part, without=unrestored) for part in first
    ]
    if unrestored:
        # Restoring the code makes the replay whole; drop the scenario from `_UNRESTORED`.
        assert [_stated(part) for part in replayed] != [_stated(part) for part in first]
        pytest.xfail(f"a rebuilt part does not state {', '.join(sorted(unrestored))} ({issue})")


def _with_sets(
    entry: Any, edit: Callable[[list[AskedSet]], list[AskedSet]]
) -> ResubmitIdentityEntry:
    """`entry`, an identity entry, with the sets its question record names as `edit`
    returns them."""
    assert isinstance(entry, ResubmitIdentityEntry)
    assert entry.asked is not None
    assert entry.asked.question is not None
    question = entry.asked.question
    assert question.named_sets
    edited = question.model_copy(update={"named_sets": edit(question.named_sets)})
    return entry.model_copy(update={"asked": entry.asked.model_copy(update={"question": edited})})


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_scenario_world",
)
def test_a_posted_set_states_what_the_graph_confirms_of_it(
    monkeypatch: pytest.MonkeyPatch, search_settings
):
    """ "Mortality count in Africa and Norway" counts Africa's members without values against
    Africa. An entry posting the set under another label states the graph's label for the
    node, as the first answer did. An entry posting members the graph does not hold for the
    node drops the set, so its members without values are named one by one, as from an
    entry recording no set."""
    scenario_id = "named-region-and-country"
    (first,) = _scenario_first(scenario_id, monkeypatch, search_settings)
    entry = first.entry

    relabelled = _with_sets(
        entry,
        lambda sets: [
            s.model_copy(update={"group": s.group.model_copy(update={"label": "X"})}) for s in sets
        ],
    )
    (forged_label,) = _scenario_post(scenario_id, [relabelled])
    assert _stated(forged_label) == _stated(first)

    unheld = _with_sets(
        entry,
        lambda sets: [
            s.model_copy(update={"members": sorted([scenarios.GHA, scenarios.NOR])}) for s in sets
        ],
    )
    (forged_members,) = _scenario_post(scenario_id, [unheld])
    (none_named,) = _scenario_post(scenario_id, [_with_sets(entry, lambda _: [])])
    assert _stated(none_named) != _stated(first)
    assert _stated(forged_members) == _stated(none_named)


def test_a_click_keeps_every_other_parts_departures(monkeypatch: pytest.MonkeyPatch):
    """ "ODA to Ethiopia" and "ODA from France to Ethiopia", Ethiopia named without a
    direction in the second, in 2021. A click on any row of either part leaves the other
    part's departures as they were: the donors read whole with no donor named, which on ODA
    are the official donors, and Ethiopia read as the recipient because the part names the
    provider."""
    world.coverage(monkeypatch)
    first = _ask(_oda(world.TO_ETHIOPIA), _oda(_UNDIRECTED_ETHIOPIA, world.FROM_FRANCE))
    assert [[d[0] for d in _departures(part)] for part in first] == [
        ["whole_total_read", "official_donors_read"],
        ["direction_inferred"],
    ]

    clicks = 0
    for clicked, part in enumerate(first):
        for row in part.sources:
            if row.request is None:
                continue
            after = _post(list(row.request.entries))
            for index, sibling in enumerate(first):
                if index != clicked:
                    assert _departures(after[index]) == _departures(sibling), row.key
            clicks += 1
    assert clicks


@pytest.mark.parametrize(
    ("year", "provider"),
    [
        pytest.param("1995", "OECD DAC2a", id="declaration"),
        pytest.param("2005", None, id="coverage"),
    ],
)
def test_a_switched_part_states_what_its_question_asked_of_the_new_dataset_states(
    year: str, provider: str | None, monkeypatch: pytest.MonkeyPatch
):
    """ "ODA in Korea" answers from DAC1, which reads Korea as a provider: in 1995 because
    DAC1 lists Korea among its providers, while DAC2a also holds it as a recipient, and in
    2005 because only the provider side holds data. A click to DAC2a states the departure
    the same question answered from DAC2a alone states, which in 1995 cites DAC2a's list."""
    world.korea_coverage(monkeypatch)
    (first,) = _ask(_oda(_KOREA, time=year), members=_KOREA_MEMBERS)
    (fresh,) = _ask(_oda(_KOREA, time=year), members=world.DAC2A_PAIR)
    (row,) = (row for row in first.sources if row.key == world.DAC2A and row.request is not None)

    (switched,) = _post(list(row.request.entries), members=_KOREA_MEMBERS)

    assert isinstance(switched, DefinitePart), switched
    assert _departures(switched) == _departures(fresh)
    assert [d[0] for d in _departures(switched)] == ["direction_inferred"]
    if provider is not None:
        assert provider in _departures(switched)[0][4]


def _ethiopia_and_germany(monkeypatch: pytest.MonkeyPatch) -> None:
    """The world's coverage of Ethiopia's receipts, with DAC2a's series to Germany from
    France and the official donors' total, so an edit to Germany answers."""
    names = RoleNames(donor="financingProvider", recipient="financingRecipient")
    years = [2019, 2020, 2021]
    patch_coverage(
        monkeypatch,
        [
            *(
                (world.DAC2A_MEMBER, "dac2a", donor, recipient, years)
                for donor in (world.OFFICIAL, world.PRIVATE, world.FRA)
                for recipient in (world.ETH, world.DEU)
            ),
            (world.DAC2A_MEMBER, "dac2a", world.FRA, world.ALL_RECIPIENTS, years),
            (world.CRS_MEMBER, "crs", world.FRA, world.ETH, years),
        ],
        role_names=dict.fromkeys((world.DAC2A_MEMBER, world.CRS_MEMBER), names),
        facet_metadata={
            "dac2a": FacetMetadata(provenance_id=world.DAC2A, unit="USD"),
            "crs": FacetMetadata(provenance_id=CRS_PROVENANCE, unit="USD"),
        },
    )


def _with_entities(entry: ResubmitIdentityEntry, **entities: list[str]) -> ResubmitIdentityEntry:
    identity = entry.identity.model_copy(
        update={"entities": {**entry.identity.entities, **entities}}
    )
    groups = {
        role: group for role, group in (entry.entity_groups or {}).items() if role not in entities
    }
    return entry.model_copy(update={"identity": identity, "entity_groups": groups})


def _recorded_on_the_crs(entry: ResubmitIdentityEntry) -> ResubmitIdentityEntry:
    """`entry` as the entry of a CRS answer, which reads no side whole, after an edit of its
    measure to DAC2a's ODA: its question record made against the CRS."""
    asked = entry.asked
    assert asked is not None
    assert asked.question is not None
    question = asked.question.model_copy(update={"dataset": CRS_PROVENANCE, "whole_sides": []})
    return entry.model_copy(update={"asked": asked.model_copy(update={"question": question})})


def _in_2020(entry: ResubmitIdentityEntry) -> ResubmitIdentityEntry:
    window = IdentityWindowRange(start_year=2020, end_year=2020)
    return entry.model_copy(
        update={"identity": entry.identity.model_copy(update={"requested_window": window})}
    )


@pytest.mark.parametrize(
    ("edit", "stated"),
    [
        pytest.param(
            _in_2020,
            ["whole_total_read:inferred", "official_donors_read", "direction_inferred"],
            id="date",
        ),
        pytest.param(
            lambda entry: _with_entities(entry, origin=[world.FRA]),
            ["direction_inferred"],
            id="donor-named",
        ),
        pytest.param(
            lambda entry: _with_entities(entry, destination=[world.DEU]),
            ["whole_total_read:inferred", "official_donors_read"],
            id="place-replaced",
        ),
        pytest.param(
            _recorded_on_the_crs,
            ["whole_total_read:inferred", "official_donors_read", "direction_inferred"],
            id="measure-edit-from-another-dataset",
        ),
    ],
)
def test_an_edit_states_what_the_question_still_says_of_the_edited_identity(
    edit: Callable[[ResubmitIdentityEntry], ResubmitIdentityEntry],
    stated: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA in Ethiopia in 2021" reads the official donors' total with no donor named and
    Ethiopia as the recipient. An edit of its entry, which carries no origin, keeps both
    on a date edit, keeps the direction when a donor is named, and drops the direction
    when the place is replaced, where the donors are still read whole with none named, the
    official donors on ODA (`official_donors_read`). An
    entry whose record was made against another dataset, a measure edit from a CRS answer
    reading no side whole, compares no totals, so the donors read whole on DAC2a state that
    none was named."""
    _ethiopia_and_germany(monkeypatch)
    (first,) = _ask(_oda(_UNDIRECTED_ETHIOPIA))
    assert isinstance(first.entry, ResubmitIdentityEntry)

    (part,) = _post([edit(first.entry)])

    assert isinstance(part, DefinitePart), part

    found = [
        f"{code}:inferred" if code == "whole_total_read" and text.startswith("No donor") else code
        for code, _, _, _, text in _departures(part)
    ]
    assert found == stated


_DAC = "groups/OECD.DAC"
_DAC_TOTAL_READING = AskedReading(
    reading="total", ref=_DAC, total="DACCountriesTotal", group_id=_DAC
)


def _dac_coverage(monkeypatch: pytest.MonkeyPatch) -> tuple[str, ...]:
    """DAC2a holds ODA to Ethiopia in 2021 from the DAC countries' total and from each DAC
    member. Returns the members."""
    members = shared_memberships().groups.get(_DAC).members()
    assert isinstance(members, tuple)
    patch_coverage(
        monkeypatch,
        [
            (world.DAC2A_MEMBER, "dac2a", party, world.ETH, [2021])
            for party in ("DACCountriesTotal", *members)
        ],
        role_names={
            world.DAC2A_MEMBER: RoleNames(donor="financingProvider", recipient="financingRecipient")
        },
        facet_metadata={"dac2a": FacetMetadata(provenance_id=world.DAC2A, unit="USD")},
    )
    return members


def test_a_group_read_another_way_after_an_edit_states_the_questions_words(
    monkeypatch: pytest.MonkeyPatch,
):
    """ "ODA from DAC to Ethiopia" binds the DAC countries' total under the total's label.
    An edit of its entry to the DAC's members, posting the group by its registry id, reads
    the group under the registry's label, and its departure asks for "DAC", the question's
    words, which the record keeps for every label the group can take."""
    members = _dac_coverage(monkeypatch)
    (first,) = _ask(_oda({"role": "from", "text": "DAC"}, world.TO_ETHIOPIA))
    assert isinstance(first, DefinitePart)
    assert isinstance(first.entry, ResubmitIdentityEntry)
    groups = first.spec.resolved.entity_groups
    assert groups is not None
    assert (groups["origin"].label, groups["origin"].total) == (
        "DAC countries",
        "DACCountriesTotal",
    )
    assert first.asked is not None and first.asked.question is not None
    readings = first.asked.question.entity_readings
    assert readings is not None
    assert readings["DAC countries"] == _DAC_TOTAL_READING

    entry = first.entry
    edited = entry.model_copy(
        update={
            "identity": entry.identity.model_copy(
                update={"entities": {**entry.identity.entities, "origin": sorted(members)}}
            ),
            "entity_groups": {"origin": EntityGroup(label="DAC countries", group_id=_DAC)},
        }
    )
    graph = world.whole_total_graph()
    graph._nodes.update({dcid: {"label": dcid, "type": "Country"} for dcid in members})
    (part,) = offline_resolve(
        ResolveRequest(input=DatasetResubmitInput(entries=[edited])),
        graph=graph,
        llm=world.ScriptedLLM(world.VARIABLE),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    ).parts

    assert isinstance(part, DefinitePart), part
    groups = part.spec.resolved.entity_groups
    assert groups is not None
    assert groups["origin"].label == shared_memberships().groups.get(_DAC).label
    assert [(code, asked) for code, _, asked, _, _ in _departures(part)] == [
        ("group_read_as_members", "DAC")
    ]
    # The edit binds the members, and the record still states what each label names.
    assert part.asked is not None and part.asked.question is not None
    assert part.asked.question.entity_readings == readings


def _dac_first_answer(monkeypatch: pytest.MonkeyPatch) -> DefinitePart:
    """ "ODA from DAC to Ethiopia", answered with the DAC countries' total."""
    _dac_coverage(monkeypatch)
    (first,) = _ask(_oda({"role": "from", "text": "DAC"}, world.TO_ETHIOPIA))
    assert isinstance(first, DefinitePart)
    return first


def test_a_reading_under_a_label_the_record_holds_no_words_for_refuses(
    monkeypatch: pytest.MonkeyPatch,
):
    """An entry whose question record states a reading under a label its entity_words
    lacks refuses at that reading, as invalid input and before any read."""
    first = _dac_first_answer(monkeypatch)
    entry = first.entry
    assert isinstance(entry, ResubmitIdentityEntry)
    assert entry.asked is not None and entry.asked.question is not None
    question = entry.asked.question
    assert "DAC/members" not in question.entity_words
    forged = entry.model_copy(
        update={
            "asked": entry.asked.model_copy(
                update={
                    "question": question.model_copy(
                        update={
                            "entity_readings": {
                                **(question.entity_readings or {}),
                                "DAC/members": _DAC_TOTAL_READING,
                            }
                        }
                    )
                }
            )
        }
    )

    with pytest.raises(EngineInputError) as refused:
        _post([forged])

    assert (refused.value.status, refused.value.code, refused.value.pointer) == (
        422,
        "request_invalid",
        "/input/entries/0/asked/question/entity_readings/DAC~1members",
    )


def _post_dac(entry: ResubmitIdentityEntry) -> Part:
    """The part the door answers for the DAC entry over a graph that holds the total."""
    graph = world.whole_total_graph()
    graph._nodes["DACCountriesTotal"] = {"label": "DAC countries", "type": "Country"}
    (part,) = offline_resolve(
        ResolveRequest(input=DatasetResubmitInput(entries=[entry])),
        graph=graph,
        llm=world.ScriptedLLM(world.VARIABLE),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    ).parts
    return part


_STATED_BILATERAL = {
    "axis": "provider",
    "option_id": "provider:bilateral",
    "provenance": "explicit",
    "origin": {"kind": "text", "text": "bilateral", "start": 0, "end": 9},
}


def _dac_entry_stating_scope(
    monkeypatch: pytest.MonkeyPatch, stated: list[dict[str, Any]]
) -> tuple[ResubmitIdentityEntry, dict[str, Any]]:
    """The entry of "ODA from DAC to Ethiopia", and its wire form with `stated` as its
    question record's stated_scope, as an entry a later revision saved posts it."""
    _dac_coverage(monkeypatch)
    (first,) = _ask(_oda({"role": "from", "text": "DAC"}, world.TO_ETHIOPIA))
    assert isinstance(first, DefinitePart)
    entry = first.entry
    assert isinstance(entry, ResubmitIdentityEntry)
    wire = entry.model_dump(mode="json", by_alias=True, exclude_none=True)
    wire["asked"]["question"]["stated_scope"] = stated
    return entry, wire


def test_a_posted_stated_scope_is_accepted_and_carried_back(monkeypatch: pytest.MonkeyPatch):
    """An entry whose question record holds a stated entry the answer serves, the bilateral
    scope, answers as the entry without it and states no warning, and the rebuilt part's
    record carries it back."""
    plain, wire = _dac_entry_stating_scope(monkeypatch, [_STATED_BILATERAL])
    assert plain.asked is not None and plain.asked.question is not None
    assert plain.asked.question.stated_scope is None

    without = _post_dac(plain)
    with_scope = _post_dac(ResubmitIdentityEntry.model_validate(wire))

    assert isinstance(with_scope, DefinitePart) and isinstance(without, DefinitePart)
    assert _departures(with_scope) == _departures(without)
    assert [w.code for w in with_scope.warnings] == [w.code for w in without.warnings]
    assert with_scope.spec.spec_id == without.spec.spec_id
    assert with_scope.asked is not None and with_scope.asked.question is not None
    carried = with_scope.asked.question.stated_scope
    assert carried is not None
    assert [entry.model_dump(mode="json") for entry in carried] == [
        {**_STATED_BILATERAL, "concept": None}
    ]
    assert isinstance(with_scope.entry, ResubmitIdentityEntry)
    assert with_scope.entry.asked is not None and with_scope.entry.asked.question is not None
    assert with_scope.entry.asked.question.stated_scope == carried


@pytest.mark.parametrize(
    "stated",
    [
        pytest.param([{**_STATED_BILATERAL, "provenance": "carried"}], id="carried"),
        pytest.param(
            [{**_STATED_BILATERAL, "origin": {"kind": "choice", "choice_id": "s:provider"}}],
            id="choice-origin",
        ),
        pytest.param([{**_STATED_BILATERAL, "axis": "unit"}], id="not-a-scope-axis"),
        pytest.param(
            [{**_STATED_BILATERAL, "option_id": "measure_basis:gross"}], id="option-off-axis"
        ),
        pytest.param([], id="empty"),
        pytest.param(
            [_STATED_BILATERAL, {**_STATED_BILATERAL, "option_id": "provider:inclusive"}],
            id="two-on-one-axis",
        ),
        pytest.param([_STATED_BILATERAL] * 7, id="over-the-scope-axes"),
    ],
)
def test_a_malformed_stated_scope_is_refused(
    stated: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
):
    """A posted stated_scope holds at most one entry per scope axis, each explicit, read
    from text, with an option of its axis."""
    _, wire = _dac_entry_stating_scope(monkeypatch, stated)

    with pytest.raises(ValidationError) as refused:
        ResubmitIdentityEntry.model_validate(wire)

    assert {error["loc"][:3] for error in refused.value.errors()} == {
        ("asked", "question", "stated_scope")
    }


def test_a_record_keeps_a_reading_only_beside_its_labels_words(
    monkeypatch: pytest.MonkeyPatch,
):
    """A question record keeps the words of at most MAX_ASKED_NAMES labels, the answer's
    own groups first, and a reading only for a label whose words it keeps, so every label
    with a reading has words and a label past the bound loses both."""
    first = _dac_first_answer(monkeypatch)
    extra = [f"label {i}" for i in range(MAX_ASKED_NAMES)]
    words = {**dict.fromkeys(extra, "DAC"), "DAC countries": "DAC", "all donors": "all"}
    readings = dict.fromkeys((*extra, "DAC countries"), _DAC_TOTAL_READING)

    recorded = asked_question(
        first.spec, QuestionInputs(entity_words=words, entity_readings=readings)
    )

    kept = [*recorded.entity_words]
    assert kept == ["DAC countries", *extra[: MAX_ASKED_NAMES - 1]]
    assert recorded.entity_readings == dict.fromkeys(kept, _DAC_TOTAL_READING)


def test_a_resubmit_states_no_reading_its_own_pass_built(monkeypatch: pytest.MonkeyPatch):
    """A resubmit posts no words for any label, so the region its pass answers holds no
    reading before the record restores one (`asked.restored_question`), even where a phase
    built one."""
    members = _dac_coverage(monkeypatch)
    (first,) = _ask(_oda({"role": "from", "text": "DAC"}, world.TO_ETHIOPIA))
    entry = first.entry
    assert isinstance(entry, ResubmitIdentityEntry)

    def reading(phase: Callable[..., Any]) -> Callable[..., Any]:
        def run(state):
            result = phase(state)
            if result is None:
                return None
            return dataclasses.replace(
                result, entity_readings={"DAC countries": _DAC_TOTAL_READING}
            )

        return run

    monkeypatch.setattr(
        resubmit_promote,
        "_PROMOTE_PHASES",
        tuple(reading(p) for p in resubmit_promote._PROMOTE_PHASES),
    )
    restored = dataset_resubmit.restored_question
    seen: list[dict[str, AskedReading]] = []

    def spy(region, asked, *, compare):
        seen.append(dict(region.entity_readings))
        return restored(region, asked, compare=compare)

    monkeypatch.setattr(dataset_resubmit, "restored_question", spy)
    edited = entry.model_copy(
        update={
            "asked": None,
            "identity": entry.identity.model_copy(
                update={"entities": {**entry.identity.entities, "origin": sorted(members)}}
            ),
            "entity_groups": {"origin": EntityGroup(label="DAC countries", group_id=_DAC)},
        }
    )
    graph = world.whole_total_graph()
    graph._nodes.update({dcid: {"label": dcid, "type": "Country"} for dcid in members})

    (part,) = offline_resolve(
        ResolveRequest(input=DatasetResubmitInput(entries=[edited])),
        graph=graph,
        llm=world.ScriptedLLM(world.VARIABLE),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    ).parts

    assert isinstance(part, DefinitePart), part
    assert seen == [{}]


def test_a_bare_identity_post_records_no_question(monkeypatch: pytest.MonkeyPatch):
    """A part the question answered records its question even where it states no
    departure; a part built from an identity posted with no `asked` records none."""
    world.coverage(monkeypatch)
    (first,) = _ask(_oda(world.TO_ETHIOPIA, world.FROM_FRANCE))
    assert isinstance(first, DefinitePart)
    assert _departures(first) == []
    assert first.asked is not None
    assert first.asked.question is not None

    entry = first.entry
    assert isinstance(entry, ResubmitIdentityEntry)
    (bare,) = _post([entry.model_copy(update={"asked": None})])

    assert isinstance(bare, DefinitePart), bare
    assert bare.asked is not None
    assert bare.asked.question is None


@pytest.mark.parametrize(
    "parties",
    [
        pytest.param(["notAParty"], id="unknown-party"),
        pytest.param(["AsianDevelopmentBank"], id="party-on-both-sides"),
        pytest.param(["AdaptationFund", "DACAfrica"], id="parties-on-different-sides"),
    ],
)
def test_a_population_the_index_cannot_place_on_one_side_refuses(
    parties: list[str], monkeypatch: pytest.MonkeyPatch
):
    """ "ODA from all donors to Ethiopia" records the population "all donors" with its
    parties. An entry posting parties the code index holds no row for, one it publishes on
    both sides, or parties on different sides refuses at the population, as invalid input
    and before any read."""
    world.coverage(monkeypatch)
    (first,) = _ask(_oda(world.TO_ETHIOPIA, _ALL_DONORS), members=world.CRS_ONLY)
    entry = first.entry
    assert isinstance(entry, ResubmitIdentityEntry)
    assert entry.asked is not None
    assert entry.asked.question is not None
    (population,) = entry.asked.question.whole_named
    question = entry.asked.question.model_copy(
        update={"whole_named": [population.model_copy(update={"parties": parties})]}
    )
    forged = entry.model_copy(
        update={"asked": entry.asked.model_copy(update={"question": question})}
    )

    with pytest.raises(EngineInputError) as refused:
        _post([forged], members=world.CRS_ONLY)

    assert (refused.value.status, refused.value.code, refused.value.pointer) == (
        422,
        "request_invalid",
        "/input/entries/0/asked/question/whole_named/0/parties",
    )


_GERMANY = {"text": "Germany"}


@pytest.mark.parametrize(
    "parts",
    [
        pytest.param(
            (_oda(_UNDIRECTED_ETHIOPIA, world.FROM_FRANCE), _oda(_GERMANY, world.FROM_FRANCE)),
            id="undirected-by-complement",
        ),
        pytest.param((_oda(_UNDIRECTED_ETHIOPIA), _oda(_GERMANY)), id="undirected-by-coverage"),
    ],
)
def test_a_folded_parts_entry_states_what_the_folded_part_stated(
    parts: tuple[dict[str, Any], ...], monkeypatch: pytest.MonkeyPatch
):
    """Two parts naming Ethiopia and Germany without a direction merge into one answer,
    and the second folds into it, stating no direction of its own. Its entry, posted alone,
    states the departures the folded part stated, since its question record holds no
    direction it did not state (`asked.QuestionInputs.folded`)."""
    _ethiopia_and_germany(monkeypatch)
    first = _ask(*parts)
    assert [warning.code for warning in first[1].warnings] == ["binding_folded"]

    (alone,) = _post([first[1].entry])

    assert _departures(alone) == _departures(first[1])


def test_a_candidates_set_rebuilt_from_entries_with_no_question_record_holds_no_words():
    """A rebuilt candidates set whose readings restored no question words, as from an entry
    issued before the record existed, holds none (`RegionResult.entity_words` None), so its
    departures carry no question words, as such a set did. It states no reading of a label
    either, whatever reading a survivor's pass built."""
    readings = [
        dataclasses.replace(
            role_bound_region(dcid, origin_dcids=frozenset({"country/FRA"}), earliest_index=0),
            entity_words=None,
            entity_readings={"DAC countries": _DAC_TOTAL_READING},
        )
        for dcid in ("country/KEN", "country/UGA")
    ]
    entry = ResubmitCandidatesEntry(
        variable_text="aid",
        ordering="intent_rank",
        truncated=False,
        candidates=[
            ResubmitCandidate(
                identity=reading.spec.definition.identity,
                entity_groups=reading.spec.resolved.entity_groups,
            )
            for reading in readings
        ],
    )

    region = dataset_entries._build_candidates_region(entry, readings, index=0)

    assert region.status == "candidates"
    assert region.entity_words is None
    assert region.entity_readings == {}


def test_a_set_takes_a_labels_reading_from_the_survivor_that_supplied_its_words():
    """Two survivors posting one label with different words state the later survivor's
    words and its reading, which is none where it posted none, not the earlier survivor's."""
    first, second = (
        dataclasses.replace(
            role_bound_region(dcid, origin_dcids=frozenset({"country/FRA"}), earliest_index=0),
            entity_words={"DAC countries": words},
            entity_readings=readings,
        )
        for dcid, words, readings in (
            ("country/KEN", "the DAC", {"DAC countries": _DAC_TOTAL_READING}),
            ("country/UGA", "official donors", {}),
        )
    )
    entry = ResubmitCandidatesEntry(
        variable_text="aid",
        ordering="intent_rank",
        truncated=False,
        candidates=[
            ResubmitCandidate(
                identity=reading.spec.definition.identity,
                entity_groups=reading.spec.resolved.entity_groups,
            )
            for reading in (first, second)
        ],
    )

    region = dataset_entries._build_candidates_region(entry, [first, second], index=0)

    assert region.entity_words == {"DAC countries": "official donors"}
    assert region.entity_readings == {}


@pytest.mark.parametrize(
    "fields",
    [
        {"reading": "total", "ref": "africa"},
        {"reading": "oecd", "ref": "africa", "total": "DACAfrica"},
        {"reading": "oecd", "ref": "africa", "group_id": "groups/OECD.DAC"},
        {"reading": "node", "ref": ""},
        {"reading": "node", "ref": "  "},
        {"reading": "total", "ref": "africa", "total": ""},
        {"reading": "oecd", "ref": "africa", "total": "DACAfrica", "group_id": " "},
    ],
)
def test_a_reading_breaking_how_its_kind_is_built_is_refused(fields: dict[str, str]):
    """A total reading carries its total, an OECD reading its total and its group, and every
    id a reading names is non-blank."""
    with pytest.raises(ValidationError):
        AskedReading.model_validate(fields)
