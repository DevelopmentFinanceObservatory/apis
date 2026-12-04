"""A part a question answered records what the question gave its departures
(`PartAsked.question`), and a part the dataset_resubmit door rebuilds from an entry states
them again against the identity it then answers (`asked.restored_question`).

The parts are answered over `test_whole_total_bind_e2e`'s DAC2a, CRS and DAC1 ODA through
the parsed door: Ethiopia's receipts from France, the official and the private donors'
totals, France's to every recipient, and Korea's ODA as a donor and, until 1999, as a
recipient.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from search.models import (
    DatasetResubmitInput,
    DefinitePart,
    IdentityWindowRange,
    ParsedInput,
    Part,
    ResolveOptions,
    ResolveRequest,
    ResubmitIdentityEntry,
)
from series_coverage.schema import FacetMetadata, RoleNames
from tests.code_index.aid_identity import CRS_PROVENANCE
from tests.engine import test_whole_total_bind_e2e as world
from tests.engine._fake_coverage import patch_coverage
from tests.engine._fake_sdmx import FakeSdmxClient
from tests.engine._harness import offline_resolve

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
_KOREA_MEMBERS = (*world._DAC2A_PAIR, *world._DAC1_ODA)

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
        graph=world._graph(members=members),
        llm=world._ScriptedLLM(world._VARIABLE),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return list(response.parts)


def _ask(*parts: dict[str, Any], members: tuple[str, ...] | None = None) -> list[Part]:
    """The parts the parsed door answers for `parts`, in the world's part form."""
    request = ResolveRequest(
        input=ParsedInput(
            parts=[part for spec in parts for part in world._parsed(spec).input.parts]
        )
    )
    response = offline_resolve(
        request,
        graph=world._graph(members=members),
        llm=world._ScriptedLLM(world._VARIABLE),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    return list(response.parts)


def _oda(*entities: dict[str, str], time: str = "2021") -> dict[str, Any]:
    return {"entities": list(entities), "time": time, "variable": world._VARIABLE}


_UNDIRECTED_ETHIOPIA = {"text": "Ethiopia"}
_KOREA = {"text": "Korea"}
_NAMED_SIDE = {"role": "from", "text": "official donors"}
_ALL_DONORS = {"role": "from", "text": "all donors"}
_AGGREGATE = {
    **_oda(world._TO_ETHIOPIA),
    "operations": [{"phrase": "total aid from all donors", "verb": "aggregate"}],
}

type Coverage = Callable[[pytest.MonkeyPatch], None]
_ETHIOPIA: Coverage = world._coverage
_KOREA_COVERAGE: Coverage = world._korea_coverage

_QUESTIONS = [
    pytest.param(_ETHIOPIA, _oda(world._TO_ETHIOPIA), None, id="no-donor-named"),
    pytest.param(
        _ETHIOPIA, _oda(world._TO_ETHIOPIA, _NAMED_SIDE), None, id="official-donors-named"
    ),
    pytest.param(_ETHIOPIA, _AGGREGATE, None, id="aggregate"),
    pytest.param(_ETHIOPIA, _oda(_UNDIRECTED_ETHIOPIA), None, id="undirected-by-coverage"),
    pytest.param(
        _ETHIOPIA,
        _oda(_UNDIRECTED_ETHIOPIA, world._FROM_FRANCE),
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
        _oda(world._TO_ETHIOPIA, _ALL_DONORS),
        world._CRS_ONLY,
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


def test_a_click_keeps_every_other_parts_departures(monkeypatch: pytest.MonkeyPatch):
    """ "ODA to Ethiopia" and "ODA from France to Ethiopia", Ethiopia named without a
    direction in the second, in 2021. A click on any row of either part leaves the other
    part's departures as they were: the donors read whole with no donor named, and
    Ethiopia read as the recipient because the part names the provider."""
    world._coverage(monkeypatch)
    first = _ask(_oda(world._TO_ETHIOPIA), _oda(_UNDIRECTED_ETHIOPIA, world._FROM_FRANCE))
    assert [[d[0] for d in _departures(part)] for part in first] == [
        ["whole_total_read"],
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
    world._korea_coverage(monkeypatch)
    (first,) = _ask(_oda(_KOREA, time=year), members=_KOREA_MEMBERS)
    (fresh,) = _ask(_oda(_KOREA, time=year), members=world._DAC2A_PAIR)
    (row,) = (row for row in first.sources if row.key == world._DAC2A and row.request is not None)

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
                (world._DAC2A_MEMBER, "dac2a", donor, recipient, years)
                for donor in (world._OFFICIAL, world._PRIVATE, world._FRA)
                for recipient in (world._ETH, world._DEU)
            ),
            (world._DAC2A_MEMBER, "dac2a", world._FRA, world._ALL_RECIPIENTS, years),
            (world._CRS_MEMBER, "crs", world._FRA, world._ETH, years),
        ],
        role_names=dict.fromkeys((world._DAC2A_MEMBER, world._CRS_MEMBER), names),
        facet_metadata={
            "dac2a": FacetMetadata(provenance_id=world._DAC2A, unit="USD"),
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


def _in_2020(entry: ResubmitIdentityEntry) -> ResubmitIdentityEntry:
    window = IdentityWindowRange(start_year=2020, end_year=2020)
    return entry.model_copy(
        update={"identity": entry.identity.model_copy(update={"requested_window": window})}
    )


@pytest.mark.parametrize(
    ("edit", "stated"),
    [
        pytest.param(_in_2020, ["whole_total_read:inferred", "direction_inferred"], id="date"),
        pytest.param(
            lambda entry: _with_entities(entry, origin=[world._FRA]),
            ["direction_inferred"],
            id="donor-named",
        ),
        pytest.param(
            lambda entry: _with_entities(entry, destination=[world._DEU]),
            ["whole_total_read:inferred"],
            id="place-replaced",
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
    when the place is replaced, where the donors are still read whole with none named."""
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


def test_a_bare_identity_post_records_no_question(monkeypatch: pytest.MonkeyPatch):
    """A part the question answered records its question even where it states no
    departure; a part built from an identity posted with no `asked` records none."""
    world._coverage(monkeypatch)
    (first,) = _ask(_oda(world._TO_ETHIOPIA, world._FROM_FRANCE))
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
