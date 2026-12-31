"""The departures an answer states from what its question gave it.

The parts are answered over `test_whole_total_bind_e2e`'s DAC2a, CRS and DAC1 ODA through
the parsed door: Ethiopia's receipts from France, the official and the private donors'
totals, France's to every recipient, and Korea's ODA as a donor and, until 1999, as a
recipient.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from dfo_apis.search.models.request import ParsedInput, ResolveRequest
from dfo_apis.search.models.response import DefinitePart, Part
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from tests.apis.search import test_whole_total_bind_e2e as world
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve
from tests.data_tools.indexes.code_index.aid_identity import CRS_PROVENANCE

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_KOREA_MEMBERS = (*world.DAC2A_PAIR, *world.DAC1_ODA)


def _departures(part: Part) -> list[tuple[str, str | None]]:
    """The code and the question's words of each departure `part` states."""
    return [(d.code, d.asked) for d in getattr(part, "departures", ())]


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
    pytest.param(
        _ETHIOPIA,
        _oda(world.TO_ETHIOPIA),
        None,
        [("whole_total_read", None), ("official_donors_read", None)],
        id="no-donor-named",
    ),
    pytest.param(
        _ETHIOPIA,
        _oda(world.TO_ETHIOPIA, _NAMED_SIDE),
        None,
        [("whole_total_read", "official donors"), ("official_donors_read", None)],
        id="official-donors-named",
    ),
    pytest.param(
        _ETHIOPIA,
        _AGGREGATE,
        None,
        [
            ("operation_not_applied", "total aid from all donors"),
            ("whole_total_read", None),
            ("official_donors_read", None),
        ],
        id="aggregate",
    ),
    pytest.param(
        _ETHIOPIA,
        _oda(_UNDIRECTED_ETHIOPIA),
        None,
        [
            ("whole_total_read", None),
            ("official_donors_read", None),
            ("direction_inferred", "Ethiopia"),
        ],
        id="undirected-by-coverage",
    ),
    pytest.param(
        _ETHIOPIA,
        _oda(_UNDIRECTED_ETHIOPIA, world.FROM_FRANCE),
        None,
        [("direction_inferred", "Ethiopia")],
        id="undirected-by-complement",
    ),
    pytest.param(
        _KOREA_COVERAGE,
        _oda(_KOREA, time="1995"),
        _KOREA_MEMBERS,
        [("direction_inferred", "Korea")],
        id="undirected-by-declaration",
    ),
    pytest.param(
        _KOREA_COVERAGE,
        _oda(_KOREA, time="2005"),
        _KOREA_MEMBERS,
        [("direction_inferred", "Korea")],
        id="undirected-korea-2005",
    ),
    pytest.param(
        _ETHIOPIA,
        _oda(world.TO_ETHIOPIA, _ALL_DONORS),
        world.CRS_ONLY,
        [("whole_total_unpublished", "all donors")],
        id="all-donors-unpublished",
    ),
]


@pytest.mark.parametrize(("coverage", "question", "members", "departures"), _QUESTIONS)
def test_an_answer_states_its_departures_from_the_question(
    coverage: Coverage,
    question: dict[str, Any],
    members: tuple[str, ...] | None,
    departures: list[tuple[str, str | None]],
    monkeypatch: pytest.MonkeyPatch,
):
    """The donors read whole where the question named none, a place it named without a
    direction, under each rule, and a whole population the dataset publishes no total of."""
    coverage(monkeypatch)

    (part,) = _ask(question, members=members)

    assert _departures(part) == departures


def test_each_part_states_its_own_departures(monkeypatch: pytest.MonkeyPatch):
    """ "ODA to Ethiopia" and "ODA from France to Ethiopia", Ethiopia named without a
    direction in the second, in 2021: the donors read whole with no donor named, which on
    ODA are the official donors, and Ethiopia read as the recipient because the part names
    the provider."""
    world.coverage(monkeypatch)
    parts = _ask(_oda(world.TO_ETHIOPIA), _oda(_UNDIRECTED_ETHIOPIA, world.FROM_FRANCE))

    assert [[code for code, _ in _departures(part)] for part in parts] == [
        ["whole_total_read", "official_donors_read"],
        ["direction_inferred"],
    ]


@pytest.mark.parametrize(
    ("year", "provider"),
    [
        pytest.param("1995", "OECD DAC2a", id="declaration"),
        pytest.param("2005", None, id="coverage"),
    ],
)
def test_a_part_cites_the_dataset_it_reads_for_the_direction_it_infers(
    year: str, provider: str | None, monkeypatch: pytest.MonkeyPatch
):
    """ "ODA in Korea" answered from DAC2a alone reads Korea as a provider: in 1995 because
    DAC2a lists Korea among its providers, which its departure cites, and in 2005 because
    only the provider side holds data."""
    world.korea_coverage(monkeypatch)

    (part,) = _ask(_oda(_KOREA, time=year), members=world.DAC2A_PAIR)

    assert isinstance(part, DefinitePart), part
    (departure,) = part.departures
    assert departure.code == "direction_inferred"
    assert provider is None or provider in departure.text


def _ethiopia_and_germany(monkeypatch: pytest.MonkeyPatch) -> None:
    """The world's coverage of Ethiopia's receipts, with DAC2a's series to Germany from
    France and the official donors' total."""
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
def test_a_folded_part_warns_that_it_folded(
    parts: tuple[dict[str, Any], ...], monkeypatch: pytest.MonkeyPatch
):
    """Two parts naming Ethiopia and Germany without a direction merge into one answer,
    and the second folds into it, stating no direction of its own."""
    _ethiopia_and_germany(monkeypatch)

    first, folded = _ask(*parts)

    assert isinstance(first, DefinitePart) and isinstance(folded, DefinitePart)
    assert first.spec.spec_id == folded.spec.spec_id
    assert [warning.code for warning in folded.warnings] == ["binding_folded"]
    assert "direction_inferred" in [code for code, _ in _departures(first)]
    assert "direction_inferred" not in [code for code, _ in _departures(folded)]
