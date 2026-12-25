"""The word "headline" is read where the answer is the OECD's headline, and refuses elsewhere.

The world is `test_basis`'s: the United States' DAC1 lines, and its DAC2a and CRS aid to Kenya.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.models.doors.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
)
from dfo_apis.search.models.doors.response import DefinitePart, NoDataPart, Resolution
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_NO_GRANT_EQUIVALENTS = tuple(m for m in basis._DAC1_MEMBERS if m.startswith("Amount_"))
_LINES = (*basis._DAC1_MEMBERS, *basis._DAC1_BILATERAL)


@pytest.fixture(autouse=True)
def _coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    basis._cover(monkeypatch, basis._DAC1_MEMBERS)


def _answer(
    variable: str,
    time: str,
    *,
    recipient: bool = False,
    members: tuple[str, ...] = basis._ALL_MEMBERS,
) -> DefinitePart | NoDataPart:
    entities = [ParsedEntity(text="United States", role_text="from")]
    if recipient:
        entities.append(ParsedEntity(text="Kenya", role_text="to"))
    part = ParsedPart(variable_text=variable, entities=entities, time_text=time)
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(
                parts=[part], user_message=f"{variable} from the United States {time}"
            )
        ),
        graph=basis._graph(variable, members),
        llm=basis._PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (answered,) = response.parts
    assert isinstance(answered, DefinitePart | NoDataPart), answered
    return answered


def _unread(part: DefinitePart | NoDataPart) -> list[str]:
    assert isinstance(part, NoDataPart), part
    assert part.no_data.reason == "qualifier_not_bound"
    return [qualifier.text for qualifier in part.no_data.unbound_qualifiers]


@pytest.mark.parametrize("word", ["headline", "Headline"])
@pytest.mark.parametrize("time", ["2022", "2015", "2015-2020"])
def test_headline_oda_is_the_dataset_oda_is(word: str, time: str) -> None:
    """Grant equivalents from 2018, net flows before, and each on its years across 2018."""
    part, plain = _answer(f"{word} ODA", time), _answer("ODA", time)
    assert isinstance(part, DefinitePart), part
    assert isinstance(plain, DefinitePart), plain
    assert part.spec.spec_id == plain.spec.spec_id


@pytest.mark.parametrize("noun", ["figure", "number"])
def test_a_headline_figure_reads_as_the_headline(noun: str) -> None:
    assert isinstance(_answer(f"ODA headline {noun}", "2022"), DefinitePart)


@pytest.mark.parametrize(
    ("variable", "time"),
    [("headline net ODA", "2022"), ("headline ODA grant equivalent", "2015")],
    ids=["net-after-2018", "grant-equivalents-before"],
)
def test_the_headline_on_the_other_basis_of_its_year_refuses(variable: str, time: str) -> None:
    assert _unread(_answer(variable, time)) == ["headline"]


@pytest.mark.parametrize("variable", ["headline ODA", "headline aid"])
def test_a_recipients_receipts_are_no_headline(variable: str) -> None:
    assert _unread(_answer(variable, "2022", recipient=True)) == ["headline"]


def test_one_line_of_the_total_is_no_headline(monkeypatch: pytest.MonkeyPatch) -> None:
    basis._cover(monkeypatch, _LINES)
    part = _answer("headline bilateral ODA", "2022", members=_LINES)
    assert "headline" in " ".join(_unread(part))


def test_a_provider_with_no_grant_equivalents_has_no_headline_across_2018(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its net flows answer every year, and from 2018 they are not the headline."""
    basis._cover(monkeypatch, _NO_GRANT_EQUIVALENTS)
    assert isinstance(_answer("ODA", "2015-2020"), DefinitePart)
    assert _unread(_answer("headline ODA", "2015-2020")) == ["headline"]
