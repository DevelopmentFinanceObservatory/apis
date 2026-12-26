"""The word "headline" is read where the answer is the OECD's headline, and refuses elsewhere.

The world is `test_basis`'s: the United States' DAC1 lines, and its DAC2a and CRS aid to Kenya.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from dfo_apis.search.models.request import (
    Operation,
    OperationAxis,
    OperationVerb,
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ResolveRequest,
)
from dfo_apis.search.models.response import DefinitePart, NoDataPart, Resolution
from dfo_apis.search.scope.axes import headline
from dfo_apis.search.scope.axes.basis import HEADLINE_OPTION, held_option
from dfo_apis.search.scope.axes.headline import headline_providers, is_headline
from dfo_apis.search.scope.edits import ScopeTableError
from search.engine.region import candidate_admission
from search.engine.region.candidate_admission import _AlternatesAdmission
from search.engine.region.headline_word import unread_headline
from search.engine.region.state import ResolveState
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.scope import test_provider as providers
from tests.apis.search.support._binders import elected_reply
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


class _UnplacingLLM(basis._PickingLLM):
    """Lists `phrase` among the words its pick leaves unplaced."""

    def __init__(self, phrase: str) -> None:
        super().__init__()
        self.phrase = phrase

    async def generate_structured(self, *, prompt, system, schema):
        reply, usage = await super().generate_structured(
            prompt=prompt, system=system, schema=schema
        )
        if isinstance(reply, type(elected_reply(0))):
            reply = reply.model_copy(update={"unplaced": [self.phrase]})
        return reply, usage


def _answer(
    variable: str,
    time: str | None,
    *,
    provider: str | None = "United States",
    recipient: bool = False,
    members: tuple[str, ...] = basis._ALL_MEMBERS,
    llm: basis._PickingLLM | None = None,
) -> DefinitePart | NoDataPart:
    entities = [] if provider is None else [ParsedEntity(text=provider, role_text="from")]
    if recipient:
        entities.append(ParsedEntity(text="Kenya", role_text="to"))
    part = ParsedPart(variable_text=variable, entities=entities, time_text=time)
    response = offline_resolve(
        ResolveRequest(
            input=ParsedInput(parts=[part], user_message=f"{variable} from {provider} {time}")
        ),
        graph=basis._graph(variable, members),
        llm=basis._PickingLLM() if llm is None else llm,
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
@pytest.mark.parametrize("time", ["2022", "2015", "2015-2020", "latest", None])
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


@pytest.mark.parametrize("unstated", [False, True], ids=["unrated", "rated-unstated"])
def test_an_answer_left_alone_among_readings_is_judged_by_the_rule(
    monkeypatch: pytest.MonkeyPatch, unstated: bool
) -> None:
    """Another reading, read without data, sends the part through the candidates path, whose
    one survivor is the net series over years on both sides of 2018."""
    admit = candidate_admission.admit_alternates

    async def admit_beside_one_without_data(state: ResolveState) -> _AlternatesAdmission:
        return dataclasses.replace(await admit(state), rejected=[1])

    monkeypatch.setattr(candidate_admission, "admit_alternates", admit_beside_one_without_data)
    llm = basis._PickingLLM(unstated=unstated)
    assert isinstance(_answer("headline ODA", "2015-2020", llm=llm), DefinitePart)
    basis._cover(monkeypatch, _NO_GRANT_EQUIVALENTS)
    assert isinstance(_answer("ODA", "2015-2020", llm=llm), DefinitePart)
    assert _unread(_answer("headline ODA", "2015-2020", llm=llm)) == ["headline"]


@pytest.mark.parametrize("variable", ["headline ODA", "ODA"])
@pytest.mark.parametrize(
    ("time", "option"),
    [
        ("2015", "measure_basis:net"),
        ("2015-2020", HEADLINE_OPTION),
        ("2022", "measure_basis:grant_equivalent"),
    ],
)
def test_with_no_provider_named_the_dac_total_is_the_headline(
    monkeypatch: pytest.MonkeyPatch, variable: str, time: str, option: str
) -> None:
    basis._cover(monkeypatch, basis._DAC1_MEMBERS, donors=(basis._USA, providers._DAC_COUNTRIES))
    part = _answer(variable, time, provider=None)
    assert isinstance(part, DefinitePart), part
    identity = part.spec.definition.identity
    assert identity.entities["origin"] == [providers._DAC_COUNTRIES]
    assert held_option(identity) == option


_POOL = (("United States", basis._USA), ("multilaterals", providers._DAC_MULTILATERALS))


def _ask(part: ParsedPart) -> DefinitePart | NoDataPart:
    graph = basis._graph(part.variable_text, basis._DAC1_MEMBERS)
    for dcid, name in (
        (providers._DAC_MULTILATERALS, "multilaterals"),
        (providers._DAC_COUNTRIES, "DAC countries"),
    ):
        graph._nodes[dcid] = {"label": name, "type": "Organization"}
    response = offline_resolve(
        ResolveRequest(input=ParsedInput(parts=[part], user_message=part.variable_text)),
        graph=graph,
        llm=basis._PickingLLM(),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    assert isinstance(response, Resolution), response
    (answered,) = response.parts
    assert isinstance(answered, DefinitePart | NoDataPart), answered
    return answered


@pytest.mark.parametrize(
    ("variable", "parties", "verb", "offered", "label"),
    [
        pytest.param("headline ODA", _POOL, None, [basis._USA], "United States", id="donor"),
        pytest.param("headline ODA", _POOL, "growth", [basis._USA], "United States", id="growth"),
        pytest.param("headline ODA", _POOL, "rank", None, None, id="one-donor-ranked"),
        pytest.param(
            "headline ODA",
            _POOL[1:],
            None,
            [providers._DAC_COUNTRIES],
            "DAC countries, a different figure",
            id="alone",
        ),
        pytest.param("headline ODA", _POOL[1:], "rank", None, None, id="alone-ranked"),
        pytest.param("headline net ODA", _POOL, None, None, None, id="another-basis"),
    ],
)
@pytest.mark.parametrize("pinned", [False, True], ids=["by-name", "by-dcid"])
def test_a_multilateral_is_offered_the_providers_with_a_headline(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    parties: tuple[tuple[str, str], ...],
    verb: OperationVerb | None,
    offered: list[str] | None,
    label: str | None,
    pinned: bool,
) -> None:
    """The offer is a request that answers with the headline of the donors named beside the
    multilaterals, or of the DAC countries' total where none is, and keeps the operation."""
    donors = (basis._USA, providers._DAC_MULTILATERALS, providers._DAC_COUNTRIES)
    basis._cover(monkeypatch, basis._DAC1_MEMBERS, donors=donors)
    entities = [
        ParsedEntity(text=name, dcid=dcid if pinned else None, role_text="from")
        for name, dcid in parties
    ]
    operations = [] if verb is None else [Operation(verb=verb, phrase=variable)]
    refused = _ask(
        ParsedPart(
            variable_text=variable, entities=entities, time_text="2022", operations=operations
        )
    )
    assert _unread(refused) == ["headline"]
    assert isinstance(refused, NoDataPart)
    # "headline net ODA" is another figure for every party, so its refusal names none.
    assert ("none for multilaterals" in refused.rendered_sentence) == ("net" not in variable)
    assert "United States" not in refused.rendered_sentence
    options = refused.no_data.options or []
    assert [option.label for option in options] == ([] if label is None else [label])
    for option in options:
        (part,) = option.data_query.parts
        assert [operation.verb for operation in part.operations] == ([] if verb is None else [verb])
        answered = _ask(part)
        assert isinstance(answered, DefinitePart), answered
        assert answered.spec.definition.identity.entities["origin"] == offered


@pytest.mark.parametrize(
    ("operation", "answers"),
    [
        (None, True),
        (("growth", None), True),
        (("aggregate", "year"), True),
        (("aggregate", None), False),
        (("share_of", None), False),
        (("rank", "origin"), False),
    ],
    ids=["plain", "growth", "over-years", "total", "share", "one-donor-ranked"],
)
def test_a_multilateral_without_data_leaves_the_headline_of_the_donors(
    monkeypatch: pytest.MonkeyPatch,
    operation: tuple[OperationVerb, OperationAxis | None] | None,
    answers: bool,
) -> None:
    """The answer notes the party it holds no values for. A share, a total or a ranking that
    the missing party would change refuses and offers the donors."""
    basis._cover(monkeypatch, basis._DAC1_MEMBERS, donors=(basis._USA,))
    asked = (
        []
        if operation is None
        else [Operation(verb=operation[0], over=operation[1], phrase="headline ODA")]
    )
    part = _ask(
        ParsedPart(
            variable_text="headline ODA",
            entities=[ParsedEntity(text=name, dcid=dcid, role_text="from") for name, dcid in _POOL],
            time_text="2022",
            operations=asked,
        )
    )
    if answers:
        assert isinstance(part, DefinitePart), part
        assert "entity_unavailable" in [departure.code for departure in part.departures]
    else:
        assert _unread(part) == ["headline"]


def test_a_multilateral_without_data_named_alone_still_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    basis._cover(monkeypatch, basis._DAC1_MEMBERS, donors=(basis._USA,))
    (name, dcid) = _POOL[1]
    entity = ParsedEntity(text=name, dcid=dcid, role_text="from")
    part = _ask(ParsedPart(variable_text="headline ODA", entities=[entity], time_text="2022"))
    assert isinstance(part, NoDataPart), part


@pytest.mark.parametrize(
    ("variable", "covered", "dropped"),
    [
        pytest.param("ODA", (basis._USA,), [], id="a-party-without-data"),
        pytest.param("net ODA", (basis._USA,), ["headline"], id="another-basis"),
        pytest.param(
            "ODA",
            (basis._USA, providers._DAC_MULTILATERALS),
            ["headline"],
            id="a-party-without-a-headline",
        ),
    ],
)
def test_the_word_beside_the_measure_is_dropped_only_where_the_figures_are_another(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    covered: tuple[str, ...],
    dropped: list[str],
) -> None:
    """The reader posts "headline" as a phrase of its own. A party with no data keeps its own
    departure whichever figure answers."""
    basis._cover(monkeypatch, basis._DAC1_MEMBERS, donors=covered)
    entities = [ParsedEntity(text=name, dcid=dcid, role_text="from") for name, dcid in _POOL]
    part = _ask(
        ParsedPart(
            variable_text=variable, entities=entities, time_text="2022", qualifiers=["headline"]
        )
    )
    assert isinstance(part, DefinitePart), part
    codes = [departure.code for departure in part.departures]
    assert codes.count("measure_not_applied") == len(dropped)
    assert ("entity_unavailable" in codes) == (len(covered) == 1)
    assert [w.code for w in part.warnings].count("query_qualifier_dropped") == len(dropped)


def test_a_measure_that_is_no_aid_keeps_the_binders_rating() -> None:
    state = SimpleNamespace(variable="headline inflation")
    shape = SimpleNamespace(pop_type_dcid="ConsumerGoodsAndServices", meas_prop_dcid="value")
    assert unread_headline(state, shape, None, None) == ()


@pytest.mark.parametrize("phrase", ["headline", "headline figure"])
def test_a_word_the_binder_leaves_unplaced_is_read_by_the_rule(phrase: str) -> None:
    variable = f"{phrase} ODA"
    assert isinstance(_answer(variable, "2022", llm=_UnplacingLLM(phrase)), DefinitePart)
    refused = _answer(variable, "2022", recipient=True, llm=_UnplacingLLM(phrase))
    assert _unread(refused) == ["headline"]


_YEARS_ACROSS = (2015, 2020)
_NET_ALONE, _OUTSIDE = "country/FRA", "country/TUR"


@pytest.mark.parametrize(
    ("origin", "expected"),
    [
        pytest.param((providers._USA,), True, id="country"),
        pytest.param((providers._EU_INSTITUTIONS,), True, id="eu-institutions"),
        pytest.param((providers._GROUP_OF_SEVEN,), True, id="g7"),
        pytest.param((providers._DAC_COUNTRIES,), True, id="dac-countries"),
        pytest.param((providers._USA, providers._DEU), True, id="countries"),
        pytest.param((providers._DAC_MULTILATERALS,), False, id="multilaterals"),
        pytest.param(
            (providers._USA, providers._DAC_MULTILATERALS), False, id="pool-with-multilaterals"
        ),
    ],
)
@pytest.mark.parametrize(
    ("window", "per_year"),
    [((2019, 2019), False), (None, False), (_YEARS_ACROSS, True)],
    ids=["from-2018", "latest", "across"],
)
def test_the_headline_is_a_donors(
    origin: Sequence[str], expected: bool, window: tuple[int, int] | None, per_year: bool
) -> None:
    identity = providers._dac1_identity(
        providers._DAC1_TOTAL_ODA, origin, window=window, headline=per_year
    )
    facts = providers._dac1_facts(providers._DAC1_TOTAL_ODA)
    assert is_headline(identity, facts=facts, totals_left_out=False) is expected


@pytest.mark.parametrize(
    ("origin", "expected"),
    [
        pytest.param(
            (providers._USA, providers._DEU, providers._DAC_MULTILATERALS),
            (providers._USA, providers._DEU),
            id="donors-named",
        ),
        pytest.param(
            (_NET_ALONE, providers._USA, providers._DAC_MULTILATERALS),
            (providers._USA,),
            id="one-donor-has-none",
        ),
        pytest.param(
            (_NET_ALONE, providers._DAC_MULTILATERALS), (providers._DAC_COUNTRIES,), id="none-has"
        ),
        pytest.param(
            (_OUTSIDE, providers._DAC_MULTILATERALS), (), id="none-has-and-outside-the-total"
        ),
        pytest.param((providers._DAC_MULTILATERALS,), (providers._DAC_COUNTRIES,), id="no-donor"),
        pytest.param((providers._USA, providers._DEU), (), id="donors-alone"),
        pytest.param((), (), id="none-named"),
    ],
)
def test_the_providers_with_a_headline_stand_in_for_a_multilateral(
    origin: Sequence[str], expected: tuple[str, ...]
) -> None:
    """France, a DAC member, and Turkey, which is none, publish net flows alone in 2019."""
    (net,) = (
        m for m in providers._members_on(providers._DAC1_TOTAL_ODA, "Amount_") if "_Net_" in m
    )
    facts = providers._dac1_facts(
        providers._DAC1_TOTAL_ODA, extra=[(net, _NET_ALONE, [2019]), (net, _OUTSIDE, [2019])]
    )
    identity = providers._dac1_identity(providers._DAC1_TOTAL_ODA, origin, window=(2019, 2019))
    assert headline_providers(identity, facts=facts, totals_left_out=False) == expected


@pytest.mark.parametrize(
    ("left_out", "expected"),
    [
        pytest.param(True, True, id="each-donor"),
        pytest.param(False, False, id="with-the-multilaterals-total"),
    ],
)
def test_a_list_of_every_provider_is_the_headline_without_the_multilaterals(
    left_out: bool, expected: bool
) -> None:
    identity = providers._dac1_identity(providers._DAC1_TOTAL_ODA, ())
    facts = providers._dac1_facts(providers._DAC1_TOTAL_ODA)
    assert is_headline(identity, facts=facts, totals_left_out=left_out) is expected


@pytest.mark.parametrize("window", [(2019, 2019), _YEARS_ACROSS], ids=["from-2018", "across"])
def test_a_pool_with_a_member_off_the_basis_is_no_headline(window: tuple[int, int]) -> None:
    """France publishes net flows alone in 2019, so the pool's sum leaves its headline out."""
    france = "country/FRA"
    (net,) = (
        m for m in providers._members_on(providers._DAC1_TOTAL_ODA, "Amount_") if "_Net_" in m
    )
    identity = providers._dac1_identity(
        providers._DAC1_TOTAL_ODA,
        (providers._USA, france),
        window=window,
        headline=window == _YEARS_ACROSS,
    )
    before = providers._dac1_facts(providers._DAC1_TOTAL_ODA, extra=[(net, france, [2016])])
    after = providers._dac1_facts(providers._DAC1_TOTAL_ODA, extra=[(net, france, [2016, 2019])])
    assert is_headline(identity, facts=before, totals_left_out=False)
    assert not is_headline(identity, facts=after, totals_left_out=False)


@pytest.mark.parametrize(
    ("gap", "expected"),
    [
        pytest.param(2019, True, id="gap-before-the-latest-year"),
        pytest.param(2024, False, id="gap-in-the-latest-year"),
    ],
)
@pytest.mark.parametrize("named", [True, False], ids=["pool", "every-provider"])
def test_the_latest_headline_is_judged_on_the_year_it_serves(
    gap: int, expected: bool, named: bool
) -> None:
    """France publishes net flows alone in `gap`, and both bases in 2023. The answer serves
    2024, the latest year of the grant equivalents."""
    france = "country/FRA"
    net, grant_equivalent = (
        next(m for m in providers._members_on(providers._DAC1_TOTAL_ODA, start) if part in m)
        for start, part in (("Amount_", "_Net_"), ("GrantEquivalent_", ""))
    )
    facts = providers._dac1_facts(
        providers._DAC1_TOTAL_ODA,
        extra=[(net, france, [gap, 2023]), (grant_equivalent, france, [2023])],
    )
    identity = providers._dac1_identity(
        providers._DAC1_TOTAL_ODA, (providers._USA, france) if named else (), window=None
    )
    assert is_headline(identity, facts=facts, totals_left_out=True) is expected


@pytest.mark.parametrize("origin", [(providers._USA,), ()], ids=["named", "every-provider"])
def test_an_answer_whose_bases_cannot_be_read_is_no_headline(
    monkeypatch: pytest.MonkeyPatch, origin: tuple[str, ...]
) -> None:
    def unread(*_args: object, identity_version: object) -> None:
        raise ScopeTableError("no such series")

    monkeypatch.setattr(headline, "apply_binding", unread)
    identity = providers._dac1_identity(providers._DAC1_TOTAL_ODA, origin)
    facts = providers._dac1_facts(providers._DAC1_TOTAL_ODA)
    assert not is_headline(identity, facts=facts, totals_left_out=True)


@pytest.mark.parametrize("recipient", [False, True], ids=["read", "unread"])
def test_in_log_mode_an_unread_headline_is_logged_and_refuses_nothing(
    search_settings, caplog: pytest.LogCaptureFixture, recipient: bool
) -> None:
    search_settings(qualifier_coverage="log")
    with caplog.at_level("INFO"):
        part = _answer("headline ODA", "2022", recipient=recipient)
    assert isinstance(part, DefinitePart), part
    logged = [
        json.loads(record.getMessage().split("would_refuse ", 1)[1])["phrase"]
        for record in caplog.records
        if "qualifier_coverage would_refuse" in record.getMessage()
    ]
    assert logged == (["headline"] if recipient else [])
