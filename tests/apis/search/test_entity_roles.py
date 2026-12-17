"""All distinct mentions of one place retain their flow axes in the door map (#918), each
part reading the roles of its own places."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.models.doors.request import ParsedEntity, ParsedPart
from dfo_apis.search.models.doors.response import DefinitePart
from dfo_apis.search.reading.matches.quantity import QuantityOutput
from dfo_apis.search.reading.words.role_text import DoorRole, Party, contradicts
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.entry.dataset_entries import confirm_and_interpret as dataset_door_confirm
from search.engine.entry.parsed import (
    _entity_roles_for_part,
    _role_query_for_part,
    confirm_and_interpret,
    interpret_parts,
)
from search.engine.region.pipeline import resolve_variable
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, offline_resolve
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.apis.search.support._reading import entity, target
from tests.apis.search.test_role_bearing_pipeline_e2e import SV_DCID, declaring_arcs
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_CREDITOR_DEBTOR_ROLE_NAMES = RoleNames(donor="creditor", recipient="debtor")
_PARTY_AXES: dict[Party, RoleAxis] = {
    "source": "origin",
    "recipient": "destination",
    "creditor": "origin",
    "debtor": "destination",
}

_KEN = "country/KEN"
_CHN = "country/CHN"
_SELF_FLOW_QUERY = "aid from Kenya to Kenya"


def _read_roles(
    entities: list[ParsedEntity], *, query: str, variable: str = "debt"
) -> dict[str, list[DoorRole]]:
    """The roles of a part of `variable` posting `entities` that a reader read from
    `query`."""
    return _entity_roles_for_part(_read_part(entities, variable=variable), parser_query=query)


def _read_part(entities: list[ParsedEntity], *, variable: str = "debt") -> ParsedPart:
    return ParsedPart(variable_text=variable, entities=entities)


def _occurrences(roles: dict[str, list[DoorRole]]) -> dict[str, list[tuple[RoleAxis, str]]]:
    """Each name's occurrences as ``(axis, span)``; `stated` has its own tests."""
    return {name: [(role.axis, role.span) for role in rs] for name, rs in roles.items()}


class TestParsedDoorCarriesEveryOccurrence:
    def test_one_name_on_both_axes_carries_both_in_mention_order(self):
        roles = _entity_roles_for_part(
            ParsedPart(
                variable_text="aid",
                entities=[
                    ParsedEntity(text="Kenya", role_text="from"),
                    ParsedEntity(text="Kenya", role_text="to"),
                ],
            )
        )
        assert roles == {
            "Kenya": [
                DoorRole(axis="origin", span="Kenya"),
                DoorRole(axis="destination", span="Kenya"),
            ]
        }

    def test_an_exact_repeat_collapses_to_one_occurrence(self):
        roles = _entity_roles_for_part(
            ParsedPart(
                variable_text="aid",
                entities=[
                    ParsedEntity(text="Kenya", role_text="to"),
                    ParsedEntity(text="Kenya", role_text="to"),
                ],
            )
        )
        assert roles == {"Kenya": [DoorRole(axis="destination", span="Kenya")]}

    def test_an_unrecognised_or_absent_role_text_carries_no_occurrence(self):
        roles = _entity_roles_for_part(
            ParsedPart(
                variable_text="aid",
                entities=[
                    ParsedEntity(text="Kenya", role_text="sideways"),
                    ParsedEntity(text="Kenya"),
                    ParsedEntity(text="Kenya", role_text="from"),
                ],
            )
        )
        assert roles == {"Kenya": [DoorRole(axis="origin", span="Kenya")]}


class TestDatasetEntriesDoorCarriesEveryOccurrence:
    def test_the_resubmit_door_reads_the_same_channel(self):
        """The dataset door confirms and interprets its parts through the parsed door's
        `confirm_and_interpret`, which reads `interpret_parts`."""
        assert dataset_door_confirm is confirm_and_interpret
        part = ParsedPart(
            variable_text="aid",
            entities=[
                ParsedEntity(text="Kenya", role_text="from"),
                ParsedEntity(text="Kenya", role_text="recipient"),
            ],
        )
        interpretation = interpret_parts([part], pointer_prefixes=["/input/entries/0/part"])
        (roles,) = interpretation.entity_roles
        assert roles == {
            "Kenya": [
                DoorRole(axis="origin", span="Kenya"),
                DoorRole(axis="destination", span="Kenya", party="recipient"),
            ]
        }


class _FixedBindLLM:
    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, bindings=[]), None


def _run_self_flow_occurrences(
    entities: list[str],
    sdmx: FakeSdmxClient,
    role_query: str,
    coverage: CoverageSnapshot | None = None,
):
    """Runs a role-bearing query with both Kenya mentions in the raw-text door map."""
    graph = FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            SV_DCID: {
                "label": "Test flow",
                "arcs": declaring_arcs(observation_properties=["creditor", "debtor"]),
            },
        },
        detect={role_query: {"svs": [SV_DCID], "cosine_scores": [0.9]}},
        resolve={"Kenya": _KEN},
        obs={},
    )
    door_roles = _read_roles(
        [
            ParsedEntity(text="Kenya", role_text="origin"),
            ParsedEntity(text="Kenya", role_text="destination"),
        ],
        query=_SELF_FLOW_QUERY,
        variable="aid",
    )
    return asyncio.run(
        resolve_variable(
            "aid",
            entities=entities,
            date_request=None,
            detect_query=role_query,
            role_query=role_query,
            entity_roles=door_roles,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            sdmx=sdmx,
            base_timing={},
            coverage=coverage if coverage is not None else empty_coverage_snapshot(),
        )
    )


def test_one_name_on_both_axes_binds_the_dcid_on_both_axes(monkeypatch):
    """Kenya binds both roles and confirms from one self-flow coverage row."""
    _auto_coverage_index_1 = patch_coverage(
        monkeypatch,
        [(SV_DCID, "f1", _KEN, _KEN, [2018, 2019, 2020])],
        role_names={SV_DCID: _CREDITOR_DEBTOR_ROLE_NAMES},
    )
    sdmx = FakeSdmxClient(observations={})  # Coverage confirms this case before SDMX reads.
    result = _run_self_flow_occurrences(
        ["Kenya"],
        sdmx,
        "aid from Kenya to Kenya",
        coverage=FakeCoverageService(_auto_coverage_index_1).snapshot(),
    )
    assert result.status == "definite", result
    spec = result.specs[0]
    assert {(entity.ref, entity.role) for entity in spec.resolved.entities} == {
        (_KEN, "origin"),
        (_KEN, "destination"),
    }
    assert spec.definition.identity.entities == {"origin": [_KEN], "destination": [_KEN]}


@pytest.mark.parametrize(
    "query",
    [
        "Kenya's debt to China",
        "Kenya's debt owed to China",
        "Kenya gives to China in debt repayments",
    ],
)
def test_debt_party_words_bind_the_creditor_as_origin_and_the_debtor_as_destination(
    monkeypatch, query: str
):
    """A by-creditor series answers with the creditor China on origin, whatever word
    governs the "to" before it, read as the parsed door reads a reader's part: China on
    origin, Kenya on destination, and the part's own role query."""
    entities = [
        ParsedEntity(text="Kenya", role_text="destination"),
        ParsedEntity(text="China", role_text="origin"),
    ]
    door_roles = _read_roles(entities, query=query)
    role_query, _warnings = _role_query_for_part(_read_part(entities))
    _assert_binds_china_as_creditor(monkeypatch, role_query, door_roles)


@pytest.mark.parametrize("variable_text", ["external debt owed to", "external debt arrears to"])
def test_parsed_door_binds_a_declared_creditor_after_to(monkeypatch, variable_text: str):
    """A declared creditor after "to" in parsed variable text binds on origin, because the
    party word "creditor" exempts it from the preposition veto."""
    part = ParsedPart(
        variable_text=variable_text,
        entities=[
            ParsedEntity(text="China", role_text="creditor"),
            ParsedEntity(text="Kenya", role_text="debtor"),
        ],
    )
    role_query, warnings = _role_query_for_part(part)
    assert (role_query, warnings) == (f"{variable_text} China Kenya", [])
    door_roles = _entity_roles_for_part(part)
    assert door_roles == {
        "China": [DoorRole(axis="origin", span="China", party="creditor")],
        "Kenya": [DoorRole(axis="destination", span="Kenya", party="debtor")],
    }
    assert contradicts(role_query, span="China", axis="origin", party="creditor") is False
    _assert_binds_china_as_creditor(monkeypatch, role_query, door_roles)


_FINANCING_ROLE_NAMES = RoleNames(donor="financingProvider", recipient="financingRecipient")
"""The role names the live IDS shapes declare, which name no party."""


def _debt_stock_arcs() -> dict:
    """A World Bank IDS debt stock: a `FinancialPosition` whose `financialPositionType` is
    `AmountOutstanding`, the `debt_stock` flow family
    (`dfo_data_tools.indexes.code_index.views.flow_family`), declaring the live IDS role
    names."""
    return {
        "populationType": {"nodes": [{"dcid": "FinancialPosition"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "observationProperties": {
            "nodes": [{"dcid": p} for p in ("financingProvider", "financingRecipient")]
        },
        "constraintProperties": {"nodes": [{"dcid": "financialPositionType"}]},
        "financialPositionType": {"nodes": [{"dcid": "AmountOutstanding"}]},
    }


@pytest.mark.parametrize(
    "preceding",
    [pytest.param(("to",), id="parser-read-occurrence"), pytest.param(None, id="role-query")],
)
def test_a_partyless_origin_after_to_binds_as_a_debts_creditor(
    monkeypatch, preceding: tuple[str, ...] | None
):
    """ "debt owed to China by Kenya", the parser posting China as the origin and Kenya as
    the destination with no party, on a debt stock declaring the live IDS role names
    (`financingProvider`, `financingRecipient`), which name no party. The shape's flow
    family places a debt's creditor on the origin, whom "to" can name, so the veto
    (`role_text.axis_parties`) keeps the role."""
    door_roles = {
        "China": [DoorRole(axis="origin", span="China", preceding=preceding)],
        "Kenya": [
            DoorRole(
                axis="destination", span="Kenya", preceding=None if preceding is None else ("by",)
            )
        ],
    }
    _assert_binds_china_as_creditor(
        monkeypatch,
        "debt owed to China by Kenya",
        door_roles,
        role_names=_FINANCING_ROLE_NAMES,
        arcs=_debt_stock_arcs(),
    )


def _assert_binds_china_as_creditor(
    monkeypatch,
    role_query: str,
    door_roles: dict[str, list[DoorRole]],
    *,
    role_names: RoleNames = _CREDITOR_DEBTOR_ROLE_NAMES,
    arcs: dict | None = None,
) -> None:
    """Bind a by-creditor series, declaring `role_names` with `arcs`, and assert China on
    origin and Kenya on destination."""
    index = patch_coverage(
        monkeypatch,
        [(SV_DCID, "f1", _CHN, _KEN, [2018, 2019, 2020])],
        role_names={SV_DCID: role_names},
    )
    graph = FakeGraph(
        nodes={
            _KEN: {"label": "Kenya", "type": "Country"},
            _CHN: {"label": "China", "type": "Country"},
            SV_DCID: {
                "label": "Test debt",
                "arcs": arcs
                if arcs is not None
                else declaring_arcs(observation_properties=["creditor", "debtor"]),
            },
        },
        detect={"debt": {"svs": [SV_DCID], "cosine_scores": [0.9]}},
        resolve={"Kenya": _KEN, "China": _CHN},
        obs={},
    )
    result = asyncio.run(
        resolve_variable(
            "debt",
            entities=["Kenya", "China"],
            date_request=None,
            detect_query="debt",
            role_query=role_query,
            entity_roles=door_roles,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_FixedBindLLM(),
            sdmx=FakeSdmxClient(observations={}),
            base_timing={},
            coverage=FakeCoverageService(index).snapshot(),
        )
    )
    assert result.status == "definite", result
    spec = result.specs[0]
    assert {(entity.ref, entity.role) for entity in spec.resolved.entities} == {
        (_CHN, "origin"),
        (_KEN, "destination"),
    }
    assert spec.definition.identity.entities == {"origin": [_CHN], "destination": [_KEN]}


def test_a_country_before_the_measure_takes_the_end_the_other_place_leaves(monkeypatch):
    """ "China loans to Kenya": the reading gives China, named before "loans", no role,
    and Kenya the destination. A by-creditor series places China on the end Kenya leaves
    open."""
    entities = [ParsedEntity(text="China"), ParsedEntity(text="Kenya", role_text="destination")]
    door_roles = _read_roles(entities, query="China loans to Kenya")
    role_query, _warnings = _role_query_for_part(_read_part(entities))

    _assert_binds_china_as_creditor(monkeypatch, role_query, door_roles)


_ZMB = "country/ZMB"


class _ZambiaDebtToChinaLLM:
    """Reads "external debt" with Zambia on the `zambia_role` side and China as the origin,
    and elects the first shape with no bindings."""

    def __init__(self, zambia_role: str | None):
        self._reading = target(
            measures=["external debt"],
            entities=[entity("Zambia", zambia_role), entity("China", "origin")],
        )

    async def generate_structured(self, *, prompt, system, schema):
        if schema is Target:
            return Target.model_validate(self._reading), None
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, bindings=[]), None


@pytest.mark.parametrize("zambia_role", ["destination", None])
def test_a_raw_text_debt_to_a_creditor_binds_the_place_before_it_as_debtor(
    monkeypatch, zambia_role: str | None
):
    """ "Zambia external debt to China" answers a series holding both directions with the
    creditor China on origin and Zambia on destination, whether the reading names Zambia
    the destination or leaves it undirected."""
    patch_coverage(
        monkeypatch,
        [
            (SV_DCID, "f1", _CHN, _ZMB, [2018, 2019, 2020]),
            (SV_DCID, "f1", _ZMB, _CHN, [2018, 2019, 2020]),
        ],
        role_names={SV_DCID: _CREDITOR_DEBTOR_ROLE_NAMES},
    )
    graph = FakeGraph(
        nodes={
            _ZMB: {"label": "Zambia", "type": "Country"},
            _CHN: {"label": "China", "type": "Country"},
            SV_DCID: {
                "label": "Test debt",
                "arcs": declaring_arcs(observation_properties=["creditor", "debtor"]),
            },
        },
        detect={"external debt": {"svs": [SV_DCID], "cosine_scores": [0.9]}},
        resolve={"Zambia": _ZMB, "China": _CHN},
        obs={},
    )

    response = offline_resolve(
        make_request("Zambia external debt to China"),
        graph=graph,
        llm=_ZambiaDebtToChinaLLM(zambia_role),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )

    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    assert {(entity.ref, entity.role) for entity in part.spec.resolved.entities} == {
        (_CHN, "origin"),
        (_ZMB, "destination"),
    }
    assert part.spec.definition.identity.entities == {"origin": [_CHN], "destination": [_ZMB]}
