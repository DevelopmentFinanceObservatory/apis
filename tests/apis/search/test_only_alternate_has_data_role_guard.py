"""Which side a part's readings have each place on.

A question that states a side ("from Norway to Kenya") has it kept by every kind of reading,
since a role-bearing shape binds a directed place on its stated side alone
(`place_roles.assign_named_places`). A question that states none ("aid Kenya") can be read
either way, and a reading on the other side than the elected one answers or is offered."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from dfo_apis.search.families.series import equivalent_series
from dfo_apis.search.families.series.equivalent_series import EquivalentCluster
from dfo_apis.search.models.parts.warning_codes import DIRECTION_DISCARDED, ONLY_ALTERNATE_HAS_DATA
from dfo_apis.search.models.response import Resolution
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.v2.answer.projection import project
from dfo_apis.v2.edit_checks import unchecked
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from search.engine.conjoin import assemble_region
from search.engine.envelope import now_ms
from search.engine.region import alternate_guard, facets, phase_place_materialise
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.v2.answer.conftest import CONTEXT
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_ELECTED = "TESTFIXTURE/OnlyAlternateHasDataRoleGuard/Flow"
_FIRST = "TESTFIXTURE/OnlyAlternateHasDataRoleGuard/FlowFirst"
_UN = "undata/TESTFIXTURE/Flow"
_ROWS = [2018, 2019, 2020]
_NOR = "country/NOR"
_KEN = "country/KEN"
_NORWAY_TO_KENYA = "aid from Norway to Kenya"
_BOTH = ("creditor", "debtor")


class _ElectsTheFirst:
    """Elects the first shape on the menu and nominates the second."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, also_plausible=[1]), None


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    query: str = _NORWAY_TO_KENYA,
    entities: Sequence[str] = ("Norway", "Kenya"),
    nominee: str = _FIRST,
    declares: tuple[Sequence[str], Sequence[str]] = (_BOTH, _BOTH),
    measures: tuple[dict[str, str], dict[str, str]] = (
        {"measuredProperty": "amount"},
        {"measuredProperty": "amountAlt"},
    ),
    data: Mapping[str, tuple[str, str]] | None = None,
) -> RegionResult:
    """The answer to `query` where the bind elects `_ELECTED` and nominates `nominee`.

    `declares` is the role properties the two declare, and `measures` the arcs their
    five-tuples differ on. `data` is the (creditor, debtor) pair each StatVar has rows at:
    by default `nominee` has aid from Norway to Kenya, and `_ELECTED` has none."""
    roles = dict(zip((_ELECTED, nominee), declares, strict=True))
    arcs = dict(zip((_ELECTED, nominee), measures, strict=True))
    graph = FakeGraph(
        nodes={
            _NOR: {"label": "Norway", "type": "Country"},
            _KEN: {"label": "Kenya", "type": "Country"},
            **{
                sv: {
                    "label": f"Test flow {position}",
                    "arcs": {
                        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
                        "statType": {"nodes": [{"dcid": "measuredValue"}]},
                        "observationProperties": {"nodes": [{"dcid": p} for p in declared]},
                        **{name: {"nodes": [{"dcid": v}]} for name, v in arcs[sv].items()},
                    },
                }
                for position, (sv, declared) in enumerate(roles.items())
            },
        },
        detect={
            query: {
                "svs": list(roles),
                "cosine_scores": [0.9, 0.85],
            }
        },
        resolve={"Norway": _NOR, "Kenya": _KEN},
        obs={},
    )
    coverage = patch_coverage(
        monkeypatch,
        [(sv, "f1", *pair, _ROWS) for sv, pair in (data or {nominee: (_NOR, _KEN)}).items()],
        role_names={
            sv: RoleNames(
                donor="creditor" if "creditor" in roles[sv] else None,
                recipient="debtor" if "debtor" in roles[sv] else None,
            )
            for sv in roles
            if roles[sv]
        },
    )
    return asyncio.run(
        resolve_variable(
            "aid",
            identity_version="spec1",
            entities=list(entities),
            date_request=None,
            detect_query=query,
            role_query=query,
            entity_roles=door_roles_for_test_query(query, list(entities)),
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            binder=ReplyBinder(),
            llm=_ElectsTheFirst(),
            sdmx=FakeSdmxClient(observations={}),
            base_timing={},
            coverage=FakeCoverageService(coverage).snapshot(),
        )
    )


def _as_twins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register `_ELECTED` and `_FIRST` as two readings of one series."""
    twins = EquivalentCluster(
        members=frozenset({_ELECTED, _FIRST}), note="Test flows.", preferred=None, currency=None
    )
    monkeypatch.setattr(equivalent_series, "_CLUSTERS", (twins,))
    for module in (alternate_guard, facets, phase_place_materialise):
        monkeypatch.setattr(module, "CLUSTER_BY_MEMBER", dict.fromkeys(twins.members, twins))


def _bodies(result: RegionResult, query: str) -> tuple[Any, dict]:
    """The part `/api` answers with, and the part `/v2` answers with."""
    response = assemble_region(
        result,
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
        query=query,
    )
    assert isinstance(response, Resolution)
    (part,) = response.parts
    with unchecked():
        (projected,) = project(response, context=CONTEXT)["parts"]
    return part, projected


def _readings(result: RegionResult) -> list[Spec]:
    """Every reading the part answers with or offers."""
    alternate = [result.alternate_match] if result.alternate_match is not None else []
    return [*result.specs, *alternate]


def _sides(spec: Spec) -> list[tuple[str, str]]:
    return sorted((e.role, e.ref) for e in spec.resolved.entities)


def _stat_vars(spec: Spec) -> list[str]:
    return [m.ref.ref for m in spec.resolved.members]


_NOMINAL = {"measuredProperty": "amount", "measurementQualifier": "Nominal"}
_REAL = {"measuredProperty": "amount", "measurementQualifier": "Real"}
_PAIR = (_NOR, _KEN)


@pytest.mark.parametrize(
    ("changes", "twins", "status", "read"),
    [
        pytest.param({"data": {_ELECTED: _PAIR}}, False, "definite", [_ELECTED], id="elected"),
        pytest.param({}, False, "no_data", [_FIRST], id="nominated"),
        pytest.param({"nominee": _UN}, False, "no_data", [_UN], id="un-nominated"),
        pytest.param({"measures": (_NOMINAL, _REAL)}, False, "definite", [_FIRST], id="stand-in"),
        pytest.param({}, True, "definite", [_FIRST], id="twin"),
        pytest.param(
            {"data": {_ELECTED: _PAIR, _FIRST: _PAIR}},
            False,
            "candidates",
            [_ELECTED, _FIRST],
            id="candidates",
        ),
    ],
)
def test_every_reading_keeps_the_sides_the_question_states(
    monkeypatch: pytest.MonkeyPatch, changes: dict[str, Any], twins: bool, status: str, read: list
) -> None:
    """Coverage has the pair in the direction asked. Each kind of reading binds Norway as the
    provider and Kenya as the recipient (`place_roles.assign_named_places`)."""
    if twins:
        _as_twins(monkeypatch)
    result = _run(monkeypatch, **changes)
    assert result.status == status
    assert [sv for spec in _readings(result) for sv in _stat_vars(spec)] == read
    assert {tuple(_sides(spec)) for spec in _readings(result)} == {
        (("destination", _KEN), ("origin", _NOR))
    }


def test_a_reading_with_data_the_other_way_round_is_not_offered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The nominee has aid from Kenya to Norway alone, which the question does not ask for."""
    result = _run(monkeypatch, data={_FIRST: (_KEN, _NOR)})
    assert (result.status, _readings(result)) == ("no_data", [])


def _aid_kenya(monkeypatch: pytest.MonkeyPatch) -> RegionResult:
    """ "aid Kenya" states no side. The elected shape reads Kenya as the provider and has no
    data. The other shape reads it as the recipient and has data."""
    return _run(
        monkeypatch,
        query="aid Kenya",
        entities=("Kenya",),
        declares=(("creditor",), ("debtor",)),
        data={_FIRST: (ABSENT_ENTITY, _KEN)},
    )


def test_a_twin_on_the_other_side_answers_a_question_that_states_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _as_twins(monkeypatch)
    result = _aid_kenya(monkeypatch)
    assert result.status == "definite"
    (spec,) = result.specs
    assert (_stat_vars(spec), _sides(spec)) == ([_FIRST], [("destination", _KEN)])


def test_a_nominee_on_the_other_side_is_offered_on_a_question_that_states_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _aid_kenya(monkeypatch)
    assert result.alternate_match is not None
    assert _sides(result.alternate_match) == [("destination", _KEN)]
    part, projected = _bodies(result, "aid Kenya")
    assert part.no_data.gate == ONLY_ALTERNATE_HAS_DATA
    assert part.no_data.alternate_match.spec_id == result.alternate_match.spec_id
    assert "to Kenya" in part.rendered_sentence
    (alternate,) = [a for a in projected["alternatives"] if a["relation"] == "alternate"]
    assert projected["refusal"]["next"] == [{"method": "GET", "href": alternate["dataset"]["href"]}]


@pytest.mark.parametrize("offered", [True, False], ids=["offered", "nothing-offered"])
def test_a_part_offering_the_stated_side_does_not_say_the_measure_lacks_it(
    monkeypatch: pytest.MonkeyPatch, offered: bool
) -> None:
    """The elected shape has no recipient, so it reads Kenya as its subject, and the nominee
    reads it as the recipient the question states. "This measure has no recipients" is false
    of the reading the part offers, so neither a departure nor a warning says it. Where the
    nominee has no data the part offers nothing, and both say it of the elected shape."""
    query = "aid to Kenya"
    rows = {_FIRST: (_NOR, _KEN) if offered else (_KEN, _NOR)}
    result = _run(monkeypatch, query=query, entities=("Kenya",), declares=((), _BOTH), data=rows)
    part, projected = _bodies(result, query)
    alternate = part.no_data.alternate_match
    assert [_sides(s) for s in _readings(result)] == ([[("destination", _KEN)]] if offered else [])
    assert (alternate is not None) is offered
    stated = {
        "departure": {d.code for d in part.departures},
        "api": {w.code for w in part.warnings},
        "v2": {w["code"] for w in projected["warnings"]},
    }
    assert {name for name, codes in stated.items() if DIRECTION_DISCARDED in codes} == (
        set() if offered else set(stated)
    )
