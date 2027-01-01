"""First answers across place scopes, pinned against a stored snapshot, plus each scenario's serial
request depth on a virtual clock.

A scenario may differ from its baseline depth only by the steps the tables below list, so a read
added in series fails until a table names the step.

`SEARCH_RECORD_SCENARIOS=1` records snapshots. `SEARCH_RECORD_BASELINE_DEPTH=1`, on a checkout of
the baseline engine, records baseline depths. Recording refuses to run under xdist, so one process
writes the file.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import inspect
import json
import logging
import os
import threading
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from concurrent import futures
from concurrent.futures import Executor, Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from dfo_apis.search.families.values import bound_values
from dfo_apis.search.models.parts.assumption import Assumption
from dfo_apis.search.models.response import Resolution
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.parts.assumptions import assumptions_for
from dfo_apis.search.retrieval.clients import materialise_bridge
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from dfo_data_tools.materialise.reads import default_presence
from search.engine.conjoin import assemble_region
from search.engine.envelope import now_ms
from search.engine.region import (
    candidate_grounding,
    definition_request,
    phase_answer,
    phase_place_materialise,
    refs,
)
from search.engine.region.observations import fetch as observation_fetch
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult
from search.engine.region.state import EngineOptions
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._facet_option_builds import wrap_facet_option_builds
from tests.apis.search.support._fake_coverage import (
    FIXTURE_PROVENANCE,
    FakeCoverageService,
    build_coverage_index,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.search.support._request_log import UNRECORDED_METHODS, RequestLog, plain
from tests.apis.search.support._virtual_clock import VirtualRequests
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, listing
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_listed_catalogue",
    "_no_wall_clock_budgets",
    "_regions",
)


class _WithheldGraph(FakeGraph):
    def withheld_provenances(
        self, variables: Sequence[str], entities: Sequence[str], *, deadline: float | None = None
    ) -> tuple[str, ...]:
        return (SOURCE,)


_RECORD_ENV = "SEARCH_RECORD_SCENARIOS"
_RECORD_BASELINE_ENV = "SEARCH_RECORD_BASELINE_DEPTH"
SNAPSHOT = Path(__file__).parents[2] / "fixtures" / "first_answer_place_scenarios.json"
_RECORDED_CLASSES: tuple[type, ...] = (
    FakeGraph,
    _WithheldGraph,
    FakeSdmxClient,
    FakeMintGraphReader,
)
POOL_MODULES = (observation_fetch, materialise_bridge, candidate_grounding, definition_request)
EXECUTORS = (
    (phase_place_materialise, "_ALTERNATES_POOL"),
    (phase_place_materialise, "_WALK_POOL"),
    (refs, "_LABEL_POOL"),
)
# The doubles' methods that the live graph client answers without a request, which take no tick of
# the virtual clock.
FREE_CALLS = frozenset(
    {
        "default_facet_policies",
        "default_facet_policy",
        "generation_stamp",
        "observation_read_groups",
        "source_key",
        "un_availability",
    }
)

KEN, GHA, TZA, NOR, USA = (
    "country/KEN",
    "country/GHA",
    "country/TZA",
    "country/NOR",
    "country/USA",
)
AFRICA = "africa"
EARTH = "Earth"
SOURCE = "dc/base/ScenarioFixture"
_SOURCE_NODE = {"label": "ScenarioFixture", "type": "Provenance"}

# The unrelated reading's label has every word of the query, so the question does not pick the
# elected count over it and a nomination of it is a rival.
MORT = "Count_MortalityEventScenario"
MORT_EST = "Count_MortalityEventEstimatedScenario"
MORT_PROJ = "Count_MortalityEventProjectedScenario"
FAR = "Count_UnrelatedTopicScenario"
# No scenario recalls this reading; it is there for every member walk to read.
_FAR_PC_EST = "Count_UnrelatedTopicPerCapitaEstimatedScenario"
LIVESTOCK = "Count_LivestockMortalityScenario"

_IDS_QUALIFIER = "CurrentPricesScenario"
IDS = "Amount_EconomicActivity_GrossNationalIncome_NominalScenario"
IDS_BC = "Amount_EconomicActivity_GrossNationalIncome_Nominal_ByCreditorScenario"
_REAL = "Amount_EconomicActivity_GrossNationalIncome_RealValueScenario"
PPP = "Amount_EconomicActivity_GrossNationalIncome_PPPScenario"
ATLAS = "Amount_EconomicActivity_GrossNationalIncome_AtlasScenario"
YEARS = [2020, 2021, 2022]
ROLE_NAMES = {
    IDS: RoleNames(donor=None, recipient="financingRecipient"),
    IDS_BC: RoleNames(donor="financingProvider", recipient="financingRecipient"),
    _REAL: RoleNames(donor=None, recipient="financingRecipient"),
}


def _mortality_arcs(label: str, *, pop_type: str, meas_qual: str | None = None) -> dict:
    arcs = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": label}]},
        "populationType": {"nodes": [{"dcid": pop_type}]},
        "measuredProperty": {"nodes": [{"dcid": "count"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }
    if meas_qual:
        arcs["measurementQualifier"] = {"nodes": [{"dcid": meas_qual}]}
    return arcs


def _constrained(arcs: dict, prop: str, value: str) -> dict:
    return {
        **arcs,
        "constraintProperties": {"nodes": [{"dcid": prop}]},
        prop: {"nodes": [{"dcid": value}]},
    }


def income_arcs(qualifier: str, constraints: dict[str, str], roles: tuple[str, ...] = ()) -> dict:
    arcs = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "measurementQualifier": {"nodes": [{"dcid": qualifier}]},
        "constraintProperties": {"nodes": [{"dcid": prop} for prop in constraints]},
        **{prop: {"nodes": [{"dcid": value}]} for prop, value in constraints.items()},
    }
    if roles:
        arcs["observationProperties"] = {"nodes": [{"dcid": role} for role in roles]}
    return arcs


def sv(label: str, arcs: dict) -> dict:
    return {"label": label, "type": "StatisticalVariable", "arcs": arcs}


NODES = {
    EARTH: {"label": "Earth", "type": "Place"},
    KEN: {"label": "Kenya", "type": "Country"},
    GHA: {"label": "Ghana", "type": "Country"},
    TZA: {"label": "Tanzania", "type": "Country"},
    NOR: {"label": "Norway", "type": "Country"},
    USA: {"label": "United States", "type": "Country"},
    AFRICA: {"label": "Africa", "type": "Continent", "arcs": {}},
    MORT: sv(
        "Mortality event count",
        _mortality_arcs("Mortality event count", pop_type="MortalityEvent"),
    ),
    MORT_EST: sv(
        "Estimated mortality event count",
        _mortality_arcs(
            "Estimated mortality event count", pop_type="MortalityEvent", meas_qual="Estimated"
        ),
    ),
    MORT_PROJ: sv(
        "Projected mortality event count",
        _mortality_arcs(
            "Projected mortality event count", pop_type="MortalityEvent", meas_qual="Projected"
        ),
    ),
    FAR: sv(
        "Mortality count of an unrelated topic",
        _mortality_arcs("Mortality count of an unrelated topic", pop_type="UnrelatedThing"),
    ),
    _FAR_PC_EST: sv(
        "Estimated mortality count of an unrelated topic per capita",
        {
            **_mortality_arcs(
                "Estimated mortality count of an unrelated topic per capita",
                pop_type="UnrelatedThing",
                meas_qual="Estimated",
            ),
            "measurementDenominator": {"nodes": [{"dcid": "Count_Person"}]},
        },
    ),
    LIVESTOCK: sv(
        "Mortality count of livestock",
        _mortality_arcs("Mortality count of livestock", pop_type="LivestockMortality"),
    ),
    IDS: sv(
        "Gross national income (current US$)",
        income_arcs(
            _IDS_QUALIFIER,
            {
                "economicActivityType": "GrossNationalIncome",
            },
            ("financingRecipient",),
        ),
    ),
    IDS_BC: sv(
        "Gross national income (current US$), by creditor",
        income_arcs(
            _IDS_QUALIFIER,
            {
                "economicActivityType": "GrossNationalIncome",
            },
            ("financingProvider", "financingRecipient"),
        ),
    ),
    _REAL: sv(
        "Gross national income (constant US$)",
        income_arcs(
            "RealValue",
            {
                "economicActivityType": "GrossNationalIncome",
            },
            ("financingRecipient",),
        ),
    ),
    PPP: sv(
        "Gross national income based on purchasing power parity",
        income_arcs("PurchasingPowerParity", {"activitySource": "GrossNationalIncome"}),
    ),
    ATLAS: sv(
        "Gross national income, Atlas method",
        income_arcs("AtlasMethod", {"activitySource": "GrossNationalIncome"}),
    ),
}
RESOLVE = {
    "Kenya": KEN,
    "Ghana": GHA,
    "Tanzania": TZA,
    "Norway": NOR,
    "United States": USA,
}
PLACES = {"Africa": {"dcid": AFRICA, "type_of": "Continent"}}
CHILDREN = {
    EARTH: {"Country": [KEN, GHA, TZA, NOR, USA]},
    AFRICA: {"Country": [KEN, GHA, TZA]},
}


@pytest.fixture
def _listed_catalogue(bind_catalogue) -> None:
    bind_catalogue(listing({SOURCE: "Scenario fixture", FIXTURE_PROVENANCE: "Coverage fixture"}))


@pytest.fixture
def _regions(declare_regions):
    declare_regions({AFRICA: CHILDREN[AFRICA]["Country"]})


@pytest.fixture
def _no_wall_clock_budgets(monkeypatch):
    """A snapshot pins the reads a scenario makes, so no wall-clock budget may cut them, which a
    stalled worker could trigger.
    """
    monkeypatch.setattr(bound_values, "ROLE_CLASS_WALK_BUDGET_S", 1e6)
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 1e6)


def _facets(*, count: int = 5, start: str = "2015", end: str = "2022") -> list[dict]:
    return [{"earliestDate": start, "latestDate": end, "obsCount": count, "provenanceId": SOURCE}]


def at(stat_var: str, *places: str, count: int = 5) -> dict[str, list[dict]]:
    return {f"{stat_var}|{place}": _facets(count=count) for place in places}


@dataclass(frozen=True)
class Scenario:
    query: str
    entities: tuple[str, ...]
    svs: tuple[str, ...]
    scores: tuple[float, ...]
    obs: Mapping[str, list[dict]] = field(default_factory=dict)
    chosen: int = 0
    also_plausible: tuple[int, ...] = ()
    coverage_rows: tuple[tuple[str, str, str, str, list[int]], ...] = ()
    directed: bool = False
    max_child_places: int | None = None
    include_observations: bool = False
    include_option_coverage: bool = False
    index_sourced: tuple[str, ...] = ()
    date_request: DateRequest | None = None
    withheld: bool = False


class Bind:
    def __init__(self, chosen: int, also_plausible: tuple[int, ...]) -> None:
        self._chosen = chosen
        self._also_plausible = list(also_plausible)

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(self._chosen, bindings=[], also_plausible=self._also_plausible), None


MORTALITY = "mortality count"
GNI = "gross national income"
SIBLINGS = (MORT, MORT_EST, MORT_PROJ)
SIBLING_SCORES = (0.90, 0.85, 0.82)

SCENARIOS: dict[str, Scenario] = {
    "placeless-definite-countries": Scenario(MORTALITY, (), (MORT,), (0.9,), at(MORT, KEN, GHA)),
    "placeless-definite-one-country": Scenario(MORTALITY, (), (MORT,), (0.9,), at(MORT, TZA)),
    "placeless-definite-earth": Scenario(MORTALITY, (), (MORT,), (0.9,), at(MORT, EARTH)),
    "placeless-definite-earth-and-country": Scenario(
        MORTALITY, (), (MORT,), (0.9,), at(MORT, EARTH, KEN)
    ),
    "placeless-no-data": Scenario(MORTALITY, (), (MORT,), (0.9,)),
    "placeless-definite-observations": Scenario(
        MORTALITY, (), (MORT,), (0.9,), at(MORT, KEN, GHA), include_observations=True
    ),
    "placeless-flagged-alternate-elsewhere": Scenario(
        MORTALITY,
        (),
        (MORT, FAR),
        (0.90, 0.84),
        {**at(MORT, KEN), **at(FAR, TZA)},
        also_plausible=(1,),
    ),
    "placeless-flagged-alternate-elsewhere-option-coverage": Scenario(
        MORTALITY,
        (),
        (MORT, FAR),
        (0.90, 0.84),
        {**at(MORT, KEN), **at(FAR, TZA)},
        also_plausible=(1,),
        include_option_coverage=True,
    ),
    "placeless-flagged-alternate-empty": Scenario(
        MORTALITY, (), (MORT, FAR), (0.90, 0.84), at(MORT, KEN), also_plausible=(1,)
    ),
    "placeless-worldwide-elected-country-alternate": Scenario(
        MORTALITY,
        (),
        (MORT, FAR),
        (0.90, 0.84),
        {**at(MORT, EARTH), **at(FAR, KEN)},
        also_plausible=(1,),
    ),
    "placeless-empty-elected-flagged-alternate-data": Scenario(
        MORTALITY, (), (MORT, FAR), (0.90, 0.84), at(FAR, KEN), also_plausible=(1,)
    ),
    "placeless-definite-beside-sibling": Scenario(
        MORTALITY, (), SIBLINGS[:2], SIBLING_SCORES[:2], at(MORT, KEN)
    ),
    "placeless-definite-beside-index-sourced-sibling": Scenario(
        MORTALITY,
        (),
        SIBLINGS[:2],
        SIBLING_SCORES[:2],
        at(MORT, KEN),
        index_sourced=(MORT_EST,),
    ),
    "placeless-index-sourced-flagged-alternate-empty": Scenario(
        MORTALITY,
        (),
        (MORT, FAR),
        (0.90, 0.84),
        at(MORT, KEN),
        also_plausible=(1,),
        index_sourced=(FAR,),
    ),
    "placeless-index-sourced-flagged-alternate-elsewhere": Scenario(
        MORTALITY,
        (),
        (MORT, FAR),
        (0.90, 0.84),
        {**at(MORT, KEN), **at(FAR, TZA)},
        also_plausible=(1,),
        index_sourced=(FAR,),
    ),
    "placeless-reelect-index-sourced-sibling": Scenario(
        MORTALITY,
        (),
        SIBLINGS[:2],
        SIBLING_SCORES[:2],
        at(MORT_EST, KEN, GHA),
        index_sourced=(MORT_EST,),
    ),
    "placeless-reelect-adopt": Scenario(
        MORTALITY,
        (),
        SIBLINGS[:2],
        SIBLING_SCORES[:2],
        at(MORT_EST, KEN, GHA),
    ),
    "placeless-reelect-adopt-observations": Scenario(
        MORTALITY,
        (),
        SIBLINGS[:2],
        SIBLING_SCORES[:2],
        at(MORT_EST, KEN, GHA),
        include_observations=True,
    ),
    "placeless-reelect-adopt-earth": Scenario(
        MORTALITY,
        (),
        SIBLINGS[:2],
        SIBLING_SCORES[:2],
        at(MORT_EST, EARTH),
    ),
    "placeless-reelect-no-data": Scenario(MORTALITY, (), SIBLINGS[:2], SIBLING_SCORES[:2]),
    "placeless-reelect-two-siblings-apart": Scenario(
        MORTALITY,
        (),
        SIBLINGS,
        SIBLING_SCORES,
        {**at(MORT_EST, KEN, GHA), **at(MORT_PROJ, TZA)},
    ),
    "placeless-reelect-two-siblings-apart-option-coverage": Scenario(
        MORTALITY,
        (),
        SIBLINGS,
        SIBLING_SCORES,
        {**at(MORT_EST, KEN, GHA), **at(MORT_PROJ, TZA)},
        include_option_coverage=True,
    ),
    "placeless-reelect-two-siblings-together": Scenario(
        MORTALITY,
        (),
        SIBLINGS,
        SIBLING_SCORES,
        {**at(MORT_EST, KEN), **at(MORT_PROJ, KEN)},
    ),
    "placeless-reelect-one-of-two-siblings": Scenario(
        MORTALITY, (), SIBLINGS, SIBLING_SCORES, at(MORT_EST, KEN)
    ),
    "placeless-reelect-earth-sibling-and-country-sibling": Scenario(
        MORTALITY,
        (),
        SIBLINGS,
        SIBLING_SCORES,
        {**at(MORT_EST, EARTH), **at(MORT_PROJ, KEN)},
    ),
    "placeless-reelect-flagged-alternate-elsewhere": Scenario(
        MORTALITY,
        (),
        (MORT, MORT_EST, FAR),
        (0.90, 0.85, 0.84),
        {**at(MORT_EST, KEN, GHA), **at(FAR, TZA)},
        also_plausible=(2,),
    ),
    "placeless-reelect-flagged-alternate-overlapping": Scenario(
        MORTALITY,
        (),
        (MORT, MORT_EST, FAR),
        (0.90, 0.85, 0.84),
        {**at(MORT_EST, KEN, GHA), **at(FAR, KEN, TZA)},
        also_plausible=(2,),
    ),
    "placeless-reelect-flagged-alternate-empty": Scenario(
        MORTALITY,
        (),
        (MORT, MORT_EST, FAR),
        (0.90, 0.85, 0.84),
        at(MORT_EST, KEN, GHA),
        also_plausible=(2,),
    ),
    "placeless-reelect-menu-beside-flagged-alternate": Scenario(
        MORTALITY,
        (),
        (*SIBLINGS, FAR),
        (*SIBLING_SCORES, 0.80),
        {**at(MORT_EST, KEN), **at(MORT_PROJ, TZA), **at(FAR, GHA)},
        also_plausible=(3,),
    ),
    "placeless-reelect-menu-beside-flagged-alternate-together": Scenario(
        MORTALITY,
        (),
        (*SIBLINGS, FAR),
        (*SIBLING_SCORES, 0.80),
        {**at(MORT_EST, KEN), **at(MORT_PROJ, KEN), **at(FAR, KEN)},
        also_plausible=(3,),
    ),
    "placeless-role-bearing-definite": Scenario(
        GNI, (), (IDS,), (0.85,), coverage_rows=((IDS, "f_ids", "", USA, YEARS),)
    ),
    "placeless-role-bearing-elected-subject-alternate": Scenario(
        GNI,
        (),
        (IDS, PPP),
        (0.85, 0.84),
        at(PPP, GHA),
        also_plausible=(1,),
        coverage_rows=((IDS, "f_ids", "", USA, YEARS),),
    ),
    "placeless-role-bearing-elected-subject-alternate-at-recipient": Scenario(
        GNI,
        (),
        (IDS, PPP),
        (0.85, 0.84),
        at(PPP, USA),
        also_plausible=(1,),
        coverage_rows=((IDS, "f_ids", "", USA, YEARS),),
    ),
    "placeless-subject-elected-role-bearing-alternate": Scenario(
        GNI,
        (),
        (PPP, IDS),
        (0.85, 0.84),
        at(PPP, GHA),
        also_plausible=(1,),
        coverage_rows=((IDS, "f_ids", "", USA, YEARS),),
    ),
    "placeless-reelect-subject-and-role-bearing-siblings": Scenario(
        GNI,
        (),
        (ATLAS, PPP, IDS),
        (0.85, 0.84, 0.83),
        at(PPP, GHA),
        coverage_rows=((IDS, "f_ids", "", USA, YEARS),),
    ),
    "placeless-reelect-role-bearing-sibling-widens-scope": Scenario(
        GNI,
        (),
        (ATLAS, PPP, IDS),
        (0.85, 0.84, 0.83),
        {**at(PPP, GHA), **at(IDS, NOR)},
        coverage_rows=((IDS, "f_ids", "", NOR, YEARS),),
    ),
    "placeless-reelect-role-bearing-sibling-only": Scenario(
        GNI,
        (),
        (ATLAS, IDS),
        (0.85, 0.84),
        coverage_rows=((IDS, "f_ids", "", USA, YEARS),),
    ),
    "placeless-reelect-subject-sibling-beside-empty-role-bearing": Scenario(
        GNI,
        (),
        (ATLAS, PPP, IDS),
        (0.85, 0.84, 0.83),
        at(PPP, GHA, NOR),
    ),
    "placeless-role-bearing-elected-subject-siblings": Scenario(
        GNI, (), (IDS, PPP, ATLAS), (0.85, 0.84, 0.83), at(PPP, GHA)
    ),
    "placeless-role-bearing-elected-with-data-subject-siblings": Scenario(
        GNI,
        (),
        (IDS, PPP, ATLAS),
        (0.85, 0.84, 0.83),
        at(PPP, GHA),
        coverage_rows=((IDS, "f_ids", "", USA, YEARS),),
    ),
    "named-definite": Scenario(
        "mortality count in Kenya", ("Kenya",), (MORT,), (0.9,), at(MORT, KEN)
    ),
    "named-no-data": Scenario("mortality count in Kenya", ("Kenya",), (MORT,), (0.9,)),
    "named-withheld-unlisted-source": Scenario(
        "mortality count in Kenya",
        ("Kenya",),
        (MORT,),
        (0.9,),
        withheld=True,
    ),
    "named-reelect-adopt": Scenario(
        "mortality count in Kenya",
        ("Kenya",),
        SIBLINGS[:2],
        SIBLING_SCORES[:2],
        at(MORT_EST, KEN),
    ),
    "named-reelect-adopt-observations": Scenario(
        "mortality count in Kenya",
        ("Kenya",),
        SIBLINGS[:2],
        SIBLING_SCORES[:2],
        at(MORT_EST, KEN),
        include_observations=True,
    ),
    "named-reelect-menu": Scenario(
        "mortality count in Kenya",
        ("Kenya",),
        SIBLINGS,
        SIBLING_SCORES,
        {**at(MORT_EST, KEN), **at(MORT_PROJ, KEN)},
    ),
    "named-flagged-alternate": Scenario(
        "mortality count in Kenya",
        ("Kenya",),
        (MORT, FAR),
        (0.90, 0.84),
        {**at(MORT, KEN), **at(FAR, KEN)},
        also_plausible=(1,),
    ),
    "named-two-places": Scenario(
        "mortality count in Kenya and Ghana",
        ("Kenya", "Ghana"),
        (MORT,),
        (0.9,),
        at(MORT, KEN, GHA),
    ),
    "named-region": Scenario(
        "mortality count in Africa", ("Africa",), (MORT,), (0.9,), at(MORT, KEN, TZA)
    ),
    "named-region-reelect": Scenario(
        "mortality count in Africa",
        ("Africa",),
        SIBLINGS[:2],
        SIBLING_SCORES[:2],
        at(MORT_EST, GHA),
    ),
    "named-region-and-country": Scenario(
        "mortality count in Africa and Norway",
        ("Africa", "Norway"),
        (MORT,),
        (0.9,),
        at(MORT, KEN, NOR),
    ),
    "named-over-bound": Scenario(
        "mortality count in Kenya and Ghana",
        ("Kenya", "Ghana"),
        (MORT,),
        (0.9,),
        at(MORT, KEN),
        max_child_places=1,
    ),
    "named-directed-reelect": Scenario(
        "mortality count from Kenya",
        ("Kenya",),
        SIBLINGS[:2],
        SIBLING_SCORES[:2],
        at(MORT_EST, KEN),
        directed=True,
    ),
    "income-role-bearing-elected-subject-alternate": Scenario(
        "gross national income of Ghana",
        ("Ghana",),
        (IDS, PPP),
        (0.75, 0.74),
        at(PPP, GHA),
        also_plausible=(1,),
        coverage_rows=((IDS, "f_ids", "", GHA, YEARS),),
    ),
    "income-subject-elected-role-bearing-alternate": Scenario(
        "gross national income of Ghana",
        ("Ghana",),
        (PPP, IDS),
        (0.75, 0.74),
        at(PPP, GHA),
        also_plausible=(1,),
        coverage_rows=((IDS, "f_ids", "", GHA, YEARS),),
    ),
    "income-reelect-subject-from-role-bearing": Scenario(
        "gross national income of Ghana",
        ("Ghana",),
        (IDS, PPP),
        (0.85, 0.84),
        at(PPP, GHA),
        coverage_rows=((IDS, "f_ids", "", NOR, YEARS),),
    ),
    "income-reelect-directed-two-places": Scenario(
        "gross national income of Ghana from Norway",
        ("Ghana", "Norway"),
        (IDS, IDS_BC, PPP),
        (0.85, 0.85, 0.84),
        {**at(PPP, GHA, count=21), **at(PPP, NOR, count=35)},
        coverage_rows=(
            (IDS, "f_ids", "", USA, YEARS),
            (IDS_BC, "f_ids", USA, USA, YEARS),
        ),
        directed=True,
    ),
    "income-reelect-siblings-in-separate-scopes": Scenario(
        "gross national income of Ghana from Norway",
        ("Ghana", "Norway"),
        (IDS, IDS_BC, PPP, _REAL, ATLAS),
        (0.85, 0.85, 0.84, 0.83, 0.82),
        {**at(PPP, GHA), **at(ATLAS, GHA)},
        coverage_rows=(
            (IDS, "f_ids", "", USA, YEARS),
            (IDS_BC, "f_ids", USA, USA, YEARS),
            (_REAL, "f_real", "", GHA, YEARS),
        ),
        directed=True,
    ),
    "income-alternate-role-cannot-take-the-place": Scenario(
        "gross national income from Norway",
        ("Norway",),
        (PPP, IDS),
        (0.75, 0.74),
        at(PPP, NOR),
        also_plausible=(1,),
        coverage_rows=((IDS, "f_ids", "", GHA, YEARS),),
        directed=True,
    ),
    "income-role-bearing-elected-subject-alternate-at-both": Scenario(
        "gross national income of Ghana from Norway",
        ("Ghana", "Norway"),
        (IDS, IDS_BC, PPP),
        (0.85, 0.85, 0.84),
        at(PPP, GHA, NOR),
        also_plausible=(1,),
        coverage_rows=(
            (IDS, "f_ids", "", GHA, YEARS),
            (IDS_BC, "f_ids", NOR, GHA, YEARS),
        ),
        directed=True,
    ),
    "income-discovered-recipients-subject-alternate-at-origin": Scenario(
        "gross national income from Norway",
        ("Norway",),
        (IDS_BC, PPP),
        (0.85, 0.84),
        at(PPP, NOR),
        also_plausible=(1,),
        coverage_rows=(
            (IDS_BC, "f_ids", NOR, GHA, YEARS),
            (IDS_BC, "f_ids", NOR, USA, YEARS),
        ),
        directed=True,
    ),
    "income-discovered-recipients-subject-alternate-at-recipient": Scenario(
        "gross national income from Norway",
        ("Norway",),
        (IDS_BC, PPP),
        (0.85, 0.84),
        at(PPP, GHA),
        also_plausible=(1,),
        coverage_rows=(
            (IDS_BC, "f_ids", NOR, GHA, YEARS),
            (IDS_BC, "f_ids", NOR, USA, YEARS),
        ),
        directed=True,
    ),
}


class _ObservationEntities:
    def __init__(self) -> None:
        self.reads: list[Any] = []
        self._lock = threading.Lock()

    def wrap(self, module: Any, function: str) -> Callable[..., Any]:
        real = getattr(module, function)
        name = module.__name__.rsplit(".", 1)[-1]

        @functools.wraps(real)
        def recorded(*args, **kwargs):
            entities, warning = real(*args, **kwargs)
            with self._lock:
                self.reads.append([name, plain(entities)])
            return entities, warning

        return recorded


class _JoinedPool:
    """Stands in for a module-level pool. A job counts as running from submission, so the
    end-of-pass cancellation never drops a queued one, and `_join` waits for them all: otherwise
    their requests reach the log or not by machine load.
    """

    def __init__(self, pool: Executor) -> None:
        self._pool = pool
        self.jobs: list[Future[Any]] = []

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        job: Future[Any] = Future()
        job.set_running_or_notify_cancel()
        self._pool.submit(fn, *args, **kwargs).add_done_callback(
            functools.partial(_settle_job, job)
        )
        self.jobs.append(job)
        return job


def _join(pools: list[_JoinedPool]) -> None:
    while pending := [job for pool in pools for job in pool.jobs if not job.done()]:
        futures.wait(pending)


def _settle_job(job: Future[Any], ran: Future[Any]) -> None:
    if (error := ran.exception()) is not None:
        job.set_exception(error)
    else:
        job.set_result(ran.result())


@contextlib.contextmanager
def index_sourced(stat_vars: tuple[str, ...]) -> Iterator[None]:
    try:
        from search.engine.region import place_context
    except ImportError:
        place_context = None
    if not stat_vars or place_context is None:
        yield
        return
    real = place_context.shape_member_facts

    def member_facts(shape, bound_values):
        facts, sourced = real(shape, bound_values)
        return facts, sourced or any(sv in (shape.sv_arc_facts or {}) for sv in stat_vars)

    with mock.patch.object(place_context, "shape_member_facts", member_facts):
        yield


def resolve(
    scenario: Scenario,
    run: Callable[[Coroutine[Any, Any, RegionResult]], RegionResult] = asyncio.run,
) -> RegionResult:
    with index_sourced(scenario.index_sourced):
        return _resolve_scenario(scenario, run)


def materialise_graph(graph: FakeGraph, scenario: Scenario) -> FakeMintGraphReader:
    """What materialise reads for a scenario. Facet reads come off `graph` unrecorded."""
    facets_of = inspect.unwrap(FakeGraph.observation_facets)
    pairs = [tuple(key.split("|", 1)) for key in scenario.obs]
    return FakeMintGraphReader(
        facets={
            (stat_var, place): facets_of(graph, stat_var=stat_var, entity=place)
            for stat_var, place in pairs
        },
        labels={dcid: node["label"] for dcid, node in NODES.items()},
        arcs={
            dcid: {
                prop: tuple(n["dcid"] for n in arc["nodes"] if "dcid" in n)
                for prop, arc in node.get("arcs", {}).items()
            }
            for dcid, node in NODES.items()
        },
        child_places={
            (parent, child_type): children
            for parent, by_type in CHILDREN.items()
            for child_type, children in by_type.items()
        },
    )


def scenario_graph(scenario: Scenario) -> FakeGraph:
    return (_WithheldGraph if scenario.withheld else FakeGraph)(
        nodes={**NODES, SOURCE: _SOURCE_NODE} if scenario.withheld else NODES,
        obs=dict(scenario.obs),
        detect={
            scenario.query: {"svs": list(scenario.svs), "cosine_scores": list(scenario.scores)}
        },
        resolve=RESOLVE,
        places=PLACES,
        children=CHILDREN,
    )


def _resolve_scenario(
    scenario: Scenario,
    run: Callable[[Coroutine[Any, Any, RegionResult]], RegionResult],
) -> RegionResult:
    graph = scenario_graph(scenario)
    coverage = FakeCoverageService(
        build_coverage_index(list(scenario.coverage_rows), role_names=ROLE_NAMES)
    )
    entities = list(scenario.entities)
    resolved = resolve_variable(
        scenario.query,
        identity_version="spec1",
        entities=entities,
        date_request=scenario.date_request,
        detect_query=scenario.query,
        role_query=scenario.query,
        entity_roles=(
            door_roles_for_test_query(scenario.query, entities) if scenario.directed else None
        ),
        pac=True,
        graph=graph,
        resolver=make_resolver(graph),
        llm=Bind(scenario.chosen, scenario.also_plausible),
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        base_timing={},
        coverage=coverage.snapshot(),
        options=EngineOptions(
            include_observations=scenario.include_observations,
            include_option_coverage=scenario.include_option_coverage,
            materialise_graph=materialise_graph(graph, scenario),
        ),
    )
    if not scenario.withheld:
        return run(resolved)
    with bound_catalogue(FakeCatalogue()):
        return run(_in_request_scope(resolved))


async def _in_request_scope(resolved: Coroutine[Any, Any, RegionResult]) -> RegionResult:
    async with scoped_concurrency():
        return await resolved


def _with_deadline_marked(arguments: dict[str, Any]) -> dict[str, Any]:
    """The `deadline` is a monotonic time, which differs on every run."""
    if arguments.get("deadline") is None:
        return arguments
    return {**arguments, "deadline": "set"}


def without_timings(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: without_timings(item) for key, item in value.items() if key != "ms"}
    if isinstance(value, list):
        return [without_timings(item) for item in value]
    return value


def _spec(spec: Spec) -> dict[str, Any]:
    resolved = without_timings(
        spec.resolved.model_dump(mode="json", exclude={"shape", "coverage_stamp"})
    )
    return {
        "spec_id": spec.spec_id,
        "identity_entities": spec.definition.identity.entities,
        "resolved": resolved,
    }


def projection(result: RegionResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "no_data_reason": result.no_data_reason,
        "unsupported": None if result.unsupported is None else result.unsupported.code,
        "specs": [_spec(spec) for spec in result.specs],
        "flagged_match": [_spec(spec) for spec in result.flagged_match or ()],
        "alternate_match": None
        if result.alternate_match is None
        else _spec(result.alternate_match),
        "nearest_real": [spec.spec_id for spec in result.nearest_real or ()],
        "elected_stat_vars": [ref.ref for ref in result.elected_stat_vars or ()],
        "no_data_role_axis": result.no_data_role_axis,
        "warnings": [[w.code, w.severity, w.message, w.spec_id] for w in result.warnings],
    }


def assembled_response(result: RegionResult, query: str) -> Resolution:
    return assemble_region(
        result,
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=10,
        query=query,
    )


def _sentence(response: Resolution) -> dict[str, Any]:
    [part] = response.parts
    return {
        "rendered_sentence": response.rendered_sentence,
        "departures": [[d.code, d.binding_ref, d.asked, d.shown, d.text] for d in part.departures],
    }


_RETIRED_WORDING = (
    "observations across",
    "No year was named",
    "1 donors",
    "1 providers",
    "1 recipients",
    "(current US$; US dollar)",
)


def _sentence_violations(response: Resolution) -> list[str]:
    violations: list[str] = []
    labels = {dcid: node["label"] for dcid, node in NODES.items()}

    def visit(value: Any, path: str) -> None:
        if isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]")
            return
        if not isinstance(value, dict):
            return
        plan = value.get("sentence_plan")
        if plan is not None:
            text = value.get("rendered_sentence")
            if "".join(token["text"] for token in plan) != text:
                violations.append(f"{path}: plain join differs from {text!r}")
            violations.extend(f"{path}: retired {w!r}" for w in _RETIRED_WORDING if w in text)
            for token in plan:
                if token.get("segment") not in ("heading", "byline", "departure", "assumption"):
                    violations.append(f"{path}: token {token['text']!r} has no segment")
                if token["kind"] == "note":
                    violations.append(f"{path}: note token {token['text']!r}")
                if "stat_vars" in value and token.get("segment") in ("departure", "assumption"):
                    violations.append(
                        f"{path}: spec plan holds {token['segment']} {token['text']!r}"
                    )
                named = [
                    d for d in token.get("entity_refs", []) if labels.get(d, d) in token["text"]
                ]
                if token.get("role") and len(named) > 3:
                    violations.append(f"{path}: role token lists {len(named)} entities")
        for key, item in value.items():
            visit(item, f"{path}/{key}")

    visit(response.model_dump(mode="json"), "")
    return violations


def _offered(result: RegionResult) -> list[Any]:
    return [
        *result.specs,
        *(result.flagged_match or ()),
        *(() if result.alternate_match is None else (result.alternate_match,)),
        *(result.nearest_real or ()),
    ]


def answer_record(result: RegionResult) -> dict[str, str]:
    served = []
    for spec in _offered(result):
        resolved = spec.resolved.model_dump(mode="json")
        served.append(
            {
                "stat_vars": [stat_var.ref.ref for stat_var in spec.resolved.members],
                "identity_entities": plain(spec.definition.identity.entities),
                "entities": resolved["entities"],
                "scope": resolved["scope"],
                "coverage": resolved["coverage"],
                "available_at_place": resolved["available_at_place"],
            }
        )
    digest = hashlib.sha256(json.dumps(served, sort_keys=True).encode()).hexdigest()
    return {"status": result.status, "served_series": digest}


def _first_difference(expected: Any, observed: Any, path: str = "") -> str | None:
    if isinstance(expected, dict) and isinstance(observed, dict):
        for key in [*expected, *(k for k in observed if k not in expected)]:
            if key not in expected or key not in observed:
                return f"{path}/{key}: expected {expected.get(key)!r}, got {observed.get(key)!r}"
            if (
                found := _first_difference(expected[key], observed[key], f"{path}/{key}")
            ) is not None:
                return found
        return None
    if isinstance(expected, list) and isinstance(observed, list):
        for index, (want, got) in enumerate(zip(expected, observed, strict=False)):
            if (found := _first_difference(want, got, f"{path}[{index}]")) is not None:
                return found
        if len(expected) != len(observed):
            return f"{path}: expected {len(expected)} items, got {len(observed)}"
        return None
    return None if expected == observed else f"{path}: expected {expected!r}, got {observed!r}"


def patch_settings(scenario: Scenario, search_settings: Callable[..., Any]) -> None:
    if scenario.max_child_places is not None:
        search_settings(max_child_places=scenario.max_child_places)


def _recording(env: str = _RECORD_ENV) -> bool:
    if os.environ.get(env) != "1":
        return False
    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.fail(f"{env}=1 records scenarios only without xdist (-p no:xdist)")
    return True


def _stored(scenario_id: str, key: str, env: str = _RECORD_ENV) -> Any:
    snapshot = json.loads(SNAPSHOT.read_text()) if SNAPSHOT.exists() else {}
    if key not in snapshot.get(scenario_id, {}):
        pytest.fail(f"no stored {key} for {scenario_id} in {SNAPSHOT}; record with {env}=1")
    return snapshot[scenario_id][key]


def _store(scenario_id: str, key: str, value: Any) -> None:
    snapshot = json.loads(SNAPSHOT.read_text()) if SNAPSHOT.exists() else {}
    snapshot.setdefault(scenario_id, {})[key] = value
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1, sort_keys=True) + "\n")


@pytest.mark.parametrize("scenario_id", list(SCENARIOS))
def test_first_answer_matches_its_snapshot(scenario_id, monkeypatch, search_settings) -> None:
    scenario = SCENARIOS[scenario_id]
    patch_settings(scenario, search_settings)
    log = RequestLog()
    for owner in _RECORDED_CLASSES:
        for name, method in list(vars(owner).items()):
            if (
                not name.startswith("_")
                and name not in UNRECORDED_METHODS
                and inspect.isfunction(method)
            ):
                monkeypatch.setattr(owner, name, log.wrap(owner, name, method))
    reads = _ObservationEntities()
    for module, name in (
        (phase_answer, "answer_observation_entities"),
        (candidate_grounding, "answer_observation_entities"),
        (phase_place_materialise, "_observation_entities"),
    ):
        monkeypatch.setattr(module, name, reads.wrap(module, name))
    pools = [_JoinedPool(getattr(module, name)) for module, name in EXECUTORS]
    for (module, name), pool in zip(EXECUTORS, pools, strict=True):
        monkeypatch.setattr(module, name, pool)

    result = resolve(scenario)
    _join(pools)
    answer = projection(result)
    calls = [[name, _with_deadline_marked(arguments)] for name, arguments in log.calls]
    response = assembled_response(result, scenario.query)
    assert _sentence_violations(response) == []
    observed = json.loads(
        json.dumps(
            {
                **answer,
                "sentence": _sentence(response),
                "observation_entities": reads.reads,
                "requests": sorted(calls, key=json.dumps),
            }
        )
    )

    if _recording():
        _store(scenario_id, "answer", observed)
        return
    expected = _stored(scenario_id, "answer")
    difference = _first_difference(expected, observed)
    assert difference is None, difference


# The serial steps beyond baseline depth, for scenarios whose answer differs from the baseline's.
_SERIAL_STEPS_ADDED: dict[str, int] = {}

# The serial steps beyond baseline depth at the baseline's status, each for a shape the baseline
# leaves out of the election.
_SERIAL_STEPS_ADDED_FOR_A_SHAPE_THE_BASELINE_DROPS: dict[str, int] = {}

# The serial steps saved against baseline depth. A saving needs no changed answer. A scenario whose
# answer binds a place saves one step more than its group gives, as it reads the place's types
# beside the labels.
_SERIAL_STEPS_SAVED: dict[str, int] = {
    # The two places exceed the bound of one, so the answer refuses and reads no place.
    "named-over-bound": 6,
    # A sibling is walked before it is materialised, so an adopted one is materialised once, not
    # twice.
    "named-directed-reelect": 6,
    "named-reelect-adopt": 6,
    "named-reelect-adopt-observations": 6,
    # As above, and one presence read gives every shape's default scope. Candidates are grounded
    # side by side.
    "placeless-reelect-adopt": 7,
    "placeless-reelect-adopt-earth": 7,
    # The scope read serves no place, so it reads no labels, saving one more step.
    "placeless-reelect-adopt-observations": 8,
    "placeless-reelect-flagged-alternate-elsewhere": 10,
    "placeless-reelect-flagged-alternate-empty": 8,
    "placeless-reelect-flagged-alternate-overlapping": 10,
    "placeless-reelect-one-of-two-siblings": 7,
    "placeless-reelect-subject-sibling-beside-empty-role-bearing": 7,
    # Re-elected siblings are materialised once and candidates are grounded side by side.
    "named-reelect-menu": 7,
    "placeless-reelect-earth-sibling-and-country-sibling": 9,
    "placeless-reelect-two-siblings-apart": 9,
    "placeless-reelect-two-siblings-together": 6,
    # The default scope is one listing of Earth's countries and one presence read, not a read per
    # shape.
    "placeless-definite-beside-sibling": 1,
    "placeless-definite-countries": 1,
    "placeless-definite-earth": 1,
    "placeless-definite-earth-and-country": 1,
    # The scope read serves no place, so it reads no labels, saving one more step.
    "placeless-definite-observations": 2,
    "placeless-definite-one-country": 1,
    "placeless-empty-elected-flagged-alternate-data": 2,
    "placeless-flagged-alternate-elsewhere": 4,
    "placeless-flagged-alternate-empty": 2,
    # The catalogue lists the facet options' one source, so no labels are read for it.
    "placeless-flagged-alternate-elsewhere-option-coverage": 5,
    "placeless-reelect-two-siblings-apart-option-coverage": 10,
    "placeless-reelect-no-data": 2,
    "placeless-worldwide-elected-country-alternate": 4,
    # A StatVar available nowhere takes the empty scope without checking listed places.
    "placeless-no-data": 1,
    # An index-sourced alternate or sibling is dropped before any read made for it.
    "placeless-definite-beside-index-sourced-sibling": 1,
    "placeless-index-sourced-flagged-alternate-empty": 2,
    "placeless-index-sourced-flagged-alternate-elsewhere": 6,
    "placeless-reelect-index-sourced-sibling": 12,
    # An alternate with a confirmed absence at the named place is neither walked nor materialised.
    "income-discovered-recipients-subject-alternate-at-recipient": 6,
    # No sibling of another role class is tried in the elected shape's place.
    "income-reelect-directed-two-places": 10,
    "income-reelect-siblings-in-separate-scopes": 14,
    "income-reelect-subject-from-role-bearing": 8,
    "placeless-reelect-role-bearing-sibling-only": 1,
    "placeless-role-bearing-elected-subject-siblings": 5,
    # The flagged alternate is not materialised beside the offered siblings.
    "placeless-reelect-menu-beside-flagged-alternate": 14,
    "placeless-reelect-menu-beside-flagged-alternate-together": 10,
    # Menu availability is read at the set's node and members before bind: one step in series.
    "named-region-reelect": 5,
    # Candidates are grounded side by side, and the alternates' walks start beside the elected
    # shape's.
    "income-role-bearing-elected-subject-alternate": 4,
    "named-flagged-alternate": 4,
    # As above, and a role-bearing alternate resolves from coverage, without a warming facet read.
    "income-subject-elected-role-bearing-alternate": 8,
    # Place types, then their labels, are read in one request each for all places.
    "named-two-places": 3,
    # Role admission asks about the region's node and member types in one batch.
    "named-region-and-country": 5,
    "income-role-bearing-elected-subject-alternate-at-both": 8,
    # The elected one-role shape stays in the election, and its subject siblings take fewer reads in
    # series.
    "placeless-reelect-role-bearing-sibling-widens-scope": 7,
    "placeless-reelect-subject-and-role-bearing-siblings": 7,
    "placeless-subject-elected-role-bearing-alternate": 1,
    # A bound place's types are read beside the labels.
    "named-region": 1,
    "income-alternate-role-cannot-take-the-place": 1,
    "income-discovered-recipients-subject-alternate-at-origin": 1,
    "named-definite": 1,
    "named-no-data": 1,
    "named-withheld-unlisted-source": 1,
}


# These save one more step: a defaulted or discovered scope's member types are read beside their
# labels.
_SCOPE_TYPES_READ_BESIDE_LABELS = frozenset(
    {
        "income-discovered-recipients-subject-alternate-at-origin",
        "income-discovered-recipients-subject-alternate-at-recipient",
        "placeless-definite-beside-index-sourced-sibling",
        "placeless-definite-beside-sibling",
        "placeless-definite-countries",
        "placeless-definite-earth",
        "placeless-definite-earth-and-country",
        "placeless-definite-observations",
        "placeless-definite-one-country",
        "placeless-empty-elected-flagged-alternate-data",
        "placeless-flagged-alternate-elsewhere",
        "placeless-flagged-alternate-elsewhere-option-coverage",
        "placeless-flagged-alternate-empty",
        "placeless-index-sourced-flagged-alternate-elsewhere",
        "placeless-index-sourced-flagged-alternate-empty",
        "placeless-reelect-adopt",
        "placeless-reelect-adopt-earth",
        "placeless-reelect-adopt-observations",
        "placeless-reelect-earth-sibling-and-country-sibling",
        "placeless-reelect-flagged-alternate-elsewhere",
        "placeless-reelect-flagged-alternate-empty",
        "placeless-reelect-flagged-alternate-overlapping",
        "placeless-reelect-menu-beside-flagged-alternate",
        "placeless-reelect-menu-beside-flagged-alternate-together",
        "placeless-reelect-one-of-two-siblings",
        "placeless-reelect-role-bearing-sibling-widens-scope",
        "placeless-reelect-subject-and-role-bearing-siblings",
        "placeless-reelect-subject-sibling-beside-empty-role-bearing",
        "placeless-reelect-two-siblings-apart",
        "placeless-reelect-two-siblings-apart-option-coverage",
        "placeless-reelect-two-siblings-together",
        "placeless-role-bearing-definite",
        "placeless-role-bearing-elected-subject-alternate",
        "placeless-role-bearing-elected-subject-alternate-at-recipient",
        "placeless-role-bearing-elected-with-data-subject-siblings",
        "placeless-subject-elected-role-bearing-alternate",
        "placeless-worldwide-elected-country-alternate",
    }
)


# These save one further step: scope members are read beside the answer's grounding.
_SCOPE_READ_BESIDE_GROUNDING = frozenset(
    {
        "income-discovered-recipients-subject-alternate-at-recipient",
        "placeless-definite-beside-index-sourced-sibling",
        "placeless-definite-beside-sibling",
        "placeless-definite-countries",
        "placeless-definite-earth",
        "placeless-definite-earth-and-country",
        "placeless-definite-observations",
        "placeless-definite-one-country",
        "placeless-flagged-alternate-empty",
        "placeless-index-sourced-flagged-alternate-elsewhere",
        "placeless-index-sourced-flagged-alternate-empty",
        "placeless-reelect-adopt",
        "placeless-reelect-adopt-earth",
        "placeless-reelect-adopt-observations",
        "placeless-reelect-flagged-alternate-empty",
        "placeless-reelect-one-of-two-siblings",
        "placeless-role-bearing-definite",
    }
)


# The dropped index-sourced shape has nothing these answers rest on.
_ANSWERS_AS_THE_BASELINE_BESIDE_AN_INDEX_SOURCED_SHAPE = (
    "placeless-definite-beside-index-sourced-sibling",
    "placeless-index-sourced-flagged-alternate-empty",
)


def test_every_serial_step_table_entry_names_one_scenario_and_a_step() -> None:
    tables = (
        _SERIAL_STEPS_ADDED,
        _SERIAL_STEPS_ADDED_FOR_A_SHAPE_THE_BASELINE_DROPS,
        _SERIAL_STEPS_SAVED,
    )
    named = [scenario_id for table in tables for scenario_id in table]
    beside = _SCOPE_TYPES_READ_BESIDE_LABELS | _SCOPE_READ_BESIDE_GROUNDING
    assert set(named) | beside <= set(SCENARIOS)
    assert len(named) == len(set(named))
    assert all(steps > 0 for table in tables for steps in table.values())


@pytest.mark.parametrize("scenario_id", list(SCENARIOS))
def test_first_answer_keeps_its_serial_depth(scenario_id, monkeypatch, search_settings) -> None:
    scenario = SCENARIOS[scenario_id]
    patch_settings(scenario, search_settings)
    requests = VirtualRequests()
    requests.install(
        monkeypatch,
        doubles=_RECORDED_CLASSES,
        pools=POOL_MODULES,
        executors=EXECUTORS,
        free=FREE_CALLS,
    )
    facet_spans: set[int] = set()

    def spanned(build):
        def run(*args, **kwargs):
            first = len(requests.spans)
            try:
                return build(*args, **kwargs)
            finally:
                facet_spans.update(range(first, len(requests.spans)))

        return run

    if not scenario.include_option_coverage:
        wrap_facet_option_builds(monkeypatch, spanned)

    answer = answer_record(resolve(scenario, requests.run))
    depth = requests.serial_depth(excluding=facet_spans)

    if _recording(_RECORD_BASELINE_ENV):
        _store(scenario_id, "baseline_serial_depth", depth)
        _store(scenario_id, "baseline_answer", answer)
        return
    baseline = _stored(scenario_id, "baseline_serial_depth", _RECORD_BASELINE_ENV)
    added = _SERIAL_STEPS_ADDED.get(scenario_id, 0)
    dropped = _SERIAL_STEPS_ADDED_FOR_A_SHAPE_THE_BASELINE_DROPS.get(scenario_id, 0)
    saved = (
        _SERIAL_STEPS_SAVED.get(scenario_id, 0)
        + (scenario_id in _SCOPE_TYPES_READ_BESIDE_LABELS)
        + (scenario_id in _SCOPE_READ_BESIDE_GROUNDING)
    )
    assert depth == baseline + added + dropped - saved, (
        baseline,
        added,
        dropped,
        saved,
    )
    if added:
        assert answer != _stored(scenario_id, "baseline_answer", _RECORD_BASELINE_ENV)


@pytest.mark.parametrize(
    ("scenario_id", "offered"),
    [
        ("placeless-role-bearing-definite", [[IDS]]),
        ("placeless-role-bearing-elected-subject-alternate", [[IDS], [PPP]]),
    ],
)
def test_a_placeless_one_role_question_discovers_its_recipients_from_coverage(
    scenario_id, offered, search_settings
) -> None:
    scenario = SCENARIOS[scenario_id]
    patch_settings(scenario, search_settings)

    result = resolve(scenario)

    assert [[sv.ref.ref for sv in spec.resolved.members] for spec in result.specs] == offered
    ids_spec = result.specs[0]
    assert ids_spec.resolved.scope is not None
    assert ids_spec.resolved.scope.axis == "destination"
    assert [member.ref for member in ids_spec.resolved.scope.members] == [USA]
    assert "role_scope_defaulted" in [warning.code for warning in result.warnings]
    assert assumptions_for(ids_spec) == [
        Assumption(kind="open_role", binding_ref="where:", text="every recipient")
    ]


# This subject-only series shares the recipient-only IDS series' five-tuple and constraints, so with
# no role bound the mint's walk elects its class in place of the IDS one.
_GNI_SUBJECT = "Amount_EconomicActivity_GrossNationalIncome_Nominal_SubjectScenario"
_IDS_AT_USA = ((IDS, "f_ids", "", USA, YEARS),)
_WALKS_TO_SUBJECT: dict[str, tuple[Scenario, str, list[tuple[str, list[str]]]]] = {
    "elected": (
        Scenario(GNI, (), (IDS,), (0.85,), at(_GNI_SUBJECT, KEN), coverage_rows=_IDS_AT_USA),
        "definite",
        [(_GNI_SUBJECT, [KEN])],
    ),
    # This sibling has `activitySource`, which the query does not name, so the guard refuses it.
    "elected-beside-subject-alternate": (
        Scenario(
            GNI,
            (),
            (IDS, PPP),
            (0.85, 0.84),
            {**at(_GNI_SUBJECT, KEN), **at(PPP, GHA)},
            also_plausible=(1,),
            coverage_rows=_IDS_AT_USA,
        ),
        "definite",
        [(_GNI_SUBJECT, [KEN])],
    ),
    "alternate": (
        Scenario(
            GNI,
            (),
            (PPP, IDS),
            (0.85, 0.84),
            {**at(PPP, GHA), **at(_GNI_SUBJECT, KEN)},
            also_plausible=(1,),
            coverage_rows=_IDS_AT_USA,
        ),
        "candidates",
        [(PPP, [GHA]), (_GNI_SUBJECT, [KEN])],
    ),
    "alternate-without-data": (
        Scenario(
            GNI,
            (),
            (PPP, IDS),
            (0.85, 0.84),
            at(PPP, GHA),
            also_plausible=(1,),
            coverage_rows=_IDS_AT_USA,
        ),
        "definite",
        [(PPP, [GHA])],
    ),
    "sibling": (
        Scenario(
            GNI,
            (),
            (ATLAS, IDS),
            (0.85, 0.84),
            at(_GNI_SUBJECT, KEN),
            coverage_rows=_IDS_AT_USA,
        ),
        "definite",
        [(_GNI_SUBJECT, [KEN])],
    ),
}


@pytest.mark.parametrize("case", list(_WALKS_TO_SUBJECT))
def test_a_shape_the_walk_makes_subject_only_takes_the_default_scope_of_its_own_stat_vars(
    case, monkeypatch, search_settings
) -> None:
    scenario, status, offered = _WALKS_TO_SUBJECT[case]
    patch_settings(scenario, search_settings)
    subject = sv(
        "Gross national income (current US$), subject",
        income_arcs(
            _IDS_QUALIFIER,
            {
                "economicActivityType": "GrossNationalIncome",
            },
        ),
    )
    monkeypatch.setitem(NODES, _GNI_SUBJECT, subject)

    result = resolve(scenario)

    assert result.status == status, result
    assert [
        (
            [sv.ref.ref for sv in spec.resolved.members],
            spec.resolved.scope and [member.ref for member in spec.resolved.scope.members],
        )
        for spec in result.specs
    ] == [([stat_var], places) for stat_var, places in offered]
    assert all(spec.resolved.coverage.kind == "exact" for spec in result.specs)
    assert "place_scope_defaulted" in [warning.code for warning in result.warnings]


def test_a_bound_recipient_keeps_the_recipient_only_shape_beside_a_subject_only_family(
    monkeypatch, search_settings
) -> None:
    scenario = Scenario(
        "gross national income of Ghana",
        ("Ghana",),
        (IDS,),
        (0.85,),
        at(_GNI_SUBJECT, GHA),
        coverage_rows=((IDS, "f_ids", "", GHA, YEARS),),
    )
    patch_settings(scenario, search_settings)
    monkeypatch.setitem(
        NODES,
        _GNI_SUBJECT,
        sv(
            "Gross national income, subject",
            income_arcs(
                _IDS_QUALIFIER,
                {
                    "economicActivityType": "GrossNationalIncome",
                },
            ),
        ),
    )

    result = resolve(scenario)

    assert result.status == "definite", result
    assert [sv.ref.ref for sv in result.specs[0].resolved.members] == [IDS]


@pytest.mark.parametrize("scenario_id", _ANSWERS_AS_THE_BASELINE_BESIDE_AN_INDEX_SOURCED_SHAPE)
def test_an_index_sourced_shape_the_answer_does_not_rest_on_leaves_the_answer_standing(
    scenario_id, search_settings, caplog
) -> None:
    scenario = SCENARIOS[scenario_id]
    patch_settings(scenario, search_settings)

    with caplog.at_level(logging.INFO, logger="search.engine.region.phase_place_materialise"):
        answer = answer_record(resolve(scenario))

    assert answer == _stored(scenario_id, "baseline_answer", _RECORD_BASELINE_ENV)
    assert any("takes no default scope" in record.getMessage() for record in caplog.records)


def test_a_slow_consulted_scope_costs_the_request_one_window(monkeypatch) -> None:
    monkeypatch.setattr(default_presence, "EVERY_PLACE_SECONDS", 0.05)
    release = threading.Event()
    every_place = default_presence.every_place

    def slow(stat_var, reader, *, deadline):
        if stat_var == MORT_EST:
            assert release.wait(timeout=30)
        return every_place(stat_var, reader, deadline=deadline)

    windows: list[str] = []
    wait_for = default_presence.await_outcomes

    def counting(waiting, **kwargs):
        outcomes = wait_for(waiting, **kwargs)
        windows.extend(sv for sv, flight in waiting.items() if not flight.done())
        return outcomes

    monkeypatch.setattr(default_presence, "every_place", slow)
    monkeypatch.setattr(default_presence, "await_outcomes", counting)
    try:
        result = resolve(SCENARIOS["placeless-reelect-one-of-two-siblings"])
    finally:
        release.set()

    assert result.status == "definite"
    assert windows == [MORT_EST]
