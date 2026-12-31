"""The family of a fresh read over the packaged taxonomy, by the sources it reads. OECD DAC1
observes `Count_Person`, a base variable, and no family lists `_NEW`."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.definition_plan import definition_plan
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR

_RULES = runtime.load_rules(Path(runtime.__file__).with_name("taxonomy"))
_DAC1 = "provenance/OECDDAC1"
_CRS = "provenance/OECDCreditorReportingSystem"
_WDI = "dc/base/WorldDevelopmentIndicators"
_NEW = "dc/base/SourceAddedLater"
_POLAND = "dc/base/statistics_poland"
_PEOPLE = "@Person|count|measuredValue||"


def _query(population_type: str, measured: str, qualifier: str | None = None) -> dict:
    shape = {
        "kind": "statvar_schema",
        "population_type": population_type,
        "measured_property": measured,
        "stat_type": "measuredValue",
    }
    if qualifier is not None:
        shape["measurement_qualifier"] = qualifier
    return {
        "identity_version": 2,
        "shape": shape,
        "slots": [],
        "entities": {"observationAbout": ["country/POL"]},
        "requested_window": {"kind": "all"},
    }


_POPULATION = _query("Person", "count")
_AID = _query("FinancialFlow", "amount", "Nominal")


@pytest.fixture(autouse=True)
def _packaged_rules():
    runtime._log_unpublished_source.cache_clear()
    with (
        patch.object(runtime, "runtime_rules", return_value=_RULES),
        patch.object(runtime, "opens_new_definitions", return_value=True),
    ):
        yield
    runtime._log_unpublished_source.cache_clear()


def _pinned(source: str) -> dict:
    return dict(_POPULATION, facets={"provenance": {"state": "value", "ref": source}})


@pytest.mark.parametrize("sources", [(_DAC1,), (_WDI,), (_DAC1, _WDI), (_POLAND,), (_WDI, _POLAND)])
def test_a_source_of_a_base_variable_reads_in_the_variables_family(sources):
    placed = runtime.import_search_query(_POPULATION, sources=sources)
    assert placed["family"] == _PEOPLE
    plan = definition_plan(placed)
    assert all(plan.admits_facet(source) for source in sources)
    assert runtime.import_search_query(_pinned(sources[0]))["family"] == _PEOPLE


@pytest.mark.parametrize(
    ("query", "sources"),
    [
        (_POPULATION, (_NEW,)),
        (_POPULATION, (_WDI, _NEW)),
        (_pinned(_NEW), ()),
        (_AID, (_NEW,)),
        (_AID, (_DAC1, _NEW)),
        (_AID, (_DAC1, _CRS)),
    ],
    ids=["only-new", "known-and-new", "pinned-new", "only-new-aid", "new-aid", "two-families"],
)
def test_a_read_no_one_family_holds_is_refused(query, sources):
    with pytest.raises(FamilyUnplaced):
        runtime.import_search_query(query, sources=sources)


def test_a_source_no_family_publishes_is_logged_once(caplog):
    with caplog.at_level(logging.WARNING, logger=runtime.__name__):
        for _ in range(2):
            with pytest.raises(FamilyUnplaced):
                runtime.import_search_query(_POPULATION, sources=[_WDI, _NEW])
        # A pin is the caller's own text.
        with pytest.raises(FamilyUnplaced):
            runtime.import_search_query(_pinned("typed/by-a-caller"))
    (record,) = caplog.records
    assert getattr(record, JSON_FIELDS_ATTR) == {
        "event": "identity_source_unpublished",
        "source": _NEW,
        "five_tuple": "Person|count|measuredValue||",
    }
