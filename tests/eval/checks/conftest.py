"""Recorded answers (the sentence panel golden), the served answer schema and case builders for the
check tests.
"""

from __future__ import annotations

import copy
import functools
import gzip
import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from dfo_apis.search.models.response import Resolution
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer.base import ProjectionContext
from dfo_apis.v2.answer.projection import project_named
from scripts.sentence_golden import golden_parts, spec_dicts
from search.eval.cases import Case, Family, Gl, validate_case
from search.eval.checks import ScoreContext, WireSchema
from search.eval.checks.base import MembersRefused

ROOT = Path(__file__).parents[3]
PANEL_DIR = ROOT / "tests" / "fixtures" / "sentence_panel"

IDS = "provenance/InternationalDebtStatistics"

FAMILIES = {
    "crs.disbursement_gross": Family(
        origin="dfo",
        dataset="provenance/OECDCreditorReportingSystem",
        shape={"population_type": "FinancialFlow", "measurement_qualifier": "Nominal"},
        fixed={"financialFlowType": "Disbursement", "nettingBasis": "Gross"},
    ),
    # crs.disbursement_gross's shape with StatVar pins or another dataset: "unserved" pins a
    # `StatVar` crs-032 does not serve.
    "crs.disbursement_unserved": Family(
        origin="dfo",
        dataset="provenance/OECDCreditorReportingSystem",
        shape={"population_type": "FinancialFlow", "measurement_qualifier": "Nominal"},
        fixed={"financialFlowType": "Disbursement", "nettingBasis": "Gross"},
        stat_vars=["Amount_Debt_Disbursement"],
    ),
    "ids.disbursement_served": Family(
        origin="dfo",
        dataset=IDS,
        shape={"population_type": "FinancialFlow", "measurement_qualifier": "Nominal"},
        fixed={"financialFlowType": "Disbursement", "nettingBasis": "Gross"},
        stat_vars=[
            "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow21_CRSTypeOfFinance421"
            "_CRSPurposeCode23230_Nominal"
        ],
    ),
    "ids.disbursement_unserved": Family(
        origin="dfo",
        dataset=IDS,
        shape={"population_type": "FinancialFlow", "measurement_qualifier": "Nominal"},
        fixed={"financialFlowType": "Disbursement", "nettingBasis": "Gross"},
        stat_vars=["Amount_Debt_Disbursement"],
    ),
    "ids.disbursement_unconfirmed": Family(
        origin="dfo",
        dataset=IDS,
        shape={"population_type": "FinancialFlow", "measurement_qualifier": "Nominal"},
        fixed=Gl(gl="the disbursement slots"),
    ),
    "crs.flow": Family(
        origin="dfo",
        dataset="provenance/OECDCreditorReportingSystem",
        shape={"population_type": "FinancialFlow"},
    ),
    "crs.disbursement_pin_unconfirmed": Family(
        origin="dfo",
        dataset="provenance/OECDCreditorReportingSystem",
        shape={"population_type": "FinancialFlow", "measurement_qualifier": "Nominal"},
        fixed={"financialFlowType": "Disbursement", "nettingBasis": "Gross"},
        stat_vars=[Gl(gl="the disbursement StatVar")],
    ),
    "crs.disbursement_gl_dataset": Family(
        origin="dfo",
        dataset=Gl(gl="the disbursement dataset"),
        shape={"population_type": "FinancialFlow", "measurement_qualifier": "Nominal"},
        fixed={"financialFlowType": "Disbursement", "nettingBasis": "Gross"},
    ),
    "crs.commitment": Family(
        origin="dfo",
        dataset="provenance/OECDCreditorReportingSystem",
        shape={"population_type": "FinancialObligation"},
        fixed={"financialObligationType": "Commitment"},
    ),
    "wdi.gdp": Family(
        origin="base",
        dataset="dc/base/WorldDevelopmentIndicators",
        shape={"population_type": "EconomicActivity", "measurement_denominator": None},
        fixed={"activitySource": "GrossDomesticProduction"},
    ),
    "wdi.gdp_per_capita": Family(
        origin="base",
        dataset="dc/base/WorldDevelopmentIndicators",
        shape={"population_type": "EconomicActivity", "measurement_denominator": "PerCapita"},
        fixed={"activitySource": "GrossDomesticProduction"},
    ),
    "weo.gdp_per_capita": Family(
        origin="dfo",
        dataset="provenance/IMFWorldEconomicOutlook",
        shape={"population_type": "EconomicProduction", "measurement_denominator": "Count_Person"},
    ),
    "weo.gdp_any": Family(
        origin="dfo",
        dataset="provenance/IMFWorldEconomicOutlook",
        shape={"population_type": "EconomicProduction"},
    ),
}


CONTEXT = ProjectionContext(release="9" * 64, as_of=date(2026, 12, 14))

DEFINITIONS: dict[str, dict[str, Any]] = {}
MEMBERS: dict[str, list[str]] = {}


@functools.cache
def _panel_rows() -> dict[str, dict[str, Any]]:
    rows = {}
    for path in sorted(PANEL_DIR.glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


@functools.cache
def _projected(row_id: str) -> dict[str, Any]:
    row = _panel_rows()[row_id]
    resolution = Resolution.model_validate(
        {
            "query_echo": {
                "entry_path": "raw_text",
                "raw_query": row["query"],
                "extract_skipped": False,
            },
            "diagnostics": {"engine_build": "panel", "trace_id": "panel", "warnings": []},
            "kind": "resolution",
            "parts": [part.model_dump(mode="json") for part in golden_parts(row["parts"])],
            "rendered_sentence": row["rendered_sentence"],
            "sentence_plan": row["sentence_plan"],
        }
    )
    with edit_checks.unchecked():
        projected = project_named(resolution, context=CONTEXT)
    for dataset_id, named in projected.named.rows_of(projected.answer).items():
        DEFINITIONS[dataset_id] = public_definition(named.definition)
    for part in row["parts"]:
        for spec in spec_dicts(part):
            MEMBERS[spec["spec_id"]] = [m["ref"] for m in spec["sentence_facts"]["members"]]
    return projected.answer


def panel(row_id: str) -> dict[str, Any]:
    return copy.deepcopy(_projected(row_id))


def panel_datasets(dataset_id: str) -> dict[str, Any]:
    return {"id": dataset_id, "kind": "base", "definition": DEFINITIONS[dataset_id]}


def panel_members(dataset_id: str, definition: Mapping[str, Any]) -> list[str]:
    return MEMBERS[dataset_id]


def redefine(
    named: dict[str, Any], *, members: list[str] | None = None, **changes: Any
) -> dict[str, Any]:
    source = named["dataset"]["id"]
    dataset_id = f"spec_built_{len(DEFINITIONS)}"
    DEFINITIONS[dataset_id] = {**copy.deepcopy(DEFINITIONS[source]), **changes}
    MEMBERS[dataset_id] = MEMBERS[source] if members is None else members
    named["dataset"] = {"id": dataset_id}
    return named


def make_case(expect: dict[str, Any], *, door: str = "raw_text") -> Case:
    raw: dict[str, Any] = {"id": "t-1", "query": "q", "why": "test", "door": door}
    if door == "parsed":
        raw["parsed"] = [{"variable_text": "aid"}]
    return validate_case({**raw, "expect": expect}, families=FAMILIES)


@functools.cache
def _contract() -> dict[str, Any]:
    return json.loads((ROOT / "src/dfo_apis/v2/openapi.json").read_text(encoding="utf-8"))


def answer_contract() -> dict[str, Any]:
    return copy.deepcopy(_contract())


class PanelCatalogue:
    """`dc/base/` sources are base Data Commons and all others DFO's."""

    def provenance(self, node: str) -> Any:
        origin = "base" if node.startswith("dc/base/") else "dfo"
        return SimpleNamespace(data_commons=SimpleNamespace(id=origin))


def failing_members(dataset_id: str, definition: Mapping[str, Any]) -> list[str]:
    request = httpx.Request("GET", f"http://app/v2/datasets/{dataset_id}")
    raise httpx.HTTPStatusError("404", request=request, response=httpx.Response(404))


def refusing_members(dataset_id: str, definition: Mapping[str, Any]) -> list[str]:
    raise MembersRefused(code="member_not_resolvable", detail=f"{dataset_id} did not resolve")


def panel_context(**fields: Any) -> ScoreContext:
    return ScoreContext(
        **{
            "schema": WireSchema.from_openapi(_contract()),
            "datasets": panel_datasets,
            "members": panel_members,
            "catalogue": PanelCatalogue(),
            **fields,
        }
    )


@pytest.fixture
def ctx() -> ScoreContext:
    return panel_context()
