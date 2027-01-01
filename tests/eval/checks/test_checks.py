"""Each group A check passes, fails and stands aside (n/a). Hand-built responses cover what the
recorded panel lacks.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import pytest

from search.eval.cases import CheckName
from search.eval.checks import CHECKS, PART_CHECKS, ScoreContext, Verdict
from search.eval.gate import Observation, Outcome, judge
from tests.eval.checks.conftest import (
    IDS,
    failing_members,
    make_case,
    panel,
    panel_context,
    panel_datasets,
    redefine,
    refusing_members,
)

PASS, FAIL, NA, U = Verdict.PASS, Verdict.FAIL, Verdict.NA, Verdict.UNVERIFIABLE
UNREACHED = Verdict.UNREACHED

CRS_032_ENTITIES = [
    {"dcid": "country/DEU", "role": "origin"},
    {"dcid": "country/BRA", "role": "destination"},
]
CRS_032_TOTAL = {
    "group_id": "groups/X",
    "role": "destination",
    "expands": True,
    "or_total": "country/BRA",
}
OECD_CRS = "provenance/OECDCreditorReportingSystem"


def answer(kind: str, *, code: str = "out_of_scope") -> dict[str, Any]:
    if kind == "catalogue":
        step = {"method": "GET", "href": "/v2/graph/node?kind=source"}
        refusal: dict[str, Any] = {"code": "catalogue_question", "action": "fix", "next": [step]}
    else:
        refusal = {"code": code, "action": "stop"}
    return {"status": "declined", "parts": [], "refusal": refusal}


def with_definition(row_id: str, **changes: Any) -> dict[str, Any]:
    response = panel(row_id)
    redefine(response["parts"][0], **changes)
    return response


def with_party(row_id: str, role: str, bound: list[str], **stated: Any) -> dict[str, Any]:
    response = panel(row_id)
    part = response["parts"][0]
    roles = panel_datasets(part["dataset"]["id"])["definition"]["roles"]
    redefine(part, roles={**roles, role: bound})
    part["names"] = [name for name in part["names"] if name["kind"] != role] + [
        {"kind": role, "node": node, "label": node, "origin": "asked", **stated} for node in bound
    ]
    return response


def with_steps(row_id: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][0]["steps"] = steps
    return response


def _slots(definition: dict[str, Any], *, open_slots: Sequence[str]) -> dict[str, Any]:
    shape = definition["shape"]
    slots = {
        slot: binding if slot in open_slots else "X" for slot, binding in shape["slots"].items()
    }
    return {**shape, "slots": slots}


def with_listing(
    row_id: str,
    *,
    open_roles: Sequence[str] = (),
    groups: Sequence[str] = (),
    whole: Sequence[str] = (),
    bound_slots: bool = False,
    steps: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    response = panel(row_id)
    part = response["parts"][0]
    part["steps"] = list(steps)
    definition = panel_datasets(part["dataset"]["id"])["definition"]
    roles = {role: refs for role, refs in definition["roles"].items() if role not in open_roles}
    changes: dict[str, Any] = {}
    if open_roles:
        changes["open_roles"] = sorted(open_roles)
    if bound_slots:
        changes["shape"] = _slots(definition, open_slots=())
    for role in groups:
        roles[role] = ["country/KEN"]
        part["names"].append({"kind": role, "node": "country/KEN", "member_of": "africa"})
    for role in whole:
        roles[role] = ["DACOfficialDonors"]
        part["names"].append({"kind": role, "node": "DACOfficialDonors", "total_of": "groups/DAC"})
    redefine(part, roles=roles, **changes)
    return response


def with_route(
    row_id: str,
    mode: str,
    *,
    open_slots: Sequence[str] | None = None,
    window: dict[str, Any] | None = None,
) -> dict[str, Any]:
    response = panel(row_id)
    response["route"] = {"mode": mode}
    part = response["parts"][0]
    definition = panel_datasets(part["dataset"]["id"])["definition"]
    changes: dict[str, Any] = {}
    if open_slots is not None:
        changes["shape"] = _slots(definition, open_slots=open_slots)
    if window is not None:
        changes["window"] = window
    redefine(part, **changes)
    return response


_EVERY_PROVIDER = {"code": "open_role", "about": "origin:", "detail": "every provider"}


def with_assumptions(row_id: str, assumptions: list[dict[str, Any]]) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][0]["assumptions"] = assumptions
    return response


_CRS = "provenance/OECDCreditorReportingSystem"
_WORLD_BANK_WARNING = {
    "code": "query_qualifier_dropped",
    "severity": "degraded",
    "detail": "m",
    "params": {
        "exclusion": "excluding the World Bank",
        "organisations": ["World Bank"],
        "roles": ["provider"],
        "evidence": ["counted"],
    },
}


def with_exclusions(
    row_id: str, *, excluded: Sequence[str] = (), warnings: Sequence[dict[str, Any]] = ()
) -> dict[str, Any]:
    response = panel(row_id)
    part = response["parts"][0]
    part["names"] += [
        {"kind": "source", "node": node, "label": node, "origin": "excluded"} for node in excluded
    ]
    part["warnings"] = [*part.get("warnings", []), *warnings]
    return response


def with_departures(row_id: str, departures: list[dict[str, Any]]) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][0]["departures"] = departures
    return response


def with_source(row_id: str, node: str, *, bound: bool = False) -> dict[str, Any]:
    response = panel(row_id)
    part = response["parts"][0]
    part["names"] = [name for name in part["names"] if name["kind"] != "source"] + [
        {"kind": "source", "node": node, "label": node, "origin": "served"}
    ]
    if bound:
        redefine(part, facets={"provenance": node})
    return response


def as_candidates(*readings: tuple[str, int]) -> dict[str, Any]:
    """Each `(row id, index)` is the dataset at `index` among those the row's first part offers."""
    offered = []
    for row_id, index in readings:
        part = panel(row_id)["parts"][0]
        offered.append((part.get("candidates") or [part])[index]["dataset"])
    part = {
        "status": "candidates",
        "candidates": [{"dataset": dataset} for dataset in offered],
        "candidates_total": len(offered),
    }
    return {"status": "candidates", "parts": [part]}


# A WDI GDP reading beside an IMF GDP and an IMF GDP per capita reading.
GDP_READINGS = as_candidates(("weo-002", 0), ("weo-004", 0), ("weo-034", 1))


def with_sources(response: dict[str, Any], *nodes: str) -> dict[str, Any]:
    """The readings' definitions pin the sources `nodes`."""
    response = copy.deepcopy(response)
    for candidate, node in zip(response["parts"][0]["candidates"], nodes, strict=True):
        redefine(candidate, facets={"provenance": node})
    return response


SOURCED_GDP_READINGS = with_sources(
    GDP_READINGS,
    "dc/base/WorldDevelopmentIndicators",
    "provenance/IMFWorldEconomicOutlook",
    "provenance/IMFWorldEconomicOutlook",
)


def refused(status: str, code: str) -> dict[str, Any]:
    part = {"status": status, "refusal": {"code": code, "action": "stop"}}
    return {"status": status, "parts": [part]}


WDI_GDP = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
WDI_GDP_PER_CAPITA = "Amount_EconomicActivity_GrossDomesticProduction_Nominal_PerCapita"
IMF_GDP_PER_CAPITA = (
    "ValueAdded_EconomicProduction_IncludingProductTaxes_GrossOfFixedCapitalConsumption_Nominal"
    "_AsAFractionOf_Count_Person"
)


def problem(code: str) -> dict[str, Any]:
    return {
        "type": f"/errors/{code}",
        "title": "Not implemented",
        "status": 501,
        "detail": "The XDR unit cannot be bound on this deployment.",
        "code": code,
        "pointer": "/input/entries/0/identity/facets/unit",
    }


UNIT_EUR = {"currency": "EUR", "prices": "constant", "base_year": 2022}

ROWS = [
    ("disposition", {"definite": {}}, panel("crs-032"), PASS),
    ("disposition", {"no_data": {}, "unsupported": {}}, panel("crs-032"), FAIL),
    # A definite answer from the candidate set meets a candidates-only expectation.
    ("disposition", {"no_data": {}, "candidates": {}}, panel("crs-032"), PASS),
    ("disposition", {"mixed": {}}, panel("weo-008"), PASS),
    ("disposition", {"kind": "catalogue", "scope_place": None}, answer("catalogue"), PASS),
    (
        "disposition",
        {"kind": "catalogue", "scope_place": "country/KEN"},
        answer("catalogue"),
        FAIL,
    ),
    ("disposition", {"kind": "catalogue"}, panel("crs-032"), FAIL),
    (
        "disposition",
        {"kind": "problem", "problem": {"code": "facet_binding_unsupported"}},
        problem("facet_binding_unsupported"),
        PASS,
    ),
    (
        "disposition",
        {"kind": "problem", "problem": {"code": "facet_binding_unsupported"}},
        problem("unit_request_unsupported"),
        FAIL,
    ),
    ("disposition", {"definite": {}}, problem("facet_binding_unsupported"), FAIL),
    (
        "disposition",
        {"kind": ["resolution", "problem"], "definite": {}, "problem": {"code": "x"}},
        panel("crs-032"),
        PASS,
    ),
    ("disposition", {"kind": "problem", "problem": {"code": "x"}}, panel("crs-032"), FAIL),
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "shape": {"population_type": "FinancialFlow", "measurement_denominator": None},
                    "bound": {
                        "financialFlowType": "Disbursement",
                        "crsTypeOfFlow": "CRSTypeOfFlow21",
                    },
                    "open": ["crsPurpose"],
                }
            }
        },
        panel("crs-032"),
        PASS,
    ),
    (
        "measure",
        {"definite": {"measure": {"family": "crs.disbursement_gross"}}},
        panel("crs-032"),
        PASS,
    ),
    ("measure", {"definite": {"measure": {"family": "crs.commitment"}}}, panel("crs-032"), FAIL),
    (
        "measure",
        {"definite": {"measure": {"family": ["crs.commitment", "crs.disbursement_gross"]}}},
        panel("crs-032"),
        PASS,
    ),
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "shape": {"population_type": "FinancialFlow"},
                    "bound": {"crsPurpose": "CRSPurposeCode12220"},
                }
            }
        },
        panel("crs-032"),
        FAIL,
    ),
    (
        "measure",
        {
            "definite": {
                "measure": {"shape": {"population_type": "FinancialFlow"}, "open": ["nettingBasis"]}
            }
        },
        panel("crs-032"),
        FAIL,
    ),
    (
        "measure",
        {"definite": {"measure": {"shape": {"population_type": "FinancialFlow"}, "open": ["sex"]}}},
        panel("crs-001"),
        U,
    ),
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "family": "crs.disbursement_gross",
                    "bound": {"crsPurpose": ["CRSPurposeCode120", "CRSPurposeCode110"]},
                }
            }
        },
        panel("crs-048"),
        PASS,
    ),
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "family": "crs.disbursement_gross",
                    "bound": {"crsPurpose": "CRSPurposeCode110"},
                }
            }
        },
        panel("crs-048"),
        FAIL,
    ),
    (
        "measure",
        {
            "definite": {
                "measure": {
                    "stat_vars": [
                        "Saving_EconomicUnit_GrossOfFixedCapitalConsumption_Nominal_AsAFractionOf_ValueAdded_EconomicProduction_IncludingProductTaxes_GrossOfFixedCapitalConsumption_Nominal"
                    ]
                }
            }
        },
        panel("weo-033"),
        PASS,
    ),
    ("measure", {"definite": {"measure": {"stat_vars": ["Count_Person"]}}}, panel("weo-033"), FAIL),
    # weo-014's definition states its denominator is unresolved.
    (
        "measure",
        {"definite": {"measure": {"shape": {"measurement_denominator": "Count_Person"}}}},
        panel("weo-014"),
        U,
    ),
    (
        "measure",
        {"candidates": {"measure": {"shape": {"measurement_denominator": "Count_Person"}}}},
        panel("weo-034"),
        PASS,
    ),
    ("measure", {"definite": {}}, panel("crs-032"), NA),
    # An unaccepted status leaves the check unreached when a block asserts it, else n/a.
    ("measure", {"definite": {"measure": {"family": "wdi.gdp"}}}, panel("weo-045"), UNREACHED),
    ("measure", {"definite": {}}, panel("weo-045"), NA),
    (
        "measure",
        {
            "kind": ["resolution", "catalogue"],
            "definite": {"measure": {"family": "crs.commitment"}},
        },
        answer("catalogue"),
        NA,
    ),
    (
        "measure",
        {"candidates": {"measure": {"family": "weo.gdp_per_capita"}}},
        panel("weo-034"),
        PASS,
    ),
    ("measure", {"candidates": {"measure": {"family": "crs.commitment"}}}, panel("weo-034"), FAIL),
    (
        "measure",
        {"candidates": {"measure": {"stat_vars": [IMF_GDP_PER_CAPITA, WDI_GDP_PER_CAPITA]}}},
        panel("weo-034"),
        PASS,
    ),
    ("measure", {"candidates": {"measure": {"stat_vars": [WDI_GDP]}}}, GDP_READINGS, PASS),
    (
        "measure",
        {"candidates": {"measure": {"stat_vars": [WDI_GDP_PER_CAPITA, "Count_Person"]}}},
        panel("weo-034"),
        FAIL,
    ),
    (
        "measure",
        {
            "candidates": {
                "measure": {
                    "shape": {"population_type": "EconomicProduction"},
                    "stat_vars": [WDI_GDP],
                }
            }
        },
        GDP_READINGS,
        PASS,
    ),
    (
        "measure",
        {
            "candidates": {
                "measure": {"shape": {"population_type": "FinancialFlow"}, "stat_vars": [WDI_GDP]}
            }
        },
        GDP_READINGS,
        FAIL,
    ),
    (
        "measure",
        {
            "unsupported": {
                "measure": {"shape": {"population_type": "FinancialFlow"}, "open": ["crsPurpose"]}
            }
        },
        refused("unsupported", "unit_request_unsupported"),
        U,
    ),
    (
        "measure",
        {"no_data": {"measure": {"family": "crs.disbursement_gross"}}},
        panel("crs-013"),
        U,
    ),
    ("entities", {"definite": {"entities": CRS_032_ENTITIES}}, panel("crs-032"), PASS),
    ("entities", {"definite": {"entities": CRS_032_ENTITIES[:1]}}, panel("crs-032"), FAIL),
    (
        "entities",
        {"definite": {"entities": [{"dcid": "country/BRA", "role": "observationAbout"}]}},
        panel("crs-032"),
        FAIL,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"dcid": "EuropeanUnion", "role": "origin", "expands": True},
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        PASS,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"dcid": "africa", "role": "origin", "expands": True},
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        FAIL,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"label": " group of twenty ", "role": "observationAbout", "expands": True}
                ]
            }
        },
        panel("weo-036"),
        PASS,
    ),
    (
        "entities",
        {"definite": {"entities": [{"label": "G7", "role": "observationAbout", "expands": True}]}},
        panel("weo-036"),
        FAIL,
    ),
    (
        "entities",
        {"definite": {"entities": [{"dcid": "G20", "role": "observationAbout", "expands": True}]}},
        panel("weo-036"),
        FAIL,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"group_id": "groups/G20", "role": "observationAbout", "expands": True}
                ]
            }
        },
        panel("weo-036"),
        PASS,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [{"group_id": "groups/G7", "role": "observationAbout", "expands": True}]
            }
        },
        panel("weo-036"),
        FAIL,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {"group_id": "groups/EU", "role": "origin", "expands": True},
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        FAIL,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {
                        "dcid": "EuropeanUnion",
                        "role": "origin",
                        "expands": True,
                        "or_total": "EUTotal",
                    },
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        PASS,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [
                    {
                        "dcid": "africa",
                        "role": "origin",
                        "expands": True,
                        "or_total": "EUTotal",
                    },
                    {"dcid": "country/ETH", "role": "destination"},
                ]
            }
        },
        panel("crs-006"),
        FAIL,
    ),
    (
        "entities",
        {"definite": {"entities": [*CRS_032_ENTITIES[:1], CRS_032_TOTAL]}},
        panel("crs-032"),
        PASS,
    ),
    (
        "entities",
        {
            "definite": {
                "entities": [*CRS_032_ENTITIES[:1], CRS_032_TOTAL | {"or_total": "country/FRA"}]
            }
        },
        panel("crs-032"),
        U,
    ),
    *(
        (
            "entities",
            {
                "definite": {
                    "entities": [
                        {"dcid": "EuropeanUnion", "role": "origin", "expands": True} | accepted,
                        {"dcid": "country/ETH", "role": "destination"},
                    ]
                }
            },
            with_party("crs-006", "provider", bound, total_of="EuropeanUnion"),
            verdict,
        )
        for accepted, bound, verdict in (
            ({"or_total": "EUTotal"}, ["EUTotal"], PASS),
            ({}, ["EUTotal"], FAIL),
            ({"or_total": "OtherTotal"}, ["EUTotal"], FAIL),
            ({"or_total": "EUTotal"}, ["OtherTotal"], FAIL),
            ({"or_total": "EUTotal"}, ["EUTotal", "country/FRA"], FAIL),
        )
    ),
    *(
        (
            "entities",
            {
                "definite": {
                    "entities": [
                        {"role": "origin", "expands": True} | named | accepted,
                        {"dcid": "country/ETH", "role": "destination"},
                    ]
                }
            },
            with_party("crs-006", "provider", ["XTotal"], total_of="groups/X"),
            verdict,
        )
        for named in ({"group_id": "groups/X"},)
        for accepted, verdict in (
            ({"or_total": "XTotal"}, PASS),
            ({"or_total": "OtherTotal"}, FAIL),
            ({}, FAIL),
        )
    ),
    (
        "entities",
        {"unsupported": {"entities": [{"dcid": "country/FRA", "role": "origin"}]}},
        refused("unsupported", "x"),
        U,
    ),
    ("entities", {"definite": {}}, panel("crs-032"), NA),
    (
        "provenance",
        {"definite": {"measure": {"family": "crs.disbursement_gross"}}},
        panel("crs-032"),
        PASS,
    ),
    (
        "provenance",
        {"definite": {"provenance": {"origin": "dfo", "dataset": OECD_CRS}}},
        panel("crs-032"),
        PASS,
    ),
    ("provenance", {"definite": {"provenance": {"origin": "base"}}}, panel("crs-032"), FAIL),
    (
        "provenance",
        {"definite": {"provenance": {"dataset": "dc/base/UN_SDG"}}},
        panel("crs-032"),
        FAIL,
    ),
    ("provenance", {"candidates": {"provenance": {"origin": "dfo"}}}, panel("weo-034"), U),
    (
        "provenance",
        {"definite": {"measure": {"shape": {"population_type": "FinancialFlow"}}}},
        panel("crs-032"),
        NA,
    ),
    (
        "provenance",
        {"unsupported": {"provenance": {"origin": "dfo"}}},
        refused("unsupported", "x"),
        U,
    ),
    (
        "provenance",
        {"definite": {"measure": {"family": ["crs.disbursement_gross", "wdi.gdp_per_capita"]}}},
        with_source("crs-032", "dc/base/WorldDevelopmentIndicators"),
        FAIL,
    ),
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": ["crs.disbursement_gross", "ids.disbursement_unserved"]}
            }
        },
        with_source("crs-032", IDS),
        FAIL,
    ),
    (
        "provenance",
        {"candidates": {"measure": {"family": "crs.disbursement_pin_unconfirmed"}}},
        as_candidates(("crs-032", 0)),
        U,
    ),
    (
        "provenance",
        {"definite": {"measure": {"family": "crs.disbursement_gl_dataset"}}},
        panel("crs-032"),
        U,
    ),
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": "crs.disbursement_gross"},
                "provenance": {"bound": False},
            }
        },
        panel("crs-032"),
        PASS,
    ),
    ("provenance", {"definite": {"provenance": {"bound": True}}}, panel("crs-032"), FAIL),
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": "crs.disbursement_gross"},
                "provenance": {"bound": True},
            }
        },
        with_source("crs-032", OECD_CRS, bound=True),
        PASS,
    ),
    (
        "provenance",
        {"definite": {"provenance": {"origin": "dfo", "bound": False}}},
        with_source("crs-032", OECD_CRS, bound=True),
        FAIL,
    ),
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": "crs.disbursement_gross"},
                "provenance": {"bound": True},
            }
        },
        with_source("crs-032", IDS, bound=True),
        FAIL,
    ),
    (
        "provenance",
        {
            "definite": {
                "measure": {"family": ["crs.disbursement_gross", "ids.disbursement_unconfirmed"]}
            }
        },
        with_source("crs-032", IDS),
        U,
    ),
    (
        "provenance",
        {"definite": {"measure": {"family": ["crs.commitment", "wdi.gdp"]}}},
        panel("crs-032"),
        PASS,
    ),
    ("request", {"definite": {"window": {"kind": "all"}}}, panel("crs-032"), PASS),
    ("request", {"definite": {"window": {"kind": "latest"}}}, panel("crs-032"), FAIL),
    (
        "request",
        {"definite": {"window": {"kind": "range", "start": 2015, "end": 2026}}},
        panel("weo-033"),
        PASS,
    ),
    ("request", {"definite": {"window": {"kind": "range", "start": 2015}}}, panel("weo-033"), FAIL),
    (
        "request",
        {"definite": {"unit": UNIT_EUR}},
        with_definition("crs-032", unit=UNIT_EUR),
        PASS,
    ),
    (
        "request",
        {"definite": {"unit": {**UNIT_EUR, "currency": "USD"}}},
        with_definition("crs-032", unit=UNIT_EUR),
        FAIL,
    ),
    (
        "request",
        {"definite": {"unit": "none"}},
        with_definition("crs-032", unit=UNIT_EUR),
        FAIL,
    ),
    ("request", {"definite": {"unit": UNIT_EUR}}, panel("crs-032"), FAIL),
    (
        "request",
        {"definite": {"unit": {"currency": "EUR"}}},
        with_definition("crs-032", unit=UNIT_EUR),
        PASS,
    ),
    ("request", {"definite": {}}, panel("crs-032"), NA),
    ("operations", {"definite": {"operations": []}}, panel("crs-032"), PASS),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_steps("crs-032", [{"verb": "rank", "phrase": "top donors", "over": "origin"}]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank"}]}},
        with_steps("crs-032", [{"verb": "rank", "phrase": "top", "over": "origin"}]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "destination"}]}},
        with_steps("crs-032", [{"verb": "rank", "phrase": "top", "over": "origin"}]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "forecast", "target_year": 2030}]}},
        with_steps("crs-032", [{"verb": "forecast", "phrase": "in 2030", "period": 2031}]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": []}},
        with_steps("crs-032", [{"verb": "growth", "phrase": "change"}]),
        FAIL,
    ),
    # A reader that echoes none meets a rank by the axis listed.
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_listing("crs-032", open_roles=["provider"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_listing("crs-032", groups=["provider"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "destination"}]}},
        with_listing("crs-032", open_roles=["provider"]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "place"}]}},
        with_listing("crs-032", groups=["place"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "place"}]}},
        with_listing("crs-032", groups=["recipient"]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "category"}]}},
        panel("crs-032"),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "category"}]}},
        with_route("crs-032", "offer", open_slots=["crsTypeOfFinance"]),
        FAIL,
    ),
    (
        "operations",
        {
            "definite": {
                "operations": [{"verb": "rank", "over": "category", "dimension": "crsPurpose"}]
            }
        },
        with_route("crs-032", "offer", open_slots=["crsTypeOfFinance"]),
        FAIL,
    ),
    (
        "operations",
        {
            "definite": {
                "operations": [{"verb": "rank", "over": "category", "dimension": "crsPurpose"}]
            }
        },
        with_route("crs-032", "offer", open_slots=["crsPurpose"]),
        PASS,
    ),
    (
        "operations",
        {
            "definite": {
                "operations": [{"verb": "rank", "over": "category", "dimension": "crsPurpose"}]
            }
        },
        with_steps("crs-032", [{"verb": "rank", "phrase": "top", "over": "category"}]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "category"}]}},
        with_listing("crs-032", bound_slots=True),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank"}]}},
        with_listing("crs-032", open_roles=["recipient"], bound_slots=True),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank"}]}},
        with_listing("crs-032", bound_slots=True),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_listing("crs-032", open_roles=["provider"], steps=[{"verb": "growth"}]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "rank", "over": "origin"}]}},
        with_listing("crs-032", whole=["provider"], bound_slots=True),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": []}},
        with_listing("crs-032", open_roles=["provider"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": []}},
        with_listing("crs-032", groups=["recipient"], whole=["provider"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [], "open_roles": ["origin"]}},
        with_listing("crs-032", open_roles=["provider"]),
        PASS,
    ),
    (
        "operations",
        {"definite": {"open_roles": ["origin"]}},
        with_listing("crs-032", whole=["provider"]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"open_roles": []}},
        with_listing("crs-032", open_roles=["provider"]),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "growth"}]}},
        with_route("crs-032", "offer"),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "growth"}]}},
        with_route("crs-032", "offer", window={"kind": "range", "from": 2010}),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "growth"}]}},
        with_route("crs-032", "offer", window={"kind": "range", "from": 2023, "to": 2023}),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "explain"}]}},
        with_route("crs-032", "auto"),
        PASS,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "explain"}]}},
        with_route("crs-032", "offer"),
        FAIL,
    ),
    (
        "operations",
        {"definite": {"operations": [{"verb": "report"}]}},
        with_route("crs-032", "offer"),
        FAIL,
    ),
    ("operations", {"definite": {"operations": [{"verb": "report"}]}}, panel("crs-032"), FAIL),
    (
        "operations",
        {"definite": {"operations": [{"verb": "forecast"}]}},
        with_route("crs-032", "auto"),
        FAIL,
    ),
    ("operations", {"definite": {}}, panel("crs-032"), NA),
    ("assumptions", {"definite": {"assumptions": []}}, panel("crs-032"), PASS),
    (
        "assumptions",
        {"definite": {"assumptions": [{"kind": "open_role", "text": "every provider"}]}},
        with_assumptions("crs-002", [_EVERY_PROVIDER]),
        PASS,
    ),
    (
        "assumptions",
        {"definite": {"assumptions": [{"kind": "open_role", "binding_ref": "where:"}]}},
        with_assumptions("crs-002", [_EVERY_PROVIDER]),
        FAIL,
    ),
    (
        "assumptions",
        {"definite": {"assumptions": []}},
        with_assumptions("crs-002", [_EVERY_PROVIDER]),
        FAIL,
    ),
    ("assumptions", {"definite": {}}, panel("crs-032"), NA),
    (
        "exclusions",
        {"definite": {"exclusions": {"sources": [_CRS], "organisation_warnings": []}}},
        with_exclusions(
            "crs-032",
            excluded=[_CRS],
        ),
        PASS,
    ),
    (
        "exclusions",
        {"definite": {"exclusions": {"sources": [_CRS]}}},
        with_exclusions("crs-032", excluded=[_CRS, "provenance/OECDDAC2A"]),
        FAIL,
    ),
    (
        "exclusions",
        {
            "definite": {
                "exclusions": {
                    "organisation_warnings": [
                        {
                            "organisations": ["World Bank"],
                            "roles": ["provider"],
                            "evidence": ["counted"],
                        }
                    ]
                }
            }
        },
        with_exclusions("crs-032", warnings=[_WORLD_BANK_WARNING]),
        PASS,
    ),
    (
        "exclusions",
        {
            "definite": {
                "exclusions": {
                    "organisation_warnings": [
                        {
                            "organisations": ["World Bank"],
                            "roles": ["provider"],
                            "evidence": ["eligible"],
                        }
                    ]
                }
            }
        },
        with_exclusions("crs-032", warnings=[_WORLD_BANK_WARNING]),
        FAIL,
    ),
    (
        "exclusions",
        {"definite": {"exclusions": {"organisation_warnings": []}}},
        with_exclusions("crs-032", warnings=[_WORLD_BANK_WARNING]),
        FAIL,
    ),
    (
        "exclusions",
        {"definite": {"exclusions": {"not_applied": []}}},
        with_departures("crs-032", [{"code": "measure_not_applied", "asked": "sans le SNPC"}]),
        FAIL,
    ),
    (
        "exclusions",
        {"definite": {"exclusions": {"not_applied": ["sans le SNPC"]}}},
        with_departures("crs-032", [{"code": "measure_not_applied", "asked": "sans le SNPC"}]),
        PASS,
    ),
    ("exclusions", {"definite": {"exclusions": {"not_applied": []}}}, panel("crs-032"), PASS),
    ("exclusions", {"definite": {}}, panel("crs-032"), NA),
    ("warnings", {"definite": {"warnings": ["role_scope_defaulted"]}}, panel("crs-002"), PASS),
    ("warnings", {"definite": {"warnings": ["binding_folded"]}}, panel("crs-002"), FAIL),
    (
        "warnings",
        {"no_data": {"warnings": ["un_system_unavailable"]}},
        {
            **refused("no_data", "no_observations"),
            "warnings": [{"code": "un_system_unavailable", "severity": "warn", "detail": "m"}],
        },
        PASS,
    ),
    ("warnings", {"definite": {}}, panel("crs-002"), NA),
    ("refusal", {"no_data": {"reason": "no_observations"}}, panel("crs-013"), PASS),
    (
        "refusal",
        {"no_data": {"reason": ["entity_not_resolved", "no_observations"]}},
        panel("crs-013"),
        PASS,
    ),
    ("refusal", {"no_data": {"reason": "entity_not_resolved"}}, panel("crs-013"), FAIL),
    (
        "refusal",
        {"no_data": {"reason": "no_observations", "category": "absent"}},
        refused("no_data", "no_observations"),
        PASS,
    ),
    (
        "refusal",
        {"no_data": {"category": "unresolved"}},
        refused("no_data", "no_observations"),
        FAIL,
    ),
    (
        "refusal",
        {"no_data": {"gate": "no_member_has_data_at_place"}},
        refused("no_data", "no_observations"),
        FAIL,
    ),
    (
        "refusal",
        {"unsupported": {"code": "unit_request_unsupported"}},
        refused("unsupported", "unit_request_unsupported"),
        PASS,
    ),
    (
        "refusal",
        {"unsupported": {"code": "unit_request_unsupported"}},
        refused("unsupported", "facet_binding_unsupported"),
        FAIL,
    ),
    (
        "refusal",
        {"kind": "declined", "declined": {"reason": "out_of_scope"}},
        answer("declined", code="out_of_scope"),
        PASS,
    ),
    (
        "refusal",
        {"kind": "declined", "declined": {"reason": "out_of_scope"}},
        answer("declined", code="requires_analysis"),
        FAIL,
    ),
    (
        "refusal",
        {"kind": ["catalogue", "declined"], "declined": {"reason": "out_of_scope"}},
        answer("catalogue"),
        NA,
    ),
    ("refusal", {"definite": {}, "no_data": {"reason": "no_observations"}}, panel("crs-032"), NA),
    (
        "refusal",
        {"kind": "declined", "declined": {"reason": "out_of_scope"}},
        panel("crs-032"),
        UNREACHED,
    ),
    (
        "refusal",
        {
            "kind": ["declined", "resolution"],
            "declined": {"reason": "out_of_scope"},
            "definite": {},
        },
        panel("weo-034"),
        UNREACHED,
    ),
    (
        "refusal",
        {
            "kind": ["declined", "resolution"],
            "declined": {"reason": "out_of_scope"},
            "definite": {},
        },
        panel("crs-032"),
        NA,
    ),
    (
        "refusal",
        {"no_data": {"reason": "no_observations"}},
        problem("facet_binding_unsupported"),
        UNREACHED,
    ),
    (
        "candidates",
        {"candidates": {"include_families": ["wdi.gdp_per_capita", "weo.gdp_per_capita"]}},
        panel("weo-034"),
        U,
    ),
    (
        "candidates",
        {"candidates": {"include_families": ["wdi.gdp_per_capita", "crs.commitment"]}},
        panel("weo-034"),
        FAIL,
    ),
    (
        "candidates",
        {"candidates": {"include_families": ["weo.gdp_per_capita", "weo.gdp_any"]}},
        panel("weo-034"),
        FAIL,
    ),
    (
        "candidates",
        {"candidates": {"include_families": ["weo.gdp_per_capita", "weo.gdp_any"]}},
        SOURCED_GDP_READINGS,
        PASS,
    ),
    (
        "candidates",
        {"definite": {}, "candidates": {"include_families": ["wdi.gdp"]}},
        panel("crs-032"),
        NA,
    ),
    (
        "parts",
        {
            "parts": [
                {"definite": {"measure": {"family": "crs.disbursement_gross"}}},
                {"definite": {"warnings": ["binding_folded"]}},
            ]
        },
        panel("crs-048"),
        PASS,
    ),
    (
        "parts",
        {"parts": [{"definite": {}}, {"definite": {"warnings": ["role_scope_defaulted"]}}]},
        panel("crs-048"),
        FAIL,
    ),
    (
        "parts",
        {"parts": [{"no_data": {"reason": "no_observations"}}, {"definite": {}}]},
        panel("weo-008"),
        PASS,
    ),
    ("parts", {"parts": [{"definite": {}}, {"definite": {}}]}, panel("weo-008"), FAIL),
    (
        "parts",
        {"parts": [{"definite": {}}, {"definite": {}}, {"definite": {}}]},
        panel("crs-048"),
        FAIL,
    ),
    ("parts", {"definite": {}}, panel("crs-048"), NA),
    (
        "parts",
        {
            "kind": ["resolution", "declined"],
            "declined": {"reason": "out_of_scope"},
            "parts": [{"definite": {}}, {"definite": {}}],
        },
        answer("declined", code="out_of_scope"),
        NA,
    ),
]


@pytest.mark.parametrize(
    ("check", "expect", "response", "verdict"),
    ROWS,
    ids=[f"{row[0]}-{i}-{row[3]}" for i, row in enumerate(ROWS)],
)
def test_check_verdicts(check, expect, response, verdict, ctx: ScoreContext):
    result = CHECKS[check](make_case(expect), response, ctx)
    assert result.verdict == verdict, result.detail


@pytest.mark.parametrize(
    ("door", "verdict", "infra"),
    [(failing_members, U, True), (refusing_members, FAIL, False)],
    ids=["failed_read", "refused_definition"],
)
@pytest.mark.parametrize(
    ("check", "expect", "response"),
    [
        (
            "candidates",
            {"candidates": {"include_families": ["crs.disbursement_unserved"]}},
            as_candidates(("crs-032", 0)),
        ),
        ("measure", {"definite": {"measure": {"stat_vars": ["Count_Person"]}}}, panel("weo-033")),
    ],
    ids=["candidates", "measure"],
)
def test_a_members_read_that_fails_is_infrastructure_and_one_refused_fails_the_answer(
    check: CheckName, expect: dict, response: dict, door, verdict, infra: bool
):
    ctx = panel_context(members=door)

    result = CHECKS[check](make_case(expect), response, ctx)

    assert (result.verdict, result.infra) == (verdict, infra), result.detail


GROUP_A = (
    "disposition",
    "measure",
    "entities",
    "provenance",
    "request",
    "operations",
    "refusal",
    "warnings",
    "candidates",
    "parts",
)


def test_every_check_has_pass_fail_and_na_rows():
    covered = {(row[0], row[3]) for row in ROWS}
    for check in GROUP_A:
        verdicts = {PASS, FAIL} if check == "disposition" else {PASS, FAIL, NA}
        assert verdicts <= {v for c, v in covered if c == check}, check


def test_unit_none_passes_when_the_definition_states_no_unit(ctx: ScoreContext):
    response = panel("crs-032")
    assert "unit" not in panel_datasets(response["parts"][0]["dataset"]["id"])["definition"]
    case = make_case({"definite": {"unit": "none"}})
    assert CHECKS["request"](case, response, ctx).verdict == PASS


def test_an_unconfirmed_value_is_unverifiable(ctx: ScoreContext):
    case = make_case(
        {
            "definite": {
                "measure": {
                    "family": "crs.disbursement_gross",
                    "bound": {"crsPurpose": {"gl": "the health purpose codes"}},
                }
            }
        }
    )
    assert CHECKS["measure"](case, panel("crs-032"), ctx).verdict == U


def test_a_failure_names_the_part_and_the_field(ctx: ScoreContext):
    case = make_case({"definite": {"measure": {"family": "crs.commitment"}}})
    result = CHECKS["measure"](case, panel("crs-032"), ctx)
    assert result.detail.startswith("parts[0]: shape population_type")


def test_a_shared_field_applies_under_each_accepted_status(ctx: ScoreContext):
    case = make_case({"entities": CRS_032_ENTITIES, "definite": {}, "no_data": {}})
    assert CHECKS["entities"](case, panel("crs-032"), ctx).verdict == PASS
    assert CHECKS["entities"](case, panel("crs-013"), ctx).verdict == U


COMMITMENT = {"measure": {"family": "crs.commitment"}}
DISBURSEMENT = {"measure": {"family": "crs.disbursement_gross"}}


def with_part_status(row_id: str, index: int, status: str) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][index]["status"] = status
    return response


def with_part_from(row_id: str, index: int, source_id: str) -> dict[str, Any]:
    response = panel(row_id)
    response["parts"][index] = panel(source_id)["parts"][0]
    return response


@pytest.mark.parametrize(
    ("expect", "head", "base", "outcome"),
    [
        pytest.param(
            {"definite": COMMITMENT},
            panel("crs-032"),
            panel("weo-034"),
            Outcome.PRE_EXISTING,
            id="other-status",
        ),
        pytest.param(
            {"definite": COMMITMENT},
            panel("crs-032"),
            answer("catalogue"),
            Outcome.PRE_EXISTING,
            id="other-kind",
        ),
        pytest.param(
            {"definite": COMMITMENT},
            panel("crs-032"),
            problem("x"),
            Outcome.PRE_EXISTING,
            id="problem",
        ),
        pytest.param(
            {"parts": [{"definite": {}}, {"definite": COMMITMENT}]},
            panel("crs-048"),
            panel("crs-032"),
            Outcome.PRE_EXISTING,
            id="missing-part",
        ),
        # The head fails part 0, which the base reached and passed, so the failure is new.
        pytest.param(
            {"parts": [{"definite": DISBURSEMENT}, {"definite": DISBURSEMENT}]},
            with_part_from("crs-048", 0, "weo-001"),
            with_part_status("crs-048", 1, "no_data"),
            Outcome.REGRESSION,
            id="other-part-reached",
        ),
    ],
)
def test_a_head_that_fixes_the_disposition_and_fails_the_measure(
    expect, head, base, outcome, ctx: ScoreContext
):
    case = make_case(expect)
    head_result = CHECKS["measure"](case, head, ctx)
    base_result = CHECKS["measure"](case, base, ctx)
    assert (head_result.verdict, base_result.verdict) == (FAIL, UNREACHED)
    head_sample = Observation(head_result.verdict, parts=head_result.parts)
    base_sample = Observation(base_result.verdict, parts=base_result.parts)

    judgement = judge(
        check="measure",
        head=[head_sample] * 3,
        base=[base_sample] * 3,
        confirm=(head_sample, base_sample),
    )

    assert judgement.outcome == outcome


ASSERTING = {
    "measure": {"definite": COMMITMENT},
    "provenance": {"definite": {"provenance": {"origin": "dfo"}}},
    "entities": {"definite": {"entities": CRS_032_ENTITIES}},
    "request": {"definite": {"window": {"kind": "all"}}},
    "operations": {"definite": {"operations": []}},
    "warnings": {"definite": {"warnings": ["role_scope_defaulted"]}},
    "assumptions": {"definite": {"assumptions": []}},
    "exclusions": {"definite": {"exclusions": {"organisation_warnings": []}}},
    "departures": {"definite": {"departures": {"absent": ["closest_match"]}}},
    "skills": {"definite": {"skills": {"present": True}}},
    "total": {"definite": {"total": True}},
    "candidates": {"candidates": {"include_families": ["crs.flow"]}},
    "refusal": {"no_data": {"reason": "no_observations"}},
}


def test_every_part_check_has_an_asserting_block():
    assert set(ASSERTING) == set(PART_CHECKS)


@pytest.mark.parametrize("check", sorted(ASSERTING))
def test_an_unpaired_part_is_unreached_only_for_a_check_its_blocks_assert(check, ctx: ScoreContext):
    status = next(iter(ASSERTING[check]))
    unpaired = {
        "definite": panel("weo-034"),
        "candidates": refused("no_data", "no_observations"),
    }.get(status, panel("crs-032"))
    other = {"entities": CRS_032_ENTITIES} if check == "warnings" else {"warnings": []}
    assert CHECKS[check](make_case(ASSERTING[check]), unpaired, ctx).verdict == UNREACHED
    assert CHECKS[check](make_case({status: other}), unpaired, ctx).verdict == NA


@pytest.mark.parametrize("check", ["disposition", "parts", "measure"])
def test_every_check_names_a_problem_document_by_its_kind(check, ctx: ScoreContext):
    case = make_case({"parts": [{"definite": COMMITMENT}, {"definite": {}}]})
    result = CHECKS[check](case, problem("facet_binding_unsupported"), ctx)
    assert result.detail.startswith("kind: got 'problem'"), result.detail
